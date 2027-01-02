//! Device memory in blocks, handed out in pieces: best fit in an ordered list of holes.

use crate::gpu_log;
use ash::vk;
use parking_lot::Mutex;

const BLOCK: u64 = 128 << 20;
/// The same in the PC's memory, where little is kept for long: what is on its way to the card, and what comes back from there.
const SMALL: u64 = 32 << 20;
/// The same on cards with little memory (`SPARING`), and from how many bytes on a piece lies alone. In blocks of 128 MiB the loaded parts of textures left 570 to 740 MiB of 1,024 empty between
/// them as they went one by one, what stays another 250. After a tour of seven places it is 73 instead of 591 MiB, and 34 instead of 258 (2026-12-25, eleven ways tried on a record of what
/// a run takes and gives back, `tools/run/places_sim.py`).
///
/// Until 2027-01-02 only cards of 8 GB and less had them, for the sake of speed; but small blocks cost nothing, and neither does memory that lies only behind what is in use (`spread`). What those cards pay for is that their
/// programs say which meshes they read (`gnm::still`), 7 to 11 % of a frame at 1440p (`tools/run/cost.py`, each by itself, the best of each part). On a card of 16 GB with rays and everything on Max they take 0.3 to 0.6 GB less over a tour, and what goes as the textures' budget falls really goes: of large
/// blocks 3.3 GB stayed taken for half a gigabyte in use. Larger cards have the loaded parts in somewhat larger ones, fewer to ask for.
fn spared(class: Class, much: bool) -> (u64, u64) {
    match class {
        Class::Passing if much => (16 << 20, 2 << 20),
        Class::Passing => (4 << 20, 1 << 20),
        Class::Images => (16 << 20, 2 << 20),
        Class::Linear | Class::Behind => (32 << 20, 8 << 20),
    }
}
/// Small pieces lie in small blocks, large ones alone, so that what goes leaves no holes: 1 on a card with little memory, 2 on one with more, 0 not at all. (More calls into the driver, which the largest cards needn't
/// pay.)
pub static SPARING: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
/// A driver takes 4,096 pieces of memory and no more, as most say: beyond so many blocks they are large again.
const MOST_BLOCKS: usize = 3000;
/// How long a block with nothing in it rests before the system gets it back: in the PC's memory, in the card's, in the part of the card's the processor writes directly. A call into the
/// driver for one takes milliseconds, and whoever needs memory waited meanwhile. (Until 2026-12-24 empty blocks went back at once: 14 ms at times while riding, 2 to 5 mostly. The way is
/// that of another port.)
const REST: [std::time::Duration; 3] = [std::time::Duration::from_secs(20), std::time::Duration::from_secs(10), std::time::Duration::from_secs(3)];
/// Blocks of the PC's memory for what is on its way to the card that are there from the start and stay: how many for small pieces (each of `SMALL`), how many for one large piece each, and for
/// how large a one. The driver takes 2 ms for such a block as a rule, but 10 to 50 now and then, and the frame a picture of 16 MiB was for (a menu's, a texture's largest levels) waited that
/// long. (Found by the release's own tour, 2026-12-27: 35 ms as a scene ended.)
const READY: (usize, usize, u64) = (2, 4, 24 << 20);
/// For tests: the system said to leave so many bytes of the card and no more, as to a smaller one; 0: what it says.
pub static BUDGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Whoever knows more than the system tells one program (what others hold of the card, how much is free of the PC's memory where the card has none of its own) says that there is little left: nothing empty rests then.
pub static TIGHT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Fastest for the device.
    Device,
    /// Written by the processor in order, read by the device: in video memory where that can be written directly.
    Upload,
    /// The same, for the device to copy from: never in video memory's directly written part, which is small on many PCs.
    Staging,
    /// Written by the device, read by the processor.
    Readback,
    /// As `Upload`, but only in video memory the processor writes directly (none otherwise: the caller chooses what then).
    Direct,
    /// The PC's memory, for what the device reads seldom; nobody else looks there.
    Far,
}

#[derive(Clone, Copy, Debug)]
pub struct Memory {
    pub(crate) raw: vk::DeviceMemory,
    pub(crate) offset: u64,
    pub(crate) size: u64,
    pub(crate) ptr: *mut u8,
    block: u32,
    /// Where in the port it was asked for (`Allocator::who`).
    by: Option<&'static std::panic::Location<'static>>,
}

impl Memory {
    pub(crate) const NONE: Memory = Memory { raw: vk::DeviceMemory::null(), offset: 0, size: 0, ptr: std::ptr::null_mut(), block: u32::MAX, by: None };
    /// An allocation of its own, outside the blocks.
    pub(crate) fn own(raw: vk::DeviceMemory, size: u64, ptr: *mut u8) -> Memory {
        Memory { raw, offset: 0, size, ptr, block: u32::MAX - 1, by: None }
    }
}

unsafe impl Send for Memory {}
unsafe impl Sync for Memory {}

/// A piece of memory the processor can write.
#[derive(Clone, Copy, Debug)]
pub struct MappedRange {
    pub ptr: *mut u8,
    pub size: u64,
}

/// `GPU_MEMORY_TRACE=file`: every piece taken and given back, a line each, into `file.PROCESS`, to try other ways of placing them on (`tools/run/places_sim.py`).
fn trace(line: std::fmt::Arguments) {
    use std::io::Write;
    static TO: std::sync::OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> = std::sync::OnceLock::new();
    let to = TO.get_or_init(|| std::env::var("GPU_MEMORY_TRACE").ok().and_then(|p| std::fs::File::create(format!("{p}.{}", std::process::id())).ok()).map(|f| Mutex::new(std::io::BufWriter::new(f))));
    if let Some(f) = to {
        let _ = writeln!(f.lock(), "{line}");
    }
}

/// What never shares a block: images laid out for speed and plain data, and images that come and go with those that stay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Images,
    Passing,
    Linear,
    /// What stands behind buffers with empty parts (`spread`): each piece an allocation of its own.
    Behind,
}

struct Block {
    raw: vk::DeviceMemory,
    size: u64,
    ptr: *mut u8,
    ty: u32,
    /// What shares a block.
    class: Class,
    /// (offset, size), by offset.
    holes: Vec<(u64, u64)>,
    whole: bool,
    /// Nothing has lain in it since then.
    empty: Option<std::time::Instant>,
    /// One of those that stay (`READY`).
    stays: bool,
}
/// What the system said last: when, each heap's budget and use, and what has been taken since.
type Said = (std::time::Instant, [u64; vk::MAX_MEMORY_HEAPS], [u64; vk::MAX_MEMORY_HEAPS], u64);

pub(crate) struct Allocator {
    props: vk::PhysicalDeviceMemoryProperties,
    blocks: Mutex<Vec<Option<Block>>>,
    direct: u64,
    /// Buffers may be asked for their addresses.
    addresses: bool,
    used: std::sync::atomic::AtomicU64,
    direct_used: std::sync::atomic::AtomicU64,
    /// Where to ask how much of each heap the system leaves this program and how much it uses (`VK_EXT_memory_budget`), and the last answer.
    budget: Option<(ash::Instance, vk::PhysicalDevice)>,
    said: Mutex<Option<Said>>,
    /// Blocks of the card's memory not asked for because of that.
    spilled: std::sync::atomic::AtomicU64,
    /// How many pieces and bytes of the card's memory (or of the PC's: false) each place in the port has.
    who: Mutex<std::collections::BTreeMap<(bool, &'static str, u32), (u64, u64)>>,
}

unsafe impl Send for Allocator {}
unsafe impl Sync for Allocator {}

impl Allocator {
    pub fn new(props: vk::PhysicalDeviceMemoryProperties, addresses: bool, direct: u64, budget: Option<(ash::Instance, vk::PhysicalDevice)>) -> Allocator {
        Allocator { props, blocks: Mutex::new(Vec::new()), direct, addresses, used: Default::default(), direct_used: Default::default(), budget, said: Mutex::new(None), spilled: Default::default(), who: Default::default() }
    }

    /// How much of a heap the system leaves this program and how much it uses (asked at most four times a second, with what has been taken since): none without the extension, or where
    /// the answer makes no sense.
    fn heap_budget(&self, heap: u32) -> Option<(u64, u64)> {
        let (instance, pdev) = self.budget.as_ref()?;
        let mut said = self.said.lock();
        if said.as_ref().is_none_or(|s| s.0.elapsed().as_millis() >= 250) {
            let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
            // SAFETY: a plain question about the device the extension was asked for on.
            unsafe { instance.get_physical_device_memory_properties2(*pdev, &mut p) };
            *said = Some((std::time::Instant::now(), b.heap_budget, b.heap_usage, 0));
        }
        let s = said.as_ref()?;
        let (mut budget, used) = (s.1[heap as usize], s.2[heap as usize] + s.3);
        let test = BUDGET.load(std::sync::atomic::Ordering::Relaxed);
        if test != 0 && self.props.memory_heaps[heap as usize].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            budget = budget.min(test);
        }
        (budget >= 256 << 20 && budget <= self.props.memory_heaps[heap as usize].size).then_some((budget, used))
    }
    /// The card's largest heap: what the system leaves this program of it, and how much it uses.
    pub fn card_budget(&self) -> Option<(u64, u64)> {
        let heaps = self.props.memory_heaps_as_slice();
        let i = (0..heaps.len()).filter(|&i| heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).max_by_key(|&i| heaps[i].size)?;
        self.heap_budget(i as u32)
    }
    /// What the system counts of the card's largest heap for this program beyond our own blocks there, asked at once: what the driver takes for itself.
    pub fn beside(&self) -> Option<i64> {
        let (instance, pdev) = self.budget.as_ref()?;
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        let heaps = self.props.memory_heaps_as_slice();
        let i = (0..heaps.len()).filter(|&i| heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).max_by_key(|&i| heaps[i].size)?;
        let ours: u64 = self.blocks.lock().iter().flatten().filter(|x| self.props.memory_types[x.ty as usize].heap_index as usize == i).map(|x| x.size).sum();
        // SAFETY: a plain question about the device the extension was asked for on.
        unsafe { instance.get_physical_device_memory_properties2(*pdev, &mut p) };
        Some(b.heap_usage[i] as i64 - ours as i64)
    }
    fn on_card(&self, ty: u32) -> bool {
        self.props.memory_heaps[self.props.memory_types[ty as usize].heap_index as usize].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
    }

    pub fn used(&self) -> (u64, u64) {
        let reserved = self.blocks.lock().iter().flatten().map(|b| b.size).sum();
        (self.used.load(std::sync::atomic::Ordering::Relaxed), reserved)
    }

    /// How many blocks there are, and the most there were.
    pub fn blocks(&self) -> [usize; 2] {
        let l = self.blocks.lock();
        [l.iter().flatten().count(), l.len()]
    }

    /// Who has the card's memory: file and line of the port, pieces, bytes, the most first. (`card` false: the PC's memory for the card.)
    pub fn who(&self, card: bool) -> Vec<(String, u64, u64)> {
        let mut l: Vec<_> = self.who.lock().iter().filter(|x| x.0.0 == card && x.1.0 > 0).map(|(k, w)| (format!("{}:{}", k.1, k.2), w.0, w.1)).collect();
        l.sort_by_key(|x| std::cmp::Reverse(x.2));
        l
    }

    /// The PC's memory taken for the device's use: bytes taken by blocks and used in them, what is written by the processor and what it reads, and how many blocks rest empty.
    pub fn of_pc(&self) -> [u64; 5] {
        let mut n = [0; 5];
        for b in self.blocks.lock().iter().flatten().filter(|b| !self.on_card(b.ty)) {
            let k = if self.props.memory_types[b.ty as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_CACHED) { 2 } else { 0 };
            n[k] += b.size;
            n[k + 1] += b.size - b.holes.iter().map(|h| h.1).sum::<u64>();
            n[4] += b.empty.is_some() as u64;
        }
        n
    }
    /// Bytes of the device's own memory (without what the processor writes directly): taken by blocks of what stays and used in them, and the same for what comes and goes.
    pub fn of_device(&self) -> [u64; 4] {
        use vk::MemoryPropertyFlags as F;
        let own = |ty: u32| {
            let f = self.props.memory_types[ty as usize].property_flags;
            f.contains(F::DEVICE_LOCAL) && !f.contains(F::HOST_VISIBLE)
        };
        let mut n = [0; 4];
        for b in self.blocks.lock().iter().flatten().filter(|b| own(b.ty)) {
            let k = if b.class == Class::Passing { 2 } else { 0 };
            n[k] += b.size;
            n[k + 1] += b.size - b.holes.iter().map(|h| h.1).sum::<u64>();
        }
        n
    }

    /// Memory types fit for a kind, best first.
    fn types(&self, kind: Kind, bits: u32) -> Vec<u32> {
        use vk::MemoryPropertyFlags as F;
        let direct_left = self.direct.saturating_sub(self.direct_used.load(std::sync::atomic::Ordering::Relaxed)) > self.direct / 4;
        let mut l: Vec<(i32, u32)> = self
            .props
            .memory_types_as_slice()
            .iter()
            .enumerate()
            .filter(|(i, _)| bits & 1 << i != 0)
            .filter_map(|(i, t)| {
                let f = t.property_flags;
                let has = |x: F| f.contains(x);
                let s = match kind {
                    Kind::Device => has(F::DEVICE_LOCAL) as i32 * 4 - has(F::HOST_VISIBLE) as i32,
                    Kind::Upload if has(F::HOST_VISIBLE | F::HOST_COHERENT) => (has(F::DEVICE_LOCAL) && direct_left) as i32 * 4 - has(F::HOST_CACHED) as i32 - (has(F::DEVICE_LOCAL) && !direct_left) as i32 * 2,
                    Kind::Staging if has(F::HOST_VISIBLE | F::HOST_COHERENT) => 4 - has(F::DEVICE_LOCAL) as i32 * 4 - has(F::HOST_CACHED) as i32,
                    Kind::Readback if has(F::HOST_VISIBLE | F::HOST_COHERENT) => has(F::HOST_CACHED) as i32 * 4 - has(F::DEVICE_LOCAL) as i32,
                    Kind::Direct if has(F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT) => 4 - has(F::HOST_CACHED) as i32,
                    // (Only what the processor sees, best not cached by it: NVIDIA's driver puts the kind that neither side is promised on the card and counts it there, `examples/far.rs`.)
                    Kind::Far if has(F::HOST_VISIBLE) => 8 - has(F::DEVICE_LOCAL) as i32 * 8 - has(F::HOST_CACHED) as i32,
                    _ => return None,
                };
                // (Memory for special uses comes after everything else.)
                let odd = (f & !(F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED)).is_empty();
                Some((if odd { s } else { s - 100 }, i as u32))
            })
            .collect();
        l.sort_by_key(|x| std::cmp::Reverse(x.0));
        l.into_iter().map(|x| x.1).collect()
    }

    /// The kind of memory among `bits` that suits best.
    pub fn first_type(&self, kind: Kind, bits: u32) -> Option<u32> {
        self.types(kind, bits).first().copied()
    }

    /// The kind of memory among `bits` that both sides see at once, cached by the processor if there is a choice.
    pub fn shared_type(&self, bits: u32) -> Option<u32> {
        use vk::MemoryPropertyFlags as F;
        let l = self.props.memory_types_as_slice();
        (0..l.len() as u32).filter(|i| bits >> i & 1 != 0 && l[*i as usize].property_flags.contains(F::HOST_VISIBLE | F::HOST_COHERENT)).max_by_key(|&i| l[i as usize].property_flags.contains(F::HOST_CACHED))
    }

    /// `spill`: it may lie in the PC's memory once what the system leaves of the card is used up (textures, which are only read; what is drawn into stays on the card all the same).
    #[track_caller]
    pub fn alloc(&self, dev: &ash::Device, req: vk::MemoryRequirements, kind: Kind, class: Class, spill: bool) -> Result<Memory, String> {
        let types = self.types(kind, req.memory_type_bits);
        let by = std::panic::Location::caller();
        for &ty in &types {
            if let Some(mut m) = self.alloc_from(dev, req, ty, class, spill, kind == Kind::Staging)? {
                m.by = Some(by);
                let mut who = self.who.lock();
                let w = who.entry((self.on_card(ty), by.file(), by.line())).or_default();
                *w = (w.0 + 1, w.1 + m.size);
                drop(who);
                trace(format_args!("+ {} {} {} {} {class:?} {ty}", m.block, m.offset, m.size, req.alignment));
                self.used.fetch_add(m.size, std::sync::atomic::Ordering::Relaxed);
                return Ok(m);
            }
        }
        Err(format!("out of memory for {} bytes ({kind:?})", req.size))
    }

    /// The blocks that are to be there before anybody needs them (`READY`): asked for by a thread nobody waits for.
    pub fn make_ready(&self, dev: &ash::Device) {
        let Some(&ty) = self.types(Kind::Staging, u32::MAX).first().filter(|&&t| !self.on_card(t)) else { return };
        for k in 0..READY.0 + READY.1 {
            let (whole, size) = if k < READY.0 { (false, SMALL) } else { (true, READY.2) };
            // (Where there is none to be had, they are asked for when they are needed, as ever.)
            let Some((raw, ptr)) = self.block(dev, ty, Class::Linear, size) else { return };
            self.keep(Block { raw, size, ptr, ty, class: Class::Linear, holes: vec![(0, size)], whole, empty: Some(std::time::Instant::now()), stays: true });
        }
    }
    /// Memory of the driver's, mapped for its whole life where it can be. None: refused.
    fn block(&self, dev: &ash::Device, ty: u32, class: Class, bytes: u64) -> Option<(vk::DeviceMemory, *mut u8)> {
        let t0 = std::time::Instant::now();
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut info = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(ty);
        if matches!(class, Class::Linear | Class::Behind) && self.addresses {
            info = info.push_next(&mut flags);
        }
        let t = self.props.memory_types[ty as usize];
        // SAFETY: a plain allocation.
        let mut r = unsafe { dev.allocate_memory(&info, None) };
        if r.is_err() && self.give_back(dev, t.heap_index) > 0 {
            // SAFETY: the same.
            r = unsafe { dev.allocate_memory(&info, None) };
        }
        let raw = r.inspect_err(|e| gpu_log!(1, "memory type {ty}: {} MiB refused ({e})", bytes >> 20)).ok()?;
        let ptr = if t.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            // SAFETY: just made, and mapped once.
            match unsafe { dev.map_memory(raw, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
                Ok(p) => p as *mut u8,
                Err(e) => {
                    gpu_log!(1, "memory type {ty}: {} MiB not mapped ({e})", bytes >> 20);
                    // SAFETY: nobody has it.
                    unsafe { dev.free_memory(raw, None) };
                    return None;
                }
            }
        } else {
            std::ptr::null_mut()
        };
        if t0.elapsed().as_micros() > 2000 {
            gpu_log!(0, "a block of {} MiB (type {ty}) took {:.1} ms", bytes >> 20, t0.elapsed().as_secs_f64() * 1e3);
        }
        Some((raw, ptr))
    }
    /// Its place among the blocks.
    fn keep(&self, b: Block) -> usize {
        let mut blocks = self.blocks.lock();
        let i = blocks.iter().position(|b| b.is_none()).unwrap_or_else(|| {
            blocks.push(None);
            blocks.len() - 1
        });
        blocks[i] = Some(b);
        i
    }

    /// `passes`: it is on its way to the card, and soon gone again.
    fn alloc_from(&self, dev: &ash::Device, req: vk::MemoryRequirements, ty: u32, class: Class, spill: bool, passes: bool) -> Result<Option<Memory>, String> {
        let align = req.alignment.max(1);
        let size = req.size.next_multiple_of(align.min(4096));
        let mut blocks = self.blocks.lock();
        let sparing = if self.on_card(ty) && blocks.len() < MOST_BLOCKS { SPARING.load(std::sync::atomic::Ordering::Relaxed) } else { 0 };
        let (block, alone) = if !self.on_card(ty) { (SMALL, SMALL / 4 + 1) } else if sparing > 0 { spared(class, sparing > 1) } else { (BLOCK, BLOCK / 4 + 1) };
        let big = size >= alone || class == Class::Behind;
        if big {
            // One of about that size that rests, or one of those that stay: the smallest.
            let fits = |x: &Block| x.whole && x.empty.is_some() && x.ty == ty && x.class == class && x.size >= size && if x.stays { passes } else { x.size - size <= size / 4 };
            let found = blocks.iter().enumerate().filter_map(|(i, x)| x.as_ref().filter(|x| fits(x)).map(|x| (x.size, i))).min();
            if let Some((_, i)) = found {
                let x = blocks[i].as_mut().unwrap();
                x.empty = None;
                x.holes = if x.size > size { vec![(size, x.size - size)] } else { vec![] };
                return Ok(Some(Memory { raw: x.raw, offset: 0, size, ptr: x.ptr, block: i as u32, by: None }));
            }
        } else {
            // The smallest hole that fits; where holes count, one in the fullest block, so that the others empty.
            let mut best: Option<((u64, u64), usize, usize, u64)> = None;
            for (b, x) in blocks.iter().enumerate() {
                let Some(x) = x else { continue };
                if x.ty != ty || x.class != class || x.whole {
                    continue;
                }
                let free = if class == Class::Passing || sparing > 0 { x.holes.iter().map(|h| h.1).sum() } else { 0 };
                for (h, &(o, n)) in x.holes.iter().enumerate() {
                    let at = o.next_multiple_of(align);
                    if at + size <= o + n && best.is_none_or(|y| (free, n) < y.0) {
                        best = Some(((free, n), b, h, at));
                    }
                }
            }
            if let Some((_, b, h, at)) = best {
                let x = blocks[b].as_mut().unwrap();
                x.empty = None;
                let (o, n) = x.holes.remove(h);
                let mut i = h;
                if at > o {
                    x.holes.insert(i, (o, at - o));
                    i += 1;
                }
                if at + size < o + n {
                    x.holes.insert(i, (at + size, o + n - at - size));
                }
                return Ok(Some(Memory { raw: x.raw, offset: at, size, ptr: if x.ptr.is_null() { x.ptr } else { x.ptr.wrapping_add(at as usize) }, block: b as u32, by: None }));
            }
        }
        let t = self.props.memory_types[ty as usize];
        let mappable = t.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let direct = mappable && t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let heap = self.props.memory_heaps[t.heap_index as usize].size;
        let bytes = if big { size } else { block.min(heap / 16).max(size) };
        // (From here on without the others waiting: the driver takes its time.)
        drop(blocks);
        // (Beyond what the system leaves this program it would move pieces to and fro while drawing, a stall each time: rather the next kind of memory that fits, as if the card were full.)
        let full = || self.heap_budget(t.heap_index).filter(|(budget, used)| used + bytes > budget / 100 * 97);
        if spill && self.on_card(ty) && full().is_some() && (self.give_back(dev, t.heap_index) == 0 || full().is_some()) && let Some((budget, used)) = full() {
            if self.spilled.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                gpu_log!(0, "{} MiB of textures go to the PC's memory: {} of the {} MiB the system leaves of the card are in use", bytes >> 20, used >> 20, budget >> 20);
            }
            return Ok(None);
        }
        let Some((raw, ptr)) = self.block(dev, ty, class, bytes) else { return Ok(None) };
        if direct {
            self.direct_used.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        }
        if self.on_card(ty) && let Some(s) = self.said.lock().as_mut() {
            s.3 += bytes;
        }
        let holes = if bytes > size { vec![(size, bytes - size)] } else { vec![] };
        let i = self.keep(Block { raw, size: bytes, ptr, ty, class, holes, whole: big, empty: None, stays: false });
        Ok(Some(Memory { raw, offset: 0, size, ptr, block: i as u32, by: None }))
    }

    pub fn free(&self, dev: &ash::Device, m: Memory) {
        if m.block == u32::MAX {
            return;
        }
        if m.block == u32::MAX - 1 {
            // SAFETY: its one buffer is gone.
            unsafe { dev.free_memory(m.raw, None) };
            return;
        }
        self.used.fetch_sub(m.size, std::sync::atomic::Ordering::Relaxed);
        let mut blocks = self.blocks.lock();
        trace(format_args!("- {} {}", m.block, m.offset));
        let b = blocks[m.block as usize].as_mut().unwrap();
        if let Some(by) = m.by && let Some(w) = self.who.lock().get_mut(&(self.on_card(b.ty), by.file(), by.line())) {
            *w = (w.0 - 1, w.1 - m.size);
        }
        let i = b.holes.partition_point(|h| h.0 < m.offset);
        b.holes.insert(i, (m.offset, m.size));
        if i + 1 < b.holes.len() && b.holes[i].0 + b.holes[i].1 == b.holes[i + 1].0 {
            b.holes[i].1 += b.holes[i + 1].1;
            b.holes.remove(i + 1);
        }
        if i > 0 && b.holes[i - 1].0 + b.holes[i - 1].1 == b.holes[i].0 {
            b.holes[i - 1].1 += b.holes[i].1;
            b.holes.remove(i);
        }
        if b.holes == [(0, b.size)] {
            b.empty = Some(std::time::Instant::now());
        }
    }

    /// Gives one block back that has rested long enough (called again and again by the cleaner's thread, which nobody waits for). One of each kind always stays; where the card is nearly full
    /// none of its own rests at all.
    pub fn tidy(&self, dev: &ash::Device) {
        let tight = TIGHT.load(std::sync::atomic::Ordering::Relaxed) || self.card_budget().is_some_and(|(budget, used)| used > budget / 100 * 70);
        let gone = {
            let mut blocks = self.blocks.lock();
            let long = |x: &Block| {
                let card = self.on_card(x.ty);
                let direct = self.props.memory_types[x.ty as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
                let rest = if card && tight { std::time::Duration::ZERO } else { REST[if !card { 0 } else if direct { 2 } else { 1 }] };
                x.empty.is_some_and(|t| t.elapsed() >= rest)
            };
            let spare = |x: &Block| !x.whole && blocks.iter().flatten().filter(|y| (y.ty, y.class) == (x.ty, x.class) && !y.whole && y.empty.is_some()).count() < 2;
            let found = blocks.iter().position(|b| b.as_ref().is_some_and(|x| !x.stays && long(x) && !spare(x)));
            found.and_then(|i| blocks[i].take())
        };
        if let Some(b) = gone {
            self.drop_block(dev, b);
        }
    }
    /// Gives back every block of a heap that rests: there is no room for more. How many.
    fn give_back(&self, dev: &ash::Device, heap: u32) -> usize {
        let l: Vec<Block> = {
            let mut blocks = self.blocks.lock();
            let here = |x: &Block| x.empty.is_some() && self.props.memory_types[x.ty as usize].heap_index == heap;
            blocks.iter_mut().filter(|b| b.as_ref().is_some_and(here)).filter_map(|b| b.take()).collect()
        };
        let n = l.len();
        l.into_iter().for_each(|b| self.drop_block(dev, b));
        if n > 0 {
            // (What the system said before no longer holds.)
            *self.said.lock() = None;
        }
        n
    }
    fn drop_block(&self, dev: &ash::Device, b: Block) {
        let t = self.props.memory_types[b.ty as usize].property_flags;
        if t.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE) {
            self.direct_used.fetch_sub(b.size, std::sync::atomic::Ordering::Relaxed);
        }
        // SAFETY: nothing lies in it, and nobody finds it any more.
        unsafe { dev.free_memory(b.raw, None) };
    }
}
