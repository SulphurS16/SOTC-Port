//! The engine's buffers as they are made and given back (its `CBuffer`, docs/native/BACKEND.md part B).
//! With `SOTC_NATIVE_CHECK=1` the contents of those that never change are checked again and again, to find who writes where it
//! shouldn't.

use super::patch::{base, own, rd, wr};
use parking_lot::{Mutex, RwLock};
use std::collections::BTreeMap;
use std::sync::OnceLock;

// The engine's flags of a buffer.
const READ_BACK: u32 = 1;
const PER_FRAME: u32 = 2;
const WRITTEN: u32 = 4;
const ARGUMENTS: u32 = 0x20;
const BORROWED: u32 = 0x800;

own! {
    create(also): 0x8be60, fn(u64, u32, u32, u32, u32, u64, u64), create_from;
    release(also): 0x8bdb0, fn(u64), release;
    free_later(also): 0x90300, fn(u64, u64) -> u64, free_later;
}

/// Whether buffers go to video memory (`SOTC_NATIVE_VRAM=0`: they stay where the game puts them).
fn moving() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SOTC_NATIVE_VRAM").is_ok_and(|v| v == "0"))
}

/// Functions of the game whose buffers its own code goes on writing, though it says nothing of it: the table of a mesh's
/// streams (0x192970 to 0x192cc0 put another stream in). (Every function that takes a buffer's address was read for this; what
/// was missed shows in the log: `touched`.)
const STILL_WRITTEN: [(u32, u32); 1] = [(0x192880, 0x192970)];

/// Functions whose buffers the card fills by copies, though they say nothing of it: the table of the grass (0xdfae0; 0xdfcf0 has it copied anew
/// whenever a patch of plants comes or goes). Left among what the processor writes, it was gone two frames later: that memory goes to the card
/// page by page as the processor has it, zeros where only the card had written. Then the two programs that share out the plants' bundles
/// (0961f32cde7dac69, 4e0c704a07bf0744: as many groups as the table says) did nothing any more, the placing went on with the shares of the frame the
/// table was made in, and the plants dwindled as the camera left that place, until the next patch came: what the owner had seen on rides on
/// 2026-12-21. (The other such copies are used up within their frame, or have their pages to themselves: `native astray`, 2026-12-23.)
const CARD_FILLS: [(u32, u32); 1] = [(0xdfae0, 0xdfca0)];

/// Functions that make a mesh's data: what its corners have for themselves (0x110ef0: places, colours, slopes, bones), and light baked into them in several rows (0x1264d0). Vertex and compute
/// programs read it and nothing else does (2026-12-26, `SOTC_HEAT=others`, the plain and the seventh colossus: no pixel program, none whose lanes run as one), so it can lie anywhere
/// (`gnm::still`). At the plain that is 1,450 of 1,810 MiB.
const MESHES: [(u32, u32); 2] = [(0x110ef0, 0x111ca0), (0x1264d0, 0x127860)];

/// Those that stay in the processor's memory, by who makes them: how many, how much in all, the largest (`native makers`).
static OTHERS: Mutex<BTreeMap<(u32, u32, u32), (u64, u64, u64)>> = Mutex::new(BTreeMap::new());
pub fn makers() {
    for ((from, flags, stride), (n, all, most)) in OTHERS.lock().iter() {
        crate::info!("native: maker +{from:#x} flags {flags:#x} stride {stride}: {n} buffers, {} KiB in all, the largest {} KiB", all >> 10, most >> 10);
    }
}

/// The buffers in video memory by who made them: how many, how much, the largest (`native memory`).
pub fn on_card() {
    let mut by: BTreeMap<(u32, u32), (u64, u64, u64)> = BTreeMap::new();
    for (from, flags, bytes) in MOVED.lock().values() {
        let x = by.entry((*from, *flags)).or_default();
        *x = (x.0 + 1, x.1 + *bytes as u64, x.2.max(*bytes as u64));
    }
    let mut l: Vec<_> = by.into_iter().collect();
    l.sort_by_key(|x| std::cmp::Reverse(x.1.1));
    let (used, held) = super::core().arena.used();
    let r = super::core().g.recorders();
    crate::info!("native: recordings: {} waiting to be used, {} with the card; beside our own things the driver has {} MiB of the card", r[0], r[1], super::core().g.beside().unwrap_or(0) >> 20);
    crate::info!("native: the game's buffers on the card: {} MiB of {} taken from it, by {} makers", used >> 20, held >> 20, l.len());
    let pieces: Vec<String> = [64u64 << 10, 256 << 10, 1 << 20, 2 << 20, 4 << 20].iter().map(|g| (g, super::core().arena.in_pieces(*g))).map(|(g, (_, b))| format!("{} KiB: {} MiB", g >> 10, b >> 20)).collect();
    if super::core().arena.spread() {
        let b = gnm::gpu::BOUND.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
        crate::info!("native:   memory only behind what is in use: asked for {} times, {} us each, {} at most", b[0], b[1] / b[0].max(1), b[2]);
    }
    crate::info!("native:   {} blocks; with memory only behind pieces that hold some of one, {}", super::core().arena.in_pieces(1 << 20).0, pieces.join(", "));
    for ((from, flags), (n, all, most)) in l.iter().take(30) {
        crate::info!("native:   maker +{from:#x} flags {flags:#x}: {n} buffers, {:.1} MiB in all, the largest {} KiB", *all as f64 / 1048576.0, most >> 10);
    }
}

/// The same for those of `which`, with what of it is `hot`: for each maker how many buffers, how much, how many of them hot, how much of it (`native heat`).
pub fn by_maker(which: &dyn Fn(u64) -> bool, hot: &dyn Fn(u64) -> bool) -> Vec<((u32, u32), [u64; 4])> {
    let mut by: BTreeMap<(u32, u32), [u64; 4]> = BTreeMap::new();
    for (a, (from, flags, bytes)) in MOVED.lock().iter().filter(|x| which(*x.0)) {
        let (x, n) = (by.entry((*from, *flags)).or_default(), *bytes as u64);
        let h = hot(*a) as u64;
        *x = [x[0] + 1, x[1] + n, x[2] + h, x[3] + h * n];
    }
    let mut l: Vec<_> = by.into_iter().collect();
    l.sort_by_key(|x| std::cmp::Reverse(x.1[1]));
    l
}

/// Who lays buffers over arrays that the card goes on writing: the world's sections (bounds and states of their instances,
/// arguments of their draws), which keep one memory under several buffers. The card gets a copy of each array; the engine's
/// own pointers stay what they are.
const WRITTEN_ARRAYS: [(u32, u32); 2] = [(0x19aad0, 0x19af20), (0x1af960, 0x1afc40)];
/// Those arrays: where they begin -> bytes, the card's copy.
static TWINS: RwLock<BTreeMap<u64, (u64, u64)>> = RwLock::new(BTreeMap::new());

/// Where the card finds an address of the game's.
pub fn twin(a: u64) -> u64 {
    TWINS.read().range(..=a).next_back().filter(|(b, t)| a - **b < t.0).map_or(a, |(b, t)| t.1 + (a - b))
}

/// The buffers in video memory: who made them, with which flags, how large.
static MOVED: Mutex<BTreeMap<u64, (u32, u32, u32)>> = Mutex::new(BTreeMap::new());

/// The processor touched an address that only the card has: said, and given a page of zeros there, so that the game goes on.
/// (From the exception handler. Nothing of this should ever happen: what it reads is wrong, and what it writes is lost.)
pub fn touched(address: u64, write: bool, at: String) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    if !(gnm::arena::START..gnm::arena::END).contains(&address) {
        return false;
    }
    let whose = MOVED.try_lock().and_then(|m| m.range(..=address).next_back().map(|(a, x)| format!("{:#x} in {a:#x}, {} bytes, flags {:#x}, made at +{:#x}", address - a, x.2, x.1, x.0)));
    crate::error!("native: {at} {} {address:#x}, which only the card has ({})", if write { "writes" } else { "reads" }, whose.unwrap_or_default());
    // SAFETY: addresses nobody else uses.
    !unsafe { VirtualAlloc((address & !0xFFFF) as _, 0x10000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.is_null()
}

/// Every buffer made, by its address, for `native peek` (while checking).
static ALL: Mutex<BTreeMap<u64, String>> = Mutex::new(BTreeMap::new());
pub fn whose(a: u64) -> Option<String> {
    ALL.lock().range(..=a).next_back().map(|(b, s)| format!("{:#x} after the beginning of {b:#x}: {s}", a - b))
}

struct Known {
    bytes: u64,
    kind: u32,
    sum: u64,
    name: String,
}
static KNOWN: Mutex<BTreeMap<u64, Known>> = Mutex::new(BTreeMap::new());

fn checking() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_NATIVE_CHECK").is_ok_and(|v| v == "1"))
}

fn sum(a: u64, n: u64) -> u64 {
    // SAFETY: a buffer of the game's, alive.
    let w = unsafe { std::slice::from_raw_parts(a as *const u64, n as usize / 8) };
    w.iter().fold(0x1234_5678u64, |h, v| (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(27))
}

/// As the engine calls it, with the place of the call added.
#[unsafe(naked)]
#[unsafe(link_section = ".text")]
extern "sysv64" fn create_from(buffer: u64, kind: u32, stride: u32, count: u32, flags: u32, data: u64, name: u64) {
    core::arch::naked_asm!("mov rax, [rsp]", "mov r10, [rsp + 8]", "sub rsp, 8", "push rax", "push r10", "call {}", "add rsp, 24", "ret", sym create)
}

/// The engine makes a buffer. What gets its data now and keeps it, or is written by the card only, goes to video memory: the
/// engine's own function is told the memory is there already, and nothing of it is in the processor's.
extern "sysv64" fn create(buffer: u64, kind: u32, stride: u32, count: u32, flags: u32, data: u64, name: u64, from: u64) {
    let Some(f) = own::create() else { return };
    let from = from.wrapping_sub(base()) as u32;
    let bytes = stride as u64 * count as u64;
    if moving() && !STILL_WRITTEN.iter().any(|r| (r.0..r.1).contains(&from)) && flags & (READ_BACK | PER_FRAME | BORROWED) == 0 && (data != 0 || flags & (WRITTEN | ARGUMENTS) != 0 || CARD_FILLS.iter().any(|r| (r.0..r.1).contains(&from))) && bytes != 0 {
        let c = super::core();
        let clock = std::time::Instant::now();
        // (Types 24 and 25: indices.)
        let a = if matches!(kind, 24 | 25) {
            c.arena.take_indices(&c.space, bytes)
        } else if data != 0 && flags & (WRITTEN | ARGUMENTS) == 0 && MESHES.iter().any(|r| (r.0..r.1).contains(&from)) {
            c.arena.take_still(&c.space, bytes)
        } else {
            c.arena.take(&c.space, bytes)
        };
        if let Some(a) = a {
            if data != 0 {
                // SAFETY: the caller's data, as many bytes as it says.
                let d = unsafe { std::slice::from_raw_parts(data as *const u8, bytes as usize) };
                if let Err(e) = if flags & (WRITTEN | ARGUMENTS) == 0 { c.arena.put_for_good(a, d) } else { c.arena.put(a, d) } {
                    crate::error!("native: a buffer of {bytes} bytes isn't filled: {e}");
                }
            } else {
                c.arena.zero(a, bytes);
            }
            super::loading::ours(3, clock);
            f(buffer, kind, stride, count, flags | BORROWED, a, name);
            // SAFETY: the engine's buffer: its memory, which it gives back through `free_later`, and its flags.
            unsafe {
                wr(buffer + 0x10, a);
                wr(buffer + 0x18, flags);
            }
            MOVED.lock().insert(a, (from, flags, bytes as u32));
            return;
        }
    }
    if moving() && flags & BORROWED != 0 && flags & WRITTEN != 0 && bytes != 0 && WRITTEN_ARRAYS.iter().any(|r| (r.0..r.1).contains(&from)) {
        let mut a = twin(data);
        if a == data {
            let c = super::core();
            if let Some(t) = c.arena.take(&c.space, bytes) {
                // SAFETY: the engine's array, as many bytes as it says.
                match c.arena.put(t, unsafe { std::slice::from_raw_parts(data as *const u8, bytes as usize) }) {
                    Ok(()) => {
                        TWINS.write().insert(data, (bytes, t));
                        MOVED.lock().insert(t, (from, flags, bytes as u32));
                        a = t;
                    }
                    Err(e) => crate::error!("native: an array of {bytes} bytes isn't copied: {e}"),
                }
            }
        }
        return f(buffer, kind, stride, count, flags, a, name);
    }
    f(buffer, kind, stride, count, flags, data, name);
    {
        let mut m = OTHERS.lock();
        let x = m.entry((from, flags, stride)).or_default();
        x.0 += 1;
        x.1 += bytes;
        x.2 = x.2.max(bytes);
    }
    if checking() {
        // SAFETY: as below.
        let v: [u32; 4] = unsafe { rd(buffer) };
        let a = v[0] as u64 | ((v[1] & 0xFFF) as u64) << 32;
        ALL.lock().insert(a, format!("kind {kind} {stride} x {count} flags {flags:#x} data {data:#x} from {:x?}", super::patch::callers(8)));
    }
    if checking() && flags & (READ_BACK | PER_FRAME | WRITTEN | ARGUMENTS | BORROWED) == 0 && data != 0 {
        // SAFETY: the engine's buffer, just made: its V#'s address, its memory.
        let a: u64 = unsafe { rd(buffer + 0x10) };
        let bytes = stride as u64 * count as u64;
        if a != 0 && bytes >= 64 {
            let name = if name == 0 { String::new() } else { unsafe { std::ffi::CStr::from_ptr(name as *const _) }.to_string_lossy().into_owned() };
            KNOWN.lock().insert(a, Known { bytes, kind, sum: sum(a, bytes), name });
        }
    }
}

/// Memory of the card's to be freed some frames later.
extern "sysv64" fn free_later(backend: u64, p: u64) -> u64 {
    if super::core().arena.has(p) {
        MOVED.lock().remove(&p);
        super::core().arena.give(p);
        return 0;
    }
    let known = TWINS.read().contains_key(&p);
    if known {
        if let Some((_, t)) = TWINS.write().remove(&p) {
            MOVED.lock().remove(&t);
            super::core().arena.give(t);
        }
    }
    own::free_later().map_or(0, |f| f(backend, p))
}

extern "sysv64" fn release(buffer: u64) {
    if checking() {
        // SAFETY: the engine's buffer.
        KNOWN.lock().remove(&unsafe { rd::<u64>(buffer + 0x10) });
    }
    if let Some(f) = own::release() {
        f(buffer);
    }
}

/// Looks through the buffers that never change; once a frame, where asked for.
pub fn check(frame: u64) {
    if !checking() {
        return;
    }
    let mut l = KNOWN.lock();
    let wrong: Vec<u64> = l.iter().filter(|(a, k)| sum(**a, k.bytes) != k.sum).map(|(a, _)| *a).collect();
    for a in &wrong {
        let k = l.remove(a).unwrap();
        // SAFETY: as above.
        let w = unsafe { std::slice::from_raw_parts(*a as *const u32, k.bytes as usize / 4) };
        let zeros = w.iter().filter(|v| **v == 0).count();
        crate::warn!("native: frame {frame}: buffer {a:#x}+{:#x} (kind {}, {}) has changed: {zeros} of {} words are zero, begins {:x?}", k.bytes, k.kind, k.name, w.len(), &w[..w.len().min(8)]);
    }
    if frame % 60 == 0 {
        crate::info!("native: {} static buffers, {} MiB checked", l.len(), l.values().map(|k| k.bytes).sum::<u64>() >> 20);
    }
}
