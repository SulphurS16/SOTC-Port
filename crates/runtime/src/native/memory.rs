//! The game's memory as the card sees it. The page allocator's blocks are placed by us, by the console's two kinds of memory:
//!
//! - *The card's* (kind 2): the processor writes it and never reads it. Windows of its own, each backed by video memory; what
//!   the processor wrote since the last time is found page by page and copied before each hand-over (`sync`). So what the card itself
//!   writes there doesn't last; the log says so where it happens (`gnm::watch::astray`).
//! - *The processor's* (kind 1), where the card writes some results and labels: one range, committed for good and shown to the
//!   card as it lies (what is shown stays in the PC's memory whole, used or not), and a second one once the first is full.
//!
//! What is told anew each frame goes past both, into memory of its own (`gnm::frames`); what only the card writes into an arena
//! of the card's (`gnm::arena`, `buffers`).
//!
//! The allocator keeps one heap number for each megabyte of addresses, so on the console a single page of 64 KiB takes a whole
//! megabyte of them. Here the pages of one heap share megabytes: addresses and memory are the same thing for us.

use super::patch::{base, own, rd};
use parking_lot::Mutex;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering::*};
use std::sync::Arc;

pub const START: u64 = 0x10_0000_0000;
/// (The game never held more than 1,777 MiB in the runs of three days, all sixteen fights among them, 2026-12-23.)
pub const END: u64 = 0x10_8000_0000;
/// The second range.
const MORE: u64 = 0x11_0000_0000;
const MORE_END: u64 = 0x11_4000_0000;
/// The card's kind: a stretch at the beginning of each window from here on.
pub const CARD: u64 = 0x12_0000_0000;
pub const CARD_END: u64 = 0x20_0000_0000;
const STRETCH: u64 = 256 << 20;
/// Larger blocks of the card's kind hold targets, which the card has its own of.
const LARGE: u64 = 128 << 20;
/// Where the ranges of streamed textures go: only the processor reads them.
const STREAMED: u64 = 0x20_0000_0000;
/// Where goes what the card never looks at.
const ELSEWHERE: u64 = 0x80_0000_0000;
const WINDOW: u64 = 1 << 32;
const MIB: u64 = 1 << 20;
const PAGE: u64 = 64 << 10;
/// What a frame may tell the card in small pieces and in large ones (the rest goes where the engine would put it).
const FRAME: [u64; 2] = [16 << 20, 48 << 20];

static HELD: AtomicBool = AtomicBool::new(false);
static HELD_MORE: AtomicBool = AtomicBool::new(false);

/// The range committed for good an address lies in.
fn range(a: u64) -> Option<(u64, u64)> {
    if !HELD.load(Relaxed) {
        None
    } else if (START..END).contains(&a) {
        Some((START, END))
    } else {
        ((MORE..MORE_END).contains(&a) && HELD_MORE.load(Relaxed)).then_some((MORE, MORE_END))
    }
}
/// Whether the card is shown an address of the processor's kind.
pub fn shown(a: u64) -> bool {
    (START..END).contains(&a) || (MORE..MORE_END).contains(&a)
}
/// Commits a range and shows it to the card. Nothing may write it meanwhile.
fn show(core: &'static gnm::Core, a: u64, end: u64) -> Result<(), String> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
    // SAFETY: the range is reserved by `mem::reserve_guest_range`, nothing lies in it yet.
    let p = unsafe { VirtualAlloc(a as _, (end - a) as usize, MEM_COMMIT, PAGE_READWRITE) };
    if p.is_null() {
        return Err(format!("{} MiB of memory for the game can't be had ({})", (end - a) >> 20, std::io::Error::last_os_error()));
    }
    // SAFETY: committed above, and never given back.
    let b = unsafe { core.g.import(a as *mut u8, end - a) }?;
    core.space.add(a, b, gnm::space::Twin::Shared);
    Ok(())
}
/// The second range, when the first is full.
fn more() -> bool {
    static DONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DONE.get_or_init(|| {
        let t = std::time::Instant::now();
        let r = show(super::core(), MORE, MORE_END);
        match &r {
            Ok(()) => crate::warn!("native: {} MiB more of the game's memory shown to the card in {} ms: the first {} are full", (MORE_END - MORE) >> 20, t.elapsed().as_millis(), (END - START) >> 20),
            Err(e) => crate::error!("native: no more memory for the game: {e}"),
        }
        HELD_MORE.store(r.is_ok(), Release);
        r.is_ok()
    })
}

/// Commits the processor's range and shows it to the card. Before anything of the game runs: it must not be written meanwhile.
pub fn hold(core: &'static gnm::Core) -> Result<(), String> {
    let t = std::time::Instant::now();
    show(core, START, END)?;
    *PLACES.lock() = [Zone::new(((END - START + MORE_END - MORE) / MIB) as usize), Zone::new(((CARD_END - CARD) / WINDOW * (STRETCH / MIB)) as usize)];
    HELD.store(true, Release);
    {
        // (Programs read from the first 4 GiB for what has no address: nothing of ours may lie there.)
        let held = std::cell::RefCell::new(vec![Held::window(0)]);
        // (Another share than usual, in MiB, to try what happens when it is full.)
        let share: Vec<u64> = std::env::var("SOTC_NATIVE_TOLD").map(|v| v.split(',').filter_map(|n| n.parse::<u64>().ok()).map(|n| n << 20).collect()).unwrap_or_default();
        let share = if let [a, b] = share[..] { [a, b] } else { FRAME };
        core.start_frames(share[0], share[1], &|w| held.borrow_mut().push(Held::window(w)));
    }
    crate::info!("native: {} MiB of the game's memory shown to the card in {} ms", (END - START) >> 20, t.elapsed().as_millis());
    Ok(())
}

/// All free addresses of a window of 4 GiB, taken for as long as the system shouldn't choose any of them.
struct Held(Vec<u64>);
impl Held {
    fn window(w: u64) -> Held {
        use windows_sys::Win32::System::Memory::{MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc, VirtualQuery};
        let (mut a, all, mut l) = ((w * WINDOW).max(0x1_0000), (w + 1) * WINDOW, vec![]);
        while a < all {
            // SAFETY: plain queries and reservations of this process's addresses.
            unsafe {
                let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                if VirtualQuery(a as _, &mut m, std::mem::size_of_val(&m)) == 0 {
                    break;
                }
                let (from, end) = (a.next_multiple_of(0x1_0000), (m.BaseAddress as u64 + m.RegionSize as u64).min(all));
                if m.State == MEM_FREE && end > from + 0x1_0000 && !VirtualAlloc(from as _, (end - from) as usize & !0xFFFF, MEM_RESERVE, PAGE_NOACCESS).is_null() {
                    l.push(from);
                }
                a = end.max(a + 0x1000);
            }
        }
        Held(l)
    }
}
impl Drop for Held {
    fn drop(&mut self) {
        for a in &self.0 {
            // SAFETY: reserved above.
            unsafe { windows_sys::Win32::System::Memory::VirtualFree(*a as _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
        }
    }
}

/// The parts of [a, a + n) that are the process's to commit, protect and give back as ever: those outside the held range.
pub fn outside(a: u64, n: u64) -> Option<(u64, u64)> {
    // (Nothing of the game's lies across the start of a range.)
    match range(a) {
        None => Some((a, n)),
        Some((_, end)) => (a + n > end).then(|| (end, a + n - end)),
    }
}

/// Clears what of [a, a + n) lies in the held range.
pub fn zero(a: u64, n: u64) {
    if let Some((_, end)) = range(a) {
        // SAFETY: committed for good, and the game has just been given it anew.
        unsafe { std::ptr::write_bytes(a as *mut u8, 0, n.min(end - a) as usize) };
    }
}

// --- Places -------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Megabyte {
    /// The heap whose blocks lie here, or lay here last.
    heap: u64,
    /// A bit for each page taken; none: free for any heap.
    used: u16,
}
struct Zone(Vec<Megabyte>);
/// The processor's kind, the card's.
static PLACES: Mutex<[Zone; 2]> = Mutex::new([Zone(Vec::new()), Zone(Vec::new())]);

impl Zone {
    fn new(n: usize) -> Zone {
        Zone(vec![Megabyte { heap: 0, used: 0 }; n])
    }
    /// Pages in a run for a heap: the megabyte, the page in it. Blocks of the card's kind stay within a stretch.
    fn find(&self, heap: u64, pages: u64, alignment: u64, stretch: usize) -> Option<(usize, u64)> {
        let l = &self.0;
        if pages < 16 && alignment <= MIB {
            let run = ((1u32 << pages) - 1) as u16;
            let shared = l.iter().enumerate().filter(|m| m.1.heap == heap && m.1.used != 0).find_map(|(i, m)| (0..=16 - pages).find(|p| m.used & run << p == 0).map(|p| (i, p)));
            return shared.or_else(|| l.iter().position(|m| m.used == 0).map(|i| (i, 0)));
        }
        let n = pages.div_ceil(16) as usize;
        let step = (alignment / MIB).max(1) as usize;
        let mut i = 0;
        loop {
            if i + n > l.len() {
                return None;
            }
            if i / stretch != (i + n - 1) / stretch {
                i = (i / stretch + 1) * stretch;
                continue;
            }
            match l[i..i + n].iter().rposition(|m| m.used != 0) {
                None => return Some((i, 0)),
                Some(k) => i = (i + k + 1).next_multiple_of(step),
            }
        }
    }
}

const PER_STRETCH: usize = (STRETCH / MIB) as usize;
/// Megabytes of the processor's first range.
const FIRST: usize = ((END - START) / MIB) as usize;
/// A megabyte's address, and the zone and megabyte of an address.
fn address(zone: usize, i: usize) -> u64 {
    if zone == 0 && i >= FIRST { MORE + (i - FIRST) as u64 * MIB } else if zone == 0 { START + i as u64 * MIB } else { CARD + (i / PER_STRETCH) as u64 * WINDOW + (i % PER_STRETCH) as u64 * MIB }
}
fn megabyte(a: u64) -> Option<(usize, usize)> {
    if (START..END).contains(&a) {
        return Some((0, ((a - START) / MIB) as usize));
    }
    if (MORE..MORE_END).contains(&a) {
        return Some((0, FIRST + ((a - MORE) / MIB) as usize));
    }
    let (w, at) = ((a.wrapping_sub(CARD)) / WINDOW, a % WINDOW);
    ((CARD..CARD_END).contains(&a) && at < STRETCH).then(|| (1, w as usize * PER_STRETCH + (at / MIB) as usize))
}

thread_local! {
    /// For whom the page allocator asks for addresses now: the heap, whether it is a range to be filled bit by bit, the kind.
    static ASKING: Cell<(u64, bool, u32)> = const { Cell::new((0, false, 0)) };
}

/// Addresses for something new of the game's: `Err` is where to look for free ones as usual.
pub fn place(bytes: u64, alignment: u64) -> Result<u64, Option<u64>> {
    if !HELD.load(Relaxed) {
        return Err(None);
    }
    let (heap, range, kind) = ASKING.get();
    if range {
        return Err(Some(STREAMED));
    }
    // (At its start the allocator maps all memory of the card's kind as one block of almost 4 GiB; `fit` leaves it alone.)
    if kind == 0 && bytes >= 2 << 30 || kind == 2 && bytes > LARGE {
        return Err(Some(ELSEWHERE));
    }
    let mut l = PLACES.lock();
    let pages = bytes.div_ceil(PAGE);
    let heap = heap.max(1);
    let zone = (kind == 2) as usize;
    // (No block lies across the end of the first range.)
    let found = l[zone].find(heap, pages, alignment, if zone == 0 { FIRST } else { PER_STRETCH });
    let there = |i: usize| i < FIRST || more();
    let (zone, first, page) = match found {
        Some((i, p)) if zone == 0 && there(i) || zone == 1 && backed(i / PER_STRETCH) => (zone, i, p),
        _ => match l[0].find(heap, pages, alignment, FIRST).filter(|f| there(f.0)) {
            Some((i, p)) => (0, i, p),
            None => {
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    crate::error!("native: no place for {} KiB in the memory the card is shown", bytes >> 10);
                }
                return Err(Some(ELSEWHERE));
            }
        },
    };
    for p in page..page + pages {
        let m = &mut l[zone].0[first + (p / 16) as usize];
        m.heap = heap;
        m.used |= 1 << (p % 16);
        if zone == 1 {
            TAKEN[first + (p / 16) as usize].store(m.used, Relaxed);
        }
    }
    Ok(address(zone, first) + page * PAGE)
}

/// Whether a stretch of the card's kind has its video memory; it is taken when first needed.
fn backed(i: usize) -> bool {
    static DONE: AtomicU64 = AtomicU64::new(0);
    if DONE.load(Acquire) >> i & 1 != 0 {
        return true;
    }
    let core = super::core();
    match core.g.buffer(STRETCH) {
        Ok(b) => {
            core.space.add(address(1, i * PER_STRETCH), b, gnm::space::Twin::Where(there));
            DONE.fetch_or(1 << i, Release);
            true
        }
        Err(e) => {
            crate::warn!("native: no video memory for the game's tables ({e}): the card reads them where they lie");
            false
        }
    }
}

/// The pages taken of the card's kind once more, to be asked without a lock.
static TAKEN: [AtomicU16; (((CARD_END - CARD) / WINDOW) * (STRETCH / MIB)) as usize] = [const { AtomicU16::new(0) }; _];
/// Whether the game has memory at an address of its card's kind.
fn there(a: u64) -> bool {
    megabyte(a).is_some_and(|(z, i)| z == 1 && TAKEN[i].load(Relaxed) >> ((a % MIB) / PAGE) & 1 != 0)
}

/// The game has given addresses back, or filled those it had (`taken`).
pub fn note(a: u64, b: u64, taken: bool) {
    if !HELD.load(Relaxed) || a >= CARD_END || b <= START {
        return;
    }
    let mut l = PLACES.lock();
    let mut p = a.next_multiple_of(PAGE);
    while p + PAGE <= b {
        if let Some((z, i)) = megabyte(p) {
            let used = &mut l[z].0[i].used;
            let bit = 1 << ((p % MIB) / PAGE);
            *used = if taken { *used | bit } else { *used & !bit };
            if z == 1 {
                TAKEN[i].store(*used, Relaxed);
            }
        }
        p += PAGE;
    }
}

// --- Pixels no longer needed -----------------------------------------------------------------------------------------------------

/// Bytes of streamed textures' pixels given back to the system, and pages the game touched again since.
static GIVEN: AtomicU64 = AtomicU64::new(0);
static TOUCHED: AtomicU64 = AtomicU64::new(0);

/// The pixels in [a, b) are on the card, and the processor looks at them no more: the whole pages among them go back to the system,
/// the game's mapping stays. (Its textures' pixels took 3.7 GB of what the system can promise, 2026-12-23. The idea from the owner's
/// another port, `render::pixels`.) Should the game touch one again after all, it finds zeros (`touched`). `SOTC_KEEP_PIXELS=1`:
/// they stay.
pub fn done_with(a: u64, b: u64) {
    use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !HELD.load(Relaxed) || a < STREAMED || b > ELSEWHERE || *KEEP.get_or_init(|| std::env::var("SOTC_KEEP_PIXELS").is_ok_and(|v| v == "1")) {
        return;
    }
    let (a, b) = (a.next_multiple_of(PAGE), b / PAGE * PAGE);
    if a < b {
        // SAFETY: pages of the game's texture memory, just read; a later touch brings them back (`touched`).
        unsafe { VirtualFree(a as _, (b - a) as usize, MEM_DECOMMIT) };
        GIVEN.fetch_add(b - a, Relaxed);
    }
}

/// A fault at an address: a page given back by `done_with` comes back, empty. False: it isn't one.
pub fn touched(a: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualAlloc, VirtualQuery};
    if !HELD.load(Relaxed) || !(STREAMED..ELSEWHERE).contains(&a) || GIVEN.load(Relaxed) == 0 {
        return false;
    }
    // SAFETY: plain queries and commits of this process's own reserved addresses.
    unsafe {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(a as _, &mut m, std::mem::size_of_val(&m)) == 0 || m.State != MEM_RESERVE || VirtualAlloc((a / PAGE * PAGE) as _, PAGE as usize, MEM_COMMIT, PAGE_READWRITE).is_null() {
            return false;
        }
    }
    TOUCHED.fetch_add(1, Relaxed);
    true
}
/// MiB given back so far, and pages that came back.
pub fn given() -> (u64, u64) {
    (GIVEN.load(Relaxed) >> 20, TOUCHED.load(Relaxed))
}

// --- What the processor wrote --------------------------------------------------------------------------------------------------

/// Bytes copied since this was last asked.
static COPIED: AtomicU64 = AtomicU64::new(0);
pub fn copied() -> u64 {
    COPIED.swap(0, Relaxed)
}
/// MiB of each kind that the game holds in the ranges the card sees.
pub fn held() -> [u64; 2] {
    let l = PLACES.lock();
    [0, 1].map(|z| l[z].0.iter().map(|m| m.used.count_ones() as u64).sum::<u64>() * PAGE >> 20)
}

/// Pages copied once more because the processor wrote into them while they were copied; those of them that had been caught in the middle.
static AGAIN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub fn again() -> [u64; 2] {
    AGAIN.each_ref().map(|a| a.swap(0, Relaxed))
}
/// (`native sync once|twice`, to compare.)
pub static TWICE: AtomicBool = AtomicBool::new(true);

/// Has everything the processor wrote into memory of the card's kind since the last time copied, in front of the frame's lists.
///
/// The game goes on meanwhile. Things that move but whose tables it takes for lasting (a lake's sheet, which follows the camera in small steps) it
/// writes over where they stand, at any time; a table copied in the middle of that was the card's for one whole frame, and the lake's surface was
/// gone in that picture (found by the check of the pictures at the seventh colossus, 2026-12-23: once in some 5,000 frames). So once all is copied the
/// system is asked again, and what was written meanwhile is copied over the first copy, up to three times.
pub fn sync() {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    /// The pages the system named; the pieces copied: where they lie in the game's memory, how long they are, where their copy waits for the card.
    type Kept = (Vec<usize>, Vec<(u64, u64, Arc<gnm::gpu::Buffer>, u64)>);
    static KEPT: Mutex<Kept> = Mutex::new((Vec::new(), Vec::new()));
    let mut kept = KEPT.lock();
    let (pages, pieces) = &mut *kept;
    pages.resize((STRETCH / 4096) as usize, 0);
    pieces.clear();
    let core = super::core();
    // (Held: nothing is given back while it is copied.)
    let l = PLACES.lock();
    for turn in 0..if TWICE.load(Relaxed) { 4 } else { 1 } {
        let mut any = false;
        for (s, part) in l[1].0.chunks(PER_STRETCH).enumerate() {
            let (Some(lo), Some(hi)) = (part.iter().position(|m| m.used != 0), part.iter().rposition(|m| m.used != 0)) else { continue };
            let (from, n) = (address(1, s * PER_STRETCH + lo), (hi + 1 - lo) as u64 * MIB);
            let (mut count, mut size) = (pages.len(), 0u32);
            // SAFETY: a part of the range reserved with write watching; the list is as long as it says.
            let r = unsafe { GetWriteWatch(1, from as _, n as usize, pages.as_mut_ptr() as *mut _, &mut count, &mut size) };
            if r != 0 {
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    crate::error!("native: the system doesn't say which pages were written ({})", std::io::Error::last_os_error());
                }
                return;
            }
            let mut i = 0;
            while i < count {
                let a = pages[i] as u64;
                let mut b = a + 4096;
                i += 1;
                while i < count && pages[i] as u64 == b && turn == 0 {
                    b += 4096;
                    i += 1;
                }
                // (Pages the game gave back since: theirs is nobody's.)
                let mut p = a;
                while p < b {
                    let end = (p / PAGE + 1) * PAGE;
                    let end = end.min(b);
                    if part[((p % WINDOW) / MIB) as usize].used >> ((p % MIB) / PAGE) & 1 != 0 {
                        // SAFETY: memory of the game, kept as long as the lock is held.
                        let data = unsafe { std::slice::from_raw_parts(p as *const u8, (end - p) as usize) };
                        any = true;
                        let first = (turn > 0).then(|| pieces.iter().find(|x| x.0 <= p && end <= x.0 + x.1)).flatten();
                        if let Some((at, _, b, o)) = first {
                            // SAFETY: the piece's own part of the staging memory; the card fetches it only after the lists of this frame are handed over.
                            let copy = unsafe { std::slice::from_raw_parts_mut(b.ptr().add((o + (p - at)) as usize), data.len()) };
                            AGAIN[0].fetch_add(1, Relaxed);
                            if copy != data {
                                AGAIN[1].fetch_add(1, Relaxed);
                                copy.copy_from_slice(data);
                            }
                        } else {
                            match core.arena.lay(p, data) {
                                Ok((b, o)) => pieces.push((p, end - p, b, o)),
                                Err(e) => crate::error!("native: {} bytes at {p:#x} aren't copied to the card: {e}", data.len()),
                            }
                            COPIED.fetch_add(end - p, Relaxed);
                        }
                    }
                    p = end;
                }
            }
        }
        if !any {
            break;
        }
    }
    pieces.clear();
}

// --- The engine's functions -----------------------------------------------------------------------------------------------------

own! {
    pages(also): 0x19e00, fn(u64, u64, u64, u64, u32, u32, u32) -> u64, pages;
    fit(also): 0x1a800, fn(u64, u64, u64, u32) -> u64, fit;
    frame_memory(also): 0x1d750, fn(u64, u64, u32) -> u64, frame_memory;
}
/// The page allocator's one function that asks for addresses and memory; mode 1 only reserves a range.
extern "sysv64" fn pages(heap: u64, block: u64, address: u64, bytes: u64, mode: u32, alignment: u32, kind: u32) -> u64 {
    let before = ASKING.replace((heap, mode == 1, kind));
    let r = own::pages().map_or(0, |f| f(heap, block, address, bytes, mode, alignment, kind));
    ASKING.set(before);
    r
}

/// A block out of what a pool has mapped and free. None for the card's kind: the allocator then takes pages away from its one
/// large block and maps them at addresses it asks us for.
extern "sysv64" fn fit(pool: u64, heap: u64, bytes: u64, alignment: u32) -> u64 {
    // SAFETY: the allocator's state, whose address the game keeps there.
    if pool == unsafe { rd::<u64>(base() + 0x2dfca78) } + 0x140 {
        return 0;
    }
    own::fit().map_or(0, |f| f(pool, heap, bytes, alignment))
}

/// Memory of a heap that empties itself after some frames. What the processor tells the card each frame comes from our own;
/// what only the card writes (the particles' state, kept three frames) from the card's.
extern "sysv64" fn frame_memory(heap: u64, bytes: u64, alignment: u32) -> u64 {
    /// `RenderSingleFrameGPU`, a static object of the game.
    const TOLD: u64 = 0x2ed29c0;
    static PARTICLES: AtomicU64 = AtomicU64::new(0);
    let core = super::core();
    if heap == base() + TOLD {
        if let Some(a) = core.frames().and_then(|f| f.take(bytes, alignment as u64)) {
            return a;
        }
    } else if heap == PARTICLES.load(Relaxed) {
        if let Some(a) = core.arena.take(&core.space, bytes) {
            core.arena.give(a);
            return a;
        }
    } else if PARTICLES.load(Relaxed) == 0 {
        // SAFETY: a heap object of the engine's: its name.
        let name = unsafe { rd::<u64>(heap + 0x10) };
        if name != 0 && unsafe { std::ffi::CStr::from_ptr(name as *const _) } == c"ParticleDoubleFrame" {
            PARTICLES.store(heap, Relaxed);
        }
    }
    own::frame_memory().map_or(0, |f| f(heap, bytes, alignment))
}
