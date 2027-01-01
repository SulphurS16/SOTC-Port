//! The game's memory as the card sees it. The page allocator's blocks are placed by us, by the console's two kinds of memory:
//!
//! - *The card's* (kind 2): the processor writes it and never reads it. Windows of its own, each backed by video memory; what
//!   the processor wrote since the last time is found page by page and copied before each hand-over (`sync`). So what the card itself
//!   writes there doesn't last; the log says so where it happens (`gnm::watch::astray`).
//! - *The processor's* (kind 1), where the card writes some results and labels: one range, committed for good and shown to the
//!   card as it lies (what is shown stays in the PC's memory whole, used or not), and smaller ones one by one once it is full.
//!
//! What is told anew each frame goes past both, into memory of its own (`gnm::frames`); what only the card writes into an arena
//! of the card's (`gnm::arena`, `buffers`).
//!
//! The allocator keeps one heap number for each megabyte of addresses, so on the console a single page of 64 KiB takes a whole
//! megabyte of them. Here the pages of one heap share megabytes: addresses and memory are the same thing for us.

use super::patch::{base, own, rd};
use parking_lot::Mutex;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering::*};
use std::sync::Arc;

pub const START: u64 = 0x10_0000_0000;
/// (The game holds some 1,600 MiB in play. While a place loads it is full at times, 2026-12-24: twenty pieces of 8 MiB at once come and go then, and some 400 MiB lie between what the
/// engine's own pool of free pages left of its megabytes.)
pub const END: u64 = 0x10_8000_0000;
/// Where it goes on, a stretch at a time, each in a window of its own.
const MORE: [u64; 4] = [0x11_0000_0000, 0x1D_0000_0000, 0x1E_0000_0000, 0x1F_0000_0000];
/// The card's kind: a stretch at the beginning of each window from here on.
pub const CARD: u64 = 0x12_0000_0000;
pub const CARD_END: u64 = 0x1D_0000_0000;
/// Where the last window ends that the card sees game's memory in.
pub const SEEN_END: u64 = 0x20_0000_0000;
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
/// Which of `MORE` the card is shown, a bit each.
static HELD_MORE: AtomicU16 = AtomicU16::new(0);

/// The range committed for good an address lies in.
fn range(a: u64) -> Option<(u64, u64)> {
    if !HELD.load(Relaxed) {
        None
    } else if (START..END).contains(&a) {
        Some((START, END))
    } else {
        further(a).filter(|k| HELD_MORE.load(Relaxed) >> k & 1 != 0).map(|k| (MORE[k], MORE[k] + STRETCH))
    }
}
/// Which of `MORE` an address lies in.
fn further(a: u64) -> Option<usize> {
    MORE.iter().position(|m| (*m..*m + STRETCH).contains(&a))
}
/// Whether the card is shown an address of the processor's kind.
pub fn shown(a: u64) -> bool {
    (START..END).contains(&a) || further(a).is_some()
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
/// One of `MORE`, when what is shown already has no place for so many bytes.
fn more(k: usize, bytes: u64, held: impl Fn() -> [u64; 3]) -> bool {
    static DONE: [std::sync::OnceLock<bool>; MORE.len()] = [const { std::sync::OnceLock::new() }; MORE.len()];
    *DONE[k].get_or_init(|| {
        let t = std::time::Instant::now();
        let r = show(super::core(), MORE[k], MORE[k] + STRETCH);
        match &r {
            Ok(()) => crate::warn!("native: {} MiB more of the game's memory shown to the card in {} ms: no place for {} KiB in the first {} (MiB taken, megabytes with something in them, the longest free run: {:?})", STRETCH >> 20, t.elapsed().as_millis(), bytes >> 10, (END - START) >> 20, held()),
            Err(e) => crate::error!("native: no more memory for the game: {e}"),
        }
        HELD_MORE.fetch_or((r.is_ok() as u16) << k, Release);
        r.is_ok()
    })
}

/// Commits the processor's range and shows it to the card. Before anything of the game runs: it must not be written meanwhile.
pub fn hold(core: &'static gnm::Core) -> Result<(), String> {
    let t = std::time::Instant::now();
    show(core, START, END)?;
    *PLACES.lock() = [Zone::new(FIRST + MORE.len() * PER_STRETCH), Zone::new(((CARD_END - CARD) / WINDOW * (STRETCH / MIB)) as usize)];
    // (Where something else in this process sits since the start, `mem::around`, nothing of the game's goes.)
    for (a, n) in crate::mem::around() {
        let mut p = PLACES.lock();
        for a in (a / MIB * MIB..a + n).step_by(MIB as usize) {
            if let Some((z, i)) = megabyte(a) {
                p[z].0[i] = Megabyte { heap: u64::MAX, used: u16::MAX };
            }
        }
    }
    HELD.store(true, Release);
    {
        // (Programs read from the first 4 GiB for what has no address: nothing of ours may lie there.)
        let held = std::cell::RefCell::new(vec![Held::window(0)]);
        // (Another share than usual, in MiB, to try what happens when it is full.)
        let share: Vec<u64> = std::env::var("SOTC_NATIVE_TOLD").map(|v| v.split(',').filter_map(|n| n.parse::<u64>().ok()).map(|n| n << 20).collect()).unwrap_or_default();
        let share = if let [a, b] = share[..] { [a, b] } else { FRAME };
        let place = |a: u64, n: u64| {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
            // SAFETY: new memory of this process, for good; none where something lies already.
            let p = unsafe { VirtualAlloc(a as _, n as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            (p as u64 == a).then_some(p as *mut u8)
        };
        core.start_frames(share[0], share[1], &gnm::frames::System { avoid: &|w| held.borrow_mut().push(Held::window(w)), place: &place });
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
    /// Pages in a run for a heap: the megabyte, the page in it (of the megabytes from there on, for larger blocks). Blocks of the card's kind stay within a stretch. `far`: blocks of a
    /// megabyte and more lie at the far end of the first so many megabytes, as long as there is room, each ending where the next of its heap begins: the small ones, which begin at the
    /// near end, then don't break up the space of the large ones, and a block of a megabyte and a page doesn't cost two. (8 MiB in one piece weren't there with 430 of 2,048 MiB
    /// free, in 2,029 megabytes with something in them, and the second range was shown for good, 2026-12-24.)
    fn find(&self, heap: u64, pages: u64, alignment: u64, stretch: usize, far: usize) -> Option<(usize, u64)> {
        let l = &self.0;
        if pages < 16 && alignment <= MIB {
            let run = ((1u32 << pages) - 1) as u16;
            let shared = l.iter().enumerate().filter(|m| m.1.heap == heap && m.1.used != 0).find_map(|(i, m)| (0..=16 - pages).find(|p| m.used & run << p == 0).map(|p| (i, p)));
            return shared.or_else(|| l.iter().position(|m| m.used == 0).map(|i| (i, 0)));
        }
        let n = pages.div_ceil(16) as usize;
        let step = (alignment / MIB).max(1) as usize;
        let mut end = far.min(l.len());
        let long = pages as usize;
        // (Every block asks for multiples of a megabyte, the unit the console's allocator gives addresses in: any page will do. More is meant.)
        if step == 1 {
            // (Where a block of its heap leaves pages free at the beginning of a megabyte: up to there.)
            for i in (0..end).rev().filter(|&i| l[i].used != 0 && l[i].heap == heap && l[i].used & 1 == 0) {
                let Some(from) = (i * 16 + l[i].used.trailing_zeros() as usize).checked_sub(long) else { continue };
                let k = from / 16;
                if k == i || l[k + 1..i].iter().all(|m| m.used == 0) && (l[k].used == 0 || l[k].heap == heap && l[k].used >> (from % 16) == 0) {
                    return Some((k, (from % 16) as u64));
                }
            }
        }
        while let Some(i) = end.checked_sub(n).map(|i| i / step * step) {
            match l[i..i + n].iter().position(|m| m.used != 0) {
                None if step == 1 => return Some((i, (n * 16 - long) as u64)),
                None => return Some((i, 0)),
                Some(k) => end = i + k,
            }
        }
        let mut i = far;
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
    if zone == 0 && i >= FIRST { MORE[(i - FIRST) / PER_STRETCH] + ((i - FIRST) % PER_STRETCH) as u64 * MIB } else if zone == 0 { START + i as u64 * MIB } else { CARD + (i / PER_STRETCH) as u64 * WINDOW + (i % PER_STRETCH) as u64 * MIB }
}
fn megabyte(a: u64) -> Option<(usize, usize)> {
    if (START..END).contains(&a) {
        return Some((0, ((a - START) / MIB) as usize));
    }
    if let Some(k) = further(a) {
        return Some((0, FIRST + k * PER_STRETCH + ((a - MORE[k]) / MIB) as usize));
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
    // (No block lies across the end of a range.)
    let found = l[zone].find(heap, pages, alignment, PER_STRETCH, if zone == 0 { FIRST } else { 0 });
    let near: Vec<u16> = if found.is_some_and(|f| f.0 < FIRST) { Vec::new() } else { l[0].0[..FIRST].iter().map(|m| m.used).collect() };
    let held = || [
        near.iter().map(|u| u.count_ones() as u64).sum::<u64>() * PAGE >> 20,
        near.iter().filter(|u| **u != 0).count() as u64,
        near.split(|u| *u != 0).map(|r| r.len() as u64).max().unwrap_or(0),
    ];
    let there = |i: usize| i < FIRST || more((i - FIRST) / PER_STRETCH, bytes, held);
    let (zone, first, page) = match found {
        Some((i, p)) if zone == 0 && there(i) || zone == 1 && backed(i / PER_STRETCH) && behind(&l[1], i, (p + pages).div_ceil(16) as usize) => (zone, i, p),
        _ => match l[0].find(heap, pages, alignment, PER_STRETCH, FIRST).filter(|f| there(f.0)) {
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
    match gnm::arena::stretch(core.g, &core.space, address(1, i * PER_STRETCH), STRETCH, gnm::space::Twin::Where(there), core.arena.spread()) {
        Ok(p) => {
            PARTS[i].set(p).ok();
            DONE.fetch_or(1 << i, Release);
            true
        }
        Err(e) => {
            crate::warn!("native: no video memory for the game's tables ({e}): the card reads them where they lie");
            false
        }
    }
}

/// For each stretch of the card's kind what sees to its memory, where only megabytes with something in them have any (`gnm::Arena::spread`).
static PARTS: [std::sync::OnceLock<Option<Arc<gnm::gpu::Parts>>>; ((CARD_END - CARD) / WINDOW) as usize] = [const { std::sync::OnceLock::new() }; _];
fn parts(i: usize) -> Option<&'static Arc<gnm::gpu::Parts>> {
    PARTS[i / PER_STRETCH].get()?.as_ref()
}
/// Megabytes that are empty from now on, by the count of `sync`: lists on their way may still read them.
static EMPTIED: Mutex<Vec<(u64, usize)>> = Mutex::new(Vec::new());
static SYNCED: AtomicU64 = AtomicU64::new(0);
/// Memory of the card's behind those of so many megabytes that had nothing in them so far.
fn behind(z: &Zone, first: usize, n: usize) -> bool {
    let Some(p) = parts(first) else { return true };
    let mut done = vec![];
    for i in (first..first + n).filter(|&i| z.0[i].used == 0) {
        let at = (i % PER_STRETCH) as u64 * MIB;
        match p.back(at, at + MIB) {
            Ok(new) => {
                done.push(at);
                let base = address(1, i / PER_STRETCH * PER_STRETCH);
                new.iter().for_each(|r| super::core().arena.zero(base + r.0, r.1 - r.0));
            }
            Err(e) => {
                crate::warn!("native: no video memory for the game's tables ({e}): the card reads them where they lie");
                done.iter().for_each(|&at| p.let_go(at, at + MIB));
                return false;
            }
        }
    }
    true
}
/// (Once a frame.) Megabytes emptied some frames ago need no memory.
fn empty() {
    let now = SYNCED.fetch_add(1, Relaxed);
    let mut l = EMPTIED.lock();
    l.retain(|&(then, i)| {
        let wait = then + 6 > now;
        if !wait && let Some(p) = parts(i) {
            let at = (i % PER_STRETCH) as u64 * MIB;
            p.let_go(at, at + MIB);
        }
        wait
    });
}

/// The pages taken of the card's kind once more, to be asked without a lock.
static TAKEN: [AtomicU16; (((CARD_END - CARD) / WINDOW) * (STRETCH / MIB)) as usize] = [const { AtomicU16::new(0) }; _];
/// Whether the game has memory at an address of its card's kind.
fn there(a: u64) -> bool {
    megabyte(a).is_some_and(|(z, i)| z == 1 && TAKEN[i].load(Relaxed) >> ((a % MIB) / PAGE) & 1 != 0)
}

/// The game has given addresses back, or filled those it had (`taken`).
pub fn note(a: u64, b: u64, taken: bool) {
    if !HELD.load(Relaxed) || a >= SEEN_END || b <= START {
        return;
    }
    let mut l = PLACES.lock();
    let mut p = a.next_multiple_of(PAGE);
    while p + PAGE <= b {
        if let Some((z, i)) = megabyte(p) {
            let was = l[z].0[i].used;
            if z == 1 && was == 0 && taken {
                behind(&l[1], i, 1);
            }
            let used = &mut l[z].0[i].used;
            let bit = 1 << ((p % MIB) / PAGE);
            *used = if taken { *used | bit } else { *used & !bit };
            if z == 1 {
                TAKEN[i].store(*used, Relaxed);
                if was != 0 && *used == 0 {
                    EMPTIED.lock().push((SYNCED.load(Relaxed), i));
                }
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

/// At its start the engine maps all its free pages as one block of almost 4 GiB; from then on it gives them out one by one, at other addresses, and never looks at them there. So
/// the system isn't asked for memory for them (it promised up to 4 GB nobody used); should one be touched all the same, it comes then (`touched`). Whether this is that block.
pub fn idle(a: u64, bytes: u64) -> bool {
    if !HELD.load(Relaxed) || a < ELSEWHERE || bytes < 2 << 30 {
        return false;
    }
    IDLE[0].store(a, Relaxed);
    IDLE[1].store(a + bytes, Relaxed);
    true
}
static IDLE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A fault at an address: a page given back by `done_with`, or never had (`idle`), comes, empty. False: it isn't one.
pub fn touched(a: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualAlloc, VirtualQuery};
    let given = (STREAMED..ELSEWHERE).contains(&a) && GIVEN.load(Relaxed) != 0;
    if !HELD.load(Relaxed) || !given && !(IDLE[0].load(Relaxed)..IDLE[1].load(Relaxed)).contains(&a) {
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

/// Which of the engine's heaps holds how much of the ranges the card sees (`native memory`).
pub fn whose() {
    let mut by = std::collections::BTreeMap::<(usize, u64), (u64, u64)>::new();
    for (z, zone) in PLACES.lock().iter().enumerate() {
        for m in zone.0.iter().filter(|m| m.used != 0 && m.heap != u64::MAX) {
            let x = by.entry((z, m.heap)).or_default();
            *x = (x.0 + 1, x.1 + m.used.count_ones() as u64);
        }
    }
    let mut l: Vec<_> = by.into_iter().collect();
    l.sort_by_key(|x| std::cmp::Reverse(x.1.1));
    for ((z, heap), (megabytes, pages)) in l {
        let name = if heap > 0x1_0000 {
            // SAFETY: a heap object of the engine's: its name, or none.
            let n = unsafe { rd::<u64>(heap + 0x10) };
            if n == 0 { String::new() } else { unsafe { std::ffi::CStr::from_ptr(n as *const _) }.to_string_lossy().into_owned() }
        } else {
            "no heap".into()
        };
        crate::info!("native:   {} {name}: {:.1} MiB in {megabytes} megabytes", ["the processor's kind,", "the card's kind,"][z], pages as f64 * PAGE as f64 / MIB as f64);
    }
}

/// Pages copied once more because the processor wrote into them while they were copied; those of them that had been caught in the middle.
static AGAIN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub fn again() -> [u64; 2] {
    AGAIN.each_ref().map(|a| a.swap(0, Relaxed))
}
/// What asking and copying took since the last look (`native sync tell`): calls, all of it and the asking alone in ns, bytes asked about.
static TOOK: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub fn tell_sync() {
    let [n, all, asking, bytes] = TOOK.each_ref().map(|a| a.swap(0, Relaxed));
    let n = n.max(1) as f64;
    crate::info!("native: what the processor wrote: {:.3} ms a frame, {:.3} of it asking the system about {:.0} MiB", all as f64 / n / 1e6, asking as f64 / n / 1e6, bytes as f64 / MIB as f64 / n);
}
/// The pieces of a stretch that are in use, (first MiB, the one after the last); small holes belong to them. `whole`: from the first to the last at once.
fn used(part: &[Megabyte], whole: bool) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut at = 0;
    std::iter::from_fn(move || {
        let lo = at + part.get(at..)?.iter().position(|m| m.used != 0)?;
        let hi = if whole {
            part.iter().rposition(|m| m.used != 0)? + 1
        } else {
            let (mut hi, mut free) = (lo + 1, 0);
            for (i, m) in part.iter().enumerate().skip(lo + 1) {
                free = if m.used != 0 { 0 } else { free + 1 };
                if free > 2 {
                    break;
                }
                if free == 0 {
                    hi = i + 1;
                }
            }
            hi
        };
        at = hi;
        Some((lo, hi))
    })
}
/// Pieces of stretches (the stretch's number, address, bytes, in order) brought together to fewer: what lies between two of them, if it isn't much, is asked about as well.
fn together(l: impl Iterator<Item = (usize, u64, u64)>) -> Vec<(usize, u64, u64)> {
    let mut out: Vec<(usize, u64, u64)> = vec![];
    for (s, p, n) in l {
        match out.last_mut().filter(|x| x.0 == s && p >= x.1 && p <= x.1 + x.2 + MIB / 4) {
            Some(x) => x.2 = x.2.max(p + n - x.1),
            None => out.push((s, p, n)),
        }
    }
    out
}
/// `native sync whole|pieces`, to compare.
pub static WHOLE: AtomicBool = AtomicBool::new(false);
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
    type Kept = (Vec<usize>, Vec<(u64, u64, Arc<gnm::gpu::Buffer>, u64, usize)>);
    static KEPT: Mutex<Kept> = Mutex::new((Vec::new(), Vec::new()));
    let mut kept = KEPT.lock();
    empty();
    let (pages, pieces) = &mut *kept;
    pages.resize((STRETCH / 4096) as usize, 0);
    pieces.clear();
    let core = super::core();
    let begun = std::time::Instant::now();
    let mut asking = 0u64;
    // (Held: nothing is given back while it is copied.)
    let l = PLACES.lock();
    for turn in 0..if TWICE.load(Relaxed) { 4 } else { 1 } {
        let mut any = false;
        // (Asking takes as long as what is asked about is large, 3 us a MiB and more: only about what is in use, and the times after the first only about what was
        // copied. What else was written meanwhile is asked about next frame.)
        let whole = WHOLE.load(Relaxed);
        let ranges: Vec<(usize, u64, u64)> = if turn == 0 || whole {
            l[1].0.chunks(PER_STRETCH).enumerate().flat_map(|(s, part)| used(part, whole).map(move |(lo, hi)| (s, address(1, s * PER_STRETCH + lo), (hi - lo) as u64 * MIB))).collect()
        } else {
            together(pieces.iter().map(|p| (p.4, p.0, p.1)))
        };
        for (s, from, n) in ranges {
            let part = &l[1].0[s * PER_STRETCH..((s + 1) * PER_STRETCH).min(l[1].0.len())];
            let (mut count, mut size) = (pages.len(), 0u32);
            let t = std::time::Instant::now();
            // SAFETY: a part of the range reserved with write watching; the list is as long as it says.
            let r = unsafe { GetWriteWatch(1, from as _, n as usize, pages.as_mut_ptr() as *mut _, &mut count, &mut size) };
            asking += t.elapsed().as_nanos() as u64;
            TOOK[3].fetch_add(n, Relaxed);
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
                        if let Some((at, _, b, o, _)) = first {
                            // SAFETY: the piece's own part of the staging memory; the card fetches it only after the lists of this frame are handed over.
                            let copy = unsafe { std::slice::from_raw_parts_mut(b.ptr().add((o + (p - at)) as usize), data.len()) };
                            AGAIN[0].fetch_add(1, Relaxed);
                            if copy != data {
                                AGAIN[1].fetch_add(1, Relaxed);
                                copy.copy_from_slice(data);
                            }
                        } else {
                            match core.arena.lay(p, data) {
                                Ok((b, o)) => pieces.push((p, end - p, b, o, s)),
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
    TOOK[0].fetch_add(1, Relaxed);
    TOOK[1].fetch_add(begun.elapsed().as_nanos() as u64, Relaxed);
    TOOK[2].fetch_add(asking, Relaxed);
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

/// So many frames more note who asks for memory to tell the card things in, and how much (`native pieces [frames]`).
pub static PIECES: AtomicU32 = AtomicU32::new(0);
/// By the callers in the game's code: how often, how many bytes, one of the pieces.
#[allow(clippy::type_complexity)]
static ASKED: Mutex<Option<std::collections::HashMap<Vec<u64>, (u64, u64, u64)>>> = Mutex::new(None);
fn piece(bytes: u64, at: u64) {
    let who = super::patch::callers(6);
    let mut g = ASKED.lock();
    let e = g.get_or_insert_with(Default::default).entry(who).or_default();
    *e = (e.0 + 1, e.1 + bytes, at);
}
/// Once a frame: says what the frames noted came to.
pub fn pieces_frame() {
    static FRAMES: AtomicU32 = AtomicU32::new(0);
    let left = PIECES.load(Relaxed);
    if left == 0 {
        return;
    }
    let n = FRAMES.fetch_add(1, Relaxed) + 1;
    PIECES.store(left - 1, Relaxed);
    if left > 1 {
        return;
    }
    FRAMES.store(0, Relaxed);
    let mut l: Vec<_> = ASKED.lock().take().unwrap_or_default().into_iter().collect();
    l.sort_by_key(|x| std::cmp::Reverse(x.1.1));
    let all: u64 = l.iter().map(|x| x.1.1).sum();
    crate::info!("native: told a frame, the mean of {n}: {} KiB", all / n as u64 >> 10);
    for (who, (k, b, at)) in l.iter().take(24) {
        crate::info!("native: told a frame: {:7.1} KiB in {:5.1} pieces by {} (one at {at:#x})", *b as f64 / n as f64 / 1024.0, *k as f64 / n as f64, who.iter().map(|a| format!("{a:x}")).collect::<Vec<_>>().join(" < "));
    }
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
            if PIECES.load(Relaxed) != 0 {
                piece(bytes, a);
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// What the system is asked about: runs of megabytes in use, holes of one or two among them; or from the first to the last.
    #[test]
    fn asked() {
        let l: Vec<Megabyte> = [0, 1, 1, 0, 0, 7, 0, 0, 0, 1, 0].into_iter().map(|used| Megabyte { heap: 0, used }).collect();
        assert_eq!(used(&l, false).collect::<Vec<_>>(), [(1, 6), (9, 10)]);
        assert_eq!(used(&l, true).collect::<Vec<_>>(), [(1, 10)]);
        assert_eq!(used(&l[..1], false).count(), 0);
        let near = together([(0, MIB, 4096), (0, MIB + 8192, 4096), (0, 3 * MIB, 4096), (1, 3 * MIB + 4096, 4096)].into_iter());
        assert_eq!(near, [(0, MIB, 12288), (0, 3 * MIB, 4096), (1, 3 * MIB + 4096, 4096)]);
    }

    /// Small blocks at the near end, sharing megabytes by heap, large ones at the far end; behind it when there is no room.
    #[test]
    fn places() {
        let mut z = Zone::new(64);
        let take = |z: &mut Zone, heap: u64, pages: u64, align: u64| {
            let f = z.find(heap, pages, align, 32, 32)?;
            (f.1..f.1 + pages).for_each(|p| {
                let m = &mut z.0[f.0 + (p / 16) as usize];
                (m.heap, m.used) = (heap, m.used | 1 << (p % 16));
            });
            Some(f)
        };
        assert_eq!(take(&mut z, 1, 3, PAGE), Some((0, 0)));
        assert_eq!(take(&mut z, 1, 5, PAGE), Some((0, 3)));
        assert_eq!(take(&mut z, 2, 1, PAGE), Some((1, 0)));
        // 40 pages: up to the end, eight pages of the first megabyte stay free; the next of its heap goes on there, another heap's doesn't.
        assert_eq!(take(&mut z, 2, 40, PAGE), Some((29, 8)));
        assert_eq!(take(&mut z, 2, 17, PAGE), Some((28, 7)));
        assert_eq!(take(&mut z, 3, 17, PAGE), Some((26, 15)));
        // (What the large ones left of their megabytes serves the small ones of their heap.)
        z.0[1].used = 0xFFFF;
        assert_eq!(take(&mut z, 2, 7, PAGE), Some((28, 0)));
        // (Its end in what the block of its heap left. 8 MiB at multiples of 8 MiB.)
        assert_eq!(take(&mut z, 3, 20, MIB), Some((25, 11)));
        assert_eq!(take(&mut z, 3, 128, 8 * MIB), Some((16, 0)));
        assert_eq!(take(&mut z, 3, 16 * 14, PAGE), Some((2, 0)));
        // One megabyte is free among the first 32.
        assert_eq!(take(&mut z, 4, 96, PAGE), Some((32, 0)));
        assert_eq!(take(&mut z, 4, 16 * 27, PAGE), None);
    }

    /// Many blocks taken and given back in turn: none lies on another, each at its multiple, and no megabyte has two heaps.
    #[test]
    fn places_at_random() {
        let mut z = Zone::new(256);
        let (mut r, mut there) = (1u64, Vec::<(usize, u64, u64)>::new());
        let mut next = move |n: u64| {
            r = r.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            (r >> 33) % n
        };
        for _ in 0..20_000 {
            if there.len() > 60 || next(3) == 0 && !there.is_empty() {
                let (at, pages, _) = there.swap_remove(next(there.len() as u64) as usize);
                (at..at + pages as usize).for_each(|p| z.0[p / 16].used &= !(1 << (p % 16)));
                continue;
            }
            let (heap, pages, align) = (next(4) + 1, if next(2) == 0 { next(15) + 1 } else { next(70) + 1 }, [PAGE, PAGE, 4 * PAGE, MIB, 4 * MIB][next(5) as usize]);
            let Some((m, p)) = z.find(heap, pages, align, 128, 128) else { continue };
            let at = m * 16 + p as usize;
            assert!(align <= MIB || (at as u64 * PAGE) % align == 0, "{pages} pages at {at}, multiples of {align}");
            for p in at..at + pages as usize {
                let m = &mut z.0[p / 16];
                assert!(m.used & 1 << (p % 16) == 0 && (m.used == 0 || m.heap == heap), "{pages} pages at {at}");
                (m.heap, m.used) = (heap, m.used | 1 << (p % 16));
            }
            there.push((at, pages, heap));
        }
    }
}
