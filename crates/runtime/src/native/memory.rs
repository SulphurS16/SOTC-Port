//! The game's memory as the card sees it: one range stays committed for good and is shown to the card as it lies; every
//! block the game's page allocator hands out is placed in it. (The first step; what only the card uses moves to its own
//! memory next, PLAN.md 2.)
//!
//! The allocator keeps one heap number for each megabyte of addresses, so on the console a single page of 64 KiB takes a whole
//! megabyte of them. Here the pages of one heap share megabytes: addresses and memory are the same thing for us.

use super::patch::own;
use parking_lot::Mutex;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering::*};

pub const START: u64 = 0x10_0000_0000;
pub const END: u64 = 0x11_8000_0000;
/// Where the ranges of streamed textures go: only the processor reads them (the card has textures of its own).
const STREAMED: u64 = 0x20_0000_0000;
/// One buffer of the card for each of these.
const WINDOW: u64 = 1 << 32;
const MIB: u64 = 1 << 20;
const PAGE: u64 = 64 << 10;

static HELD: AtomicBool = AtomicBool::new(false);

/// Commits the range and shows it to the card. Before anything of the game runs: the memory must not be written meanwhile.
pub fn hold(core: &'static gnm::Core) -> Result<(), String> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
    let t = std::time::Instant::now();
    let mut a = START;
    while a < END {
        let n = WINDOW.min(END - a);
        // SAFETY: the range is reserved by `mem::reserve_guest_range`, nothing lies in it yet.
        let p = unsafe { VirtualAlloc(a as _, n as usize, MEM_COMMIT, PAGE_READWRITE) };
        if p.is_null() {
            return Err(format!("{} GiB of memory for the game can't be had ({})", (END - START) >> 30, std::io::Error::last_os_error()));
        }
        // SAFETY: committed above, and never given back.
        let b = unsafe { core.g.import(a as *mut u8, n) }?;
        core.space.add(a, b);
        a += n;
    }
    *PLACES.lock() = vec![Megabyte { heap: 0, used: 0 }; ((END - START) / MIB) as usize];
    HELD.store(true, Release);
    crate::info!("native: {} MiB of the game's memory shown to the card in {} ms", (END - START) >> 20, t.elapsed().as_millis());
    Ok(())
}

/// The parts of [a, a + n) that are the process's to commit, protect and give back as ever: those outside the held range.
pub fn outside(a: u64, n: u64) -> Option<(u64, u64)> {
    if !HELD.load(Relaxed) || a + n <= START || a >= END {
        return Some((a, n));
    }
    // (Nothing of the game's lies across the start.)
    (a + n > END).then(|| (END, a + n - END))
}

/// Clears what of [a, a + n) lies in the held range.
pub fn zero(a: u64, n: u64) {
    if HELD.load(Relaxed) && a >= START && a < END {
        // SAFETY: committed for good, and the game has just been given it anew.
        unsafe { std::ptr::write_bytes(a as *mut u8, 0, n.min(END - a) as usize) };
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
static PLACES: Mutex<Vec<Megabyte>> = Mutex::new(Vec::new());

thread_local! {
    /// For whom the page allocator asks for addresses now: the heap, and whether it is a range to be filled bit by bit.
    static ASKING: Cell<(u64, bool)> = const { Cell::new((0, false)) };
}

/// Addresses for something new of the game's: `Err` is where to look for free ones as usual.
pub fn place(bytes: u64, alignment: u64) -> Result<u64, Option<u64>> {
    if !HELD.load(Relaxed) {
        return Err(None);
    }
    let (heap, range) = ASKING.get();
    if range {
        return Err(Some(STREAMED));
    }
    let mut l = PLACES.lock();
    let pages = bytes.div_ceil(PAGE);
    let heap = heap.max(1);
    let found = if pages < 16 && alignment <= MIB {
        let run = ((1u32 << pages) - 1) as u16;
        let shared = l.iter().enumerate().filter(|m| m.1.heap == heap && m.1.used != 0).find_map(|(i, m)| (0..=16 - pages).find(|p| m.used & run << p == 0).map(|p| (i, p)));
        shared.or_else(|| l.iter().position(|m| m.used == 0).map(|i| (i, 0)))
    } else {
        let n = (bytes.div_ceil(MIB)) as usize;
        let step = (alignment / MIB).max(1) as usize;
        let mut i = 0;
        loop {
            if i + n > l.len() {
                break None;
            }
            match l[i..i + n].iter().rposition(|m| m.used != 0) {
                None => break Some((i, 0)),
                Some(k) => i = (i + k + 1).next_multiple_of(step),
            }
        }
    };
    let Some((first, page)) = found else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            crate::error!("native: no place for {} KiB in the memory the card is shown", bytes >> 10);
        }
        return Err(Some(END));
    };
    for p in page..page + pages {
        let m = &mut l[first + (p / 16) as usize];
        m.heap = heap;
        m.used |= 1 << (p % 16);
    }
    Ok(START + first as u64 * MIB + page * PAGE)
}

/// The game has given addresses back, or filled those it had (`taken`).
pub fn note(a: u64, b: u64, taken: bool) {
    if !HELD.load(Relaxed) || a >= END || b <= START {
        return;
    }
    let mut l = PLACES.lock();
    for p in (a.max(START) - START).div_ceil(PAGE)..(b.min(END) - START) / PAGE {
        let used = &mut l[(p / 16) as usize].used;
        *used = if taken { *used | 1 << (p % 16) } else { *used & !(1 << (p % 16)) };
    }
}

own! {
    pages(also): 0x19e00, fn(u64, u64, u64, u64, u32, u32, u32) -> u64, pages;
}
/// The page allocator's one function that asks for addresses and memory; mode 1 only reserves a range.
extern "sysv64" fn pages(heap: u64, block: u64, address: u64, bytes: u64, mode: u32, alignment: u32, kind: u32) -> u64 {
    let before = ASKING.replace((heap, mode == 1));
    let r = own::pages().map_or(0, |f| f(heap, block, address, bytes, mode, alignment, kind));
    ASKING.set(before);
    r
}
