//! Guest virtual memory.
//!
//! The PS4 address range used by the guest is reserved once in the host process
//! and pages are committed/decommitted at 4 KiB granularity inside it, so guest
//! pointers are host pointers. A VMA map mirrors what the guest has mapped, and a
//! separate allocator models PS4 "direct memory" (physical) ranges.
//!
//! Limitation (reported, never silent): mapping the same direct-memory range at
//! two virtual addresses (aliasing) is not shared; it is detected and logged.

use parking_lot::{Mutex, RwLock};
use std::collections::BTreeMap;
use windows_sys::Win32::System::Memory::*;

pub const GUEST_BASE: u64 = 0x4_0000_0000; // 16 GiB
pub const GUEST_END: u64 = 0x100_0000_0000; // 1 TiB
/// Low window for the title's module images. On the PS4 the executable is loaded at
/// 0x400000; Shadow of the Colossus' engine stores pointers below its heap base
/// (0x10_0000_0000) as raw 31-bit values, so its static data must lie below 2 GiB.
pub const LOW_BASE: u64 = 0x6000_0000;
/// (Ends below the KUSER_SHARED_DATA page Windows maps at 0x7FFE0000 in every process.)
pub const LOW_END: u64 = 0x7FFE_0000;
pub const MODULE_BASE: u64 = LOW_BASE;
pub const MODULE_END: u64 = LOW_END;
pub const MMAP_BASE: u64 = 0x10_0000_0000; // default search start for guest mappings
pub const INTERNAL_BASE: u64 = 0x4_0000_0000; // runtime-owned guest-visible memory
pub const INTERNAL_END: u64 = 0x8_0000_0000;

/// Whether [addr, addr+len) lies in guest memory (the low module window or the main range).
#[inline]
pub fn is_guest(addr: u64, len: u64) -> bool {
    let Some(end) = addr.checked_add(len) else { return false };
    (addr >= GUEST_BASE && end <= GUEST_END) || (addr >= LOW_BASE && end <= LOW_END)
}
/// Whether [addr, addr+len) is committed, readable host memory (guest memory
/// or not: guest thread stacks are host allocations). For pointers inside
/// structures the title passes, before following them. Slow on guest memory:
/// about 2 to 3 ms a call in a running game (`jobdump`, 2026-12-22: one call
/// per field made a dump take 13 s), so check a structure once, not each read.
pub fn readable(addr: u64, len: u64) -> bool {
    let Some(end) = addr.checked_add(len) else { return false };
    if addr < 0x10000 {
        return false;
    }
    let mut a = addr;
    while a < end.max(addr + 1) {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(a as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            return false;
        }
        if mbi.State != MEM_COMMIT || mbi.Protect == 0 || mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0 {
            return false;
        }
        a = mbi.BaseAddress as u64 + mbi.RegionSize as u64;
    }
    true
}
pub const PAGE: u64 = 0x4000; // PS4 page size
/// Direct memory available to the title (a PS4's), plus what a title patch
/// adds before the title runs (`add_dmem`).
const DMEM_BASE: u64 = 5056 << 20;
static DMEM_EXTRA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn dmem_size() -> u64 {
    DMEM_BASE + DMEM_EXTRA.load(std::sync::atomic::Ordering::Relaxed)
}

/// More direct memory for the title (title patches at load: e.g. the PS4
/// Pro's larger graphics heap).
pub fn add_dmem(bytes: u64) {
    DMEM_EXTRA.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
}

pub const PROT_CPU_READ: u32 = 0x1;
pub const PROT_CPU_WRITE: u32 = 0x2;
pub const PROT_CPU_EXEC: u32 = 0x4;
pub const PROT_GPU_READ: u32 = 0x10;
pub const PROT_GPU_WRITE: u32 = 0x20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmaKind {
    Reserved,
    Direct,
    Flexible,
    Module,
    Internal,
}

#[derive(Clone, Debug)]
pub struct Vma {
    pub start: u64,
    pub size: u64,
    pub kind: VmaKind,
    pub prot: u32,
    pub phys: u64,
    pub mtype: i32,
    pub name: String,
}

impl Vma {
    pub fn end(&self) -> u64 {
        self.start + self.size
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DmemBlock {
    pub size: u64,
    pub mtype: i32,
}

pub struct MemState {
    pub vmas: BTreeMap<u64, Vma>,
    pub dmem: BTreeMap<u64, DmemBlock>,
    pub flexible_used: u64,
    internal_cursor: u64,
    /// The direct mappings by physical range: (physical start, VA start) ->
    /// physical end. `map`'s aliasing check looks here instead of going over
    /// every mapping (`tune alias_index`): that pass ran under the mappings
    /// held alone for each direct map -- tens of thousands of mappings, the
    /// title maps its memory in 64 KiB pieces -- and was most of the title's
    /// slow `sceKernelBatchMap` calls while riding (2.4 of 3.1 s over a
    /// flight leg, run 20261108-024638), with every lookup waiting behind it.
    dphys: BTreeMap<(u64, u64), u64>,
}

/// Incremented whenever guest mappings change (GPU zero-copy imports of guest
/// memory are revalidated against it).
pub static MAP_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Guest ranges whose mappings changed since the renderer last looked
/// (`take_map_changes`): its VRAM copies of them are stale. Collapses to the
/// whole address space when too many accumulate.
static MAP_CHANGES: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The latest mapping changes with the generation each made (`MAP_GEN`
/// changes under its lock): caches keyed by the generation stay valid for
/// ranges no later change touched (`unchanged_since`).
static MAP_LOG: Mutex<std::collections::VecDeque<(u64, u64, u64)>> = Mutex::new(std::collections::VecDeque::new());
const MAP_LOG_LEN: usize = 256;

/// Whether no mapping change after generation `since` touched [lo, hi):
/// the current generation when so, None when one did or the log no longer
/// reaches back that far.
pub fn unchanged_since(since: u64, lo: u64, hi: u64) -> Option<u64> {
    let log = MAP_LOG.lock();
    let now = MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
    if log.front().is_none_or(|e| e.0 > since + 1) && now != since {
        return None;
    }
    log.iter().filter(|e| e.0 > since).all(|&(_, a, b)| b <= lo || hi <= a).then_some(now)
}

fn note_map_change(start: u64, end: u64) {
    {
        let mut log = MAP_LOG.lock();
        let g = MAP_GEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        if log.len() >= MAP_LOG_LEN {
            log.pop_front();
        }
        log.push_back((g, start, end));
    }
    let mut c = MAP_CHANGES.lock();
    if c.len() >= 1024 {
        c.clear();
        c.push((0, u64::MAX));
    } else if c.first() != Some(&(0, u64::MAX)) {
        c.push((start, end));
    }
}

pub fn take_map_changes() -> Vec<(u64, u64)> {
    std::mem::take(&mut *MAP_CHANGES.lock())
}

/// The guest mappings. Readers (lookups, and the copies to and from guest
/// memory that hold the mappings stable while they run) share it; mapping,
/// unmapping and protection changes take it alone. As one mutex, the copy
/// thread's ~75,000 guest reads a second held it for their copies and the
/// completion thread's write-backs and the title's protection queries waited
/// behind them (Sentinel Tower: 12% and 6.5% of those threads' time).
pub static MEM: RwLock<MemState> = RwLock::new(MemState {
    vmas: BTreeMap::new(),
    dmem: BTreeMap::new(),
    dphys: BTreeMap::new(),
    flexible_used: 0,
    internal_cursor: INTERNAL_BASE,
});

/// A shared hold of the guest mappings, for lookups and the copies that need
/// them stable (`tune mem_shared 0`: held alone, as the mutex it was).
pub enum MapRead {
    Shared(parking_lot::RwLockReadGuard<'static, MemState>),
    Alone(parking_lot::RwLockWriteGuard<'static, MemState>),
}

impl std::ops::Deref for MapRead {
    type Target = MemState;
    fn deref(&self) -> &MemState {
        match self {
            MapRead::Shared(g) => g,
            MapRead::Alone(g) => g,
        }
    }
}

pub fn map_read() -> MapRead {
    if crate::tune::get(crate::tune::MEM_SHARED) != 0 {
        MapRead::Shared(MEM.read())
    } else {
        MapRead::Alone(MEM.write())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemError {
    NoSpace,
    Invalid,
    Busy,
    HostFailure(u32),
}

pub fn align_up(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { (v + a - 1) & !(a - 1) }
}
pub fn align_down(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { v & !(a - 1) }
}

pub fn win_prot(prot: u32) -> u32 {
    let cpu = prot & 7;
    let gpu_rw = prot & (PROT_GPU_READ | PROT_GPU_WRITE) != 0;
    let exec = cpu & PROT_CPU_EXEC != 0;
    let write = cpu & PROT_CPU_WRITE != 0 || gpu_rw;
    let read = cpu != 0 || gpu_rw;
    match (read, write, exec) {
        (_, true, true) => PAGE_EXECUTE_READWRITE,
        (_, false, true) => PAGE_EXECUTE_READ,
        (_, true, false) => PAGE_READWRITE,
        (true, false, false) => PAGE_READONLY,
        (false, false, false) => PAGE_NOACCESS,
    }
}

fn last_error() -> u32 {
    unsafe { windows_sys::Win32::Foundation::GetLastError() }
}

/// The guest range is reserved with write watching (see `harvest_writes`).
pub static WRITE_WATCH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
const MEM_WRITE_WATCH: u32 = 0x0020_0000;
const WRITE_WATCH_FLAG_RESET: u32 = 1;

/// Reserves the whole guest range. Must run before anything else allocates widely.
/// With write watching (default; SOTC_WRITE_WATCH=0 disables it) the OS records
/// written pages, which lets the renderer skip re-validating unchanged textures.
pub fn reserve_guest_range() -> Result<(), String> {
    let size = (GUEST_END - GUEST_BASE) as usize;
    let mut p = std::ptr::null_mut();
    // (The native renderer is told of what changes, and watches nothing.)
    if !crate::native::on() && std::env::var("SOTC_WRITE_WATCH").map(|v| v != "0").unwrap_or(true) {
        p = unsafe { VirtualAlloc(GUEST_BASE as _, size, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_NOACCESS) };
        if p.is_null() {
            crate::warn!("guest range: write watching unavailable (error {}); textures are validated by hashing", last_error());
        } else {
            WRITE_WATCH.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    if p.is_null() {
        p = unsafe { VirtualAlloc(GUEST_BASE as _, size, MEM_RESERVE, PAGE_NOACCESS) };
        // (For the native renderer in three parts: the middle one, where memory of the card's kind goes, is watched.)
        if !p.is_null() && crate::native::on() {
            use crate::native::memory::{CARD, CARD_END};
            for (a, b, watch) in [(GUEST_BASE, CARD, 0), (CARD, CARD_END, MEM_WRITE_WATCH), (CARD_END, GUEST_END, 0)] {
                if a == GUEST_BASE {
                    unsafe { VirtualFree(p, 0, MEM_RELEASE) };
                }
                if unsafe { VirtualAlloc(a as _, (b - a) as usize, MEM_RESERVE | watch, PAGE_NOACCESS) }.is_null() {
                    return Err(format!("reserving {a:#x}-{b:#x} failed (error {})", last_error()));
                }
            }
        }
    }
    if !p.is_null() {
        // The module window, with the same write-watch mode as the main range.
        let flags = if WRITE_WATCH.load(std::sync::atomic::Ordering::Relaxed) { MEM_RESERVE | MEM_WRITE_WATCH } else { MEM_RESERVE };
        let lp = unsafe { VirtualAlloc(LOW_BASE as _, (LOW_END - LOW_BASE) as usize, flags, PAGE_NOACCESS) };
        if lp.is_null() {
            let err = last_error();
            return Err(format!("reserving the module window {LOW_BASE:#x}-{LOW_END:#x} failed (error {err}): {}", occupied(LOW_BASE, LOW_END)));
        }
    }
    if p.is_null() {
        let err = last_error();
        return Err(format!("reserving guest range failed (error {err}); occupied: {}", occupied(GUEST_BASE, GUEST_END)));
    }
    Ok(())
}

/// What occupies [lo, hi) (diagnostics for a failed reservation).
fn occupied(lo: u64, hi: u64) -> String {
    {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let mut addr = lo;
        let mut busy = Vec::new();
        while addr < hi {
            let n = unsafe { VirtualQuery(addr as _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
            if n == 0 {
                break;
            }
            if info.State != MEM_FREE {
                busy.push(format!("{:#x}+{:#x}", info.BaseAddress as u64, info.RegionSize));
            }
            addr = info.BaseAddress as u64 + info.RegionSize as u64;
        }
        format!("{busy:?}")
    }
}

/// Appends to `out` the host pages (4 KiB) of [addr, addr+len) written since
/// they were last collected, and resets their write-watch state. False when
/// write watching is unavailable or the query failed (callers must then
/// assume the range was written). `buf` is scratch space.
/// Write-watch queries and pages queried (SOTC_PERF).
pub static HARVESTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static HARVEST_PAGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Pages the harvests found written, and pages `reset_write_watch` reset
/// (host writes forgotten): each was armed again, and the next write to it
/// traps into the kernel -- 0.48 us a page against 0.008 without the write
/// watch, no page fault counted (`sotc --fault-bench`, 2026-11-12). Taken
/// by the per-second report.
pub static WW_FOUND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WW_RESET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Time spent in GetWriteWatch (ns).
pub static HARVEST_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// GetWriteWatch calls of 200 us and more, of 1 ms and more, and the time
/// those took (ns) (SOTC_PERF; the first slow ones are logged); then
/// harvests that waited 100 us or more for the harvest locks and the time
/// they waited (ns); the slow calls' own CPU (TSC ticks, `tune ww_cycles`).
pub static HARVEST_SLOW: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// This thread's CPU so far in TSC ticks (QueryThreadCycleTime): beside the
/// wall time it tells a kernel call that worked from one that waited (for a
/// lock in the kernel, or for a processor).
pub fn thread_cycles() -> u64 {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    let mut c = 0u64;
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
    c
}

/// TSC ticks as ms.
pub fn ticks_ms(t: u64) -> f64 {
    t as f64 * 1e3 / crate::hle::kernel::time::tsc_hz_or(2_592_000_000).max(1) as f64
}

/// Held while host code writes guest memory and then forgets those writes
/// (`reset_write_watch`), so a harvest never sees the writes alone (`tune
/// ww_filter 0`; `FORGETTING` gives that guarantee without it).
pub static WRITE_WATCH_LOCK: Mutex<()> = Mutex::new(());
/// Guest ranges host code is writing and will then forget
/// (`reset_write_watch`): harvests leave out the pages wholly inside them, so
/// a query between such a write and its reset does not report it. Harvests
/// hold it around their query (an entry is removed only after its reset,
/// never between a query and its filtering); writers to add and remove.
static FORGETTING: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Host code is about to write guest [addr, addr+len) and then forget the
/// writes (`reset_write_watch`, then `forget_end`).
pub fn forget_begin(addr: u64, len: u64) {
    FORGETTING.lock().push((addr, addr + len));
}

/// The writes registered by `forget_begin(addr, len)` are forgotten.
pub fn forget_end(addr: u64, len: u64) {
    let mut g = FORGETTING.lock();
    if let Some(i) = g.iter().position(|&r| r == (addr, addr + len)) {
        g.swap_remove(i);
    }
}
/// Held around a harvest's write-watch query only: the same guarantee for
/// writers that must not wait for `WRITE_WATCH_LOCK` (lazy write-back
/// readbacks run in faults, possibly taken while the memory map lock is
/// held, which `WRITE_WATCH_LOCK` holders may wait for). Nothing is locked
/// while it is held.
pub static HARVEST_LOCK: Mutex<()> = Mutex::new(());

/// The OS threads holding `HARVEST_LOCK` and `FORGETTING` for a harvest (0:
/// none), for stall reports: a graphics CP hung waiting in a harvest, the
/// holder unknown (LOG 2026-11-09).
pub static HARVEST_HOLDER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
pub static FORGETTING_HOLDER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Per harvest lock (0 `HARVEST_LOCK`, 1 `FORGETTING` as harvests take it):
/// takes, releases, the OS threads that took and released it last -- for
/// stall reports: the graphics CP and the ring copier both parked on
/// `HARVEST_LOCK` with no holder noted (run 20261110-011043, LOG 2026-11-10).
pub static LOCK_TAKES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
pub static LOCK_GIVES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
pub static LOCK_LAST: [std::sync::atomic::AtomicU32; 2] = [const { std::sync::atomic::AtomicU32::new(0) }; 2];
pub static LOCK_LAST_GIVE: [std::sync::atomic::AtomicU32; 2] = [const { std::sync::atomic::AtomicU32::new(0) }; 2];

/// The harvest locks' counts for a stall report (`LOCK_TAKES`).
pub fn harvest_locks_report() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let name = |tid: u32| crate::thread::host_threads().into_iter().find(|t| t.1 == tid).map_or_else(|| format!("{tid}"), |t| format!("{tid} {}", t.0));
    ["HARVEST_LOCK", "FORGETTING (harvests)"]
        .iter()
        .enumerate()
        .map(|(i, n)| format!("{n}: taken {} times, released {}; last taken by {}, last released by {}", LOCK_TAKES[i].load(Relaxed), LOCK_GIVES[i].load(Relaxed), name(LOCK_LAST[i].load(Relaxed)), name(LOCK_LAST_GIVE[i].load(Relaxed))))
        .collect::<Vec<_>>()
        .join("; ")
}

/// Whether `HARVEST_LOCK` was taken more often than released (held now).
pub fn harvest_lock_held() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    LOCK_TAKES[0].load(Relaxed) != LOCK_GIVES[0].load(Relaxed)
}

/// A lock guard whose holder is noted in an atomic until it is dropped.
pub struct Noted<'a, T> {
    guard: parking_lot::MutexGuard<'a, T>,
    holder: &'static std::sync::atomic::AtomicU32,
    idx: usize,
}

impl<T> std::ops::Deref for Noted<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<T> Drop for Noted<'_, T> {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        self.holder.store(0, Relaxed);
        LOCK_LAST_GIVE[self.idx].store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, Relaxed);
        LOCK_GIVES[self.idx].fetch_add(1, Relaxed);
    }
}

fn noted<'a, T>(guard: parking_lot::MutexGuard<'a, T>, holder: &'static std::sync::atomic::AtomicU32, idx: usize) -> Noted<'a, T> {
    use std::sync::atomic::Ordering::Relaxed;
    let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    LOCK_TAKES[idx].fetch_add(1, Relaxed);
    LOCK_LAST[idx].store(me, Relaxed);
    holder.store(me, Relaxed);
    Noted { guard, holder, idx }
}

/// `HARVEST_LOCK` gone unusable (`harvest_lock`): harvests and lazy readbacks
/// go on without it.
static HARVEST_BROKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How long `harvest_lock` waits before it goes on without the lock: holds
/// are microseconds, the slowest queries a few ms (riding's 4-8 ms).
const HARVEST_WAIT: std::time::Duration = std::time::Duration::from_millis(250);

/// `HARVEST_LOCK`, its holder noted -- or None once it could not be taken
/// in `HARVEST_WAIT`: then never again. Twice on 2026-11-10 (runs
/// 20261110-011043, -035811, LOG) the graphics CP and the ring copier (in a
/// lazy readback, guest threads held) both parked on it for good while
/// every take had been released: a held guest thread stopped inside the
/// parking_lot bucket lock this lock hashes to (`harvest_lock_spin`, which
/// readbacks under a hold take instead since; LOG 2026-11-11). Without
/// the lock a harvest may see a readback's copy before its reset: those
/// pages count as CPU-written and are copied in again (extra work, not
/// stale data: guest threads stay held through the copy, so no title write
/// is lost to the reset).
pub fn harvest_lock() -> Option<Noted<'static, ()>> {
    use std::sync::atomic::Ordering::Relaxed;
    if HARVEST_BROKEN.load(Relaxed) {
        return None;
    }
    if let Some(g) = HARVEST_LOCK.try_lock_for(HARVEST_WAIT) {
        return Some(noted(g, &HARVEST_HOLDER, 0));
    }
    if !HARVEST_BROKEN.swap(true, Relaxed) {
        crate::error!(
            "write-watch harvest lock not taken in {} ms ({}; holder noted {}): harvests and lazy readbacks go on without it from now on",
            HARVEST_WAIT.as_millis(),
            harvest_locks_report(),
            HARVEST_HOLDER.load(Relaxed)
        );
    }
    None
}

/// `harvest_lock` for a thread that holds every guest thread
/// (`thread::hold_guest_threads`): taken by spinning, never by parking, and
/// to be let go only once the guest threads run again. parking_lot parks and
/// unparks through a global table of bucket locks that guest threads take
/// too, at every park and unpark on their own mutexes; one stopped holding
/// the bucket this lock hashes to blocked the holder's park for good -- and
/// the graphics CP's unlock, counted released already: the hangs of
/// 2026-11-09/10, three job workers stuck in `scePthreadMutexUnlock`
/// meanwhile (LOG 2026-11-11 late evening). After `HOLD_SPIN` without it:
/// Err, the copy goes on without it this once (a harvest may then count its
/// pages as CPU-written: extra work, not stale data).
pub fn harvest_lock_spin() -> Result<Option<Noted<'static, ()>>, ()> {
    use std::sync::atomic::Ordering::Relaxed;
    if HARVEST_BROKEN.load(Relaxed) {
        return Ok(None);
    }
    let t0 = std::time::Instant::now();
    let mut n = 0u32;
    loop {
        if let Some(g) = HARVEST_LOCK.try_lock() {
            return Ok(Some(noted(g, &HARVEST_HOLDER, 0)));
        }
        n += 1;
        if n < 64 {
            std::hint::spin_loop();
            continue;
        }
        if t0.elapsed() >= HOLD_SPIN {
            HOLD_SPIN_TIMEOUTS.fetch_add(1, Relaxed);
            return Err(());
        }
        std::thread::yield_now();
    }
}

/// How long `harvest_lock_spin` tries: a harvest holds the lock microseconds
/// to a few ms (riding's slowest queries 4-8 ms).
const HOLD_SPIN: std::time::Duration = std::time::Duration::from_millis(50);
/// `harvest_lock_spin` gave up.
pub static HOLD_SPIN_TIMEOUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn harvest_writes(addr: u64, len: u64, buf: &mut Vec<usize>, out: &mut Vec<u64>) -> bool {
    if !WRITE_WATCH.load(std::sync::atomic::Ordering::Relaxed) || !is_guest(addr, len) {
        return false;
    }
    let tw = std::time::Instant::now();
    let _ww = (crate::tune::get(crate::tune::WW_FILTER) == 0).then(|| WRITE_WATCH_LOCK.lock());
    let forgetting = noted(FORGETTING.lock(), &FORGETTING_HOLDER, 1);
    let lo = addr & !0xFFF;
    let hi = (addr + len.max(1) + 0xFFF) & !0xFFF;
    let cap = ((hi - lo) >> 12) as usize;
    HARVESTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    HARVEST_PAGES.fetch_add(cap as u64, std::sync::atomic::Ordering::Relaxed);
    // (GetWriteWatch fills the entries it reports; no need to zero them.)
    if buf.len() < cap {
        buf.resize(cap, 0);
    }
    let mut count = cap;
    let mut granularity = 0u32;
    let r = {
        let _h = harvest_lock();
        let t0 = std::time::Instant::now();
        let waited = t0.duration_since(tw).as_nanos() as u64;
        if waited >= 100_000 {
            HARVEST_SLOW[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            HARVEST_SLOW[4].fetch_add(waited, std::sync::atomic::Ordering::Relaxed);
        }
        let cyc = crate::tune::get(crate::tune::WW_CYCLES) != 0;
        let c0 = if cyc { thread_cycles() } else { 0 };
        let r = unsafe { GetWriteWatch(WRITE_WATCH_FLAG_RESET, lo as _, (hi - lo) as usize, buf.as_mut_ptr() as *mut *mut core::ffi::c_void, &mut count, &mut granularity) };
        let ns = t0.elapsed().as_nanos() as u64;
        HARVEST_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
        if ns >= 200_000 {
            use std::sync::atomic::Ordering::Relaxed;
            let c = if cyc { thread_cycles().wrapping_sub(c0) } else { 0 };
            let n = HARVEST_SLOW[0].fetch_add(1, Relaxed);
            HARVEST_SLOW[1].fetch_add((ns >= 1_000_000) as u64, Relaxed);
            HARVEST_SLOW[2].fetch_add(ns, Relaxed);
            HARVEST_SLOW[5].fetch_add(c, Relaxed);
            // (What was asked and found: the time is the kernel's. The
            // first 40, then those of 1 ms and more, 3 a second.)
            if n < 40 || (ns >= 1_000_000 && log_budget(&SLOW_QUERY_LOG, 3)) {
                let own = if cyc { format!(" (its thread's CPU {:.0} us)", ticks_ms(c) * 1e3) } else { String::new() };
                crate::info!("write-watch query {lo:#x}+{:#x} took {} us{own}, {} pages found written", hi - lo, ns / 1000, count.min(cap));
            }
        }
        r
    };
    if r != 0 {
        return false;
    }
    WW_FOUND.fetch_add(count.min(cap) as u64, std::sync::atomic::Ordering::Relaxed);
    if forgetting.is_empty() {
        out.extend(buf[..count.min(cap)].iter().map(|&p| p as u64));
    } else {
        // (Host writes being forgotten: whole pages inside such a range.)
        out.extend(buf[..count.min(cap)].iter().map(|&p| p as u64).filter(|&p| {
            let keep = !forgetting.iter().any(|&(a, b)| p >= a && p + 0x1000 <= b);
            if !keep {
                crate::addrlog::note("harvest forgot", p, p + 0x1000, 0);
            }
            keep
        }));
    }
    true
}

/// Forgets the OS's records of writes to the pages wholly inside
/// [addr, addr+len) (host code writing data the GPU side already has).
pub fn reset_write_watch(addr: u64, len: u64) {
    let (lo, hi) = ((addr + 0xFFF) & !0xFFF, (addr + len) & !0xFFF);
    if hi <= lo || !WRITE_WATCH.load(std::sync::atomic::Ordering::Relaxed) || !is_guest(lo, hi - lo) {
        return;
    }
    crate::addrlog::note("write watch reset", lo, hi, 0);
    WW_RESET.fetch_add((hi - lo) >> 12, std::sync::atomic::Ordering::Relaxed);
    unsafe {
        ResetWriteWatch(lo as _, (hi - lo) as usize);
    }
}

/// Bytes of the last commit Windows refused for lack of memory (its commit
/// limit: RAM plus page file), 0 if none was refused.
pub static COMMIT_REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Host ranges the title unmapped but `tune mem_keep` kept committed (closed
/// to the CPU): start -> end, disjoint. Mapped again, they are zeroed first.
/// Imports of them for the GPU's in-place access (`render::zc_binding`) stay
/// valid across the title's unmaps (STATUS gap 9).
static KEPT: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());

/// Removes [lo, hi) from `KEPT`: the parts of it that were kept.
fn take_kept(lo: u64, hi: u64) -> Vec<(u64, u64)> {
    let mut g = KEPT.lock();
    if g.is_empty() {
        return Vec::new();
    }
    let hits: Vec<(u64, u64)> = g.range(..hi).rev().take_while(|&(_, &e)| e > lo).map(|(&s, &e)| (s, e)).collect();
    let mut out = Vec::new();
    for (s, e) in hits {
        g.remove(&s);
        if s < lo {
            g.insert(s, lo);
        }
        if e > hi {
            g.insert(hi, e);
        }
        out.push((s.max(lo), e.min(hi)));
    }
    out
}

/// Adds [lo, hi) to `KEPT`, merging with neighbours.
fn put_kept(lo: u64, hi: u64) {
    let mut g = KEPT.lock();
    let (mut lo, mut hi) = (lo, hi);
    let near: Vec<(u64, u64)> = g.range(..=hi).rev().take_while(|&(_, &e)| e >= lo).map(|(&s, &e)| (s, e)).collect();
    for (s, e) in near {
        g.remove(&s);
        lo = lo.min(s);
        hi = hi.max(e);
    }
    g.insert(lo, hi);
}

/// Guest memory committed and decommitted for the title's maps and unmaps,
/// bytes (SOTC_PERF): each page committed anew is a demand-zero fault at its
/// first touch.
pub static COMMITTED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn host_commit(addr: u64, size: u64, prot: u32) -> Result<(), MemError> {
    // (What the native renderer's card sees in place is committed for good.)
    let Some((addr, size)) = crate::native::memory::outside(addr, size) else { return Ok(()) };
    if crate::native::memory::idle(addr, size) {
        return Ok(());
    }
    COMMITTED[0].fetch_add(size, std::sync::atomic::Ordering::Relaxed);
    // (Pages of an earlier unmap still queued for the decommit thread: gone
    // first, so the commit makes them fresh -- `tune decommit_async`.)
    settle_decommits(addr, addr + size);
    // (Kept pages: committed still, holding what was there -- zeroed, as a
    // fresh commit would be, with write access for the zeroing.)
    let kept = take_kept(addr, addr + size);
    if !kept.is_empty() {
        let p = unsafe { VirtualAlloc(addr as _, size as usize, MEM_COMMIT, PAGE_READWRITE) };
        if p.is_null() {
            return Err(MemError::HostFailure(last_error()));
        }
        for (a, b) in kept {
            unsafe { std::ptr::write_bytes(a as *mut u8, 0, (b - a) as usize) };
        }
        let mut old = 0u32;
        if win_prot(prot) != PAGE_READWRITE && unsafe { VirtualProtect(addr as _, size as usize, win_prot(prot), &mut old) } == 0 {
            return Err(MemError::HostFailure(last_error()));
        }
        return Ok(());
    }
    // A system-managed page file grows when the commit limit is reached, and
    // commits fail while it grows: such a failure is retried for ~3 s.
    // (SOTC_REFUSE_COMMIT=<MiB>: commits of at least that size fail as at the
    // commit limit, to test what the player sees.)
    static REFUSE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let refuse = *REFUSE.get_or_init(|| std::env::var("SOTC_REFUSE_COMMIT").ok().and_then(|v| v.parse::<u64>().ok()).map_or(0, |m| m << 20));
    let mut tries = 0;
    loop {
        let p = if refuse != 0 && size >= refuse {
            unsafe { windows_sys::Win32::Foundation::SetLastError(1455) };
            std::ptr::null_mut()
        } else {
            unsafe { VirtualAlloc(addr as _, size as usize, MEM_COMMIT, win_prot(prot)) }
        };
        if !p.is_null() {
            if tries > 0 {
                crate::info!("memory: {size:#x} bytes at {addr:#x} committed after {tries} retries");
            }
            return Ok(());
        }
        let e = last_error();
        // (ERROR_COMMITMENT_LIMIT, ERROR_NOT_ENOUGH_MEMORY, ERROR_OUTOFMEMORY)
        let short = matches!(e, 1455 | 8 | 14);
        if !short || tries == 12 {
            if short {
                COMMIT_REFUSED.store(size, std::sync::atomic::Ordering::Relaxed);
                crate::error!("memory: Windows refused to commit {size:#x} bytes at {addr:#x} (error {e}: its commit limit, RAM plus page file, is reached)");
            }
            return Err(MemError::HostFailure(e));
        }
        if tries == 0 {
            crate::warn!("memory: committing {size:#x} bytes at {addr:#x} failed with error {e} (commit limit): retrying while Windows grows its page file");
        }
        tries += 1;
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
}

/// Map, unmap and protection changes that held the guest mappings (`MEM`,
/// taken alone) for 5 ms or more: logged (the first 100), with the part spent
/// settling lazy write-backs and CPU watches there (`settle`: an unmap's;
/// a map's: the unmap of what it replaced). Lookups by every other thread --
/// the graphics thread's shader preparation and guest reads among them --
/// wait for them: 28% of its slow submissions in Basaran's load (run
/// 20261027-201507).
fn slow_map_op(what: &str, start: u64, end: u64, total: std::time::Duration, settle: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    // (SOTC_PERF's `map holds/s`: operations, those of 1 ms and more, their
    // hold and settling microseconds. A map counts its replaced range's
    // unmap twice: the unmap's own and inside the map's.)
    MAP_HOLDS[0].fetch_add(1, Relaxed);
    if total.as_micros() >= 1000 {
        MAP_HOLDS[1].fetch_add(1, Relaxed);
        MAP_HOLDS[2].fetch_add(total.as_micros() as u64, Relaxed);
        MAP_HOLDS[3].fetch_add(settle.as_micros() as u64, Relaxed);
        let k = match what {
            "unmap" => 0,
            "map" => 1,
            _ => 2,
        };
        MAP_KIND[k * 2].fetch_add(1, Relaxed);
        MAP_KIND[k * 2 + 1].fetch_add(settle.as_micros() as u64, Relaxed);
    }
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if total.as_micros() >= 5000 && N.fetch_add(1, Relaxed) < 100 {
        crate::info!("mem: {what} {start:#x}-{end:#x} ({} KiB) held the guest mappings {:.1} ms ({:.1} ms of it settling write-backs)", (end - start) >> 10, total.as_secs_f64() * 1e3, settle.as_secs_f64() * 1e3);
    }
}

/// Unmaps [start, end) (`MemState::unmap_range`) holding the mappings alone
/// only while they change: the decommits after, the mappings downgraded to
/// an upgradable hold -- lookups go on, other changes still wait (`tune
/// lazy_discard`; 0: decommitted with the mappings held alone). Nothing finds
/// the range any more by then. Decommitting the title's unmaps of 6-37 MiB
/// took 5-13 ms each, 810 ms of the mappings held in Gaius's load (run
/// 20261027-212844), every lookup behind them.
pub fn unmap(start: u64, end: u64) {
    crate::addrlog::note("unmap", start, end, 0);
    if crate::tune::get(crate::tune::LAZY_DISCARD) == 0 {
        return MEM.write().unmap_range(start, end);
    }
    let t0 = std::time::Instant::now();
    let mut w = MEM.write();
    map_phase(0, t0);
    let (decommit, settled) = w.unmap_vmas(start, end);
    map_phase_ns(1, settled.as_nanos() as u64);
    let held = t0.elapsed();
    let g = parking_lot::RwLockWriteGuard::downgrade_to_upgradable(w);
    let td = std::time::Instant::now();
    for (a, n) in merge_for_async(decommit) {
        host_decommit(a, n);
    }
    map_phase(2, td);
    drop(g);
    slow_map_op("unmap", start, end, held, settled);
    MAP_DECOMMIT_US.fetch_add((t0.elapsed() - held).as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Microseconds `unmap` decommitted with lookups going on.
static MAP_DECOMMIT_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `log_budget`'s state for the slow write-watch query lines.
static SLOW_QUERY_LOG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A rate limit for diagnostic lines: true for at most `per_sec` calls in
/// each second of the process's life (`slot` holds the second and its count).
pub fn log_budget(slot: &std::sync::atomic::AtomicU64, per_sec: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let sec = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let mut cur = slot.load(Relaxed);
    loop {
        let (s, n) = (cur >> 16, cur & 0xFFFF);
        let next = if s == sec { if n >= per_sec { return false } else { cur + 1 } } else { (sec << 16) | 1 };
        match slot.compare_exchange_weak(cur, next, Relaxed, Relaxed) {
            Ok(_) => return true,
            Err(v) => cur = v,
        }
    }
}

thread_local! {
    /// This thread's map changes since `map_phases_take`, ns by phase (the
    /// slow `sceKernelBatchMap` lines, `hle::kernel::memory`): waiting for
    /// the guest mappings alone, lazy write-backs settled or dropped and CPU
    /// watches (`before_map_change`, `unmap_vmas`), decommits, commits, the
    /// direct mappings' aliasing check.
    static MAP_PHASES: std::cell::Cell<[u64; 6]> = const { std::cell::Cell::new([0; 6]) };
    /// This thread's own CPU in its decommits and commits since
    /// `map_cpu_take`, TSC ticks (`thread_cycles`).
    static MAP_CPU: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
}

/// Adds `ticks` of this thread's CPU to its decommits (0) or commits (1).
fn map_cpu(i: usize, ticks: u64) {
    MAP_CPU.with(|p| {
        let mut a = p.get();
        a[i] += ticks;
        p.set(a);
    });
}

/// This thread's CPU in decommits and commits since the last take (ticks).
pub fn map_cpu_take() -> [u64; 2] {
    MAP_CPU.with(|p| p.replace([0; 2]))
}

/// Adds the time since `t0` to this thread's map phase `i` (`MAP_PHASES`).
pub fn map_phase(i: usize, t0: std::time::Instant) {
    map_phase_ns(i, t0.elapsed().as_nanos() as u64);
}

/// Adds `ns` to this thread's map phase `i` (`MAP_PHASES`).
pub fn map_phase_ns(i: usize, ns: u64) {
    MAP_PHASES.with(|p| {
        let mut a = p.get();
        a[i] += ns;
        p.set(a);
    });
}

/// This thread's map phases since the previous take (`MAP_PHASES`), reset.
pub fn map_phases_take() -> [u64; 6] {
    MAP_PHASES.with(|p| p.replace([0; 6]))
}

/// `sceKernelBatchMap` calls of 2 ms and more since the previous report:
/// calls, their ns, and their ns by map phase (`MAP_PHASES`); then their
/// thread's own CPU in them, in their decommits and in their commits (TSC
/// ticks, `MAP_CPU`).
pub static SLOW_BATCH_MAPS: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// `slow_map_op`'s counters: operations timed, those of 1 ms and more, their
/// microseconds holding the mappings and settling write-backs.
static MAP_HOLDS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// The same holds of 1 ms+ by kind -- unmap, map, protect -- and their
/// microseconds settling.
static MAP_KIND: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// SOTC_PERF line: the map holds of 1 ms and more since the previous one, and
/// the lazy write-back data unmaps dropped unread (`lazywb::discard`).
pub fn map_hold_report() -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: Mutex<[u64; 13]> = Mutex::new([0; 13]);
    let k = |i: usize| MAP_KIND[i].load(Relaxed);
    let now = [MAP_HOLDS[0].load(Relaxed), MAP_HOLDS[1].load(Relaxed), MAP_HOLDS[2].load(Relaxed), MAP_HOLDS[3].load(Relaxed), crate::gpu::lazywb::DISCARDED[0].load(Relaxed), crate::gpu::lazywb::DISCARDED[1].load(Relaxed), k(0), k(1), k(2), k(3), k(4), k(5), MAP_DECOMMIT_US.load(Relaxed)];
    let mut last = LAST.lock();
    let d: [u64; 13] = std::array::from_fn(|k| now[k].wrapping_sub(last[k]));
    *last = now;
    let sb: [u64; 11] = std::array::from_fn(|k| SLOW_BATCH_MAPS[k].swap(0, Relaxed));
    let slow = if sb[0] != 0 {
        format!(
            "; sceKernelBatchMap calls of 2 ms or more {} ({:.1} ms: waiting for the mappings {:.1}, lazy write-backs and watches {:.1}, decommits {:.1}, commits {:.1}, aliasing checks {:.1}, map-change notes and flexible reads {:.1}; their thread's own CPU {:.1}: in decommits {:.1}, in commits {:.1})",
            sb[0],
            sb[1] as f64 / 1e6,
            sb[2] as f64 / 1e6,
            sb[3] as f64 / 1e6,
            sb[4] as f64 / 1e6,
            sb[5] as f64 / 1e6,
            sb[6] as f64 / 1e6,
            sb[7] as f64 / 1e6,
            ticks_ms(sb[8]),
            ticks_ms(sb[9]),
            ticks_ms(sb[10])
        )
    } else {
        String::new()
    };
    // (The guest mappings and direct mappings kept, when the map is free.)
    let slow = match MEM.try_read() {
        Some(g) => {
            let (v, dp) = g.counts();
            format!("{slow}; mappings {v} (direct {dp})")
        }
        None => slow,
    };
    // (The machine's memory: in-game decommits and write-watch queries ran
    // ~15x slower than alone, `sotc --ww-bench` -- pressure is a suspect.)
    let slow = {
        let mut ms: windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        ms.dwLength = std::mem::size_of_val(&ms) as u32;
        if unsafe { windows_sys::Win32::System::SystemInformation::GlobalMemoryStatusEx(&mut ms) } != 0 {
            format!("{slow}; system memory {}% in use, {} MiB available of {}, commit {} MiB free of {}", ms.dwMemoryLoad, ms.ullAvailPhys >> 20, ms.ullTotalPhys >> 20, ms.ullAvailPageFile >> 20, ms.ullTotalPageFile >> 20)
        } else {
            slow
        }
    };
    // (`tune decommit_async`: the decommit thread's work since the last line.)
    let dc: [u64; 6] = std::array::from_fn(|k| DECOMMIT_STATS[k].swap(0, Relaxed));
    let slow = if dc.iter().any(|&n| n != 0) {
        let queued = DECOMMITS.try_lock().map_or(0, |g| g.len());
        format!("{slow}; decommit thread: ranges queued {} ({} MiB), pieces {} ({:.1} ms, its CPU {:.1}), ranges commits settled themselves {}, queued now {queued}", dc[0], dc[1] >> 20, dc[2], dc[3] as f64 / 1e6, ticks_ms(dc[5]), dc[4])
    } else {
        slow
    };
    (d[0] != 0).then(|| {
        format!(
            "map holds/s: {} map/unmap/protect operations, {} of 1 ms or more holding the mappings {:.1} ms ({:.1} ms settling write-backs; by kind, holds/settling ms: unmap {}/{:.1}, map {}/{:.1}, protect {}/{:.1}); decommitted with lookups going on {:.1} ms; lazy ranges dropped unread at unmaps {} ({} KiB){slow}",
            d[0],
            d[1],
            d[2] as f64 / 1e3,
            d[3] as f64 / 1e3,
            d[6],
            d[7] as f64 / 1e3,
            d[8],
            d[9] as f64 / 1e3,
            d[10],
            d[11] as f64 / 1e3,
            d[12] as f64 / 1e3,
            d[4],
            d[5] >> 10
        )
    })
}

fn host_decommit(addr: u64, size: u64) {
    let Some((addr, size)) = crate::native::memory::outside(addr, size) else { return };
    COMMITTED[1].fetch_add(size, std::sync::atomic::Ordering::Relaxed);
    // (`tune mem_keep`: committed still, closed to the CPU -- imports of the
    // pages stay valid; zeroed when the title maps them again.)
    if crate::tune::get(crate::tune::MEM_KEEP) != 0 {
        let mut old = 0u32;
        unsafe { VirtualProtect(addr as _, size as usize, PAGE_NOACCESS, &mut old) };
        put_kept(addr, addr + size);
        return;
    }
    // (Imported for the GPU's in-place access: released first.)
    crate::gpu::render::zc_before_decommit(addr, size);
    // (`tune decommit_async`: large ranges to the decommit thread -- the
    // title's unmap returns without waiting for the kernel.)
    let async_min = (crate::tune::get(crate::tune::DECOMMIT_ASYNC_KIB).max(0) as u64) << 10;
    if crate::tune::get(crate::tune::DECOMMIT_ASYNC) != 0 && async_min != 0 && size >= async_min {
        DECOMMIT_STARTED.call_once(|| {
            if crate::thread::spawn_host("mem-decommit", 256 << 10, Box::new(decommit_thread)).is_err() {
                crate::warn!("memory: the decommit thread did not start; decommits stay on the unmapping threads");
            }
        });
        DECOMMIT_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        DECOMMIT_STATS[1].fetch_add(size, std::sync::atomic::Ordering::Relaxed);
        DECOMMITS.lock().push((addr, addr + size));
        DECOMMIT_CV.notify_one();
        return;
    }
    decommit_pieces(addr, size);
}

/// With `tune decommit_async`: an unmap's host ranges (one per mapping, as
/// `unmap_vmas` gives them) merged where adjacent, so the decommit thread
/// gets them whole -- the title maps its memory in 64 KiB pieces, each under
/// `decommit_async_kib`, and those stayed on its own threads (runs
/// 20261108-130705, -132248: 225-314 ms a leg of its unmaps' decommits,
/// 90% of it waiting, with the thread on). Ranges come in address order.
fn merge_for_async(v: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    if crate::tune::get(crate::tune::DECOMMIT_ASYNC) == 0 || v.len() < 2 {
        return v;
    }
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
    for (a, n) in v {
        // (Not across the main range's start: the module window below it is
        // a reservation of its own, and a decommit stays inside one.)
        match out.last_mut() {
            Some((pa, pn)) if *pa + *pn == a && a != GUEST_BASE => *pn += n,
            _ => out.push((a, n)),
        }
    }
    out
}

/// Decommits [addr, addr+size) in pieces of `tune decommit_piece_kib` (0:
/// one call): a decommit holds the process's address space in the kernel,
/// and while the title's 1-16 MiB unmaps did so in one call the graphics
/// thread's write-watch queries waited behind them -- in riding seconds
/// with 10 ms or more of such decommits its slow queries took 19-22 ms
/// against 1.3-1.4 ms in the others (runs 20261108-030646, -031828).
fn decommit_pieces(addr: u64, size: u64) {
    let piece = (crate::tune::get(crate::tune::DECOMMIT_PIECE_KIB).max(0) as u64) << 10;
    let piece = if piece == 0 { size } else { piece };
    let c0 = thread_cycles();
    let mut a = addr;
    while a < addr + size {
        let n = piece.min(addr + size - a);
        unsafe {
            VirtualFree(a as _, n as usize, MEM_DECOMMIT);
        }
        a += n;
    }
    map_cpu(0, thread_cycles().wrapping_sub(c0));
}

/// Host ranges unmapped and not decommitted yet (`tune decommit_async`), in
/// queue order: the decommit thread takes them a piece at a time, the queue
/// held only to take the piece (`DECOMMIT_INFLIGHT` while it decommits); a
/// commit over a queued range decommits that part itself, over the piece in
/// flight it waits for it (`settle_decommits`). (Held through the piece's
/// VirtualFree, the queue made the title's unmaps wait behind the thread:
/// their decommit phase 2-3x longer than decommitting themselves, runs
/// 20261108-130705.)
static DECOMMITS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// The piece the decommit thread is decommitting (taken from `DECOMMITS`
/// with the queue held, cleared when done: `DECOMMIT_DONE`).
static DECOMMIT_INFLIGHT: Mutex<Option<(u64, u64)>> = Mutex::new(None);
static DECOMMIT_DONE: parking_lot::Condvar = parking_lot::Condvar::new();
static DECOMMIT_CV: parking_lot::Condvar = parking_lot::Condvar::new();
static DECOMMIT_STARTED: std::sync::Once = std::sync::Once::new();
/// SOTC_PERF: ranges queued for the decommit thread and their bytes; its
/// pieces and their ns; ranges commits settled themselves; the pieces' own
/// CPU (TSC ticks).
pub static DECOMMIT_STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

fn decommit_thread() {
    crate::log::set_thread_name("mem-decommit");
    let mut seen = 0u64;
    loop {
        // (The recorder's and copy thread's core when `tune poll_core`
        // gave them one: off the title's processors.)
        crate::thread::place_poller(&mut seen);
        let (lo, n) = {
            let mut g = DECOMMITS.lock();
            while g.is_empty() {
                DECOMMIT_CV.wait(&mut g);
            }
            let (lo, hi) = g[0];
            let piece = (crate::tune::get(crate::tune::DECOMMIT_PIECE_KIB).max(0) as u64) << 10;
            let n = if piece == 0 { hi - lo } else { piece.min(hi - lo) };
            if lo + n >= hi {
                g.remove(0);
            } else {
                g[0].0 = lo + n;
            }
            // (In flight before the queue is let go: a commit finds the
            // piece in one or the other.)
            *DECOMMIT_INFLIGHT.lock() = Some((lo, lo + n));
            (lo, n)
        };
        let t0 = std::time::Instant::now();
        let c0 = thread_cycles();
        unsafe {
            VirtualFree(lo as _, n as usize, MEM_DECOMMIT);
        }
        DECOMMIT_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        DECOMMIT_STATS[3].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        DECOMMIT_STATS[5].fetch_add(thread_cycles().wrapping_sub(c0), std::sync::atomic::Ordering::Relaxed);
        *DECOMMIT_INFLIGHT.lock() = None;
        DECOMMIT_DONE.notify_all();
        // (The kernel's other callers -- page faults, the title's maps, our
        // write-watch queries -- between pieces.)
        std::thread::yield_now();
    }
}

/// Before [lo, hi) is committed again: its pages still queued for the
/// decommit thread are decommitted here and leave the queue.
fn settle_decommits(lo: u64, hi: u64) {
    if !DECOMMIT_STARTED.is_completed() {
        return;
    }
    let mut g = DECOMMITS.lock();
    // (The piece in flight: waited for. It left the queue under the queue's
    // lock, so it is in one or the other; no overlapping range is queued
    // meanwhile -- maps and unmaps hold the mappings.)
    {
        let mut f = DECOMMIT_INFLIGHT.lock();
        while f.is_some_and(|(a, b)| a < hi && lo < b) {
            DECOMMIT_DONE.wait(&mut f);
        }
    }
    if !g.iter().any(|&(a, b)| a < hi && lo < b) {
        return;
    }
    let mut keep = Vec::with_capacity(g.len() + 1);
    for &(a, b) in g.iter() {
        if a < hi && lo < b {
            let (s, e) = (a.max(lo), b.min(hi));
            decommit_pieces(s, e - s);
            DECOMMIT_STATS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if a < s {
                keep.push((a, s));
            }
            if e < b {
                keep.push((e, b));
            }
        } else {
            keep.push((a, b));
        }
    }
    *g = keep;
}

pub fn host_protect(addr: u64, size: u64, prot: u32) -> Result<(), MemError> {
    let Some((addr, size)) = crate::native::memory::outside(addr, size) else { return Ok(()) };
    let mut old = 0u32;
    let ok = unsafe { VirtualProtect(addr as _, size as usize, win_prot(prot), &mut old) };
    if ok == 0 { Err(MemError::HostFailure(last_error())) } else { Ok(()) }
}

impl MemState {
    /// Finds a free, aligned range of `size` bytes at or above `hint`.
    pub fn find_free(&self, hint: u64, size: u64, align: u64, limit: u64) -> Option<u64> {
        let align = align.max(PAGE);
        let mut cand = align_up(hint, align);
        for (_, v) in self.vmas.range(..) {
            if v.end() <= cand {
                continue;
            }
            if v.start >= cand + size {
                break;
            }
            cand = align_up(v.end(), align);
        }
        if cand + size <= limit { Some(cand) } else { None }
    }

    pub fn find(&self, addr: u64) -> Option<&Vma> {
        self.vmas.range(..=addr).next_back().map(|(_, v)| v).filter(|v| addr < v.end())
    }

    /// Some mapping (reserved ranges included) overlaps [start, end).
    /// (Without `overlapping`'s copies: each map asked it twice, under the
    /// mappings held alone the second time.)
    pub fn any_mapped(&self, start: u64, end: u64) -> bool {
        self.vmas.range(..start).next_back().is_some_and(|(_, v)| v.end() > start) || self.vmas.range(start..end).next().is_some()
    }

    /// Ensures a VMA boundary exists at `addr`.
    fn split_at(&mut self, addr: u64) {
        let Some(v) = self.vmas.range(..addr).next_back().map(|(_, v)| v.clone()) else { return };
        if addr > v.start && addr < v.end() {
            let mut lo = v.clone();
            lo.size = addr - v.start;
            let mut hi = v;
            hi.size = hi.end() - addr;
            if hi.kind == VmaKind::Direct {
                hi.phys += lo.size;
            }
            hi.start = addr;
            // (`lo` keeps the original's key in `dphys`, with its new end.)
            self.dphys_add(&lo);
            self.dphys_add(&hi);
            self.vmas.insert(lo.start, lo);
            self.vmas.insert(hi.start, hi);
        }
    }

    /// Removes mappings in [start, end), decommitting host pages. Reserved ranges
    /// are left reserved only if `keep_reserved`.
    pub fn unmap_range(&mut self, start: u64, end: u64) {
        let t0 = std::time::Instant::now();
        let (decommit, settled) = self.unmap_vmas(start, end);
        map_phase_ns(1, settled.as_nanos() as u64);
        let td = std::time::Instant::now();
        for (a, n) in merge_for_async(decommit) {
            host_decommit(a, n);
        }
        map_phase(2, td);
        slow_map_op("unmap", start, end, t0.elapsed(), settled);
    }

    /// `unmap_range` without the decommits: the mappings in [start, end)
    /// gone, the host ranges to decommit returned (with the time spent
    /// settling lazy write-backs and CPU watches).
    fn unmap_vmas(&mut self, start: u64, end: u64) -> (Vec<(u64, u64)>, std::time::Duration) {
        let t0 = std::time::Instant::now();
        let tn = std::time::Instant::now();
        note_map_change(start, end);
        map_phase(5, tn);
        // (The pages are decommitted next: lazily held GPU data inside the
        // range is dropped, not read back - `lazywb::discard`.)
        crate::gpu::lazywb::discard(start, end);
        crate::gpu::cpuwatch::touch(start, end - start);
        let settled = t0.elapsed();
        self.split_at(start);
        self.split_at(end);
        let keys: Vec<u64> = self.vmas.range(start..end).map(|(k, _)| *k).collect();
        let mut decommit = Vec::new();
        for k in keys {
            let v = self.vmas.remove(&k).unwrap();
            self.dphys_remove(&v);
            crate::native::memory::note(v.start, v.end(), false);
            if v.kind != VmaKind::Reserved {
                decommit.push((v.start, v.size));
            }
            if v.kind == VmaKind::Flexible {
                self.flexible_used = self.flexible_used.saturating_sub(v.size);
            }
        }
        (decommit, settled)
    }

    /// Maps [addr, addr+size). For fixed mappings any existing mapping there is replaced.
    #[allow(clippy::too_many_arguments)]
    pub fn map(
        &mut self,
        addr: u64,
        size: u64,
        kind: VmaKind,
        prot: u32,
        phys: u64,
        mtype: i32,
        name: &str,
    ) -> Result<u64, MemError> {
        if !is_guest(addr, size) || size == 0 {
            return Err(MemError::Invalid);
        }
        crate::addrlog::note("map", addr, addr + size, prot as u64);
        let t0 = std::time::Instant::now();
        if self.any_mapped(addr, addr + size) {
            self.unmap_range(addr, addr + size);
        }
        let unmapped = t0.elapsed();
        if kind != VmaKind::Reserved {
            let tc = std::time::Instant::now();
            let c0 = thread_cycles();
            let r = host_commit(addr, size, prot);
            map_cpu(1, thread_cycles().wrapping_sub(c0));
            r?;
            if kind != VmaKind::Direct {
                // (Memory that stays committed holds what lay there before; only direct memory may, as on the console.)
                crate::native::memory::zero(addr, size);
            }
            map_phase(3, tc);
            crate::exception::arm_data_watch(addr, addr + size, prot);
        }
        slow_map_op("map", addr, addr + size, t0.elapsed(), unmapped);
        if kind == VmaKind::Direct {
            let ta = std::time::Instant::now();
            let alias = if crate::tune::get(crate::tune::ALIAS_INDEX) != 0 {
                self.dphys_alias(phys, size)
            } else {
                self.vmas.values().find(|v| v.kind == VmaKind::Direct && phys < v.phys + v.size && v.phys < phys + size).map(|v| v.start)
            };
            if let Some(va) = alias {
                crate::warn!("direct memory aliasing: phys {:#x}+{:#x} already mapped at {:#x} (new va {:#x}); contents are NOT shared", phys, size, va, addr);
            }
            map_phase(4, ta);
        }
        if kind == VmaKind::Flexible {
            self.flexible_used += size;
        }
        crate::native::memory::note(addr, addr + size, true);
        let v = Vma { start: addr, size, kind, prot, phys, mtype, name: name.to_string() };
        self.dphys_add(&v);
        self.vmas.insert(addr, v);
        let tn = std::time::Instant::now();
        note_map_change(addr, addr + size);
        map_phase(5, tn);
        Ok(addr)
    }

    /// `dphys` gets a direct mapping (`Vma`s of other kinds are not kept).
    fn dphys_add(&mut self, v: &Vma) {
        if v.kind == VmaKind::Direct {
            self.dphys.insert((v.phys, v.start), v.phys + v.size);
        }
    }

    /// `dphys` loses a direct mapping.
    fn dphys_remove(&mut self, v: &Vma) {
        if v.kind == VmaKind::Direct {
            self.dphys.remove(&(v.phys, v.start));
        }
    }

    /// The VA of a direct mapping of physical memory overlapping [p, p + n):
    /// one starting inside it, else the one starting last before it when it
    /// reaches in (mappings that overlap each other -- earlier aliasing,
    /// warned about then -- can hide a second one there).
    fn dphys_alias(&self, p: u64, n: u64) -> Option<u64> {
        if let Some((&(_, va), _)) = self.dphys.range((p, 0)..(p + n, 0)).next() {
            return Some(va);
        }
        self.dphys.range(..(p, 0)).next_back().filter(|e| *e.1 > p).map(|e| e.0 .1)
    }

    /// Mappings and direct mappings kept (SOTC_PERF's `map holds/s` line).
    pub fn counts(&self) -> (usize, usize) {
        (self.vmas.len(), self.dphys.len())
    }

    /// Maximal run of adjacent committed direct/flexible mappings containing
    /// `addr`: [start, end).
    pub fn committed_span(&self, addr: u64) -> Option<(u64, u64)> {
        let usable = |v: &Vma| matches!(v.kind, VmaKind::Direct | VmaKind::Flexible);
        let v = self.find(addr).filter(|v| usable(v))?;
        let (mut start, mut end) = (v.start, v.end());
        while let Some(p) = self.vmas.range(..start).next_back().map(|(_, p)| p).filter(|p| p.end() == start && usable(p)) {
            start = p.start;
        }
        while let Some(n) = self.vmas.get(&end).filter(|n| usable(n)) {
            end = n.end();
        }
        Some((start, end))
    }

    pub fn protect(&mut self, start: u64, end: u64, prot: u32) -> Result<(), MemError> {
        let t0 = std::time::Instant::now();
        crate::gpu::lazywb::settle(start, end);
        crate::gpu::cpuwatch::touch(start, end - start);
        let settled = t0.elapsed();
        self.split_at(start);
        self.split_at(end);
        let keys: Vec<u64> = self.vmas.range(start..end).map(|(k, _)| *k).collect();
        for k in keys {
            let v = self.vmas.get_mut(&k).unwrap();
            if v.kind == VmaKind::Reserved {
                continue;
            }
            v.prot = prot;
            host_protect(v.start, v.size, prot)?;
            crate::exception::arm_data_watch(v.start, v.start + v.size, prot);
        }
        slow_map_op("protect", start, end, t0.elapsed(), settled);
        Ok(())
    }

    pub fn dmem_allocate(&mut self, search_start: u64, search_end: u64, len: u64, align: u64, mtype: i32) -> Option<u64> {
        let align = align.max(PAGE);
        let end_limit = search_end.min(dmem_size());
        let mut cand = align_up(search_start, align);
        for (&s, b) in self.dmem.iter() {
            if s + b.size <= cand {
                continue;
            }
            if s >= cand + len {
                break;
            }
            cand = align_up(s + b.size, align);
        }
        if cand + len > end_limit {
            return None;
        }
        self.dmem.insert(cand, DmemBlock { size: len, mtype });
        Some(cand)
    }

    pub fn dmem_release(&mut self, start: u64, len: u64) {
        let end = start + len;
        let keys: Vec<u64> = self.dmem.range(..end).filter(|(s, b)| **s + b.size > start).map(|(s, _)| *s).collect();
        for s in keys {
            let b = self.dmem.remove(&s).unwrap();
            if s < start {
                self.dmem.insert(s, DmemBlock { size: start - s, mtype: b.mtype });
            }
            if s + b.size > end {
                self.dmem.insert(end, DmemBlock { size: s + b.size - end, mtype: b.mtype });
            }
        }
        // Unmap any virtual mappings of the released physical range.
        let vas: Vec<(u64, u64)> = self
            .vmas
            .values()
            .filter(|v| v.kind == VmaKind::Direct && v.phys < end && start < v.phys + v.size)
            .map(|v| {
                let s = v.start + start.saturating_sub(v.phys);
                let e = v.start + (end.min(v.phys + v.size) - v.phys);
                (s, e)
            })
            .collect();
        for (s, e) in vas {
            self.unmap_range(s, e);
        }
    }

    pub fn dmem_used(&self) -> u64 {
        self.dmem.values().map(|b| b.size).sum()
    }

    /// Largest free direct-memory block within [start, end).
    pub fn dmem_largest_free(&self, start: u64, end: u64) -> (u64, u64) {
        let end = end.min(dmem_size());
        let mut best = (0u64, 0u64);
        let mut cursor = start;
        for (&s, b) in self.dmem.iter() {
            if s + b.size <= cursor {
                continue;
            }
            if s > cursor && s.min(end) > cursor {
                let len = s.min(end) - cursor;
                if len > best.1 {
                    best = (cursor, len);
                }
            }
            cursor = cursor.max(s + b.size);
            if cursor >= end {
                break;
            }
        }
        if end > cursor && end - cursor > best.1 {
            best = (cursor, end - cursor);
        }
        best
    }

    /// Allocates runtime-owned guest-visible memory (stub code, HLE data objects).
    pub fn alloc_internal(&mut self, size: u64, prot: u32, name: &str) -> Result<u64, MemError> {
        let size = align_up(size, PAGE);
        let addr = self.find_free(self.internal_cursor, size, PAGE, INTERNAL_END).ok_or(MemError::NoSpace)?;
        self.map(addr, size, VmaKind::Internal, prot, 0, 0, name)?;
        self.internal_cursor = addr + size;
        Ok(addr)
    }
}

/// Simple bump allocator over internal guest memory for small HLE-owned objects.
pub struct GuestArena {
    cur: u64,
    end: u64,
}

pub static ARENA: Mutex<GuestArena> = Mutex::new(GuestArena { cur: 0, end: 0 });

pub fn arena_alloc(size: u64, align: u64) -> u64 {
    let mut a = ARENA.lock();
    let mut p = align_up(a.cur, align.max(8));
    if a.cur == 0 || p + size > a.end {
        let chunk = align_up(size.max(1 << 20), PAGE);
        let base = MEM
            .write()
            .alloc_internal(chunk, PROT_CPU_READ | PROT_CPU_WRITE, "hle-arena")
            .expect("internal arena exhausted");
        a.cur = base;
        a.end = base + chunk;
        p = align_up(a.cur, align.max(8));
    }
    a.cur = p + size;
    p
}

/// Copies a NUL-terminated string into the guest arena and returns its address.
pub fn arena_cstr(s: &str) -> u64 {
    let p = arena_alloc(s.len() as u64 + 1, 1);
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), p as *mut u8, s.len());
        *((p + s.len() as u64) as *mut u8) = 0;
    }
    p
}

/// Control `memmap`: the process's memory in the log -- the guest mappings
/// by kind (and the largest), committed private memory in the guest ranges
/// (how much of it resident) and outside them (the largest allocations; all
/// of them by protection), mapped files and images, the Vulkan allocations by
/// heap, the process's commit and working set.
pub fn report() {
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX, PSAPI_WORKING_SET_EX_INFORMATION, QueryWorkingSetEx};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mib = |b: u64| b as f64 / (1 << 20) as f64;
    // The title's mappings.
    {
        let m = map_read();
        let mut by_kind: std::collections::BTreeMap<String, (u64, usize)> = std::collections::BTreeMap::new();
        let mut largest: Vec<(u64, u64, String, VmaKind)> = Vec::new();
        for v in m.vmas.values() {
            let e = by_kind.entry(format!("{:?}", v.kind)).or_default();
            e.0 += v.size;
            e.1 += 1;
            largest.push((v.size, v.start, v.name.clone(), v.kind));
        }
        largest.sort_by(|a, b| b.0.cmp(&a.0));
        let kinds: Vec<String> = by_kind.iter().map(|(k, (b, n))| format!("{k} {:.0} MiB in {n}", mib(*b))).collect();
        crate::info!("memmap: guest mappings: {}; direct memory allocated {:.0} of {:.0} MiB, flexible {:.0} MiB", kinds.join(", "), mib(m.dmem_used()), mib(dmem_size()), mib(m.flexible_used));
        for (size, start, name, kind) in largest.iter().take(12) {
            crate::info!("memmap:   {start:#x} {:.1} MiB {kind:?} '{name}'", mib(*size));
        }
    }
    // The address space by committed region.
    let (mut private_guest, mut private_other, mut mapped, mut image) = (0u64, 0u64, 0u64, 0u64);
    let mut guest_regions: Vec<(u64, u64)> = Vec::new();
    let mut other: std::collections::HashMap<u64, (u64, u32)> = std::collections::HashMap::new();
    let mut addr: u64 = 0x10000;
    loop {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(addr as _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let (base, size) = (mbi.BaseAddress as u64, mbi.RegionSize as u64);
        if mbi.State == MEM_COMMIT {
            match mbi.Type {
                MEM_MAPPED => mapped += size,
                MEM_IMAGE => image += size,
                _ => {
                    if is_guest(base, size) {
                        private_guest += size;
                        guest_regions.push((base, size));
                    } else {
                        private_other += size;
                        let e = other.entry(mbi.AllocationBase as u64).or_insert((0, mbi.Protect));
                        e.0 += size;
                    }
                }
            }
        }
        addr = base.saturating_add(size.max(0x1000));
        if addr >= 0x7FFF_FFFF_0000 {
            break;
        }
    }
    // Resident pages of the guest's committed memory (in chunks).
    let mut resident = 0u64;
    let mut buf: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = Vec::new();
    for &(base, size) in &guest_regions {
        let mut a = base;
        while a < base + size {
            let n = (((base + size - a) >> 12) as usize).min(1 << 16);
            buf.clear();
            buf.extend((0..n).map(|i| {
                let mut e: PSAPI_WORKING_SET_EX_INFORMATION = unsafe { std::mem::zeroed() };
                e.VirtualAddress = (a + ((i as u64) << 12)) as *mut _;
                e
            }));
            if unsafe { QueryWorkingSetEx(GetCurrentProcess(), buf.as_mut_ptr() as *mut _, (n * std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32) } != 0 {
                resident += buf.iter().filter(|e| unsafe { e.VirtualAttributes.Flags } & 1 != 0).count() as u64 * 4096;
            }
            a += (n as u64) << 12;
        }
    }
    crate::info!(
        "memmap: committed private memory {:.0} MiB in the guest ranges ({:.0} MiB of it resident) and {:.0} MiB outside them; mapped files {:.0} MiB, images {:.0} MiB",
        mib(private_guest),
        mib(resident),
        mib(private_other),
        mib(mapped),
        mib(image)
    );
    let mut v: Vec<(u64, (u64, u32))> = other.into_iter().collect();
    v.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    let mut by_prot: std::collections::BTreeMap<u32, (u64, usize)> = std::collections::BTreeMap::new();
    for (_, (bytes, prot)) in &v {
        let e = by_prot.entry(*prot).or_default();
        e.0 += bytes;
        e.1 += 1;
    }
    let prots: Vec<String> = by_prot.iter().map(|(p, (b, n))| format!("protection {p:#x}: {:.0} MiB in {n}", mib(*b))).collect();
    crate::info!("memmap:   outside the guest ranges by protection: {}", prots.join(", "));
    for (base, (bytes, prot)) in v.iter().take(16) {
        crate::info!("memmap:   outside: allocation {base:#x} {:.1} MiB committed (protection {prot:#x})", mib(*bytes));
    }
    let (n, held, plain) = crate::gpu::shaders::translation_bytes();
    crate::info!("memmap: shader translations kept: {n}, their SPIR-V in {:.0} MiB ({:.0} MiB as plain words)", mib(held), mib(plain));
    // Vulkan allocations and the process counters.
    if let Some(c) = crate::gpu::vk::try_ctx() {
        let (local, lby) = c.local_allocations();
        let (system, by) = c.system_allocations();
        let top: Vec<String> = by.iter().take(6).map(|(k, b, n)| format!("{k} {:.0} MiB in {n}", mib(*b))).collect();
        crate::info!("memmap: Vulkan allocations: device-local {:.0} MiB, system memory {:.0} MiB ({})", mib(local), mib(system), top.join(", "));
        // (By allocating site: what video memory holds besides images and
        // mirror windows.)
        let ltop: Vec<String> = lby.iter().take(12).map(|(k, b, n)| format!("{k} {:.0} MiB in {n}", mib(*b))).collect();
        crate::info!("memmap: device-local allocations by site: {}", ltop.join(", "));
    }
    let mut pmc: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    if unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc as *mut _ as *mut _, pmc.cb) } != 0 {
        crate::info!(
            "memmap: process: commit (private bytes) {:.0} MiB, working set {:.0} MiB (peak {:.0} MiB), page faults {}",
            mib(pmc.PrivateUsage as u64),
            mib(pmc.WorkingSetSize as u64),
            mib(pmc.PeakWorkingSetSize as u64),
            pmc.PageFaultCount
        );
    }
}

/// The process's page faults so far.
pub fn process_page_faults() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut pmc: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    if unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc as *mut _ as *mut _, pmc.cb) } == 0 {
        return 0;
    }
    pmc.PageFaultCount as u64
}

/// The process's commit (private bytes).
pub fn process_commit() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut pmc: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    if unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc as *mut _ as *mut _, pmc.cb) } == 0 {
        return 0;
    }
    pmc.PrivateUsage as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping_changes_by_range() {
        // (Ranges no other test maps: changes made meanwhile elsewhere
        // leave these answers as they are.)
        let (a, b) = (0x7f00_0000_0000u64, 0x7f10_0000_0000u64);
        let g0 = MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
        note_map_change(a, a + 0x1000);
        assert!(unchanged_since(g0, b, b + 0x40_0000).is_some_and(|now| now > g0));
        assert_eq!(unchanged_since(g0, a, a + 0x40_0000), None);
        let g1 = MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
        assert!(unchanged_since(g1, a, a + 0x40_0000).is_some());
        // (A generation the log no longer reaches: unknown.)
        for k in 0..MAP_LOG_LEN as u64 + 2 {
            note_map_change(b + (k << 20), b + (k << 20) + 0x1000);
        }
        assert_eq!(unchanged_since(g1, a, a + 0x1000), None);
    }

    /// The direct mappings' physical-range index (`MemState::dphys`): its
    /// overlap answers, and splits keeping both halves with their ranges.
    #[test]
    fn direct_mapping_index() {
        let mut s = MemState { vmas: BTreeMap::new(), dmem: BTreeMap::new(), flexible_used: 0, internal_cursor: INTERNAL_BASE, dphys: BTreeMap::new() };
        let va = 0x10_0000_0000u64;
        let v = Vma { start: va, size: 0x10000, kind: VmaKind::Direct, prot: 3, phys: 0x20_0000, mtype: 0, name: String::new() };
        s.dphys_add(&v);
        s.vmas.insert(va, v.clone());
        assert_eq!(s.dphys_alias(0x20_0000, 0x1000), Some(va));
        assert_eq!(s.dphys_alias(0x20_8000, 0x1000), Some(va));
        assert_eq!(s.dphys_alias(0x1F_0000, 0x2_0000), Some(va));
        assert_eq!(s.dphys_alias(0x21_0000, 0x1000), None);
        assert_eq!(s.dphys_alias(0x1F_0000, 0x1_0000), None);
        // (Flexible and reserved mappings are not indexed.)
        s.dphys_add(&Vma { start: va + 0x10_0000, size: 0x10000, kind: VmaKind::Flexible, prot: 3, phys: 0x40_0000, mtype: 0, name: String::new() });
        assert_eq!(s.dphys_alias(0x40_0000, 0x1000), None);
        s.split_at(va + 0x8000);
        assert_eq!(s.dphys.len(), 2);
        assert_eq!(s.dphys.get(&(0x20_0000, va)), Some(&0x20_8000));
        assert_eq!(s.dphys.get(&(0x20_8000, va + 0x8000)), Some(&0x21_0000));
        assert_eq!(s.dphys_alias(0x20_c000, 0x1000), Some(va + 0x8000));
        let hi = s.vmas.remove(&(va + 0x8000)).unwrap();
        s.dphys_remove(&hi);
        assert_eq!(s.dphys_alias(0x20_c000, 0x1000), None);
        assert_eq!(s.dphys_alias(0x20_4000, 0x1000), Some(va));
        assert_eq!(s.counts(), (1, 1));
        // (`any_mapped` without copies: a mapping reaching in, one starting
        // inside, none.)
        assert!(s.any_mapped(va + 0x4000, va + 0x5000));
        assert!(s.any_mapped(va - 0x1000, va + 0x1000));
        assert!(!s.any_mapped(va + 0x8000, va + 0x9000));
        assert!(!s.any_mapped(va - 0x2000, va));
    }

    /// Cost of GetWriteWatch(RESET) by range size and dirty pages (run with
    /// `cargo test --release write_watch_cost -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn write_watch_cost() {
        const SIZE: usize = 256 << 20;
        let p = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as u64;
        assert!(p != 0);
        let mut buf = vec![0usize; SIZE >> 12];
        let mut harvest = |lo: u64, pages: usize| -> usize {
            let mut count = pages;
            let mut gran = 0u32;
            let r = unsafe { GetWriteWatch(WRITE_WATCH_FLAG_RESET, lo as _, pages << 12, buf.as_mut_ptr() as *mut *mut core::ffi::c_void, &mut count, &mut gran) };
            assert_eq!(r, 0);
            count
        };
        for i in 0..SIZE >> 12 {
            unsafe { *((p + ((i as u64) << 12)) as *mut u8) = 1 };
        }
        harvest(p, SIZE >> 12);
        for &pages in &[1usize, 16, 100, 1024, 16384] {
            for &dirty in &[0usize, 1, 16] {
                if dirty > pages {
                    continue;
                }
                let iters = (2_000_000 / pages).clamp(200, 20000);
                let mut total = std::time::Duration::ZERO;
                let mut found = 0;
                for it in 0..iters {
                    let lo = p + ((((it * pages) % ((SIZE >> 12) - pages)) as u64) << 12);
                    for d in 0..dirty {
                        unsafe { *((lo + (((d * pages / dirty.max(1)) as u64) << 12)) as *mut u8) = 2 };
                    }
                    let t0 = std::time::Instant::now();
                    found += harvest(lo, pages);
                    total += t0.elapsed();
                }
                println!("{pages:6} pages, {dirty:2} dirty: {:8.2} us/query ({} found/query)", total.as_secs_f64() * 1e6 / iters as f64, found / iters);
            }
        }
        unsafe { VirtualFree(p as _, 0, MEM_RELEASE) };
    }
}
