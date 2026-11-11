//! Lazy write-back of GPU-written data held in VRAM mirror windows (`tune
//! lazy_wb`, default on; 0 for every write-back after each batch).
//!
//! Every batch end copies the GPU's mirror-resident writes back to guest
//! memory. In Trico's cave most of those bytes are never looked at again:
//! the write-back probe (wbprobe.rs) found every high-traffic range untouched
//! by the title and by the runtime between write-backs. Here a range is
//! written back eagerly at first; after each write-back its pages (those it
//! covers entirely) are made inaccessible. A range that went `LAZY_AFTER`
//! write-backs without anything touching it is no longer copied out: its
//! pages stay inaccessible and the mirror holds the newest data. The first
//! access then faults; the exception handler reads the range back from the
//! mirror (its own command buffer, fence and staging buffer: it may run on
//! any thread, the GPU threads included, without the renderer lock), copies
//! it into guest memory, and the range is eager again (with a longer quiet
//! period before it may go lazy once more). A range touched while eager is
//! simply made accessible; after `MAX_STRIKES` touches it stays eager.
//!
//! A skip is decided while its batch is being submitted; a readback waits
//! until the batches of the range's skips have been submitted (`submitted`),
//! so it always includes their writes (it runs after all submitted work) --
//! or, once the batch of the range's newest skip has completed, on a queue
//! of its own (`own_queue`), behind nothing.
//! The renderer reads lazy data back before a mirror window that holds it
//! goes out of service (`release_buffer`) and before an eager write-back
//! overlapping it lands (`before_write`); the OS's own accesses (file I/O,
//! which fail instead of faulting) are preceded by `touch`, unmapping and
//! protection changes of guest memory by `settle`.
//!
//! Locks: callers may hold the memory map lock (faults in guest copies,
//! `settle`), `mem::WRITE_WATCH_LOCK` (the completion thread) or the
//! renderer lock; `STATE` holders take neither of them (a readback's copy
//! and write-watch reset are atomic for harvests through
//! `mem::HARVEST_LOCK`).

use ash::vk;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE, VirtualProtect, VirtualQuery};

/// Untouched write-backs after which a range goes lazy.
const LAZY_AFTER: u32 = 4;
/// Touches (eager or lazy) after which a range stays eager.
const MAX_STRIKES: u32 = 4;
/// Blocks of a range a touch frees alone (`tune lazy_carve`) before a touch
/// resolves the whole range again (the Shrine's 4 MiB descriptor table: ~6
/// blocks read by shader preparation; `tune lazy_hot_max` up to this).
pub const HOT_MAX: usize = 32;
/// The unit a touch frees: 64 KiB, aligned (`block_of`).
const BLOCK: u64 = 1 << 16;

struct Entry {
    /// Page-aligned end (the key is the page-aligned start).
    end: u64,
    /// Untouched write-backs since the range was last touched.
    quiet: u32,
    strikes: u32,
    /// Lazy: where the newest data is (mirror buffer, offset of the start).
    lazy: Option<(vk::Buffer, u64)>,
    /// The newest skip decided for the range (see `SUBMITTED`).
    skip: u64,
    /// Its pages outside `hot` inaccessible.
    protected: bool,
    /// Blocks touched alone (`carve`; their starts): always accessible and
    /// written back eagerly - also when the rest of the range is skipped -
    /// so guest memory there is current once its batch completes.
    hot: smallvec::SmallVec<[u64; HOT_MAX]>,
    /// Hot blocks freed in a row, each the block after the one before.
    run: u8,
}

/// The block of entry [lo, end) holding `addr`: its 64 KiB-aligned block,
/// clipped to the entry.
fn block_of(lo: u64, end: u64, addr: u64) -> (u64, u64) {
    let b = addr & !(BLOCK - 1);
    (b.max(lo), (b + BLOCK).min(end))
}

impl Entry {
    /// [a, b) lies inside one of the entry's hot blocks (the entry at `lo`).
    fn hot_holds(&self, lo: u64, a: u64, b: u64) -> bool {
        self.hot.iter().any(|&h| {
            let (h0, h1) = block_of(lo, self.end, h);
            h0 <= a && b <= h1
        })
    }

    /// [lo, end) without the hot blocks, in order.
    fn cold_runs(&self, lo: u64) -> smallvec::SmallVec<[(u64, u64); 36]> {
        let mut hs: smallvec::SmallVec<[(u64, u64); HOT_MAX]> = self.hot.iter().map(|&h| block_of(lo, self.end, h)).collect();
        hs.sort_unstable();
        let mut out = smallvec::SmallVec::new();
        let mut cur = lo;
        for (h0, h1) in hs {
            if h0 > cur {
                out.push((cur, h0));
            }
            cur = cur.max(h1);
        }
        if cur < self.end {
            out.push((cur, self.end));
        }
        out
    }
}

#[derive(Default)]
struct Stats {
    /// Ranges skipped at their first write-back (`tune lazy_first_kib`).
    firsts: u64,
    lazy_writebacks: u64,
    lazy_bytes: u64,
    faults: u64,
    io_touches: u64,
    readbacks: u64,
    readback_bytes: u64,
    readback_ns: u64,
    submit_waits: u64,
    protects: u64,
    /// Blocks touched alone (`carve`), and the eager copies of hot blocks
    /// in skipped write-backs (bytes).
    carves: u64,
    hot_bytes: u64,
    /// Eager-for-good ranges watched again (`tune lazy_retry`).
    retries: u64,
}

struct State {
    entries: BTreeMap<u64, Entry>,
    skips: u64,
    stats: Stats,
    /// Entries being read back with the state let go while the GPU copies
    /// (`tune lazy_unlocked`): [start, end). The entry stays lazy and
    /// protected until the copy is installed; whatever would change it or
    /// its pages waits (`wait_reading`), skips leave it eager.
    reading: Vec<(u64, u64)>,
    /// Starts of small ranges the CPU accessed (`strike`, `tune
    /// lazy_small_kib`): a new entry there is eager for good from the start.
    eager_starts: Option<std::collections::HashSet<u64>>,
}

static STATE: parking_lot::Mutex<State> = parking_lot::Mutex::new(State {
    entries: BTreeMap::new(),
    skips: 0,
    stats: Stats { firsts: 0, lazy_writebacks: 0, lazy_bytes: 0, faults: 0, io_touches: 0, readbacks: 0, readback_bytes: 0, readback_ns: 0, submit_waits: 0, protects: 0, carves: 0, hot_bytes: 0, retries: 0 },
    reading: Vec::new(),
    eager_starts: None,
});
/// Signalled when a readback of `State::reading` is installed.
static READ_DONE: parking_lot::Condvar = parking_lot::Condvar::new();

/// SOTC_PERF: readbacks with the state let go during the GPU copy, their
/// GPU time and install time (ns), and waits of others for one (count, ns).
pub static UNLOCKED_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Waits (the state let go meanwhile) until no readback in flight overlaps
/// [lo, hi).
fn wait_reading(g: &mut parking_lot::MutexGuard<'static, State>, lo: u64, hi: u64) {
    if !g.reading.iter().any(|&(a, b)| a < hi && lo < b) {
        return;
    }
    let t0 = std::time::Instant::now();
    while g.reading.iter().any(|&(a, b)| a < hi && lo < b) {
        READ_DONE.wait(g);
    }
    UNLOCKED_STATS[3].fetch_add(1, Ordering::Relaxed);
    UNLOCKED_STATS[4].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
}
/// What `source` needs of the ranges whose newest data a mirror window
/// holds (lazy and protected): start -> its end, the window buffer and the
/// start's offset there, its hot blocks. Kept beside `STATE` and changed
/// with it (`STATE` held, this lock taken inside it), so uploads look it up
/// without waiting for `STATE`, which a readback holds while it waits for
/// the GPU: ~1.5% of the graphics thread waited there in Quadratus's fight
/// (run 20261026-163101). A range leaves it before its readback starts:
/// an upload of it meanwhile reads guest memory, faults and waits for the
/// readback, as before (`tune lazy_index` 0: `source` takes `STATE`).
struct Src {
    end: u64,
    buf: vk::Buffer,
    off: u64,
    hot: smallvec::SmallVec<[u64; HOT_MAX]>,
}

static SOURCES: parking_lot::Mutex<BTreeMap<u64, Src>> = parking_lot::Mutex::new(BTreeMap::new());

/// `source` calls that found their lock held, and the nanoseconds they
/// waited for it (`STATE`, or `SOURCES` with `tune lazy_index`).
pub static SOURCE_WAITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Some range is tracked (its pages may be inaccessible).
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// Data a lazy range holds, served from mirror windows (`source`), count and
/// bytes of each: uploads copied from its window on the GPU; mirror
/// copy-ins left out (the window being filled holds it); copy-ins copied
/// from another window on the GPU.
pub static SOURCED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Uploads and copy-in spans `source` could not answer whole that took held
/// parts from windows (`sources`, `tune lazy_split`): uploads, their bytes
/// from windows; copy-in spans, their bytes from windows.
pub static SPLIT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Readbacks by the thread whose touch made them: our copy thread, our other
/// threads, the title's.
pub static READBACK_BY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Readbacks by the touch that made them -- the access and its thread, as
/// `fault` names it -- since the last report (with SOTC_PERF).
static READBACK_SITES: parking_lot::Mutex<Option<std::collections::HashMap<String, u64>>> = parking_lot::Mutex::new(None);

thread_local! {
    /// The touch `fault` is resolving on this thread (`READBACK_SITES`).
    static TOUCHER: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Names the readbacks `f` makes on this thread (`READBACK_SITES`).
fn as_toucher<R>(name: impl FnOnce() -> String, f: impl FnOnce() -> R) -> R {
    if sites_on() {
        let n = name();
        TOUCHER.with(|t| *t.borrow_mut() = Some(n));
    }
    let r = f();
    TOUCHER.with(|t| *t.borrow_mut() = None);
    r
}

/// SOTC_PERF: readbacks are counted by touch (`READBACK_SITES`).
fn sites_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SOTC_PERF").is_some())
}

/// Counts a readback for the calling thread (`READBACK_BY`) and, with
/// SOTC_PERF, for the touch being resolved (`READBACK_SITES`).
fn note_readback_thread() {
    let k = if crate::thread::current().is_some() {
        2
    } else if crate::log::thread_name() == "GPU-copy" {
        0
    } else {
        1
    };
    READBACK_BY[k].fetch_add(1, Ordering::Relaxed);
    if sites_on() {
        TOUCHER.with(|t| {
            if let Some(w) = t.borrow().as_ref() {
                *READBACK_SITES.lock().get_or_insert_with(Default::default).entry(w.clone()).or_default() += 1;
            }
        });
    }
}
/// Skips are numbered as they are decided; the newest whose batch has been
/// submitted.
static SUBMITTED: AtomicU64 = AtomicU64::new(0);

pub fn enabled() -> bool {
    crate::tune::get(crate::tune::LAZY_WB) != 0 && super::vk::ctx().ext_host.is_none() && !super::wbprobe::enabled()
}

/// 64 KiB blocks of the guest range entirely inside protected ranges, a bit
/// each: the CPU cannot write them without faulting into `fault` first, so
/// the write tracker leaves them out of its write-watch queries once it has
/// queried them after they were covered (writes.rs, `tune lazy_skip`).
/// Changed under STATE; each change is listed for the tracker
/// (`take_cover_events`), which queries the block again.
const COVER_SHIFT: u32 = 16;
const COVER_WORDS: usize = ((crate::mem::GUEST_END - crate::mem::GUEST_BASE) >> COVER_SHIFT >> 6) as usize;
static COVERED: [AtomicU64; COVER_WORDS] = [const { AtomicU64::new(0) }; COVER_WORDS];
static COVER_EVENTS: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());
static COVER_PENDING: AtomicBool = AtomicBool::new(false);

/// Marks the blocks entirely inside [lo, hi) covered or not (STATE held).
fn cover(lo: u64, hi: u64, on: bool) {
    let base = crate::mem::GUEST_BASE >> COVER_SHIFT;
    let (b0, b1) = ((lo + (1 << COVER_SHIFT) - 1) >> COVER_SHIFT, hi >> COVER_SHIFT);
    if b0 >= b1 || b0 < base || (b1 - base) as usize > COVER_WORDS * 64 {
        return;
    }
    let mut ev = COVER_EVENTS.lock();
    for b in b0..b1 {
        let i = (b - base) as usize;
        let bit = 1u64 << (i & 63);
        let old = if on { COVERED[i >> 6].fetch_or(bit, Ordering::AcqRel) } else { COVERED[i >> 6].fetch_and(!bit, Ordering::AcqRel) };
        if (old & bit != 0) != on {
            ev.push(b);
        }
    }
    if !ev.is_empty() {
        COVER_PENDING.store(true, Ordering::Release);
    }
}

/// Whether 64 KiB block `block` (address >> 16) is covered (see `COVERED`).
pub fn covered(block: u64) -> bool {
    let i = block.wrapping_sub(crate::mem::GUEST_BASE >> COVER_SHIFT) as usize;
    i < COVER_WORDS * 64 && COVERED[i >> 6].load(Ordering::Acquire) >> (i & 63) & 1 != 0
}

/// The blocks covered or uncovered since the last call (appended to `out`).
pub fn take_cover_events(out: &mut Vec<u64>) {
    if COVER_PENDING.load(Ordering::Acquire) && COVER_PENDING.swap(false, Ordering::AcqRel) {
        out.append(&mut COVER_EVENTS.lock());
    }
}

fn active() -> bool {
    ACTIVE.load(Ordering::SeqCst)
}

/// The pages entirely inside [addr, addr+size).
pub fn inner_pages(addr: u64, size: u64) -> Option<(u64, u64)> {
    let (lo, hi) = ((addr + 0xFFF) & !0xFFF, (addr + size) & !0xFFF);
    (lo < hi).then_some((lo, hi))
}

fn protect(st: &mut Stats, lo: u64, hi: u64, prot: u32) -> bool {
    let mut old = 0u32;
    st.protects += 1;
    unsafe { VirtualProtect(lo as _, (hi - lo) as usize, prot, &mut old) != 0 }
}

/// `protect` for each run.
fn protect_runs(st: &mut Stats, runs: &[(u64, u64)], prot: u32) -> bool {
    runs.iter().fold(true, |ok, &(a, b)| protect(st, a, b, prot) && ok)
}

/// Makes `runs` inaccessible, all or none: when one cannot be (pages there
/// not committed), those done already are made accessible again. An entry
/// is protected as a whole or not at all -- `fault` declines accesses to an
/// unprotected entry's pages, so a run left inaccessible under an entry
/// marked accessible would end the process at the next read there.
fn protect_all(st: &mut Stats, runs: &[(u64, u64)]) -> bool {
    for (i, &(a, b)) in runs.iter().enumerate() {
        if !protect(st, a, b, PAGE_NOACCESS) {
            let err = unsafe { windows_sys::Win32::Foundation::GetLastError() };
            protect_runs(st, &runs[..i], PAGE_READWRITE);
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 20 {
                crate::warn!("lazy write-back: {a:#x}-{b:#x} (run {} of {}) could not be protected (error {err}): the range stays accessible", i + 1, runs.len());
            }
            return false;
        }
    }
    true
}

/// The tracking state at `addr`, for exception reports: the entry holding
/// it, lazy or eager, protected, its hot blocks.
pub fn explain(addr: u64) -> String {
    let Some(g) = STATE.try_lock_for(std::time::Duration::from_millis(50)) else { return "state held".into() };
    match g.entries.range(..=addr).next_back() {
        Some((&lo, e)) if addr < e.end => {
            let page = addr & !0xFFF;
            format!(
                "in {lo:#x}-{:#x}: {}{}, {} touches, {} hot blocks{}",
                e.end,
                if e.lazy.is_some() { "lazy" } else { "eager" },
                if e.protected { ", protected" } else { "" },
                e.strikes,
                e.hot.len(),
                if e.hot_holds(lo, page, page + 0x1000) { " (this page's block hot)" } else { "" }
            )
        }
        _ => "untracked".into(),
    }
}

/// Runs `f` with the state locked when no tracked range overlaps [lo, hi)
/// that keeps pages inaccessible now (`tune arm_tracked` 1; 0: no tracked
/// range at all): the write protection of cold blocks (cpuwatch.rs) arms
/// blocks under it, so its protection changes and ours never interleave --
/// a range protects its pages again only after disarming the blocks there
/// (`after_write`), and our write-backs into a range disarm them first too.
/// Most tracked ranges are accessible -- eager, many for good -- and kept
/// ~95% of the blocks due for arming queried every epoch. None when one
/// overlaps.
pub fn without_ranges<R>(lo: u64, hi: u64, f: impl FnOnce() -> R) -> Option<R> {
    let g = STATE.lock();
    let any = crate::tune::get(crate::tune::ARM_TRACKED) == 0;
    if overlapping(&g, lo, hi).iter().any(|k| any || g.entries[k].protected || g.entries[k].lazy.is_some()) {
        return None;
    }
    Some(f())
}

/// Whether no protected or lazily held range overlaps [lo, hi) -- a read
/// there cannot fault into a readback (`copier`'s helpers); false while the
/// state is busy.
pub fn readable(lo: u64, hi: u64) -> bool {
    if !enabled() {
        return true;
    }
    let Some(g) = STATE.try_lock() else { return false };
    !overlapping(&g, lo, hi).iter().any(|k| g.entries[k].protected || g.entries[k].lazy.is_some())
}

/// SOTC_PERF: the pages of [lo, hi) inside tracked ranges, and of those the
/// protected (inaccessible) ones.
pub fn tracked_pages(lo: u64, hi: u64) -> (u64, u64) {
    let g = STATE.lock();
    let mut t = (0, 0);
    for (&k, e) in g.entries.range(..hi).rev().take_while(|(_, e)| e.end > lo) {
        let n = (e.end.min(hi) - k.max(lo)) >> 12;
        t.0 += n;
        if e.protected {
            t.1 += n;
        }
    }
    t
}

/// The guest ranges in [lo, hi) whose newest data the mirror buffer `buf`
/// holds (lazy), for the renderer's release of mirror blocks; None when the
/// state is busy (a readback holds it while it waits for the GPU).
pub fn held_by(buf: vk::Buffer, lo: u64, hi: u64) -> Option<Vec<(u64, u64)>> {
    if !active() {
        return Some(Vec::new());
    }
    let g = STATE.try_lock()?;
    Some(g.entries.range(..hi).rev().take_while(|(_, e)| e.end > lo).filter(|(_, e)| e.lazy.is_some_and(|(b, _)| b == buf)).map(|(&k, e)| (k, e.end)).collect())
}

/// Keys of the entries overlapping [lo, hi) (entries are disjoint).
fn overlapping(g: &State, lo: u64, hi: u64) -> Vec<u64> {
    g.entries.range(..hi).rev().take_while(|(_, e)| e.end > lo).map(|(k, _)| *k).collect()
}

/// A CPU access to entry `lo` while it was protected: a strike, its quiet
/// write-backs counted anew. A range under `tune lazy_small_kib` is eager
/// for good from its first: the title reads small GPU-written ranges in a
/// ring of 1 MiB slots once a cycle (0x1088X05000 +56 KiB, X14000 +76 KiB,
/// X28000 +80 KiB, X3d000 +72 KiB at Kuromori and Malus, run
/// 20261029-044231) -- each went lazy between its reads and was read back
/// up to `MAX_STRIKES` times, 3-6 ms each on the title's main thread and
/// job workers (13-18 readbacks a second).
fn strike(e: &mut Entry, lo: u64, starts: &mut Option<std::collections::HashSet<u64>>) {
    e.strikes += 1;
    e.quiet = 0;
    let small = crate::tune::get(crate::tune::LAZY_SMALL_KIB);
    if small > 0 && e.end - lo < (small as u64) << 10 {
        e.strikes = e.strikes.max(MAX_STRIKES);
        // (Its start remembered: the ring's slots are unmapped or replaced
        // between cycles, ~14 readbacks a second at Kuromori without it.)
        let set = starts.get_or_insert_with(Default::default);
        if set.len() >= 1 << 14 {
            set.clear();
        }
        set.insert(lo);
    }
}

/// Untouched write-backs after which a range of `bytes` with `strikes`
/// touches goes lazy: `LAZY_AFTER`, doubled per strike; with `tune
/// lazy_big_kib` (off) ranges that large never touched, after one (the
/// first eager write-back makes guest memory current and protects it, as
/// for any range).
fn lazy_after(bytes: u64, strikes: u32) -> u32 {
    let big = crate::tune::get(crate::tune::LAZY_BIG_KIB);
    if strikes == 0 && big > 0 && bytes >= (big as u64) << 10 {
        return 1;
    }
    LAZY_AFTER << strikes.min(4)
}

/// At submission: whether the mirror write-back of the inner pages
/// [lo, hi) can be skipped (the range is lazy; its newest data at
/// `buf`+`off`, `off` the mirror offset of `lo`); then the skip's number,
/// for `submitted` once the batch has been submitted, and the range's hot
/// blocks, which are still to be copied out. None: copy it out.
pub fn skip_writeback(lo: u64, hi: u64, buf: vk::Buffer, off: u64) -> Option<(u64, smallvec::SmallVec<[(u64, u64); HOT_MAX]>)> {
    let mut guard = STATE.lock();
    // (`tune lazy_first_kib`: a large range written for the first time --
    // nothing tracked over it -- protected now, before its batch runs, and
    // skipped like a lazy one: guest memory there holds what the mirror held
    // when its pages were made current for this batch, as an eager write-back
    // would leave it, and any access before or after the batch completes
    // reads the GPU's data back. Streamed world data, written once and read
    // by the GPU alone: ~90 MB written back in 100 ms each time, first
    // touches of new pages most of it, run 20261107-084005.)
    let first = crate::tune::get(crate::tune::LAZY_FIRST_KIB);
    if first > 0 && hi - lo >= (first as u64) << 10 && enabled() && overlapping(&guard, lo, hi).is_empty() {
        super::cpuwatch::touch(lo, hi - lo);
        let runs = [(lo, hi)];
        let State { entries, stats, .. } = &mut *guard;
        if protect_all(stats, &runs) {
            cover(lo, hi, true);
            ACTIVE.store(true, Ordering::SeqCst);
            entries.insert(lo, Entry { end: hi, quiet: LAZY_AFTER, strikes: 0, lazy: None, skip: 0, protected: true, hot: smallvec::SmallVec::new(), run: 0 });
            stats.firsts += 1;
        }
    }
    let State { entries, skips, stats, reading, .. } = &mut *guard;
    let e = entries.get_mut(&lo)?;
    if e.end != hi || !e.protected || e.strikes >= MAX_STRIKES || e.quiet < lazy_after(hi - lo, e.strikes) {
        return None;
    }
    // (Being read back: this batch's data goes out eagerly, after it.)
    if reading.iter().any(|&(a, b)| a < hi && lo < b) {
        return None;
    }
    *skips += 1;
    super::render::wb_log("lazy write-back skipped", lo, hi - lo, *skips);
    e.lazy = Some((buf, off));
    e.skip = *skips;
    SOURCES.lock().insert(lo, Src { end: hi, buf, off, hot: e.hot.clone() });
    let hot: smallvec::SmallVec<[(u64, u64); HOT_MAX]> = e.hot.iter().map(|&h| block_of(lo, hi, h)).collect();
    let hot_bytes: u64 = hot.iter().map(|&(a, b)| b - a).sum();
    stats.lazy_writebacks += 1;
    stats.lazy_bytes += hi - lo - hot_bytes;
    stats.hot_bytes += hot_bytes;
    Some((*skips, hot))
}

/// The batch with skips up to `skip` has been submitted.
pub fn submitted(skip: u64, seq: u64) {
    SUBMITTED.fetch_max(skip, Ordering::SeqCst);
    let mut q = SKIP_SEQS.lock();
    if q.len() >= 1024 {
        q.pop_front();
    }
    q.push_back((skip, seq));
}

/// Submitted batches' last skips and sequence numbers, in submission order
/// (the newest 1,024; skips are decided in that order, see `SUBMITTED`).
static SKIP_SEQS: parking_lot::Mutex<std::collections::VecDeque<(u64, u64)>> = parking_lot::Mutex::new(std::collections::VecDeque::new());

/// Whether the batch holding skip `skip` has completed: the first one
/// submitted with a last skip at or past it.
fn skip_completed(skip: u64) -> bool {
    let seq = match SKIP_SEQS.lock().iter().find(|e| e.0 >= skip) {
        Some(e) => e.1,
        None => return false,
    };
    super::render::completed_seq() >= seq
}

/// Readbacks' GPU copies (`read_back`): on the readback queue (the data's
/// batch had completed) and on the main queue, count and time (ns; SOTC_PERF).
pub static OWN_QUEUE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The readback queue for the data of skip `skip`: when its batch has
/// completed (`tune lazy_rb_queue`). On the main queue a readback runs after
/// every batch submitted so far: its GPU copy took 4.3 ms at boot against
/// 1.5 here (runs 20261031-081541, -075417); in the loads ~1.3-1.5 ms
/// either way, where stopping the guest threads for the install took more
/// (`thread::gated`).
fn own_queue(skip: u64) -> Option<&'static parking_lot::Mutex<vk::Queue>> {
    let q = super::vk::ctx().readback_queue.as_ref()?;
    (crate::tune::get(crate::tune::LAZY_RB_QUEUE) != 0 && skip_completed(skip)).then_some(q)
}

/// Readback service: mirror -> host staging on its own command buffer.
struct Readback {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    staging: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, u64)>,
}

unsafe impl Send for Readback {}

static READBACK: parking_lot::Mutex<Option<Readback>> = parking_lot::Mutex::new(None);
/// The readbacks that let the state go during the GPU copy (`tune
/// lazy_unlocked`): their own, so a readback holding the state never waits
/// for one that waits for the state.
static READBACK_UNLOCKED: parking_lot::Mutex<Option<Readback>> = parking_lot::Mutex::new(None);
/// The readbacks on the readback queue: their own, so none waits behind one
/// on the main queue.
static READBACK_OWN: parking_lot::Mutex<Option<Readback>> = parking_lot::Mutex::new(None);

/// Readback copies submitted and not seen done (`flight_report`, for the
/// stall report): (id, on the readback queue, submitted, bytes); and the
/// last one seen done.
static FLIGHT: parking_lot::Mutex<(u64, Vec<(u64, bool, std::time::Instant, u64)>, Option<std::time::Instant>)> = parking_lot::Mutex::new((0, Vec::new(), None));

fn flight_begin(own: bool, bytes: u64) -> u64 {
    let mut f = FLIGHT.lock();
    f.0 += 1;
    let id = f.0;
    f.1.push((id, own, std::time::Instant::now(), bytes));
    id
}

fn flight_end(id: u64) {
    let mut f = FLIGHT.lock();
    f.1.retain(|e| e.0 != id);
    f.2 = Some(std::time::Instant::now());
}

/// The readback copies in flight now, oldest first, and when the last one
/// ended (the stall report: a hang outside the main queue's batches, LOG
/// 2026-11-09).
pub fn flight_report() -> String {
    let Some(f) = FLIGHT.try_lock() else { return "readbacks: (locked)".into() };
    let now = std::time::Instant::now();
    let last = f.2.map_or("none done yet".to_string(), |t| format!("the last done {} ms ago", now.saturating_duration_since(t).as_millis()));
    if f.1.is_empty() {
        return format!("readbacks in flight: none ({last})");
    }
    let v: Vec<String> = f.1.iter().map(|&(_, own, t, b)| format!("{} KiB on the {} queue for {} ms", b >> 10, if own { "readback" } else { "main" }, now.saturating_duration_since(t).as_millis())).collect();
    format!("readbacks in flight: {} ({last})", v.join(", "))
}

/// Copies [off, off+size) of `buf` into `rb`'s staging buffer after all work
/// submitted so far; returns the staging's mapping.
fn stage(rb: &mut Option<Readback>, buf: vk::Buffer, off: u64, size: u64, queue: Option<&parking_lot::Mutex<vk::Queue>>) -> Result<*mut u8, String> {
    let c = super::vk::ctx();
    if rb.is_none() {
        unsafe {
            let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|e| e.to_string())?;
            let cmd = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(|e| e.to_string())?[0];
            let fence = c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?;
            *rb = Some(Readback { pool, cmd, fence, staging: None });
        }
    }
    let rb = rb.as_mut().unwrap();
    let _ = rb.pool;
    if rb.staging.as_ref().is_none_or(|s| s.3 < size) {
        if let Some((b, m, _, _)) = rb.staging.take() {
            unsafe { c.device.destroy_buffer(b, None) };
            c.free(m);
        }
        let n = size.next_multiple_of(1 << 20);
        let (b, m, p) = c.host_buffer(n, vk::BufferUsageFlags::TRANSFER_DST)?;
        rb.staging = Some((b, m, p, n));
    }
    let (sb, _, sp, _) = *rb.staging.as_ref().unwrap();
    let on = if queue.is_some() { "readback" } else { "main" };
    super::life::alive(super::life::BUFFER, vk::Handle::as_raw(buf), "lazy readback");
    unsafe {
        c.device.reset_fences(&[rb.fence]).map_err(|e| e.to_string())?;
        c.device.begin_command_buffer(rb.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
        let before = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        c.device.cmd_pipeline_barrier(rb.cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[before], &[], &[]);
        // (SOTC_GPU_DIAG: the copy between two checkpoints -- two of three
        // device losses on 2026-11-01 followed a readback whose copy never
        // completed.)
        super::vk::checkpoint_now(rb.cmd, || format!("lazy readback copy of {buf:?} +{off:#x} {size:#x} on the {on} queue begins"));
        c.device.cmd_copy_buffer(rb.cmd, buf, sb, &[vk::BufferCopy { src_offset: off, dst_offset: 0, size }]);
        super::vk::checkpoint_now(rb.cmd, || format!("lazy readback copy of {buf:?} +{off:#x} {size:#x} done"));
        let after = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        c.device.cmd_pipeline_barrier(rb.cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[after], &[], &[]);
        c.device.end_command_buffer(rb.cmd).map_err(|e| e.to_string())?;
    }
    // (SOTC_GPU_DIAG: readbacks that start with sparse binds in flight, and
    // how long they take -- the device losses' suspected wait, STATUS gap 7.)
    let binds = super::vk::binds_in_flight();
    let t0 = std::time::Instant::now();
    let id = flight_begin(queue.is_some(), size);
    let r = c.submit_to(queue.unwrap_or(&c.queue), &[rb.cmd], &[], &[], rb.fence);
    if r.is_err() {
        flight_end(id);
    }
    r?;
    let waited = c.wait_fence(rb.fence, "lazy write-back readback");
    if waited.is_ok() {
        flight_end(id);
    }
    waited.map_err(|e| {
        // (What the other GPU threads were doing: two device losses on
        // 2026-11-01 followed such a timeout, STATUS gap 7. SOTC_GPU_DIAG:
        // the sparse binds in flight too.)
        crate::error!(
            "lazy readback on the {on} queue [{}] not done (the fence waited through timeouts for 2 minutes, or the device was lost): {}; {}; {}",
            crate::log::thread_name(),
            super::rec::phase_report(),
            super::copier::state_report(),
            super::render::shared_state_report()
        );
        super::vk::log_pending_binds(&format!("readback on the {on} queue timed out ({binds} binds in flight at its start)"));
        format!("lazy write-back readback: {e}")
    })?;
    if binds > 0 {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        if n < 40 || n % 50 == 0 {
            crate::info!("lazy readback #{} on the {on} queue [{}] with {binds} sparse bind(s) in flight at its start: {} us", n + 1, crate::log::thread_name(), t0.elapsed().as_micros());
        }
    }
    Ok(sp)
}

/// Copies the staged data at `sp` (guest `dst` onwards) into the guest
/// ranges `runs`; `unprotect` makes the pages accessible right before the
/// copy (`guarded`: they were inaccessible until then).
fn install(sp: *mut u8, dst: u64, size: u64, guarded: bool, runs: &[(u64, u64)], unprotect: impl FnOnce()) {
    for &(a, b) in runs {
        super::wbprobe::note_range(a, b - a, 4);
        crate::addrlog::note(if guarded { "lazy readback, guarded" } else { "lazy readback, open" }, a, b, 0);
    }
    // (Directly: the memory map lock may be held by this thread. Our copy is
    // not a CPU write of the range: forgotten before a harvest can see it --
    // the harvest lock around the copy and the reset, not the guest threads'
    // suspension: harvests of the graphics CP waited for that, ~2.5% of its
    // time at Malus, run 20261029-005918.)
    let copy = || {
        for &(a, b) in runs {
            debug_assert!(dst <= a && b <= dst + size);
            unsafe { std::ptr::copy_nonoverlapping(sp.add((a - dst) as usize), a as *mut u8, (b - a) as usize) };
            crate::mem::reset_write_watch(a, b - a);
        }
    };
    // (`unprotect` makes the pages accessible: from then until the copy is
    // in, no guest thread runs - `tune lazy_hold`. The harvest lock is then
    // taken without parking and let go once they run again: a park or an
    // unpark there could wait for a bucket lock a held guest thread holds,
    // `mem::harvest_lock_spin`. Pages that were accessible all along:
    // nothing to hold the threads for.)
    if guarded && crate::tune::get(crate::tune::LAZY_HOLD) != 0 {
        let h = crate::thread::hold_guest_threads(|| {
            unprotect();
            let h = crate::mem::harvest_lock_spin();
            copy();
            h
        });
        let gave_up = h.is_err();
        drop(h);
        if gave_up {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 10 {
                crate::warn!("lazy write-back: readback of {dst:#x}+{size:#x} went on without the harvest lock (not taken in 50 ms with the guest threads held; {})", crate::mem::harvest_locks_report());
            }
        }
    } else {
        unprotect();
        let _h = crate::mem::harvest_lock();
        copy();
    }
}

/// Copies [off, off+size) of `buf` into guest memory at `dst`, after all work
/// submitted so far: the parts of it in `runs` (guest ranges); `unprotect`
/// makes the pages accessible right before the copy (`guarded`: they were
/// inaccessible until then).
fn read_back(buf: vk::Buffer, off: u64, size: u64, dst: u64, guarded: bool, runs: &[(u64, u64)], unprotect: impl FnOnce(), skip: u64) -> Result<(), String> {
    let queue = own_queue(skip);
    let t0 = std::time::Instant::now();
    let mut g = if queue.is_some() { READBACK_OWN.lock() } else { READBACK.lock() };
    let sp = stage(&mut g, buf, off, size, queue)?;
    let k = if queue.is_some() { 0 } else { 2 };
    OWN_QUEUE[k].fetch_add(1, Ordering::Relaxed);
    OWN_QUEUE[k + 1].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    install(sp, dst, size, guarded, runs, unprotect);
    Ok(())
}

/// Locks the state once the batches of the skips of the entries overlapping
/// [lo, hi) have been submitted (a readback then includes their writes).
/// The decision and the submission happen in one renderer call that takes
/// none of the locks a caller here may hold.
fn lock_submitted(lo: u64, hi: u64) -> parking_lot::MutexGuard<'static, State> {
    let t0 = std::time::Instant::now();
    let mut waited = false;
    loop {
        let mut g = STATE.lock();
        wait_reading(&mut g, lo, hi);
        let need = overlapping(&g, lo, hi).iter().filter_map(|k| g.entries[k].lazy.map(|_| g.entries[k].skip)).max().unwrap_or(0);
        if need <= SUBMITTED.load(Ordering::SeqCst) {
            if waited {
                g.stats.submit_waits += 1;
            }
            return g;
        }
        drop(g);
        waited = true;
        if t0.elapsed() > std::time::Duration::from_secs(2) {
            crate::error!("lazy write-back: skip {need} of {lo:#x}-{hi:#x} not submitted after 2 s; reading back without it");
            let mut g = STATE.lock();
            g.stats.submit_waits += 1;
            return g;
        }
        std::thread::yield_now();
    }
}

/// Makes entry `lo` accessible, reading it back first when lazy; it is
/// eager afterwards. `touched`: a CPU access (a strike).
fn resolve(g: &mut State, lo: u64, touched: bool) {
    let State { entries, stats, eager_starts, .. } = g;
    let Some(e) = entries.get_mut(&lo) else { return };
    let (hi, lazy, skip) = (e.end, e.lazy.take(), e.skip);
    // (No longer a source from now on: before the readback.)
    SOURCES.lock().remove(&lo);
    // (Hot blocks are accessible and current: the rest only.)
    let runs = e.cold_runs(lo);
    let protected = std::mem::replace(&mut e.protected, false);
    if protected {
        // (Before the pages turn accessible: the write tracker queries them
        // again from now on.)
        for &(a, b) in &runs {
            cover(a, b, false);
        }
    }
    if touched {
        strike(e, lo, eager_starts);
    }
    match lazy {
        // (The GPU's data is staged while the pages are still inaccessible,
        // then copied in with the title's threads held: a title thread
        // writing there between the pages turning accessible and the copy
        // would have its write buried under it - at a stage's load the
        // title puts new objects in memory a lazy range held, from several
        // threads at once.)
        Some((buf, off)) => {
            super::render::wb_log(if touched { "lazy read-back on CPU access" } else { "lazy read-back" }, lo, hi - lo, 0);
            let t0 = std::time::Instant::now();
            let unprotect = || {
                if protected {
                    protect_runs(stats, &runs, PAGE_READWRITE);
                }
            };
            if let Err(e) = read_back(buf, off, hi - lo, lo, protected, &runs, unprotect, skip) {
                crate::error!("lazy write-back of {lo:#x}-{hi:#x}: {e}");
                // (The pages accessible regardless: nothing else will.)
                if protected {
                    protect_runs(stats, &runs, PAGE_READWRITE);
                }
            }
            stats.readbacks += 1;
            note_readback_thread();
            stats.readback_bytes += runs.iter().map(|&(a, b)| b - a).sum::<u64>();
            stats.readback_ns += t0.elapsed().as_nanos() as u64;
            slow_readback(lo, hi, t0, if touched { "the range, touched" } else { "the range" });
        }
        None => {
            if protected {
                protect_runs(stats, &runs, PAGE_READWRITE);
            }
        }
    }
}

/// `resolve` of a lazy entry for a fault (`tune lazy_unlocked`): the GPU
/// copies its data into staging with the state let go, the entry marked
/// `reading` -- lazy and protected as it was, uploads still sourcing the
/// mirror -- then it is installed as `resolve` does. Anything that would
/// change the entry or its pages waits for it (`wait_reading`), skips leave
/// it eager meanwhile; the graphics CP's skip decisions at each submission,
/// the completion thread's write-backs elsewhere and faults on other ranges
/// no longer wait behind the GPU (a readback waits for all work submitted,
/// 3-6 ms at ~786 MHz; its lock waits were 0.8-2.7% of the graphics thread
/// at Gaius to Malus, run 20261029-044231). False when the entry is not lazy.
fn resolve_unlocked(g: &mut parking_lot::MutexGuard<'static, State>, lo: u64, touched: bool) -> bool {
    let Some((hi, Some((buf, off)), skip)) = g.entries.get(&lo).map(|e| (e.end, e.lazy, e.skip)) else { return false };
    super::render::wb_log(if touched { "lazy read-back on CPU access" } else { "lazy read-back" }, lo, hi - lo, 0);
    let t0 = std::time::Instant::now();
    g.reading.push((lo, hi));
    // (Its own staging, taken without the state: never waited for by a
    // readback that holds the state.)
    let (staged, rb) = parking_lot::MutexGuard::unlocked(g, || {
        let mut rb = READBACK_UNLOCKED.lock();
        let r = stage(&mut rb, buf, off, hi - lo, own_queue(skip));
        (r, rb)
    });
    let t1 = std::time::Instant::now();
    let State { entries, stats, reading, eager_starts, .. } = &mut **g;
    // (Unchanged meanwhile: whatever would change it waited.)
    if let Some(e) = entries.get_mut(&lo) {
        e.lazy = None;
        SOURCES.lock().remove(&lo);
        let runs = e.cold_runs(lo);
        let protected = std::mem::replace(&mut e.protected, false);
        if protected {
            for &(a, b) in &runs {
                cover(a, b, false);
            }
        }
        if touched {
            strike(e, lo, eager_starts);
        }
        let mut unprotect = || {
            if protected {
                protect_runs(stats, &runs, PAGE_READWRITE);
            }
        };
        match staged {
            Ok(sp) => install(sp, lo, hi - lo, protected, &runs, unprotect),
            Err(err) => {
                crate::error!("lazy write-back of {lo:#x}-{hi:#x}: {err}");
                // (The pages accessible regardless: nothing else will.)
                unprotect();
            }
        }
        stats.readbacks += 1;
        note_readback_thread();
        stats.readback_bytes += runs.iter().map(|&(a, b)| b - a).sum::<u64>();
        stats.readback_ns += t0.elapsed().as_nanos() as u64;
    }
    drop(rb);
    reading.retain(|&r| r != (lo, hi));
    READ_DONE.notify_all();
    UNLOCKED_STATS[0].fetch_add(1, Ordering::Relaxed);
    UNLOCKED_STATS[1].fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
    UNLOCKED_STATS[2].fetch_add(t1.elapsed().as_nanos() as u64, Ordering::Relaxed);
    slow_readback(lo, hi, t0, if touched { "the range, touched" } else { "the range" });
    true
}

/// Readbacks over 300 us (they wait for all submitted GPU work): where and
/// on which thread, the first 100.
fn slow_readback(lo: u64, hi: u64, t0: std::time::Instant, what: &str) {
    if t0.elapsed() > std::time::Duration::from_micros(300) {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 100 {
            crate::info!("lazy write-back: readback of {lo:#x}-{hi:#x} ({what}) took {:.2} ms [{}]", t0.elapsed().as_secs_f64() * 1e3, crate::log::thread_name());
        }
    }
}

/// Makes the block of entry `lo` holding `addr` current and accessible alone
/// (`tune lazy_carve`): read back when the entry is lazy, the rest of the
/// entry as it was. The block is hot from now on: written back eagerly,
/// never protected again. Our own threads read a few words of large
/// GPU-written ranges (descriptors loaded from memory at shader
/// preparation, ring copies of GPU-written data); a whole-range touch kept
/// such ranges eager - written back whole every batch.
fn carve(g: &mut State, lo: u64, addr: u64) {
    let State { entries, stats, .. } = g;
    let Some(e) = entries.get_mut(&lo) else { return };
    let skip = e.skip;
    let (b0, b1) = block_of(lo, e.end, addr);
    let next = e.hot.last().is_some_and(|&h| block_of(lo, e.end, h).1 == b0);
    e.run = if next { e.run.saturating_add(1) } else { 0 };
    e.hot.push(b0);
    // (The block no longer a source from now on: before its readback.)
    if let Some(s) = SOURCES.lock().get_mut(&lo) {
        s.hot.push(b0);
    }
    stats.carves += 1;
    // (As `resolve`: uncovered before the pages turn accessible.)
    cover(b0, b1, false);
    match e.lazy {
        Some((buf, off)) => {
            super::render::wb_log("lazy read-back of a block on CPU access", b0, b1 - b0, 0);
            let t0 = std::time::Instant::now();
            let unprotect = || {
                protect(stats, b0, b1, PAGE_READWRITE);
            };
            if let Err(err) = read_back(buf, off + (b0 - lo), b1 - b0, b0, true, &[(b0, b1)], unprotect, skip) {
                crate::error!("lazy write-back of {b0:#x}-{b1:#x}: {err}");
                protect(stats, b0, b1, PAGE_READWRITE);
            }
            stats.readbacks += 1;
            note_readback_thread();
            stats.readback_bytes += b1 - b0;
            stats.readback_ns += t0.elapsed().as_nanos() as u64;
            slow_readback(b0, b1, t0, "its block alone");
        }
        None => {
            protect(stats, b0, b1, PAGE_READWRITE);
        }
    }
}

fn update_active(g: &State) {
    if g.entries.is_empty() {
        ACTIVE.store(false, Ordering::SeqCst);
    }
}

/// Lazy ranges an eager write-back copied out whole (`before_write`, `tune
/// lazy_covered`): count and bytes.
pub static DROPPED_COVERED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Lazy ranges struck for a write-back of another extent (`tune lazy_moved`).
pub static MOVED: AtomicU64 = AtomicU64::new(0);
/// `tune lazy_untouched`: lazy ranges an eager write-back landed on none of,
/// left as they were before it and after it; write-backs not tracked for
/// such a range inside their extent.
pub static UNTOUCHED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Completion thread, before an eager write-back into [addr, addr+size):
/// ranges there accessible (lazy ones read back first: the write-back is
/// newer only where it lands). `covered(lo, hi)`: the write-back copies
/// every page of [lo, hi) out of its window -- copied whole, or all its
/// pages marked --, so a lazy range inside [addr, addr+size) it covers is
/// made accessible unread (`tune lazy_covered`; the window's copy is its
/// newest data, this batch's writes and the rest): such write-backs read
/// their ranges back only to overwrite them, 471 of 1,615 readbacks in a
/// session's five loads (run 20261031-212304).
/// (`src`: the window and offset of `addr` the write-back copies from, when
/// known; `marked(lo, hi)`: how many pages of [lo, hi) it copies -- SOTC_PERF's
/// samples of the readbacks it makes.)
pub fn before_write(addr: u64, size: u64, covered: impl Fn(u64, u64) -> bool, src: Option<(vk::Buffer, u64)>, marked: impl Fn(u64, u64) -> u64) {
    if !active() {
        return;
    }
    let drop_covered_on = crate::tune::get(crate::tune::LAZY_COVERED) != 0;
    let moved_on = crate::tune::get(crate::tune::LAZY_MOVED) != 0;
    let untouched_on = crate::tune::get(crate::tune::LAZY_UNTOUCHED) != 0;
    let inner = inner_pages(addr, size);
    let mut g = lock_submitted(addr, addr + size);
    for k in overlapping(&g, addr, addr + size) {
        // (A hot block's own eager copy: its pages are accessible, the rest
        // of the range stays as it is.)
        if g.entries[&k].hot_holds(k, addr, addr + size) {
            continue;
        }
        let end = g.entries[&k].end;
        // (`tune lazy_untouched`: none of its pages is written back here --
        // it stays lazy and protected, its data where it was.)
        if untouched_on && g.entries[&k].lazy.is_some() {
            let (a, e) = (k.max(addr & !0xFFF), end.min((addr + size + 0xFFF) & !0xFFF));
            if e > a && marked(a, e) == 0 {
                UNTOUCHED[0].fetch_add(1, Ordering::Relaxed);
                continue;
            }
        }
        if drop_covered_on && g.entries[&k].lazy.is_some() && addr <= k && end <= addr + size && covered(k, end) {
            drop_covered(&mut g, k);
            continue;
        }
        // (`tune lazy_moved`: a lazy range read back for a write-back of
        // another extent -- the title's GPU-written regions moving between
        // frames -- takes a strike, which the write-back's own range
        // inherits (`after_write`): after a few moves such regions stay
        // eager, an eager copy instead of a readback with the title's
        // threads held.)
        if moved_on && g.entries[&k].lazy.is_some() && inner != Some((k, end)) {
            let State { entries, eager_starts, .. } = &mut *g;
            if let Some(e) = entries.get_mut(&k) {
                strike(e, k, eager_starts);
            }
            MOVED.fetch_add(1, Ordering::Relaxed);
        }
        // (Named by how the write-back lies over the range: containing it,
        // or overlapping it with that share of its length.)
        let inside = addr <= k && end <= addr + size;
        // (SOTC_PERF: the first 40 such readbacks and one in 300 after --
        // the write-back's extent, the pages it copies of the range, and
        // whether the range's data lies in the window it copies from.)
        if sites_on() && g.entries[&k].lazy.is_some() {
            static N: AtomicU64 = AtomicU64::new(0);
            let n = N.fetch_add(1, Ordering::Relaxed);
            if n < 40 || n % 300 == 0 {
                let (lbuf, loff) = g.entries[&k].lazy.unwrap();
                let (a, e) = (k.max(addr & !0xFFF), end.min((addr + size + 0xFFF) & !0xFFF));
                let same = src.map_or("no window known".to_string(), |(sb, so)| {
                    if sb != lbuf {
                        "another window".to_string()
                    } else if so as i128 + (k as i128 - addr as i128) == loff as i128 {
                        "the same window, same offsets".to_string()
                    } else {
                        format!("the same window, offsets {:#x} apart", (so as i128 + (k as i128 - addr as i128) - loff as i128))
                    }
                });
                crate::info!(
                    "lazy write-back: readback #{n} for an eager write-back {addr:#x}+{size:#x} [{}] over lazy {k:#x}-{end:#x} ({} pages, {} of the {} it lands on copied by it; inside {inside}); the range's data in {}",
                    crate::log::thread_name(),
                    (end - k) >> 12,
                    if e > a { marked(a, e) } else { 0 },
                    if e > a { (e - a) >> 12 } else { 0 },
                    same
                );
            }
        }
        as_toucher(
            || if inside { format!("an eager write-back containing the range [{}]", crate::log::thread_name()) } else { format!("an eager write-back over {}% of the range [{}]", ((end.min(addr + size) - k.max(addr)) * 100).checked_div(end - k).unwrap_or(0), crate::log::thread_name()) },
            || resolve(&mut g, k, false),
        );
    }
}

/// Makes entry `lo` accessible without reading it back (`resolve` with the
/// GPU's data dropped): the eager write-back about to land copies every
/// page of it out (`before_write`).
fn drop_covered(g: &mut State, lo: u64) {
    let State { entries, stats, .. } = g;
    let Some(e) = entries.get_mut(&lo) else { return };
    let hi = e.end;
    if e.lazy.take().is_some() {
        DROPPED_COVERED[0].fetch_add(1, Ordering::Relaxed);
        DROPPED_COVERED[1].fetch_add(hi - lo, Ordering::Relaxed);
    }
    SOURCES.lock().remove(&lo);
    let runs = e.cold_runs(lo);
    if std::mem::replace(&mut e.protected, false) {
        for &(a, b) in &runs {
            cover(a, b, false);
        }
        protect_runs(stats, &runs, PAGE_READWRITE);
    }
}

/// Completion thread, after an eager write-back into [addr, addr+size)
/// (`mirror`: of data the VRAM mirror holds, at `src` -- buffer and offset
/// of `addr` -- when known): its inner pages protected, the range one
/// write-back quieter. (`landed(lo, hi)`: it wrote a page of [lo, hi).)
pub fn after_write(addr: u64, size: u64, mirror: bool, src: Option<(vk::Buffer, u64)>, landed: impl Fn(u64, u64) -> bool) {
    let on = enabled() && mirror;
    if !on && !active() {
        return;
    }
    let Some((lo, hi)) = inner_pages(addr, size) else { return };
    let mut g = lock_submitted(lo, hi);
    // (A hot block's own eager copy, `skip_writeback`: nothing changes.)
    if let Some((&k, e)) = g.entries.range(..=lo).next_back() {
        if lo < e.end && e.hot_holds(k, lo, hi) {
            return;
        }
    }
    // (Overlapping entries of other extents give way; without tracking, all.
    // With `tune lazy_small_kib` the new one keeps their strikes: the ring
    // ranges' extents change with their contents.)
    let inherit = crate::tune::get(crate::tune::LAZY_SMALL_KIB) > 0;
    let untouched_on = on && crate::tune::get(crate::tune::LAZY_UNTOUCHED) != 0;
    let mut strikes = 0;
    let mut kept = false;
    for k in overlapping(&g, lo, hi) {
        if !on || k != lo || g.entries[&k].end != hi {
            // (`tune lazy_untouched`: a lazy range it wrote no page of stays
            // as it is -- and this extent untracked, entries being disjoint.)
            if untouched_on && g.entries[&k].lazy.is_some() && !landed(k.max(lo), g.entries[&k].end.min(hi)) {
                kept = true;
                UNTOUCHED[1].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if inherit {
                strikes = strikes.max(g.entries[&k].strikes);
            }
            resolve(&mut g, k, false);
            g.entries.remove(&k);
        }
    }
    if !on {
        update_active(&g);
        return;
    }
    if kept {
        UNTOUCHED[2].fetch_add(1, Ordering::Relaxed);
        return;
    }
    ACTIVE.store(true, Ordering::SeqCst);
    let State { entries, stats, eager_starts, .. } = &mut *g;
    // (A small range where one was accessed before: eager for good.)
    let small = crate::tune::get(crate::tune::LAZY_SMALL_KIB);
    if small > 0 && hi - lo < (small as u64) << 10 && eager_starts.as_ref().is_some_and(|s| s.contains(&lo)) {
        strikes = MAX_STRIKES;
    }
    let e = entries.entry(lo).or_insert(Entry { end: hi, quiet: 0, strikes, lazy: None, skip: 0, protected: false, hot: smallvec::SmallVec::new(), run: 0 });
    if e.strikes >= MAX_STRIKES {
        // (`tune lazy_retry`: every that many write-backs an eager-for-good
        // range is watched again -- one strike short of eager for good, its
        // pages protected: untouched for `lazy_after` write-backs it goes
        // lazy, a CPU access makes it eager for good again. Touches early in
        // a run kept ranges eager for good for all of it: 0x104f450000 +2.25
        // MiB, read four times by our graphics thread ~5 s after the start,
        // then written back whole every batch, run 20261029-114245.)
        let retry = crate::tune::get(crate::tune::LAZY_RETRY);
        if retry <= 0 {
            return;
        }
        e.quiet = e.quiet.saturating_add(1);
        if (e.quiet as i64) < retry {
            return;
        }
        e.strikes = MAX_STRIKES - 1;
        e.quiet = 0;
        stats.retries += 1;
    }
    e.quiet = e.quiet.saturating_add(1);
    if !e.protected {
        // (Armed cold blocks there writable first: cpuwatch.rs. Hot blocks
        // stay accessible.)
        super::cpuwatch::touch(lo, hi - lo);
        let runs = e.cold_runs(lo);
        e.protected = protect_all(stats, &runs);
        if e.protected {
            for &(a, b) in &runs {
                cover(a, b, true);
            }
            // (`tune lazy_eager_source`: guest memory and the mirror hold the
            // same now and the CPU cannot write it unnoticed -- uploads copy
            // it from the mirror on the GPU instead of reading guest memory,
            // which would fault and count as a CPU access: the ring copier's
            // reads kept the title's large GPU-written ranges eager for good,
            // written back every batch. A touch drops it, as for lazy ranges.)
            if let Some((buf, off)) = src.filter(|_| crate::tune::get(crate::tune::LAZY_EAGER_SOURCE) != 0) {
                SOURCES.lock().insert(lo, Src { end: hi, buf, off: off + (lo - addr), hot: e.hot.clone() });
            }
        }
    }
}

/// Before the mirror window buffer `buf` goes out of service: its lazy data
/// read back to guest memory. (Renderer, never while it submits a batch.)
pub fn release_buffer(buf: vk::Buffer) {
    if !active() {
        return;
    }
    let mut g = STATE.lock();
    wait_reading(&mut g, 0, u64::MAX);
    let keys: Vec<u64> = g.entries.iter().filter(|(_, e)| e.lazy.is_some_and(|(b, _)| b == buf)).map(|(k, _)| *k).collect();
    for k in keys {
        resolve(&mut g, k, false);
    }
    // (Eager ranges' sources there too, `tune lazy_eager_source`: the buffer's
    // handle may come back for another window.)
    SOURCES.lock().retain(|_, s| s.buf != buf);
}

/// Before the OS itself reads or writes guest memory [addr, addr+len) (file
/// I/O: it fails on inaccessible pages instead of faulting): ranges there
/// current and accessible.
pub fn touch(addr: u64, len: u64) {
    if !active() || len == 0 {
        return;
    }
    let mut g = lock_submitted(addr, addr + len);
    for k in overlapping(&g, addr, addr + len) {
        if g.entries[&k].protected || g.entries[&k].lazy.is_some() {
            g.stats.io_touches += 1;
            as_toucher(|| format!("file I/O [{}]", crate::log::thread_name()), || resolve(&mut g, k, true));
        }
    }
}

/// Memory map, before [lo, hi) is unmapped or its protection changes (its
/// lock held): ranges there current and no longer tracked.
pub fn settle(lo: u64, hi: u64) {
    if !active() {
        return;
    }
    let mut g = lock_submitted(lo, hi);
    for k in overlapping(&g, lo, hi) {
        as_toucher(|| format!("a memory map change [{}]", crate::log::thread_name()), || resolve(&mut g, k, false));
        g.entries.remove(&k);
    }
    update_active(&g);
}

/// Ranges dropped unread by `discard` and their bytes.
pub static DISCARDED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Memory map, before [lo, hi) is unmapped (its lock held; `tune
/// lazy_discard`): ranges inside it stop being tracked without being read
/// back -- their pages are decommitted next, the GPU's data there is no
/// one's any more -- accessible again; ranges reaching past it as `settle`.
/// The title remaps memory during loads: each readback waited for all GPU
/// work submitted, with the memory map held, 5-12 ms in Phalanx's,
/// Basaran's and Kuromori's loads (run 20261027-203440), and the graphics
/// thread's lookups waited behind it (28-42% of its slow submissions there,
/// run -201507).
pub fn discard(lo: u64, hi: u64) {
    if !active() {
        return;
    }
    if crate::tune::get(crate::tune::LAZY_DISCARD) == 0 {
        return settle(lo, hi);
    }
    let mut g = STATE.lock();
    wait_reading(&mut g, lo, hi);
    // (A range reaching past [lo, hi) keeps data there: settled whole.)
    if overlapping(&g, lo, hi).iter().any(|k| *k < lo || g.entries[k].end > hi) {
        drop(g);
        return settle(lo, hi);
    }
    for k in overlapping(&g, lo, hi) {
        let State { entries, stats, .. } = &mut *g;
        let Some(e) = entries.remove(&k) else { continue };
        SOURCES.lock().remove(&k);
        if e.protected {
            let runs = e.cold_runs(k);
            for &(a, b) in &runs {
                cover(a, b, false);
            }
            protect_runs(stats, &runs, PAGE_READWRITE);
        }
        if e.lazy.is_some() {
            DISCARDED[0].fetch_add(1, Ordering::Relaxed);
            DISCARDED[1].fetch_add(e.end - k, Ordering::Relaxed);
        }
    }
    update_active(&g);
}

/// Exception handler: an access violation at `addr` (not an execution).
/// True when it was a tracked range (now current and accessible) or one
/// another thread made accessible meanwhile: the access is retried.
pub fn fault(addr: u64, exec: bool, who: impl FnOnce() -> String) -> bool {
    if !active() || exec {
        return false;
    }
    {
        let mut g = lock_submitted(addr, addr + 1);
        if let Some((&lo, &Entry { end, protected, strikes, .. })) = g.entries.range(..=addr).next_back() {
            let page = addr & !0xFFF;
            if addr < end && protected && !g.entries[&lo].hot_holds(lo, page, page + 0x1000) {
                g.stats.faults += 1;
                // (Named once: the touch log, and with SOTC_PERF the
                // readbacks it makes, `READBACK_SITES`.)
                let mut who = Some(who);
                let mut named: Option<String> = None;
                let mut name = || named.get_or_insert_with(|| who.take().map_or_else(String::new, |f| f())).clone();
                // (One block of a larger range: that block alone, up to
                // `HOT_MAX` of them; then the range as a whole. Scans -
                // texture hashes, copies - start at the range's first page
                // or go on block after block: the third in a row resolves
                // the whole range. Shader preparation reads a descriptor
                // table's blocks here and there, now and then two
                // neighbours.)
                let (b0, _) = block_of(lo, end, addr);
                let e = &g.entries[&lo];
                let next = e.hot.last().is_some_and(|&h| block_of(lo, end, h).1 == b0);
                let scan = addr - lo < 0x1000 || (next && e.run as i64 >= crate::tune::get(crate::tune::LAZY_SCAN_RUN));
                // (Only for our own threads, which read a few words or
                // write as the CP orders: a title thread's write into a hot
                // block could be buried under the block's whole copy-out
                // where a page-marked write-back would have left it.)
                let ours = crate::thread::current().is_none();
                let carving = crate::tune::get(crate::tune::LAZY_CARVE) != 0 && ours && strikes < MAX_STRIKES && end - lo > BLOCK && (g.entries[&lo].hot.len() as i64) < crate::tune::get(crate::tune::LAZY_HOT_MAX).min(HOT_MAX as i64) && !scan;
                // (The first touches of each large range, while it can still
                // go lazy: who keeps it eager.)
                if strikes < MAX_STRIKES && end - lo >= 1 << 20 {
                    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if N.fetch_add(1, Ordering::Relaxed) < 200 {
                        if carving {
                            crate::info!("lazy write-back: {lo:#x}-{end:#x} touched at {addr:#x} by {} (its block alone, {} hot)", name(), g.entries[&lo].hot.len() + 1);
                        } else {
                            crate::info!("lazy write-back: {lo:#x}-{end:#x} touched at {addr:#x} by {} (touch {})", name(), strikes + 1);
                        }
                    }
                }
                // (`tune lazy_own_free`: our own threads reading an eager
                // range -- guest memory current there -- is no strike: the
                // ring copier's uploads made the title's large GPU-written
                // ranges eager for good, copied back every batch, while
                // uploads take lazy ranges' data from the mirror window. A
                // touch that reads a lazy range back still counts.)
                let touched = !(ours && crate::tune::get(crate::tune::LAZY_OWN_FREE) != 0 && g.entries[&lo].lazy.is_none());
                if sites_on() {
                    let n = name();
                    TOUCHER.with(|t| *t.borrow_mut() = Some(n));
                }
                if carving {
                    carve(&mut g, lo, addr);
                } else if crate::tune::get(crate::tune::LAZY_UNLOCKED) == 0 || !resolve_unlocked(&mut g, lo, touched) {
                    resolve(&mut g, lo, touched);
                }
                TOUCHER.with(|t| *t.borrow_mut() = None);
                return true;
            }
        }
    }
    // (Raced with another thread resolving or dropping the range.)
    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(addr as _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
    n != 0 && mbi.State == MEM_COMMIT && mbi.Protect & PAGE_GUARD == 0 && mbi.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) != 0
}

/// Where the newest data of guest [addr, addr+len) is when a lazy range holds
/// all of it -- guest memory stale and inaccessible there: the mirror buffer
/// and offset (the batch that wrote it submitted already, ahead of anything
/// recorded now). None: guest memory has it, or part of it. Our uploads copy
/// such data on the GPU instead of reading guest memory, which would fault
/// and bring the whole range back (`tune lazy_source`).
pub fn source(addr: u64, len: u64) -> Option<(vk::Buffer, u64)> {
    if !active() || len == 0 || crate::tune::get(crate::tune::LAZY_SOURCE) == 0 {
        return None;
    }
    // (A hot block of the range overlapping: guest memory has that part.)
    let in_hot = |lo: u64, end: u64, hot: &[u64]| {
        hot.iter().any(|&h| {
            let (h0, h1) = block_of(lo, end, h);
            h0 < addr + len && addr < h1
        })
    };
    if crate::tune::get(crate::tune::LAZY_INDEX) != 0 {
        let g = lock_timed(&SOURCES);
        let (&lo, s) = g.range(..=addr).next_back()?;
        if addr + len > s.end || in_hot(lo, s.end, &s.hot) {
            return None;
        }
        return Some((s.buf, s.off + (addr - lo)));
    }
    let g = lock_timed(&STATE);
    let (&lo, e) = g.entries.range(..=addr).next_back()?;
    let (buf, off) = e.lazy?;
    if addr + len > e.end || !e.protected || in_hot(lo, e.end, &e.hot) {
        return None;
    }
    Some((buf, off + (addr - lo)))
}

/// The parts of [addr, addr+len) whose newest copy a lazy write-back holds
/// in a mirror window, its hot blocks left out (guest memory has those):
/// (start, end, window buffer, its offset there), in address order, into
/// `out` (`tune lazy_split`). `source` answers only a range wholly inside
/// one held range and clear of its hot blocks; any other upload or copy-in
/// over held data read guest memory and faulted, block by block or the
/// whole range brought back (~90% of the touches in loads were our copy
/// thread's, run 20261031-193440). Uses the index (`tune lazy_index`).
pub fn sources(addr: u64, len: u64, out: &mut smallvec::SmallVec<[(u64, u64, vk::Buffer, u64); 4]>) {
    out.clear();
    if !active() || len == 0 || crate::tune::get(crate::tune::LAZY_SOURCE) == 0 || crate::tune::get(crate::tune::LAZY_INDEX) == 0 {
        return;
    }
    let end = addr + len;
    let g = lock_timed(&SOURCES);
    // (Held ranges do not overlap: from the last one starting below the end
    // back to the first ending past the start.)
    let mut found: smallvec::SmallVec<[(u64, &Src); 4]> = smallvec::SmallVec::new();
    for (&lo, s) in g.range(..end).rev() {
        if s.end <= addr {
            break;
        }
        found.push((lo, s));
    }
    for &(lo, s) in found.iter().rev() {
        let (a, b) = (lo.max(addr), s.end.min(end));
        let mut hot: smallvec::SmallVec<[(u64, u64); HOT_MAX]> = s.hot.iter().map(|&h| block_of(lo, s.end, h)).filter(|&(h0, h1)| h0 < b && a < h1).collect();
        hot.sort_unstable();
        let mut cur = a;
        for (h0, h1) in hot {
            if h0 > cur {
                out.push((cur, h0, s.buf, s.off + (cur - lo)));
            }
            cur = cur.max(h1);
        }
        if cur < b {
            out.push((cur, b, s.buf, s.off + (cur - lo)));
        }
    }
}

/// Locks `m` for `source`, counting the times it was held and the wait
/// (`SOURCE_WAITS`).
fn lock_timed<T>(m: &'static parking_lot::Mutex<T>) -> parking_lot::MutexGuard<'static, T> {
    if let Some(g) = m.try_lock() {
        return g;
    }
    let t0 = std::time::Instant::now();
    let g = m.lock();
    SOURCE_WAITS[0].fetch_add(1, Ordering::Relaxed);
    SOURCE_WAITS[1].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    g
}

/// The tracking state of the range an eager write-back of [addr, addr+size)
/// would make lazy (`tune sub_trace` lines).
pub fn describe(addr: u64, size: u64) -> String {
    let Some((lo, hi)) = inner_pages(addr, size) else { return "no whole pages".into() };
    let g = STATE.lock();
    match g.entries.get(&lo) {
        Some(e) if e.end == hi => format!(
            "{} after {} quiet write-backs, {} touches, {} hot blocks{}",
            if e.lazy.is_some() { "lazy" } else if e.strikes >= MAX_STRIKES { "eager for good" } else { "eager" },
            e.quiet,
            e.strikes,
            e.hot.len(),
            if e.protected { ", protected" } else { "" }
        ),
        Some(e) => format!("tracked with another extent ({:#x}..{:#x})", lo, e.end),
        None => "untracked".into(),
    }
}

/// Report line.
pub fn report() {
    let g = STATE.lock();
    if g.entries.is_empty() && g.stats.lazy_writebacks == 0 {
        return;
    }
    let s = &g.stats;
    let lazy = g.entries.values().filter(|e| e.lazy.is_some()).count();
    let eager_for_good = g.entries.values().filter(|e| e.strikes >= MAX_STRIKES).count();
    crate::info!(
        "lazy write-backs: {} skipped ({} ranges at their first write-back; {} MiB; hot blocks of them copied out {} MiB), {} faults ({} freed a block alone), {} file I/O touches, {} readbacks ({} MiB, {} ms; their GPU copies on the readback queue {}, {} ms, on the main queue {}, {} ms; guest threads held {} times: stopping {} ms, installing {} ms, resuming {} ms, threads left in gated waits {}), {} waits for submission, {} protection changes; {} ranges tracked, {} lazy now, {} eager for good ({} watched again); from mirror windows instead of guest memory: uploads {} ({} MiB), copy-ins left out {} ({} MiB), copy-ins from another window {} ({} MiB); held parts of other ranges: uploads {} ({} MiB), copy-in spans {} ({} MiB); readbacks by our copy thread {}, our other threads {}, the title's {}; lazy ranges an eager write-back copied out whole, dropped unread {} ({} MiB); struck for a write-back of another extent {}; written back at once as their window was replaced in their batch {}; left as they were by write-backs landing on none of their pages (`lazy_untouched`) {} before, {} after, those write-backs untracked {}",
        s.lazy_writebacks,
        s.firsts,
        s.lazy_bytes >> 20,
        s.hot_bytes >> 20,
        s.faults,
        s.carves,
        s.io_touches,
        s.readbacks,
        s.readback_bytes >> 20,
        s.readback_ns / 1_000_000,
        OWN_QUEUE[0].load(Ordering::Relaxed),
        OWN_QUEUE[1].load(Ordering::Relaxed) / 1_000_000,
        OWN_QUEUE[2].load(Ordering::Relaxed),
        OWN_QUEUE[3].load(Ordering::Relaxed) / 1_000_000,
        crate::thread::HOLDS[0].load(Ordering::Relaxed),
        crate::thread::HOLDS[1].load(Ordering::Relaxed) / 1_000_000,
        crate::thread::HOLDS[2].load(Ordering::Relaxed) / 1_000_000,
        crate::thread::HOLDS[3].load(Ordering::Relaxed) / 1_000_000,
        crate::thread::HOLDS[4].load(Ordering::Relaxed),
        s.submit_waits,
        s.protects,
        g.entries.len(),
        lazy,
        eager_for_good,
        s.retries,
        SOURCED[0].load(Ordering::Relaxed),
        SOURCED[1].load(Ordering::Relaxed) >> 20,
        SOURCED[2].load(Ordering::Relaxed),
        SOURCED[3].load(Ordering::Relaxed) >> 20,
        SOURCED[4].load(Ordering::Relaxed),
        SOURCED[5].load(Ordering::Relaxed) >> 20,
        SPLIT[0].load(Ordering::Relaxed),
        SPLIT[1].load(Ordering::Relaxed) >> 20,
        SPLIT[2].load(Ordering::Relaxed),
        SPLIT[3].load(Ordering::Relaxed) >> 20,
        READBACK_BY[0].load(Ordering::Relaxed),
        READBACK_BY[1].load(Ordering::Relaxed),
        READBACK_BY[2].load(Ordering::Relaxed),
        DROPPED_COVERED[0].load(Ordering::Relaxed),
        DROPPED_COVERED[1].load(Ordering::Relaxed) >> 20,
        MOVED.load(Ordering::Relaxed),
        super::render::LAZY_DEAD_SKIPS.load(Ordering::Relaxed),
        UNTOUCHED[0].load(Ordering::Relaxed),
        UNTOUCHED[1].load(Ordering::Relaxed),
        UNTOUCHED[2].load(Ordering::Relaxed)
    );
    if let Some(m) = READBACK_SITES.lock().take().filter(|m| !m.is_empty()) {
        let mut v: Vec<(String, u64)> = m.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        let total: u64 = v.iter().map(|e| e.1).sum();
        let top: Vec<String> = v.iter().take(12).map(|(w, n)| format!("{n}x {w}")).collect();
        crate::info!("lazy write-back readbacks by touch since the last report ({total}): {}", top.join("; "));
    }
    let u: [u64; 5] = std::array::from_fn(|i| UNLOCKED_STATS[i].load(Ordering::Relaxed));
    if u[0] + u[3] != 0 {
        crate::info!("lazy write-backs read back with the state let go (`tune lazy_unlocked`): {} (GPU copy {} ms, install {} ms); waits of others for one {} ({} ms)", u[0], u[1] / 1_000_000, u[2] / 1_000_000, u[3], u[4] / 1_000_000);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(end: u64, hot: &[u64]) -> Entry {
        Entry { end, quiet: 0, strikes: 0, lazy: None, skip: 0, protected: true, hot: hot.iter().copied().collect(), run: 0 }
    }

    /// Blocks are 64 KiB-aligned and clipped to the range; the cold runs
    /// are the range without its hot blocks, in order.
    #[test]
    fn hot_blocks_and_cold_runs() {
        let lo = 0x10_0000_3000;
        let e = entry(0x10_0004_8000, &[]);
        assert_eq!(e.cold_runs(lo).as_slice(), &[(lo, 0x10_0004_8000)]);
        // (First block clipped at the start, last at the end.)
        assert_eq!(block_of(lo, e.end, lo + 0x10), (lo, 0x10_0001_0000));
        assert_eq!(block_of(lo, e.end, 0x10_0004_7000), (0x10_0004_0000, 0x10_0004_8000));
        let e = entry(0x10_0004_8000, &[0x10_0002_0000, lo]);
        assert_eq!(e.cold_runs(lo).as_slice(), &[(0x10_0001_0000, 0x10_0002_0000), (0x10_0003_0000, 0x10_0004_8000)]);
        assert!(e.hot_holds(lo, 0x10_0002_0000, 0x10_0003_0000));
        assert!(e.hot_holds(lo, lo, 0x10_0001_0000));
        assert!(!e.hot_holds(lo, 0x10_0002_f000, 0x10_0003_1000));
        assert!(!e.hot_holds(lo, lo, 0x10_0004_8000));
        // (Every block hot: nothing cold.)
        let e = entry(0x10_0002_0000, &[0x10_0001_0000, lo]);
        assert!(e.cold_runs(lo).is_empty());
    }

    /// `source` from the index: data wholly inside a lazy range, outside its
    /// hot blocks, at the range's mirror offset.
    #[test]
    fn source_from_index() {
        use ash::vk::Handle;
        let lo = 0x7f_0000_0000;
        let buf = vk::Buffer::from_raw(0x1234);
        ACTIVE.store(true, Ordering::SeqCst);
        SOURCES.lock().insert(lo, Src { end: lo + 0x4_0000, buf, off: 0x100_0000, hot: smallvec::smallvec![lo + 0x2_0000] });
        assert_eq!(source(lo + 0x1000, 0x100), Some((buf, 0x100_1000)));
        assert_eq!(source(lo + 0x3_0000, 0x1_0000), Some((buf, 0x103_0000)));
        // (Past the end, inside or across the hot block, before the start.)
        assert_eq!(source(lo + 0x3_f000, 0x2000), None);
        assert_eq!(source(lo + 0x2_0100, 0x10), None);
        assert_eq!(source(lo + 0x1_f000, 0x2000), None);
        assert_eq!(source(lo - 0x1000, 0x10), None);
        SOURCES.lock().remove(&lo);
        assert_eq!(source(lo + 0x1000, 0x100), None);
    }

    /// `protect_all`: a run that cannot be protected (a page there not
    /// committed) leaves every run accessible, none inaccessible.
    #[test]
    fn protect_all_or_none() {
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree};
        let protection = |a: u64| {
            let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            unsafe { VirtualQuery(a as _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
            mbi.Protect
        };
        unsafe {
            let p = VirtualAlloc(std::ptr::null(), 0x4000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as u64;
            assert_ne!(p, 0);
            let mut st = Stats::default();
            // (All committed: each run inaccessible.)
            assert!(protect_all(&mut st, &[(p, p + 0x1000), (p + 0x2000, p + 0x3000)]));
            assert_eq!(protection(p), PAGE_NOACCESS);
            assert_eq!(protection(p + 0x2000), PAGE_NOACCESS);
            assert_eq!(protection(p + 0x1000), PAGE_READWRITE);
            protect_runs(&mut st, &[(p, p + 0x1000), (p + 0x2000, p + 0x3000)], PAGE_READWRITE);
            // (The third run holds a page not committed: the first two are
            // made accessible again.)
            VirtualFree(p as _, 0x1000, MEM_DECOMMIT);
            let q = p + 0x1000;
            assert!(!protect_all(&mut st, &[(q, q + 0x1000), (q + 0x1000, q + 0x2000), (p, p + 0x1000)]));
            assert_eq!(protection(q), PAGE_READWRITE);
            assert_eq!(protection(q + 0x1000), PAGE_READWRITE);
            assert_eq!(protection(q + 0x2000), PAGE_READWRITE);
            VirtualFree(p as _, 0, MEM_RELEASE);
        }
    }
}
