//! Asynchronous guest-memory copies into the upload ring (`tune
//! async_copies`): the CPs reserve ring space and queue the copy; the
//! `GPU-copy` thread performs it, so the copies (~1 us each, mostly cache
//! misses on data the title's threads just wrote on other cores, ~75,000 per
//! second in Trico's cave) leave the CPs' critical path.
//!
//! Ordering: a batch is submitted only once its copies are done (`wait`
//! before the submit, see `rec::Rec::submit`); before the CP writes guest
//! memory itself (WRITE_DATA, DMA_DATA, COPY_DATA, DUMP_CONST_RAM: the
//! renderer's `sync_write`), queued copies of that memory are finished first
//! (`wait_overlapping`). Copies read guest memory up to that point later than
//! at record time; what changes it in between is either later CP work (waited
//! for, above), GPU write-backs landing (which a binding forwards on top of
//! its copy anyway) or the title's threads, which do not overwrite data GPU
//! work they submitted still reads.

use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

struct Job {
    dst: *mut u8,
    src: u64,
    len: usize,
    seq: u64,
}

// SAFETY: `dst` points into the upload ring, which outlives the process's
// use of the queue; the CP that queued the job does not touch those bytes
// before the job is done.
unsafe impl Send for Job {}

static QUEUE: Mutex<VecDeque<Job>> = Mutex::new(VecDeque::new());
static CV: Condvar = Condvar::new();
static SLEEPING: AtomicBool = AtomicBool::new(false);
/// Sequence numbers of the last queued and the last finished copy.
static QUEUED: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);
/// The copies the copy thread took from the queue, not all done yet: guest
/// [lo, hi) and sequence number. A few at a time (`TAKE_BYTES`): 200,000 copies
/// a second, each taking the queue's lock from the CPs queuing them, were 1.6%
/// of the graphics CP's time parked on it at colossus 13.
static TAKEN: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());
static DONE_LOCK: Mutex<()> = Mutex::new(());
static DONE_CV: Condvar = Condvar::new();
static WAITERS: AtomicU64 = AtomicU64::new(0);
static STARTED: std::sync::Once = std::sync::Once::new();
/// Copies performed and waits for them (SOTC_PERF).
pub static COPIES: AtomicU64 = AtomicU64::new(0);
/// Copies made by the queuing CP itself while the copy thread slept.
pub static INLINE: AtomicU64 = AtomicU64::new(0);
/// Copies queued while the copy thread slept (each wakes it; SOTC_PERF).
pub static WAKES: AtomicU64 = AtomicU64::new(0);
/// Copies a waiting CP made itself (`tune copy_help`; SOTC_PERF).
pub static HELPS: AtomicU64 = AtomicU64::new(0);
/// Copies waiting CPs are making: guest [lo, hi) and sequence number.
static HELPED: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());
/// Copies finished before an earlier one (`complete`).
static FINISHED: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());

/// The pieces large copies are queued in for waiting CPs to share.
const HELP_PIECE: usize = 256 << 10;
/// The copy thread takes copies up to this many bytes at a time (at least one).
const TAKE_BYTES: usize = 32 << 10;
/// And at most this many.
const TAKE_MAX: usize = 32;

/// Copies up to this size are made by the CP when the copy thread sleeps
/// (`tune copy_inline`): waking it costs more than such a copy.
const INLINE_MAX: usize = 16 << 10;
pub static WAITS: AtomicU64 = AtomicU64::new(0);
pub static WAIT_NS: AtomicU64 = AtomicU64::new(0);

/// Queues a copy of guest [src, src+len) to `dst` (upload ring bytes nothing
/// reads before `wait` returns for the result); returns its sequence number
/// (0: copied already).
pub fn copy(dst: *mut u8, src: u64, len: usize) -> u64 {
    STARTED.call_once(|| {
        crate::thread::spawn_host("GPU-copy", 4 << 20, Box::new(run)).expect("copy thread");
    });
    // (A small copy while the copy thread sleeps: made here. It reads guest
    // memory now, as the queued copies would before the batch's submit, and
    // writes ring bytes only this copy owns.)
    if len <= INLINE_MAX && SLEEPING.load(Ordering::SeqCst) && crate::tune::get(crate::tune::COPY_INLINE) != 0 {
        let d = unsafe { std::slice::from_raw_parts_mut(dst, len) };
        super::resources::copy_from_guest_with(d, src, true);
        INLINE.fetch_add(1, Ordering::Relaxed);
        return 0;
    }
    // (`tune copy_help`: large copies in pieces, so a waiting CP can make
    // some while the copy thread makes others -- the loads' texture copies
    // are megabytes each, which a helper could not share.)
    let piece = if crate::tune::get(crate::tune::COPY_HELP) != 0 { HELP_PIECE } else { usize::MAX };
    let seq = {
        let mut q = QUEUE.lock();
        let (mut seq, mut off) = (0, 0);
        while off < len {
            let n = (len - off).min(piece);
            seq = QUEUED.load(Ordering::Relaxed) + 1;
            QUEUED.store(seq, Ordering::Release);
            q.push_back(Job { dst: unsafe { dst.add(off) }, src: src + off as u64, len: n, seq });
            off += n;
        }
        seq
    };
    if SLEEPING.load(Ordering::SeqCst) {
        WAKES.fetch_add(1, Ordering::Relaxed);
        CV.notify_one();
    }
    seq
}

/// Copy `seq` done: `DONE` moves past every copy finished in a row from it
/// (copies finish out of order once waiting CPs help, `tune copy_help`).
fn complete(seq: u64) {
    {
        let mut f = FINISHED.lock();
        let mut done = DONE.load(Ordering::Acquire);
        if seq == done + 1 {
            done = seq;
            while f.remove(&(done + 1)) {
                done += 1;
            }
            DONE.store(done, Ordering::Release);
        } else {
            f.insert(seq);
        }
    }
    if WAITERS.load(Ordering::SeqCst) != 0 {
        let _g = DONE_LOCK.lock();
        DONE_CV.notify_all();
    }
}

/// The next queued copy for a waiting CP to make: not over memory the lazy
/// write-back holds or protects (its fault would read the range back on the
/// CP's thread), nor while the queue or that state is busy.
fn take_for_help() -> Option<Job> {
    let mut q = QUEUE.try_lock()?;
    let j = q.front()?;
    let (lo, hi) = (j.src, j.src + j.len as u64);
    if !super::lazywb::readable(lo, hi) {
        return None;
    }
    let j = q.pop_front()?;
    // (Under the queue's lock: `reads_pending` finds it in one or the other.)
    HELPED.lock().push((lo, hi, j.seq));
    Some(j)
}

/// Waits until copy `seq` and all before it are done. With `tune copy_help`
/// the waiting thread makes queued copies itself meanwhile: in loads the
/// copy thread fell behind and the graphics CP waited for it up to ~300 ms
/// a second, a quarter of the loads' longest submissions (run
/// 20261031-045042).
pub fn wait(seq: u64) {
    if DONE.load(Ordering::Acquire) >= seq {
        return;
    }
    let t0 = std::time::Instant::now();
    WAITS.fetch_add(1, Ordering::Relaxed);
    WAITERS.fetch_add(1, Ordering::SeqCst);
    if SLEEPING.load(Ordering::SeqCst) {
        let _q = QUEUE.lock();
        CV.notify_one();
    }
    let help = crate::tune::get(crate::tune::COPY_HELP) != 0;
    let mut g = DONE_LOCK.lock();
    while DONE.load(Ordering::Acquire) < seq {
        if help {
            if let Some(j) = take_for_help() {
                drop(g);
                let dst = unsafe { std::slice::from_raw_parts_mut(j.dst, j.len) };
                super::resources::copy_from_guest_with(dst, j.src, true);
                HELPED.lock().retain(|e| e.2 != j.seq);
                HELPS.fetch_add(1, Ordering::Relaxed);
                complete(j.seq);
                g = DONE_LOCK.lock();
                continue;
            }
        }
        DONE_CV.wait_for(&mut g, std::time::Duration::from_micros(200));
    }
    drop(g);
    WAITERS.fetch_sub(1, Ordering::SeqCst);
    WAIT_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Copies queued and done so far (cheap, for slow slot waits).
pub fn counts() -> (u64, u64) {
    (QUEUED.load(Ordering::Acquire), DONE.load(Ordering::Acquire))
}

/// The copy thread's state, for stall reports.
pub fn state_report() -> String {
    let c = TAKEN.lock().first().copied().unwrap_or_default();
    let queued = QUEUE.try_lock().map_or("?".to_string(), |q| q.len().to_string());
    format!(
        "copies #{} done of #{} ({queued} in the queue; copying {}; {} waiting, {} being made by waiting CPs)",
        DONE.load(Ordering::Acquire),
        QUEUED.load(Ordering::Acquire),
        if c.2 != 0 { format!("{:#x}-{:#x} #{}", c.0, c.1, c.2) } else { "nothing".into() },
        WAITERS.load(Ordering::Relaxed),
        HELPED.try_lock().map_or(0, |h| h.len())
    )
}

/// Whether a queued or running copy reads guest [addr, addr+len).
pub fn reads_pending(addr: u64, len: u64) -> bool {
    if DONE.load(Ordering::Acquire) >= QUEUED.load(Ordering::Acquire) {
        return false;
    }
    let hi = addr + len.max(1);
    {
        let q = QUEUE.lock();
        if q.iter().any(|j| j.src < hi && addr < j.src + j.len as u64) || HELPED.lock().iter().any(|e| e.0 < hi && addr < e.1) {
            return true;
        }
    }
    TAKEN.lock().iter().any(|c| c.0 < hi && addr < c.1)
}

/// Before guest [addr, addr+len) is written by the CP: waits for the queued
/// copies that read it.
pub fn wait_overlapping(addr: u64, len: u64) {
    if DONE.load(Ordering::Acquire) >= QUEUED.load(Ordering::Acquire) {
        return;
    }
    let hi = addr + len.max(1);
    let mut need = 0;
    {
        let q = QUEUE.lock();
        for j in q.iter().rev() {
            if j.src < hi && addr < j.src + j.len as u64 {
                need = j.seq;
                break;
            }
        }
    }
    if need == 0 {
        need = TAKEN.lock().iter().filter(|c| c.0 < hi && addr < c.1).map(|c| c.2).max().unwrap_or(0);
    }
    // (Copies waiting CPs are making.)
    need = HELPED.lock().iter().filter(|e| e.0 < hi && addr < e.1).map(|e| e.2).fold(need, u64::max);
    if need != 0 {
        wait(need);
    }
}

fn run() {
    crate::log::set_thread_name("GPU-copy");
    crate::thread::raise_priority();
    let mut placed = 0;
    let mut jobs: Vec<Job> = Vec::with_capacity(TAKE_MAX);
    loop {
        crate::thread::place_poller(&mut placed);
        {
            let mut q = QUEUE.lock();
            if q.is_empty() {
                drop(q);
                // (Copies arrive within microseconds of each other while a
                // CP records: stay awake briefly, `tune copy_spin_us`.)
                let spin = std::time::Duration::from_micros(crate::tune::get(crate::tune::COPY_SPIN_US).max(0) as u64);
                crate::thread::spin_until(spin, || QUEUED.load(Ordering::Acquire) != DONE.load(Ordering::Acquire));
                q = QUEUE.lock();
                while q.is_empty() {
                    SLEEPING.store(true, Ordering::SeqCst);
                    CV.wait(&mut q);
                    SLEEPING.store(false, Ordering::SeqCst);
                }
            }
            // (Under the queue's lock: `reads_pending` finds them in one or
            // the other.)
            let mut taken = TAKEN.lock();
            let mut bytes = 0;
            while let Some(j) = q.front() {
                if !jobs.is_empty() && (bytes + j.len > TAKE_BYTES || jobs.len() == TAKE_MAX) {
                    break;
                }
                bytes += j.len;
                let j = q.pop_front().unwrap();
                taken.push((j.src, j.src + j.len as u64, j.seq));
                jobs.push(j);
            }
        }
        for job in jobs.drain(..) {
            let dst = unsafe { std::slice::from_raw_parts_mut(job.dst, job.len) };
            super::resources::copy_from_guest_with(dst, job.src, true);
            COPIES.fetch_add(1, Ordering::Relaxed);
            complete(job.seq);
        }
        TAKEN.lock().clear();
    }
}
