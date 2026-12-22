//! Mutexes, condition variables, rwlocks, semaphores and event flags.
//!
//! Guest objects are pointer-sized handles; the guest variable holds a pointer to
//! a host object. Zero (and small constants) are static initializers that are
//! created lazily on first use.

use super::errno::*;
use super::sce;
use crate::hle::{Registry, cstr};
use crate::{reg, sysv};
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const MUTEX_MAGIC: u64 = 0x4242_4D55_5445_5801;
const COND_MAGIC: u64 = 0x4242_434F_4E44_5601;
const RW_MAGIC: u64 = 0x4242_5257_4C4B_0001;
const SEMA_MAGIC: u64 = 0x4242_5345_4D41_0001;
const EF_MAGIC: u64 = 0x4242_4546_4C47_0001;
const MATTR_MAGIC: u64 = 0x4242_4D41_5454_0001;

pub const MUTEX_ERRORCHECK: i32 = 1;
pub const MUTEX_RECURSIVE: i32 = 2;
pub const MUTEX_NORMAL: i32 = 3;
pub const MUTEX_ADAPTIVE: i32 = 4;

static INIT_LOCK: Mutex<()> = Mutex::new(());

fn tid() -> u64 {
    crate::thread::current().map(|t| t.id).unwrap_or(u64::MAX)
}

/// Relative timeout in microseconds -> deadline.
fn deadline_us(us: u64) -> Instant {
    Instant::now() + Duration::from_micros(us)
}

/// Absolute CLOCK_REALTIME timespec -> deadline.
unsafe fn deadline_abs(ts: *const i64) -> Option<Instant> {
    if ts.is_null() {
        return None;
    }
    let (sec, nsec) = unsafe { (*ts, *ts.add(1)) };
    let target = Duration::new(sec.max(0) as u64, nsec.clamp(0, 999_999_999) as u32);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    Some(Instant::now() + target.saturating_sub(now))
}

// ---------------------------------------------------------------------------
// Mutex

/// The start of every guest-visible sync object (the guest variable points at
/// it): laid out like the FreeBSD/PS4 libkernel structure the title's libc was
/// compiled against, which it reads and writes directly -- e.g. another port's libc.prx
/// sets `PMUTEX_FLAG_PRIVATE` with `or dword [mutex+0x20], 0x100` right after
/// scePthreadMutexInit (libc+0x5d81c). None of our own state lives here.
#[repr(C)]
pub struct GuestPrefix([u32; 32]);

impl GuestPrefix {
    const fn zero() -> Self {
        GuestPrefix([0; 32])
    }
    /// `struct pthread_mutex`: `m_lock` (struct umutex, 0x20 bytes), then
    /// `m_flags` (+0x20) whose low byte is the mutex type.
    const fn mutex(kind: i32) -> Self {
        let mut p = [0u32; 32];
        p[8] = (kind as u32) & 0xff;
        GuestPrefix(p)
    }
}

/// Guest mutex: an atomic owner word (lock-free when uncontended), a short
/// spin before parking (the engine's job workers take one queue lock in
/// tight loops: parking on every contended acquisition made them spend most
/// of their time in kernel sleeps and wake-ups), then a condition variable.
#[repr(C)]
pub struct GMutex {
    guest: GuestPrefix,
    magic: u64,
    kind: i32,
    name: String,
    /// Owner thread id (0: free).
    owner: AtomicU64,
    /// Recursion count (changed by the owner only).
    count: std::sync::atomic::AtomicU32,
    /// Threads parked (or about to park) on `cv`.
    waiters: std::sync::atomic::AtomicU32,
    park: Mutex<()>,
    cv: Condvar,
    /// SOTC_PERF contention statistics (see `lock_report`): lock calls,
    /// acquisitions that found the mutex taken, time-stamp counter ticks spent
    /// acquiring those and holding the mutex, and when it was last taken.
    stats: [AtomicU64; 4],
    taken_at: AtomicU64,
}

/// Every guest mutex (SOTC_PERF reports the most contended ones).
static MUTEXES: Mutex<Vec<&'static GMutex>> = Mutex::new(Vec::new());

fn lock_stats_on() -> bool {
    crate::gpu::render::perf_on()
}

fn tsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// SOTC_PERF: the guest mutexes waited on most since the last call (wait and
/// hold times in ms of time-stamp counter ticks at `tsc_hz`), or None.
pub fn lock_report(tsc_hz: f64) -> Option<String> {
    static LAST: Mutex<Option<std::collections::HashMap<u64, [u64; 4]>>> = Mutex::new(None);
    let all: Vec<&'static GMutex> = MUTEXES.lock().clone();
    let mut last = LAST.lock();
    let prev = last.get_or_insert_with(Default::default);
    let mut rows: Vec<(&'static GMutex, [u64; 4])> = all
        .iter()
        .map(|m| {
            let now: [u64; 4] = std::array::from_fn(|k| m.stats[k].load(Ordering::Relaxed));
            let p = prev.insert(*m as *const GMutex as u64, now).unwrap_or([0; 4]);
            (*m, std::array::from_fn(|k| now[k].wrapping_sub(p[k])))
        })
        .filter(|(_, d)| d[1] != 0)
        .collect();
    // (Lock statistics need `perf_hot`; the job workers' waits are counted
    // with SOTC_PERF alone.)
    if rows.is_empty() && JOB_WAIT_STATS[0].load(Ordering::Relaxed) == 0 {
        return None;
    }
    rows.sort_by_key(|(_, d)| std::cmp::Reverse(d[2]));
    let ms = |t: u64| t as f64 / tsc_hz * 1e3;
    let total_wait: f64 = rows.iter().map(|(_, d)| ms(d[2])).sum();
    let top: Vec<String> = rows
        .iter()
        .take(6)
        .map(|(m, d)| format!("'{}'@{:#x} {} locks, {} contended, wait {:.0} ms, held {:.0} ms", m.name, *m as *const GMutex as u64, d[0], d[1], ms(d[2]), ms(d[3])))
        .collect();
    let jw: [u64; 3] = std::array::from_fn(|k| JOB_WAIT_STATS[k].swap(0, Ordering::Relaxed));
    Some(format!(
        "guest locks/s: {} contended mutexes, {:.0} ms waited; {}; job workers' idle waits {} ({} ended by a change, {} by the time limit)",
        rows.len(),
        total_wait,
        top.join("; "),
        jw[0],
        jw[1],
        jw[2]
    ))
}

// (Spins and host-thread yields before a contended lock parks: tune
// `mutex_spins` / `mutex_yields`.)

/// The job scheduler's idle waits (`tune job_wake`): a count that every
/// change which can make a job runnable moves -- an unlock of the
/// scheduler's mutex outside its idle path (a job queued or finished) and
/// the GPU's end-of-pipe writes (`job_wake`) --, the scheduler's mutex (the
/// `GMutex` its first idle unlock released), and the idle workers waiting
/// for the count to move.
static JOB_GEN: AtomicU64 = AtomicU64::new(0);
static JOB_MUTEX: AtomicU64 = AtomicU64::new(0);
static JOB_WAITERS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static JOB_PARK: Mutex<()> = Mutex::new(());
static JOB_CV: Condvar = Condvar::new();
/// SOTC_PERF: idle waits, those ended by a change, by the time limit.
pub static JOB_WAIT_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

thread_local! {
    /// `JOB_GEN` when this thread last took the scheduler's mutex.
    static JOB_GEN_AT_LOCK: std::cell::Cell<u64> = const { std::cell::Cell::new(u64::MAX) };
}

/// Something may have made a job runnable: idle job workers look again.
pub fn job_wake() {
    JOB_GEN.fetch_add(1, Ordering::SeqCst);
    if JOB_WAITERS.load(Ordering::SeqCst) != 0 {
        let _g = JOB_PARK.lock();
        JOB_CV.notify_all();
    }
}

/// After taking mutex `m`: notes the change count for the scheduler's.
#[inline]
fn job_note_lock(m: &GMutex) {
    if m as *const GMutex as u64 == JOB_MUTEX.load(Ordering::Relaxed) {
        JOB_GEN_AT_LOCK.set(JOB_GEN.load(Ordering::SeqCst));
    }
}

/// After unlocking mutex `m`: when it was the title's job scheduler finding
/// no runnable job (`title_patches::job_idle_unlock`), `tune job_idle` 1
/// yields the host thread, n >= 2 also waits after n such rounds in a row
/// (rounds less than 200 us apart): until a change since this thread took
/// the mutex (`job_wake`; `tune job_wake` 1), up to ~0.5 ms -- or sleeps
/// ~0.5 ms (`job_wake` 0). Another unlock of the scheduler's mutex is such
/// a change.
fn job_idle_backoff(m: &GMutex) {
    let mode = crate::tune::get(crate::tune::JOB_IDLE);
    if mode == 0 {
        return;
    }
    if !crate::title_patches::job_idle_unlock() {
        if m as *const GMutex as u64 == JOB_MUTEX.load(Ordering::Relaxed) {
            crate::gpu::timeline::detail(|| "job wake".to_string());
            job_wake();
        }
        return;
    }
    if JOB_MUTEX.load(Ordering::Relaxed) == 0 {
        JOB_MUTEX.store(m as *const GMutex as u64, Ordering::Relaxed);
    }
    thread_local! {
        static STREAK: std::cell::Cell<(Option<Instant>, i64)> = const { std::cell::Cell::new((None, 0)) };
    }
    if mode >= 2 {
        let now = Instant::now();
        let (last, n) = STREAK.get();
        let n = if last.is_some_and(|t| now.duration_since(t) < Duration::from_micros(200)) { n + 1 } else { 1 };
        if n >= mode {
            let seen = JOB_GEN_AT_LOCK.get();
            crate::gpu::timeline::detail(|| "job idle wait".to_string());
            if crate::tune::get(crate::tune::JOB_WAKE) != 0 && seen != u64::MAX {
                // (Waiters counted before the count is read, `job_wake` the
                // other way round: one of the two sees the other.)
                JOB_WAITERS.fetch_add(1, Ordering::SeqCst);
                let deadline = now + Duration::from_micros(500);
                let mut g = JOB_PARK.lock();
                let mut timed_out = false;
                while JOB_GEN.load(Ordering::SeqCst) == seen && !timed_out {
                    timed_out = crate::thread::gated(&mut g, |g| JOB_CV.wait_until(g, deadline)).timed_out();
                }
                drop(g);
                JOB_WAITERS.fetch_sub(1, Ordering::SeqCst);
                JOB_WAIT_STATS[0].fetch_add(1, Ordering::Relaxed);
                JOB_WAIT_STATS[1 + timed_out as usize].fetch_add(1, Ordering::Relaxed);
            } else {
                std::thread::sleep(Duration::from_micros(500));
            }
            STREAK.set((Some(Instant::now()), 0));
            return;
        }
        STREAK.set((Some(now), n));
    }
    crate::gpu::timeline::detail(|| "job yield".to_string());
    std::thread::yield_now();
    // (`tune job_streak`: the next round is timed from here.)
    if mode >= 2 && crate::tune::get(crate::tune::JOB_STREAK) != 0 {
        let (_, n) = STREAK.get();
        STREAK.set((Some(Instant::now()), n));
    }
}

#[repr(C)]
struct MutexAttr {
    magic: u64,
    kind: i32,
    protocol: i32,
}

impl GMutex {
    fn new(kind: i32, name: &str) -> &'static GMutex {
        let m = Box::leak(Box::new(GMutex {
            guest: GuestPrefix::mutex(kind),
            magic: MUTEX_MAGIC,
            kind,
            name: name.to_string(),
            owner: AtomicU64::new(0),
            count: std::sync::atomic::AtomicU32::new(0),
            waiters: std::sync::atomic::AtomicU32::new(0),
            park: Mutex::new(()),
            cv: Condvar::new(),
            stats: std::array::from_fn(|_| AtomicU64::new(0)),
            taken_at: AtomicU64::new(0),
        }));
        MUTEXES.lock().push(m);
        m
    }

    fn try_take(&self, me: u64) -> bool {
        self.owner.compare_exchange(0, me, Ordering::SeqCst, Ordering::Relaxed).is_ok()
    }

    /// Acquires for `me` (not already the owner); false on timeout.
    fn acquire(&self, me: u64, deadline: Option<Instant>) -> bool {
        let spins = crate::tune::get(crate::tune::MUTEX_SPINS).clamp(0, 1 << 20);
        let yields = crate::tune::get(crate::tune::MUTEX_YIELDS).clamp(0, 1 << 16);
        loop {
            for _ in 0..spins {
                if self.owner.load(Ordering::Relaxed) == 0 && self.try_take(me) {
                    return true;
                }
                std::hint::spin_loop();
            }
            for _ in 0..yields {
                if self.owner.load(Ordering::Relaxed) == 0 && self.try_take(me) {
                    return true;
                }
                std::thread::yield_now();
            }
            // Park until the owner releases (its unlock sees the waiter
            // count, or this check sees the release: both are SeqCst).
            self.waiters.fetch_add(1, Ordering::SeqCst);
            let mut g = self.park.lock();
            let parked = Instant::now();
            let mut reported = false;
            while self.owner.load(Ordering::SeqCst) != 0 {
                match deadline {
                    Some(d) => {
                        if crate::thread::gated(&mut g, |g| self.cv.wait_until(g, d)).timed_out() && self.owner.load(Ordering::SeqCst) != 0 {
                            drop(g);
                            self.waiters.fetch_sub(1, Ordering::SeqCst);
                            return false;
                        }
                    }
                    None => {
                        // Diagnostic: a lock held for seconds names its owner once.
                        if crate::thread::gated(&mut g, |g| self.cv.wait_for(g, Duration::from_secs(5))).timed_out() && !reported {
                            reported = true;
                            let owner = self.owner.load(Ordering::SeqCst);
                            let raw = unsafe { std::slice::from_raw_parts(self as *const Self as *const u64, std::mem::size_of::<Self>() / 8) };
                            crate::warn!(
                                "mutex '{}' ({:p}, kind {}) still held by thread {} (count {}) after {:.1} s; waiter thread {} at {}; owner at +{:#x}, object {:x?}",
                                self.name,
                                self,
                                self.kind,
                                if owner == u64::MAX { "host".to_string() } else { owner.to_string() },
                                self.count.load(Ordering::Relaxed),
                                parked.elapsed().as_secs_f64(),
                                me,
                                crate::loader::describe_addr(crate::tls::hle_return_addr()),
                                std::ptr::addr_of!(self.owner) as usize - self as *const Self as usize,
                                raw
                            );
                        }
                    }
                }
            }
            drop(g);
            self.waiters.fetch_sub(1, Ordering::SeqCst);
            if self.try_take(me) {
                return true;
            }
        }
    }

    /// Releases ownership and wakes a parked waiter.
    fn release(&self) {
        if lock_stats_on() {
            let t0 = self.taken_at.load(Ordering::Relaxed);
            if t0 != 0 {
                self.stats[3].fetch_add(tsc().wrapping_sub(t0), Ordering::Relaxed);
            }
        }
        self.owner.store(0, Ordering::SeqCst);
        if self.waiters.load(Ordering::SeqCst) != 0 {
            let _g = self.park.lock();
            self.cv.notify_one();
        }
    }

    pub fn lock(&self, deadline: Option<Instant>, try_only: bool) -> i32 {
        let me = tid();
        if self.owner.load(Ordering::Relaxed) == me {
            return match self.kind {
                MUTEX_RECURSIVE => {
                    self.count.fetch_add(1, Ordering::Relaxed);
                    0
                }
                MUTEX_ERRORCHECK => EDEADLK,
                _ => {
                    if try_only {
                        EBUSY
                    } else {
                        crate::error!("self-deadlock on non-recursive mutex '{}'", self.name);
                        EDEADLK
                    }
                }
            };
        }
        let stats = lock_stats_on();
        if stats {
            self.stats[0].fetch_add(1, Ordering::Relaxed);
        }
        if self.try_take(me) {
            self.count.store(1, Ordering::Relaxed);
            job_note_lock(self);
            if stats {
                self.taken_at.store(tsc(), Ordering::Relaxed);
            }
            return 0;
        }
        if try_only {
            return EBUSY;
        }
        let t0 = if stats { tsc() } else { 0 };
        if !self.acquire(me, deadline) {
            return ETIMEDOUT;
        }
        self.count.store(1, Ordering::Relaxed);
        job_note_lock(self);
        if stats {
            let t1 = tsc();
            self.stats[1].fetch_add(1, Ordering::Relaxed);
            self.stats[2].fetch_add(t1.wrapping_sub(t0), Ordering::Relaxed);
            self.taken_at.store(t1, Ordering::Relaxed);
        }
        0
    }

    pub fn unlock(&self) -> i32 {
        let me = tid();
        if self.owner.load(Ordering::Relaxed) != me {
            return EPERM;
        }
        if self.count.fetch_sub(1, Ordering::Relaxed) > 1 {
            return 0;
        }
        self.release();
        0
    }

    /// Fully releases the mutex (for condvar waits); returns the recursion count.
    fn release_all(&self) -> Result<u32, i32> {
        let me = tid();
        if self.owner.load(Ordering::Relaxed) != me {
            return Err(EPERM);
        }
        let n = self.count.swap(0, Ordering::Relaxed);
        self.release();
        if self as *const GMutex as u64 == JOB_MUTEX.load(Ordering::Relaxed) {
            job_wake();
        }
        Ok(n)
    }

    fn reacquire(&self, count: u32) {
        let me = tid();
        if !self.try_take(me) {
            self.acquire(me, None);
        }
        self.count.store(count, Ordering::Relaxed);
        job_note_lock(self);
        if lock_stats_on() {
            self.taken_at.store(tsc(), Ordering::Relaxed);
        }
    }
}

unsafe fn mutex_from(slot: *mut u64) -> Result<&'static GMutex, i32> {
    if slot.is_null() {
        return Err(EINVAL);
    }
    let a = unsafe { AtomicU64::from_ptr(slot) };
    let v = a.load(Ordering::Acquire);
    if v > 0x10 {
        let m = unsafe { &*(v as *const GMutex) };
        return if m.magic == MUTEX_MAGIC { Ok(m) } else { Err(EINVAL) };
    }
    let _g = INIT_LOCK.lock();
    let v = a.load(Ordering::Acquire);
    if v > 0x10 {
        return Ok(unsafe { &*(v as *const GMutex) });
    }
    let kind = match v {
        0 => MUTEX_ERRORCHECK,
        1 => MUTEX_ADAPTIVE,
        2 => MUTEX_RECURSIVE,
        3 => MUTEX_NORMAL,
        _ => MUTEX_ERRORCHECK,
    };
    let m = GMutex::new(kind, "static");
    a.store(m as *const _ as u64, Ordering::Release);
    Ok(m)
}

/// Runs `f` holding the game's mutex in `slot` (a handle as the title keeps it), from any thread: for reading the title's
/// structures that mutex guards as they stand (`jobdump`). None when the mutex wasn't free within `wait` (or isn't one): `f` then
/// runs without it.
pub unsafe fn with_guest_mutex<R>(slot: u64, wait: Duration, f: impl FnOnce() -> R) -> (R, bool, String) {
    let m = if slot != 0 && crate::mem::readable(slot, 8) { unsafe { mutex_from(slot as *mut u64).ok() } } else { None };
    let Some(m) = m else { return (f(), false, "no mutex".into()) };
    let before = (m.owner.load(Ordering::SeqCst), m.count.load(Ordering::SeqCst));
    let locked = m.lock(Some(Instant::now() + wait), false);
    let taken = (m.owner.load(Ordering::SeqCst), m.count.load(Ordering::SeqCst));
    let r = f();
    let unlocked = if locked == 0 { m.unlock() } else { -1 };
    let after = (m.owner.load(Ordering::SeqCst), m.count.load(Ordering::SeqCst));
    (r, locked == 0, format!("me {:#x}, owner and count before {before:x?}, lock {locked}, then {taken:x?}, unlock {unlocked}, then {after:x?}", tid()))
}

unsafe fn mutex_init(slot: *mut u64, attr: *mut u64, name: &str) -> i32 {
    if slot.is_null() {
        return EINVAL;
    }
    let mut kind = MUTEX_ERRORCHECK;
    if !attr.is_null() {
        let p = unsafe { *attr } as *const MutexAttr;
        if !p.is_null() && unsafe { (*p).magic } == MATTR_MAGIC {
            kind = unsafe { (*p).kind };
        }
    }
    let m = GMutex::new(kind, name);
    unsafe { *slot = m as *const _ as u64 };
    // Debug: SOTC_WATCH_MUTEX=<slot address> watches that mutex's owner word (with --trace).
    if std::env::var("SOTC_WATCH_MUTEX").ok().and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()) == Some(slot as u64) {
        crate::hle::set_watch_word(std::ptr::addr_of!(m.owner) as u64, name);
    }
    0
}

unsafe fn mattr_init(slot: *mut u64) -> i32 {
    if slot.is_null() {
        return EINVAL;
    }
    let a = Box::into_raw(Box::new(MutexAttr { magic: MATTR_MAGIC, kind: MUTEX_ERRORCHECK, protocol: 0 }));
    unsafe { *slot = a as u64 };
    0
}

unsafe fn mattr_ref<'a>(slot: *mut u64) -> Option<&'a mut MutexAttr> {
    if slot.is_null() {
        return None;
    }
    let p = unsafe { *slot } as *mut MutexAttr;
    if p.is_null() || unsafe { (*p).magic } != MATTR_MAGIC {
        return None;
    }
    Some(unsafe { &mut *p })
}

// ---------------------------------------------------------------------------
// Condition variable

#[repr(C)]
pub struct GCond {
    guest: GuestPrefix,
    magic: u64,
    seq: Mutex<u64>,
    cv: Condvar,
}

unsafe fn cond_from(slot: *mut u64) -> Result<&'static GCond, i32> {
    if slot.is_null() {
        return Err(EINVAL);
    }
    let a = unsafe { AtomicU64::from_ptr(slot) };
    let v = a.load(Ordering::Acquire);
    if v > 0x10 {
        let c = unsafe { &*(v as *const GCond) };
        return if c.magic == COND_MAGIC { Ok(c) } else { Err(EINVAL) };
    }
    let _g = INIT_LOCK.lock();
    let v = a.load(Ordering::Acquire);
    if v > 0x10 {
        return Ok(unsafe { &*(v as *const GCond) });
    }
    let c: &'static GCond = Box::leak(Box::new(GCond { guest: GuestPrefix::zero(), magic: COND_MAGIC, seq: Mutex::new(0), cv: Condvar::new() }));
    a.store(c as *const _ as u64, Ordering::Release);
    Ok(c)
}

impl GCond {
    fn wait(&self, m: &GMutex, deadline: Option<Instant>) -> i32 {
        let mut g = self.seq.lock();
        let start = *g;
        let count = match m.release_all() {
            Ok(n) => n,
            Err(e) => return e,
        };
        let mut timed_out = false;
        loop {
            match deadline {
                Some(d) => {
                    if crate::thread::gated(&mut g, |g| self.cv.wait_until(g, d)).timed_out() {
                        timed_out = *g == start;
                        break;
                    }
                }
                None => crate::thread::gated(&mut g, |g| self.cv.wait(g)),
            }
            if *g != start {
                break;
            }
        }
        drop(g);
        m.reacquire(count);
        if timed_out { ETIMEDOUT } else { 0 }
    }
    fn signal(&self) {
        let mut g = self.seq.lock();
        *g = g.wrapping_add(1);
        self.cv.notify_one();
    }
    fn broadcast(&self) {
        let mut g = self.seq.lock();
        *g = g.wrapping_add(1);
        self.cv.notify_all();
    }
}

// ---------------------------------------------------------------------------
// Read/write lock

#[repr(C)]
pub struct GRwLock {
    guest: GuestPrefix,
    magic: u64,
    state: Mutex<(u32, u64)>, // (readers, writer tid)
    cv: Condvar,
}

unsafe fn rw_from(slot: *mut u64) -> Result<&'static GRwLock, i32> {
    if slot.is_null() {
        return Err(EINVAL);
    }
    let a = unsafe { AtomicU64::from_ptr(slot) };
    let v = a.load(Ordering::Acquire);
    if v > 0x10 {
        let c = unsafe { &*(v as *const GRwLock) };
        return if c.magic == RW_MAGIC { Ok(c) } else { Err(EINVAL) };
    }
    let _g = INIT_LOCK.lock();
    let v = a.load(Ordering::Acquire);
    if v > 0x10 {
        return Ok(unsafe { &*(v as *const GRwLock) });
    }
    let c: &'static GRwLock = Box::leak(Box::new(GRwLock { guest: GuestPrefix::zero(), magic: RW_MAGIC, state: Mutex::new((0, 0)), cv: Condvar::new() }));
    a.store(c as *const _ as u64, Ordering::Release);
    Ok(c)
}

impl GRwLock {
    fn rdlock(&self, deadline: Option<Instant>, try_only: bool) -> i32 {
        let mut s = self.state.lock();
        while s.1 != 0 {
            if s.1 == tid() {
                return EDEADLK;
            }
            if try_only {
                return EBUSY;
            }
            match deadline {
                Some(d) => {
                    if crate::thread::gated(&mut s, |s| self.cv.wait_until(s, d)).timed_out() && s.1 != 0 {
                        return ETIMEDOUT;
                    }
                }
                None => crate::thread::gated(&mut s, |s| self.cv.wait(s)),
            }
        }
        s.0 += 1;
        0
    }
    fn wrlock(&self, deadline: Option<Instant>, try_only: bool) -> i32 {
        let me = tid();
        let mut s = self.state.lock();
        if s.1 == me {
            return EDEADLK;
        }
        while s.0 != 0 || s.1 != 0 {
            if try_only {
                return EBUSY;
            }
            match deadline {
                Some(d) => {
                    if crate::thread::gated(&mut s, |s| self.cv.wait_until(s, d)).timed_out() && (s.0 != 0 || s.1 != 0) {
                        return ETIMEDOUT;
                    }
                }
                None => crate::thread::gated(&mut s, |s| self.cv.wait(s)),
            }
        }
        s.1 = me;
        0
    }
    fn unlock(&self) -> i32 {
        let mut s = self.state.lock();
        if s.1 != 0 {
            if s.1 != tid() {
                return EPERM;
            }
            s.1 = 0;
        } else if s.0 > 0 {
            s.0 -= 1;
        } else {
            return EPERM;
        }
        drop(s);
        self.cv.notify_all();
        0
    }
}

// ---------------------------------------------------------------------------
// Semaphore

/// Semaphore: the count and the waiting threads in arrival order. A signal
/// hands the count to the waiters it satisfies (queue order; a waiter that
/// needs more than is left is passed over) and wakes only those (`tune
/// sema_wake`; 0: every waiter wakes and races for the count).
pub struct GSema {
    magic: u64,
    name: String,
    st: Mutex<SemaState>,
    max: i32,
}

struct SemaState {
    count: i32,
    waiters: std::collections::VecDeque<std::sync::Arc<SemaWaiter>>,
}

struct SemaWaiter {
    need: i32,
    /// SW_WAITING, or why the wait ended.
    state: std::sync::atomic::AtomicU32,
    thread: std::thread::Thread,
}

const SW_WAITING: u32 = 0;
const SW_GRANTED: u32 = 1;
const SW_CANCELED: u32 = 2;
const SW_DELETED: u32 = 3;

impl GSema {
    /// Ends every wait with `why`; returns how many there were.
    fn end_waits(st: &mut SemaState, why: u32) -> i32 {
        let n = st.waiters.len() as i32;
        for w in st.waiters.drain(..) {
            w.state.store(why, Ordering::Release);
            w.thread.unpark();
        }
        n
    }

    /// After the count grew: grants the waiters it satisfies, or (`sema_wake
    /// 0`) wakes them all to race for it.
    fn hand_out(st: &mut SemaState) {
        if crate::tune::get(crate::tune::SEMA_WAKE) == 0 {
            for w in &st.waiters {
                w.thread.unpark();
            }
            return;
        }
        let mut i = 0;
        while i < st.waiters.len() && st.count > 0 {
            if st.waiters[i].need <= st.count {
                let w = st.waiters.remove(i).unwrap();
                st.count -= w.need;
                w.state.store(SW_GRANTED, Ordering::Release);
                w.thread.unpark();
            } else {
                i += 1;
            }
        }
    }

    fn wait(&self, need: i32, deadline: Option<Instant>) -> i32 {
        let w = {
            let mut st = self.st.lock();
            if st.count >= need {
                st.count -= need;
                return 0;
            }
            let w = std::sync::Arc::new(SemaWaiter { need, state: std::sync::atomic::AtomicU32::new(SW_WAITING), thread: std::thread::current() });
            st.waiters.push_back(w.clone());
            w
        };
        loop {
            match w.state.load(Ordering::Acquire) {
                SW_WAITING => {}
                SW_GRANTED => return 0,
                SW_CANCELED => return ECANCELED,
                _ => return EACCES,
            }
            match deadline {
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        let mut st = self.st.lock();
                        if w.state.load(Ordering::Acquire) != SW_WAITING {
                            continue;
                        }
                        st.waiters.retain(|x| !std::sync::Arc::ptr_eq(x, &w));
                        return ETIMEDOUT;
                    }
                    crate::thread::gated_plain(|| std::thread::park_timeout(d - now));
                }
                None => crate::thread::gated_plain(std::thread::park),
            }
            // (Woken to race for the count, `sema_wake 0`, or spuriously.)
            if w.state.load(Ordering::Acquire) == SW_WAITING {
                let mut st = self.st.lock();
                if w.state.load(Ordering::Acquire) == SW_WAITING && st.count >= need {
                    st.count -= need;
                    st.waiters.retain(|x| !std::sync::Arc::ptr_eq(x, &w));
                    return 0;
                }
            }
        }
    }
}

unsafe fn sema_from<'a>(h: u64) -> Option<&'a GSema> {
    if h == 0 {
        return None;
    }
    let s = unsafe { &*(h as *const GSema) };
    if s.magic == SEMA_MAGIC { Some(s) } else { None }
}

// ---------------------------------------------------------------------------
// Event flag

/// Event flag with the kernel's release semantics: waiters are released (and
/// their clear mode applied) when a set satisfies them, in queue order, not
/// when their threads next run, so a set quickly followed by a clear still
/// wakes them.
pub struct GEventFlag {
    magic: u64,
    name: String,
    attr: u32,
    st: Mutex<EfState>,
    cv: Condvar,
}

struct EfState {
    bits: u64,
    waiters: Vec<EfWaiter>,
    next_id: u64,
    /// The thread that set bits last, while a timeline records.
    setter: String,
}

struct EfWaiter {
    id: u64,
    thread: u64,
    pat: u64,
    mode: u32,
    /// Set on release: (0 or an error, the bits when released).
    outcome: Option<(i32, u64)>,
}

const EVF_ATTR_SINGLE: u32 = 0x10;
const EVF_WAITMODE_AND: u32 = 0x01;
const EVF_WAITMODE_OR: u32 = 0x02;
const EVF_WAITMODE_CLEAR_ALL: u32 = 0x10;
const EVF_WAITMODE_CLEAR_PAT: u32 = 0x20;

/// Every event flag created (diagnostics: `dump_event_flags`).
static FLAGS: Mutex<Vec<&'static GEventFlag>> = Mutex::new(Vec::new());

unsafe fn ef_from<'a>(h: u64) -> Option<&'a GEventFlag> {
    if h == 0 {
        return None;
    }
    let s = unsafe { &*(h as *const GEventFlag) };
    if s.magic == EF_MAGIC { Some(s) } else { None }
}

fn ef_satisfied(bits: u64, pat: u64, mode: u32) -> bool {
    if mode & EVF_WAITMODE_AND != 0 { bits & pat == pat } else { bits & pat != 0 }
}

fn ef_clear(bits: &mut u64, pat: u64, mode: u32) {
    if mode & EVF_WAITMODE_CLEAR_ALL != 0 {
        *bits = 0;
    } else if mode & EVF_WAITMODE_CLEAR_PAT != 0 {
        *bits &= !pat;
    }
}

impl GEventFlag {
    /// Releases the waiters the current bits satisfy, in queue order.
    fn release(&self, s: &mut EfState) {
        let mut any = false;
        for w in s.waiters.iter_mut().filter(|w| w.outcome.is_none()) {
            if ef_satisfied(s.bits, w.pat, w.mode) {
                w.outcome = Some((0, s.bits));
                ef_clear(&mut s.bits, w.pat, w.mode);
                any = true;
            }
        }
        if any {
            self.cv.notify_all();
        }
    }
    /// Releases every waiter with `err`; returns how many there were.
    fn release_all(&self, s: &mut EfState, err: i32) -> i32 {
        let mut n = 0;
        let bits = s.bits;
        for w in s.waiters.iter_mut().filter(|w| w.outcome.is_none()) {
            w.outcome = Some((err, bits));
            n += 1;
        }
        self.cv.notify_all();
        n
    }
}

/// (Diagnosing hangs, `SOTC_WAKE_ON_STALL=1`) sets for each waiting thread whose name begins with `prefix` the bits it waits for, as
/// if what it waits for had come: the game's job workers sleep on such flags until there is work. Returns how many were woken.
pub fn wake_waiters(prefix: &str) -> usize {
    let mut n = 0;
    for f in FLAGS.lock().iter() {
        let mut s = f.st.lock();
        let want: Vec<u64> = s.waiters.iter().filter(|w| w.outcome.is_none() && crate::thread::guest_name(w.thread).is_some_and(|x| x.starts_with(prefix))).map(|w| w.pat).collect();
        for p in want {
            s.bits |= p;
            n += 1;
        }
        f.release(&mut s);
    }
    n
}

/// Logs each event flag that has waiters: bits and what each waiter needs.
pub fn dump_event_flags() {
    let mut out = String::from("event flags with waiters:");
    for f in FLAGS.lock().iter() {
        let Some(s) = f.st.try_lock() else {
            out.push_str(&format!("\n  {:#x} '{}': (locked)", *f as *const GEventFlag as u64, f.name));
            continue;
        };
        if s.waiters.is_empty() {
            continue;
        }
        out.push_str(&format!("\n  {:#x} '{}' bits {:#x}:", *f as *const GEventFlag as u64, f.name, s.bits));
        for w in &s.waiters {
            out.push_str(&format!(" [thread {} {} {:#x}{}]", w.thread, if w.mode & EVF_WAITMODE_AND != 0 { "all" } else { "any" }, w.pat, if w.outcome.is_some() { " released" } else { "" }));
        }
    }
    crate::info!("{out}");
}

fn sce_ret(e: i32) -> i32 {
    if e == 0 { 0 } else { sce(e) }
}

sysv! {
    fn scePthreadMutexattrInit(attr: *mut u64) -> i32 { sce_ret(mattr_init(attr)) }
    fn scePthreadMutexattrDestroy(attr: *mut u64) -> i32 {
        if let Some(a) = mattr_ref(attr) { a.magic = 0; drop(Box::from_raw(a as *mut MutexAttr)); *attr = 0; 0 } else { sce(EINVAL) }
    }
    fn scePthreadMutexattrSettype(attr: *mut u64, kind: i32) -> i32 {
        match mattr_ref(attr) { Some(a) => { a.kind = kind; 0 } None => sce(EINVAL) }
    }
    fn scePthreadMutexattrGettype(attr: *mut u64, kind: *mut i32) -> i32 {
        match mattr_ref(attr) { Some(a) => { *kind = a.kind; 0 } None => sce(EINVAL) }
    }
    fn scePthreadMutexattrSetprotocol(attr: *mut u64, p: i32) -> i32 {
        match mattr_ref(attr) { Some(a) => { a.protocol = p; 0 } None => sce(EINVAL) }
    }
    fn scePthreadMutexattrSetpshared(attr: *mut u64, p: i32) -> i32 {
        match mattr_ref(attr) { Some(_) => 0, None => sce(EINVAL) }
    }
    fn scePthreadMutexInit(m: *mut u64, attr: *mut u64, name: *const u8) -> i32 {
        sce_ret(mutex_init(m, attr, if name.is_null() { "mutex" } else { cstr(name) }))
    }
    fn scePthreadMutexDestroy(m: *mut u64) -> i32 {
        if m.is_null() { return sce(EINVAL); }
        *m = 0;
        0
    }
    fn scePthreadMutexLock(m: *mut u64) -> i32 {
        match mutex_from(m) { Ok(m) => sce_ret(m.lock(None, false)), Err(e) => sce(e) }
    }
    fn scePthreadMutexTrylock(m: *mut u64) -> i32 {
        match mutex_from(m) { Ok(m) => sce_ret(m.lock(None, true)), Err(e) => sce(e) }
    }
    fn scePthreadMutexTimedlock(m: *mut u64, usec: u32) -> i32 {
        match mutex_from(m) { Ok(m) => sce_ret(m.lock(Some(deadline_us(usec as u64)), false)), Err(e) => sce(e) }
    }
    fn scePthreadMutexUnlock(m: *mut u64) -> i32 {
        match mutex_from(m) {
            Ok(m) => {
                let r = m.unlock();
                job_idle_backoff(m);
                sce_ret(r)
            }
            Err(e) => sce(e),
        }
    }
    fn scePthreadCondattrInit(attr: *mut u64) -> i32 { if !attr.is_null() { *attr = 1; } 0 }
    fn scePthreadCondattrDestroy(attr: *mut u64) -> i32 { 0 }
    fn scePthreadCondInit(c: *mut u64, attr: *mut u64, name: *const u8) -> i32 {
        if c.is_null() { return sce(EINVAL); }
        *c = 0;
        match cond_from(c) { Ok(_) => 0, Err(e) => sce(e) }
    }
    fn scePthreadCondDestroy(c: *mut u64) -> i32 { if !c.is_null() { *c = 0; } 0 }
    fn scePthreadCondWait(c: *mut u64, m: *mut u64) -> i32 {
        match (cond_from(c), mutex_from(m)) { (Ok(c), Ok(m)) => sce_ret(c.wait(m, None)), _ => sce(EINVAL) }
    }
    fn scePthreadCondTimedwait(c: *mut u64, m: *mut u64, usec: u32) -> i32 {
        match (cond_from(c), mutex_from(m)) { (Ok(c), Ok(m)) => sce_ret(c.wait(m, Some(deadline_us(usec as u64)))), _ => sce(EINVAL) }
    }
    fn scePthreadCondSignal(c: *mut u64) -> i32 { match cond_from(c) { Ok(c) => { c.signal(); 0 } Err(e) => sce(e) } }
    fn scePthreadCondBroadcast(c: *mut u64) -> i32 { match cond_from(c) { Ok(c) => { c.broadcast(); 0 } Err(e) => sce(e) } }
    fn scePthreadRwlockattrInit(attr: *mut u64) -> i32 { if !attr.is_null() { *attr = 1; } 0 }
    fn scePthreadRwlockattrDestroy(attr: *mut u64) -> i32 { 0 }
    fn scePthreadRwlockInit(rw: *mut u64, attr: *mut u64, name: *const u8) -> i32 {
        if rw.is_null() { return sce(EINVAL); }
        *rw = 0;
        match rw_from(rw) { Ok(_) => 0, Err(e) => sce(e) }
    }
    fn scePthreadRwlockDestroy(rw: *mut u64) -> i32 { if !rw.is_null() { *rw = 0; } 0 }
    fn scePthreadRwlockRdlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => sce_ret(l.rdlock(None, false)), Err(e) => sce(e) } }
    fn scePthreadRwlockWrlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => sce_ret(l.wrlock(None, false)), Err(e) => sce(e) } }
    fn scePthreadRwlockTryrdlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => sce_ret(l.rdlock(None, true)), Err(e) => sce(e) } }
    fn scePthreadRwlockTrywrlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => sce_ret(l.wrlock(None, true)), Err(e) => sce(e) } }
    fn scePthreadRwlockTimedrdlock(rw: *mut u64, usec: u32) -> i32 {
        match rw_from(rw) { Ok(l) => sce_ret(l.rdlock(Some(deadline_us(usec as u64)), false)), Err(e) => sce(e) }
    }
    fn scePthreadRwlockTimedwrlock(rw: *mut u64, usec: u32) -> i32 {
        match rw_from(rw) { Ok(l) => sce_ret(l.wrlock(Some(deadline_us(usec as u64)), false)), Err(e) => sce(e) }
    }
    fn scePthreadRwlockUnlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => sce_ret(l.unlock()), Err(e) => sce(e) } }

    // POSIX
    fn pthread_mutexattr_init(attr: *mut u64) -> i32 { mattr_init(attr) }
    fn pthread_mutexattr_destroy(attr: *mut u64) -> i32 {
        if let Some(a) = mattr_ref(attr) { a.magic = 0; drop(Box::from_raw(a as *mut MutexAttr)); *attr = 0; 0 } else { EINVAL }
    }
    fn pthread_mutexattr_settype(attr: *mut u64, kind: i32) -> i32 {
        match mattr_ref(attr) { Some(a) => { a.kind = kind; 0 } None => EINVAL }
    }
    fn pthread_mutexattr_setprotocol(attr: *mut u64, p: i32) -> i32 {
        match mattr_ref(attr) { Some(a) => { a.protocol = p; 0 } None => EINVAL }
    }
    fn pthread_mutex_init(m: *mut u64, attr: *mut u64) -> i32 { mutex_init(m, attr, "pmutex") }
    fn pthread_mutex_destroy(m: *mut u64) -> i32 { if m.is_null() { EINVAL } else { *m = 0; 0 } }
    fn pthread_mutex_lock(m: *mut u64) -> i32 { match mutex_from(m) { Ok(m) => m.lock(None, false), Err(e) => e } }
    fn pthread_mutex_trylock(m: *mut u64) -> i32 { match mutex_from(m) { Ok(m) => m.lock(None, true), Err(e) => e } }
    fn pthread_mutex_timedlock(m: *mut u64, ts: *const i64) -> i32 {
        match mutex_from(m) { Ok(m) => m.lock(deadline_abs(ts), false), Err(e) => e }
    }
    fn pthread_mutex_unlock(m: *mut u64) -> i32 { match mutex_from(m) { Ok(m) => m.unlock(), Err(e) => e } }
    fn pthread_cond_init(c: *mut u64, attr: *mut u64) -> i32 {
        if c.is_null() { return EINVAL; }
        *c = 0;
        match cond_from(c) { Ok(_) => 0, Err(e) => e }
    }
    fn pthread_cond_destroy(c: *mut u64) -> i32 { if !c.is_null() { *c = 0; } 0 }
    fn pthread_cond_wait(c: *mut u64, m: *mut u64) -> i32 {
        match (cond_from(c), mutex_from(m)) { (Ok(c), Ok(m)) => c.wait(m, None), _ => EINVAL }
    }
    fn pthread_cond_timedwait(c: *mut u64, m: *mut u64, ts: *const i64) -> i32 {
        match (cond_from(c), mutex_from(m)) { (Ok(c), Ok(m)) => c.wait(m, deadline_abs(ts)), _ => EINVAL }
    }
    fn pthread_cond_signal(c: *mut u64) -> i32 { match cond_from(c) { Ok(c) => { c.signal(); 0 } Err(e) => e } }
    fn pthread_cond_broadcast(c: *mut u64) -> i32 { match cond_from(c) { Ok(c) => { c.broadcast(); 0 } Err(e) => e } }
    fn pthread_rwlock_init(rw: *mut u64, attr: *mut u64) -> i32 {
        if rw.is_null() { return EINVAL; }
        *rw = 0;
        match rw_from(rw) { Ok(_) => 0, Err(e) => e }
    }
    fn pthread_rwlock_destroy(rw: *mut u64) -> i32 { if !rw.is_null() { *rw = 0; } 0 }
    fn pthread_rwlock_rdlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => l.rdlock(None, false), Err(e) => e } }
    fn pthread_rwlock_wrlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => l.wrlock(None, false), Err(e) => e } }
    fn pthread_rwlock_unlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => l.unlock(), Err(e) => e } }

    // Semaphores
    fn sceKernelCreateSema(out: *mut u64, name: *const u8, attr: u32, init: i32, max: i32, opt: u64) -> i32 {
        if out.is_null() || init < 0 || max <= 0 || init > max { return sce(EINVAL); }
        let st = Mutex::new(SemaState { count: init, waiters: std::collections::VecDeque::new() });
        let s: &'static GSema = Box::leak(Box::new(GSema { magic: SEMA_MAGIC, name: cstr(name).to_string(), st, max }));
        *out = s as *const _ as u64;
        0
    }
    fn sceKernelDeleteSema(h: u64) -> i32 { match sema_from(h) { Some(s) => { GSema::end_waits(&mut s.st.lock(), SW_DELETED); 0 } None => sce(ESRCH) } }
    fn sceKernelWaitSema(h: u64, need: i32, timeout: *mut u32) -> i32 {
        let Some(s) = sema_from(h) else { return sce(ESRCH) };
        if need < 1 || need > s.max { return sce(EINVAL); }
        let start = Instant::now();
        let deadline = if timeout.is_null() { None } else { Some(deadline_us(*timeout as u64)) };
        let r = s.wait(need, deadline);
        if !timeout.is_null() {
            *timeout = if r == ETIMEDOUT { 0 } else { (*timeout).saturating_sub(start.elapsed().as_micros() as u32) };
        }
        sce_ret(r)
    }
    fn sceKernelPollSema(h: u64, need: i32) -> i32 {
        let Some(s) = sema_from(h) else { return sce(ESRCH) };
        let mut st = s.st.lock();
        if st.count < need { return sce(EBUSY); }
        st.count -= need;
        0
    }
    fn sceKernelSignalSema(h: u64, n: i32) -> i32 {
        let Some(s) = sema_from(h) else { return sce(ESRCH) };
        let mut st = s.st.lock();
        if n < 0 || st.count + n > s.max { return sce(EINVAL); }
        st.count += n;
        GSema::hand_out(&mut st);
        0
    }
    fn sceKernelCancelSema(h: u64, count: i32, waiters: *mut i32) -> i32 {
        let Some(s) = sema_from(h) else { return sce(ESRCH) };
        let mut st = s.st.lock();
        let n = GSema::end_waits(&mut st, SW_CANCELED);
        if !waiters.is_null() { *waiters = n; }
        if count >= 0 { st.count = count.min(s.max); }
        0
    }

    // Event flags
    fn sceKernelCreateEventFlag(out: *mut u64, name: *const u8, attr: u32, init: u64, opt: u64) -> i32 {
        if out.is_null() { return sce(EINVAL); }
        let st = Mutex::new(EfState { bits: init, waiters: Vec::new(), next_id: 0, setter: String::new() });
        let e: &'static GEventFlag = Box::leak(Box::new(GEventFlag { magic: EF_MAGIC, name: cstr(name).to_string(), attr, st, cv: Condvar::new() }));
        FLAGS.lock().push(e);
        *out = e as *const _ as u64;
        0
    }
    fn sceKernelDeleteEventFlag(h: u64) -> i32 {
        let Some(e) = ef_from(h) else { return sce(ESRCH) };
        let mut s = e.st.lock();
        e.release_all(&mut s, EACCES);
        0
    }
    fn sceKernelSetEventFlag(h: u64, bits: u64) -> i32 {
        let Some(e) = ef_from(h) else { return sce(ESRCH) };
        let mut s = e.st.lock();
        s.bits |= bits;
        if crate::gpu::timeline::on() {
            s.setter = crate::log::thread_name();
        }
        e.release(&mut s);
        0
    }
    fn sceKernelClearEventFlag(h: u64, bits: u64) -> i32 {
        let Some(e) = ef_from(h) else { return sce(ESRCH) };
        e.st.lock().bits &= bits;
        0
    }
    fn sceKernelPollEventFlag(h: u64, pat: u64, mode: u32, result: *mut u64) -> i32 {
        let Some(e) = ef_from(h) else { return sce(ESRCH) };
        if pat == 0 || mode & (EVF_WAITMODE_AND | EVF_WAITMODE_OR) == 0 { return sce(EINVAL); }
        let mut s = e.st.lock();
        if !result.is_null() { *result = s.bits; }
        if !ef_satisfied(s.bits, pat, mode) { return sce(EBUSY); }
        ef_clear(&mut s.bits, pat, mode);
        0
    }
    fn sceKernelWaitEventFlag(h: u64, pat: u64, mode: u32, result: *mut u64, timeout: *mut u32) -> i32 {
        let Some(e) = ef_from(h) else { return sce(ESRCH) };
        if pat == 0 || mode & (EVF_WAITMODE_AND | EVF_WAITMODE_OR) == 0 { return sce(EINVAL); }
        let start = Instant::now();
        let deadline = if timeout.is_null() { None } else { Some(deadline_us(*timeout as u64)) };
        let mut s = e.st.lock();
        if ef_satisfied(s.bits, pat, mode) {
            if !result.is_null() { *result = s.bits; }
            ef_clear(&mut s.bits, pat, mode);
            return 0;
        }
        if e.attr & EVF_ATTR_SINGLE != 0 && s.waiters.iter().any(|w| w.outcome.is_none()) { return sce(EPERM); }
        let id = s.next_id;
        s.next_id += 1;
        s.waiters.push(EfWaiter { id, thread: tid(), pat, mode, outcome: None });
        let (err, bits) = loop {
            let i = s.waiters.iter().position(|w| w.id == id).unwrap();
            if let Some(o) = s.waiters[i].outcome {
                s.waiters.remove(i);
                break o;
            }
            match deadline {
                Some(d) => {
                    if crate::thread::gated(&mut s, |s| e.cv.wait_until(s, d)).timed_out() {
                        let i = s.waiters.iter().position(|w| w.id == id).unwrap();
                        if let Some(o) = s.waiters[i].outcome {
                            s.waiters.remove(i);
                            break o;
                        }
                        s.waiters.remove(i);
                        break (ETIMEDOUT, s.bits);
                    }
                }
                None => crate::thread::gated(&mut s, |s| e.cv.wait(s)),
            }
        };
        crate::gpu::timeline::detail(|| format!("{} (set by {})", e.name, s.setter));
        if !result.is_null() { *result = bits; }
        if !timeout.is_null() {
            *timeout = if err == ETIMEDOUT { 0 } else { (*timeout).saturating_sub(start.elapsed().as_micros() as u32) };
        }
        if err == 0 { 0 } else { sce(err) }
    }
    fn sceKernelCancelEventFlag(h: u64, set: u64, waiters: *mut i32) -> i32 {
        let Some(e) = ef_from(h) else { return sce(ESRCH) };
        let mut s = e.st.lock();
        s.bits = set;
        let n = e.release_all(&mut s, ECANCELED);
        if !waiters.is_null() { *waiters = n; }
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libkernel", [
        scePthreadMutexattrInit, scePthreadMutexattrDestroy, scePthreadMutexattrSettype, scePthreadMutexattrGettype,
        scePthreadMutexattrSetprotocol, scePthreadMutexattrSetpshared, scePthreadMutexInit, scePthreadMutexDestroy,
        scePthreadMutexLock, scePthreadMutexTrylock, scePthreadMutexTimedlock, scePthreadMutexUnlock,
        scePthreadCondattrInit, scePthreadCondattrDestroy, scePthreadCondInit, scePthreadCondDestroy,
        scePthreadCondWait, scePthreadCondTimedwait, scePthreadCondSignal, scePthreadCondBroadcast,
        scePthreadRwlockattrInit, scePthreadRwlockattrDestroy,
        scePthreadRwlockInit, scePthreadRwlockDestroy, scePthreadRwlockRdlock, scePthreadRwlockWrlock,
        scePthreadRwlockTryrdlock, scePthreadRwlockTrywrlock, scePthreadRwlockTimedrdlock,
        scePthreadRwlockTimedwrlock, scePthreadRwlockUnlock, sceKernelCreateSema, sceKernelDeleteSema,
        sceKernelWaitSema, sceKernelPollSema, sceKernelSignalSema, sceKernelCancelSema, sceKernelCreateEventFlag,
        sceKernelDeleteEventFlag, sceKernelSetEventFlag, sceKernelClearEventFlag, sceKernelPollEventFlag,
        sceKernelWaitEventFlag, sceKernelCancelEventFlag,
    ]);
    reg!(r, "libScePosix", [
        pthread_mutexattr_init, pthread_mutexattr_destroy, pthread_mutexattr_settype, pthread_mutexattr_setprotocol,
        pthread_mutex_init, pthread_mutex_destroy, pthread_mutex_lock, pthread_mutex_trylock, pthread_mutex_timedlock,
        pthread_mutex_unlock, pthread_cond_init, pthread_cond_destroy, pthread_cond_wait, pthread_cond_timedwait,
        pthread_cond_signal, pthread_cond_broadcast, pthread_rwlock_init, pthread_rwlock_destroy,
        pthread_rwlock_rdlock, pthread_rwlock_wrlock, pthread_rwlock_unlock,
    ]);
}
