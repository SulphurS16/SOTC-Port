//! What a game's threads wait for one another with: locks, conditions, semaphores, flags, locks for readers and writers.
//!
//! Its threads hand each other work many times a frame, often for a few microseconds. Being put to sleep and woken by the system
//! costs several on both sides each time, and more until the processor is awake again. So a thread that waits stays awake for a
//! moment first (`Patience`): where such waits have been short lately, and only as many threads at once as there are processors to
//! spare. What is signalled wakes as many as can go on, not all.
//!
//! Nothing here belongs to one system: sleeping and waking is `parking_lot_core`'s, which has every system's own way.

use parking_lot::lock_api::{RawMutex as _, RawMutexTimed as _, RawRwLock as _, RawRwLockRecursive as _, RawRwLockRecursiveTimed as _, RawRwLockTimed as _};
use parking_lot::{RawMutex, RawRwLock};
use parking_lot_core::{DEFAULT_PARK_TOKEN, DEFAULT_UNPARK_TOKEN, FilterOp, ParkResult, ParkToken, park, unpark_all, unpark_filter, unpark_one};
use std::cell::{Cell, UnsafeCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

/// A number of the calling thread's own, from 1 on.
fn me() -> u32 {
    thread_local!(static ME: Cell<u32> = const { Cell::new(0) });
    static NEXT: AtomicU32 = AtomicU32::new(1);
    ME.with(|m| {
        if m.get() == 0 {
            m.set(NEXT.fetch_add(1, Relaxed));
        }
        m.get()
    })
}

// ---------------------------------------------------------------------------
// Waiting awake

/// The longest a thread waits awake.
const AWAKE: Duration = Duration::from_micros(40);
/// Waits longer than this count as this long.
const LONG: u32 = 400;

/// Threads waiting awake now, and how many may: a quarter of the processors, so that those who work have theirs.
static WAKEFUL: AtomicU32 = AtomicU32::new(0);
/// How many may, where the caller knows better than the system says (said before the first wait).
static TOLD: OnceLock<u32> = OnceLock::new();
pub fn few_awake(most: u32) {
    let _ = TOLD.set(most);
}
fn most_awake() -> u32 {
    static MOST: OnceLock<u32> = OnceLock::new();
    *MOST.get_or_init(|| std::env::var("SYNC_AWAKE").ok().and_then(|v| v.parse().ok()).or(TOLD.get().copied()).unwrap_or(std::thread::available_parallelism().map_or(2, |n| n.get() as u32 / 4)))
}

/// Whether waiting awake pays at one object: how long its last waits took, in microseconds, the newest counting an eighth.
#[derive(Debug)]
struct Patience(AtomicU32);
impl Patience {
    const fn new() -> Patience {
        Patience(AtomicU32::new(0))
    }
    /// Waits for `there` awake, for as long as that pays. True: it came.
    fn awake(&self, mut there: impl FnMut() -> bool) -> bool {
        if self.0.load(Relaxed) > 4 * AWAKE.as_micros() as u32 {
            return false;
        }
        if WAKEFUL.fetch_add(1, Relaxed) >= most_awake() {
            WAKEFUL.fetch_sub(1, Relaxed);
            return false;
        }
        let end = Instant::now() + AWAKE;
        let came = 'wait: loop {
            for _ in 0..16 {
                if there() {
                    break 'wait true;
                }
                std::hint::spin_loop();
            }
            if Instant::now() >= end {
                break false;
            }
        };
        WAKEFUL.fetch_sub(1, Relaxed);
        came
    }
    fn took(&self, t: Duration) {
        let (old, new) = (self.0.load(Relaxed), (t.as_micros() as u32).min(LONG));
        self.0.store(old - old / 8 + new / 8, Relaxed);
    }
}

// ---------------------------------------------------------------------------
// Lock

/// A lock that knows who has it, and how many times over.
pub struct Lock {
    raw: RawMutex,
    owner: AtomicU32,
    times: UnsafeCell<u32>,
}
// SAFETY: `times` is its owner's alone.
unsafe impl Sync for Lock {}
unsafe impl Send for Lock {}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Taken {
    Yes,
    /// The caller has it already (`again` counts once more).
    Already,
    /// Someone else has it still.
    No,
}

impl Default for Lock {
    fn default() -> Lock {
        Lock::new()
    }
}
impl Lock {
    pub const fn new() -> Lock {
        Lock { raw: RawMutex::INIT, owner: AtomicU32::new(0), times: UnsafeCell::new(0) }
    }
    fn taken(&self, times: u32) {
        self.owner.store(me(), Relaxed);
        // SAFETY: this thread has the lock.
        unsafe { *self.times.get() = times };
    }
    pub fn mine(&self) -> bool {
        self.owner.load(Relaxed) == me()
    }
    pub fn lock(&self, until: Option<Instant>) -> Taken {
        if self.mine() {
            return Taken::Already;
        }
        match until {
            None => self.raw.lock(),
            Some(t) => {
                if !self.raw.try_lock_until(t) {
                    return Taken::No;
                }
            }
        }
        self.taken(1);
        Taken::Yes
    }
    pub fn try_lock(&self) -> Taken {
        if self.mine() {
            return Taken::Already;
        }
        if !self.raw.try_lock() {
            return Taken::No;
        }
        self.taken(1);
        Taken::Yes
    }
    /// Once more by the thread that has it.
    pub fn again(&self) {
        debug_assert!(self.mine());
        // SAFETY: this thread has the lock.
        unsafe { *self.times.get() += 1 };
    }
    /// False: the caller doesn't have it.
    pub fn unlock(&self) -> bool {
        if !self.mine() {
            return false;
        }
        // SAFETY: this thread has the lock, and gives it up only when it has been unlocked as many times as locked.
        unsafe {
            let n = self.times.get();
            *n -= 1;
            if *n == 0 {
                self.owner.store(0, Relaxed);
                self.raw.unlock();
            }
        }
        true
    }
    /// Gives it up however many times it was locked; None: the caller doesn't have it.
    fn release(&self) -> Option<u32> {
        if !self.mine() {
            return None;
        }
        // SAFETY: this thread has the lock.
        unsafe {
            let n = *self.times.get();
            self.owner.store(0, Relaxed);
            self.raw.unlock();
            Some(n)
        }
    }
    fn take_back(&self, times: u32) {
        self.raw.lock();
        self.taken(times);
    }
}

// ---------------------------------------------------------------------------
// Condition

/// Waited for with a lock held, which is given up meanwhile.
pub struct Condition {
    /// Changes with every signal.
    signals: AtomicU32,
    asleep: AtomicU32,
    patience: Patience,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Waited {
    Signalled,
    TimedOut,
    /// The caller didn't have the lock.
    NotLocked,
}

impl Default for Condition {
    fn default() -> Condition {
        Condition::new()
    }
}
impl Condition {
    pub const fn new() -> Condition {
        Condition { signals: AtomicU32::new(0), asleep: AtomicU32::new(0), patience: Patience::new() }
    }
    fn key(&self) -> usize {
        self as *const _ as usize
    }
    /// Until the next signal (or sooner: the caller looks whether what it waits for is there).
    pub fn wait(&self, l: &Lock, until: Option<Instant>) -> Waited {
        let before = self.signals.load(SeqCst);
        let Some(times) = l.release() else { return Waited::NotLocked };
        let t = Instant::now();
        let mut came = self.patience.awake(|| self.signals.load(Acquire) != before);
        if !came {
            self.asleep.fetch_add(1, SeqCst);
            // SAFETY: the closures neither panic nor park.
            let r = unsafe { park(self.key(), || self.signals.load(SeqCst) == before, || {}, |_, _| {}, DEFAULT_PARK_TOKEN, until) };
            self.asleep.fetch_sub(1, SeqCst);
            came = r != ParkResult::TimedOut || self.signals.load(SeqCst) != before;
        }
        self.patience.took(t.elapsed());
        l.take_back(times);
        if came { Waited::Signalled } else { Waited::TimedOut }
    }
    pub fn signal(&self) {
        self.signals.fetch_add(1, SeqCst);
        if self.asleep.load(SeqCst) != 0 {
            // SAFETY: as in `wait`.
            unsafe { unpark_one(self.key(), |_| DEFAULT_UNPARK_TOKEN) };
        }
    }
    pub fn broadcast(&self) {
        self.signals.fetch_add(1, SeqCst);
        if self.asleep.load(SeqCst) != 0 {
            // SAFETY: as in `wait`.
            unsafe { unpark_all(self.key(), DEFAULT_UNPARK_TOKEN) };
        }
    }
}

// ---------------------------------------------------------------------------
// Semaphore

pub struct Semaphore {
    count: AtomicI32,
    most: i32,
    asleep: AtomicU32,
    patience: Patience,
}
impl Semaphore {
    pub const fn new(count: i32, most: i32) -> Semaphore {
        Semaphore { count: AtomicI32::new(count), most, asleep: AtomicU32::new(0), patience: Patience::new() }
    }
    pub fn most(&self) -> i32 {
        self.most
    }
    fn key(&self) -> usize {
        self as *const _ as usize
    }
    pub fn try_take(&self, n: i32) -> bool {
        self.count.fetch_update(SeqCst, SeqCst, |c| (c >= n).then(|| c - n)).is_ok()
    }
    /// False: not there in time.
    pub fn take(&self, n: i32, until: Option<Instant>) -> bool {
        if self.try_take(n) {
            return true;
        }
        let t = Instant::now();
        let there = || self.count.load(Relaxed) >= n && self.try_take(n);
        let mut got = self.patience.awake(there);
        while !got {
            self.asleep.fetch_add(1, SeqCst);
            // SAFETY: the closures neither panic nor park.
            let r = unsafe { park(self.key(), || self.count.load(SeqCst) < n, || {}, |_, _| {}, ParkToken(n as usize), until) };
            self.asleep.fetch_sub(1, SeqCst);
            got = self.try_take(n);
            if r == ParkResult::TimedOut {
                break;
            }
        }
        self.patience.took(t.elapsed());
        got
    }
    /// False: more than it may hold.
    pub fn give(&self, n: i32) -> bool {
        let Ok(c) = self.count.fetch_update(SeqCst, SeqCst, |c| c.checked_add(n).filter(|c| *c <= self.most)) else { return false };
        self.wake(c + n);
        true
    }
    pub fn set(&self, n: i32) {
        self.count.store(n, SeqCst);
        self.wake(n);
    }
    /// Wakes those asleep that can go on with `left`.
    fn wake(&self, mut left: i32) {
        if self.asleep.load(SeqCst) == 0 {
            return;
        }
        let pick = |t: ParkToken| {
            if left <= 0 {
                FilterOp::Stop
            } else if t.0 as i32 <= left {
                left -= t.0 as i32;
                FilterOp::Unpark
            } else {
                FilterOp::Skip
            }
        };
        // SAFETY: the closures neither panic nor park.
        unsafe { unpark_filter(self.key(), pick, |_| DEFAULT_UNPARK_TOKEN) };
    }
}

// ---------------------------------------------------------------------------
// Flags

/// 64 bits to wait for.
pub struct Flags {
    bits: AtomicU64,
    asleep: AtomicU32,
    patience: Patience,
}
/// What is waited for: all of the bits or any, and what becomes of them then.
#[derive(Clone, Copy, Debug)]
pub struct Want {
    pub bits: u64,
    pub all: bool,
    pub clear_all: bool,
    pub clear_these: bool,
}
impl Want {
    fn there(&self, now: u64) -> bool {
        if self.all { now & self.bits == self.bits } else { now & self.bits != 0 }
    }
}
impl Flags {
    pub const fn new(bits: u64) -> Flags {
        Flags { bits: AtomicU64::new(bits), asleep: AtomicU32::new(0), patience: Patience::new() }
    }
    fn key(&self) -> usize {
        self as *const _ as usize
    }
    /// The bits as they were; Err: not what is wanted.
    pub fn try_take(&self, w: Want) -> Result<u64, u64> {
        self.bits.fetch_update(SeqCst, SeqCst, |b| w.there(b).then(|| if w.clear_all { 0 } else if w.clear_these { b & !w.bits } else { b }))
    }
    pub fn take(&self, w: Want, until: Option<Instant>) -> Result<u64, u64> {
        if let Ok(b) = self.try_take(w) {
            return Ok(b);
        }
        let t = Instant::now();
        let mut r = Err(0);
        self.patience.awake(|| {
            if w.there(self.bits.load(Relaxed)) {
                r = self.try_take(w);
            }
            r.is_ok()
        });
        while r.is_err() {
            self.asleep.fetch_add(1, SeqCst);
            // SAFETY: the closures neither panic nor park.
            let p = unsafe { park(self.key(), || !w.there(self.bits.load(SeqCst)), || {}, |_, _| {}, DEFAULT_PARK_TOKEN, until) };
            self.asleep.fetch_sub(1, SeqCst);
            r = self.try_take(w);
            if p == ParkResult::TimedOut {
                break;
            }
        }
        self.patience.took(t.elapsed());
        r
    }
    fn wake(&self) {
        if self.asleep.load(SeqCst) != 0 {
            // SAFETY: as in `take`.
            unsafe { unpark_all(self.key(), DEFAULT_UNPARK_TOKEN) };
        }
    }
    pub fn set(&self, bits: u64) {
        self.bits.fetch_or(bits, SeqCst);
        self.wake();
    }
    /// Keeps only these.
    pub fn keep(&self, bits: u64) {
        self.bits.fetch_and(bits, SeqCst);
    }
    pub fn replace(&self, bits: u64) {
        self.bits.store(bits, SeqCst);
        self.wake();
    }
}

// ---------------------------------------------------------------------------
// Readers and writers

/// Any number of readers, each as often as it likes, or one writer.
pub struct Shared {
    raw: RawRwLock,
    writer: AtomicU32,
    /// How often it is locked for reading. (The lock underneath can't be asked: it counts as written from the moment a writer
    /// waits for the readers to leave.)
    readers: AtomicU32,
}
impl Default for Shared {
    fn default() -> Shared {
        Shared::new()
    }
}
impl Shared {
    pub const fn new() -> Shared {
        Shared { raw: RawRwLock::INIT, writer: AtomicU32::new(0), readers: AtomicU32::new(0) }
    }
    fn mine(&self) -> bool {
        self.writer.load(Relaxed) == me()
    }
    pub fn read(&self, until: Option<Instant>) -> Taken {
        if self.mine() {
            return Taken::Already;
        }
        match until {
            None => self.raw.lock_shared_recursive(),
            Some(t) => {
                if !self.raw.try_lock_shared_recursive_until(t) {
                    return Taken::No;
                }
            }
        }
        self.readers.fetch_add(1, Relaxed);
        Taken::Yes
    }
    pub fn try_read(&self) -> Taken {
        if self.mine() {
            Taken::Already
        } else if self.raw.try_lock_shared_recursive() {
            self.readers.fetch_add(1, Relaxed);
            Taken::Yes
        } else {
            Taken::No
        }
    }
    pub fn write(&self, until: Option<Instant>) -> Taken {
        if self.mine() {
            return Taken::Already;
        }
        match until {
            None => self.raw.lock_exclusive(),
            Some(t) => {
                if !self.raw.try_lock_exclusive_until(t) {
                    return Taken::No;
                }
            }
        }
        self.writer.store(me(), Relaxed);
        Taken::Yes
    }
    pub fn try_write(&self) -> Taken {
        if self.mine() {
            return Taken::Already;
        }
        if !self.raw.try_lock_exclusive() {
            return Taken::No;
        }
        self.writer.store(me(), Relaxed);
        Taken::Yes
    }
    /// False: the caller has nothing to give up.
    pub fn unlock(&self) -> bool {
        if self.mine() {
            self.writer.store(0, Relaxed);
            // SAFETY: this thread wrote.
            unsafe { self.raw.unlock_exclusive() };
            return true;
        }
        if self.readers.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_err() {
            return false;
        }
        // SAFETY: one of those counted.
        unsafe { self.raw.unlock_shared() };
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicU64;
    use std::thread;

    fn soon() -> Option<Instant> {
        Some(Instant::now() + Duration::from_millis(30))
    }

    #[test]
    fn a_lock_counts_and_knows_its_owner() {
        let l = Arc::new(Lock::new());
        assert!(!l.unlock());
        assert_eq!(l.lock(None), Taken::Yes);
        assert_eq!(l.lock(None), Taken::Already);
        l.again();
        let m = l.clone();
        thread::spawn(move || {
            assert_eq!((m.try_lock(), m.lock(soon())), (Taken::No, Taken::No));
            assert!(!m.unlock());
        })
        .join()
        .unwrap();
        assert!(l.unlock() && l.mine() && l.unlock() && !l.mine() && !l.unlock());
        assert_eq!(l.try_lock(), Taken::Yes);
    }

    #[test]
    fn locks_keep_others_out() {
        struct Both(Lock, UnsafeCell<u64>);
        unsafe impl Sync for Both {}
        let b = Arc::new(Both(Lock::new(), UnsafeCell::new(0)));
        let l: Vec<_> = (0..8)
            .map(|_| {
                let b = b.clone();
                thread::spawn(move || {
                    for _ in 0..20_000 {
                        b.0.lock(None);
                        unsafe { *b.1.get() += 1 };
                        b.0.unlock();
                    }
                })
            })
            .collect();
        l.into_iter().for_each(|t| t.join().unwrap());
        assert_eq!(unsafe { *b.1.get() }, 160_000);
    }

    /// A queue as engines make them: every item is taken once, by threads that sleep when there is none.
    #[test]
    fn conditions_lose_no_signal() {
        struct Queue(Lock, Condition, UnsafeCell<(u64, bool)>);
        unsafe impl Sync for Queue {}
        let q = Arc::new(Queue(Lock::new(), Condition::new(), UnsafeCell::new((0, false))));
        let taken = Arc::new(AtomicU64::new(0));
        let l: Vec<_> = (0..6)
            .map(|_| {
                let (q, taken) = (q.clone(), taken.clone());
                thread::spawn(move || {
                    q.0.lock(None);
                    loop {
                        let s = unsafe { &mut *q.2.get() };
                        if s.0 > 0 {
                            s.0 -= 1;
                            q.0.unlock();
                            taken.fetch_add(1, Relaxed);
                            q.0.lock(None);
                        } else if s.1 {
                            break;
                        } else {
                            assert_eq!(q.1.wait(&q.0, None), Waited::Signalled);
                        }
                    }
                    q.0.unlock();
                })
            })
            .collect();
        for i in 0..30_000u64 {
            q.0.lock(None);
            unsafe { (*q.2.get()).0 += 1 };
            q.1.signal();
            q.0.unlock();
            if i % 512 == 0 {
                thread::sleep(Duration::from_micros(200));
            }
        }
        q.0.lock(None);
        unsafe { (*q.2.get()).1 = true };
        q.1.broadcast();
        q.0.unlock();
        l.into_iter().for_each(|t| t.join().unwrap());
        assert_eq!(taken.load(Relaxed), 30_000);
    }

    #[test]
    fn a_condition_times_out_with_its_lock_held_as_before() {
        let (l, c) = (Lock::new(), Condition::new());
        assert_eq!(c.wait(&l, soon()), Waited::NotLocked);
        l.lock(None);
        l.again();
        assert_eq!(c.wait(&l, soon()), Waited::TimedOut);
        assert!(l.unlock() && l.mine() && l.unlock() && !l.mine());
    }

    #[test]
    fn semaphores_give_what_they_got() {
        let s = Arc::new(Semaphore::new(0, 1_000_000));
        let l: Vec<_> = (1..=4)
            .map(|n| {
                let s = s.clone();
                thread::spawn(move || (0..5_000).for_each(|_| assert!(s.take(n, None))))
            })
            .collect();
        for i in 0..50_000 {
            assert!(s.give(1));
            if i % 1000 == 0 {
                thread::sleep(Duration::from_micros(100));
            }
        }
        l.into_iter().for_each(|t| t.join().unwrap());
        assert!(!s.try_take(1));
        assert!(!s.take(1, soon()));
        assert!(!Semaphore::new(1, 2).give(2) && Semaphore::new(1, 2).give(1));
    }

    #[test]
    fn flags_by_all_or_any() {
        let f = Arc::new(Flags::new(0b1));
        let w = |bits, all| Want { bits, all, clear_all: false, clear_these: true };
        assert_eq!(f.try_take(w(0b11, true)), Err(0b1));
        assert_eq!(f.try_take(w(0b11, false)), Ok(0b1));
        assert_eq!(f.take(w(0b1, true), soon()), Err(0));
        let g = f.clone();
        let t = thread::spawn(move || g.take(w(0b110, true), None));
        f.set(0b1010);
        thread::sleep(Duration::from_millis(5));
        f.set(0b100);
        assert_eq!(t.join().unwrap(), Ok(0b1110));
        assert_eq!(f.try_take(Want { bits: 8, all: true, clear_all: true, clear_these: false }), Ok(0b1000));
        assert_eq!(f.try_take(w(u64::MAX, false)), Err(0));
    }

    #[test]
    fn readers_share_and_writers_dont() {
        let s = Arc::new(Shared::new());
        assert!(!s.unlock());
        assert_eq!((s.read(None), s.read(None)), (Taken::Yes, Taken::Yes));
        let t = s.clone();
        thread::spawn(move || assert_eq!((t.try_read(), t.try_write(), t.unlock(), t.write(soon())), (Taken::Yes, Taken::No, true, Taken::No))).join().unwrap();
        assert!(s.unlock() && s.unlock() && !s.unlock());
        assert_eq!((s.write(None), s.write(None), s.read(None)), (Taken::Yes, Taken::Already, Taken::Already));
        let t = s.clone();
        thread::spawn(move || assert_eq!((t.try_read(), t.unlock()), (Taken::No, false))).join().unwrap();
        assert!(s.unlock() && !s.unlock());
    }

    #[test]
    fn readers_leave_while_a_writer_waits() {
        let s = Arc::new(Shared::new());
        assert_eq!((s.read(None), s.read(None)), (Taken::Yes, Taken::Yes));
        let t = s.clone();
        let w = thread::spawn(move || (t.write(None), t.unlock()));
        thread::sleep(Duration::from_millis(20));
        // (Once more while the writer waits: whoever reads already may, or both would wait for each other.)
        assert_eq!(s.read(None), Taken::Yes);
        assert!(s.unlock() && s.unlock() && s.unlock());
        assert_eq!(w.join().unwrap(), (Taken::Yes, true));
        assert!(!s.unlock());
    }

    #[test]
    fn readers_and_writers_come_through() {
        struct Both(Shared, UnsafeCell<(u64, u64)>);
        unsafe impl Sync for Both {}
        let b = Arc::new(Both(Shared::new(), UnsafeCell::new((0, 0))));
        let l: Vec<_> = (0..8u32)
            .map(|i| {
                let b = b.clone();
                thread::spawn(move || {
                    for k in 0..10_000u32 {
                        if (k + i) % 7 == 0 {
                            assert_eq!(b.0.write(None), Taken::Yes);
                            unsafe {
                                let x = &mut *b.1.get();
                                x.0 += 1;
                                x.1 += 1;
                            }
                        } else {
                            let again = k % 3 == 0;
                            assert_eq!(b.0.read(None), Taken::Yes);
                            let x = unsafe { *b.1.get() };
                            assert_eq!(x.0, x.1);
                            if again {
                                assert_eq!(b.0.read(None), Taken::Yes);
                                assert!(b.0.unlock());
                            }
                        }
                        assert!(b.0.unlock());
                    }
                })
            })
            .collect();
        l.into_iter().for_each(|t| t.join().unwrap());
        assert!(!b.0.unlock());
        assert!(unsafe { (*b.1.get()).0 } > 11_000);
    }

    /// Two threads hand a ball to and fro: much faster awake than asleep. (Printed, not judged: the machine may be busy.)
    #[test]
    fn to_and_fro() {
        let (a, b) = (Arc::new(Semaphore::new(0, 1)), Arc::new(Semaphore::new(0, 1)));
        let (c, d) = (a.clone(), b.clone());
        let t = thread::spawn(move || {
            for _ in 0..20_000 {
                c.take(1, None);
                d.give(1);
            }
        });
        let s = Instant::now();
        for _ in 0..20_000 {
            a.give(1);
            b.take(1, None);
        }
        println!("to and fro: {:.2} us", s.elapsed().as_secs_f64() * 1e6 / 20_000.0);
        t.join().unwrap();
    }
}
