//! Pipelines created on worker threads (`tune pipe_async`: the number of
//! workers, 0 = on the CP as before). A CP that needs a pipeline nobody has
//! made yet makes its shader modules and layouts, queues the driver's compile
//! here and records a bind of the pipeline's slot; the recorder thread waits
//! for the slot when it reaches that bind (`rec::Rec::cmd_bind_pipeline_slot`),
//! while the CP goes on with the next commands - their new pipelines then
//! compile at the same time, and the CP's other work overlaps the compile.
//! (First sight of a shader cost the CP 90 ms per graphics and up to 350 ms
//! per compute pipeline at the 31% clock, one after another.)

use ash::vk;
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A pipeline being made: its result once the worker has it.
pub struct PipeSlot {
    state: Mutex<Option<Result<vk::Pipeline, String>>>,
    cv: Condvar,
}

impl PipeSlot {
    fn new() -> Arc<PipeSlot> {
        Arc::new(PipeSlot { state: Mutex::new(None), cv: Condvar::new() })
    }

    /// A slot for a pipeline made already.
    pub fn done(p: vk::Pipeline) -> Arc<PipeSlot> {
        Arc::new(PipeSlot { state: Mutex::new(Some(Ok(p))), cv: Condvar::new() })
    }

    fn finish(&self, r: Result<vk::Pipeline, String>) {
        *self.state.lock() = Some(r);
        self.cv.notify_all();
    }

    /// The result, if the compile has finished.
    pub fn get(&self) -> Option<Result<vk::Pipeline, String>> {
        self.state.lock().clone()
    }

    /// The result, waiting for the compile.
    pub fn wait(&self) -> Result<vk::Pipeline, String> {
        let mut g = self.state.lock();
        loop {
            if let Some(r) = g.as_ref() {
                return r.clone();
            }
            self.cv.wait(&mut g);
        }
    }
}

pub type Job = Box<dyn FnOnce() -> Result<vk::Pipeline, String> + Send>;

/// The compiles to run: the first `waited` are pipelines a frame waits for,
/// the others those of draws left out meanwhile (`spawn`; `tune
/// compile_prio`).
struct Queue {
    jobs: VecDeque<(Job, Arc<PipeSlot>)>,
    waited: usize,
}

struct Pool {
    jobs: Mutex<Queue>,
    cv: Condvar,
}

static POOL: Pool = Pool { jobs: Mutex::new(Queue { jobs: VecDeque::new(), waited: 0 }), cv: Condvar::new() };
/// Workers started so far.
static STARTED: AtomicUsize = AtomicUsize::new(0);
/// Compiles queued or running.
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
/// Compiles done here, and the time they took (SOTC_PERF, `render`).
pub static DONE: AtomicUsize = AtomicUsize::new(0);
pub static BUSY_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Worker threads to use (0: compile on the CP; `tune pipe_async` -1: the
/// logical processors less 4 - the game's busiest threads -, 2 to 8).
pub fn workers() -> usize {
    match crate::tune::get(crate::tune::PIPE_ASYNC) {
        n if n < 0 => {
            // (Asked at every draw by the prepare thread, `render::ahead_draw`.)
            static AUTO: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *AUTO.get_or_init(|| std::thread::available_parallelism().map_or(2, |p| p.get().saturating_sub(4)).clamp(2, 8))
        }
        n => n.min(8) as usize,
    }
}

/// Burst workers (`tune pipe_burst`): beyond `workers`, compiling only while
/// a thread waits for a compile (`wait_begin`).
pub fn burst_workers() -> usize {
    match crate::tune::get(crate::tune::PIPE_BURST) {
        n if n < 0 => {
            static AUTO: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *AUTO.get_or_init(|| std::thread::available_parallelism().map_or(1, |p| p.get()).saturating_sub(1).saturating_sub(workers()))
        }
        n => n.min(32) as usize,
    }
}

/// Threads waiting for a compiling pipeline, burst workers started, and
/// the compiles burst workers ran (SOTC_PERF).
static WAITING: AtomicUsize = AtomicUsize::new(0);
static BURST_STARTED: AtomicUsize = AtomicUsize::new(0);
pub static BURST_DONE: AtomicUsize = AtomicUsize::new(0);
static BURST: Mutex<()> = Mutex::new(());
static BURST_CV: Condvar = Condvar::new();

/// A thread starts waiting for a compile (the recorder at a compiling
/// pipeline's bind; `wait_end` after): burst workers compile meanwhile.
pub fn wait_begin() {
    WAITING.fetch_add(1, Ordering::AcqRel);
    let want = burst_workers();
    while BURST_STARTED.load(Ordering::Acquire) < want {
        let n = BURST_STARTED.fetch_add(1, Ordering::AcqRel);
        if n >= want {
            BURST_STARTED.fetch_sub(1, Ordering::AcqRel);
            break;
        }
        if crate::thread::spawn_host(&format!("GPU-burst{n}"), 4 << 20, Box::new(move || burst_worker(n))).is_err() {
            BURST_STARTED.fetch_sub(1, Ordering::AcqRel);
            break;
        }
    }
    let _g = BURST.lock();
    BURST_CV.notify_all();
}

pub fn wait_end() {
    WAITING.fetch_sub(1, Ordering::AcqRel);
}

fn burst_worker(n: usize) {
    crate::log::set_thread_name("GPU-burst");
    loop {
        if WAITING.load(Ordering::Acquire) > 0 && n < burst_workers() && run_one() {
            BURST_DONE.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        // (Woken when a wait begins; while one lasts, the queue is looked at
        // again every 20 ms.)
        let mut g = BURST.lock();
        let idle = WAITING.load(Ordering::Acquire) == 0 || n >= burst_workers();
        BURST_CV.wait_for(&mut g, std::time::Duration::from_millis(if idle { 1000 } else { 20 }));
    }
}

/// Background work behind the compiles (`spawn_low`), and how much of it runs.
pub type LowJob = Box<dyn FnOnce() + Send>;
static LOW: Mutex<VecDeque<LowJob>> = Mutex::new(VecDeque::new());
static LOW_RUNNING: AtomicUsize = AtomicUsize::new(0);

/// Workers that may run background work at once: the others stay free for
/// the session's own compiles.
fn low_cap() -> usize {
    (workers().max(1) / 2).max(1)
}

fn start_workers() {
    let want = workers().max(1);
    while STARTED.load(Ordering::Acquire) < want {
        let n = STARTED.fetch_add(1, Ordering::AcqRel);
        if n >= want {
            STARTED.fetch_sub(1, Ordering::AcqRel);
            break;
        }
        if crate::thread::spawn_host(&format!("GPU-pipe{n}"), 4 << 20, Box::new(worker)).is_err() {
            STARTED.fetch_sub(1, Ordering::AcqRel);
            break;
        }
    }
}

/// Queues background work (the pipeline manifest's compiles, `manifest`): a
/// worker runs it when no compile is queued, at most `low_cap` workers at a
/// time. Without workers (`pipe_async` 0) it is dropped.
pub fn spawn_low(job: LowJob) {
    if workers() == 0 {
        return;
    }
    start_workers();
    if STARTED.load(Ordering::Acquire) == 0 {
        return;
    }
    {
        // (Queued under the jobs' lock: a worker between its look at the
        // queues and its wait would miss the wake-up.)
        let _g = POOL.jobs.lock();
        LOW.lock().push_back(job);
    }
    POOL.cv.notify_one();
}

/// Queues `job` (the driver's pipeline creation, from modules and a layout
/// that stay alive) and returns its slot; `waited`: a frame waits for the
/// pipeline (compute, or a draw that is not left out while it compiles),
/// queued before those nobody waits for (`tune compile_prio`).
pub fn spawn(job: Job, waited: bool) -> Arc<PipeSlot> {
    start_workers();
    let slot = PipeSlot::new();
    IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
    {
        let mut q = POOL.jobs.lock();
        if waited && prio() {
            let i = q.waited;
            q.jobs.insert(i, (job, slot.clone()));
            q.waited += 1;
        } else {
            q.jobs.push_back((job, slot.clone()));
        }
    }
    POOL.cv.notify_one();
    // (No worker could be started: the job runs here.)
    if STARTED.load(Ordering::Acquire) == 0 {
        run_one();
    }
    slot
}

fn prio() -> bool {
    crate::tune::get(crate::tune::COMPILE_PRIO) != 0
}

/// Compiles run by the thread about to wait for them (`help`; SOTC_PERF).
pub static HELPED: AtomicUsize = AtomicUsize::new(0);

/// A thread about to wait for `slot` (the recorder at its bind) compiles it
/// itself when no worker has started it yet (`tune compile_prio`): a draw
/// that cannot be left out may wait for a pipeline queued as not waited for.
pub fn help(slot: &PipeSlot) {
    if !prio() {
        return;
    }
    let job = {
        let mut q = POOL.jobs.lock();
        let Some(i) = q.jobs.iter().position(|(_, s)| std::ptr::eq(Arc::as_ptr(s), slot)) else { return };
        if i < q.waited {
            q.waited -= 1;
        }
        q.jobs.remove(i)
    };
    if let Some((job, s)) = job {
        HELPED.fetch_add(1, Ordering::Relaxed);
        run(job, s);
    }
}

fn run_one() -> bool {
    let job = {
        let mut q = POOL.jobs.lock();
        let j = q.jobs.pop_front();
        if j.is_some() {
            q.waited = q.waited.saturating_sub(1);
        }
        j
    };
    let Some((job, slot)) = job else { return false };
    run(job, slot);
    true
}

fn run(job: Job, slot: Arc<PipeSlot>) {
    let t0 = std::time::Instant::now();
    let r = job();
    BUSY_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    DONE.fetch_add(1, Ordering::Relaxed);
    if let Err(e) = &r {
        crate::error!("pipeline compile: {e}");
    }
    slot.finish(r);
    IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
}

fn worker() {
    crate::log::set_thread_name("GPU-pipe");
    loop {
        // (Compiles first; background work only while none is queued.)
        let low = {
            let mut g = POOL.jobs.lock();
            loop {
                if !g.jobs.is_empty() {
                    break None;
                }
                if LOW_RUNNING.load(Ordering::Acquire) < low_cap() {
                    if let Some(j) = LOW.lock().pop_front() {
                        LOW_RUNNING.fetch_add(1, Ordering::AcqRel);
                        break Some(j);
                    }
                }
                POOL.cv.wait(&mut g);
            }
        };
        match low {
            Some(j) => {
                j();
                LOW_RUNNING.fetch_sub(1, Ordering::AcqRel);
            }
            None => {
                run_one();
            }
        }
    }
}

/// A compile is queued or running.
pub fn busy() -> bool {
    IN_FLIGHT.load(Ordering::Relaxed) != 0
}

/// Waits (at most `timeout`) until no compile is queued or running: before
/// the pipeline cache is written at exit, so it holds them.
pub fn idle(timeout: std::time::Duration) {
    let t0 = std::time::Instant::now();
    while IN_FLIGHT.load(Ordering::Acquire) != 0 && t0.elapsed() < timeout {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}
