//! Parallel recording of the graphics queue's long runs (`tune par`: the
//! recording workers, 0 off; a prototype, measured on replayed frames;
//! docs/archive/STATUS-to-2026-11-07.md gap 7, C5; adapted in concept from another port's
//! `gpu/par.rs`, docs/REFERENCE-DS.md).
//!
//! At a command outside the runs it considered, the graphics CP scans the
//! run ahead (commands, register state, markers, DMA_DATA into registers:
//! `cp::run_commands`); a run of `tune par_min` commands or more is split into
//! chunks of equal command counts. A scratch command processor steps the
//! run's register state to each chunk's start; worker k records chunk k+1
//! from there with a command processor and a renderer instance of its own
//! (`render::make_worker_instance`), while the graphics CP records chunk 0.
//! Batches go to the GPU in program order: at each chunk's start the
//! graphics CP submits its own work, gives the chunk its turn (the worker
//! submits its batch through the normal path: sequence numbers stay in
//! submission order) and takes over the chunk's end state. A worker that
//! meets work it cannot record without submitting or waiting for
//! unsubmitted work (`render::worker_blocked`) stops its chunk at that
//! command; the graphics CP records the chunk on from there.
//!
//! What a chunk takes over: image write ticks from a range of its own
//! (program order, `render::write_tick`); no memo of "the command before"
//! (`render::break_sequence`). A stopped command emits no draw or dispatch
//! in the worker's batch (its other work, uploads and clears, stays: the
//! graphics CP's record of it finds them done).
//!
//! Known gaps of the prototype: the scratch scan reads indirect draws'
//! arguments as memory holds them when the run is planned (the renderer may
//! read some on the GPU instead); a multi-draw packet stopped after its
//! first draws repeats those when the graphics CP records it.
//!
//! Checked against one thread with `replay .. cmp` (STATUS gap 7);
//! diagnosis: `tune par_runs`, `par_oplog`, `par_serial`, `par_stop_after`.

use super::cp::{CommandProcessor, CpSnap, Engine, Step, Stream};
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};

/// A chunk for a worker: [from, to) of the graphics CP's command buffer and
/// the command processor's state at `from`.
pub struct Job {
    pub from: u64,
    pub to: u64,
    pub start: Box<CpSnap>,
    /// `start` is the state here: the worker steps the register writes up to
    /// `from` itself (`tune par_scan`).
    pub scan_from: Option<u64>,
    /// The chunk's first image write tick (`render::write_tick`).
    pub tick: u64,
    /// The run's last chunk: the graphics CP goes on from its end state.
    pub last: bool,
}

/// A chunk as its worker left it: where it stopped (None: it ran to its
/// end; the packet to record from and, in a multi-draw packet, the first
/// draw not emitted), the command processor's state there, commands
/// recorded. (The state only when the graphics CP goes on from it, or
/// `tune par_check` compares it.)
pub struct Done {
    pub stopped: Option<(u64, u32)>,
    pub state: Option<Box<CpSnap>>,
    pub commands: u64,
    /// Draw-engine packets executed before where the graphics CP goes on
    /// (`prepahead::progress`).
    pub de_packets: u64,
    /// The time from taking the chunk to having recorded it (`tune par_adapt`).
    pub ns: u64,
}

#[derive(Default)]
struct Slot {
    job: Option<Job>,
    done: Option<Done>,
    turn: bool,
    submitted: bool,
    started: bool,
}

/// Chunks stopped after their stopped packet's draw or dispatch was emitted
/// (the graphics CP records on after the packet; a submit or wait the
/// command asked for after emitting it is not made again): the first
/// logged with the site (`render::WORKER_STOP_SITES`).
pub static STOPS_AFTER_EMIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

static SLOTS: Mutex<Vec<Slot>> = Mutex::new(Vec::new());
/// The graphics CP's waits, and each worker's.
static CV_MAIN: Condvar = Condvar::new();
static CV_WORKER: [Condvar; MAX_WORKERS] = [const { Condvar::new() }; MAX_WORKERS];
const MAX_WORKERS: usize = 8;
/// Per worker, what `Slot` holds for those who spin before they park: chunk
/// recorded, its turn given, its batch submitted, a chunk waiting.
static RECORDED: [AtomicBool; MAX_WORKERS] = [const { AtomicBool::new(false) }; MAX_WORKERS];
static TURN: [AtomicBool; MAX_WORKERS] = [const { AtomicBool::new(false) }; MAX_WORKERS];
static SUBMITTED: [AtomicBool; MAX_WORKERS] = [const { AtomicBool::new(false) }; MAX_WORKERS];
static JOB: [AtomicBool; MAX_WORKERS] = [const { AtomicBool::new(false) }; MAX_WORKERS];

/// The recording workers' hand-over flags as bits (cheap, for slow slot
/// waits): per worker k, bit 4k a job given, 4k+1 its chunk recorded,
/// 4k+2 its turn given, 4k+3 its batch submitted.
pub fn flags() -> u64 {
    let mut v = 0u64;
    for k in 0..MAX_WORKERS.min(16) {
        let b = |f: &AtomicBool, i: u32| (f.load(Ordering::Acquire) as u64) << (4 * k as u32 + i);
        v |= b(&JOB[k], 0) | b(&RECORDED[k], 1) | b(&TURN[k], 2) | b(&SUBMITTED[k], 3);
    }
    v
}

/// Polls `flag` up to `tune par_spin_ns` before the caller parks: the
/// hand-overs of a run are tens of microseconds apart, a parked thread's
/// wake-up as long, ten runs and four hand-overs a worker a frame.
fn spin_for(flag: &AtomicBool) {
    let ns = crate::tune::get(crate::tune::PAR_SPIN_NS);
    let hz = crate::hle::kernel::time::tsc_hz_or(0);
    if ns <= 0 || hz == 0 {
        return;
    }
    let end = unsafe { core::arch::x86_64::_rdtsc() } + (ns as u64).saturating_mul(hz / 1000) / 1_000_000;
    while !flag.load(Ordering::Acquire) && unsafe { core::arch::x86_64::_rdtsc() } < end {
        for _ in 0..8 {
            std::hint::spin_loop();
        }
    }
}

/// Recording workers wanted (`tune par`; -1: settings.txt
/// `recording_threads`), at most the renderer instances left after the
/// graphics and compute queues'.
pub fn workers() -> usize {
    let v = match crate::tune::get(crate::tune::PAR) {
        -1 => crate::config::settings().recording_threads.map_or_else(auto_workers, |n| n as i64),
        v => v,
    };
    v.clamp(0, ((super::render::MAX_INST - 2) as i64).min(MAX_WORKERS as i64)) as usize
}

/// The graphics CP's waits for the workers' chunks at their collection: ns
/// and runs (`replay`'s summary).
pub static MAIN_WAIT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The graphics CP's chunk relative to a worker's (`tune par_weight`, in
/// 1/1000; 0: equal). Another port adapts it to the main command
/// processor's waits at collection (`par::main_weight`, docs/REFERENCE-DS.md);
/// here the Shrine's replayed frame took as long with 0.5 and 0.7 as with
/// equal chunks, though this CP waited at every weight (run
/// 20261102-072532), and that rule raised it to 1.1 for nothing.
/// By default (0) half a worker's with four workers or more: the graphics
/// CP's own recording and inline compute are the critical path there, and
/// with five chunks a run its equal share kept it from that work (quiet
/// replays at the desktop's four workers, 500 against 1000: the Shrine
/// 0.983 / 0.969 / 0.956, colossus 7 0.958 / 1.009 / 0.957, colossus 13
/// 0.976 / 1.038 / 1.000; LOG 2026-11-22); equal with fewer.
pub fn main_weight() -> f64 {
    match crate::tune::get(crate::tune::PAR_WEIGHT) {
        w if w > 0 => w.min(4000) as f64 / 1000.0,
        _ if workers() >= 4 => 0.5,
        _ => 1.0,
    }
}

/// A parallel run collected: the graphics CP waited `ns` for its workers.
pub fn note_main_wait(ns: u64) {
    MAIN_WAIT[0].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    MAIN_WAIT[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// `recording_threads = auto`: four workers with 20 or more logical
/// processors, two with 12 or more, none below -- two measured on 12 (6
/// cores) with nothing else running (STATUS gap 7, 2026-11-01); four on the
/// desktop's 24 (frame replays the Shrine 0.85-0.92 of two's wall time,
/// colossus 15 0.94-1.03, walking colossus 15 ~-10%; six no better than
/// four; LOG 2026-11-21/22). Each worker's rings take ~96 MiB of VRAM.
pub fn auto_workers() -> i64 {
    static AUTO: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    *AUTO.get_or_init(|| match crate::thread::logical_processors() {
        n if n >= 20 => 4,
        n if n >= 12 => 2,
        _ => 0,
    })
}

/// How many of the first `n` workers there are (their threads and renderer
/// instances made on first use).
pub fn ready(n: usize) -> usize {
    let mut g = SLOTS.lock();
    if g.len() < n {
        g.resize_with(n, Slot::default);
    }
    for k in 0..n {
        if g[k].started {
            continue;
        }
        if let Err(e) = super::render::make_worker_instance(2 + k) {
            crate::warn!("par: no renderer for worker {k}: {e}");
            return k;
        }
        let name = format!("GPU-par{k}");
        if let Err(e) = crate::thread::spawn_host(&name.clone(), 8 << 20, Box::new(move || worker(k, &name))) {
            crate::warn!("par: no thread for worker {k}: {e}");
            return k;
        }
        g[k].started = true;
    }
    n
}

/// Gives worker `k` chunk `job`. False when the worker cannot be made.
pub fn start(k: usize, job: Job) -> bool {
    if ready(k + 1) <= k {
        return false;
    }
    let mut g = SLOTS.lock();
    let s = &mut g[k];
    s.job = Some(job);
    s.done = None;
    s.turn = false;
    s.submitted = false;
    RECORDED[k].store(false, Ordering::Release);
    TURN[k].store(false, Ordering::Release);
    SUBMITTED[k].store(false, Ordering::Release);
    JOB[k].store(true, Ordering::Release);
    CV_WORKER[k].notify_one();
    true
}

/// Waits until worker `k` has recorded its chunk.
pub fn wait_recorded(k: usize) -> Done {
    spin_for(&RECORDED[k]);
    let mut g = SLOTS.lock();
    loop {
        if let Some(d) = g[k].done.take() {
            return d;
        }
        CV_MAIN.wait(&mut g);
    }
}

/// Gives worker `k`'s chunk its turn and waits until it has submitted.
pub fn submit_turn(k: usize) {
    {
        let mut g = SLOTS.lock();
        g[k].turn = true;
        TURN[k].store(true, Ordering::Release);
        CV_WORKER[k].notify_one();
    }
    spin_for(&SUBMITTED[k]);
    let mut g = SLOTS.lock();
    while !g[k].submitted {
        CV_MAIN.wait(&mut g);
    }
}

fn worker(k: usize, name: &str) {
    crate::log::set_thread_name(name);
    crate::thread::raise_priority();
    super::render::set_worker(2 + k);
    let mut cp = CommandProcessor::new("gfx-par");
    cp.queue = 0;
    let mut hooks = super::render::VkHooks { fallback: super::NullRenderer { logged: 0, gfx: true }, declined: None, follow: None };
    let mut placed = 0;
    loop {
        crate::thread::place_par_worker(k, &mut placed);
        spin_for(&JOB[k]);
        let job = {
            let mut g = SLOTS.lock();
            loop {
                if let Some(j) = g[k].job.take() {
                    JOB[k].store(false, Ordering::Release);
                    break j;
                }
                CV_WORKER[k].wait(&mut g);
            }
        };
        let t_job = std::time::Instant::now();
        cp.restore(&job.start);
        // (To the chunk's start; a step that does not get there leaves the chunk
        // to the graphics CP, whose state there is the exact one.)
        if let Some(scan_from) = job.scan_from {
            let tl = super::timeline::mark();
            let mut st = Stream::new(scan_from, ((job.from - scan_from) / 4) as u32);
            let mut plan_hooks = super::cp::PlanHooks;
            let reached = cp.scan_to(&mut st, job.from, Engine::Draw, &mut plan_hooks);
            super::timeline::end(super::timeline::track_of(2 + k as u8), tl, || "scan to the chunk".into());
            if !reached {
                let mut g = SLOTS.lock();
                g[k].done = Some(Done { stopped: Some((job.from, 0)), state: None, commands: 0, de_packets: 0, ns: 0 });
                RECORDED[k].store(true, Ordering::Release);
                CV_MAIN.notify_one();
                drop(g);
                spin_for(&TURN[k]);
                let mut g = SLOTS.lock();
                while !g[k].turn {
                    CV_WORKER[k].wait(&mut g);
                }
                drop(g);
                // (What the scan queued belongs to the chunks before.)
                let _ = cp.take_pending();
                super::render::worker_turn(true);
                super::render::submit_open(0);
                super::render::worker_turn(false);
                let mut g = SLOTS.lock();
                g[k].submitted = true;
                g[k].turn = false;
                SUBMITTED[k].store(true, Ordering::Release);
                CV_MAIN.notify_one();
                continue;
            }
        }
        // (`tune par_eop`: end-of-pipe writes the scan to the chunk queued are
        // the chunks' before -- their recorders submit them.)
        let _ = cp.take_pending();
        super::render::set_chunk_tick(job.tick);
        super::render::break_sequence(0);
        hooks.follow = None;
        super::render::take_worker_stop();
        super::prepahead::worker_chunk(job.from << 12, job.to << 12);
        let mut s = Stream::new(job.from, ((job.to - job.from) / 4) as u32);
        let commands0 = cp.stats.draws + cp.stats.dispatches;
        let de0 = cp.de_packets;
        // (Packets before the one being executed: a chunk stopped in a
        // packet leaves it to the graphics CP, which counts it then.)
        let mut de_before = de0;
        let mut stopped = None;
        let limit = crate::tune::get(crate::tune::PAR_STOP_AFTER).max(0) as u64;
        loop {
            let at = s.position();
            if at >= job.to {
                break;
            }
            super::render::take_worker_emitted();
            de_before = cp.de_packets;
            match cp.step(&mut s, Engine::Draw, &mut hooks) {
                Step::Ok => {}
                Step::Done => break,
                Step::Blocked => {
                    stopped = Some((at, 0));
                    break;
                }
            }
            if super::render::take_worker_stop() {
                // (What the packet emitted before the stop stays in this
                // batch: the CP records on after it -- after the packet,
                // or from its next draw in a multi-draw packet.)
                let emitted = super::render::take_worker_emitted();
                let multi = matches!((s.word(at) >> 8) & 0xFF, super::pm4::op::DRAW_INDIRECT_MULTI | super::pm4::op::DRAW_INDEX_INDIRECT_MULTI | super::pm4::op::DRAW_INDEX_INDIRECT_COUNT_MULTI);
                stopped = Some(match (emitted, multi) {
                    (0, _) => (at, 0),
                    (e, true) => (at, e),
                    (_, false) => {
                        if STOPS_AFTER_EMIT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                            crate::warn!("par: chunk stopped after its packet at {at:#x} emitted its command (sites so far: {:?})", super::render::WORKER_STOP_SITES.lock().as_ref());
                        }
                        (s.position(), 0)
                    }
                });
                break;
            }
            // (`tune par_stop_after`: the CP records on after the limit.)
            if limit != 0 && cp.stats.draws + cp.stats.dispatches - commands0 >= limit {
                stopped = Some((s.position(), 0));
                break;
            }
        }
        super::prepahead::worker_chunk(0, 0);
        super::render::set_chunk_tick(0);
        super::render::release_guards(0);
        let n = cp.stats.draws + cp.stats.dispatches - commands0;
        let de_packets = match stopped {
            Some((p, _)) if p == s.position() => cp.de_packets - de0,
            Some(_) => de_before - de0,
            None => cp.de_packets - de0,
        };
        let state = (job.last || stopped.is_some() || crate::tune::get(crate::tune::PAR_CHECK) != 0).then(|| Box::new(cp.snapshot()));
        {
            let mut g = SLOTS.lock();
            g[k].done = Some(Done { stopped, state, commands: n, de_packets, ns: t_job.elapsed().as_nanos() as u64 });
            RECORDED[k].store(true, Ordering::Release);
            CV_MAIN.notify_one();
            drop(g);
            let tl = super::timeline::mark();
            spin_for(&TURN[k]);
            let mut g = SLOTS.lock();
            while !g[k].turn {
                CV_WORKER[k].wait(&mut g);
            }
            super::timeline::end(super::timeline::track_of(2 + k as u8), tl, || "wait: chunk turn".into());
        }
        // (`tune par_eop`: the chunk's end-of-pipe writes go with its batch,
        // performed once it and everything before it completed -- a stopped
        // chunk's too: the CP records on after them.)
        let actions = cp.take_pending();
        super::render::worker_turn(true);
        super::render::submit_open_with(0, actions);
        super::render::worker_turn(false);
        let mut g = SLOTS.lock();
        g[k].submitted = true;
        g[k].turn = false;
        SUBMITTED[k].store(true, Ordering::Release);
        CV_MAIN.notify_one();
    }
}
