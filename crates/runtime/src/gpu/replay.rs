//! Frame replay (control `replay <iterations> [<tunable> <a> <b>]`): a
//! repeatable measurement of the GPU threads on one frame of the running
//! title -- the same commands every iteration, without the title's CPU work
//! and without the drift between in-run phases (clock, scene, outside load).
//! Adapted from another port's `gpu/replay.rs` (docs/PROVENANCE.md,
//! docs/REFERENCE-DS.md); its first form here (record and replay of whole
//! sessions, local branch `replay-wip`) stalled on the title's cross-queue
//! labels, which this one restores per frame instead.
//!
//! 1. After a graphics submission with a flip (a frame's end), the title's
//!    next graphics submission and compute doorbell wait (`hold`) until every
//!    queue is idle: the graphics CP's work submitted, the compute rings
//!    executed, every batch completed with its end-of-pipe actions
//!    performed, the prepare thread done.
//! 2. The command processors' states (the graphics CP's, the prepare
//!    thread's, each compute queue's) are saved and each compute ring's
//!    position noted; the title runs one frame: its graphics submissions are
//!    recorded (buffers and their contents at submission) up to the next one
//!    with a flip, and the submission after it waits until the queues are
//!    idle again. Every location a CP write of the frame targets (labels, CP
//!    data writes up to MAX_WRITE bytes) is kept with its contents before the
//!    frame's first write to it, and each compute ring's range executed in
//!    the frame with its contents.
//! 3. Each iteration writes those locations, command buffers and ring ranges
//!    back, restores the command processors' states, queues the frame's
//!    graphics submissions (without their flip) and rings each compute ring's
//!    range again, then waits until the queues are idle. A wait on a label no
//!    CP write of the frame targets passes at once (only the CPU writes it:
//!    as if it were done); one on a label the frame writes that still blocks
//!    after WAIT_LIMIT passes ("forced") and passes at once in later
//!    iterations. The title's end-of-pipe interrupts are skipped.
//! 4. The locations, buffers and rings get their contents of step 2's end
//!    back, the command processors their states, and the held submission
//!    proceeds.
//!
//! A compute ring replays its frame's packets as one range (the title rang
//! them in several): the same packets, batched as one range is. Each
//! iteration reports its wall time, the GPU threads' CPU by kind and its
//! commands; with `<tunable> <a> <b>` the tunable alternates per iteration
//! (a first) and the summary compares medians without each value's first
//! iteration (new pipelines compile there). Other memory the frame reads is
//! replayed as it is (the title does not run while it is held).

use parking_lot::{Condvar, Mutex};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Off,
    /// Waiting for a graphics submission with a flip.
    Armed,
    /// The title's next submission waits: the frame to record starts there.
    Start,
    /// The title's graphics submissions are recorded up to one with a flip.
    Recording,
    /// The title's next submission waits until the replay ends.
    End,
}

/// A recorded graphics submission: its draw and constant command buffers
/// and their contents at submission.
#[derive(Clone)]
struct Sub {
    dcb: Vec<(u64, u32)>,
    ccb: Vec<(u64, u32)>,
    copies: Vec<Vec<u8>>,
}

struct State {
    phase: Phase,
    /// Title submissions and doorbells waiting in `hold`.
    held: u32,
    frame: Vec<Sub>,
    /// The display buffer the frame flips to (port handle, buffer index).
    flip: Option<(i32, i32)>,
}

static ST: Mutex<State> = Mutex::new(State { phase: Phase::Off, held: 0, frame: Vec::new(), flip: None });
static CV: Condvar = Condvar::new();
/// A replay is armed or running (checked without the lock per submission).
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// CP writes are noted (step 2).
static RECORDING: AtomicBool = AtomicBool::new(false);
/// Iterations are running (step 3).
static REPLAYING: AtomicBool = AtomicBool::new(false);
/// Locations CP writes of the recorded frame target with their contents
/// before its first write to each, in the order first written.
static BEFORE: Mutex<(Vec<(u64, Vec<u8>)>, Option<HashSet<(u64, u64)>>)> = Mutex::new((Vec::new(), None));
/// CP writes of the recorded frame too large to restore (DMA copies).
static UNRESTORED: AtomicU64 = AtomicU64::new(0);
/// The 8-byte words the restored locations cover (iterations).
static RESTORED: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
/// Waits forced in an iteration: (packet address, what it waited for).
static FORCED: Mutex<Vec<(u64, String)>> = Mutex::new(Vec::new());
/// Labels only the CPU writes that waits passed on: (packet, label).
static CPU_PASSED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Since when a resumable (compute) queue's wait at a packet has blocked.
static BLOCKED: Mutex<Option<HashMap<(usize, u64), Instant>>> = Mutex::new(None);
static FORCED_N: AtomicU64 = AtomicU64::new(0);
static PASSED_N: AtomicU64 = AtomicU64::new(0);
static CPU_N: AtomicU64 = AtomicU64::new(0);
/// Saved command processor states: [frame start, frame end] for the graphics
/// CP and the prepare thread's (by `CpCtl`), and per compute queue.
pub static SAVED_GFX: Mutex<[Option<Box<super::cp::CpSnap>>; 2]> = Mutex::new([None, None]);
pub static SAVED_PREP: Mutex<[Option<Box<super::cp::CpSnap>>; 2]> = Mutex::new([None, None]);

/// Largest CP write restored per iteration.
const MAX_WRITE: u64 = 256;
/// How long the queues may take to go idle while the title is held.
const QUIET: Duration = Duration::from_secs(5);
/// How long a wait on a label the frame writes may block in an iteration
/// before it passes.
const WAIT_LIMIT: Duration = Duration::from_secs(2);

/// What the graphics CP's and the prepare thread's queues are asked to do
/// between submissions (a `Submission` / prepare job carrying it).
#[derive(Clone, Copy, Debug)]
pub enum CpCtl {
    /// Commit and submit the open work.
    Finish,
    /// Save the command processor's state into slot i.
    Save(usize),
    /// Restore it from slot i.
    Restore(usize),
}

/// Whether replay iterations are running: end-of-pipe interrupts are skipped.
pub fn replaying() -> bool {
    REPLAYING.load(Ordering::Relaxed)
}

/// The title's graphics submission and compute doorbell paths: wait while
/// the replay holds the title.
pub fn hold() {
    if !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let mut g = ST.lock();
    let phase = g.phase;
    if !matches!(phase, Phase::Start | Phase::End) {
        return;
    }
    g.held += 1;
    CV.notify_all();
    while g.phase == phase && !crate::shutting_down() {
        CV.wait_for(&mut g, Duration::from_millis(100));
    }
    g.held -= 1;
}

/// A title graphics submission being queued (under the queue's lock: in
/// queue order).
pub fn note_submitted(dcb: &[(u64, u32)], ccb: &[(u64, u32)], flip_to: Option<(i32, i32)>) {
    let flip = flip_to.is_some();
    if !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let mut g = ST.lock();
    match g.phase {
        Phase::Armed => {
            if flip {
                g.phase = Phase::Start;
                CV.notify_all();
            }
        }
        // (Submissions that passed the hold before it began belong to the frame.)
        Phase::Recording | Phase::End => {
            let copies = dcb.iter().chain(ccb.iter()).map(|&(a, n)| if a != 0 && n != 0 && crate::mem::is_guest(a, 4 * n as u64) { read(a, 4 * n as usize) } else { Vec::new() }).collect();
            g.frame.push(Sub { dcb: dcb.to_vec(), ccb: ccb.to_vec(), copies });
            if g.phase == Phase::Recording && flip {
                g.flip = flip_to;
                g.phase = Phase::End;
                CV.notify_all();
            }
        }
        _ => {}
    }
}

/// A CP write of `len` bytes at `a` (recorded or performed): while a frame
/// is recorded, the location's contents before the frame's first write.
pub fn note_cp_write(a: u64, len: u64) {
    if !RECORDING.load(Ordering::Relaxed) {
        return;
    }
    if len > MAX_WRITE {
        UNRESTORED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let mut g = BEFORE.lock();
    let (list, seen) = &mut *g;
    if !seen.get_or_insert_with(Default::default).insert((a, len)) || !crate::mem::is_guest(a, len) {
        return;
    }
    list.push((a, read(a, len as usize)));
}

/// A wait at packet `at` on `label` about to block in an iteration: passes
/// if it was forced before or no CP write of the frame targets the label.
pub fn pass_wait(at: u64, label: u64) -> bool {
    if !replaying() {
        return false;
    }
    if FORCED.lock().iter().any(|f| f.0 == at) {
        PASSED_N.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    if RESTORED.lock().as_ref().is_some_and(|r| r.contains(&(label & !7))) {
        return false;
    }
    CPU_N.fetch_add(1, Ordering::Relaxed);
    let mut g = CPU_PASSED.lock();
    if g.len() < 64 && !g.iter().any(|x| x.0 == at) {
        g.push((at, label));
    }
    true
}

/// A wait blocking in an iteration since `since`: passes after `WAIT_LIMIT`.
pub fn force_wait(at: u64, since: Instant, what: impl FnOnce() -> String) -> bool {
    if !replaying() || since.elapsed() < WAIT_LIMIT {
        return false;
    }
    FORCED_N.fetch_add(1, Ordering::Relaxed);
    let mut g = FORCED.lock();
    if !g.iter().any(|f| f.0 == at) {
        g.push((at, what()));
    }
    true
}

/// A resumable (compute) queue's wait at packet `at` not met in an
/// iteration: `pass_wait`, else `force_wait` from when it first blocked.
pub fn resumable_wait(queue: usize, at: u64, label: u64, what: impl FnOnce() -> String) -> bool {
    if !replaying() {
        return false;
    }
    if pass_wait(at, label) {
        return true;
    }
    let since = *BLOCKED.lock().get_or_insert_with(HashMap::new).entry((queue, at)).or_insert_with(Instant::now);
    force_wait(at, since, what)
}

fn read(a: u64, len: usize) -> Vec<u8> {
    // SAFETY: guest memory (checked by the callers).
    unsafe { std::slice::from_raw_parts(a as *const u8, len) }.to_vec()
}

/// Writes locations back, the earlier first-written last (their contents
/// stand where locations overlap): CPU writes to guest memory, found by the
/// write tracking as the title's are.
fn write_back(list: &[(u64, Vec<u8>)]) {
    for (a, b) in list.iter().rev() {
        if b.is_empty() || !crate::mem::is_guest(*a, b.len() as u64) {
            continue;
        }
        // SAFETY: guest memory; the title is held.
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), *a as *mut u8, b.len()) };
    }
}

/// The frame's command buffers' contents as (address, bytes): from the
/// copies, or as they are now.
fn buffers(frame: &[Sub], now: bool) -> Vec<(u64, Vec<u8>)> {
    let mut v = Vec::new();
    for s in frame {
        for (&(a, n), c) in s.dcb.iter().chain(s.ccb.iter()).zip(&s.copies) {
            if !c.is_empty() {
                v.push((a, if now { read(a, 4 * n as usize) } else { c.clone() }));
            }
        }
    }
    v
}

/// The dwords of the command buffers that differ from their copies (a few).
fn buffer_changes(rec: &[(u64, Vec<u8>)], now: &[(u64, Vec<u8>)]) -> (usize, Vec<String>) {
    let (mut n, mut first) = (0, Vec::new());
    for ((a, r), (_, c)) in rec.iter().zip(now) {
        for (k, (x, y)) in r.chunks_exact(4).zip(c.chunks_exact(4)).enumerate() {
            if x != y {
                n += 1;
                if first.len() < 8 {
                    let (x, y) = (u32::from_le_bytes(x.try_into().unwrap()), u32::from_le_bytes(y.try_into().unwrap()));
                    first.push(format!("{:#x} {x:#x}->{y:#x}", a + 4 * k as u64));
                }
            }
        }
    }
    (n, first)
}

fn set_phase(p: Phase) {
    ST.lock().phase = p;
    CV.notify_all();
}

/// Waits until `phase` holds a title submission.
fn wait_held(phase: Phase, limit: Duration) -> bool {
    let t0 = Instant::now();
    let mut g = ST.lock();
    while !(g.phase == phase && g.held > 0) {
        if t0.elapsed() > limit || crate::shutting_down() {
            return false;
        }
        CV.wait_for(&mut g, Duration::from_millis(50));
    }
    true
}

/// Every queue completes its work, GPU work and end-of-pipe actions
/// included, and the prepare thread its jobs.
fn quiesce(limit: Duration) -> bool {
    super::gfx_ctl(CpCtl::Finish);
    let t0 = Instant::now();
    loop {
        if super::gfx_idle() && super::compute_queues_idle() && super::prepahead::idle() && super::render::completed_seq() >= super::render::submitted_seq() {
            // (Settled: a second look after a moment - a compute range that
            // a label just released may start.)
            std::thread::sleep(Duration::from_millis(2));
            if super::gfx_idle() && super::compute_queues_idle() && super::prepahead::idle() && super::render::completed_seq() >= super::render::submitted_seq() {
                return true;
            }
        }
        if t0.elapsed() > limit || crate::shutting_down() {
            return false;
        }
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// Saves (`save`) or restores the command processors' states in slot i:
/// the graphics CP's and the prepare thread's through their queues (in
/// order with their work), the compute queues' directly (idle).
fn states(i: usize, save: bool) {
    let c = if save { CpCtl::Save(i) } else { CpCtl::Restore(i) };
    super::gfx_ctl(c);
    super::prepahead::ctl(c);
    super::compute_states(i, save);
}

#[derive(Clone, Copy)]
struct Sample {
    at: Instant,
    cpu: [u64; KINDS.len()],
    draws: u64,
    dispatches: u64,
    batches: u64,
    forced: u64,
    passed: u64,
    cpu_passed: u64,
}

/// GPU threads by kind (name prefixes; the last: all GPU threads).
const KINDS: [&str; 8] = ["GPU-gfx", "GPU-acb", "GPU-cservice", "GPU-prep", "GPU-record", "GPU-copy", "GPU-complete", "GPU-"];

fn sample() -> Sample {
    let cpu = crate::thread::host_cpu_by_prefix(&KINDS);
    let (draws, dispatches) = super::render::command_counts();
    Sample {
        at: Instant::now(),
        cpu: std::array::from_fn(|k| cpu[k]),
        draws,
        dispatches,
        batches: super::render::submitted_seq(),
        forced: FORCED_N.load(Ordering::Relaxed),
        passed: PASSED_N.load(Ordering::Relaxed),
        cpu_passed: CPU_N.load(Ordering::Relaxed),
    }
}

/// One iteration's measurements.
struct Run {
    value: Option<i64>,
    wall_ms: f64,
    /// Thread CPU ms by kind (`KINDS`).
    cpu: [f64; KINDS.len()],
    commands: u64,
}

impl Run {
    /// All GPU threads' CPU per command (polling threads included).
    fn us_per_command(&self) -> f64 {
        self.cpu[KINDS.len() - 1] * 1000.0 / self.commands.max(1) as f64
    }
    /// The graphics thread's CPU per command (the frame's critical path).
    fn gfx_us_per_command(&self) -> f64 {
        self.cpu[0] * 1000.0 / self.commands.max(1) as f64
    }
}

/// Arms a replay of `iterations` iterations (see the module documentation).
pub fn start(iterations: u32, ab: Option<(String, i64, i64)>, cmp: bool, tl: bool) -> Result<(), String> {
    if let Some((name, _, _)) = &ab {
        if crate::tune::value(name).is_none() {
            return Err(format!("unknown tunable '{name}'"));
        }
    }
    {
        let mut g = ST.lock();
        if g.phase != Phase::Off || ACTIVE.load(Ordering::SeqCst) {
            return Err("a replay is in progress".into());
        }
        g.phase = Phase::Armed;
        g.frame.clear();
        g.flip = None;
    }
    ACTIVE.store(true, Ordering::SeqCst);
    let r = crate::thread::spawn_host(
        "gpu-replay",
        1 << 20,
        Box::new(move || {
            crate::log::set_thread_name("gpu-replay");
            super::cp::PAR_RUN_LOGGED.store(0, Ordering::Relaxed);
            drive(iterations.max(1), ab, cmp, tl);
            RECORDING.store(false, Ordering::SeqCst);
            REPLAYING.store(false, Ordering::SeqCst);
            set_phase(Phase::Off);
            ACTIVE.store(false, Ordering::SeqCst);
        }),
    );
    if let Err(e) = r {
        set_phase(Phase::Off);
        ACTIVE.store(false, Ordering::SeqCst);
        return Err(format!("no replay thread: {e}"));
    }
    Ok(())
}

/// Steps 1 and 2: a frame recorded between two idle points, with each compute
/// ring's range [from, to) (dwords; `from == to`: none); None if none.
fn record() -> Option<Vec<(usize, u32, u32)>> {
    for attempt in 1..=3 {
        if !wait_held(Phase::Start, Duration::from_secs(30)) {
            crate::warn!("replay: no flip followed by a submission within 30 s: stopped");
            return None;
        }
        if !quiesce(QUIET) {
            crate::warn!("replay: attempt {attempt}: the queues did not go idle within {} s while the title was held; trying the next frame", QUIET.as_secs());
            set_phase(Phase::Armed);
            continue;
        }
        states(0, true);
        let from = super::compute_positions();
        {
            let mut g = BEFORE.lock();
            g.0.clear();
            g.1 = None;
        }
        UNRESTORED.store(0, Ordering::Relaxed);
        ST.lock().frame.clear();
        RECORDING.store(true, Ordering::SeqCst);
        set_phase(Phase::Recording);
        if !wait_held(Phase::End, Duration::from_secs(30)) {
            RECORDING.store(false, Ordering::SeqCst);
            crate::warn!("replay: the recorded frame did not end with a flip within 30 s: stopped");
            return None;
        }
        let quiet = quiesce(QUIET);
        RECORDING.store(false, Ordering::SeqCst);
        if quiet {
            let to = super::compute_positions();
            let ranges = from.iter().filter_map(|&(vq, f)| to.iter().find(|t| t.0 == vq).map(|t| (vq, f, t.1))).collect();
            return Some(ranges);
        }
        crate::warn!("replay: attempt {attempt}: the recorded frame did not complete within {} s while the title was held; trying the next frame", QUIET.as_secs());
        set_phase(Phase::Armed);
    }
    crate::warn!("replay: no frame recorded in 3 attempts: stopped");
    None
}

/// The displayed image of the recorded frame's flip, as the GPU left it.
fn capture(target: Option<(u64, u32, u32)>) -> Option<(u32, u32, Vec<u8>)> {
    let (addr, w, h) = target?;
    super::render::RENDERER.lock().as_mut().and_then(|r| r.capture(addr, w, h)).map(|px| (w, h, px))
}

/// Pixels of two captures of one size that differ by more than 2 in a
/// channel, and the largest difference.
fn image_diff(a: &[u8], b: &[u8]) -> (u64, u8) {
    let (mut n, mut m) = (0u64, 0u8);
    for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let d = x.iter().zip(y).map(|(p, q)| p.abs_diff(*q)).max().unwrap_or(0);
        if d > 2 {
            n += 1;
        }
        m = m.max(d);
    }
    (n, m)
}

fn drive(iterations: u32, ab: Option<(String, i64, i64)>, cmp: bool, tl: bool) {
    crate::info!("replay: armed for {iterations} iteration(s){}", ab.as_ref().map(|(n, a, b)| format!(", {n} alternating {a} / {b}")).unwrap_or_default());
    let Some(ranges) = record() else { return };
    let (frame, flip) = {
        let g = ST.lock();
        (g.frame.clone(), g.flip)
    };
    let target = if cmp { flip.and_then(|(h, i)| crate::hle::libs::videoout::buffer_of(h, i)) } else { None };
    if cmp && target.is_none() {
        crate::warn!("replay: no display buffer for the frame's flip {flip:?}: no image comparison");
    }
    let mut prev_ops: Vec<(u8, bool, String)> = Vec::new();
    let _ = std::mem::take(&mut *super::render::OPLOG.lock());
    // (The last two iterations' images, newest last.)
    let mut images: std::collections::VecDeque<(Option<i64>, Vec<u8>)> = std::collections::VecDeque::new();
    let before = std::mem::take(&mut BEFORE.lock().0);
    let end: Vec<(u64, Vec<u8>)> = before.iter().map(|(a, b)| (*a, read(*a, b.len()))).collect();
    let bufs_rec = buffers(&frame, false);
    let bufs_end = buffers(&frame, true);
    let (changed, first) = buffer_changes(&bufs_rec, &bufs_end);
    if changed > 0 {
        crate::info!("replay: {changed} dwords of the frame's command buffers changed after their submission (restored for each iteration): {}", first.join(", "));
    }
    // The compute rings' frame ranges as they are now (the title is held:
    // nothing rung since), restored before each iteration.
    let rings: Vec<(u64, Vec<u8>)> = ranges.iter().flat_map(|&(vq, f, t)| super::ring_pieces(vq, f, t)).filter(|&(a, n)| crate::mem::is_guest(a, n)).map(|(a, n)| (a, read(a, n as usize))).collect();
    states(1, true);
    let ring_dw: u64 = ranges.iter().map(|&(vq, f, t)| super::ring_span(vq, f, t) as u64).sum();
    crate::info!(
        "replay: frame recorded at flip {}: {} graphics submissions ({} KiB of command buffers), compute rings {} ({} KiB: {}); {} locations restored per iteration, {} larger CP writes not",
        super::FRAMES.load(Ordering::Relaxed),
        frame.len(),
        bufs_rec.iter().map(|b| b.1.len()).sum::<usize>() >> 10,
        ranges.iter().filter(|r| r.1 != r.2).count(),
        ring_dw * 4 >> 10,
        ranges.iter().filter(|r| r.1 != r.2).map(|&(vq, f, t)| format!("vq {vq} [{f:#x}, {t:#x})")).collect::<Vec<_>>().join(", "),
        before.len(),
        UNRESTORED.load(Ordering::Relaxed)
    );
    let orig = ab.as_ref().and_then(|(n, _, _)| crate::tune::value(n));
    FORCED.lock().clear();
    CPU_PASSED.lock().clear();
    *RESTORED.lock() = Some(before.iter().flat_map(|(a, b)| (*a & !7..*a + b.len() as u64).step_by(8)).collect());
    let mut runs: Vec<Run> = Vec::new();
    // (The census counts the iterations' runs from here.)
    let _ = (super::cp::census_report(0), super::cp::census_report(1), super::cp::census_report(2), super::cp::census_report(3), super::cp::census_report(4));
    let _ = super::render::lock_sites_report();
    REPLAYING.store(true, Ordering::SeqCst);
    // (`tl`: a timeline of the iterations, each a frame between flips at
    // their starts and the last one's end.)
    if tl {
        if let Err(e) = super::timeline::start(iterations + 1) {
            crate::warn!("replay: no timeline: {e}");
        }
    }
    for i in 0..iterations {
        let value = ab.as_ref().map(|(name, a, b)| {
            let v = if i % 2 == 0 { *a } else { *b };
            let _ = crate::tune::set(name, &v.to_string());
            v
        });
        *BLOCKED.lock() = None;
        write_back(&bufs_rec);
        write_back(&rings);
        write_back(&before);
        states(0, false);
        super::timeline::flipped(i as u64);
        let s0 = sample();
        for s in &frame {
            super::submit_replayed(&s.dcb, &s.ccb);
        }
        for &(vq, f, t) in &ranges {
            if f != t {
                super::ring_again(vq, f, t);
            }
        }
        let done = quiesce(Duration::from_secs(60));
        let s1 = sample();
        if !done {
            crate::warn!("replay: iteration {} did not complete within 60 s: stopped", i + 1);
            // (Waits still pass after WAIT_LIMIT while the queues drain.)
            quiesce(Duration::from_secs(60));
            break;
        }
        let mut cpu = [0.0; KINDS.len()];
        let ms_per_tick = 1e3 / crate::hle::kernel::time::tsc_hz_or(2_592_000_000) as f64;
        for (k, c) in cpu.iter_mut().enumerate() {
            *c = s1.cpu[k].saturating_sub(s0.cpu[k]) as f64 * ms_per_tick;
        }
        let (draws, dispatches) = (s1.draws - s0.draws, s1.dispatches - s0.dispatches);
        let r = Run { value, wall_ms: (s1.at - s0.at).as_secs_f64() * 1000.0, cpu, commands: draws + dispatches };
        let kinds: Vec<String> = KINDS.iter().zip(&r.cpu).map(|(k, c)| format!("{} {c:.1}", if *k == "GPU-" { "all" } else { k.trim_start_matches("GPU-") })).collect();
        crate::info!(
            "replay {}/{iterations}{}: {:.1} ms; GPU threads' CPU ms {} (per command: the graphics thread {:.2} us, all {:.2}); {draws} draws, {dispatches} dispatches, {} batches; waits passed on CPU-written labels {}, forced {}, passed as forced before {}",
            i + 1,
            value.map(|v| format!(" ({}={v})", ab.as_ref().unwrap().0)).unwrap_or_default(),
            r.wall_ms,
            kinds.join(", "),
            r.gfx_us_per_command(),
            r.us_per_command(),
            s1.batches - s0.batches,
            s1.cpu_passed - s0.cpu_passed,
            s1.forced - s0.forced,
            s1.passed - s0.passed
        );
        runs.push(r);
        // (`tune par_oplog`: this iteration's image operations against the
        // previous iteration's, as multisets, and those of parallel runs.)
        if crate::tune::get(crate::tune::PAR_OPLOG) != 0 {
            let ops = std::mem::take(&mut *super::render::OPLOG.lock());
            let count = |v: &[(u8, bool, String)]| {
                let mut m: std::collections::BTreeMap<String, i64> = std::collections::BTreeMap::new();
                for (_, _, s) in v {
                    *m.entry(s.clone()).or_default() += 1;
                }
                m
            };
            let (now, before) = (count(&ops), count(&prev_ops));
            let mut diff: Vec<String> = Vec::new();
            let mut ndiff = 0;
            for k in now.keys().chain(before.keys()).collect::<std::collections::BTreeSet<_>>() {
                let d = now.get(k).copied().unwrap_or(0) - before.get(k).copied().unwrap_or(0);
                if d != 0 {
                    ndiff += 1;
                    if diff.len() < 48 {
                        diff.push(format!("{d:+} {k}"));
                    }
                }
            }
            if ndiff > diff.len() {
                diff.push(format!("... {} more", ndiff - diff.len()));
            }
            let par: Vec<String> = ops.iter().filter(|o| o.1).take(24).map(|(i, _, s)| format!("[{i}] {s}")).collect();
            crate::info!("replay {}/{iterations}: {} image operations; against the iteration before: {}; in parallel runs ({}): {}", i + 1, ops.len(), if diff.is_empty() { "same".to_string() } else { diff.join(", ") }, ops.iter().filter(|o| o.1).count(), par.join(", "));
            prev_ops = ops;
        }
        // (`cmp`: the displayed image against the two iterations before --
        // the one before ran with the other value, the one before that with
        // this one: temporal effects alone make that second difference.)
        if let Some((w, h, px)) = target.and_then(|t| capture(Some(t))) {
            let d1 = images.back().map(|(_, b)| image_diff(&px, b));
            let d2 = (images.len() == 2).then(|| image_diff(&px, &images[0].1));
            crate::info!(
                "replay {}/{iterations}: image {w}x{h}: against the iteration before {}, two before {}",
                i + 1,
                d1.map_or("-".to_string(), |(n, m)| format!("{n} pixels differ (max {m})")),
                d2.map_or("-".to_string(), |(n, m)| format!("{n} pixels differ (max {m})"))
            );
            // (The last of each value, and any differing from the iteration
            // before by more than 50,000 pixels: the first 4.)
            static BIG: AtomicU64 = AtomicU64::new(0);
            let big = d1.is_some_and(|(n, _)| n > 50_000) && BIG.fetch_add(1, Ordering::Relaxed) < 4;
            if i + 2 >= iterations || big {
                if let Some(dir) = crate::run_dir() {
                    let name = match value {
                        Some(v) if big => format!("replay_{}_{v}_it{}.png", ab.as_ref().unwrap().0, i + 1),
                        Some(v) => format!("replay_{}_{v}.png", ab.as_ref().unwrap().0),
                        None => format!("replay_{}.png", i + 1),
                    };
                    let _ = std::fs::write(dir.join(name), super::texdump::png(w, h, &px));
                }
            }
            images.push_back((value, px));
            if images.len() > 2 {
                images.pop_front();
            }
        }
    }
    super::timeline::finish(runs.len() as u64);
    REPLAYING.store(false, Ordering::SeqCst);
    crate::info!("replay: {} ({} iterations)", super::cp::census_report(0), runs.len());
    crate::info!("replay: {} ({} iterations)", super::cp::census_report(1), runs.len());
    crate::info!("replay: {} ({} iterations)", super::cp::census_report(2), runs.len());
    crate::info!("replay: {} ({} iterations)", super::cp::census_report(3), runs.len());
    crate::info!("replay: {} ({} iterations)", super::cp::census_report(4), runs.len());
    if super::render::perf_on() {
        crate::info!("replay: {}", super::render::lock_sites_report());
    }
    let ps: Vec<u64> = super::cp::PAR_STATS.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    if ps[0] != 0 {
        crate::info!(
            "replay: parallel runs {} ({} chunks to workers, {} stopped -- {} after emitting their command --, {} commands recorded by workers; waits for unsubmitted batches passed {}; chunks started from an inexact state {}; stopped at a fast clear {}, at a reload {})",
            ps[0],
            ps[1],
            ps[2],
            super::par::STOPS_AFTER_EMIT.swap(0, Ordering::Relaxed),
            ps[3],
            super::render::PAR_UNSUBMITTED_WAITS.swap(0, Ordering::Relaxed),
            super::cp::PAR_START_MISMATCH.swap(0, Ordering::Relaxed),
            super::render::META_WORKER_STOPS.load(Ordering::Relaxed) & 0xFFFF_FFFF,
            super::render::META_WORKER_STOPS.swap(0, Ordering::Relaxed) >> 32
        );
        let mw: [u64; 2] = std::array::from_fn(|i| super::par::MAIN_WAIT[i].swap(0, Ordering::Relaxed));
        crate::info!("replay: the graphics CP waited for the workers' chunks {:.1} ms over {} runs; its chunk's weight {:.3}", mw[0] as f64 / 1e6, mw[1], super::par::main_weight());
        let sites: Vec<String> = super::render::WORKER_STOP_SITES.lock().take().unwrap_or_default().into_iter().map(|(l, n)| format!("render.rs:{l} {n}")).collect();
        crate::info!("replay: worker chunks stopped by: {}", sites.join(", "));
    }
    // The title's view as at the hold.
    write_back(&bufs_end);
    write_back(&rings);
    write_back(&end);
    states(1, false);
    super::ring_positions_restore(&ranges);
    quiesce(QUIET);
    if let (Some((name, _, _)), Some(v)) = (&ab, orig) {
        let _ = crate::tune::set(name, &v.to_string());
    }
    for (at, what) in FORCED.lock().iter() {
        crate::info!("replay: forced wait at packet {at:#x}: {what}");
    }
    let cpu: Vec<String> = CPU_PASSED.lock().iter().map(|(at, l)| format!("{l:#x} (packet {at:#x})")).collect();
    if !cpu.is_empty() {
        crate::info!("replay: waits passed on labels no CP write of the frame targets: {}", cpu.join(", "));
    }
    *RESTORED.lock() = None;
    *BLOCKED.lock() = None;
    summary(&runs, ab.as_ref().map(|x| x.0.as_str()));
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// Medians per value, without each value's first iteration when it has more.
fn summary(runs: &[Run], name: Option<&str>) {
    let mut values: Vec<Option<i64>> = Vec::new();
    for r in runs {
        if !values.contains(&r.value) {
            values.push(r.value);
        }
    }
    let mut medians: Vec<(Option<i64>, f64, f64, f64)> = Vec::new();
    for v in &values {
        let all: Vec<&Run> = runs.iter().filter(|r| r.value == *v).collect();
        let used: Vec<&Run> = if all.len() > 1 { all[1..].to_vec() } else { all.clone() };
        let wall = median(used.iter().map(|r| r.wall_ms).collect());
        let cpu: Vec<String> = KINDS.iter().enumerate().map(|(k, kind)| format!("{} {:.1}", if *kind == "GPU-" { "all" } else { kind.trim_start_matches("GPU-") }, median(used.iter().map(|r| r.cpu[k]).collect()))).collect();
        let us = median(used.iter().map(|r| r.us_per_command()).collect());
        let gus = median(used.iter().map(|r| r.gfx_us_per_command()).collect());
        let gfx = median(used.iter().map(|r| r.cpu[0]).collect());
        let label = match (name, v) {
            (Some(n), Some(x)) => format!("{n}={x}"),
            _ => "frame".to_string(),
        };
        crate::info!(
            "replay summary {label}: median of {} iteration(s): {wall:.1} ms (min {:.1}, max {:.1}); GPU threads' CPU ms {}; per command: the graphics thread {gus:.2} us, all {us:.2}",
            used.len(),
            used.iter().map(|r| r.wall_ms).fold(f64::MAX, f64::min),
            used.iter().map(|r| r.wall_ms).fold(0.0, f64::max),
            cpu.join(", ")
        );
        medians.push((*v, wall, us, gfx));
    }
    if let (Some(n), [a, b]) = (name, medians.as_slice()) {
        crate::info!(
            "replay summary {n}: {}/{}: wall {:.3}, the graphics thread's CPU {:.3}, CPU per command {:.3}",
            b.0.unwrap_or(0),
            a.0.unwrap_or(0),
            b.1 / a.1.max(1e-9),
            b.3 / a.3.max(1e-9),
            b.2 / a.2.max(1e-9)
        );
    }
}
