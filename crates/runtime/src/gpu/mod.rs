//! GPU emulation front end: submission queues, compute rings and events.

pub mod copier;
pub mod cp;
pub mod cpuwatch;
pub mod csahead;
pub mod desc;
pub mod lod_stats;
pub mod lazywb;
pub mod life;
pub mod manifest;
pub mod par;
pub mod timeline;
pub mod pcompile;
pub mod pm4;
pub mod prepahead;
pub mod rec;
pub mod reclaim;
pub mod render;
pub mod replay;
pub mod resources;
pub mod suballoc;
pub mod shaders;
pub mod spvpack;
pub mod sparsecheck;
pub mod sparsepool;
pub mod tcache;
pub mod acache;
pub mod texdump;
pub mod texpool;
pub mod tiling;
pub mod upscale;
pub mod shader_dump;
pub mod vk;
pub mod wbprobe;
pub mod wblost;
pub mod writes;

use cp::{CommandProcessor, Engine, Hooks, Stream};
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

pub struct FlipRequest {
    pub handle: i32,
    pub index: i32,
    pub mode: u32,
    pub arg: i64,
}

pub struct Submission {
    pub dcb: Vec<(u64, u32)>,
    pub ccb: Vec<(u64, u32)>,
    pub flip: Option<FlipRequest>,
    /// Command words fetched at submission (see `cp::capture`).
    pub captured: std::sync::Arc<cp::Captured>,
    /// When the title submitted it (frame pacing attribution).
    pub submitted: std::time::Instant,
    /// The prepare thread's job for it (`prepahead::submit`, given at
    /// submission): its number and the decoded stream.
    pub prep: Option<(u64, Option<std::sync::Arc<prepahead::Decoded>>)>,
    /// The submission clock's tick at submission (`SUBMIT_CLOCK`).
    pub clock: u64,
    /// No title work: a frame replay's request to the graphics CP (`replay`).
    pub ctl: Option<replay::CpCtl>,
    /// The title's projection jitter when it submitted (`upscale::capture`).
    pub jitter: u64,
}

fn pm4_check() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SOTC_PM4_CHECK").is_some())
}

fn read_dwords(addr: u64, n: u32) -> Vec<u32> {
    (0..n as u64).map(|i| unsafe { std::ptr::read_volatile((addr + 4 * i) as *const u32) }).collect()
}

struct GfxQueue {
    pending: Mutex<VecDeque<Submission>>,
    cv: Condvar,
    /// Signalled whenever a submission has been processed (back-pressure).
    done: Condvar,
}

pub struct ComputeRing {
    pub base: u64,
    pub size_dw: u32,
    pub read_ptr_addr: u64,
    pub read_dw: u32,
    pub pending_to: Option<u32>,
    /// The submission clock's tick at the doorbell that set `pending_to`.
    pub pending_clock: u64,
    /// The newest doorbell's position and the dwords rung in all
    /// (`csahead::run`; `pending_to` is taken when its range starts), and
    /// the dwords the queue's CP has executed in all.
    pub rung_to: u32,
    pub rung: u64,
    pub done: u64,
}

struct ComputeQueue {
    ring: Mutex<ComputeRing>,
    cv: Condvar,
    /// The queue's command processor and the rung range under way: run by
    /// the queue's thread or, while it waits, by the graphics CP
    /// (`run_compute_inline`).
    exec: Mutex<QueueExec>,
    /// Its dispatches prepared ahead by its thread (`tune cs_prep_ahead`).
    ahead: csahead::Ahead,
}

/// A compute queue's command processor (resumable: `nonblocking`) and the
/// range of its ring being executed.
struct QueueExec {
    cp: CommandProcessor,
    hooks: render::VkHooks,
    run: Option<RangeRun>,
}

/// A rung range [from, to) of a compute ring, wrapping at its end: the piece
/// `s` executes starts at `pos`.
struct RangeRun {
    base: u64,
    size: u32,
    from: u32,
    to: u32,
    rptr: u64,
    pos: u32,
    s: Stream,
}

enum Progress {
    /// Nothing rung.
    Idle,
    /// A memory wait not met yet (the stream stays on it).
    Blocked,
    /// Stopped by the caller between packets.
    Paused,
    /// A range executed, committed and submitted, its read pointer written.
    Done,
}

/// Goes on with compute queue `vq`: starts the next rung range when none is
/// under way and executes it until a memory wait is not met (Blocked),
/// `stop` asks (checked every `every` packets: Paused), or the range is done
/// (Done).
fn advance(cq: &ComputeQueue, vq: usize, ex: &mut QueueExec, stop: &mut dyn FnMut() -> bool, every: u32) -> Progress {
    if ex.run.is_none() {
        let (base, size, from, to, rptr, clock) = {
            let mut r = cq.ring.lock();
            let Some(p) = r.pending_to.take() else {
                set_qphase(vq, phase::IDLE, 0);
                return Progress::Idle;
            };
            (r.base, r.size_dw, r.read_dw, p & (r.size_dw - 1), r.read_ptr_addr, r.pending_clock)
        };
        // The title may have written guest memory before ringing: textures
        // and cached buffers this queue's work reads are validated again.
        // (Load-bearing for the graphics queue too: without these epochs its
        // draws read stale texture descriptors within seconds -- 6-150 GB
        // image allocations, the game frozen; run 20261030-041630.)
        render::with_queue(vq, |r| r.new_epoch(render::EpochKind::Compute, clock));
        render::note_queue_epoch(vq);
        let s = if from == to { Stream::empty() } else { Stream::new(base + from as u64 * 4, if to > from { to } else { size } - from) };
        ex.run = Some(RangeRun { base, size, from, to, rptr, pos: from, s });
    }
    let QueueExec { cp, hooks, run } = ex;
    let r = run.as_mut().unwrap();
    let mut n = 0u32;
    while r.pos != r.to {
        let tl = timeline::mark();
        let step = cp.step(&mut r.s, Engine::Compute, hooks);
        timeline::end_long("packet", tl, 1000, || format!("compute queue {vq}: {}", last_phase()));
        match step {
            cp::Step::Ok => {
                n += 1;
                if n % every.max(1) == 0 && stop() {
                    return Progress::Paused;
                }
            }
            cp::Step::Blocked => return Progress::Blocked,
            cp::Step::Done => {
                // (Wrapping: the rest from the ring's start.)
                r.pos = if r.to > r.pos { r.to } else { 0 };
                if r.pos != r.to {
                    r.s = Stream::new(r.base + r.pos as u64 * 4, r.to - r.pos);
                }
            }
        }
    }
    set_qphase(vq, phase::SUBMIT_WAIT, r.to as u64);
    cp.commit(hooks);
    render::with_queue(vq, |rd| rd.submit_batch(Vec::new()));
    if std::env::var_os("SOTC_COMPUTE_LOG").is_some() {
        let mut words = Vec::new();
        let mut p = r.from;
        while p != r.to && words.len() < 64 {
            words.push(format!("{:08x}", unsafe { std::ptr::read_volatile((r.base + p as u64 * 4) as *const u32) }));
            p = (p + 1) % r.size;
        }
        crate::info!("compute vq {vq}: executed [{:#x}, {:#x}) packets {}: {}", r.from, r.to, cp.stats.packets, words.join(" "));
    }
    {
        let mut ring = cq.ring.lock();
        ring.read_dw = r.to;
        ring.done += (r.to.wrapping_sub(r.from) & (r.size - 1)) as u64;
    }
    if r.rptr != 0 {
        unsafe { std::ptr::write_volatile(r.rptr as *mut u32, r.to) };
    }
    *run = None;
    Progress::Done
}

/// The graphics CP goes on with each compute queue no other thread is
/// running (`tune cs_on_gfx`), until the queue blocks, has nothing rung or
/// `stop` (checked every 16 packets) says so: between its own packets
/// (`service_compute`) and in its memory waits, where `stop` is the wait
/// being met. The work a graphics wait is for is often a compute queue's,
/// which its thread would record only after waking and taking the renderer
/// lock (in the Trico battle ~3 ms per wait for ~1.2 ms of work). True when
/// a queue went on.
pub fn run_compute_inline(stop: &mut dyn FnMut() -> bool) -> bool {
    GFX_SERVICE_TSC.store(unsafe { core::arch::x86_64::_rdtsc() }, Ordering::Relaxed);
    let mut any = false;
    let mut again = false;
    // (`timeline`: the compute queues' packets this thread executes, a span
    // when it executed any.)
    let tl = timeline::mark();
    let mut ran: u64 = 0;
    // (Lowest queue first: queue 13 hands the graphics CP its work back.)
    for vq in 0..CQ_MAX.load(Ordering::Acquire) {
        let p = CQ_PTRS[vq].load(Ordering::Acquire);
        if p.is_null() {
            continue;
        }
        // SAFETY: mapped queues are leaked (`map_compute_queue`).
        let cq: &'static ComputeQueue = unsafe { &*p };
        let Some(mut ex) = cq.exec.try_lock() else { continue };
        let before = ex.cp.stats.packets;
        let p = advance(cq, vq, &mut ex, stop, 16);
        again |= matches!(p, Progress::Paused);
        any |= ex.cp.stats.packets != before || matches!(p, Progress::Done);
        ran += ex.cp.stats.packets - before;
        if any && stop() {
            // (The queues after it: at the next look.)
            again = true;
            break;
        }
    }
    // (Work left: looked at again at the graphics CP's next packet.)
    SERVICE_AGAIN.set(again);
    if ran > 0 {
        timeline::end(timeline::cp_track(0), tl, || format!("inline: compute queues, {ran} packets"));
    }
    if any && render::perf_on() {
        INLINE_RUNS.fetch_add(1, Ordering::Relaxed);
    }
    any
}

/// The compute stage compute queue `vq`'s thread prepared ahead for its
/// dispatch at `pos` with these registers (`csahead::take`; `tune
/// cs_prep_ahead` 1).
pub fn take_cs_ahead(vq: usize, regs: &cp::Regs, pos: u64) -> Option<Result<shaders::Prepared, String>> {
    let mode = crate::tune::get(crate::tune::CS_PREP_AHEAD);
    if mode != 1 && mode != 3 {
        return None;
    }
    let p = CQ_PTRS.get(vq)?.load(Ordering::Acquire);
    if p.is_null() {
        return None;
    }
    // SAFETY: mapped queues are leaked (`map_compute_queue`).
    let cq: &'static ComputeQueue = unsafe { &*p };
    let taken = csahead::take(&cq.ahead, regs, pos, || cq.ring.lock().rung)?;
    if mode == 3 {
        // (Checked against a preparation now, which is used.)
        let now = shaders::prepare(&shaders::StageRegs { stage: gcn::translate::Stage::Compute, regs });
        csahead::check(&taken, &now);
        return Some(now);
    }
    Some(taken)
}

/// SOTC_PERF: `run_compute_inline` calls that went on with a compute queue.
pub static INLINE_RUNS: AtomicU64 = AtomicU64::new(0);

/// `tune spec_probe` (SOTC_PERF): the graphics CP's waits that blocked, by
/// the compute queues' answer (`csahead::Promise::why`: complete, no queued
/// write, a wait ahead without producer, a dispatch unprepared) -- counts
/// [0..4] and wait time ns [4..8]; of the complete ones dispatches [8],
/// written ranges [9], their bytes when bounded (64 MiB or less) [10],
/// unbounded ones [11], images written [12], written ranges not 16-byte
/// aligned [13] (a VRAM mirror binding needs that).
pub static SPEC_STATS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

/// What recording past a graphics wait for label `addr` (`func`,
/// `reference`, `mask` as WAIT_REG_MEM's) would take (`tune spec_probe`):
/// `csahead::promise` over the mapped compute queues; counted in
/// `SPEC_STATS`, the first complete ones and the first of each other answer
/// logged. Returns the answer (`Promise::why`).
pub fn spec_probe(addr: u64, func: u32, reference: u32, mask: u32) -> u8 {
    let n = CQ_MAX.load(Ordering::Acquire);
    let queues: Vec<(usize, &'static csahead::Ahead)> = (0..n)
        .filter_map(|vq| {
            let p = CQ_PTRS[vq].load(Ordering::Acquire);
            // SAFETY: mapped queues are leaked (`map_compute_queue`).
            (!p.is_null()).then(|| (vq, unsafe { &(*p).ahead }))
        })
        .collect();
    let met = |a: u64, f: u32, r: u32, m: u32| {
        (crate::mem::is_guest(a, 4) && csahead::holds(f, r, m, unsafe { std::ptr::read_volatile(a as *const u32) })) || render::pending_label_value(a).is_some_and(|v| csahead::holds(f, r, m, v))
    };
    let p = csahead::promise(&queues, (addr, func, reference, mask), &met);
    let why = p.why.min(3);
    SPEC_STATS[why as usize].fetch_add(1, Ordering::Relaxed);
    if why == 0 {
        SPEC_STATS[8].fetch_add(p.dispatches as u64, Ordering::Relaxed);
        SPEC_STATS[9].fetch_add(p.writes.len() as u64, Ordering::Relaxed);
        let (bounded, unbounded): (Vec<_>, Vec<_>) = p.writes.iter().partition(|(lo, hi)| hi - lo <= 64 << 20);
        SPEC_STATS[10].fetch_add(bounded.iter().map(|(lo, hi)| hi - lo).sum::<u64>(), Ordering::Relaxed);
        SPEC_STATS[11].fetch_add(unbounded.len() as u64, Ordering::Relaxed);
        SPEC_STATS[12].fetch_add(p.images_written.len() as u64, Ordering::Relaxed);
        SPEC_STATS[13].fetch_add(p.writes.iter().filter(|(lo, _)| lo % 16 != 0).count() as u64, Ordering::Relaxed);
    }
    static LOGGED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    if LOGGED[why as usize].fetch_add(1, Ordering::Relaxed) < if why == 0 { 6 } else { 2 } {
        let mut w = p.writes.clone();
        w.sort_unstable();
        w.dedup();
        let shown: Vec<String> = w.iter().take(12).map(|(lo, hi)| format!("{lo:#x}+{:#x}", hi - lo)).collect();
        let mut iw = p.images_written.clone();
        iw.sort_unstable();
        iw.dedup();
        crate::info!(
            "spec probe: wait for {addr:#x} (func {func}, ref {reference:#x}): answer {why}, queues {:#x}, {} dispatches, {} distinct written ranges [{}{}], {} read ranges, images written {:x?}, read {}",
            p.queues,
            p.dispatches,
            w.len(),
            shown.join(", "),
            if w.len() > 12 { ", ..." } else { "" },
            p.reads.len(),
            iw,
            p.images_read.len()
        );
    }
    why
}

/// The time a probed wait took (`spec_probe`'s answer `why`).
pub fn spec_note(why: u8, ns: u64) {
    SPEC_STATS[4 + why.min(3) as usize].fetch_add(ns, Ordering::Relaxed);
}

/// Mapped compute queues by virtual queue number, and one past the highest:
/// the graphics CP looks at them between packets without `COMPUTE`'s lock.
static CQ_PTRS: [std::sync::atomic::AtomicPtr<ComputeQueue>; 64] = [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; 64];
static CQ_MAX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Doorbells rung so far (`ding_dong`).
static DOORBELLS: AtomicU64 = AtomicU64::new(0);
/// When the graphics CP last looked for compute work (TSC; 0: it went idle).
static GFX_SERVICE_TSC: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The doorbell count, label generation and TSC at the graphics CP's
    /// last look for compute work, and whether a queue it ran has work left.
    static SERVICE_SEEN: std::cell::Cell<(u64, u64, u64)> = const { std::cell::Cell::new((u64::MAX, 0, 0)) };
    static SERVICE_AGAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The graphics CP between its packets (`tune cs_on_gfx`): when a doorbell
/// rang, labels changed (a wait of a compute queue may be met, also in GPU
/// order), 100 us passed (the title's CPU writes are seen by polling) or a
/// queue has work left, the compute queues that can go on run here, up to 16
/// packets each, interleaved with its own.
/// (`cs_on_gfx 2`: only while the graphics CP waits or is idle - the
/// compute queues' work fills its waits; between packets it only keeps
/// their threads off.)
#[inline]
pub fn service_compute() {
    let mode = crate::tune::get(crate::tune::CS_ON_GFX);
    // (Mode 3: the compute service thread runs them, `compute_service`.)
    if mode == 0 || mode == 3 {
        return;
    }
    let now = unsafe { core::arch::x86_64::_rdtsc() };
    GFX_SERVICE_TSC.store(now, Ordering::Relaxed);
    if mode == 2 {
        return;
    }
    let seen = (DOORBELLS.load(Ordering::Relaxed), render::label_gen());
    let (bells, labels, t) = SERVICE_SEEN.get();
    let poll = crate::hle::kernel::time::tsc_hz_or(0) / 10_000;
    if (bells, labels) == seen && now.wrapping_sub(t) < poll && !SERVICE_AGAIN.get() {
        return;
    }
    SERVICE_SEEN.set((seen.0, seen.1, now));
    run_compute_inline(&mut || true);
}

/// Whether the graphics CP runs the compute queues now (`tune cs_on_gfx`:
/// it looked for their work within `cs_defer_us`).
fn gfx_services_compute() -> bool {
    if crate::tune::get(crate::tune::CS_ON_GFX) == 0 {
        return false;
    }
    let t = GFX_SERVICE_TSC.load(Ordering::Relaxed);
    let defer = (crate::tune::get(crate::tune::CS_DEFER_US).max(0) as u64).saturating_mul(crate::hle::kernel::time::tsc_hz_or(0) / 1_000_000);
    t != 0 && unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t) < defer
}

/// No submission queued: this CP goes on with the compute queues until one
/// comes or `limit_us` pass without work for them. The frame's first compute
/// work comes here, between the title's submissions: on the queues' threads
/// it woke them, waited for the renderer lock and ran on the two cores the
/// title's job workers -- the next hop of the same chain -- need then.
fn serve_compute_idle(q: &GfxQueue, limit_us: u64) {
    let limit = std::time::Duration::from_micros(limit_us);
    let mut last = std::time::Instant::now();
    loop {
        let seen = render::label_gen();
        if !q.pending.lock().is_empty() {
            return;
        }
        if run_compute_inline(&mut || !q.pending.lock().is_empty()) {
            last = std::time::Instant::now();
            continue;
        }
        if last.elapsed() >= limit {
            return;
        }
        render::wait_labels(seen, std::time::Duration::from_micros(50));
    }
}

/// The graphics CP goes idle (no submission queued): the compute queues'
/// threads run them again at once (not in `cs_on_gfx` 3: the compute service
/// thread goes on).
fn compute_handback() {
    if crate::tune::get(crate::tune::CS_ON_GFX) == 3 || GFX_SERVICE_TSC.swap(0, Ordering::Relaxed) == 0 {
        return;
    }
    for vq in 0..CQ_MAX.load(Ordering::Acquire) {
        let p = CQ_PTRS[vq].load(Ordering::Acquire);
        if !p.is_null() {
            // SAFETY: mapped queues are leaked (`map_compute_queue`).
            unsafe { &*p }.cv.notify_one();
        }
    }
}

static GFX: OnceLock<GfxQueue> = OnceLock::new();
static COMPUTE: Mutex<Vec<Option<&'static ComputeQueue>>> = Mutex::new(Vec::new());
static EOP_EVENTS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
pub static SUBMITS: AtomicU64 = AtomicU64::new(0);
pub static FRAMES: AtomicU64 = AtomicU64::new(0);
/// CPU time the GPU thread has used (user + kernel, 100 ns units; SOTC_PERF):
/// its work without waits, a measure that other GPU load hardly moves.
pub static GFX_CPU_100NS: AtomicU64 = AtomicU64::new(0);

/// This thread's CPU time (user + kernel) in 100 ns units.
fn thread_cpu_100ns() -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut c, mut e, mut k, mut u) = (z, z, z, z);
    if unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) } == 0 {
        return 0;
    }
    let ft = |f: FILETIME| ((f.dwHighDateTime as u64) << 32) | f.dwLowDateTime as u64;
    ft(k) + ft(u)
}

/// Recording workers wanted (`par::workers`).
pub fn par_workers() -> usize {
    par::workers()
}

/// CPU-write epochs (see `render::Renderer::new_epoch`): a sequence number
/// bumped whenever the title may have written guest memory for the GPU, and
/// its value at the last graphics submission / compute queue doorbell. A
/// validation done at sequence V holds for graphics work while V >= the
/// graphics epoch (likewise for compute queues): within one, guest memory
/// changes only through GPU work and the CP (both tracked).
pub static CPU_EPOCH: AtomicU64 = AtomicU64::new(0);
pub static GFX_EPOCH: AtomicU64 = AtomicU64::new(0);
pub static CS_EPOCH: AtomicU64 = AtomicU64::new(0);

/// The submission clock (`tune ww_clock`): ticks when the title submits
/// graphics work or rings a compute queue's doorbell (after the CPU writes
/// that work reads), when the CP is about to access guest memory directly,
/// and when a wait is met by memory the title may have written. The write
/// tracker stamps each 64 KiB block query with the clock as read before it:
/// a query stamped S saw every CPU write made before ticks up to S.
/// Validations need the blocks they read queried at `NEED_CLOCK` or later:
/// the newest tick of the submissions, doorbells and other events whose CPU
/// epochs have begun - then what they find holds for every command of an
/// epoch begun so far, as the CPU-epoch stamps of validated textures and
/// buffers claim (a class's own tick could be older than a command of the
/// other class needs: a doorbell rung before a graphics submission yet
/// reached after it). The CP runs several submissions behind the title, so
/// blocks queried for one serve the ones the title had already submitted by
/// then; by CPU epochs alone a block was queried again in each.
pub static SUBMIT_CLOCK: AtomicU64 = AtomicU64::new(0);
pub static NEED_CLOCK: AtomicU64 = AtomicU64::new(0);
/// SOTC_PERF: clock ticks by source - graphics submissions, doorbells, the
/// CP's direct memory accesses, waits met by memory.
pub static CLOCK_TICKS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A new tick of the submission clock (`source`: see `CLOCK_TICKS`), after
/// the CPU writes it covers.
pub fn clock_tick(source: usize) -> u64 {
    CLOCK_TICKS[source & 3].fetch_add(1, Ordering::Relaxed);
    SUBMIT_CLOCK.fetch_add(1, Ordering::SeqCst) + 1
}
thread_local! {
    /// Epoch validations made by this thread must reach (set per command).
    pub static REQUIRED_EPOCH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// GPU-thread activity for the stall watchdog: phase in the top byte, a
/// phase-specific argument (usually a guest address) in the low 56 bits.
pub static PHASE: AtomicU64 = AtomicU64::new(0);
pub static PROGRESS: AtomicU64 = AtomicU64::new(0);
/// Per-queue activity for compute rings (index = virtual queue id).
pub static QPHASE: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
pub static QPROGRESS: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];

#[inline]
pub fn set_qphase(q: usize, p: u8, arg: u64) {
    if let (Some(ph), Some(pr)) = (QPHASE.get(q), QPROGRESS.get(q)) {
        ph.store(((p as u64) << 56) | (arg & ((1 << 56) - 1)), Ordering::Relaxed);
        // (A plain increment: a locked one per packet stalled the CP; the
        // watchdog only needs the value to change - a lost update of two
        // racing threads still changes it.)
        pr.store(pr.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
    }
}

pub mod phase {
    pub const IDLE: u8 = 0;
    pub const PACKET: u8 = 1;
    pub const WAIT_REG_MEM: u8 = 2;
    pub const DRAW: u8 = 3;
    pub const DISPATCH: u8 = 4;
    pub const SUBMIT_WAIT: u8 = 5;
    pub const PIPELINE: u8 = 6;
    pub const UPLOAD: u8 = 7;
    pub const FLIP_WAIT: u8 = 8;
    pub const NAMES: [&str; 9] = ["idle", "packet", "WAIT_REG_MEM", "draw", "dispatch", "submit+wait", "pipeline creation", "texture upload", "flip wait"];
}

thread_local! {
    /// This thread's last `set_phase`.
    static LAST_PHASE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// This thread's last `set_phase`, for a slow packet's span.
pub fn last_phase() -> String {
    let v = LAST_PHASE.get();
    format!("{} {:#x}", phase::NAMES.get((v >> 56) as usize).copied().unwrap_or("?"), v & ((1 << 56) - 1))
}

#[inline]
pub fn set_phase(p: u8, arg: u64) {
    let v = ((p as u64) << 56) | (arg & ((1 << 56) - 1));
    LAST_PHASE.set(v);
    PHASE.store(v, Ordering::Relaxed);
    // (See `set_qphase`: a plain increment.)
    PROGRESS.store(PROGRESS.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
}

/// Before the OS itself reads or writes guest memory [addr, addr+len) (file
/// I/O): GPU-written pages kept inaccessible there (lazy write-back, the
/// write-back probe) made current and accessible - the OS fails such
/// accesses instead of faulting.
pub fn os_access(addr: u64, len: u64) {
    lazywb::touch(addr, len);
    wbprobe::touch(addr, len);
    cpuwatch::touch(addr, len);
}

/// A file read into guest memory [addr, addr+len) in flight: as `os_access`,
/// and those pages stay open until it is dropped (`cpuwatch::os_begin`).
pub struct OsRead(u64, u64);

pub fn os_read(addr: u64, len: u64) -> OsRead {
    cpuwatch::os_begin(addr, addr + len);
    os_access(addr, len);
    OsRead(addr, addr + len)
}

impl Drop for OsRead {
    fn drop(&mut self) {
        cpuwatch::os_end(self.0, self.1);
    }
}

/// Logs what the graphics ring and every compute ring are doing (diagnosing hangs).
pub fn dump_state() {
    let fmt = |ph: u64| format!("{} {:#x}", phase::NAMES.get((ph >> 56) as usize).copied().unwrap_or("?"), ph & ((1 << 56) - 1));
    let mut s = format!(
        "GPU: gfx {} (progress {}), queued submissions {}, flips {}",
        fmt(PHASE.load(Ordering::Relaxed)),
        PROGRESS.load(Ordering::Relaxed),
        GFX.get().map(|q| q.pending.lock().len()).unwrap_or(0),
        FRAMES.load(Ordering::Relaxed)
    );
    for q in 1..64 {
        let ph = QPHASE[q].load(Ordering::Relaxed);
        let pr = QPROGRESS[q].load(Ordering::Relaxed);
        if pr != 0 {
            s.push_str(&format!("\n  compute queue {q}: {} (progress {pr})", fmt(ph)));
        }
    }
    crate::info!("{s}");
}

/// Logs when the GPU thread makes no progress for 500 ms while busy.
fn watchdog() {
    let mut last = PROGRESS.load(Ordering::Relaxed);
    let mut since = std::time::Instant::now();
    let mut reported = false;
    let mut stall_stacks = 0u64;
    let mut tick = 0u64;
    let mut perf_prev: Option<PerfSnap> = None;
    let mut qlast = [0u64; 64];
    let mut qsince = [std::time::Instant::now(); 64];
    let mut qreported = [false; 64];
    loop {
        std::thread::sleep(std::time::Duration::from_millis(100));
        tick += 1;
        if tick % 2 == 0 {
            pool_watch(tick);
        }
        if tick % 5 == 0 {
            vk::sparse_binds_check();
        }
        if tick % 10 == 0 {
            perf_log(&mut perf_prev);
        }
        if tick % 5 == 0 {
            render::loop_marks_poll();
        }
        if tick % 50 == 0 && crate::tune::get(crate::tune::REPEAT_STAT) != 0 {
            let v: Vec<u64> = cp::REPEAT_STATS.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
            let pc = |n: u64| n as f64 * 100.0 / v[0].max(1) as f64;
            crate::info!(
                "repeating commands (5 s): {} commands in {} runs, {} chunks; same bytes this frame {:.1}%, 1 frame ago {:.1}%, 2 {:.1}%, 3 {:.1}%, older {:.1}%, new {:.1}%; same but for user data {:.1}%; in streaks of 16+ {:.1}%; in runs seen 1-2 frames ago {:.1}%, chunks {:.1}%",
                v[0], v[11], v[12], pc(v[8]), pc(v[1]), pc(v[2]), pc(v[3]), pc(v[4]), pc(v[5]), pc(v[6]), pc(v[7]), pc(v[9]), pc(v[10])
            );
        }
        if tick % 50 == 0 && crate::tune::get(crate::tune::REPEAT_STAT) != 0 {
            let v: Vec<u64> = prepahead::FP_STATS.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
            let pc = |n: u64| n as f64 * 100.0 / v[0].max(1) as f64;
            crate::info!(
                "draw fingerprints (5 s): {} draws, seen 1-3 frames ago {:.1}%; in chunks seen, by mean chunk length 4: {:.1}% of {} chunks, 8: {:.1}% of {}, 16: {:.1}% of {}, 32: {:.1}% of {}",
                v[0], pc(v[1]), pc(v[2]), v[6], pc(v[3]), v[7], pc(v[4]), v[8], pc(v[5]), v[9]
            );
            let tr: Vec<u64> = render::RESOLVED_TARGET_READS.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
            crate::info!("commands sampling GPU-written images (5 s): draws {}, dispatches {}", tr[0], tr[1]);
        }
        if tick % 50 == 0 && crate::tune::get(crate::tune::REPEAT_STAT) >= 3 {
            for (name, s) in ["vertex", "pixel", "compute"].iter().zip(render::RESOLVED_SLOTS.iter()) {
                let v: Vec<u64> = s.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
                let pc: Vec<String> = (0..16).map(|k| format!("{:.0}", v[k] as f64 * 100.0 / v[16].max(1) as f64)).collect();
                crate::info!("user data differing from a frame before, {name} stage (% of {} by slot): {}", v[16], pc.join(" "));
            }
        }
        if tick % 50 == 0 && crate::tune::get(crate::tune::REPEAT_STAT) >= 2 {
            let v: Vec<u64> = render::RESOLVED_STATS.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
            for (kind, s) in ["draws", "dispatches"].iter().zip(v.chunks_exact(12)) {
                let pc = |n: u64| n as f64 * 100.0 / s[0].max(1) as f64;
                crate::info!(
                    "resolved {kind} (5 s): {} in {} chunks; signature seen 1-2 frames ago {:.1}%, without ring bindings {:.1}%; bindings {:.1} a command, ring {:.2}; writing buffers {:.1}%, new scope {:.1}%, indirect {:.1}%, after a barrier {:.1}%; in chunks seen {:.1}%, clean ones {:.1}%",
                    s[0], s[11], pc(s[1]), pc(s[2]), s[3] as f64 / s[0].max(1) as f64, s[4] as f64 / s[0].max(1) as f64, pc(s[5]), pc(s[6]), pc(s[7]), pc(s[8]), pc(s[9]), pc(s[10])
                );
                let k = if *kind == "draws" { 0 } else { 11 };
                let p: Vec<f64> = (0..11).map(|i| pc(render::RESOLVED_PARTS[k + i].swap(0, Ordering::Relaxed))).collect();
                crate::info!("resolved {kind} parts seen: head {:.1}%, images {:.1}%, buffers {:.1}%, ring sizes {:.1}%, user data {:.1}%, other SGPR data {:.1}%; with the head: images {:.1}%, buffers {:.1}%, ring sizes {:.1}%, user data {:.1}%, other SGPR data {:.1}%", p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10]);
            }
        }
        if tick % 300 == 0 && sparsecheck::on() {
            if let Some(r) = sparsecheck::report() {
                crate::info!("{r}");
            }
        }
        if tick % 300 == 0 && life::on() {
            crate::info!("{}", life::summary());
        }
        if tick % 20 == 0 && std::env::var_os("SOTC_PERF").is_some() {
            let v: Vec<String> = cp::OPCODES.iter().enumerate().filter_map(|(i, c)| {
                let n = c.load(Ordering::Relaxed);
                (n != 0).then(|| format!("{}{:#04x}:{}", if i >= 256 { "c" } else { "" }, i & 0xFF, n))
            }).collect();
            crate::info!("pm4 opcodes: {}", v.join(" "));
        }
        for q in 1..64 {
            let now = QPROGRESS[q].load(Ordering::Relaxed);
            let ph = QPHASE[q].load(Ordering::Relaxed);
            if now != qlast[q] || (ph >> 56) as u8 == phase::IDLE {
                if qreported[q] {
                    crate::warn!("compute queue {q} stall over after {} ms", qsince[q].elapsed().as_millis());
                }
                qlast[q] = now;
                qsince[q] = std::time::Instant::now();
                qreported[q] = false;
            } else if !qreported[q] && qsince[q].elapsed() > std::time::Duration::from_millis(500) {
                qreported[q] = true;
                crate::warn!(
                    "compute queue {q} stall: no progress for {} ms in {} ({:#x})",
                    qsince[q].elapsed().as_millis(),
                    phase::NAMES.get((ph >> 56) as usize).copied().unwrap_or("?"),
                    ph & ((1 << 56) - 1)
                );
            }
        }
        let now = PROGRESS.load(Ordering::Relaxed);
        let ph = PHASE.load(Ordering::Relaxed);
        if now != last || (ph >> 56) as u8 == phase::IDLE {
            if reported {
                crate::warn!("GPU stall over after {} ms", since.elapsed().as_millis());
            }
            last = now;
            since = std::time::Instant::now();
            reported = false;
            stall_stacks = 0;
            continue;
        }
        // (Where the GPU threads stand, three times: what a stall is made of --
        // STATUS gap 7, 2026-11-06: 1-5 s in vkQueueSubmit with the GPU idle.)
        if reported && stall_stacks < 3 && since.elapsed().as_millis() as u64 > 500 * (stall_stacks + 1) {
            stall_stacks += 1;
            // (The presenting thread too: a graphics CP waiting for a flip
            // waits for it -- run 20261109-162413 stalled so after a V-Sync
            // switch, its stack not in the report.)
            crate::sampler::log_stacks("GPU stall", "GPU-|vblank|host");
            // (A thread holding the write-watch harvest's locks: who and
            // where -- a graphics CP hung waiting in a harvest with the
            // holder unknown, 2026-11-09.)
            for (lock, holder) in [("HARVEST_LOCK", &crate::mem::HARVEST_HOLDER), ("FORGETTING", &crate::mem::FORGETTING_HOLDER)] {
                let tid = holder.load(Ordering::Relaxed);
                if tid != 0 {
                    let name = crate::thread::host_threads().into_iter().find(|t| t.1 == tid).map(|t| t.0);
                    crate::warn!("GPU stall: {lock} held by thread {tid} ({})", name.as_deref().unwrap_or("unnamed"));
                    if let Some(n) = name.filter(|n| !n.starts_with("GPU-")) {
                        crate::sampler::log_stacks("GPU stall: lock holder", &n);
                    }
                }
            }
            // (Who took and released the harvest locks last; with
            // `HARVEST_LOCK` held, every thread's stack once -- guest
            // threads too: a holder may be one of them.)
            crate::warn!("GPU stall: harvest locks: {}", crate::mem::harvest_locks_report());
            // (Whether the GPU moves on meanwhile: the breadcrumbs again.)
            crate::warn!("GPU stall, {} ms: {}", since.elapsed().as_millis(), render::crumbs_text());
            if stall_stacks == 1 && crate::mem::harvest_lock_held() {
                crate::sampler::log_stacks("GPU stall: every thread", "");
            }
        }
        if !reported && since.elapsed() > std::time::Duration::from_millis(500) {
            reported = true;
            let p = (ph >> 56) as usize;
            crate::warn!(
                "GPU stall: no progress for {} ms in {} ({:#x}); queued submissions {}; {}; {}",
                since.elapsed().as_millis(),
                phase::NAMES.get(p).copied().unwrap_or("?"),
                ph & ((1 << 56) - 1),
                GFX.get().map(|q| q.pending.lock().len()).unwrap_or(0),
                rec::phase_report(),
                copier::state_report()
            );
            crate::warn!("{}", render::stall_report());
            vk::log_pending_binds("GPU stall");
            // (New memory the driver had to make resident just before?)
            crate::warn!("GPU stall: {}", vk::recent_memory(2000));
        }
    }
}
/// Image dump requested through the control channel (taken at the next flip).
pub static DUMP_REQUEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Buffer read-backs requested through the control channel (`gpuread`:
/// guest address, bytes), done at the next flip.
pub static GPU_READ_REQUESTS: parking_lot::Mutex<Vec<(u64, u64)>> = parking_lot::Mutex::new(Vec::new());
/// The renderer report (and the GPU profile since the last one) is printed
/// after the next submission (`report` control command).
pub static REPORT_REQUEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Placeholder renderer: records work until the Vulkan backend handles it.
pub struct NullRenderer {
    pub logged: u64,
    /// Graphics queue: EOP interrupts signal the registered graphics events.
    pub gfx: bool,
}

impl Hooks for NullRenderer {
    fn draw(&mut self, cp: &CommandProcessor, kind: &'static str, count: u32, index_addr: u64) {
        let r = &cp.regs;
        let vs = ((r.sh(0x2C48) as u64) | ((r.sh(0x2C49) as u64) << 32)) << 8;
        let ps = ((r.sh(0x2C08) as u64) | ((r.sh(0x2C09) as u64) << 32)) << 8;
        shader_dump::dump("vs", vs, &r.sh[0x4C..0x5C]);
        if ps != 0 {
            shader_dump::dump("ps", ps, &r.sh[0x0C..0x1C]);
        }
        for st in [gcn::translate::Stage::Vertex, gcn::translate::Stage::Fragment] {
            if st == gcn::translate::Stage::Fragment && ps == 0 {
                continue;
            }
            match shaders::prepare(&shaders::StageRegs { stage: st, regs: &cp.regs }) {
                Ok(p) => {
                    if self.logged < 12 {
                        crate::debug!("{:?} {:#x} resources: {:?}", st, p.addr, p.resources);
                    }
                }
                Err(e) => report_once(&e),
            }
        }
        if self.logged < 8 {
            self.logged += 1;
            let r = &cp.regs;
            crate::debug!(
                "{}: draw {} count {} idx {:#x} vs {:#x} ps {:#x} cb0 {:#x} markers {:?}",
                cp.name,
                kind,
                count,
                index_addr,
                ((r.sh(0x2C48) as u64) | ((r.sh(0x2C49) as u64) << 32)) << 8,
                ((r.sh(0x2C08) as u64) | ((r.sh(0x2C09) as u64) << 32)) << 8,
                (r.ctx(0xA318) as u64) << 8,
                cp.markers
            );
        }
    }
    fn dispatch(&mut self, cp: &CommandProcessor, x: u32, y: u32, z: u32) {
        let cs = ((cp.regs.sh(0x2E0C) as u64) | ((cp.regs.sh(0x2E0D) as u64) << 32)) << 8;
        shader_dump::dump("cs", cs, &cp.regs.sh[0x240..0x250]);
        if let Err(e) = shaders::prepare(&shaders::StageRegs { stage: gcn::translate::Stage::Compute, regs: &cp.regs }) {
            report_once(&e);
        }
        if self.logged < 8 {
            self.logged += 1;
            crate::debug!(
                "{}: dispatch {}x{}x{} cs {:#x} markers {:?}",
                cp.name,
                x,
                y,
                z,
                ((cp.regs.sh(0x2E0C) as u64) | ((cp.regs.sh(0x2E0D) as u64) << 32)) << 8,
                cp.markers
            );
        }
    }
    fn flush(&mut self, _cp: &CommandProcessor) {}
    fn commit(&mut self, _cp: &CommandProcessor, actions: Vec<cp::EopAction>) {
        for a in &actions {
            a.perform();
        }
        render::labels_changed();
    }
    fn sync_range(&mut self, _cp: &CommandProcessor, _addr: u64, _len: u64) {}
}

/// Delivers a graphics end-of-pipe interrupt to registered event queues.
pub fn graphics_eop_interrupt() {
    let evs = EOP_EVENTS.lock().clone();
    for (eq, id) in evs {
        if let Some(q) = unsafe { crate::hle::kernel::equeue::from_handle(eq) } {
            q.trigger(id, crate::hle::kernel::equeue::EVFILT_GRAPHICS, None, None);
        }
    }
}

pub fn add_eop_event(eq: u64, id: u64) {
    EOP_EVENTS.lock().push((eq, id));
    if let Some(q) = unsafe { crate::hle::kernel::equeue::from_handle(eq) } {
        q.add(id, crate::hle::kernel::equeue::EVFILT_GRAPHICS, 0, 0);
    }
}

pub fn remove_eop_event(eq: u64, id: u64) {
    EOP_EVENTS.lock().retain(|&(e, i)| !(e == eq && i == id));
    if let Some(q) = unsafe { crate::hle::kernel::equeue::from_handle(eq) } {
        q.remove(id, crate::hle::kernel::equeue::EVFILT_GRAPHICS);
    }
}

fn gfx_queue() -> &'static GfxQueue {
    GFX.get_or_init(|| {
        let q = GfxQueue { pending: Mutex::new(VecDeque::new()), cv: Condvar::new(), done: Condvar::new() };
        crate::thread::spawn_host("GPU-gfx", 16 << 20, Box::new(gfx_thread)).expect("gpu thread");
        crate::thread::spawn_host("GPU-watchdog", 1 << 20, Box::new(watchdog)).expect("gpu watchdog");
        crate::thread::spawn_host("GPU-cservice", 16 << 20, Box::new(compute_service)).expect("compute service thread");
        q
    })
}

/// `tune cs_on_gfx` 3: a thread of its own runs the compute queues, all of
/// them in turn as the graphics CP does inline in mode 1 -- with `cs_inst 2`
/// and `cs_route`, recording on the compute queues' renderer while the
/// graphics CP records on its own; neither the graphics CP nor the queues'
/// own threads run them meanwhile (`gfx_services_compute`). Idle in other
/// modes.
fn compute_service() {
    crate::log::set_thread_name("GPU-cservice");
    crate::thread::raise_priority();
    loop {
        if crate::tune::get(crate::tune::CS_ON_GFX) != 3 {
            std::thread::sleep(std::time::Duration::from_millis(5));
            continue;
        }
        let seen = render::label_gen();
        let bells = DOORBELLS.load(Ordering::Relaxed);
        if run_compute_inline(&mut || false) {
            continue;
        }
        // (Nothing ran: until a doorbell, or labels change - a wait may be
        // met -, polled briefly before sleeping on the label generation. The
        // poll reads the time-stamp counter: `Instant::now` per iteration
        // was ~12% of this thread, run 20261030-023557.)
        let (t0, spin) = (unsafe { core::arch::x86_64::_rdtsc() }, crate::hle::kernel::time::tsc_hz_or(0) / 20_000);
        while DOORBELLS.load(Ordering::Relaxed) == bells && render::label_gen() == seen {
            let now = unsafe { core::arch::x86_64::_rdtsc() };
            if now.wrapping_sub(t0) > spin {
                GFX_SERVICE_TSC.store(now, Ordering::Relaxed);
                render::wait_labels(seen, std::time::Duration::from_micros(500));
                break;
            }
            for _ in 0..32 {
                std::hint::spin_loop();
            }
        }
    }
}

/// Command buffers (and the indirect buffers they call) snapshotted at
/// submission and executed from the snapshot (`tune pm4_capture`), instead
/// of read live as the hardware does: for titles that rewrite submitted
/// command buffers while our command processor still lags behind (the
/// earlier port's title patched them after submission instead, which only
/// live reading follows). another port's case: the knob.
fn pm4_capture() -> bool {
    crate::tune::get(crate::tune::PM4_CAPTURE) != 0
}

/// Adds the time from its creation to its drop to a counter (ns).
struct WaitNs<'a>(&'a AtomicU64, std::time::Instant);

impl Drop for WaitNs<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(self.1.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// SOTC_PERF: time in `submit` on the title's threads (ns): command buffer
/// capture, (unused), the queue lock and back-pressure waits; and the dwords
/// captured.
pub static SUBMIT_NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub static SUBMIT_DWORDS: AtomicU64 = AtomicU64::new(0);

pub fn submit(mut s: Submission) {
    // (A frame replay may hold the title here: `replay`.)
    replay::hold();
    let t0 = std::time::Instant::now();
    if pm4_capture() || pm4_check() {
        let t0 = std::time::Instant::now();
        let roots: Vec<(u64, u32)> = s.dcb.iter().chain(s.ccb.iter()).copied().filter(|&(a, n)| a != 0 && n != 0).collect();
        s.captured = std::sync::Arc::new(cp::capture(&roots));
        SUBMIT_DWORDS.fetch_add(s.captured.values().map(|w| w.len() as u64).sum(), Ordering::Relaxed);
        // (SOTC_PERF: the capture is between the title's submission and the CP.)
        CAPTURE_STATS[0].fetch_add(1, Ordering::Relaxed);
        CAPTURE_STATS[1].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        CAPTURE_STATS[2].fetch_add(s.captured.values().map(|w| w.len() as u64).sum(), Ordering::Relaxed);
    }
    let t1 = std::time::Instant::now();
    let q = gfx_queue();
    SUBMITS.fetch_add(1, Ordering::Relaxed);
    let mut g = q.pending.lock();
    let t3 = std::time::Instant::now();
    SUBMIT_NS[0].fetch_add(t1.duration_since(t0).as_nanos() as u64, Ordering::Relaxed);
    SUBMIT_NS[2].fetch_add(t3.duration_since(t1).as_nanos() as u64, Ordering::Relaxed);
    // (The prepare thread gets every submission here, in queue order - its
    // register state follows the CP's - and starts it once the CP begins it.
    // `tune prep_early` 1: at once, ahead of the CP; measured worse, its
    // results mostly stale by then, see tune.rs.)
    let decode = crate::tune::get(crate::tune::DECODED_CP) != 0;
    if decode || crate::tune::get(crate::tune::PREP_AHEAD) != 0 || prepahead::started() {
        let exec = if pm4_capture() { s.captured.clone() } else { std::sync::Arc::new(cp::Captured::new()) };
        s.prep = Some(prepahead::submit(&s.dcb, &s.ccb, exec, decode, crate::tune::get(crate::tune::PREP_EARLY) != 0));
    }
    replay::note_submitted(&s.dcb, &s.ccb, s.flip.as_ref().map(|f| (f.handle, f.index)));
    g.push_back(s);
    q.cv.notify_one();
    // (`serve_compute_idle` waits on the labels.)
    if GFX_STARVED.load(Ordering::Relaxed) {
        render::labels_changed();
    }
    let _wait = WaitNs(&SUBMIT_NS[3], std::time::Instant::now());
    // Back-pressure: like a full submission ring, keep the title from running
    // far ahead of the GPU. Titles recycle per-frame memory (constants,
    // dynamic buffers) on their own schedule; with our command processor
    // lagging many submissions behind, draws would read later frames' data.
    // SOTC_GPU_QUEUE_LIMIT (default 6, 0 = unlimited); waits at most
    // SOTC_GPU_QUEUE_WAIT_MS (default 250) ms.
    static LIMIT: OnceLock<(usize, u64)> = OnceLock::new();
    let (limit, wait_ms) = *LIMIT.get_or_init(|| {
        let n = std::env::var("SOTC_GPU_QUEUE_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
        let ms = std::env::var("SOTC_GPU_QUEUE_WAIT_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(250);
        (n, ms)
    });
    if limit > 0 {
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(wait_ms);
        while g.len() > limit {
            if q.done.wait_until(&mut g, deadline).timed_out() {
                break;
            }
        }
    }
}

/// SOTC_PERF: submissions captured, their capture time (ns) and dwords.
pub static CAPTURE_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// SOTC_PERF frame tail, summed over frames (ns after the graphics CP finished
/// a frame): frames, its last batch's fence, its actions performed, the
/// title's next submission, the CP taking it up.
pub static TAIL_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// When the vblank thread last gave the title a flip event (`render::tail_ns`).
pub static FLIP_EVENT_NS: AtomicU64 = AtomicU64::new(0);

/// The graphics CP waits for the title's next submission with none queued
/// (control `sample <ms> starved`: guest threads sampled only then).
pub static GFX_STARVED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// SOTC_PERF frame boundary, summed over frames: frames; after the graphics
/// CP finished a frame's flip submission (ns): its wait for the next
/// submission, the flip event, the next submission's arrival; frames whose
/// flip event came after the next submission was taken.
pub static BOUNDARY_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn gfx_thread() {
    crate::log::set_thread_name("GPU-gfx");
    crate::thread::raise_priority();
    let q = gfx_queue();
    let mut cp = CommandProcessor::new("gfx");
    cp.trace = crate::log::enabled(crate::log::Level::Trace);
    let mut hooks = render::VkHooks { fallback: NullRenderer { logged: 0, gfx: true }, declined: None, follow: None };
    let mut busy = std::time::Duration::ZERO;
    let mut processed: u64 = 0;
    let started = std::time::Instant::now();
    let mut frame_end: Option<u64> = None;
    // (Submissions since the last flip: SOTC_GPU_PROFILE tags the first ones'
    // operations, `render::AFTER_FLIP_PROFILE`.)
    let mut after_flip: u32 = 0;
    // (Experiment `tune gfx_core`: applied when it changes.)
    let mut core = (-1i64, 0i64, -1i64, 0i64, 0i64, 0i64, 0i64, 0i64);
    loop {
        let want = (crate::tune::get(crate::tune::GFX_CORE), crate::tune::get(crate::tune::GFX_CORE_SOFT), crate::tune::get(crate::tune::CS_CORE), crate::tune::get(crate::tune::CCD_SPLIT), crate::tune::get(crate::tune::PAR_CORES), crate::tune::get(crate::tune::POLL_CORE), crate::tune::get(crate::tune::PAR_SOFT), crate::tune::get(crate::tune::PAR_HELPERS));
        if want != core {
            core = want;
            crate::info!("gfx_core: {}", crate::thread::dedicate_core(core.0, core.1 != 0, core.2, core.3));
        }
        set_phase(phase::IDLE, 0);
        let t_pop = std::time::Instant::now();
        let mut s = {
            let mut g = q.pending.lock();
            // (`tune cp_idle_us`: first this CP, while there is work for the
            // compute queues.)
            let idle_us = crate::tune::get(crate::tune::CP_IDLE_US);
            if g.is_empty() && idle_us > 0 && !matches!(crate::tune::get(crate::tune::CS_ON_GFX), 0 | 3) {
                drop(g);
                GFX_STARVED.store(true, Ordering::Relaxed);
                let tl = timeline::mark();
                serve_compute_idle(q, idle_us as u64);
                timeline::end("gpu-gfx", tl, || "idle: no title submission, compute queues served".into());
                GFX_STARVED.store(false, Ordering::Relaxed);
                g = q.pending.lock();
            }
            // (`tune cs_on_gfx`: the compute queues' threads run them while
            // this waits for the title.)
            if g.is_empty() {
                compute_handback();
            }
            if g.is_empty() {
                GFX_STARVED.store(true, Ordering::Relaxed);
                let tl = timeline::mark();
                while g.is_empty() {
                    q.cv.wait(&mut g);
                }
                timeline::end("gpu-gfx", tl, || "idle: no title submission".into());
                GFX_STARVED.store(false, Ordering::Relaxed);
            }
            g.pop_front().unwrap()
        };
        // (A frame replay's request: no title work.)
        if let Some(c) = s.ctl.take() {
            match c {
                replay::CpCtl::Finish => {
                    cp.commit(&mut hooks);
                    if let Some(r) = render::RENDERER.lock().as_mut() {
                        r.submit_batch(Vec::new());
                    }
                }
                replay::CpCtl::Save(i) => replay::SAVED_GFX.lock()[i] = Some(Box::new(cp.snapshot())),
                replay::CpCtl::Restore(i) => {
                    if let Some(snap) = replay::SAVED_GFX.lock()[i].as_ref() {
                        cp.restore(snap);
                    }
                    cp::PAR_RUN_INDEX.store(0, Ordering::Relaxed);
                    hooks.follow = None;
                }
            }
            q.done.notify_all();
            continue;
        }
        let t_got = std::time::Instant::now();
        // (SOTC_PERF: what the graphics CP waited for since the last frame.)
        if let Some(t0) = frame_end.take() {
            let now = render::tail_ns();
            let arrived = now.saturating_sub(s.submitted.elapsed().as_nanos() as u64);
            // (The frame boundary: the wait for this submission, when the
            // title got the flip event, when this submission arrived.)
            let flip_ev = FLIP_EVENT_NS.load(Ordering::Acquire);
            BOUNDARY_STATS[0].fetch_add(1, Ordering::Relaxed);
            BOUNDARY_STATS[1].fetch_add(t_pop.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if flip_ev > t0 {
                BOUNDARY_STATS[2].fetch_add(flip_ev - t0, Ordering::Relaxed);
            } else {
                BOUNDARY_STATS[4].fetch_add(1, Ordering::Relaxed);
            }
            BOUNDARY_STATS[3].fetch_add(arrived.saturating_sub(t0), Ordering::Relaxed);
            let (fence, done) = render::tail_times();
            if done != 0 {
                TAIL_STATS[0].fetch_add(1, Ordering::Relaxed);
                TAIL_STATS[1].fetch_add(fence.saturating_sub(t0), Ordering::Relaxed);
                TAIL_STATS[2].fetch_add(done.saturating_sub(t0), Ordering::Relaxed);
                TAIL_STATS[3].fetch_add(arrived.saturating_sub(t0), Ordering::Relaxed);
                TAIL_STATS[4].fetch_add(now.saturating_sub(t0), Ordering::Relaxed);
            }
        }
        set_phase(phase::PACKET, s.dcb.first().map(|d| d.0).unwrap_or(0));
        if let Some(r) = render::RENDERER.lock().as_mut() {
            r.new_epoch(render::EpochKind::Graphics, s.clock);
        }
        upscale::set_frame(s.jitter);
        let t_start = std::time::Instant::now();
        let has_flip = s.flip.is_some();
        after_flip = after_flip.saturating_add(1);
        if render::gpu_profile_on() && after_flip <= 6 && !has_flip {
            render::AFTER_FLIP_PROFILE.store(after_flip, Ordering::Relaxed);
        }
        let captured = std::mem::take(&mut s.captured);
        let exec_captured = if pm4_capture() { captured.clone() } else { std::sync::Arc::new(cp::Captured::new()) };
        // (The prepare thread's job, given at submission: its results are
        // taken from now on - the graphics epoch started above.)
        let decoded = match s.prep.take() {
            Some((sub, d)) => {
                prepahead::begin(sub);
                d
            }
            None => None,
        };
        let mut de = Stream::chained(exec_captured.clone());
        let mut ce = Stream::chained(exec_captured.clone());
        for (i, &(addr, dw)) in s.dcb.iter().enumerate() {
            if pm4_check() {
                if let Some(snap) = captured.get(&addr) {
                    let now = read_dwords(addr, dw);
                    let diffs: Vec<usize> = (0..now.len().min(snap.len())).filter(|&k| now[k] != snap[k]).collect();
                    if let Some(&first) = diffs.first() {
                        let show: Vec<String> = diffs.iter().take(6).map(|&k| format!("+{:#x}: {:08x}->{:08x}", k * 4, snap[k], now[k])).collect();
                        crate::warn!(
                            "gfx: DCB {addr:#x} ({dw} dw) was rewritten after submission: {} dwords differ, first at {:#x}; queue depth {}; {}",
                            diffs.len(),
                            addr + 4 * first as u64,
                            q.pending.lock().len(),
                            show.join(" ")
                        );
                    }
                }
            }
            note_exec(addr, false);
            de.chain(addr, dw);
            if let Some(&(a, n)) = s.ccb.get(i) {
                ce.chain(a, n);
            }
        }
        cp.de_packets = 0;
        match &decoded {
            Some(d) => cp.run_decoded(d, &mut hooks),
            None => cp.run(&mut de, &mut ce, &mut hooks),
        }
        // (SOTC_PM4_CHECK: every captured buffer - indirect ones too - against
        // guest memory once the submission has executed.)
        if pm4_check() {
            for (&addr, snap) in captured.iter() {
                let now = read_dwords(addr, snap.len() as u32);
                let diffs: Vec<usize> = (0..now.len()).filter(|&k| now[k] != snap[k]).collect();
                if !diffs.is_empty() {
                    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    let show: Vec<String> = if N.fetch_add(1, Ordering::Relaxed) < 40 { diffs.iter().take(8).map(|&k| format!("+{:#x}: {:08x}->{:08x}", k * 4, snap[k], now[k])).collect() } else { Vec::new() };
                    crate::warn!("gfx: command buffer {addr:#x} ({} dw) was rewritten by the end of its execution: {} dwords differ; queue depth {}; {}", snap.len(), diffs.len(), q.pending.lock().len(), show.join(" "));
                }
            }
        }
        // (Coalescing, `tune::COALESCE`: the next queued submission continues
        // this batch; its end-of-pipe actions stay pending in the CP, where
        // memory waits on them are resolved as before.)
        let coalesce = !has_flip && crate::tune::get(crate::tune::COALESCE) != 0 && !q.pending.lock().is_empty();
        if !coalesce {
            // (SOTC_GPU_PROFILE: the frame's last batch, profiled apart.)
            if has_flip && render::gpu_profile_on() {
                render::TAIL_PROFILE.store(true, Ordering::Relaxed);
            }
            cp.commit(&mut hooks);
            // Close the batch at the end of each title submission so shader
            // results the title may poll for reach memory without further work.
            if let Some(r) = render::RENDERER.lock().as_mut() {
                r.submit_batch(Vec::new());
            }
        }
        render::TAIL_PROFILE.store(false, Ordering::Relaxed);
        render::AFTER_FLIP_PROFILE.store(0, Ordering::Relaxed);
        if has_flip {
            after_flip = 0;
        }
        if let Some(f) = s.flip {
            let ended = FRAMES.fetch_add(1, Ordering::Relaxed);
            if !replay::replaying() {
                timeline::flipped(ended + 1);
            }
            if render::TRACE_REQUEST.load(Ordering::Relaxed) == ended {
                render::traced_rehash();
                crate::info!("FRAME end of traced frame {ended}");
                // SOTC_TRACE_DUMP=1: the images of each traced frame (see
                // SOTC_DUMP_BASES) as they are at its end.
                if std::env::var_os("SOTC_TRACE_DUMP").is_some() {
                    if let Some(r) = render::RENDERER.lock().as_mut() {
                        r.submit_batch(Vec::new());
                        r.dump_images(ended);
                    }
                }
            }
            // New pipelines reach the on-disk cache within half a minute.
            render::save_pipeline_cache(std::time::Duration::from_secs(30));
            manifest::flush_soon();
            if let Some(r) = render::RENDERER.lock().as_mut() {
                // Submit (no wait): presentation is ordered after it on the queue.
                r.submit_batch(Vec::new());
                r.housekeeping();
                r.verify_gpu_textures();
                note_frame(FRAMES.load(Ordering::Relaxed), [r.draws, r.dispatches, r.skipped]);
                let frame = FRAMES.load(Ordering::Relaxed);
                if DUMP_REQUEST.swap(false, Ordering::Relaxed) || std::env::var("SOTC_DUMP_IMAGES").ok().and_then(|v| v.parse::<u64>().ok()) == Some(frame) {
                    r.dump_images(frame);
                }
                let reads = std::mem::take(&mut *GPU_READ_REQUESTS.lock());
                for (addr, len) in reads {
                    let Some(dir) = crate::run_dir() else { break };
                    let path = dir.join(format!("gpuread_{addr:x}_{frame}.bin"));
                    match r.gpu_read(addr, len, &path) {
                        Ok(s) => crate::info!("gpuread {s}"),
                        Err(e) => crate::warn!("gpuread {addr:#x}+{len:#x}: {e}"),
                    }
                }
            }
            let timing = crate::pacing::FlipTiming { submitted: s.submitted, queue: t_start.saturating_duration_since(s.submitted), process: t_start.elapsed() };
            crate::hle::libs::videoout::gpu_flip(f.handle, f.index, f.mode, f.arg, timing);
            cp.par_new_frame();
            if render::perf_on() {
                if let Some(seq) = render::RENDERER.lock().as_ref().map(|r| r.last_seq) {
                    render::tail_mark(seq);
                    frame_end = Some(render::tail_ns());
                }
            }
        }
        busy += t_start.elapsed();
        GFX_CPU_100NS.store(thread_cpu_100ns(), Ordering::Relaxed);
        processed += 1;
        // (`tune sub_trace` N: the next N submissions' timeline - the graphics
        // CP's wait for each, how long it was queued, its processing, the
        // queue left behind it.)
        if crate::tune::get(crate::tune::SUB_TRACE) > 0 {
            let left = crate::tune::get(crate::tune::SUB_TRACE) - 1;
            let _ = crate::tune::set("sub_trace", &left.to_string());
            crate::info!(
                "sub_trace: #{processed} {} DCBs{}: CP waited {:.2} ms for it, queued {:.2} ms, processed {:.2} ms, {} queued after it; batch {}",
                s.dcb.len(),
                if has_flip { ", flip" } else { "" },
                t_got.saturating_duration_since(t_pop).as_secs_f64() * 1e3,
                t_got.saturating_duration_since(s.submitted).as_secs_f64() * 1e3,
                t_start.elapsed().as_secs_f64() * 1e3,
                q.pending.lock().len(),
                render::last_seq(0)
            );
        }
        if crate::sampler::active() && t_start.elapsed() >= crate::sampler::spike_threshold() {
            crate::sampler::spike(t_start, std::time::Instant::now(), format!("submission {processed} ({} DCBs{})", s.dcb.len(), if has_flip { ", flip" } else { "" }));
        }
        q.done.notify_all();
        let n = processed;
        if n <= 3 || n % 600 == 0 || REPORT_REQUEST.swap(false, Ordering::Relaxed) {
            // (The compute queues' renderer, `SOTC_CS_INST`: its rings' use,
            // for their sizes -- `resources::CS_INST_DEV_RING_SIZE`.)
            if render::cs_inst() {
                if let Some(r) = render::RENDERER_CS.lock().as_mut() {
                    let ((hp, hs), (dp, ds)) = r.ring_peaks();
                    crate::info!("compute renderer's rings since last report: host peak {} of {} MiB per segment, device peak {} of {} MiB", hp >> 20, hs >> 20, dp >> 20, ds >> 20);
                }
            }
            crate::info!(
                "recording workers, what an earlier chunk could not take from a later one's open batch: images uploaded again {}, mirror bindings left to guest memory {}; `later_fill`: bindings with its pages copied in again {} ({} pages; fills ahead of the batch {}, inside it {}), found copied in by the batch already {}, left to guest memory as read from the mirror in the batch already {}; overwrites over pages not current noted as copy-ins {}",
                render::LATER_BORN.load(Ordering::Relaxed),
                render::LATER_COPYINS.load(Ordering::Relaxed),
                render::LATER_FILL_STATS[0].load(Ordering::Relaxed),
                render::LATER_FILL_STATS[2].load(Ordering::Relaxed),
                render::LATER_FILL_STATS[3].load(Ordering::Relaxed),
                render::LATER_FILL_STATS[4].load(Ordering::Relaxed),
                render::LATER_FILL_STATS[1].load(Ordering::Relaxed),
                render::LATER_FILL_STATS[6].load(Ordering::Relaxed),
                render::LATER_FILL_STATS[5].load(Ordering::Relaxed)
            );
            crate::info!("gfx: submission {} done; busy {:.1}s of {:.1}s; queued {}; stats {:?}", n, busy.as_secs_f64(), started.elapsed().as_secs_f64(), q.pending.lock().len(), cp.stats);
            if let Some(r) = render::RENDERER.lock().as_mut() {
                let images = r.image_count();
                crate::info!("renderer: draws {} dispatches {} skipped {} images {} pipelines {}; write-backs skipped for reused memory {}; reused render targets sampled from guest memory {}; texture validations settled by edge pages {}; depth views: cropped copies {} ({} by compute), direct for texel loads {}; color shadows: copies {}, texel-load lookups {} ({} served by the target); visible-size targets (`tune rt_visible`): {} replaced ({} by an image there), {} not (surfaces differ), {} larger lookups, {} own-target copies", r.draws, r.dispatches, r.skipped, images, r.pipeline_count(), r.reused_skips(), r.reused_targets(), r.edge_skips(), render::DEPTH_VIEWS[0].load(std::sync::atomic::Ordering::Relaxed), render::DEPTH_VIEWS[2].load(std::sync::atomic::Ordering::Relaxed), render::DEPTH_VIEWS[1].load(std::sync::atomic::Ordering::Relaxed), render::SHADOW_VIEWS[0].load(std::sync::atomic::Ordering::Relaxed), render::SHADOW_VIEWS[1].load(std::sync::atomic::Ordering::Relaxed), render::SHADOW_VIEWS[2].load(std::sync::atomic::Ordering::Relaxed), render::VISIBLE_STATS[0].load(std::sync::atomic::Ordering::Relaxed), render::VISIBLE_STATS[1].load(std::sync::atomic::Ordering::Relaxed), render::VISIBLE_STATS[2].load(std::sync::atomic::Ordering::Relaxed), render::VISIBLE_STATS[3].load(std::sync::atomic::Ordering::Relaxed), render::VISIBLE_STATS[4].load(std::sync::atomic::Ordering::Relaxed));
                let ub = r.upload_bytes;
                crate::info!("buffer copies: written {} MiB, misaligned {} MiB, pending writes {} MiB, indices {} MiB; read-only copies reused {} times ({} MiB; {} made by an earlier batch); read-only copies into the BAR ring {} ({} MiB; {} to the host ring for want of room); index data from the mirror {} draws ({} MiB)", ub[0] >> 20, ub[1] >> 20, ub[2] >> 20, ub[3] >> 20, r.upload_reused.0, r.upload_reused.1 >> 20, r.upload_xreused, r.bar_uploads.0, r.bar_uploads.1 >> 20, r.bar_uploads.2, r.index_mirrored.0, r.index_mirrored.1 >> 20);
                crate::info!("render targets (de)tiled on the GPU: reloads {}, write-backs {}; linear images written back for CPU reads {} ({} on the CPU); textures detiled on the GPU {} (8-bit surfaces {}); ring-full retries {}; texture uploads staged in a buffer of their own {} ({} in a retry the ring could not take, all renderers)", r.gpu_remaps[0], r.gpu_remaps[1], r.readbacks()[0] + r.readbacks()[1], r.readbacks()[0], r.gpu_tex_uploads, render::GATHER8_UPLOADS.load(Ordering::Relaxed), r.ring_retries, r.own_staging, render::RETRY_OWN_STAGING.load(Ordering::Relaxed));
                let ((hp, hs), (dp, ds)) = r.ring_peaks();
                crate::info!(
                    "rings since last report: host peak {} of {} MiB per segment, device peak {} of {} MiB; written bindings in a buffer of their own (the device ring's segment too small or full in a retry) {} ({} MiB) so far",
                    hp >> 20,
                    hs >> 20,
                    dp >> 20,
                    ds >> 20,
                    render::DRING_OWN[0].load(Ordering::Relaxed),
                    render::DRING_OWN[1].load(Ordering::Relaxed) >> 20
                );
                let wk: Vec<String> = (2..render::MAX_INST)
                    .filter(|&i| render::WORKER_DRING_SEG[i].load(Ordering::Relaxed) != 0)
                    .map(|i| format!("{}: peak {} of {} MiB", i, render::WORKER_DRING_PEAKS[i].swap(0, Ordering::Relaxed) >> 20, render::WORKER_DRING_SEG[i].load(Ordering::Relaxed) >> 20))
                    .collect();
                if !wk.is_empty() {
                    crate::info!("recording workers' device rings since last report: {}", wk.join(", "));
                }
                let mips: Vec<String> = render::GPU_MIP_STAT_NAMES.iter().zip(render::GPU_MIP_STATS.iter()).map(|(n, v)| format!("{n} {}", v.load(Ordering::Relaxed))).collect();
                crate::info!("GPU mip-chain/BC texture path: {}; sources read from their host-ring copy (`tune detile_ring_src`) {}", mips.join(", "), render::DETILE_RING_SOURCES.load(Ordering::Relaxed));
                if crate::tune::get(crate::tune::FWD_VERIFY) != 0 {
                    let fv: [u64; 8] = std::array::from_fn(|i| render::FWD_VERIFIED[i].load(Ordering::Relaxed));
                    crate::info!("fwd_verify: ring copies of forwards against their source batch's write-back so far: `upload_late` ones {} matched, {} differed ({} holding guest memory's bytes), {} not checkable; ordinary ones {} matched, {} differed ({} holding guest memory's bytes), {} not checkable", fv[0], fv[1], fv[7], fv[2], fv[3], fv[4], fv[6], fv[5]);
                }
                let vols: Vec<String> = render::VOLUME_STAT_NAMES.iter().zip(render::VOLUME_STATS.iter()).map(|(n, v)| format!("{n} {}", v.load(Ordering::Relaxed))).collect();
                crate::info!("thick volume textures on the GPU (left to the CPU by reason): {} ({} MiB)", vols.join(", "), render::VOLUME_EDGE_BYTES.load(Ordering::Relaxed) >> 20);
                let (clean, dirty) = (r.mem().writes.clean, r.mem().writes.dirty);
                let lu: [u64; 5] = std::array::from_fn(|i| render::LAYER_UPLOADS[i].load(Ordering::Relaxed));
                crate::info!("texture validations: {clean} unwritten, {dirty} hashed ({} MiB hashed in total); array textures uploaded again in their written layers alone {} times ({} layers, {} MiB), on the GPU (`tune gpu_tex_layers`) {} times ({} layers)", r.hashed_bytes >> 20, lu[0], lu[1], lu[2] >> 20, lu[3], lu[4]);
                let hw: Vec<String> = ["first", "CPU writes", "GPU writes"].iter().zip(render::HASH_WHY.iter()).map(|(n, w)| format!("{n} {} ({} MiB)", w[0].swap(0, Ordering::Relaxed), w[1].swap(0, Ordering::Relaxed) >> 20)).collect();
                crate::info!("texture hashes since last report by reason: {}", hw.join(", "));
                let rw: Vec<String> = ["host", "device"].iter().zip(render::RESERVE_WHY.iter()).map(|(n, w)| format!("{n} ring {} (largest request {} KiB, {} with an empty batch)", w[0].swap(0, Ordering::Relaxed), w[1].swap(0, Ordering::Relaxed) >> 10, w[2].swap(0, Ordering::Relaxed))).collect();
                crate::info!("ring-full submissions since last report: {}", rw.join(", "));
                let cf: Vec<u64> = shaders::CONTROL_FLOW.iter().map(|c| c.load(Ordering::Relaxed)).collect();
                crate::info!("shader translations: {} straight-line, {} structured, {} as a dispatcher loop", cf[0], cf[1], cf[2]);
                if let Some((mib, n, copied, hits)) = r.vcache_stats() {
                    crate::info!("VRAM mirrors: {mib} MiB in {n} windows; {copied} MiB copied in; {hits} bindings served");
                }
                crate::info!("{}", r.map_sizes());
                crate::info!("{}", r.vram_report());
                crate::info!("{}", r.base_report());
                crate::info!("EVENT_WRITE types: {}", cp::event_type_counts());
                let k: Vec<u64> = render::SYNC_WAIT_KIND_NS.iter().map(|a| a.load(Ordering::Relaxed) / 1_000_000).collect();
                crate::info!("CP sync waits (ms, total): for eop actions {}, write-backs {}, huge in-place writes {}, in-place writes {}; CP writes behind in-place reads {}; virtual waits {}, in-batch waits {}, waits met by other queues' queued writes {}; label writes queued behind end-of-pipe writes {}", k[0], k[1], k[2], k[3], k[4], cp.stats.virtual_waits, cp.stats.inbatch_waits, cp.stats.cross_waits, cp::DEFERRED_WRITES.load(Ordering::Relaxed));
                let mut polls: Vec<(cp::PollKey, (u64, u64))> = cp::POLLS.lock().take().unwrap_or_default().into_iter().collect();
                polls.sort_by(|a, b| b.1.1.cmp(&a.1.1));
                let polls: Vec<String> = polls.iter().take(12).map(|((q, f, r, b, a), (n, us))| format!("q{q} func {f} ref {r:#x} {b:#x}->{a:#x}: {n}x {} ms", us / 1000)).collect();
                crate::info!("WAIT_REG_MEM polls over 0.5 ms since last report (queue, test, value before -> when met): {}", polls.join("; "));
                let cg: [u64; 8] = std::array::from_fn(|i| cp::CHAIN_GAPS[i].swap(0, Ordering::Relaxed));
                if cg[0] != 0 {
                    crate::info!(
                        "graphics CP waits over 0.5 ms after queuing a label write a compute queue was waiting for: {} ({:.2} ms each on average); its work between that write and the wait {:.2} ms on average (under 0.1 ms {}, 0.1-0.5 {}, 0.5-1 {}, 1-2 {}, longer {})",
                        cg[0],
                        cg[2] as f64 / 1e3 / cg[0] as f64,
                        cg[1] as f64 / 1e3 / cg[0] as f64,
                        cg[3],
                        cg[4],
                        cg[5],
                        cg[6],
                        cg[7]
                    );
                }
                let mut declines: Vec<(&str, u64)> = render::META_DECLINES.lock().take().unwrap_or_default().into_iter().collect();
                declines.sort_by(|a, b| b.1.cmp(&a.1));
                crate::info!(
                    "shader preparations synchronized with GPU writes: {} (pending pages read without an overlapping write, no synchronization: {}); scatter dispatches narrowed: {}; copy/fill kernels as image operations: {}; mirror copy-ins around the window's own writes: {}; DMA copies on the GPU through mirrors: {}; fast clears decided on the GPU: {} (left to the CPU since last report: {:?}; batches submitted for metadata the parked compute context wrote, `tune meta_parked`: {}; mirror windows made for metadata, `tune meta_window`: {})",
                    r.prepare_syncs,
                    render::GUARD_EXACT_SKIPS.load(Ordering::Relaxed),
                    r.scatters,
                    r.elided,
                    r.copyin_kept,
                    r.dma_mirror,
                    r.meta_gpu,
                    declines,
                    render::META_PARKED_SUBMITS.load(Ordering::Relaxed),
                    render::META_WINDOWS.load(Ordering::Relaxed)
                );
                wbprobe::report();
                lazywb::report();
                // (Buffer bindings by 16 MiB region since the last report.)
                if let Some(m) = render::BIND_REGIONS.lock().take() {
                    let mut v: Vec<(u64, (u64, u64))> = m.into_iter().collect();
                    v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
                    let per_us = render::TSC_PER_US.load(Ordering::Relaxed).max(1) as f64;
                    let total: u64 = v.iter().map(|x| x.1 .0).sum();
                    let top: Vec<String> = v.iter().take(12).map(|(k, (t, n))| format!("{:#x}: {n} x {:.2} us ({:.0}%)", k << 24, *t as f64 / per_us / *n as f64, 100.0 * *t as f64 / total.max(1) as f64)).collect();
                    crate::info!("buffer bindings by 16 MiB region since the last report ({} regions, {:.0} ms): {}", v.len(), total as f64 / per_us / 1e3, top.join(", "));
                }
                cpuwatch::report();
                crate::faulthost::report();
                vk::present::hidden_report();
                let mut sites: Vec<(u32, u64)> = render::FLUSH_SITES.lock().take().unwrap_or_default().into_iter().collect();
                sites.sort_by(|a, b| b.1.cmp(&a.1));
                crate::info!("synchronizing flushes by render.rs line (count; 100000+line: wait microseconds) since last report: {:?}", &sites[..sites.len().min(12)]);
                let mut cs: Vec<(u32, (u64, u64))> = cp::SYNC_SITES.lock().take().unwrap_or_default().into_iter().collect();
                cs.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
                let cs: Vec<String> = cs.iter().take(10).map(|(l, (n, us))| format!("cp.rs:{l} {n}x {}ms", us / 1000)).collect();
                crate::info!("CP memory accesses that waited for the GPU since last report: {}", cs.join(", "));
                let dd: Vec<String> = render::DMA_DECLINE_REASONS.iter().zip(render::DMA_DECLINED.iter()).map(|(n, v)| format!("{n} {}", v.load(Ordering::Relaxed))).collect();
                crate::info!("DMA_DATA copies left to the CP (total, by reason): {}", dd.join(", "));
                let mut b: Vec<(u32, u64)> = render::BARRIER_SITES.lock().take().unwrap_or_default().into_iter().collect();
                b.sort_by(|x, y| y.1.cmp(&x.1));
                crate::info!("full barriers by render.rs line since last report: {:?}", &b[..b.len().min(14)]);
                let (emitted, skipped) = std::mem::take(&mut r.hz_stats);
                let [args, unknown, conflict] = std::mem::take(&mut r.hz_reasons);
                let mut other: Vec<(u32, u64)> = std::mem::take(&mut r.hz_other_lines).into_iter().collect();
                other.sort_by(|x, y| y.1.cmp(&x.1));
                crate::info!("barriers before dispatches since last report: {emitted} emitted, {skipped} left out (no conflicting accesses; tune dispatch_hazards); needed for indirect arguments {args}, untracked resources {unknown}, conflicting accesses {conflict}, other unordered work by render.rs line {:?}", &other[..other.len().min(10)]);
                if render::perf_on() {
                    // (Whether the title synchronized between consecutive
                    // dispatches of a CP: GCN overlaps them otherwise.)
                    for (class, name) in [(0usize, "graphics"), (1, "compute")] {
                        let why: Vec<String> = ["indirect arguments", "untracked", "conflicts", "unordered work"]
                            .iter()
                            .enumerate()
                            .map(|(r, n)| {
                                let a = render::BARRIER_WHY[class][r][0].swap(0, Ordering::Relaxed);
                                let b = render::BARRIER_WHY[class][r][1].swap(0, Ordering::Relaxed);
                                format!("{n} {a} without / {b} with")
                            })
                            .collect();
                        let mut masks: Vec<(usize, u64, u64)> = (0..128).map(|m| (m, render::DISPATCH_SYNC[class][m].0.swap(0, Ordering::Relaxed), render::DISPATCH_SYNC[class][m].1.swap(0, Ordering::Relaxed))).filter(|e| e.1 != 0).collect();
                        masks.sort_by(|a, b| b.1.cmp(&a.1));
                        let ms: Vec<String> = masks.iter().take(8).map(|&(m, n, b)| format!("{m:#04x}: {n} ({b} behind a barrier)")).collect();
                        crate::info!("{name} dispatches by synchronizing packets since the previous dispatch (bits: 1 CS partial flush, 2 other events, 4 acquire, 8 wait, 16 release, 32 CP write, 64 draw): {}; barriers by reason, without / with title synchronization since: {}", ms.join(", "), why.join(", "));
                    }
                }
                if render::perf_on() {
                    let mut bs: Vec<((&str, u32), (u64, u64))> = render::BATCH_SITES.lock().take().unwrap_or_default().into_iter().collect();
                    bs.sort_by(|x, y| y.1 .0.cmp(&x.1 .0));
                    let bs: Vec<String> = bs.iter().take(12).map(|((f, l), (n, c))| format!("{f}:{l} {n}x ({:.1} cmds)", *c as f64 / *n as f64)).collect();
                    crate::info!("batches by closing call site since last report: {}", bs.join(", "));
                    let mut cs: Vec<((bool, u32), u64)> = cp::COMMIT_SITES.lock().take().unwrap_or_default().into_iter().collect();
                    cs.sort_by(|x, y| y.1.cmp(&x.1));
                    let cs: Vec<String> = cs.iter().take(12).map(|((g, l), n)| format!("{}cp.rs:{l} {n}x", if *g { "" } else { "compute " })).collect();
                    crate::info!("CP commits by call site since last report (each closes the batch): {}", cs.join(", "));
                    let mut up: Vec<(String, (u64, u64))> = render::UPLOAD_SITES.lock().take().unwrap_or_default().into_iter().collect();
                    up.sort_by(|x, y| y.1 .1.cmp(&x.1 .1));
                    let tu: [u64; 3] = std::array::from_fn(|i| render::TEX_UNLOCKS[i].swap(0, Ordering::Relaxed));
                    crate::info!(
                        "texture uploads since last report: {} textures, {} uploads, {} ms reading; without the shared state (`tune tex_unlocked`): {} hashes, {} reads, {} images replaced meanwhile",
                        up.len(),
                        up.iter().map(|x| x.1 .0).sum::<u64>(),
                        up.iter().map(|x| x.1 .1).sum::<u64>() / 1000,
                        tu[0],
                        tu[1],
                        tu[2]
                    );
                    for (s, (n, us)) in up.iter().take(8) {
                        crate::info!("  {n:5}x {:7.1} ms  {s}", *us as f64 / 1000.0);
                    }
                    for (name, m) in [
                        ("render targets made older than guest memory by buffer writes (writer, range, target)", &render::NEWER_SITES),
                        ("render-target reloads (target, at shader)", &render::RELOAD_SITES),
                        ("shader preparations that waited for pending GPU writes (reader, address, write)", &render::GUARD_SITES),
                        ("upload copies with forwards of pending GPU writes (read range, reader, write)", &render::FORWARD_SITES),
                    ] {
                        let mut v: Vec<(String, u64)> = m.lock().take().unwrap_or_default().into_iter().collect();
                        v.sort_by(|x, y| y.1.cmp(&x.1));
                        crate::info!("{name} since last report: {} kinds, {} total", v.len(), v.iter().map(|x| x.1).sum::<u64>());
                        for (s, n) in v.iter().take(12) {
                            crate::info!("  {n:6}x {s}");
                        }
                    }
                }
                if render::perf_on() {
                    // (Where renderer-lock holds first took the image state.)
                    let mut v: Vec<(u32, String)> = Vec::new();
                    for (i, a) in render::IMG_FIRST.iter().enumerate() {
                        let n = a.swap(0, Ordering::Relaxed);
                        if n != 0 {
                            let (class, line) = (i / render::IMG_FIRST_LINES, i % render::IMG_FIRST_LINES);
                            v.push((n, format!("{} render.rs:{line}{}", if class & 2 != 0 { "compute" } else { "graphics" }, if class & 1 != 0 { " (memory model held)" } else { "" })));
                        }
                    }
                    v.sort_by(|x, y| y.0.cmp(&x.0));
                    crate::info!("renderer-lock holds that took the image state, where they first took it, since last report: {} sites, {} holds", v.len(), v.iter().map(|x| x.0 as u64).sum::<u64>());
                    for (n, s) in v.iter().take(16) {
                        crate::info!("  {n:7}x {s}");
                    }
                }
                if render::gpu_profile_on() {
                    let prof = render::take_gpu_profile();
                    let total: u64 = prof.iter().map(|p| p.2).sum();
                    crate::info!("GPU profile since last report: {:.1} ms in {} timed operations", total as f64 / 1e6, prof.iter().map(|p| p.1).sum::<u64>());
                    // By kind: the label without its shader address.
                    let mut kinds: std::collections::HashMap<&str, (u64, u64)> = std::collections::HashMap::new();
                    for (label, n, ns) in &prof {
                        let e = kinds.entry(label.split(" 0x").next().unwrap_or(label)).or_default();
                        e.0 += n;
                        e.1 += ns;
                    }
                    let mut kinds: Vec<(&str, (u64, u64))> = kinds.into_iter().collect();
                    kinds.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
                    let kinds: Vec<String> = kinds.iter().map(|(k, (n, ns))| format!("{k} {:.1} ms ({n}x)", *ns as f64 / 1e6)).collect();
                    crate::info!("GPU profile by kind: {}", kinds.join(", "));
                    for (label, n, ns) in prof.iter().filter(|p| !p.0.starts_with("tail: ")).take(40) {
                        crate::info!("  {:9.2} ms {:6}x {:8.1} us  {}", *ns as f64 / 1e6, n, *ns as f64 / 1e3 / *n as f64, label);
                    }
                    // (Dispatches by queue: all, single-workgroup ones, those behind a full barrier.)
                    let mut by_q: std::collections::BTreeMap<String, [(u64, u64); 3]> = std::collections::BTreeMap::new();
                    for (label, n, ns) in prof.iter().map(|p| (p.0.trim_start_matches("tail: "), p.1, p.2)) {
                        let Some((q, rest)) = label.split_once(" cs ") else { continue };
                        let e = by_q.entry(q.to_string()).or_insert([(0, 0); 3]);
                        e[0].0 += n;
                        e[0].1 += ns;
                        if rest.contains(" 1 group") {
                            e[1].0 += n;
                            e[1].1 += ns;
                        }
                        if rest.contains("+barrier") {
                            e[2].0 += n;
                            e[2].1 += ns;
                        }
                    }
                    let qs: Vec<String> = by_q.iter().map(|(q, e)| format!("{q}: {} dispatches {:.1} ms (single-workgroup {} {:.1} ms, behind a full barrier {} {:.1} ms)", e[0].0, e[0].1 as f64 / 1e6, e[1].0, e[1].1 as f64 / 1e6, e[2].0, e[2].1 as f64 / 1e6)).collect();
                    crate::info!("GPU profile, dispatches by queue: {}", qs.join("; "));
                    let tail: Vec<&(String, u64, u64)> = prof.iter().filter(|p| p.0.starts_with("tail: ")).collect();
                    if !tail.is_empty() {
                        crate::info!("GPU profile of frames' last batches: {:.1} ms in {} timed operations", tail.iter().map(|p| p.2).sum::<u64>() as f64 / 1e6, tail.iter().map(|p| p.1).sum::<u64>());
                        for (label, n, ns) in tail.iter().take(15).map(|p| (&p.0, p.1, p.2)) {
                            crate::info!("  {:9.2} ms {:6}x {:8.1} us  {}", ns as f64 / 1e6, n, ns as f64 / 1e3 / n as f64, label);
                        }
                    }
                    // (The first submissions after each flip, apart.)
                    for k in 1..=6 {
                        let tag = format!("after flip {k}: ");
                        let part: Vec<&(String, u64, u64)> = prof.iter().filter(|p| p.0.starts_with(&tag)).collect();
                        if part.is_empty() {
                            continue;
                        }
                        crate::info!("GPU profile of the {k}. submissions after a flip: {:.1} ms in {} timed operations", part.iter().map(|p| p.2).sum::<u64>() as f64 / 1e6, part.iter().map(|p| p.1).sum::<u64>());
                        for (label, n, ns) in part.iter().take(6).map(|p| (&p.0, p.1, p.2)) {
                            crate::info!("  {:9.2} ms {:6}x {:8.1} us  {}", ns as f64 / 1e6, n, ns as f64 / 1e3 / n as f64, label);
                        }
                    }
                }
                for (m, c) in r.top_reports(6) {
                    crate::info!("  {c:>8} x {}", m.chars().take(160).collect::<String>());
                }
                let parts: Vec<String> = render::PROF_NAMES.iter().zip(r.prof.iter()).map(|(n, d)| format!("{n} {:.2}s", d.as_secs_f64())).collect();
                crate::info!("renderer time: {}", parts.join(", "));
                let pc = |i: usize| (render::PIPE_CREATES[i].0.load(Ordering::Relaxed), render::PIPE_CREATES[i].1.load(Ordering::Relaxed) as f64 / 1e9);
                let (g, c) = (pc(0), pc(1));
                crate::info!(
                    "pipelines created so far: graphics {} ({:.2} s), compute {} ({:.2} s); by compile workers {} ({:.2} s); draws left out while their pipeline compiled (new_shaders skip) {}",
                    g.0,
                    g.1,
                    c.0,
                    c.1,
                    pcompile::DONE.load(Ordering::Relaxed),
                    pcompile::BUSY_NS.load(Ordering::Relaxed) as f64 / 1e9,
                    render::SKIPPED_DRAWS.load(Ordering::Relaxed)
                );
                let a: [u64; 12] = std::array::from_fn(|i| render::AHEAD_STATS[i].load(Ordering::Relaxed));
                crate::info!(
                    "pipelines started ahead by the prepare thread: graphics {} (CP took {}, made {} itself, {} with a different key), compute {} (took {}; made itself for {} direct and {} indirect dispatches of the graphics queue, {} of the compute queues); {} dropped for the CP's; {} compiled when taken, taken {:.1} ms after queueing on average",
                    a[0],
                    a[2],
                    a[4],
                    a[6],
                    a[1],
                    a[3],
                    a[5],
                    a[8],
                    a[9],
                    a[7],
                    a[10],
                    a[11] as f64 / 1e3 / (a[2] + a[3]).max(1) as f64
                );
                if shaders::compile_probe() {
                    let (l0, l1) = shaders::probe_labels();
                    let p: Vec<String> = (0..2)
                        .map(|k| {
                            let v: [u64; 4] = std::array::from_fn(|i| render::COMPILE_PROBE[k][i].load(Ordering::Relaxed));
                            format!("{} {} pipelines {:.2} s as used, {:.2} s {l0}, {:.2} s {l1}", ["graphics", "compute"][k], v[0], v[1] as f64 / 1e9, v[2] as f64 / 1e9, v[3] as f64 / 1e9)
                        })
                        .collect();
                    crate::info!("compile probe: {}", p.join("; "));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Compute rings

pub fn map_compute_queue(pipe: u32, queue: u32, base: u64, size_dw: u32, read_ptr: u64) -> i32 {
    if pipe > 6 || queue > 7 || base == 0 || size_dw == 0 || !size_dw.is_power_of_two() {
        return 0x8026_0001u32 as i32;
    }
    let vq = (pipe * 8 + queue + 1) as usize;
    let name = format!("GPU-acb{pipe}.{queue}");
    let mut cp = CommandProcessor::new(&name);
    cp.queue = vq;
    cp.nonblocking = true;
    let cq: &'static ComputeQueue = Box::leak(Box::new(ComputeQueue {
        ring: Mutex::new(ComputeRing { base, size_dw, read_ptr_addr: read_ptr, read_dw: 0, pending_to: None, pending_clock: 0, rung_to: 0, rung: 0, done: 0 }),
        cv: Condvar::new(),
        exec: Mutex::new(QueueExec { cp, hooks: render::VkHooks { fallback: NullRenderer { logged: 0, gfx: false }, declined: None, follow: None }, run: None }),
        ahead: csahead::Ahead::default(),
    }));
    {
        let mut c = COMPUTE.lock();
        if c.len() <= vq {
            c.resize(vq + 1, None);
        }
        c[vq] = Some(cq);
        CQ_PTRS[vq].store(cq as *const ComputeQueue as *mut ComputeQueue, Ordering::Release);
        CQ_MAX.fetch_max(vq + 1, Ordering::AcqRel);
    }
    let tname = name.clone();
    crate::thread::spawn_host(&name, 8 << 20, Box::new(move || compute_thread(cq, tname, vq))).expect("compute thread");
    crate::info!("compute queue pipe {pipe} queue {queue} ring {base:#x} ({size_dw} dw) rptr {read_ptr:#x} -> vqueue {vq}");
    vq as i32
}

pub fn ding_dong(vq: u32, next_dw: u32) {
    // (A frame replay may hold the title here: `replay`.)
    replay::hold();
    if std::env::var_os("SOTC_COMPUTE_LOG").is_some() {
        crate::info!("DingDong vq {vq} -> {next_dw:#x}");
    }
    if crate::tune::get(crate::tune::SUB_TRACE) > 0 {
        crate::info!("sub_trace: compute queue {vq} rung to {next_dw:#x}");
    }
    let c = COMPUTE.lock().get(vq as usize).copied().flatten();
    match c {
        Some(cq) => {
            {
                let mut r = cq.ring.lock();
                r.pending_to = Some(next_dw);
                r.pending_clock = clock_tick(1);
                let to = next_dw & (r.size_dw - 1);
                r.rung += (to.wrapping_sub(r.rung_to) & (r.size_dw - 1)) as u64;
                r.rung_to = to;
            }
            DOORBELLS.fetch_add(1, Ordering::Relaxed);
            cq.cv.notify_one();
            // (`cs_on_gfx` 3: the compute service thread sleeps on the label
            // generation; so does `serve_compute_idle`.)
            if crate::tune::get(crate::tune::CS_ON_GFX) == 3 || GFX_STARVED.load(Ordering::Relaxed) {
                render::labels_changed();
            }
        }
        None => crate::error!("sceGnmDingDong on unmapped vqueue {vq}"),
    }
}

/// A frame replay's request to the graphics CP (`replay`), queued behind
/// its work.
pub fn gfx_ctl(c: replay::CpCtl) {
    let q = gfx_queue();
    let mut g = q.pending.lock();
    g.push_back(Submission { dcb: Vec::new(), ccb: Vec::new(), flip: None, captured: Default::default(), submitted: std::time::Instant::now(), prep: None, clock: 0, ctl: Some(c), jitter: 0 });
    q.cv.notify_one();
}

/// The graphics CP has nothing queued and waits for the title.
pub fn gfx_idle() -> bool {
    let q = gfx_queue();
    let g = q.pending.lock();
    g.is_empty() && GFX_STARVED.load(Ordering::Acquire)
}

/// A replayed frame's graphics submission (`replay`): queued as the
/// title's are, without a flip, the hold or back-pressure.
pub fn submit_replayed(dcb: &[(u64, u32)], ccb: &[(u64, u32)]) {
    let mut s = Submission { dcb: dcb.to_vec(), ccb: ccb.to_vec(), flip: None, captured: Default::default(), submitted: std::time::Instant::now(), prep: None, clock: clock_tick(0), ctl: None, jitter: upscale::capture() };
    if pm4_capture() || pm4_check() {
        let roots: Vec<(u64, u32)> = s.dcb.iter().chain(s.ccb.iter()).copied().filter(|&(a, n)| a != 0 && n != 0).collect();
        s.captured = std::sync::Arc::new(cp::capture(&roots));
    }
    let q = gfx_queue();
    SUBMITS.fetch_add(1, Ordering::Relaxed);
    let mut g = q.pending.lock();
    let decode = crate::tune::get(crate::tune::DECODED_CP) != 0;
    if decode || crate::tune::get(crate::tune::PREP_AHEAD) != 0 || prepahead::started() {
        let exec = if pm4_capture() { s.captured.clone() } else { std::sync::Arc::new(cp::Captured::new()) };
        s.prep = Some(prepahead::submit(&s.dcb, &s.ccb, exec, decode, crate::tune::get(crate::tune::PREP_EARLY) != 0));
    }
    g.push_back(s);
    q.cv.notify_one();
}

/// Each mapped compute queue's ring position (`replay`): the dword its
/// command processor has executed up to.
pub fn compute_positions() -> Vec<(usize, u32)> {
    let c = COMPUTE.lock();
    c.iter().enumerate().filter_map(|(vq, q)| q.map(|q| (vq, q.ring.lock().read_dw))).collect()
}

/// The compute queues' command processor states saved for a replayed
/// frame, per slot and queue.
static SAVED_CS: Mutex<[Vec<Option<Box<cp::CpSnap>>>; 2]> = Mutex::new([Vec::new(), Vec::new()]);

/// Saves or restores (`save`) every mapped compute queue's command
/// processor state in slot `i` (`replay`; the queues idle). A restore also
/// starts its preparation ahead over (`csahead`).
pub fn compute_states(i: usize, save: bool) {
    let c: Vec<Option<&'static ComputeQueue>> = COMPUTE.lock().clone();
    let mut saved = SAVED_CS.lock();
    if save {
        saved[i] = (0..c.len()).map(|_| None).collect();
    }
    for (vq, q) in c.iter().enumerate() {
        let Some(q) = q else { continue };
        let mut ex = q.exec.lock();
        if save {
            saved[i][vq] = Some(Box::new(ex.cp.snapshot()));
        } else if let Some(snap) = saved[i].get(vq).and_then(|x| x.as_ref()) {
            ex.cp.restore(snap);
            ex.hooks.follow = None;
            q.ahead.reset();
        }
    }
}

fn compute_queue(vq: usize) -> Option<&'static ComputeQueue> {
    COMPUTE.lock().get(vq).copied().flatten()
}

/// Compute ring `vq`'s range [f, t) (dwords, wrapping) as guest (address,
/// bytes) pieces.
pub fn ring_pieces(vq: usize, f: u32, t: u32) -> Vec<(u64, u64)> {
    let Some(q) = compute_queue(vq) else { return Vec::new() };
    let (base, size) = {
        let r = q.ring.lock();
        (r.base, r.size_dw)
    };
    if f == t {
        Vec::new()
    } else if f < t {
        vec![(base + f as u64 * 4, (t - f) as u64 * 4)]
    } else {
        let mut v = vec![(base + f as u64 * 4, (size - f) as u64 * 4)];
        if t > 0 {
            v.push((base, t as u64 * 4));
        }
        v
    }
}

/// Dwords in compute ring `vq`'s range [f, t).
pub fn ring_span(vq: usize, f: u32, t: u32) -> u32 {
    compute_queue(vq).map_or(0, |q| t.wrapping_sub(f) & (q.ring.lock().size_dw - 1))
}

/// Rings compute ring `vq`'s range [f, t) again (`replay`): its position
/// back to `f`, then a doorbell to `t`.
pub fn ring_again(vq: usize, f: u32, t: u32) {
    let Some(q) = compute_queue(vq) else { return };
    {
        let mut r = q.ring.lock();
        r.read_dw = f;
        r.pending_to = Some(t);
        r.pending_clock = clock_tick(1);
        r.rung += (t.wrapping_sub(f) & (r.size_dw - 1)) as u64;
        r.rung_to = t;
        if r.read_ptr_addr != 0 {
            unsafe { std::ptr::write_volatile(r.read_ptr_addr as *mut u32, f) };
        }
    }
    DOORBELLS.fetch_add(1, Ordering::Relaxed);
    q.cv.notify_one();
    if crate::tune::get(crate::tune::CS_ON_GFX) == 3 {
        render::labels_changed();
    }
}

/// The compute rings' positions at a replayed frame's end again (`replay`).
pub fn ring_positions_restore(ranges: &[(usize, u32, u32)]) {
    for &(vq, _, t) in ranges {
        let Some(q) = compute_queue(vq) else { continue };
        let mut r = q.ring.lock();
        r.read_dw = t;
        if r.read_ptr_addr != 0 {
            unsafe { std::ptr::write_volatile(r.read_ptr_addr as *mut u32, t) };
        }
    }
}

/// Whether every mapped compute queue is idle: its ring executed and no
/// newer work rung (`render::try_early_eop`).
pub fn compute_queues_idle() -> bool {
    let c = COMPUTE.lock();
    c.iter().enumerate().all(|(vq, q)| match q {
        None => true,
        Some(q) => (QPHASE[vq & 63].load(Ordering::Relaxed) >> 56) as u8 == phase::IDLE && q.ring.lock().pending_to.is_none(),
    })
}

fn compute_thread(cq: &'static ComputeQueue, name: String, vq: usize) {
    crate::log::set_thread_name(&name);
    crate::thread::raise_priority();
    loop {
        // (`tune cs_prep_ahead`: what was rung, through the queue's dry run
        // first -- its dispatches prepared while the graphics CP runs the
        // queue; 2: the registers followed only.)
        let ahead = crate::tune::get(crate::tune::CS_PREP_AHEAD);
        if ahead != 0 {
            let (base, size, to, rung, done) = {
                let r = cq.ring.lock();
                (r.base, r.size_dw, r.rung_to, r.rung, r.done)
            };
            // (Behind the queue's CP: its registers, taken while it is
            // between ranges - at its read position.)
            let resync = || {
                let ex = cq.exec.try_lock()?;
                if ex.run.is_some() {
                    return None;
                }
                let r = cq.ring.lock();
                Some((ex.cp.regs.clone(), r.read_dw, r.done))
            };
            csahead::run(&cq.ahead, vq, base, size, to, rung, done, (ahead == 1 || ahead == 3) && gfx_services_compute(), resync);
        }
        // (`tune cs_on_gfx`: while the graphics CP runs the compute queues,
        // this thread leaves the queue to it - woken by a doorbell, by the
        // graphics CP going idle, or after `cs_defer_us` to look again.)
        if gfx_services_compute() {
            // (Without work under way or rung, until a doorbell or the
            // hand-back; with it, also to step in should the graphics CP stop
            // looking - blocked in a GPU wait.)
            let busy = cq.exec.try_lock().is_none_or(|e| e.run.is_some());
            let defer = std::time::Duration::from_micros(crate::tune::get(crate::tune::CS_DEFER_US).max(1) as u64);
            let mut r = cq.ring.lock();
            if busy || r.pending_to.is_some() {
                let _ = cq.cv.wait_for(&mut r, defer);
            } else {
                cq.cv.wait(&mut r);
            }
            continue;
        }
        let seen = render::label_gen();
        // (Paused for the graphics CP once it looks for compute work again.)
        // (`tune cs_stop_every`: how often this thread looks whether the
        // graphics CP is back - each dispatch it records takes the renderer
        // lock.)
        let every = crate::tune::get(crate::tune::CS_STOP_EVERY).clamp(1, 1 << 16) as u32;
        // (`timeline`: this thread's run of the queue, when it ran packets.)
        let tl = timeline::mark();
        let mut ex = cq.exec.lock();
        let before = ex.cp.stats.packets;
        let p = advance(cq, vq, &mut ex, &mut gfx_services_compute, every);
        let ran = ex.cp.stats.packets - before;
        drop(ex);
        if ran > 0 {
            timeline::end("gpu-acb", tl, || format!("queue run: vq {vq}, {ran} packets"));
        }
        match p {
            Progress::Done | Progress::Paused => {}
            // (A memory wait: retried once labels change or after 100 us -
            // the title's CPU writes are seen by polling.)
            Progress::Blocked => {
                render::wait_labels(seen, std::time::Duration::from_micros(100));
            }
            Progress::Idle => {
                if crate::tune::get(crate::tune::EARLY_EOP) != 0 && cq.ring.lock().pending_to.is_none() {
                    render::try_early_eop();
                }
                let mut r = cq.ring.lock();
                while r.pending_to.is_none() {
                    cq.cv.wait(&mut r);
                }
            }
        }
    }
}

fn report_once(msg: &str) {
    static SEEN: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
    let mut g = SEEN.lock();
    if g.get_or_insert_with(Default::default).insert(msg.to_string()) {
        crate::error!("shader: {msg}");
    }
}

/// Debug (SOTC_POOL_WATCH=<hex address>): every 30 flips, logs the status words
/// of a title command-chunk pool (object layout: +8 chunk qwords, +0x10 chunk
/// count, +0x18 base; status = last qword of each chunk, 0 = free).
/// Debug: number of buffer executions (top-level or indirect) that started
/// inside the watched pool's memory, and on the compute queue.
pub static POOL_EXEC: AtomicU64 = AtomicU64::new(0);
pub static POOL_EXEC_COMPUTE: AtomicU64 = AtomicU64::new(0);
static POOL_RANGE: Mutex<(u64, u64)> = Mutex::new((0, 0));

pub fn note_exec(addr: u64, compute: bool) {
    let (lo, hi) = *POOL_RANGE.lock();
    if addr >= lo && addr < hi {
        POOL_EXEC.fetch_add(1, Ordering::Relaxed);
        if compute {
            POOL_EXEC_COMPUTE.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn pool_watch(tick: u64) {
    static ADDR: OnceLock<Option<u64>> = OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
    let Some(pool) = *ADDR.get_or_init(|| std::env::var("SOTC_POOL_WATCH").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())) else { return };
    let frame = FRAMES.load(Ordering::Relaxed);
    let queued = GFX.get().map(|q| q.pending.lock().len()).unwrap_or(0);
    let ph = PHASE.load(Ordering::Relaxed);
    let rd = |a: u64| -> Option<u64> {
        let mut b = [0u8; 8];
        resources::copy_from_guest(&mut b, a);
        Some(u64::from_le_bytes(b))
    };
    let (Some(qw), Some(n), Some(base)) = (rd(pool + 8), rd(pool + 0x10), rd(pool + 0x18)) else { return };
    if n == 0 || n > 4096 || qw == 0 {
        return;
    }
    *POOL_RANGE.lock() = (base, base + n * qw * 8);
    let mut counts = [0u32; 4];
    for i in 0..n {
        let st = rd(base + (i * qw + qw - 1) * 8).unwrap_or(9);
        counts[(st.min(3)) as usize] += 1;
    }
    // Log on change (or every 5 s).
    let sig = (counts[0] as u64) | ((counts[2] as u64) << 16) | ((queued as u64) << 32);
    if LAST.swap(sig, Ordering::Relaxed) != sig || tick % 50 == 0 {
        crate::info!(
            "pool {pool:#x} flip {frame}: free {} claimed {} submitted {} other {} | executed {} (compute {}) | gfx queue {queued}, phase {}, progress {}",
            counts[0], counts[1], counts[2], counts[3],
            POOL_EXEC.load(Ordering::Relaxed),
            POOL_EXEC_COMPUTE.load(Ordering::Relaxed),
            phase::NAMES.get((ph >> 56) as usize).copied().unwrap_or("?"),
            PROGRESS.load(Ordering::Relaxed)
        );
    }
}

/// Draws, dispatches and skipped draws recorded for each of the last flips
/// (logged with screenshots: a frame missing scenery with far fewer draws
/// was culled by the title, with the usual count by the renderer).
static FRAME_LOG: Mutex<(VecDeque<(u64, [u64; 3])>, [u64; 3])> = Mutex::new((VecDeque::new(), [0; 3]));

fn note_frame(flip: u64, now: [u64; 3]) {
    let mut g = FRAME_LOG.lock();
    let prev = g.1;
    g.1 = now;
    g.0.push_back((flip, [now[0] - prev[0], now[1] - prev[1], now[2] - prev[2]]));
    if g.0.len() > 8 {
        g.0.pop_front();
    }
}

/// The last frames as "flip:draws/dispatches/skipped", oldest first.
pub fn recent_frames() -> String {
    let v: Vec<String> = FRAME_LOG.lock().0.iter().map(|(f, c)| format!("{f}:{}/{}/{}", c[0], c[1], c[2])).collect();
    v.join(" ")
}

#[derive(Clone, Copy)]
struct PerfSnap {
    frames: u64,
    draws: u64,
    dispatches: u64,
    flushes: [u64; 6],
    uploads: u64,
    hashed: u64,
    prof: [std::time::Duration; 7],
    gpu_busy_ns: u64,
    gpu_exec_ns: u64,
    sync_wait_ns: u64,
    barriers: u64,
    passes: u64,
    harvests: u64,
    harvest_pages: u64,
    harvest_ns: u64,
    ww_cached: u64,
    cpu_epochs: u64,
    gfx_cpu: u64,
    proc_cpu: u64,
    batches: u64,
    dprof: [u64; 8],
    dprof_draws: u64,
    cprof: [[u64; 7]; 2],
    cprof_n: [u64; 2],
    target_hits: (u64, u64),
    desc_template_uses: (u64, u64),
    tex_path_hits: (u64, u64),
    tex_memo_hits: u64,
    dsub: [u64; 6],
    bsub: [u64; 11],
    bcnt: [u64; 11],
    image_reuse: (u64, u64),
    pro_ops: u64,
    pro_barriers: u64,
    tsc: u64,
}

/// The process's CPU time (all threads, user + kernel) in 100 ns units.
fn process_cpu_100ns() -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut c, mut e, mut k, mut u) = (z, z, z, z);
    if unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) } == 0 {
        return 0;
    }
    let ft = |f: FILETIME| ((f.dwHighDateTime as u64) << 32) | f.dwLowDateTime as u64;
    ft(k) + ft(u)
}

/// A dependent chain of `8 * iters` 64-bit register adds: one cycle each on
/// every x86-64 core, the clock probes' yardstick. (Until 2026-11-14 the
/// probes timed a multiply-rotate chain in Rust, assumed 4 cycles a step; it
/// compiles to `imul` + `shld` here, 4 cycles on the laptop's Intel but 5 on
/// the desktop's Zen 3, whose readings were 4/5 of its clock: 3.5-3.65 GHz
/// shown for ~4.4-4.6 GHz, checked against add and imul chains in assembly.)
#[inline(never)]
pub(crate) fn add_chain(iters: u64) {
    let mut x: u64 = 1;
    let mut n = iters.max(1);
    // SAFETY: registers only; no memory or stack use.
    unsafe {
        core::arch::asm!(
            "2:",
            "add {x}, {y}",
            "add {x}, {y}",
            "add {x}, {y}",
            "add {x}, {y}",
            "add {x}, {y}",
            "add {x}, {y}",
            "add {x}, {y}",
            "add {x}, {y}",
            "dec {n}",
            "jnz 2b",
            x = inout(reg) x,
            y = in(reg) 3u64,
            n = inout(reg) n,
            options(nomem, nostack),
        );
    }
    std::hint::black_box((x, n));
}

/// Debug (SOTC_PERF=1): the clock the cores run at, in MHz, from a dependent
/// chain of adds (`add_chain`, one cycle each) timed by this thread's own
/// cycle counter (time-stamp counter ticks, `tsc_hz`, while it runs:
/// preemption does not count; the shortest of three runs). The host's power
/// management moves it within and between runs: compare per-unit costs at
/// similar clocks.
fn clock_probe_mhz(tsc_hz: f64) -> f64 {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    const ITERS: u64 = 50_000;
    let mut best = u64::MAX;
    for _ in 0..3 {
        let (mut c0, mut c1) = (0u64, 0u64);
        unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c0) };
        add_chain(ITERS);
        unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c1) };
        best = best.min(c1.saturating_sub(c0).max(1));
    }
    (ITERS * 8) as f64 * tsc_hz / best as f64 / 1e6
}

/// Debug (SOTC_PERF=1): per-second GPU-thread activity.
fn perf_log(prev: &mut Option<PerfSnap>) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("SOTC_PERF").is_some()) {
        return;
    }
    let Some(mut g) = render::RENDERER.try_lock_for(std::time::Duration::from_millis(200)) else { return };
    let Some(r) = g.as_mut() else { return };
    let mut now = PerfSnap {
        frames: FRAMES.load(Ordering::Relaxed),
        draws: r.draws,
        dispatches: r.dispatches,
        flushes: r.flushes,
        uploads: r.uploads,
        hashed: r.hashed_bytes,
        prof: r.prof,
        gpu_busy_ns: render::GPU_BUSY_NS.load(Ordering::Relaxed),
        gpu_exec_ns: render::GPU_EXEC_NS.load(Ordering::Relaxed),
        sync_wait_ns: render::SYNC_WAIT_NS.load(Ordering::Relaxed),
        barriers: render::BARRIERS.load(Ordering::Relaxed),
        passes: render::PASS_BEGINS.load(Ordering::Relaxed),
        harvests: crate::mem::HARVESTS.load(Ordering::Relaxed),
        harvest_pages: crate::mem::HARVEST_PAGES.load(Ordering::Relaxed),
        harvest_ns: crate::mem::HARVEST_NS.load(Ordering::Relaxed),
        ww_cached: r.mem().writes.cached,
        cpu_epochs: CPU_EPOCH.load(Ordering::Relaxed),
        gfx_cpu: GFX_CPU_100NS.load(Ordering::Relaxed),
        proc_cpu: process_cpu_100ns(),
        batches: r.last_seq,
        dprof: r.dprof,
        dprof_draws: r.dprof_draws,
        cprof: r.cprof,
        cprof_n: r.cprof_n,
        target_hits: r.target_hits,
        desc_template_uses: r.desc_template_uses,
        tex_path_hits: r.tex_path_hits,
        tex_memo_hits: r.tex_memo_hits,
        dsub: r.dsub,
        bsub: r.bsub,
        bcnt: r.bcnt,
        image_reuse: r.image_reuse,
        pro_ops: r.pro_ops,
        pro_barriers: render::PRO_BARRIERS.load(Ordering::Relaxed),
        tsc: unsafe { core::arch::x86_64::_rdtsc() },
    };
    // (The compute queues' renderer, `cs_inst`: its counters added - its lock
    // taken after the graphics renderer's is released; batches counted over
    // both.)
    drop(g);
    if render::cs_inst() {
        if let Some(c) = render::RENDERER_CS.try_lock_for(std::time::Duration::from_millis(200)).as_mut().and_then(|g| g.as_mut()) {
            now.draws += c.draws;
            now.dispatches += c.dispatches;
            now.uploads += c.uploads;
            now.hashed += c.hashed_bytes;
            now.dprof_draws += c.dprof_draws;
            now.pro_ops += c.pro_ops;
            for i in 0..6 {
                now.flushes[i] += c.flushes[i];
                now.dsub[i] += c.dsub[i];
            }
            for i in 0..7 {
                now.prof[i] += c.prof[i];
            }
            for i in 0..8 {
                now.dprof[i] += c.dprof[i];
            }
            for k in 0..2 {
                now.cprof_n[k] += c.cprof_n[k];
                for i in 0..7 {
                    now.cprof[k][i] += c.cprof[k][i];
                }
            }
            for i in 0..11 {
                now.bsub[i] += c.bsub[i];
                now.bcnt[i] += c.bcnt[i];
            }
            now.tex_memo_hits += c.tex_memo_hits;
            for (a, b) in [(&mut now.target_hits, c.target_hits), (&mut now.desc_template_uses, c.desc_template_uses), (&mut now.tex_path_hits, c.tex_path_hits), (&mut now.image_reuse, c.image_reuse)] {
                a.0 += b.0;
                a.1 += b.1;
            }
        }
        now.batches = render::submitted_seq();
    }
    if let Some(p) = prev {
        let fl: Vec<String> = render::FLUSH_REASONS.iter().zip(now.flushes.iter().zip(p.flushes.iter())).filter(|(_, (a, b))| a != b).map(|(n, (a, b))| format!("{n} {}", a - b)).collect();
        let pr: Vec<String> = render::PROF_NAMES.iter().zip(now.prof.iter().zip(p.prof.iter())).map(|(n, (a, b))| format!("{n} {}ms", (*a - *b).as_millis())).collect();
        let vram = vk::try_ctx().and_then(|c| c.vram()).map(|(u, b)| format!(" | vram {}/{} MiB", u >> 20, b >> 20)).unwrap_or_default();
        // Pipelines created this second (compiles on cache misses).
        let made = render::PIPELINES_MADE.swap(0, Ordering::Relaxed);
        let pns = render::PIPELINE_NS.swap(0, Ordering::Relaxed);
        let slowest = render::PIPELINE_SLOWEST.lock().take();
        let cw: [u64; 2] = std::array::from_fn(|i| rec::COMPILE_WAITS[i].swap(0, Ordering::Relaxed));
        let vram = format!("{vram} | pipelines {made} in {} ms, found ready {}, recorder waits for compiles {} ({} ms; compiled them itself {}, burst workers compiled {})", pns / 1_000_000, manifest::READY_TAKEN.swap(0, Ordering::Relaxed), cw[0], cw[1] / 1_000_000, pcompile::HELPED.swap(0, Ordering::Relaxed), pcompile::BURST_DONE.swap(0, Ordering::Relaxed));
        if let Some((ns, what)) = slowest.filter(|s| s.0 >= 500_000_000) {
            crate::info!("slow pipeline creation: {} ms ({what})", ns / 1_000_000);
        }
        // Draw phases in µs per draw (time-stamp counter, rate from this
        // second's wall time).
        static LAST_T: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let now_t = std::time::Instant::now();
        let secs = LAST_T.lock().replace(now_t).map_or(1.0, |t| now_t.duration_since(t).as_secs_f64().max(1e-3));
        let hz = now.tsc.wrapping_sub(p.tsc) as f64 / secs;
        render::TSC_PER_US.store((hz / 1e6) as u64, Ordering::Relaxed);
        let nd = now.dprof_draws.saturating_sub(p.dprof_draws).max(1) as f64;
        let ph: Vec<String> = render::DRAW_PHASES.iter().enumerate().map(|(i, n)| format!("{n} {:.1}", now.dprof[i].wrapping_sub(p.dprof[i]) as f64 / hz * 1e6 / nd)).collect();
        let ds: Vec<String> = render::DESC_PARTS.iter().enumerate().map(|(i, n)| format!("{n} {:.1}", now.dsub[i].wrapping_sub(p.dsub[i]) as f64 / hz * 1e6 / nd)).collect();
        crate::info!("draw µs/draw: {}; descriptor parts (all commands, per draw): {}", ph.join(", "), ds.join(", "));
        let cs: Vec<String> = [(0usize, "graphics"), (1, "compute")]
            .iter()
            .map(|&(c, name)| {
                let n = now.cprof_n[c].saturating_sub(p.cprof_n[c]).max(1) as f64;
                let parts: Vec<String> = render::DISPATCH_PHASES.iter().enumerate().map(|(i, ph)| format!("{ph} {:.1}", now.cprof[c][i].wrapping_sub(p.cprof[c][i]) as f64 / hz * 1e6 / n)).collect();
                format!("{name} ({}/s) {}", now.cprof_n[c] - p.cprof_n[c], parts.join(", "))
            })
            .collect();
        let rep: Vec<String> = (0..2)
            .map(|c| {
                let n: [u64; 4] = std::array::from_fn(|k| render::DISPATCH_REPEATS[c][k].swap(0, Ordering::Relaxed));
                let same_sgprs = render::DISPATCH_SAME_SGPRS[c].swap(0, Ordering::Relaxed);
                format!("{} of {}: same shader {} (one resource differs {}, none {}, also the same SGPR data {same_sgprs})", ["graphics", "compute"][c], n.iter().sum::<u64>(), n[1] + n[2] + n[3], n[2], n[3])
            })
            .collect();
        // (`shader_stats`: the shaders whose dispatches repeat the bindings
        // of the one before them most.)
        if let Some(m) = render::DISPATCH_REPEAT_SHADERS.lock().take() {
            let mut v: Vec<((usize, u64), [u64; 5])> = m.into_iter().collect();
            v.sort_by(|a, b| (b.1[1] + b.1[2]).cmp(&(a.1[1] + a.1[2])));
            let top: Vec<String> = v
                .iter()
                .take(12)
                .map(|((c, a), e)| format!("{} {a:#x}: {} dispatches, all the same {}, one differs {}, of those with written buffers {}, {:.1} resources", ["gfx cs", "acb cs"][*c], e[0], e[1], e[2], e[3], e[4] as f64 / e[0].max(1) as f64))
                .collect();
            crate::info!("dispatches repeating the bindings before them, by shader: {}", top.join("; "));
        }
        let refused: Vec<String> = render::CPU_COPY_REFUSED.iter().zip(render::CPU_COPY_REFUSED_NAMES).filter_map(|(a, n)| Some(a.swap(0, Ordering::Relaxed)).filter(|&v| v > 0).map(|v| format!("{n} {v}"))).collect();
        crate::info!("dispatch µs/dispatch by queue: {}; binding what the dispatch before them bound: {}; engine copies done in guest memory by the CPU {} (those of 1 KiB or more left to the GPU: {})", cs.join("; "), rep.join(", "), render::CPU_COPIES.swap(0, Ordering::Relaxed), if refused.is_empty() { "none".to_string() } else { refused.join(", ") });
        // (The slot waits by where the awaited batch was.)
        let sw: Vec<u64> = render::SLOT_WAIT_SPLIT.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
        let swaps = render::SLOT_SWAPS.swap(0, Ordering::Relaxed);
        if sw[0] > 0 || swaps > 0 {
            crate::info!("slot waits/s: {}, {:.1} ms before the recorder submitted the batch, {:.1} ms while the GPU ran it, {:.1} ms until the completion thread marked it done; {swaps} slots moved on before the completion thread (`slot_fence`)", sw[0], sw[1] as f64 / 1e6, sw[2] as f64 / 1e6, sw[3] as f64 / 1e6);
        }
        // (The graphics context's batches on the GPU timeline.)
        let bt: Vec<u64> = render::BATCH_TIMELINE.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
        if bt[0] > 0 {
            let ms = |ns: u64| ns as f64 / 1e6;
            crate::info!(
                "GPU batch timeline/s: {} batches, idle between them {:.1} ms ({} gaps over 0.1 ms, the longest {:.2} ms), batches over 2 ms {} ({:.1} ms; the longest batch {:.2} ms), submit to done {:.2} ms a batch",
                bt[0],
                ms(bt[1]),
                bt[2],
                ms(bt[3]),
                bt[4],
                ms(bt[5]),
                ms(bt[6]),
                ms(bt[7]) / bt[0] as f64
            );
        }
        // Buffer bindings by path: count/s and µs each (all commands).
        let bp: Vec<String> = render::BUFFER_PATHS
            .iter()
            .enumerate()
            .filter(|(i, _)| now.bcnt[*i] != p.bcnt[*i])
            .map(|(i, n)| {
                let c = now.bcnt[i] - p.bcnt[i];
                format!("{n} {c} x {:.1} us", now.bsub[i].wrapping_sub(p.bsub[i]) as f64 / hz * 1e6 / c as f64)
            })
            .collect();
        let fg = [render::FORGETS[0].swap(0, Ordering::Relaxed), render::FORGETS[1].swap(0, Ordering::Relaxed)];
        let hf = [render::HOISTED_FWD[0].swap(0, Ordering::Relaxed), render::HOISTED_FWD[1].swap(0, Ordering::Relaxed)];
        let sc = [render::STAGED_COPYINS[0].swap(0, Ordering::Relaxed), render::STAGED_COPYINS[1].swap(0, Ordering::Relaxed)];
        crate::info!("buffer bindings/s by path: {}; batch prologue operations {} (prologue barriers {}; forwards there for {} uploads, {} mirror copy-ins; copy-ins staged through buffers of their own {} ({} KiB); barriers between its operations, `tune pro_serial`: {}); upload-copy forgets {} over {} entries", bp.join(", "), now.pro_ops - p.pro_ops, now.pro_barriers - p.pro_barriers, hf[0], hf[1], sc[0], sc[1] >> 10, render::PRO_SERIAL_BARRIERS.swap(0, Ordering::Relaxed), fg[0], fg[1]);
        // (SOTC_PERF=2: the shaders whose commands' descriptors cost most.)
        if let Some(m) = render::SHADER_DESC.lock().take() {
            let mut v: Vec<((u8, u64), render::ShaderDesc)> = m.into_iter().collect();
            let all: u64 = v.iter().map(|e| e.1 .1).sum();
            v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
            let us = |c: u64| c as f64 / hz * 1e6;
            let top: Vec<String> = v
                .iter()
                .take(14)
                .map(|((k, a), (n, c, pn, pc, dp))| {
                    let paths: Vec<String> = (0..11).filter(|&i| pn[i] > 0).map(|i| format!("{} {:.1} x {:.1}", render::BUFFER_PATHS[i], pn[i] as f64 / *n as f64, us(pc[i]) / pn[i] as f64)).collect();
                    // (Descriptor parts per command: sgpr data, images, samplers and the rest.)
                    let parts: Vec<String> = [1usize, 3, 4].iter().filter(|&&i| dp[i] > 0).map(|&i| format!("{} {:.1}", render::DESC_PARTS[i], us(dp[i]) / *n as f64)).collect();
                    format!("{} {a:#x} {n} x {:.1} us = {:.1} ms [{}] ({})", ["draw ps", "gfx cs", "acb cs"][*k as usize], us(*c) / *n as f64, us(*c) / 1e3, paths.join(", "), parts.join(", "))
                })
                .collect();
            crate::info!("descriptors by shader (of {:.1} ms): {}", us(all) / 1e3, top.join("; "));
        }
        // (`shader_stats`: buffer bindings over 20 us, the costliest sites.)
        if let Some(m) = render::SLOW_BINDINGS.lock().take() {
            let mut v: Vec<((u8, u64, usize, u64, u64, usize), (u64, u64))> = m.into_iter().collect();
            let all: u64 = v.iter().map(|e| e.1 .1).sum();
            v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
            let us = |c: u64| c as f64 / hz * 1e6;
            let top: Vec<String> = v
                .iter()
                .take(10)
                .map(|((st, a, i, base, size, path), (n, c))| format!("{} {a:#x} #{i} {base:#x}+{size:#x} {}: {n} x {:.1} us", ["vs", "ps", "cs"][*st as usize], render::BUFFER_PATHS[*path], us(*c) / *n as f64))
                .collect();
            crate::info!("slow buffer bindings/s (over 20 us; {:.1} ms in all): {}", us(all) / 1e3, top.join("; "));
        }
        if render::shader_stats() {
            let tp: Vec<String> = render::TEX_PATH
                .iter()
                .enumerate()
                .filter_map(|(i, (c, n))| {
                    let (c, n) = (c.swap(0, Ordering::Relaxed), n.swap(0, Ordering::Relaxed));
                    (n > 0).then(|| format!("{} {n} x {:.1} us", render::TEX_PATH_NAMES[i], c as f64 / hz * 1e6 / n as f64))
                })
                .collect();
            let slow = (render::TEX_SLOW.0.swap(0, Ordering::Relaxed), render::TEX_SLOW.1.swap(0, Ordering::Relaxed));
            crate::info!("texture lookups by path/s: {}; over 100 us: {} ({:.1} ms)", tp.join(", "), slow.1, slow.0 as f64 / hz * 1e3);
        }
        // (`tune follow`: draws that took the previous draw's stages.)
        let fs: [u64; 19] = std::array::from_fn(|i| render::FOLLOW_STATS[i].swap(0, Ordering::Relaxed));
        if fs.iter().any(|&n| n != 0) {
            crate::info!(
                "draws/s following the draw before (`tune follow`): candidates {}, took its stages {}; not taken: no stages kept {}, another command between {}, CPU epoch {}, memory epoch {}, a GPU write pending {}, mappings {}, shader code {}, user data they depend on {}; checked against a fresh preparation (`follow 2`): the same {}, differing {}; not candidates: no stages kept {}, context registers {}, primitive type {}, a packet touching memory between {}, SH registers {}, user data they depend on {}; not taken and prepared here (the prepare thread followed it too) {}",
                fs[0], fs[1], fs[2], fs[3], fs[4], fs[5], fs[6], fs[7], fs[8], fs[9], fs[10], fs[11], fs[12], fs[13], fs[14], fs[15], fs[16], fs[17], fs[18]
            );
        }
        let mut fi: Vec<(u64, usize)> = (0..256).map(|i| (render::FOLLOW_IMPURE[i].swap(0, Ordering::Relaxed), i)).filter(|e| e.0 != 0).collect();
        if !fi.is_empty() {
            fi.sort_unstable_by(|a, b| b.cmp(a));
            let l: Vec<String> = fi.iter().take(8).map(|&(n, op)| format!("{op:#x} {n}")).collect();
            crate::info!("draws/s not following for a packet touching memory, by its opcode: {}", l.join(", "));
        }
        let rb: [u64; 4] = std::array::from_fn(|i| render::RECENT_BINDS[i].swap(0, Ordering::Relaxed));
        if rb[0] != 0 {
            crate::info!("draws/s not taking the previous draw's bindings: {}; binding what one of the 32 before bound: in this batch, same epochs {}, in this batch {}, in an earlier batch {}", rb[0], rb[1], rb[2], rb[3]);
        }
        // (Their steps: us each, count.)
        static LAST_BP: Mutex<[(u64, u64); render::BPART_COUNT]> = Mutex::new([(0, 0); render::BPART_COUNT]);
        let cur: [(u64, u64); render::BPART_COUNT] = std::array::from_fn(|i| (render::BPARTS[i].0.load(Ordering::Relaxed), render::BPARTS[i].1.load(Ordering::Relaxed)));
        let prev = std::mem::replace(&mut *LAST_BP.lock(), cur);
        let parts: Vec<String> = (0..render::BPART_COUNT)
            .filter(|&i| cur[i].1 > prev[i].1)
            .map(|i| format!("{} {:.2} us x {}", render::BPART_NAMES[i], (cur[i].0 - prev[i].0) as f64 / hz * 1e6 / (cur[i].1 - prev[i].1) as f64, cur[i].1 - prev[i].1))
            .collect();
        if !parts.is_empty() {
            let x = [render::XBATCH[0].swap(0, Ordering::Relaxed), render::XBATCH[1].swap(0, Ordering::Relaxed)];
            let xb: Vec<String> = render::XBATCH_BACK.iter().map(|a| a.swap(0, Ordering::Relaxed).to_string()).collect();
            let v = [render::VBIND_STATS[0].swap(0, Ordering::Relaxed), render::VBIND_STATS[1].swap(0, Ordering::Relaxed), render::VBIND_STATS[2].swap(0, Ordering::Relaxed)];
            let h: [u64; 5] = std::array::from_fn(|i| writes::HV_STATS[i].swap(0, Ordering::Relaxed));
            let b: [u64; 4] = std::array::from_fn(|i| writes::BULK_STATS[i].swap(0, Ordering::Relaxed));
            let wt: [u64; 3] = std::array::from_fn(|i| writes::WW_TIMES[i].swap(0, Ordering::Relaxed));
            let ds: [(u64, u64); 2] = std::array::from_fn(|i| (render::DRAW_SPLIT[i].0.swap(0, Ordering::Relaxed), render::DRAW_SPLIT[i].1.swap(0, Ordering::Relaxed)));
            let per = |(t, n): (u64, u64)| if n == 0 { 0.0 } else { t as f64 / hz * 1e6 / n as f64 };
            crate::info!("draws/s by binding memo: memo {} x {:.1} us, others {} x {:.1} us", ds[0].1, per(ds[0]), ds[1].1, per(ds[1]));
            // (Fast-clear checks of 1 ms or more: `render::SLOW_META`.)
            let sm = [render::SLOW_META[0].swap(0, Ordering::Relaxed), render::SLOW_META[1].swap(0, Ordering::Relaxed)];
            if sm[0] != 0 {
                crate::info!("slow meta clears/s: {} ({:.1} ms)", sm[0], sm[1] as f64 / 1e3);
            }
            for (i, name) in ["memo", "other"].iter().enumerate() {
                let n = ds[i].1.max(1) as f64;
                let ph: Vec<String> = render::DRAW_PHASES.iter().enumerate().map(|(k, pn)| format!("{pn} {:.2}", render::DRAW_SPLIT_PHASES[i][k].swap(0, Ordering::Relaxed) as f64 / hz * 1e6 / n)).collect();
                crate::info!("{name} draws µs/draw by phase: {}", ph.join(", "));
            }
            crate::info!("buffer binding steps/s: {}; read-only copies an earlier batch could have served (SOTC_PERF=2): {} same CPU epoch (1..6+ batches back: {}), {} same required epoch; mirror binding cache {} of {} ({} after a recheck); validation harvests {} ({} kernel calls, {} pages, {} written pages found, {} found none); bulk rounds {} ({} kernel calls, {} pages, {} written pages found); write tracker wall ms: bulk rounds {:.1} (arming inside: see last), validation harvests {:.1}, cold-block arming {:.1}", parts.join("; "), x[0], xb.join("/"), x[1], v[0], v[1], v[2], h[0], h[1], h[2], h[3], h[4], b[0], b[1], b[2], b[3], wt[0] as f64 / 1e6, wt[1] as f64 / 1e6, wt[2] as f64 / 1e6);
            let miss: Vec<String> = (0..2)
                .map(|c| {
                    let m: Vec<String> = render::VBIND_MISS_NAMES.iter().enumerate().map(|(i, n)| format!("{n} {}", render::VBIND_MISS[c][i].swap(0, Ordering::Relaxed))).collect();
                    let s: Vec<String> = render::VBIND_MISS_SRC_NAMES.iter().enumerate().map(|(i, n)| format!("{n} {}", render::VBIND_MISS_SRC[c][i].swap(0, Ordering::Relaxed))).collect();
                    format!("{}: {} (invalidated by {})", ["graphics", "compute"][c], m.join(", "), s.join(", "))
                })
                .collect();
            crate::info!("mirror binding cache misses/s by queue and reason: {}", miss.join("; "));
            let vc: [u64; 8] = std::array::from_fn(|i| render::VCENSUS[i].swap(0, Ordering::Relaxed));
            crate::info!("validation census/s (measurement): compute-queue mirror bindings stale by the required epoch {} (current as of their own queue's view {}); compute-queue window blocks to check {} (checked as of their queue's view {}); misses for an invalidated part {} (every page of the binding current {}); written buffer bindings {} (a range the batch wrote already {}); served by their own pages (`vbind_pages`) {}; forwards from a worker's ring (`fwd_foreign`) {}, refused {}; draws prepared by their recorder: graphics CP {} direct / {} indirect, workers {} / {}; ring copies forwarding older batches' writes (`upload_late`) {}; ring copies over an in-flight end-of-pipe write {} (not waited for {})", vc[0], vc[1], vc[2], vc[3], vc[4], vc[5], vc[6], vc[7], render::VBIND_PAGE_HITS.swap(0, Ordering::Relaxed), render::FWD_FOREIGN_STATS[0].swap(0, Ordering::Relaxed), render::FWD_FOREIGN_STATS[1].swap(0, Ordering::Relaxed), render::OWN_PREPS[0][0].swap(0, Ordering::Relaxed), render::OWN_PREPS[0][1].swap(0, Ordering::Relaxed), render::OWN_PREPS[1][0].swap(0, Ordering::Relaxed), render::OWN_PREPS[1][1].swap(0, Ordering::Relaxed), render::UPLOAD_LATE_N.swap(0, Ordering::Relaxed), render::UPLOAD_ACTIONS[0].swap(0, Ordering::Relaxed), render::UPLOAD_ACTIONS[1].swap(0, Ordering::Relaxed));
            let a: [u64; 7] = std::array::from_fn(|i| writes::ARM_STATS[i].swap(0, Ordering::Relaxed));
            // (Mirror fills whose forwards failed, by reason / what they waited for.)
            let fw: Vec<String> = (0..30)
                .filter_map(|i| {
                    let n = render::FILL_WAITS[i].0.swap(0, Ordering::Relaxed);
                    let ns = render::FILL_WAITS[i].1.swap(0, Ordering::Relaxed);
                    (n > 0).then(|| format!("reason {} {}: {n} x {:.0} us", i / 3, ["no wait", "this batch's write-back", "write-backs in flight"][i % 3], ns as f64 / n as f64 / 1e3))
                })
                .collect();
            let uw: [u64; 4] = std::array::from_fn(|i| render::UPLOAD_WAITS[i].swap(0, Ordering::Relaxed));
            let fu: [u64; 3] = std::array::from_fn(|i| render::FILL_UNLOCKED_STATS[i].swap(0, Ordering::Relaxed));
            let fp: [u64; 5] = std::array::from_fn(|i| render::FILL_PARTIAL_STATS[i].swap(0, Ordering::Relaxed));
            crate::info!("forwards that failed/s: mirror fills [{}] (of them waited without the shared state, `fill_unlocked`: {} x {:.0} us, {} then served by the mirror); fills leaving pages not current under writes left out, `fill_partial`: {} (writes left out: an older batch's {}, another renderer's ring {}, not live {}, over the window's own {}); ring copies waiting for write-backs {} x {:.0} us (+ {} x {:.0} us whose writes were all in mirror windows); late forwards from intact device-ring copies {} (tune late_fwd {}); from older batches' live mirror windows {} (tune fwd_old_mirror {})", fw.join(", "), fu[0], fu[1] as f64 / fu[0].max(1) as f64 / 1e3, fu[2], fp[0], fp[1], fp[2], fp[3], fp[4], uw[0], uw[1] as f64 / uw[0].max(1) as f64 / 1e3, uw[2], uw[3] as f64 / uw[2].max(1) as f64 / 1e3, render::LATE_FWDS.swap(0, Ordering::Relaxed), crate::tune::get(crate::tune::LATE_FWD), render::OLD_MIRROR_FWDS.swap(0, Ordering::Relaxed), crate::tune::get(crate::tune::FWD_OLD_MIRROR));
            let rp: [u64; 3] = std::array::from_fn(|i| writes::REFUSED_PAGES[i].swap(0, Ordering::Relaxed));
            crate::info!("queried blocks/s for cold-block arming: {} written, {} clean below the threshold, {} clean waiting after strikes ({:.1} strikes each), {} armed when queried, {} to arm ({} of them refused: lazy write-back {}, not committed {}, protection {} (last {:#x}), protect failed {}; their pages {}, in the lazy write-back's ranges {}, protected {}); left out as kept inaccessible by the lazy write-back {}, as unmapped {}", a[0], a[1], a[2], a[3] as f64 / a[2].max(1) as f64, a[4], a[5], a[6], cpuwatch::REFUSALS[0].swap(0, Ordering::Relaxed), cpuwatch::REFUSALS[1].swap(0, Ordering::Relaxed), cpuwatch::REFUSALS[2].swap(0, Ordering::Relaxed), cpuwatch::REFUSALS[4].load(Ordering::Relaxed), cpuwatch::REFUSALS[3].swap(0, Ordering::Relaxed), rp[0], rp[1], rp[2], writes::LAZY_SKIPS.swap(0, Ordering::Relaxed), writes::UNMAPPED_SKIPS.swap(0, Ordering::Relaxed));
        }
        // (The compute queues' share of them.)
        static LAST_CS: Mutex<[(u64, u64); render::BPART_COUNT]> = Mutex::new([(0, 0); render::BPART_COUNT]);
        let cur: [(u64, u64); render::BPART_COUNT] = std::array::from_fn(|i| (render::BPARTS_CS[i].0.load(Ordering::Relaxed), render::BPARTS_CS[i].1.load(Ordering::Relaxed)));
        let prev = std::mem::replace(&mut *LAST_CS.lock(), cur);
        let parts: Vec<String> = (0..render::BPART_COUNT)
            .filter(|&i| cur[i].1 > prev[i].1)
            .map(|i| format!("{} {:.2} us x {}", render::BPART_NAMES[i], (cur[i].0 - prev[i].0) as f64 / hz * 1e6 / (cur[i].1 - prev[i].1) as f64, cur[i].1 - prev[i].1))
            .collect();
        if !parts.is_empty() {
            crate::info!("buffer binding steps/s of compute queues: {}", parts.join("; "));
        }
        crate::info!("render targets/s: {} lookups, {} reused from the previous draw; descriptor sets written by template: {}, with write structures for another binding order: {}; sampled textures: {} lookups, {} by the cached guest-memory path ({} from the memo)", now.target_hits.1.saturating_sub(p.target_hits.1), now.target_hits.0.saturating_sub(p.target_hits.0), now.desc_template_uses.0.saturating_sub(p.desc_template_uses.0), now.desc_template_uses.1.saturating_sub(p.desc_template_uses.1), now.tex_path_hits.1.saturating_sub(p.tex_path_hits.1), now.tex_path_hits.0.saturating_sub(p.tex_path_hits.0), now.tex_memo_hits.saturating_sub(p.tex_memo_hits));
        let ps: [u64; 9] = std::array::from_fn(|i| shaders::PREP_STATS[i].swap(0, Ordering::Relaxed));
        let inf: [u64; 4] = std::array::from_fn(|i| shaders::INFLATES[i].swap(0, Ordering::Relaxed));
        if ps[shaders::PREP_ANALYSES] + ps[shaders::PREP_TRANSLATIONS] + inf[0] + inf[2] != 0 || ps[shaders::PREP_LOCK_WAIT] >= 1_000_000 {
            let ms = |ns: u64| ns as f64 / 1e6;
            crate::info!(
                "shader preparation/s: analyses {} ({:.1} ms; plans from the analysis cache {}, checked so far {}, differing {}), translations {} ({:.1} ms; utility kernels {}, other compute {}, graphics stages {}), packed SPIR-V inflated on the graphics thread {} ({:.1} ms), elsewhere {} ({:.1} ms), shader dump {:.1} ms, waits for the translation cache's lock {:.1} ms",
                ps[shaders::PREP_ANALYSES],
                ms(ps[shaders::PREP_ANALYSES + 1]),
                acache::TAKEN.swap(0, Ordering::Relaxed),
                acache::CHECKED[0].load(Ordering::Relaxed),
                acache::CHECKED[1].load(Ordering::Relaxed),
                ps[shaders::PREP_TRANSLATIONS],
                ms(ps[shaders::PREP_TRANSLATIONS + 1]),
                ps[shaders::PREP_UTILITY],
                ps[shaders::PREP_COMPUTE],
                ps[shaders::PREP_GRAPHICS],
                inf[0],
                ms(inf[1]),
                inf[2],
                ms(inf[3]),
                ms(ps[shaders::PREP_DUMP]),
                ms(ps[shaders::PREP_LOCK_WAIT])
            );
        }
        let wi = [render::WB_IMAGES[0].swap(0, Ordering::Relaxed), render::WB_IMAGES[1].swap(0, Ordering::Relaxed)];
        if wi[0] != 0 {
            let sf: [u64; 3] = std::array::from_fn(|i| render::STALE_FAST_STATS[i].swap(0, Ordering::Relaxed));
            crate::info!("render-target write-back checks/s: {} (stale intervals {:.1} each); without the memory model: {} answered, {} near a stale image, {} without a current snapshot", wi[0], wi[1] as f64 / wi[0] as f64, sf[0], sf[1], sf[2]);
        }
        let ss: [u64; 3] = std::array::from_fn(|i| render::STATE_REUSE[i].swap(0, Ordering::Relaxed));
        if ss[0] != 0 {
            let dr: [u64; 5] = std::array::from_fn(|i| render::DRAW_REPEATS[i].swap(0, Ordering::Relaxed));
            let bm: [u64; 4] = std::array::from_fn(|i| render::BIND_MEMO_STATS[i].swap(0, Ordering::Relaxed));
            // (`tune cs_memo`: dispatches that took the bindings of the one before them.)
            let cm: [u64; 4] = std::array::from_fn(|i| render::CS_MEMO_STATS[i].swap(0, Ordering::Relaxed));
            if cm.iter().any(|&n| n != 0) {
                let mm: [u64; 8] = std::array::from_fn(|i| render::CS_MEMO_MISS[i].swap(0, Ordering::Relaxed));
                crate::info!("dispatch memos/s (`tune cs_memo`): taken {}, kept {}, dropped by an invalidation {}, not kept {}; same shader missed by command {}, batch {}, required epoch {}, clock {}, mappings {}, resources {}, SGPR data {}, other {}", cm[0], cm[1], cm[2], cm[3], mm[0], mm[1], mm[2], mm[3], mm[4], mm[5], mm[6], mm[7]);
            }
            let br: [u64; 5] = std::array::from_fn(|i| render::BIND_MEMO_REFUSED[i].swap(0, Ordering::Relaxed));
            let saved_ms = bm[3] as f64 / render::TSC_PER_US.load(Ordering::Relaxed).max(1) as f64 / 1000.0;
            let bv: [u64; 2] = std::array::from_fn(|i| render::BIND_MEMO_VERIFIED[i].swap(0, Ordering::Relaxed));
            let pc: [u64; 3] = std::array::from_fn(|i| render::PAGE_CACHE_STATS[i].swap(0, Ordering::Relaxed));
            crate::info!(
                "draws/s: {} on the graphics queue; {} with the previous draw's context registers, {} also with its shaders and primitive type; binding what the draw before them bound (of {} not tessellated): same shaders and set layout in the batch {}, also the same resources and written buffers {} (also the same SGPR data {}; the very next command, same context registers, no written buffers {}); bindings taken from the draw before them {} (resolving them had cost {:.1} ms; memos kept {}, dropped by writes {}; not kept: written buffers or patches {}, storage image or stencil plane sampled {}, other bindings {}, a bound range under the targets {}, resolved faster than bind_memo_min_ns {}; bind_memo 2: compared with bindings resolved anew {}, differing {}); pending-write lookups by page {} (answered by the page cache {}; page_cache 2: differing {})",
                ss[0],
                ss[1],
                ss[2],
                dr[0],
                dr[1],
                dr[2],
                dr[3],
                dr[4],
                bm[0],
                saved_ms,
                bm[1],
                bm[2],
                br[0],
                br[1],
                br[2],
                br[3],
                br[4],
                bv[0],
                bv[1],
                pc[0],
                pc[1],
                pc[2]
            );
        }
        crate::info!(
                "multi-draws/s: {} draws joined the draw before, in {} multi-draws; refused by reason {:?}",
                render::MULTI_STATS[0].swap(0, Ordering::Relaxed),
                render::MULTI_STATS[1].swap(0, Ordering::Relaxed),
                render::MULTI_WHY.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect::<Vec<_>>()
            );
            crate::info!(
            "perf/s: flips {} draws {} dispatches {} passes {} barriers {} batches {} cpu epochs {} write-watch queries {} ({} pages, {} ms; {} checks answered by this epoch's) uploads {} hashed {} MB | gpu busy {}ms (executing {}ms), cp sync waits {}ms, GPU thread CPU {}ms, process CPU {}ms, core clock {:.0} MHz | flushes [{}] | {}{}",
            now.frames - p.frames,
            now.draws - p.draws,
            now.dispatches - p.dispatches,
            now.passes - p.passes,
            now.barriers - p.barriers,
            now.batches - p.batches,
            now.cpu_epochs - p.cpu_epochs,
            now.harvests - p.harvests,
            now.harvest_pages - p.harvest_pages,
            (now.harvest_ns - p.harvest_ns) / 1_000_000,
            now.ww_cached - p.ww_cached,
            now.uploads - p.uploads,
            (now.hashed - p.hashed) >> 20,
            (now.gpu_busy_ns - p.gpu_busy_ns) / 1_000_000,
            (now.gpu_exec_ns - p.gpu_exec_ns) / 1_000_000,
            (now.sync_wait_ns - p.sync_wait_ns) / 1_000_000,
            now.gfx_cpu.saturating_sub(p.gfx_cpu) / 10_000,
            now.proc_cpu.saturating_sub(p.proc_cpu) / 10_000,
            clock_probe_mhz(hz),
            fl.join(", "),
            pr.join(", "),
            vram
        );
        // (Uploads' lookups of lazily held data that found the lock held,
        // `lazywb::source`.)
        let sw: [u64; 2] = std::array::from_fn(|i| lazywb::SOURCE_WAITS[i].swap(0, Ordering::Relaxed));
        if sw[0] > 0 {
            crate::info!("lazy source lookups that waited/s: {} ({:.2} ms; tune lazy_index {})", sw[0], sw[1] as f64 / 1e6, crate::tune::get(crate::tune::LAZY_INDEX));
        }
        // (`tune spec_probe`: the graphics CP's blocking waits and what
        // recording past them would take.)
        let sp: [u64; 14] = std::array::from_fn(|i| SPEC_STATS[i].swap(0, Ordering::Relaxed));
        if sp[..4].iter().any(|&c| c > 0) {
            crate::info!(
                "spec probe/s: blocking graphics waits -- complete answer {} ({:.1} ms waited; {} dispatches, {} written ranges, {:.1} MiB bounded + {} unbounded, {} images written, {} written ranges unaligned), no queued write {} ({:.1} ms), a wait ahead without producer {} ({:.1} ms), a dispatch unprepared {} ({:.1} ms)",
                sp[0],
                sp[4] as f64 / 1e6,
                sp[8],
                sp[9],
                sp[10] as f64 / (1 << 20) as f64,
                sp[11],
                sp[12],
                sp[13],
                sp[1],
                sp[5] as f64 / 1e6,
                sp[2],
                sp[6] as f64 / 1e6,
                sp[3],
                sp[7] as f64 / 1e6
            );
        }
        // (Write-watch queries the kernel took long over.)
        static LAST_SLOW: Mutex<[u64; 6]> = Mutex::new([0; 6]);
        let hs: [u64; 6] = std::array::from_fn(|i| crate::mem::HARVEST_SLOW[i].load(Ordering::Relaxed));
        let dh: [u64; 6] = {
            let mut last = LAST_SLOW.lock();
            let d = std::array::from_fn(|i| hs[i].wrapping_sub(last[i]));
            *last = hs;
            d
        };
        // (Pages armed again: their next writes trap, ~0.48 us each with no
        // page fault counted -- `sotc --fault-bench`.)
        {
            let found = crate::mem::WW_FOUND.swap(0, Ordering::Relaxed);
            let reset = crate::mem::WW_RESET.swap(0, Ordering::Relaxed);
            if found + reset > 0 {
                crate::info!("write-watch pages armed again/s: {found} found written by the harvests, {reset} reset after host writes (their next writes trap: ~{:.0} ms at 0.48 us a page)", (found + reset) as f64 * 0.48e-3);
            }
        }
        let sc: [u64; 2] = std::array::from_fn(|i| render::SLOW_CHECKS[i].swap(0, Ordering::Relaxed));
        if dh[0] > 0 || dh[3] > 0 || sc[0] > 0 {
            crate::info!(
                "slow write-watch queries/s: {} of 200 us or more ({} of 1 ms or more), {:.1} ms{}; waits of 100 us or more for the harvest locks {} ({:.1} ms); mirror CPU-write checks of 500 us or more {} ({:.1} ms)",
                dh[0],
                dh[1],
                dh[2] as f64 / 1e6,
                if crate::tune::get(crate::tune::WW_CYCLES) != 0 { format!(" (their thread's own CPU {:.1} ms)", crate::mem::ticks_ms(dh[5])) } else { String::new() },
                dh[3],
                dh[4] as f64 / 1e6,
                sc[0],
                sc[1] as f64 / 1e6
            );
        }
        // (The submission clock's ticks by source, `tune ww_clock`.)
        let ct: [u64; 4] = std::array::from_fn(|i| CLOCK_TICKS[i].swap(0, Ordering::Relaxed));
        // (Guest mapping changes: each made the write tracker's per-chunk
        // mapping caches look again, `unchanged_since`.)
        static LAST_MAP_GEN: AtomicU64 = AtomicU64::new(0);
        let mg = crate::mem::MAP_GEN.load(Ordering::Relaxed);
        let map_changes = mg.saturating_sub(LAST_MAP_GEN.swap(mg, Ordering::Relaxed));
        crate::info!("submission clock ticks/s: graphics {}, doorbells {}, CP memory accesses {}, waits met by memory {}; tune ww_clock {}; guest mapping changes {map_changes}", ct[0], ct[1], ct[2], ct[3], crate::tune::get(crate::tune::WW_CLOCK));
        // (SOTC_PERF=2) Draws as in the previous frame.
        if render::perf_detail() {
            let s: [u64; 3] = std::array::from_fn(|i| render::DRAW_SIG_STATS[i].swap(0, Ordering::Relaxed));
            if s[0] > 0 {
                crate::info!("draw signatures/s: {} draws, {} ({}%) with the shaders and descriptors of a draw in the previous frame, {} ({}%) of the draw at the same position", s[0], s[1], s[1] * 100 / s[0], s[2], s[2] * 100 / s[0]);
            }
        }
        // Images created in the second, the most frequent kinds first.
        let mut ni: Vec<((u32, u32, u32, u32, ash::vk::Format), (u64, u64))> = render::NEW_IMAGES.lock().take().map(|m| m.into_iter().collect()).unwrap_or_default();
        if !ni.is_empty() {
            ni.sort_by_key(|e| std::cmp::Reverse(e.1 .0));
            let n: u64 = ni.iter().map(|e| e.1 .0).sum();
            let top: Vec<String> = ni.iter().take(6).map(|((w, h, l, m, f), (c, b))| format!("{c} x {w}x{h}x{l} {m} levels {f:?} (last at {b:#x})")).collect();
            let pooled = now.image_reuse.1 - p.image_reuse.1;
            crate::info!("images created/s: {n} ({pooled} from the pool of small evicted images); {}", top.join(", "));
        }
        // The largest buffer uploads of the second (base, bytes, written).
        let mut ups: Vec<((u64, u64, bool), u64)> = render::BUFFER_UPLOAD_SITES.lock().take().map(|m| m.into_iter().collect()).unwrap_or_default();
        if !ups.is_empty() {
            ups.sort_by_key(|&((_, size, _), n)| std::cmp::Reverse(size * n));
            let total: u64 = ups.iter().map(|&((_, s, _), n)| s * n).sum();
            let top: Vec<String> = ups.iter().take(8).map(|&((b, s, w), n)| format!("{n} x {b:#x}+{s:#x}{}", if w { " (written)" } else { "" })).collect();
            // (Read-only ranges: how often each was copied, and the bytes.)
            let ro: Vec<&((u64, u64, bool), u64)> = ups.iter().filter(|u| !u.0 .2).collect();
            let (ro_n, ro_bytes) = (ro.iter().map(|u| u.1).sum::<u64>(), ro.iter().map(|u| u.0 .1 * u.1).sum::<u64>());
            let same = render::UPLOADS_UNCHANGED.swap(0, Ordering::Relaxed);
            let reusable = render::UPLOADS_REUSABLE.swap(0, Ordering::Relaxed);
            crate::info!("buffer uploads/s: {} MiB in {} bindings ({} ranges; read-only: {} ranges, {} copies, {} MiB, {same} copies equal to the range's previous one, {reusable} with no write found since); largest: {}", total >> 20, ups.iter().map(|u| u.1).sum::<u64>(), ups.len(), ro.len(), ro_n, ro_bytes >> 20, top.join(", "));
        }
        // Depth/stencil copies for sampling of the second.
        let mut dc: Vec<((u64, u32, u32, u32, u32, u32, u32, bool), u64)> = render::DEPTH_COPY_SITES.lock().take().map(|m| m.into_iter().collect()).unwrap_or_default();
        if !dc.is_empty() {
            dc.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
            let top: Vec<String> = dc.iter().take(8).map(|&((b, w, h, l, tw, th, tl, st), n)| format!("{n} x {b:#x} {w}x{h}x{l} as {tw}x{th}x{tl}{}", if st { " stencil" } else { "" })).collect();
            crate::info!("depth copies for sampling/s: {}; {}", dc.iter().map(|d| d.1).sum::<u64>(), top.join(", "));
        }
        // Per command-processor queue: renderer lock wait / hold, WAIT_REG_MEM (ms).
        static LAST_Q: Mutex<Option<[[u64; 3]; 64]>> = Mutex::new(None);
        let now_q: [[u64; 3]; 64] = std::array::from_fn(|q| [render::QUEUE_LOCK_WAIT_NS[q].load(Ordering::Relaxed), render::QUEUE_LOCK_HOLD_NS[q].load(Ordering::Relaxed), render::QUEUE_WAIT_REG_NS[q].load(Ordering::Relaxed)]);
        if let Some(prev_q) = LAST_Q.lock().replace(now_q) {
            let qs: Vec<String> = (0..64)
                .filter_map(|q| {
                    let d: [u64; 3] = std::array::from_fn(|k| (now_q[q][k] - prev_q[q][k]) / 1_000_000);
                    (d.iter().any(|&v| v > 0)).then(|| format!("{} lock wait {} hold {} wait-reg {}", if q == 0 { "gfx".to_string() } else { format!("q{q}") }, d[0], d[1], d[2]))
                })
                .collect();
            // (Deferred recording: the recorder thread's operations, its time
            // in them, and how often it had to be woken.)
            static LAST_REC: Mutex<(u64, u64, u64)> = Mutex::new((0, 0, 0));
            let r = (rec::OPS.load(Ordering::Relaxed), rec::BUSY_NS.load(Ordering::Relaxed), rec::WAKES.load(Ordering::Relaxed));
            let pr = std::mem::replace(&mut *LAST_REC.lock(), r);
            let mut recorder = if r.0 > pr.0 { format!("; recorder {} ops, busy {} ms, woken {}x", r.0 - pr.0, (r.1 - pr.1) / 1_000_000, r.2 - pr.2) } else { String::new() };
            // (Its sparse binds: calls, blocks, ms in vkQueueBindSparse, ms
            // waiting for the batch's ring copies first.)
            let b: [u64; 4] = std::array::from_fn(|i| rec::BINDS[i].swap(0, Ordering::Relaxed));
            if b[0] != 0 {
                recorder.push_str(&format!("; sparse binds {} ({} blocks, {:.1} ms in the call, {:.1} ms waiting for copies first)", b[0], b[1], b[2] as f64 / 1e6, b[3] as f64 / 1e6));
            }
            // (Asynchronous ring copies: done, and waits for them.)
            static LAST_CP: Mutex<(u64, u64, u64)> = Mutex::new((0, 0, 0));
            let k = (copier::COPIES.load(Ordering::Relaxed), copier::WAITS.load(Ordering::Relaxed), copier::WAIT_NS.load(Ordering::Relaxed));
            let pk = std::mem::replace(&mut *LAST_CP.lock(), k);
            if k.0 > pk.0 {
                recorder.push_str(&format!("; ring copies {} by the copy thread ({} by the CPs while it slept, {} woke it), {} waits for them ({} ms, {} copies made by the waiting CPs); buffers destroyed off the graphics thread {} ({} ms, slowest {:.1})", k.0 - pk.0, copier::INLINE.swap(0, Ordering::Relaxed), copier::WAKES.swap(0, Ordering::Relaxed), k.1 - pk.1, (k.2 - pk.2) / 1_000_000, copier::HELPS.swap(0, Ordering::Relaxed), reclaim::STATS[0].swap(0, Ordering::Relaxed), reclaim::STATS[1].swap(0, Ordering::Relaxed) / 1_000_000, reclaim::STATS[2].swap(0, Ordering::Relaxed) as f64 / 1e6));
            }
            // (Shader stages prepared ahead: used, none made, invalid.)
            let pa: [u64; 44] = std::array::from_fn(|i| prepahead::STATS[i].swap(0, Ordering::Relaxed));
            let wt: [u64; 3] = std::array::from_fn(|i| prepahead::WORKER_TAKES[i].swap(0, Ordering::Relaxed));
            crate::info!(
                "recording workers' prepared results/s: taken {}, none for the command {}, another key at its position {}; left to them by the prepare thread {}; chunks {}, stopped {} ({} at a ring reservation); upload estimate's texture re-checks: unchanged {}, changed {}",
                wt[0],
                wt[1],
                wt[2],
                prepahead::LEFT_TO_WORKERS.swap(0, Ordering::Relaxed),
                cp::PAR_SECOND[0].swap(0, Ordering::Relaxed),
                cp::PAR_SECOND[1].swap(0, Ordering::Relaxed),
                render::RESERVE_STOPS.swap(0, Ordering::Relaxed),
                render::EST_RECHECKS[0].swap(0, Ordering::Relaxed),
                render::EST_RECHECKS[1].swap(0, Ordering::Relaxed)
            );
            // (Batches the GPU began before the one submitted ahead of them
            // had ended: `render::order_check`.)
            let inv: [u64; 3] = std::array::from_fn(|i| render::ORDER_INVERSIONS[i].load(Ordering::Relaxed));
            if inv[0] != 0 {
                crate::info!("GPU order inversions so far: {} (the earlier batch a recording worker's {}, the later one {})", inv[0], inv[1], inv[2]);
            }
            // (`tune par_merge`: workers' batches held for the next submission.)
            let ms: [u64; 4] = std::array::from_fn(|i| rec::MERGE_STATS[i].swap(0, Ordering::Relaxed));
            if ms[1] + ms[2] > 0 {
                crate::info!(
                    "merged submissions/s (`tune par_merge`): {} took {} held worker batches ({} of them the graphics CP's batches made to carry them at a run's end); {} held batches went on their own; held {:.3} ms on average",
                    ms[0],
                    ms[1],
                    render::CARRIES.swap(0, Ordering::Relaxed),
                    ms[2],
                    ms[3] as f64 / 1e6 / (ms[1] + ms[2]).max(1) as f64
                );
            }
            // (Read guards by outcome: `render::GUARD_OUTCOMES`.)
            let g: [u64; 6] = std::array::from_fn(|i| render::GUARD_OUTCOMES[i].swap(0, Ordering::Relaxed));
            if g[0] != 0 {
                crate::info!(
                    "read guards/s: {} (without the lock {}; to the lock by a batch-wide pending write {}, by a region's bit {}; under the lock nothing pending {}, synchronized {}, of them waits without the shared state {})",
                    g[0],
                    g[1],
                    g[2],
                    g[3],
                    g[4],
                    g[5],
                    render::GUARD_RELEASES.swap(0, Ordering::Relaxed)
                );
            }
            // (The title's copies of CPU-written blocks: `instcopy.rs`.)
            if let Some(line) = crate::instcopy::report() {
                crate::info!("{line}");
            }
            // (The title's particle systems: `particles.rs`.)
            if let Some((frames, systems, hidden, emitters)) = crate::particles::stats().filter(|s| s.0 > 0) {
                crate::info!("title particles/s: {frames} simulations, {systems:.1} systems each, {hidden:.1} of them hidden ({emitters:.1} emitters; tune particle_skip {})", crate::tune::get(crate::tune::PARTICLE_SKIP));
            }
            // (New textures' first uploads by the time since the title's file
            // read of their bytes: `render::IO_LEAD`.)
            let lead: Vec<String> = (0..2)
                .filter_map(|c| {
                    let bins: Vec<String> = (0..9)
                        .filter_map(|b| {
                            let n = render::IO_LEAD[c][b][0].swap(0, Ordering::Relaxed);
                            let bytes = render::IO_LEAD[c][b][1].swap(0, Ordering::Relaxed);
                            (n != 0).then(|| format!("{} {n} ({} MiB)", render::IO_LEAD_BINS[b], bytes >> 20))
                        })
                        .collect();
                    (!bins.is_empty()).then(|| format!("{}: {}", if c == 0 { "new images" } else { "evicted ones made again" }, bins.join(", ")))
                })
                .collect();
            if !lead.is_empty() {
                crate::info!("textures' first uploads/s by the time since the file read of their bytes: {}", lead.join("; "));
            }
            let ev: [[u64; 4]; 3] = std::array::from_fn(|r| std::array::from_fn(|i| render::EVICT_REASONS[r][i].swap(0, Ordering::Relaxed)));
            if ev.iter().flatten().any(|&v| v != 0) {
                let part = |r: usize, n: &str| format!("{n} {} ({} MiB; made again {}, {} MiB)", ev[r][0], ev[r][1] >> 20, ev[r][2], ev[r][3] >> 20);
                crate::info!("texture evictions/s by reason: {}, {}, {}", part(0, "aged"), part(1, "block drained"), part(2, "small"));
            }
            let iu: [u64; 2] = std::array::from_fn(|i| render::IMG_UNLOCK_STATS[i].swap(0, Ordering::Relaxed));
            if iu.iter().any(|&v| v != 0) {
                crate::info!("texture images made without the shared state/s (`tune img_unlocked`): {}, made meanwhile by another renderer {}", iu[0], iu[1]);
            }
            let sp: [u64; 4] = std::array::from_fn(|i| sparsepool::STATS[i].swap(0, Ordering::Relaxed));
            if sp.iter().any(|&v| v != 0) {
                crate::info!("mirror-window sparse buffers/s (`tune sparse_ahead`): taken ready {}, made on the spot {}, made ahead {} ({:.1} ms)", sp[0], sp[1], sp[2], sp[3] as f64 / 1e6);
            }
            let ch: [u64; 4] = std::array::from_fn(|i| sparsepool::CHUNK_STATS[i].swap(0, Ordering::Relaxed));
            if ch.iter().any(|&v| v != 0) {
                crate::info!("mirror block chunks/s (`tune chunk_ahead`): taken ready {}, allocated on the spot {}, made ahead {} ({:.1} ms)", ch[0], ch[1], ch[2], ch[3] as f64 / 1e6);
            }
            let md: [u64; 8] = std::array::from_fn(|i| render::MIP_DEFER_STATS[i].swap(0, Ordering::Relaxed));
            if md.iter().any(|&v| v != 0) {
                crate::info!("deferred top mip levels/s (`tune mip_defer`): textures {} ({} MiB deferred), completed {} ({} MiB; {} for a view that needed them), dropped for changed guest data {}, completion passes skipped for open work {}, failures {}", md[0], md[1] >> 20, md[2], md[3] >> 20, md[4], md[6], md[5], md[7]);
            }
            let ts: [u64; 3] = std::array::from_fn(|i| render::TEX_SKIP_STATS[i].swap(0, Ordering::Relaxed));
            if ts.iter().any(|&v| v != 0) {
                crate::info!("unmapped top levels left out of uploads/s (`tune tex_skip_top`): textures {} ({} MiB not uploaded), uploaded again whole for a view above them {}", ts[0], ts[1] >> 20, ts[2]);
            }
            let sp: [u64; 7] = std::array::from_fn(|i| render::TEX_SPARSE_STATS[i].swap(0, Ordering::Relaxed));
            let ib: [u64; 3] = std::array::from_fn(|i| rec::IMAGE_BINDS[i].swap(0, Ordering::Relaxed));
            if sp.iter().chain(ib.iter()).any(|&v| v != 0) {
                crate::info!(
                    "sparse-resident textures/s (`tune tex_sparse`): made {} ({} MiB bound, {} MiB of unmapped levels left without memory), levels bound later {} ({} MiB), made whole for a failure {}, views above the bound levels {}; image binds {} calls for {} images, {:.2} ms in vkQueueBindSparse",
                    sp[0],
                    sp[1] >> 20,
                    sp[2] >> 20,
                    sp[3],
                    sp[4] >> 20,
                    sp[5],
                    sp[6],
                    ib[0],
                    ib[1],
                    ib[2] as f64 / 1e6
                );
            }
            let ta: [u64; 5] = std::array::from_fn(|i| texpool::STATS[i].swap(0, Ordering::Relaxed));
            if ta.iter().any(|&v| v != 0) {
                crate::info!("sparse textures ahead/s (`tune tex_sparse_ahead`): taken ready {}, none ready {}, made ahead {} in {} bind calls ({:.2} ms making and binding)", ta[0], ta[1], ta[2], ta[3], ta[4] as f64 / 1e6);
            }
            let tr: [u64; 2] = std::array::from_fn(|i| render::TEX_RESIDENT_STATS[i].swap(0, Ordering::Relaxed));
            if tr.iter().any(|&v| v != 0) {
                crate::info!("streamed textures as their resident levels/s (`tune tex_resident`): descriptors {}, left whole for a different layout {}", tr[0], tr[1]);
            }
            let mv: [u64; 5] = std::array::from_fn(|i| render::MOVE_STATS[i].swap(0, Ordering::Relaxed));
            if mv.iter().any(|&v| v != 0) {
                crate::info!("image block moves/s (`tune block_move`): images {} ({} MiB), blocks taken on {}, passes skipped for other renderers' open work {}, moves failed {}", mv[0], mv[1] >> 20, mv[2], mv[3], mv[4]);
            }
            let mk: [[u64; 2]; 3] = std::array::from_fn(|k| std::array::from_fn(|i| render::MIP_UPLOAD_KINDS[k][i].swap(0, Ordering::Relaxed)));
            if mk.iter().any(|k| k[0] != 0) {
                crate::info!(
                    "GPU mip-chain uploads/s: first {} ({} MiB; views starting above level 0 {}, {} MiB), again after writes {} ({} MiB)",
                    mk[0][0],
                    mk[0][1] >> 20,
                    mk[2][0],
                    mk[2][1] >> 20,
                    mk[1][0],
                    mk[1][1] >> 20
                );
            }
            if pa.iter().any(|&n| n != 0) {
                recorder.push_str(&format!("; prepared ahead: {} used, {} without a result ({} none yet, {} none matching), {} invalid, {} dropped unused; CP writes into command memory {}, command reads after a CP write into them {}", pa[0], pa[1], pa[3], pa[4], pa[2], pa[24], pa[5], pa[6]));
                if pa[1] != 0 {
                    recorder.push_str(&format!(
                        " (without a result: indirect draws with CPU-read arguments {}, dispatches {}; direct draws: result further on {}, none queued yet {}, next draw result differing in VS user data {} / PS user data {} / other SH registers {} / context registers {}, no draw result queued {})",
                        pa[15], pa[16], pa[17], pa[18], pa[19], pa[20], pa[21], pa[22], pa[23]
                    ));
                }
                if pa[30..38].iter().any(|&n| n != 0) {
                    recorder.push_str(&format!(" (indirect draws with CPU-read arguments without one: next indirect draw result differing in VS user data {} / PS user data {} / other SH registers {} / context registers {}, no indirect draw result queued {}, argument registers outside the VS user data {}; their result further on {}, none at all {})", pa[30], pa[31], pa[32], pa[33], pa[34], pa[35], pa[36], pa[37]));
                }
                if pa[7] + pa[8] != 0 {
                    recorder.push_str(&format!("; decoded submissions: prepare-thread waits for CP writes {}, graphics-CP waits for decoding {} ({:.2} ms; at a submission's start {}, {:.2} ms)", pa[7], pa[8], pa[9] as f64 / 1e6, pa[10], pa[11] as f64 / 1e6));
                }
                recorder.push_str(&format!("; prepare thread on submissions {} ms, preparations over 200 us {} ({:.2} ms), submissions left out (the CP past them) {}; indirect draws' results with their argument dwords replaced {}, declined for them {}; results at a command's position with another key {}; indirect draws the prepare thread met with implausible arguments {}; commands it left unprepared, the graphics CP past them {}; results not valid: a read unmapped {}, a word changed {}, the code check {}; draws it left unprepared, the graphics CP following the draw before (`tune follow_prep`) {}", pa[14] / 1_000_000, pa[12], pa[13] as f64 / 1e6, pa[25], pa[27], pa[26], pa[38], cp::DRY_IMPLAUSIBLE.swap(0, Ordering::Relaxed), pa[39], pa[40], pa[41], pa[42], pa[43]));
                if pa[28] + pa[29] != 0 {
                    recorder.push_str(&format!(" (checked against a preparation then: the same {}, differing {})", pa[28], pa[29]));
                }
            }
            // (Compute queues' dispatches prepared ahead by their threads.)
            let ca: [u64; 6] = std::array::from_fn(|i| csahead::STATS[i].swap(0, Ordering::Relaxed));
            if ca.iter().any(|&n| n != 0) {
                let cm: [u64; 4] = std::array::from_fn(|i| csahead::MISSES[i].swap(0, Ordering::Relaxed));
                recorder.push_str(&format!("; compute queues' dispatches prepared ahead {}: taken {}, without a result {} (dry run under way {}, its last run without preparing {}, range not run yet {}, run through with none there {}), not valid {}; their dry runs {:.1} ms, restarted from the queue's CP {}; direct dispatches with their declined indirect form's stage {}", ca[0], ca[1], ca[2], cm[0], cm[1], cm[2], cm[3], ca[3], ca[5] as f64 / 1e6, ca[4], render::KEPT_DECLINED.swap(0, Ordering::Relaxed)));
                let cc: [u64; 2] = std::array::from_fn(|i| csahead::CHECKED[i].swap(0, Ordering::Relaxed));
                if cc[0] + cc[1] != 0 {
                    recorder.push_str(&format!(" (checked against a preparation then: the same {}, differing {})", cc[0], cc[1]));
                }
            }
            // (Renderer-lock holds that took the image state, by queue class.)
            let ih: [u64; 4] = std::array::from_fn(|i| render::IMG_HOLDS[i].swap(0, Ordering::Relaxed));
            if ih.iter().any(|&n| n != 0) {
                recorder.push_str(&format!("; lock holds with the image state: graphics {} of {}, compute queues {} of {}", ih[1], ih[0] + ih[1], ih[3], ih[2] + ih[3]));
            }
            // (The shared state's guards per renderer instance: holds and waits.)
            let all: Vec<[u64; 8]> = (0..render::MAX_INST).map(|i| std::array::from_fn(|k| render::SHARED_LOCKS[i][k].swap(0, Ordering::Relaxed))).collect();
            let sl: [[u64; 8]; 2] = [all[0], all[1]];
            // (Recording workers, `gpu::par`: their instances summed.)
            let wk: [u64; 8] = std::array::from_fn(|k| all[2..].iter().map(|a| a[k]).sum());
            if wk.iter().any(|&n| n != 0) {
                let ms = |t: u64| t as f64 / hz * 1e3;
                crate::info!("shared state/s of recording workers: memory model held {:.1} ms in {}, waited {:.1} ms in {}; image state held {:.1} ms in {}, waited {:.1} ms in {}", ms(wk[0]), wk[1], ms(wk[2]), wk[3], ms(wk[4]), wk[5], ms(wk[6]), wk[7]);
            }
            if sl.iter().flatten().any(|&n| n != 0) {
                let ms = |t: u64| t as f64 / hz * 1e3;
                crate::info!(
                    "shared state/s by renderer (graphics / compute): memory model held {:.1} ms in {} / {:.1} ms in {}, waited {:.1} ms in {} / {:.1} ms in {}; image state held {:.1} ms in {} / {:.1} ms in {}, waited {:.1} ms in {} / {:.1} ms in {}",
                    ms(sl[0][0]), sl[0][1], ms(sl[1][0]), sl[1][1], ms(sl[0][2]), sl[0][3], ms(sl[1][2]), sl[1][3],
                    ms(sl[0][4]), sl[0][5], ms(sl[1][4]), sl[1][5], ms(sl[0][6]), sl[0][7], ms(sl[1][6]), sl[1][7]
                );
            }
            // (Two renderer instances: batches by instance, submissions of one
            // instance's open batch for the other, by rule.)
            if render::cs_inst() {
                let ib: [u64; 2] = std::array::from_fn(|i| render::INST_BATCHES[i].swap(0, Ordering::Relaxed));
                let xs: Vec<String> = render::CROSS_SUBMIT_NAMES.iter().zip(render::CROSS_SUBMITS.iter()).map(|(n, c)| format!("{n} {}", c.swap(0, Ordering::Relaxed))).collect();
                recorder.push_str(&format!("; batches by renderer: graphics {} compute {}; cross-renderer submissions: {}", ib[0], ib[1], xs.join(", ")));
                let cw: [u64; 2] = std::array::from_fn(|i| render::CROSS_WAIT_NS[i].swap(0, Ordering::Relaxed));
                recorder.push_str(&format!("; waits for the other renderer's submission: for graphics {} ms, for compute {} ms; mirror bindings declined: compute {}, graphics {}; compute dispatches with images on the graphics renderer {}", cw[0] / 1_000_000, cw[1] / 1_000_000, render::CS_MIRROR_DECLINED.swap(0, Ordering::Relaxed), render::GFX_MIRROR_DECLINED.swap(0, Ordering::Relaxed), render::CS_IMAGE_DISPATCHES.swap(0, Ordering::Relaxed)));
            }
            let cr = cp::COMMITS_REQUESTED.swap(0, Ordering::Relaxed);
            if cr != 0 {
                recorder.push_str(&format!("; commits requested by waiting queues {cr}"));
            }
            let ir = INLINE_RUNS.swap(0, Ordering::Relaxed);
            if ir != 0 {
                recorder.push_str(&format!("; compute-queue work run by the graphics CP {ir}x"));
            }
            crate::info!("queues/s (ms): {}{recorder}", qs.join("; "));
            let bs: [u64; 5] = std::array::from_fn(|i| BOUNDARY_STATS[i].swap(0, Ordering::Relaxed));
            if bs[0] != 0 {
                let ms = |v: u64| v as f64 / bs[0] as f64 / 1e6;
                let with_event = (bs[0] - bs[4]).max(1) as f64;
                crate::info!(
                    "frame boundary (ms per frame after the graphics CP finished the flip submission): its wait for the next submission {:.2}, the title's flip event {:.2} (in {} of {} frames before the next submission was taken), the next submission's arrival {:.2}",
                    ms(bs[1]),
                    bs[2] as f64 / with_event / 1e6,
                    bs[0] - bs[4],
                    bs[0],
                    ms(bs[3])
                );
            }
            let ts: [u64; 5] = std::array::from_fn(|i| TAIL_STATS[i].swap(0, Ordering::Relaxed));
            if ts[0] != 0 {
                let ms = |v: u64| v as f64 / ts[0] as f64 / 1e6;
                let cs: [u64; 3] = std::array::from_fn(|i| CAPTURE_STATS[i].swap(0, Ordering::Relaxed));
                let cp_parts: [u64; 3] = std::array::from_fn(|i| cp::CAPTURE_PARTS[i].swap(0, Ordering::Relaxed));
                let per_us = render::TSC_PER_US.load(Ordering::Relaxed).max(1) as f64;
                crate::info!("PM4 capture parts/s: {} buffers, copying {:.2} ms, scanning {:.2} ms", cp_parts[0], cp_parts[1] as f64 / per_us / 1e3, cp_parts[2] as f64 / per_us / 1e3);
                crate::info!("frame tail (ms per frame, after the graphics CP finished the frame): its last batch done on the GPU {:.2}, its end-of-pipe actions {:.2}, the title's next submission {:.2}, taken up {:.2} ({} frames); PM4 captures {} ({:.2} ms, {} KiB); batches split by a context switch {:?}; end-of-pipe actions performed early {} (in flight then: batches {}, eager write-backs {} of {} KiB, in-place accesses {}, other end-of-pipe writes {}; nothing of those {} times)", ms(ts[1]), ms(ts[2]), ms(ts[3]), ms(ts[4]), ts[0], cs[0], cs[1] as f64 / 1e6, cs[2] * 4 >> 10, (0..32).filter_map(|q| { let n = render::CTX_SUBMITS[q].swap(0, Ordering::Relaxed); (n > 0).then_some((q, n)) }).collect::<Vec<_>>(), render::EARLY_DONE.swap(0, Ordering::Relaxed), render::EARLY_INFLIGHT[0].swap(0, Ordering::Relaxed), render::EARLY_INFLIGHT[1].swap(0, Ordering::Relaxed), render::EARLY_INFLIGHT[2].swap(0, Ordering::Relaxed) >> 10, render::EARLY_INFLIGHT[3].swap(0, Ordering::Relaxed), render::EARLY_INFLIGHT[4].swap(0, Ordering::Relaxed), render::EARLY_INFLIGHT[5].swap(0, Ordering::Relaxed));
            }
        }
        // The title's submissions: time in `submit` on its threads.
        static LAST_SUB: Mutex<[u64; 5]> = Mutex::new([0; 5]);
        let now_sub = [SUBMITS.load(Ordering::Relaxed), SUBMIT_DWORDS.load(Ordering::Relaxed), SUBMIT_NS[0].load(Ordering::Relaxed), SUBMIT_NS[2].load(Ordering::Relaxed), SUBMIT_NS[3].load(Ordering::Relaxed)];
        let d: [u64; 5] = {
            let mut last = LAST_SUB.lock();
            let d = std::array::from_fn(|k| now_sub[k].wrapping_sub(last[k]));
            *last = now_sub;
            d
        };
        {
            use crate::hle::kernel::time::SLEEPS;
            crate::info!("title sleeps/s: {} yielded, {} slept", SLEEPS[0].swap(0, Ordering::Relaxed), SLEEPS[1].swap(0, Ordering::Relaxed));
            if let Some(s) = render::wb_census_report() {
                crate::info!("{s}");
            }
            if let Some(s) = wblost::report() {
                crate::info!("{s}");
            }
            if crate::tune::get(crate::tune::WB_DIFF) != 0 {
                let d: [u64; 6] = std::array::from_fn(|i| render::WB_DIFF_STATS[i].swap(0, Ordering::Relaxed));
                crate::info!("page-marked write-backs/s merged by dword (`tune wb_diff`): snapshots {} ({} MiB), without room {}; pages merged {} (dwords the CPU's value won {}), pages written whole {}", d[0], d[1] >> 20, d[2], d[3], d[4], d[5]);
            }
            if crate::tune::get(crate::tune::WB_EXACT) != 0 {
                let (all, wrote) = (render::WB_EXACT_BYTES[0].swap(0, Ordering::Relaxed), render::WB_EXACT_BYTES[1].swap(0, Ordering::Relaxed));
                crate::info!("written copies/s (`tune wb_exact`): {} KiB, of them changed by their shaders and written back {} KiB", all >> 10, wrote >> 10);
            }
            if crate::tune::get(crate::tune::FLIP_WAIT) != 0 {
                use crate::hle::libs::videoout::FLIP_WAITS;
                let (n, ns) = (FLIP_WAITS[0].swap(0, Ordering::Relaxed), FLIP_WAITS[1].swap(0, Ordering::Relaxed));
                crate::info!("flips/s that waited for their frame's batches (`tune flip_wait`): {n}, {:.1} ms", ns as f64 / 1e6);
            }
        }
        {
            let n = crate::falloc::LARGE_ALLOCS[0].swap(0, Ordering::Relaxed);
            let bytes = crate::falloc::LARGE_ALLOCS[1].swap(0, Ordering::Relaxed);
            let c = crate::mem::COMMITTED[0].swap(0, Ordering::Relaxed);
            let d = crate::mem::COMMITTED[1].swap(0, Ordering::Relaxed);
            crate::info!("large blocks from the system heap/s: {n} ({} MiB); guest memory committed {} MiB, decommitted {} MiB; page faults so far {}", bytes >> 20, c >> 20, d >> 20, crate::mem::process_page_faults());
        }
        crate::info!("submits/s: {} ({} MiB captured); in submit: capture {} ms, queue lock {} ms, back-pressure {} ms", d[0], d[1] * 4 >> 20, d[2] / 1_000_000, d[3] / 1_000_000, d[4] / 1_000_000);
        if let Some(s) = crate::hle::kernel::sync::lock_report(hz) {
            crate::info!("{s}");
        }
        if let Some(s) = crate::mem::map_hold_report() {
            crate::info!("{s}");
        }
        if let Some(s) = cp::run_breaks_report() {
            crate::info!("{s}");
        }
        if let Some(s) = render::copyin_report() {
            crate::info!("{s}");
        }
        let mut fills: Vec<((u64, u64, &'static str), (u64, u64))> = render::VCACHE_FILL_SITES.lock().take().map(|m| m.into_iter().collect()).unwrap_or_default();
        if !fills.is_empty() {
            fills.sort_by_key(|&(_, (_, bytes))| std::cmp::Reverse(bytes));
            let total: u64 = fills.iter().map(|&(_, (_, b))| b).sum();
            let top: Vec<String> = fills.iter().take(8).map(|&((b, s, why), (n, bytes))| format!("{n} x {b:#x}+{s:#x} {why} ({} KiB)", bytes >> 10)).collect();
            let ci: [u64; 2] = std::array::from_fn(|i| render::COPYIN_STATS[i].swap(0, Ordering::Relaxed));
            crate::info!("mirror copy-ins/s: {} MiB for {} bindings ({} copies in their batch, {} ahead of it); largest: {}", total >> 20, fills.iter().map(|f| f.1.0).sum::<u64>(), ci[0], ci[1], top.join(", "));
        }
        let mut wbs: Vec<((u64, u64, bool), u64)> = render::WRITEBACK_SITES.lock().take().map(|m| m.into_iter().collect()).unwrap_or_default();
        if !wbs.is_empty() {
            wbs.sort_by_key(|&((_, size, _), n)| std::cmp::Reverse(size * n));
            let total: u64 = wbs.iter().map(|&((_, s, _), n)| s * n).sum();
            let top: Vec<String> = wbs.iter().take(8).map(|&((b, s, m), n)| format!("{n} x {b:#x}+{s:#x}{}", if m { " (mirror)" } else { "" })).collect();
            static LAST: AtomicU64 = AtomicU64::new(0);
            static LAST_NS: AtomicU64 = AtomicU64::new(0);
            let sum = render::WB_BYTES_SUM.load(Ordering::Relaxed);
            let done = sum - LAST.swap(sum, Ordering::Relaxed);
            let ns = render::WB_NS_SUM.load(Ordering::Relaxed);
            let took = ns - LAST_NS.swap(ns, Ordering::Relaxed);
            static LAST_R: AtomicU64 = AtomicU64::new(0);
            static LAST_RNS: AtomicU64 = AtomicU64::new(0);
            let (r, rns) = (render::WB_RESETS.load(Ordering::Relaxed), render::WB_RESET_NS.load(Ordering::Relaxed));
            let (resets, reset_ns) = (r - LAST_R.swap(r, Ordering::Relaxed), rns - LAST_RNS.swap(rns, Ordering::Relaxed));
            crate::info!("write-backs/s: {} MiB registered in {} ranges, {} MiB written back in {} ms (write-watch resets: {resets} in {} ms); small reads from the mirror {}; largest: {}", total >> 20, wbs.iter().map(|u| u.1).sum::<u64>(), done >> 20, took / 1_000_000, reset_ns / 1_000_000, render::HELD_READS.swap(0, Ordering::Relaxed), top.join(", "));
        }
    }
    *prev = Some(now);
}
