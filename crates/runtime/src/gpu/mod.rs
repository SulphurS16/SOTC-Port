//! GPU emulation front end: submission queues, compute rings and events.

pub mod cp;
pub mod desc;
pub mod lod_stats;
pub mod pm4;
pub mod prefetch;
pub mod render;
pub mod resources;
pub mod shaders;
pub mod texdump;
pub mod tiling;
pub mod shader_dump;
pub mod vk;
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
    pub captured: cp::Captured,
    /// When the title submitted it (frame pacing attribution).
    pub submitted: std::time::Instant,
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
    /// Where the compute pipeline prefetch scanned up to (`prefetch`).
    pub scanned_dw: u32,
}

struct ComputeQueue {
    ring: Mutex<ComputeRing>,
    cv: Condvar,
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

/// Label changes, for WAIT_REG_MEM waiters (`wait_labels`): bumped when a
/// batch is registered (its end-of-pipe values become pending, see
/// `render::pending_label_value`), when a completed batch's writes have
/// landed and when a command processor writes memory directly. Values the
/// title's CPU code writes are not announced: waiters time out after a
/// millisecond and look again.
pub static LABEL_GEN: AtomicU64 = AtomicU64::new(0);
static LABEL_WAITERS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static LABEL_MX: Mutex<()> = Mutex::new(());
static LABEL_CV: Condvar = Condvar::new();

/// Announces a label change (cheap when nobody waits).
pub fn labels_changed() {
    LABEL_GEN.fetch_add(1, Ordering::SeqCst);
    if LABEL_WAITERS.load(Ordering::SeqCst) != 0 {
        let _g = LABEL_MX.lock();
        LABEL_CV.notify_all();
    }
}

/// Waits until `labels_changed` runs after `seen` was read from `LABEL_GEN`
/// (returns at once if it already has), or for `timeout`. (Callers re-check
/// their condition after reading `seen`, then wait: no change is missed.)
pub fn wait_labels(seen: u64, timeout: std::time::Duration) {
    LABEL_WAITERS.fetch_add(1, Ordering::SeqCst);
    {
        let mut g = LABEL_MX.lock();
        if LABEL_GEN.load(Ordering::SeqCst) == seen {
            LABEL_CV.wait_for(&mut g, timeout);
        }
    }
    LABEL_WAITERS.fetch_sub(1, Ordering::SeqCst);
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
        pr.fetch_add(1, Ordering::Relaxed);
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

#[inline]
pub fn set_phase(p: u8, arg: u64) {
    PHASE.store(((p as u64) << 56) | (arg & ((1 << 56) - 1)), Ordering::Relaxed);
    PROGRESS.fetch_add(1, Ordering::Relaxed);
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
        if tick % 10 == 0 {
            perf_log(&mut perf_prev);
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
            continue;
        }
        if !reported && since.elapsed() > std::time::Duration::from_millis(500) {
            reported = true;
            let p = (ph >> 56) as usize;
            crate::warn!(
                "GPU stall: no progress for {} ms in {} ({:#x}); queued submissions {}",
                since.elapsed().as_millis(),
                phase::NAMES.get(p).copied().unwrap_or("?"),
                ph & ((1 << 56) - 1),
                GFX.get().map(|q| q.pending.lock().len()).unwrap_or(0)
            );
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
        labels_changed();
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
        q
    })
}

/// Debug (SOTC_PM4_CAPTURE=1): execute command buffers as fetched at submit
/// time instead of reading them live. Live reading is what the hardware does
/// and is required: titles patch submitted command buffers (e.g. calls to
/// worker command lists written into reserved slots after submission).
/// Command buffers (and the indirect buffers they call) are snapshotted at
/// submission and executed from the snapshot: the title rewrites its DCBs
/// once it believes the GPU is done with them, which can happen while our
/// command processor still lags behind. `SOTC_PM4_CAPTURE=0` executes live.
fn pm4_capture() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_PM4_CAPTURE").map(|v| v != "0").unwrap_or(true))
}

/// Adds the time from its creation to its drop to a counter (ns).
struct WaitNs<'a>(&'a AtomicU64, std::time::Instant);

impl Drop for WaitNs<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(self.1.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// SOTC_PERF: time in `submit` on the title's threads (ns): command buffer
/// capture, the prefetch scan, the queue lock and back-pressure waits; and the
/// dwords captured.
pub static SUBMIT_NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub static SUBMIT_DWORDS: AtomicU64 = AtomicU64::new(0);

pub fn submit(mut s: Submission) {
    let t0 = std::time::Instant::now();
    if pm4_capture() || pm4_check() {
        let roots: Vec<(u64, u32)> = s.dcb.iter().chain(s.ccb.iter()).copied().filter(|&(a, n)| a != 0 && n != 0).collect();
        s.captured = cp::capture(&roots);
        SUBMIT_DWORDS.fetch_add(s.captured.values().map(|w| w.len() as u64).sum(), Ordering::Relaxed);
    }
    let t1 = std::time::Instant::now();
    prefetch::scan_submission(&s.dcb, &s.captured);
    let t2 = std::time::Instant::now();
    let q = gfx_queue();
    SUBMITS.fetch_add(1, Ordering::Relaxed);
    let mut g = q.pending.lock();
    let t3 = std::time::Instant::now();
    SUBMIT_NS[0].fetch_add(t1.duration_since(t0).as_nanos() as u64, Ordering::Relaxed);
    SUBMIT_NS[1].fetch_add(t2.duration_since(t1).as_nanos() as u64, Ordering::Relaxed);
    SUBMIT_NS[2].fetch_add(t3.duration_since(t2).as_nanos() as u64, Ordering::Relaxed);
    g.push_back(s);
    q.cv.notify_one();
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

fn gfx_thread() {
    crate::log::set_thread_name("GPU-gfx");
    crate::thread::raise_priority();
    let q = gfx_queue();
    let mut cp = CommandProcessor::new("gfx");
    cp.trace = crate::log::enabled(crate::log::Level::Trace);
    let mut hooks = render::VkHooks { fallback: NullRenderer { logged: 0, gfx: true } };
    let mut busy = std::time::Duration::ZERO;
    let mut processed: u64 = 0;
    let started = std::time::Instant::now();
    loop {
        set_phase(phase::IDLE, 0);
        let mut s = {
            let mut g = q.pending.lock();
            while g.is_empty() {
                q.cv.wait(&mut g);
            }
            g.pop_front().unwrap()
        };
        set_phase(phase::PACKET, s.dcb.first().map(|d| d.0).unwrap_or(0));
        if let Some(r) = render::RENDERER.lock().as_mut() {
            r.new_epoch(render::EpochKind::Graphics);
        }
        let t_start = std::time::Instant::now();
        let has_flip = s.flip.is_some();
        let captured = std::sync::Arc::new(std::mem::take(&mut s.captured));
        let exec_captured = if pm4_capture() { captured.clone() } else { std::sync::Arc::new(cp::Captured::new()) };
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
        cp.run(&mut de, &mut ce, &mut hooks);
        // (Coalescing, `tune::COALESCE`: the next queued submission continues
        // this batch; its end-of-pipe actions stay pending in the CP, where
        // memory waits on them are resolved as before.)
        let coalesce = !has_flip && crate::tune::get(crate::tune::COALESCE) != 0 && !q.pending.lock().is_empty();
        if !coalesce {
            cp.commit(&mut hooks);
            // Close the batch at the end of each title submission so shader
            // results the title may poll for reach memory without further work.
            if let Some(r) = render::RENDERER.lock().as_mut() {
                r.submit_batch(Vec::new());
            }
        }
        if let Some(f) = s.flip {
            let ended = FRAMES.fetch_add(1, Ordering::Relaxed);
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
        }
        busy += t_start.elapsed();
        GFX_CPU_100NS.store(thread_cpu_100ns(), Ordering::Relaxed);
        processed += 1;
        if crate::sampler::active() && t_start.elapsed() >= crate::sampler::spike_threshold() {
            crate::sampler::spike(t_start, std::time::Instant::now(), format!("submission {processed} ({} DCBs{})", s.dcb.len(), if has_flip { ", flip" } else { "" }));
        }
        q.done.notify_all();
        let n = processed;
        if n <= 3 || n % 600 == 0 || REPORT_REQUEST.swap(false, Ordering::Relaxed) {
            crate::info!("gfx: submission {} done; busy {:.1}s of {:.1}s; queued {}; stats {:?}", n, busy.as_secs_f64(), started.elapsed().as_secs_f64(), q.pending.lock().len(), cp.stats);
            if let Some(r) = render::RENDERER.lock().as_ref() {
                crate::info!("renderer: draws {} dispatches {} skipped {} images {} pipelines {}; write-backs skipped for reused memory {}; reused render targets sampled from guest memory {}; texture validations settled by edge pages {}", r.draws, r.dispatches, r.skipped, r.image_count(), r.pipeline_count(), r.reused_skips(), r.reused_targets(), r.edge_skips());
                let ub = r.upload_bytes;
                crate::info!("buffer copies: written {} MiB, misaligned {} MiB, pending writes {} MiB, indices {} MiB; read-only bindings reusing a copy of this batch {} ({} MiB not copied)", ub[0] >> 20, ub[1] >> 20, ub[2] >> 20, ub[3] >> 20, r.upload_memo_hits[0], r.upload_memo_hits[1] >> 20);
                crate::info!("render targets (de)tiled on the GPU: reloads {}, write-backs {}; textures detiled on the GPU {}; ring-full retries {}", r.gpu_remaps[0], r.gpu_remaps[1], r.gpu_tex_uploads, r.ring_retries);
                let mips: Vec<String> = render::GPU_MIP_STAT_NAMES.iter().zip(render::GPU_MIP_STATS.iter()).map(|(n, v)| format!("{n} {}", v.load(Ordering::Relaxed))).collect();
                crate::info!("GPU mip-chain/BC texture path: {}", mips.join(", "));
                crate::info!("texture validations: {} unwritten, {} hashed ({} MiB hashed in total)", r.writes.clean, r.writes.dirty, r.hashed_bytes >> 20);
                let cf: Vec<u64> = shaders::CONTROL_FLOW.iter().map(|c| c.load(Ordering::Relaxed)).collect();
                crate::info!("shader translations: {} straight-line, {} structured, {} as a dispatcher loop", cf[0], cf[1], cf[2]);
                crate::info!(
                    "compute pipeline prefetch: {} built ahead, {} taken by dispatches, {} ms waited for builds in progress",
                    prefetch::PREFETCHED.load(Ordering::Relaxed),
                    prefetch::TAKEN.load(Ordering::Relaxed),
                    prefetch::WAIT_NS.load(Ordering::Relaxed) / 1_000_000
                );
                if let Some((mib, n, copied, hits)) = r.vcache_stats() {
                    let (big, valid, gran) = r.vcache_usage();
                    let big: Vec<String> = big.iter().map(|(lo, m, v)| format!("{lo:#x} {m} MiB ({v} current)")).collect();
                    crate::info!("VRAM mirrors: {mib} MiB in {n} windows ({valid} MiB of current pages; in 64 KiB / 1 / 2 / 4 MiB granules {} / {} / {} / {} MiB); {copied} MiB copied in; {hits} bindings served; windows of 64+ MiB: {}", gran[0], gran[1], gran[2], gran[3], big.join(", "));
                }
                crate::info!("{}", r.vram_report());
                crate::info!("EVENT_WRITE types: {}", cp::event_type_counts());
                let k: Vec<u64> = render::SYNC_WAIT_KIND_NS.iter().map(|a| a.load(Ordering::Relaxed) / 1_000_000).collect();
                crate::info!("CP sync waits (ms, total): for eop actions {}, write-backs {}, huge in-place writes {}, in-place writes {}; CP writes behind in-place reads {}; virtual waits {}, in-batch waits {}", k[0], k[1], k[2], k[3], k[4], cp.stats.virtual_waits, cp.stats.inbatch_waits);
                crate::info!("shader preparations synchronized with GPU writes: {}; scatter dispatches narrowed: {}; copy/fill kernels as image operations: {}; fast clears decided on the GPU: {}", r.prepare_syncs, r.scatters, r.elided, r.meta_gpu);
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
                if render::perf_on() {
                    let mut bs: Vec<((&str, u32), (u64, u64))> = render::BATCH_SITES.lock().take().unwrap_or_default().into_iter().collect();
                    bs.sort_by(|x, y| y.1 .0.cmp(&x.1 .0));
                    let bs: Vec<String> = bs.iter().take(12).map(|((f, l), (n, c))| format!("{f}:{l} {n}x ({:.1} cmds)", *c as f64 / *n as f64)).collect();
                    crate::info!("batches by closing call site since last report: {}", bs.join(", "));
                    let mut up: Vec<(String, (u64, u64))> = render::UPLOAD_SITES.lock().take().unwrap_or_default().into_iter().collect();
                    up.sort_by(|x, y| y.1 .1.cmp(&x.1 .1));
                    crate::info!("texture uploads since last report: {} textures, {} uploads, {} ms reading", up.len(), up.iter().map(|x| x.1 .0).sum::<u64>(), up.iter().map(|x| x.1 .1).sum::<u64>() / 1000);
                    for (s, (n, us)) in up.iter().take(8) {
                        crate::info!("  {n:5}x {:7.1} ms  {s}", *us as f64 / 1000.0);
                    }
                    for (name, m) in [
                        ("render targets made older than guest memory by buffer writes (writer, range, target)", &render::NEWER_SITES),
                        ("render-target reloads (target, at shader)", &render::RELOAD_SITES),
                        ("shader preparations that waited for pending GPU writes (reader, address, write)", &render::GUARD_SITES),
                    ] {
                        let mut v: Vec<(String, u64)> = m.lock().take().unwrap_or_default().into_iter().collect();
                        v.sort_by(|x, y| y.1.cmp(&x.1));
                        crate::info!("{name} since last report: {} kinds, {} total", v.len(), v.iter().map(|x| x.1).sum::<u64>());
                        for (s, n) in v.iter().take(12) {
                            crate::info!("  {n:6}x {s}");
                        }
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
                    for (label, n, ns) in prof.iter().take(40) {
                        crate::info!("  {:9.2} ms {:6}x {:8.1} us  {}", *ns as f64 / 1e6, n, *ns as f64 / 1e3 / *n as f64, label);
                    }
                }
                for (m, c) in r.top_reports(6) {
                    crate::info!("  {c:>8} x {}", m.chars().take(160).collect::<String>());
                }
                let parts: Vec<String> = render::PROF_NAMES.iter().zip(r.prof.iter()).map(|(n, d)| format!("{n} {:.2}s", d.as_secs_f64())).collect();
                crate::info!("renderer time: {}", parts.join(", "));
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
    let cq: &'static ComputeQueue = Box::leak(Box::new(ComputeQueue {
        ring: Mutex::new(ComputeRing { base, size_dw, read_ptr_addr: read_ptr, read_dw: 0, pending_to: None, scanned_dw: 0 }),
        cv: Condvar::new(),
    }));
    {
        let mut c = COMPUTE.lock();
        if c.len() <= vq {
            c.resize(vq + 1, None);
        }
        c[vq] = Some(cq);
    }
    let name = format!("GPU-acb{pipe}.{queue}");
    let tname = name.clone();
    crate::thread::spawn_host(&name, 8 << 20, Box::new(move || compute_thread(cq, tname, vq))).expect("compute thread");
    crate::info!("compute queue pipe {pipe} queue {queue} ring {base:#x} ({size_dw} dw) rptr {read_ptr:#x} -> vqueue {vq}");
    vq as i32
}

pub fn ding_dong(vq: u32, next_dw: u32) {
    if std::env::var_os("SOTC_COMPUTE_LOG").is_some() {
        crate::info!("DingDong vq {vq} -> {next_dw:#x}");
    }
    let c = COMPUTE.lock().get(vq as usize).copied().flatten();
    match c {
        Some(cq) => {
            let (base, size, from, to) = {
                let mut r = cq.ring.lock();
                r.pending_to = Some(next_dw);
                let to = next_dw & (r.size_dw - 1);
                let from = std::mem::replace(&mut r.scanned_dw, to);
                (r.base, r.size_dw, from, to)
            };
            cq.cv.notify_one();
            prefetch::scan_ring(base, size, from, to);
        }
        None => crate::error!("sceGnmDingDong on unmapped vqueue {vq}"),
    }
}

fn compute_thread(cq: &'static ComputeQueue, name: String, vq: usize) {
    crate::log::set_thread_name(&name);
    crate::thread::raise_priority();
    let mut cp = CommandProcessor::new(&name);
    cp.queue = vq;
    let mut hooks = render::VkHooks { fallback: NullRenderer { logged: 0, gfx: false } };
    loop {
        let (base, size, from, to, rptr) = {
            set_qphase(vq, phase::IDLE, 0);
            let mut r = cq.ring.lock();
            while r.pending_to.is_none() {
                cq.cv.wait(&mut r);
            }
            let to = r.pending_to.take().unwrap() & (r.size_dw - 1);
            (r.base, r.size_dw, r.read_dw, to, r.read_ptr_addr)
        };
        // The title may have written guest memory before ringing: textures
        // and cached buffers this queue's work reads are validated again.
        if let Some(r) = render::RENDERER.lock().as_mut() {
            r.new_epoch(render::EpochKind::Compute);
        }
        // Execute [from, to) with wrap-around.
        let mut pos = from;
        while pos != to {
            let end = if to > pos { to } else { size };
            let mut s = Stream::new(base + pos as u64 * 4, end - pos);
            cp.run_single(&mut s, Engine::Compute, &mut hooks);
            pos = end % size;
        }
        set_qphase(vq, phase::SUBMIT_WAIT, to as u64);
        cp.commit(&mut hooks);
        if let Some(r) = render::RENDERER.lock().as_mut() {
            r.submit_batch(Vec::new());
        }
        if std::env::var_os("SOTC_COMPUTE_LOG").is_some() {
            let mut words = Vec::new();
            let mut p = from;
            while p != to && words.len() < 64 {
                words.push(format!("{:08x}", unsafe { std::ptr::read_volatile((base + p as u64 * 4) as *const u32) }));
                p = (p + 1) % size;
            }
            crate::info!("compute vq {vq}: executed [{from:#x}, {to:#x}) packets {}: {}", cp.stats.packets, words.join(" "));
        }
        cq.ring.lock().read_dw = to;
        if rptr != 0 {
            unsafe { std::ptr::write_volatile(rptr as *mut u32, to) };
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
    ww_cached: u64,
    cpu_epochs: u64,
    gfx_cpu: u64,
    proc_cpu: u64,
    batches: u64,
    dprof: [u64; 8],
    dprof_draws: u64,
    dsub: [u64; 6],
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

/// Debug (SOTC_PERF=1): the clock the cores run at, in MHz, from a dependent
/// multiply-rotate chain (4 cycles a step: 3 for the 64-bit multiply, 1 for
/// the rotate; no algebra shortens it) timed by this thread's own cycle
/// counter (time-stamp counter ticks, `tsc_hz`, while it runs: preemption
/// does not count; the shortest of three runs). The host's power management
/// moves it severalfold within and between runs: compare per-unit costs at
/// similar clocks.
fn clock_probe_mhz(tsc_hz: f64) -> f64 {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    const STEPS: u32 = 100_000;
    let a = std::hint::black_box(0x5851_F42D_4C95_7F2Du64);
    let mut best = u64::MAX;
    for _ in 0..3 {
        let (mut c0, mut c1) = (0u64, 0u64);
        unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c0) };
        let mut x = std::hint::black_box(1u64);
        for _ in 0..STEPS {
            x = x.wrapping_mul(a).rotate_left(17);
        }
        std::hint::black_box(x);
        unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c1) };
        best = best.min(c1.saturating_sub(c0).max(1));
    }
    (STEPS * 4) as f64 * tsc_hz / best as f64 / 1e6
}

/// Debug (SOTC_PERF=1): per-second GPU-thread activity.
fn perf_log(prev: &mut Option<PerfSnap>) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("SOTC_PERF").is_some()) {
        return;
    }
    let Some(g) = render::RENDERER.try_lock_for(std::time::Duration::from_millis(200)) else { return };
    let Some(r) = g.as_ref() else { return };
    let now = PerfSnap {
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
        ww_cached: r.writes.cached,
        cpu_epochs: CPU_EPOCH.load(Ordering::Relaxed),
        gfx_cpu: GFX_CPU_100NS.load(Ordering::Relaxed),
        proc_cpu: process_cpu_100ns(),
        batches: r.last_seq,
        dprof: r.dprof,
        dprof_draws: r.dprof_draws,
        dsub: r.dsub,
        tsc: unsafe { core::arch::x86_64::_rdtsc() },
    };
    drop(g);
    if let Some(p) = prev {
        let fl: Vec<String> = render::FLUSH_REASONS.iter().zip(now.flushes.iter().zip(p.flushes.iter())).filter(|(_, (a, b))| a != b).map(|(n, (a, b))| format!("{n} {}", a - b)).collect();
        let pr: Vec<String> = render::PROF_NAMES.iter().zip(now.prof.iter().zip(p.prof.iter())).map(|(n, (a, b))| format!("{n} {}ms", (*a - *b).as_millis())).collect();
        let vram = vk::try_ctx().and_then(|c| c.vram()).map(|(u, b)| format!(" | vram {}/{} MiB", u >> 20, b >> 20)).unwrap_or_default();
        // Pipelines created this second (compiles on cache misses).
        let made = render::PIPELINES_MADE.swap(0, Ordering::Relaxed);
        let pns = render::PIPELINE_NS.swap(0, Ordering::Relaxed);
        let slowest = render::PIPELINE_SLOWEST.lock().take();
        let vram = format!("{vram} | pipelines {made} in {} ms", pns / 1_000_000);
        if let Some((ns, what)) = slowest.filter(|s| s.0 >= 500_000_000) {
            crate::info!("slow pipeline creation: {} ms ({what})", ns / 1_000_000);
        }
        // Draw phases in µs per draw (time-stamp counter, rate from this
        // second's wall time).
        static LAST_T: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let now_t = std::time::Instant::now();
        let secs = LAST_T.lock().replace(now_t).map_or(1.0, |t| now_t.duration_since(t).as_secs_f64().max(1e-3));
        let hz = now.tsc.wrapping_sub(p.tsc) as f64 / secs;
        let nd = now.dprof_draws.saturating_sub(p.dprof_draws).max(1) as f64;
        let ph: Vec<String> = render::DRAW_PHASES.iter().enumerate().map(|(i, n)| format!("{n} {:.1}", now.dprof[i].wrapping_sub(p.dprof[i]) as f64 / hz * 1e6 / nd)).collect();
        let ds: Vec<String> = render::DESC_PARTS.iter().enumerate().map(|(i, n)| format!("{n} {:.1}", now.dsub[i].wrapping_sub(p.dsub[i]) as f64 / hz * 1e6 / nd)).collect();
        crate::info!("draw µs/draw: {}; descriptor parts (all commands, per draw): {}", ph.join(", "), ds.join(", "));
        crate::info!(
            "perf/s: flips {} draws {} dispatches {} passes {} barriers {} batches {} cpu epochs {} write-watch queries {} ({} pages; {} checks answered by this epoch's) uploads {} hashed {} MB | gpu busy {}ms (executing {}ms), cp sync waits {}ms, GPU thread CPU {}ms, process CPU {}ms, core clock {:.0} MHz | flushes [{}] | {}{}",
            now.frames - p.frames,
            now.draws - p.draws,
            now.dispatches - p.dispatches,
            now.passes - p.passes,
            now.barriers - p.barriers,
            now.batches - p.batches,
            now.cpu_epochs - p.cpu_epochs,
            now.harvests - p.harvests,
            now.harvest_pages - p.harvest_pages,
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
        // The largest buffer uploads of the second (base, bytes, written).
        let mut ups: Vec<((u64, u64, bool), u64)> = render::BUFFER_UPLOAD_SITES.lock().take().map(|m| m.into_iter().collect()).unwrap_or_default();
        if !ups.is_empty() {
            ups.sort_by_key(|&((_, size, _), n)| std::cmp::Reverse(size * n));
            let total: u64 = ups.iter().map(|&((_, s, _), n)| s * n).sum();
            let top: Vec<String> = ups.iter().take(8).map(|&((b, s, w), n)| format!("{n} x {b:#x}+{s:#x}{}", if w { " (written)" } else { "" })).collect();
            crate::info!("buffer uploads/s: {} MiB in {} bindings; largest: {}", total >> 20, ups.iter().map(|u| u.1).sum::<u64>(), top.join(", "));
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
            static LAST_XQ: AtomicU64 = AtomicU64::new(0);
            let xq = cp::XQUEUE_WAIT_COUNT.load(Ordering::Relaxed);
            crate::info!("queues/s (ms): {}; cross-queue in-batch waits {}", qs.join("; "), xq - LAST_XQ.swap(xq, Ordering::Relaxed));
        }
        // The title's submissions: time in `submit` on its threads.
        static LAST_SUB: Mutex<[u64; 6]> = Mutex::new([0; 6]);
        let now_sub = [SUBMITS.load(Ordering::Relaxed), SUBMIT_DWORDS.load(Ordering::Relaxed), SUBMIT_NS[0].load(Ordering::Relaxed), SUBMIT_NS[1].load(Ordering::Relaxed), SUBMIT_NS[2].load(Ordering::Relaxed), SUBMIT_NS[3].load(Ordering::Relaxed)];
        let d: [u64; 6] = {
            let mut last = LAST_SUB.lock();
            let d = std::array::from_fn(|k| now_sub[k].wrapping_sub(last[k]));
            *last = now_sub;
            d
        };
        crate::info!("submits/s: {} ({} MiB captured); in submit: capture {} ms, prefetch scan {} ms, queue lock {} ms, back-pressure {} ms", d[0], d[1] * 4 >> 20, d[2] / 1_000_000, d[3] / 1_000_000, d[4] / 1_000_000, d[5] / 1_000_000);
        if let Some(s) = crate::hle::kernel::sync::lock_report(hz) {
            crate::info!("{s}");
        }
        let mut fills: Vec<((u64, u64, &'static str), (u64, u64))> = render::VCACHE_FILL_SITES.lock().take().map(|m| m.into_iter().collect()).unwrap_or_default();
        if !fills.is_empty() {
            fills.sort_by_key(|&(_, (_, bytes))| std::cmp::Reverse(bytes));
            let total: u64 = fills.iter().map(|&(_, (_, b))| b).sum();
            let top: Vec<String> = fills.iter().take(8).map(|&((b, s, why), (n, bytes))| format!("{n} x {b:#x}+{s:#x} {why} ({} KiB)", bytes >> 10)).collect();
            crate::info!("mirror copy-ins/s: {} MiB for {} bindings; largest: {}", total >> 20, fills.iter().map(|f| f.1.0).sum::<u64>(), top.join(", "));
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
            crate::info!("write-backs/s: {} MiB registered in {} ranges, {} MiB written back in {} ms (write-watch resets: {resets} in {} ms); largest: {}", total >> 20, wbs.iter().map(|u| u.1).sum::<u64>(), done >> 20, took / 1_000_000, reset_ns / 1_000_000, top.join(", "));
        }
    }
    *prev = Some(now);
}
