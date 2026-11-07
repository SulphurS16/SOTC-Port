//! Timeline of command processing and GPU execution over a few frames
//! (control `timeline <flips>`, or `replay <n> .. tl` over replayed
//! iterations; adapted from another port's `gpu/timeline.rs`,
//! docs/REFERENCE-DS.md): spans of the command processors' tracks --
//! `gpu-gfx` (the graphics CP), `gpu-acb` (the compute queues' CPs, on
//! whichever thread runs them), `gpu-gfx-par<k>` (recording workers) --
//! recording a batch (its first command to its submit), label waits with the
//! track whose batch wrote the label, the graphics CP idle for want of a
//! title submission, parallel-chunk collection; the recorder's vkQueueSubmit
//! calls (`vk submit`), the completion thread's end-of-pipe actions
//! (`gpu-complete`) and, with VK_EXT_calibrated_timestamps, every batch's
//! execution on the GPU (`GPU`, its timestamps put on the CPU clock).
//! Written to `timeline-<flip>.json` in the run directory (Chrome trace
//! format: ui.perfetto.dev, chrome://tracing); `tools/timeline.py`
//! summarizes it, `tools/critpath.py` walks each frame's critical path.

use parking_lot::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

static ON: AtomicBool = AtomicBool::new(false);
static FLIPS_LEFT: AtomicU32 = AtomicU32::new(0);
static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Spans kept at most (a Shrine frame makes a few thousand).
const MAX_SPANS: usize = 1 << 20;

#[derive(Clone)]
struct Span {
    track: String,
    name: String,
    t0: i64,
    t1: i64,
}

struct State {
    spans: Vec<Span>,
    /// A GPU timestamp and the performance counter read together,
    /// refreshed at every flip.
    cal: Option<(u64, i64)>,
    started: i64,
    /// The track whose batch (or CP write) last wrote each label.
    writers: std::collections::HashMap<u64, &'static str>,
    /// `timeline hitch <ms>`: frames of that length or more, 0 off.
    hitch_ms: u32,
    /// The last flips: `spans` then, and their time.
    flips: std::collections::VecDeque<(usize, i64)>,
    /// The flip to write the frames kept at (the slow frame's GPU spans come
    /// in after it), and files written.
    dump_at: Option<u64>,
    dumps: u32,
}

/// `timeline hitch`: frames kept around a slow one, and files at most.
const HITCH_FRAMES: usize = 5;
const HITCH_DUMPS: u32 = 60;

pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// The timeline's clock (the performance counter).
pub fn now() -> i64 {
    let mut t = 0i64;
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut t) };
    t
}

fn freq() -> i64 {
    static F: OnceLock<i64> = OnceLock::new();
    *F.get_or_init(|| {
        let mut f = 0i64;
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut f) };
        f.max(1)
    })
}

/// The start of a span while recording.
pub fn mark() -> Option<i64> {
    on().then(now)
}

/// A renderer instance's track: its batches and the GPU's runs of them.
pub fn track_of(inst: u8) -> &'static str {
    const PAR: [&str; 6] = ["gpu-gfx-par0", "gpu-gfx-par1", "gpu-gfx-par2", "gpu-gfx-par3", "gpu-gfx-par4", "gpu-gfx-par5"];
    match inst {
        0 => "gpu-gfx",
        1 => "gpu-acb",
        k => PAR[(k as usize - 2).min(PAR.len() - 1)],
    }
}

/// A command processor's track: the graphics CP's, a recording worker's,
/// the compute queues'.
pub fn cp_track(queue: usize) -> &'static str {
    if queue != 0 {
        return "gpu-acb";
    }
    match super::render::worker_inst() {
        0 => "gpu-gfx",
        k => track_of(k as u8),
    }
}

/// Ends a span begun with `mark` on `track`.
pub fn end(track: &str, t0: Option<i64>, name: impl FnOnce() -> String) {
    let Some(t0) = t0 else { return };
    let t1 = now();
    // (The name first, outside the lock: it may ask `label_writer`.)
    let name = name();
    if let Some(s) = STATE.lock().as_mut() {
        if s.spans.len() < MAX_SPANS {
            s.spans.push(Span { track: track.to_string(), name, t0, t1 });
        }
    }
}

/// `end` for spans worth a look: those of at least `us` microseconds, on a
/// track of this thread (`<what> <thread>`).
pub fn end_long(what: &str, t0: Option<i64>, us: i64, name: impl FnOnce() -> String) {
    let Some(t0) = t0 else { return };
    let t1 = now();
    if (t1 - t0) * 1_000_000 < us * freq() {
        return;
    }
    let track = format!("{what} {}", crate::log::thread_name());
    let name = name();
    if let Some(s) = STATE.lock().as_mut() {
        if s.spans.len() < MAX_SPANS {
            s.spans.push(Span { track, name, t0, t1 });
        }
    }
}

thread_local! {
    /// What this thread's HLE call waits for (`detail`).
    static DETAIL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// While recording: what the HLE call running on this thread waited for, for
/// its span (`guest_call`).
pub fn detail(f: impl FnOnce() -> String) {
    if on() {
        DETAIL.with(|d| *d.borrow_mut() = f());
    }
}

/// Forgets this thread's `detail`.
pub fn detail_clear() {
    DETAIL.with(|d| d.borrow_mut().clear());
}

/// An HLE call of `secs` ending now on this guest thread (those over 200 us,
/// `thread::hle_span`), on the thread's track: its waits, by what they wait in.
pub fn guest_call(call: &str, secs: f64) {
    let t1 = now();
    let t0 = t1 - (secs * freq() as f64) as i64;
    let d = DETAIL.with(|d| std::mem::take(&mut *d.borrow_mut()));
    let name = if d.is_empty() { call.to_string() } else { format!("{call} {d}") };
    let track = format!("guest {}", crate::log::thread_name());
    if let Some(s) = STATE.lock().as_mut() {
        if s.spans.len() < MAX_SPANS {
            s.spans.push(Span { track, name, t0, t1 });
        }
    }
}

thread_local! {
    /// This thread's command processor's innermost title markers.
    static MARKERS: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// The title's debug markers open at this thread's command processor now.
pub fn note_markers(m: &[String]) {
    MARKERS.with_borrow_mut(|s| {
        s.clear();
        for x in m.iter().rev().take(3).rev() {
            if !s.is_empty() {
                s.push_str(" / ");
            }
            s.push_str(x);
        }
    });
}

/// `note_markers`' last answer.
pub fn markers() -> String {
    MARKERS.with_borrow(|s| s.clone())
}

thread_local! {
    /// The batch whose end-of-pipe actions this thread performs (its
    /// renderer instance): the labels they write are its track's.
    static PERFORMING: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// This thread performs renderer instance `inst`'s batch's end-of-pipe
/// actions until `None`.
pub fn performing(inst: Option<u8>) {
    PERFORMING.with(|p| p.set(inst));
}

/// Label `addr` written by an end-of-pipe action this thread performs, or
/// by command processor track `cp` (its CP-time writes).
pub fn label_written(addr: u64, cp: Option<&'static str>) {
    if !on() {
        return;
    }
    let Some(track) = cp.or_else(|| PERFORMING.with(|p| p.get()).map(track_of)) else { return };
    if let Some(s) = STATE.lock().as_mut() {
        s.writers.insert(addr, track);
    }
}

/// The track that last wrote label `addr` ("unknown": none seen, e.g. the
/// title's CPU).
pub fn label_writer(addr: u64) -> &'static str {
    STATE.lock().as_ref().and_then(|s| s.writers.get(&addr).copied()).unwrap_or("unknown")
}

/// Starts recording for the next `flips` flips.
pub fn start(flips: u32) -> Result<(), String> {
    let c = super::vk::try_ctx().ok_or("no Vulkan device")?;
    let cal = c.calibrate();
    if cal.is_none() {
        crate::warn!("timeline: no calibrated timestamps (VK_EXT_calibrated_timestamps): GPU spans are left out");
    }
    *STATE.lock() = Some(State { spans: Vec::with_capacity(1 << 16), cal, started: now(), writers: Default::default(), hitch_ms: 0, flips: Default::default(), dump_at: None, dumps: 0 });
    FLIPS_LEFT.store(flips.max(1), Ordering::SeqCst);
    ON.store(true, Ordering::SeqCst);
    Ok(())
}

/// Records from now on, keeping the last frames: each frame of `ms` or more
/// goes to a file with the frames around it, up to `HITCH_DUMPS` (`timeline
/// hitch <ms>`; 0 stops). `tools/hitchmap.py` reads them.
pub fn start_hitch(ms: u32) -> Result<(), String> {
    if ms == 0 {
        ON.store(false, Ordering::SeqCst);
        *STATE.lock() = None;
        return Ok(());
    }
    start(u32::MAX)?;
    if let Some(s) = STATE.lock().as_mut() {
        s.hitch_ms = ms;
    }
    static CLOCK: std::sync::Once = std::sync::Once::new();
    CLOCK.call_once(|| {
        std::thread::spawn(clock_watch);
        std::thread::spawn(machine_watch);
    });
    Ok(())
}

/// While the timeline records: the cores' clock every millisecond or so, by a
/// dependent multiply-rotate chain (4 cycles a step, `clock_probe_mhz`) timed
/// by this thread's cycle counter, and a span on track `clock` where it falls
/// under 70% of its usual: the laptop's short dips show in the slow frames
/// they cause, all recording threads slowing at once.
fn clock_watch() {
    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    const STEPS: u32 = 5_000;
    let hz = crate::hle::kernel::time::tsc_hz_or(0) as f64;
    let a = std::hint::black_box(0x5851_F42D_4C95_7F2Du64);
    let mut usual = 0f64;
    let mut low: Option<(i64, f64)> = None;
    loop {
        if !on() {
            std::thread::sleep(std::time::Duration::from_millis(50));
            low = None;
            continue;
        }
        let (mut c0, mut c1) = (0u64, 0u64);
        unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c0) };
        let mut x = std::hint::black_box(1u64);
        for _ in 0..STEPS {
            x = x.wrapping_mul(a).rotate_left(17);
        }
        std::hint::black_box(x);
        unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c1) };
        let mhz = (STEPS * 4) as f64 * hz / c1.saturating_sub(c0).max(1) as f64 / 1e6;
        usual = (usual * 0.9995).max(mhz);
        if mhz < usual * 0.7 {
            low = Some(low.map_or((now(), mhz), |(t, m)| (t, m.min(mhz))));
        } else if let Some((t0, m)) = low.take() {
            let t1 = now();
            if let Some(s) = STATE.lock().as_mut() {
                s.spans.push(Span { track: "clock".to_string(), name: format!("clock {m:.0} MHz"), t0, t1 });
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// While the timeline records: the machine every ~50 ms on track `machine`
/// (`machine_line`), at a high priority so it looks when the title's threads
/// cannot run.
fn machine_watch() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
    let mut buf: Vec<u64> = vec![0; 1 << 17];
    let mut prev: Option<(i64, crate::thread::MachineView)> = None;
    loop {
        // (Each look is ~4 ms of a processor in the title's set: every 50 ms.)
        std::thread::sleep(std::time::Duration::from_millis(50));
        if !on() {
            prev = None;
            continue;
        }
        let t = now();
        let Some(v) = crate::thread::machine_view(&mut buf) else { continue };
        let took = now() - t;
        if let Some((t0, p)) = &prev {
            let name = machine_line(p, &v, (t - t0) as f64 / freq() as f64, took as f64 * 1e6 / freq() as f64);
            if let Some(s) = STATE.lock().as_mut() {
                s.spans.push(Span { track: "machine".to_string(), name, t0: *t0, t1: t });
            }
        }
        prev = Some((t, v));
    }
}

/// What changed between two looks `secs` apart, for `tools/hitchmap.py`:
/// `cpu`: each logical processor's busy percent; `dpc`, `int`: of that, in
/// deferred procedure calls and interrupts; `others`: other processes' ms;
/// `ours`: this process's ms; `faults`; `switches`: the job workers' context
/// switches; `states`: the title's threads as the kernel has them now.
fn machine_line(a: &crate::thread::MachineView, b: &crate::thread::MachineView, secs: f64, took_us: f64) -> String {
    use std::fmt::Write;
    let span = (secs * 1e7).max(1.0);
    let pct = |x: u64| (x as f64 / span * 100.0).round().min(100.0) as u32;
    let mut s = String::with_capacity(320);
    let d = |i: usize, k: usize| b.cpus[i][k].saturating_sub(a.cpus[i][k]);
    let n = a.cpus.len().min(b.cpus.len());
    let row = |f: &dyn Fn(usize) -> u32| (0..n).map(|i| f(i).to_string()).collect::<Vec<_>>().join(",");
    let busy = row(&|i| pct(d(i, 1).saturating_sub(d(i, 0)) + d(i, 2)));
    let _ = write!(s, "cpu {busy}; dpc {}; int {}", row(&|i| pct(d(i, 3))), row(&|i| pct(d(i, 4))));
    let hz = crate::hle::kernel::time::tsc_hz_or(1_000_000_000) as f64;
    let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessId() } as u64;
    let before: std::collections::HashMap<u64, u64> = a.processes.iter().map(|p| (p.0, p.2)).collect();
    let mut others: Vec<(f64, &str)> = Vec::new();
    let mut ours = 0.0;
    for (id, name, cycles) in &b.processes {
        let ms = cycles.saturating_sub(before.get(id).copied().unwrap_or(*cycles)) as f64 / hz * 1e3;
        if *id == me {
            ours = ms;
        } else if *id != 0 && ms >= 0.5 {
            others.push((ms, name));
        }
    }
    others.sort_by(|x, y| y.0.total_cmp(&x.0));
    let list: Vec<String> = others.iter().take(6).map(|(ms, name)| format!("{name}:{ms:.1}")).collect();
    let _ = write!(s, "; others {}; ours {ours:.1}; faults {}", list.join(","), b.faults.wrapping_sub(a.faults));
    let mut switches = 0u32;
    let mut states: Vec<String> = Vec::new();
    for (name, state, reason, n) in &b.threads {
        let job = name.starts_with("BPE JobWorkerThread");
        if job {
            let was = a.threads.iter().find(|t| t.0 == *name).map_or(*n, |t| t.3);
            switches += n.wrapping_sub(was);
        }
        if job || name == "GAME_MainThread" || name == "Game Render" || name == "Shadow Game Update" {
            let short = name.replace("BPE JobWorkerThread CPU", "W").replace("GAME_MainThread", "Main").replace("Game Render", "Render").replace("Shadow Game Update", "Update");
            states.push(format!("{short}={}", crate::thread::kernel_state_name(*state, *reason)));
        }
    }
    let _ = write!(s, "; switches {switches}; states {}; took {took_us:.0} us", states.join(","));
    s
}

/// A batch's execution on the GPU between its timestamps `begin` and `end`
/// (track `track`'s batch `seq`).
pub fn gpu(track: &str, seq: u64, begin: u64, end: u64) {
    if !on() || end < begin {
        return;
    }
    let period = super::vk::ctx().limits.timestamp_period as f64;
    let f = freq() as f64;
    let mut g = STATE.lock();
    let Some(s) = g.as_mut() else { return };
    let Some((g0, q0)) = s.cal else { return };
    let conv = |t: u64| q0 + (t.wrapping_sub(g0) as i64 as f64 * period * f / 1e9) as i64;
    if s.spans.len() < MAX_SPANS {
        s.spans.push(Span { track: "GPU".to_string(), name: format!("{track} #{seq}"), t0: conv(begin), t1: conv(end) });
    }
}

/// Flip `n` happened (the graphics CP at a flip, or a replayed iteration's
/// end): after the requested number the recording ends and the file is
/// written on a thread of its own.
pub fn flipped(n: u64) {
    if !on() {
        return;
    }
    let t = now();
    let cal = super::vk::try_ctx().and_then(|c| c.calibrate());
    let mut hitch = false;
    if let Some(s) = STATE.lock().as_mut() {
        s.spans.push(Span { track: "flips".to_string(), name: format!("flip {n}"), t0: t, t1: t });
        if cal.is_some() {
            s.cal = cal;
        }
        if s.hitch_ms != 0 {
            hitch = true;
            let last = s.flips.back().map_or(t, |f| f.1);
            s.flips.push_back((s.spans.len(), t));
            if s.dump_at.is_none() && s.dumps < HITCH_DUMPS && (t - last) as f64 * 1e3 / freq() as f64 >= s.hitch_ms as f64 {
                s.dump_at = Some(n + 2);
            }
            if s.dump_at.is_some_and(|d| n >= d) {
                s.dump_at = None;
                s.dumps += 1;
                let out = State { spans: s.spans.clone(), cal: None, started: s.started, writers: Default::default(), hitch_ms: 0, flips: Default::default(), dump_at: None, dumps: 0 };
                std::thread::spawn(move || write(out, n));
            }
            // (What the frames kept need; not while a slow frame waits to be written.)
            if s.dump_at.is_none() {
                while s.flips.len() > HITCH_FRAMES {
                    let (k, _) = s.flips.pop_front().unwrap();
                    s.spans.drain(..k);
                    s.flips.iter_mut().for_each(|f| f.0 -= k);
                }
            }
        }
    }
    if hitch {
        return;
    }
    if FLIPS_LEFT.fetch_sub(1, Ordering::SeqCst) == 1 {
        ON.store(false, Ordering::SeqCst);
        if let Some(st) = STATE.lock().take() {
            std::thread::spawn(move || write(st, n));
        }
    }
}

/// Ends the recording now with flip `n` (a replay's last iteration, or one
/// stopped early).
pub fn finish(n: u64) {
    if on() {
        FLIPS_LEFT.store(1, Ordering::SeqCst);
        flipped(n);
    }
}

fn write(st: State, flip: u64) {
    let Some(dir) = crate::run_dir() else { return };
    let path = dir.join(format!("timeline-{flip}.json"));
    let us = |t: i64| (t - st.started) as f64 * 1e6 / freq() as f64;
    let mut tracks: Vec<&str> = Vec::new();
    for s in &st.spans {
        if !tracks.contains(&s.track.as_str()) {
            tracks.push(&s.track);
        }
    }
    tracks.sort();
    let tid = |t: &str| tracks.iter().position(|x| *x == t).unwrap_or(0) + 1;
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    let mut out = String::with_capacity(st.spans.len() * 100);
    out.push_str("{\"traceEvents\":[\n");
    for t in &tracks {
        out.push_str(&format!("{{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":{},\"args\":{{\"name\":\"{}\"}}}},\n", tid(t), esc(t)));
    }
    for (i, s) in st.spans.iter().enumerate() {
        let sep = if i + 1 < st.spans.len() { ",\n" } else { "\n" };
        if s.t1 == s.t0 && s.track == "flips" {
            out.push_str(&format!("{{\"name\":\"{}\",\"ph\":\"i\",\"s\":\"g\",\"pid\":1,\"tid\":{},\"ts\":{:.3}}}{sep}", esc(&s.name), tid(&s.track), us(s.t0)));
        } else {
            out.push_str(&format!("{{\"name\":\"{}\",\"ph\":\"X\",\"pid\":1,\"tid\":{},\"ts\":{:.3},\"dur\":{:.3}}}{sep}", esc(&s.name), tid(&s.track), us(s.t0), us(s.t1) - us(s.t0)));
        }
    }
    out.push_str(&format!("],\"otherData\":{{\"qpc_start\":{},\"qpc_freq\":{}}}}}\n", st.started, freq()));
    match std::fs::write(&path, out) {
        Ok(()) => crate::info!("timeline: {} spans on {} tracks written to {}", st.spans.len(), tracks.len(), path.display()),
        Err(e) => crate::warn!("timeline: writing {}: {e}", path.display()),
    }
}
