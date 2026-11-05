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
}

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
    *STATE.lock() = Some(State { spans: Vec::with_capacity(1 << 16), cal, started: now(), writers: Default::default() });
    FLIPS_LEFT.store(flips.max(1), Ordering::SeqCst);
    ON.store(true, Ordering::SeqCst);
    Ok(())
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
    if let Some(s) = STATE.lock().as_mut() {
        s.spans.push(Span { track: "flips".to_string(), name: format!("flip {n}"), t0: t, t1: t });
        if cal.is_some() {
            s.cal = cal;
        }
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
