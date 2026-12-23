//! Lower input lag (settings.txt `low_latency`, the PC menu's Low Latency):
//! the title's next frame starts only as the GPU is ready for it.
//!
//! The title's frame boundary is its submit-and-flip (`frame_submitted`, on
//! the title's render thread, frame n = its n-th): there it waits before going
//! on with frame n+1 -- the wait that keeps frames from queueing ahead of the
//! GPU. Its frames are presented in order by the vblank thread (`presented`).
//! - NVIDIA: Reflex (VK_NV_low_latency2, `gpu::vk::latency`): the driver's
//!   sleep, the frame's markers; boost keeps the GPU's clocks up.
//! - AMD: Anti-Lag 2 (VK_AMD_anti_lag): the driver's wait at the input stage.
//! - Otherwise (Intel's XeLL has no Vulkan interface): the port's own: the
//!   title waits until its previous frame has been presented.
//!
//! Every mode measures "frame start to present" -- from the title leaving the
//! submit-and-flip before a frame to that frame's present -- logged every 10 s.

use parking_lot::Mutex;
use sotc_config::settings::LowLatency;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The mode (0 off, 1 on, 2 Reflex with boost, 3 Reflex).
static MODE: AtomicU8 = AtomicU8::new(0);
/// Frames the title submitted (submit-and-flips) and frames presented.
static SUBMITTED: AtomicU64 = AtomicU64::new(0);
static PRESENTED: AtomicU64 = AtomicU64::new(0);
/// When recent frames started, by frame number (mod 64).
static STARTS: Mutex<[Option<Instant>; 64]> = Mutex::new([None; 64]);
/// The longest the port's own wait lasts (a frame the GPU cannot finish
/// without the title's next step must not hold the title).
const OWN_WAIT_MAX: Duration = Duration::from_millis(50);

struct Stats {
    since: Option<Instant>,
    sum: Duration,
    max: Duration,
    frames: u32,
    waited: Duration,
    timeouts: u32,
}

static STATS: Mutex<Stats> = Mutex::new(Stats { since: None, sum: Duration::ZERO, max: Duration::ZERO, frames: 0, waited: Duration::ZERO, timeouts: 0 });

pub fn mode() -> LowLatency {
    match MODE.load(Ordering::Relaxed) {
        1 => LowLatency::On,
        2 => LowLatency::Boost,
        3 => LowLatency::Reflex,
        _ => LowLatency::Off,
    }
}

/// The mode from now on (settings.txt at start, the PC menu).
pub fn set_mode(m: LowLatency) {
    let v = match m {
        LowLatency::Off => 0,
        LowLatency::On => 1,
        LowLatency::Boost => 2,
        LowLatency::Reflex => 3,
    };
    // (The native renderer's own: 2 Reflex, 3 with boost.)
    crate::native::latency::MODE.store([0, 1, 3, 2][v as usize], Ordering::Relaxed);
    if crate::native::on() {
        MODE.store(v, Ordering::Relaxed);
        return;
    }
    if MODE.swap(v, Ordering::Relaxed) != v || v != 0 {
        crate::info!("low latency: {} ({})", m.key(), crate::gpu::vk::latency::backend_name());
    }
    crate::gpu::vk::latency::mode_changed(m);
}

/// The frame the vblank thread presents next (`presented` counts it).
pub fn presenting() -> u64 {
    PRESENTED.load(Ordering::Relaxed) + 1
}

/// The title submitted a frame with its flip (its render thread): with low
/// latency on, it waits here before its next frame.
pub fn frame_submitted() {
    let n = SUBMITTED.fetch_add(1, Ordering::Relaxed) + 1;
    let m = mode();
    let t0 = Instant::now();
    let mut timed_out = false;
    if m != LowLatency::Off {
        if !crate::gpu::vk::latency::frame_end(n) {
            // (The port's own: the previous frame presented first.)
            let deadline = t0 + OWN_WAIT_MAX;
            while PRESENTED.load(Ordering::Acquire) + 1 < n {
                if Instant::now() >= deadline {
                    timed_out = true;
                    break;
                }
                std::thread::sleep(Duration::from_micros(250));
            }
        }
        crate::gpu::vk::latency::frame_start(n + 1);
    }
    let now = Instant::now();
    STARTS.lock()[((n + 1) % 64) as usize] = Some(now);
    if m != LowLatency::Off {
        let mut s = STATS.lock();
        s.waited += now - t0;
        s.timeouts += timed_out as u32;
    }
}

/// Flips the GPU thread reached (frame n's: its work is all submitted).
static REACHED: AtomicU64 = AtomicU64::new(0);

/// The GPU thread reached the title's next frame's flip.
pub fn flip_reached() {
    let n = REACHED.fetch_add(1, Ordering::Relaxed) + 1;
    crate::gpu::vk::latency::render_submitted(n);
}

/// The vblank thread presented the title's next frame (or left it out).
pub fn presented() {
    let n = PRESENTED.fetch_add(1, Ordering::AcqRel) + 1;
    let Some(t) = STARTS.lock()[(n % 64) as usize].take() else { return };
    let d = t.elapsed();
    let mut s = STATS.lock();
    let since = *s.since.get_or_insert_with(Instant::now);
    s.sum += d;
    s.max = s.max.max(d);
    s.frames += 1;
    if since.elapsed() >= Duration::from_secs(10) {
        let avg = s.sum.as_secs_f64() * 1000.0 / s.frames.max(1) as f64;
        let reflex = match crate::gpu::vk::latency::reflex_report().filter(|_| mode() != LowLatency::Off) {
            Some((gpu, present, n)) => format!("; Reflex's timings: simulation start to the GPU's end {gpu:.1} ms, to the present's end {present:.1} ms ({n} frames)"),
            None => String::new(),
        };
        crate::info!(
            "latency: frame start to present {avg:.1} ms on average, {:.1} ms at most ({} frames); low latency {} ({}), the title waited {:.1} ms a frame{}{reflex}",
            s.max.as_secs_f64() * 1000.0,
            s.frames,
            mode().key(),
            crate::gpu::vk::latency::backend_name(),
            s.waited.as_secs_f64() * 1000.0 / s.frames.max(1) as f64,
            if s.timeouts > 0 { format!(", {} waits cut off at {} ms", s.timeouts, OWN_WAIT_MAX.as_millis()) } else { String::new() }
        );
        *s = Stats { since: Some(Instant::now()), sum: Duration::ZERO, max: Duration::ZERO, frames: 0, waited: Duration::ZERO, timeouts: 0 };
    }
}
