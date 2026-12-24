//! libSceVideoOut: display buffers, flip queue and flip/vblank events.
//! A vblank thread executes each flip as soon as it is queued: the title's
//! own frame limiter paces its frames and the host swapchain synchronizes
//! with the display. (Executing them at the next 60 Hz tick of a clock
//! unrelated to the title's limiter and to the display, `SOTC_FLIP=vblank`,
//! made frames that arrived around a tick alternate between 16.7 and 50 ms
//! at 30 fps: in a 2-minute fight, 117 frames over 45 ms against 13, and
//! 8 ms more latency.) Vblanks tick at 60 Hz either way.

use crate::hle::Registry;
use crate::{reg, sysv};
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

const ERR_INVALID_HANDLE: i32 = 0x8029_000Bu32 as i32;
const ERR_INVALID_INDEX: i32 = 0x8029_0004u32 as i32;
const ERR_FLIP_QUEUE_FULL: i32 = 0x8029_0012u32 as i32;
/// Internal event id of flip events (sceVideoOutGetEventId maps it to 0, Flip).
const EVENT_FLIP: u64 = 6;
const ERR_INVALID_ADDRESS: i32 = 0x8029_0001u32 as i32;
const ERR_INVALID_VALUE: i32 = 0x8029_0002u32 as i32;
const ERR_INVALID_EVENT: i32 = 0x8029_0005u32 as i32;

#[derive(Clone, Copy, Debug, Default)]
pub struct BufferAttr {
    pub pixel_format: u32,
    pub tiling: u32,
    pub aspect: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub option: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct DisplayBuffer {
    pub addr: u64,
    pub attr: BufferAttr,
    /// Attribute index (group) returned by sceVideoOutRegisterBuffers.
    pub group: i32,
}

struct Flip {
    index: i32,
    arg: i64,
    submit_tsc: u64,
    /// Requested through sceGnmSubmitAndFlipCommandBuffers.
    gpu: bool,
    /// GPU frame number (`gpu::FRAMES` after the flip packet; 0 for CPU flips).
    frame: u64,
    /// When it was queued, and (GPU flips) its submission's timing.
    queued: Instant,
    timing: Option<crate::pacing::FlipTiming>,
    /// GPU flips: the last batch submitted with the frame (`tune
    /// flip_wait`: the flip waits for it to complete); 0 for CPU flips.
    seq: u64,
}

/// `tune flip_wait`: whether a pending flip may go now (its frame's batches
/// completed, or no wait asked for); otherwise the batch to wait for.
fn flip_ready(f: &Flip) -> Result<(), u64> {
    if f.seq == 0 || crate::tune::get(crate::tune::FLIP_WAIT) == 0 || crate::gpu::render::done_seq() >= f.seq {
        Ok(())
    } else {
        Err(f.seq)
    }
}

/// SOTC_PERF (`tune flip_wait`): flips that waited for their frame's
/// batches, and the time they waited past being due (ns).
pub static FLIP_WAITS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub struct Port {
    pub buffers: [Option<DisplayBuffer>; 16],
    groups: u32,
    flip_rate: u32,
    flip_events: Vec<(u64, u64)>,
    pending: VecDeque<Flip>,
    pending_per_buffer: [u32; 16],
    /// GPU flips submitted with their command buffers but not yet reached by the GPU.
    gc_unreached: u32,
    count: u64,
    process_time: u64,
    tsc: u64,
    flip_arg: i64,
    submit_tsc: u64,
    current: i32,
    last_flip_vblank: u64,
    vblanks: u64,
}

static PORT: Mutex<Option<Port>> = Mutex::new(None);

/// Display buffer `index` of port `handle`: its address, width and height
/// (`gpu::replay`'s image comparison).
pub fn buffer_of(handle: i32, index: i32) -> Option<(u64, u32, u32)> {
    if handle != 1 || !(0..16).contains(&index) {
        return None;
    }
    PORT.lock().as_ref().and_then(|p| p.buffers[index as usize].as_ref().map(|b| (b.addr, b.attr.width, b.attr.height)))
}
static FLIP_CV: Condvar = Condvar::new();
/// Signalled when a flip is queued (wakes the vblank thread in immediate mode).
static QUEUED_CV: Condvar = Condvar::new();
/// Signalled at every vblank tick (sceVideoOutWaitVblank).
static VBLANK_CV: Condvar = Condvar::new();

/// Flips execute as soon as they are queued, unless `SOTC_FLIP=vblank` (not
/// above 60 fps or uncapped, `SOTC_FPS`, which 60 Hz vblanks would cap).
fn immediate_flips() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let fast = crate::title_patches::target_fps().is_some_and(|n| n == 0 || n > 60);
        let on = fast || !std::env::var("SOTC_FLIP").is_ok_and(|v| v == "vblank");
        if !on {
            crate::info!("SOTC_FLIP=vblank: flips execute at 60 Hz vblanks");
        }
        on
    })
}

/// The frame-rate limit in force: `tune frame_cap` (`SOTC_FRAME_CAP`: 0 none,
/// 1 the game's, 60), else settings.txt `frame_cap`.
pub fn frame_cap() -> crate::config::FrameCap {
    use crate::config::FrameCap;
    // (The native renderer keeps the game in its unlocked mode and holds the frame rate itself: `frame_limit`.)
    if crate::native::on() && crate::tune::get(crate::tune::FRAME_CAP) == -1 {
        return FrameCap::Off;
    }
    match crate::tune::get(crate::tune::FRAME_CAP) {
        -1 => crate::config::settings().frame_cap,
        0 => FrameCap::Off,
        60 => FrameCap::Fps60,
        _ => FrameCap::Game,
    }
}

/// The flip rate in force (rate n: a flip every n+1 vblanks at 60 Hz): the
/// title's -- 1 (30 fps) in play in its 30 fps mode, 0 in its 60 fps and
/// unlocked modes and in menus (`frame_cap`, main.rs) -- or 0 where a port
/// patch snaps the title's step to 1/60 s (`title_patches::set_step_60`,
/// none for this title). None: no limit (`frame_cap = off`, `tune
/// frame_cap 0`).
fn flip_rate_in_force(rate: u32) -> Option<u32> {
    use crate::config::FrameCap;
    let cap = frame_cap();
    let sixty = cap == FrameCap::Fps60 && crate::title_patches::set_step_60(true);
    if !sixty {
        crate::title_patches::set_step_60(false);
    }
    (cap != FrameCap::Off).then_some(if sixty { 0 } else { rate })
}

/// The frame-rate limit of immediate flips: flips no closer than the flip
/// rate in force allows, as the console's vblank-timed flips. On a fixed
/// schedule, so their average interval is exact (the title's time step
/// snaps to it); a late frame restarts the schedule. None: no limit.
fn flip_interval(rate: u32) -> Option<Duration> {
    flip_rate_in_force(rate).map(|r| Duration::from_nanos(16_666_667 * (r as u64 + 1)))
}

/// How late a flip may be and still keep the schedule (the next one then
/// comes that much sooner).
const SCHEDULE_SLACK: Duration = Duration::from_millis(4);

fn vblank_thread() {
    crate::log::set_thread_name("vblank");
    let period = Duration::from_nanos(16_666_667);
    let mut next = Instant::now() + period;
    let immediate = immediate_flips();
    // (Immediate mode with a limit: the earliest time of the next flip.)
    let mut flip_at: Option<Instant> = None;
    loop {
        // The next vblank, or (immediate mode) a queued flip before it - not
        // before its scheduled time.
        {
            let mut g = PORT.lock();
            loop {
                let now = Instant::now();
                if now >= next {
                    break;
                }
                let pending = immediate && g.as_ref().is_some_and(|p| !p.pending.is_empty());
                // (`tune flip_wait`: a flip whose frame the GPU is still on
                // waits for its completion, up to the next vblank.)
                if pending && flip_at.is_none_or(|t| t <= now) {
                    if let Some(Err(seq)) = g.as_ref().and_then(|p| p.pending.front()).map(flip_ready) {
                        drop(g);
                        let t0 = Instant::now();
                        let done = crate::gpu::render::wait_done_until(seq, next);
                        FLIP_WAITS[0].fetch_add(done as u64, std::sync::atomic::Ordering::Relaxed);
                        FLIP_WAITS[1].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                        g = PORT.lock();
                        continue;
                    }
                }
                if pending {
                    match flip_at {
                        Some(t) if t > now => {
                            // (High-resolution sleep: std uses a high-resolution waitable timer.)
                            let wake = t.min(next);
                            drop(g);
                            std::thread::sleep(wake - now);
                            g = PORT.lock();
                            continue;
                        }
                        _ => break,
                    }
                }
                QUEUED_CV.wait_until(&mut g, next);
            }
        }
        let tick = Instant::now() >= next;
        if tick {
            next += period;
        }
        let mut fired: Vec<(u64, u64, i64)> = Vec::new();
        let mut show: Option<(DisplayBuffer, u64, Option<crate::pacing::FlipTiming>, Duration)> = None;
        // (A flip of the title's frames: `latency` counts it presented.)
        let mut gpu_flip = false;
        {
            let mut g = PORT.lock();
            let Some(p) = g.as_mut() else { continue };
            if tick {
                p.vblanks += 1;
                VBLANK_CV.notify_all();
            }
            let interval = if immediate { 1 } else { flip_rate_in_force(p.flip_rate).unwrap_or(p.flip_rate) as u64 + 1 };
            let now = Instant::now();
            let due = flip_at.is_none_or(|t| now >= t);
            let ready = p.pending.front().is_some_and(|f| flip_ready(f).is_ok());
            if !p.pending.is_empty() && ready && ((immediate && due) || (!immediate && p.vblanks - p.last_flip_vblank >= interval)) {
                if immediate {
                    flip_at = flip_interval(p.flip_rate).map(|iv| match flip_at {
                        Some(t) if now < t + SCHEDULE_SLACK => t + iv,
                        _ => now + iv,
                    });
                }
                let f = p.pending.pop_front().unwrap();
                gpu_flip = f.gpu;
                if f.index >= 0 {
                    p.pending_per_buffer[f.index as usize] -= 1;
                }
                p.current = f.index;
                p.count += 1;
                p.flip_arg = f.arg;
                p.submit_tsc = f.submit_tsc;
                p.process_time = crate::hle::kernel::time::process_time_us();
                p.tsc = unsafe { core::arch::x86_64::_rdtsc() };
                p.last_flip_vblank = p.vblanks;
                if p.count <= 3 || p.count % 600 == 0 {
                    crate::info!("flip #{} -> buffer {} (arg {:#x})", p.count, f.index, f.arg);
                }
                if f.index >= 0 {
                    show = p.buffers[f.index as usize].map(|b| (b, f.frame, f.timing, f.queued.elapsed()));
                }
                for &(eq, ud) in &p.flip_events {
                    fired.push((eq, ud, f.arg));
                }
                FLIP_CV.notify_all();
            }
        }
        // (The title's next frame starts from this event: it does not wait
        // for our presenting, ~1-2 ms with the renderer's lock.)
        let raise = |fired: &mut Vec<(u64, u64, i64)>| {
            if !fired.is_empty() {
                // (SOTC_PERF frame boundary: when the title learns of the flip.)
                crate::gpu::FLIP_EVENT_NS.store(crate::gpu::render::tail_ns(), std::sync::atomic::Ordering::Release);
            }
            for (eq, _ud, arg) in fired.drain(..) {
                if let Some(q) = unsafe { crate::hle::kernel::equeue::from_handle(eq) } {
                    // Hardware layout: the internal id in the low 16 bits, the flip argument above.
                    q.trigger(EVENT_FLIP, crate::hle::kernel::equeue::EVFILT_DISPLAY, Some(EVENT_FLIP | ((arg as u64) << 16)), None);
                }
            }
        };
        if crate::tune::get(crate::tune::FLIP_FIRST) != 0 {
            raise(&mut fired);
        }
        if let Some((b, frame, timing, flip_wait)) = show {
            let n = PORT.lock().as_ref().map(|p| p.count).unwrap_or(0);
            crate::title_patches::camlog_tick(n);
            if !crate::native::on() {
                crate::bytime::old_frame();
            }
            maybe_screenshot(&b, n, frame);
            if let Some((lock_wait, present, prof)) = present_buffer(&b) {
                crate::pacing::presented(n, lock_wait, present, prof, crate::title_patches::guest_frame_ms(), timing, flip_wait);
            }
        }
        if gpu_flip {
            crate::latency::presented();
        }
        raise(&mut fired);
        if tick {
            crate::pacing::vblank_tick();
        }
    }
}

fn submit_flip(handle: i32, index: i32, arg: i64, gpu: bool, timing: Option<crate::pacing::FlipTiming>) -> i32 {
    // (A GPU flip follows its frame's last submission: what it waits for.)
    let seq = if gpu { crate::gpu::render::batches_submitted() } else { 0 };
    if handle != 1 {
        return ERR_INVALID_HANDLE;
    }
    let mut g = PORT.lock();
    let Some(p) = g.as_mut() else { return ERR_INVALID_HANDLE };
    if gpu {
        p.gc_unreached = p.gc_unreached.saturating_sub(1);
    }
    if index >= 16 || (index >= 0 && p.buffers[index as usize].is_none()) {
        return ERR_INVALID_INDEX;
    }
    if p.pending.len() >= 16 {
        return ERR_FLIP_QUEUE_FULL;
    }
    if index >= 0 {
        p.pending_per_buffer[index as usize] += 1;
    }
    let frame = if gpu { crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed) } else { 0 };
    p.pending.push_back(Flip { index, arg, submit_tsc: unsafe { core::arch::x86_64::_rdtsc() }, gpu, frame, queued: Instant::now(), timing, seq });
    QUEUED_CV.notify_all();
    0
}

/// Registers a flip submitted together with command buffers; it stays
/// pending (gcQueueNum/flipPendingNum) until the GPU reaches it and the
/// vblank thread executes it.
pub fn gpu_flip_requested(handle: i32) {
    if handle != 1 {
        return;
    }
    if let Some(p) = PORT.lock().as_mut() {
        p.gc_unreached += 1;
    }
}

/// Flip requested by the GPU after its command buffers completed.
pub fn gpu_flip(handle: i32, index: i32, _mode: u32, arg: i64, timing: crate::pacing::FlipTiming) {
    crate::latency::flip_reached();
    let r = submit_flip(handle, index, arg, true, Some(timing));
    if r != 0 {
        crate::error!("GPU flip of buffer {index} failed: {r:#x}");
    }
}

/// The native renderer has shown a frame: what the game can ask about flips, and its event.
pub fn native_flip(index: i32, arg: i64) {
    let mut fired = Vec::new();
    {
        let mut g = PORT.lock();
        let Some(p) = g.as_mut() else { return };
        p.current = index;
        p.count += 1;
        p.flip_arg = arg;
        p.submit_tsc = unsafe { core::arch::x86_64::_rdtsc() };
        p.process_time = crate::hle::kernel::time::process_time_us();
        p.tsc = p.submit_tsc;
        p.last_flip_vblank = p.vblanks;
        if p.count <= 3 || p.count % 600 == 0 {
            crate::info!("flip #{} -> buffer {} (arg {:#x})", p.count, index, arg);
        }
        fired.extend(p.flip_events.iter().map(|e| e.0));
        FLIP_CV.notify_all();
    }
    for eq in fired {
        if let Some(q) = unsafe { crate::hle::kernel::equeue::from_handle(eq) } {
            q.trigger(EVENT_FLIP, crate::hle::kernel::equeue::EVFILT_DISPLAY, Some(EVENT_FLIP | ((arg as u64) << 16)), None);
        }
    }
}

/// The least time between two frames by the limit in force (None: no limit).
pub fn native_interval() -> Option<Duration> {
    let rate = PORT.lock().as_ref().map_or(0, |p| p.flip_rate);
    flip_interval(rate)
}

/// Blocks (GPU side) until no flip of `index` is pending.
pub fn wait_flip_done(handle: i32, index: i32) {
    crate::gpu::set_phase(crate::gpu::phase::FLIP_WAIT, index as u64);
    if handle != 1 || !(0..16).contains(&index) {
        return;
    }
    let mut g = PORT.lock();
    let start = Instant::now();
    let deadline = start + Duration::from_secs(5);
    let mut warned = false;
    while g.as_ref().is_some_and(|p| p.pending_per_buffer[index as usize] > 0) {
        if !warned && start.elapsed() > Duration::from_millis(250) {
            warned = true;
            crate::warn!("GPU wait for flip of buffer {index} blocked for 250 ms (pending {:?})", g.as_ref().map(|p| p.pending.len()));
        }
        if FLIP_CV.wait_until(&mut g, deadline.min(Instant::now() + Duration::from_millis(100))).timed_out() && Instant::now() >= deadline {
            crate::warn!("wait for flip of buffer {index} timed out");
            return;
        }
    }
}

pub fn display_buffer(index: i32) -> Option<DisplayBuffer> {
    PORT.lock().as_ref().and_then(|p| p.buffers.get(index as usize).copied().flatten())
}

/// The title's picture is HDR10 itself now (BT.2020, PQ).
pub static GAMES_HDR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Whether the title is told that the display takes HDR10: it does then, as Windows has it set, and its own switch on its Display page works (the native renderer).
/// (`SOTC_GAME_HDR=1`: always, for trying where no display does; `0`: never.)
fn game_hdr() -> bool {
    match std::env::var("SOTC_GAME_HDR").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => crate::native::takes_hdr(),
    }
}

sysv! {
    fn sceVideoOutOpen(user: i32, bus: i32, index: i32, param: *const u8) -> i32 {
        if bus != 0 { return 0x8029_0002u32 as i32; }
        let mut g = PORT.lock();
        if g.is_some() { return 0x8029_0009u32 as i32; } // resource busy
        *g = Some(Port {
            buffers: [None; 16],
            groups: 0,
            flip_rate: 0,
            flip_events: Vec::new(),
            pending: VecDeque::new(),
            pending_per_buffer: [0; 16],
            gc_unreached: 0,
            count: 0,
            process_time: 0,
            tsc: 0,
            flip_arg: 0,
            submit_tsc: 0,
            current: -1,
            last_flip_vblank: 0,
            vblanks: 0,
        });
        drop(g);
        crate::thread::spawn_host("vblank", 1 << 20, Box::new(vblank_thread)).expect("vblank thread");
        crate::info!("sceVideoOutOpen -> 1");
        1
    }
    fn sceVideoOutClose(h: i32) -> i32 {
        if h != 1 { return ERR_INVALID_HANDLE; }
        0
    }
    fn sceVideoOutSetFlipRate(h: i32, rate: i32) -> i32 {
        let mut g = PORT.lock();
        let Some(p) = g.as_mut() else { return ERR_INVALID_HANDLE };
        p.flip_rate = rate.clamp(0, 2) as u32;
        crate::info!("sceVideoOutSetFlipRate({rate})");
        0
    }
    fn sceVideoOutAddFlipEvent(eq: u64, h: i32, udata: u64) -> i32 {
        let mut g = PORT.lock();
        let Some(p) = g.as_mut() else { return ERR_INVALID_HANDLE };
        let Some(q) = crate::hle::kernel::equeue::from_handle(eq) else { return 0x8029_0001u32 as i32 };
        q.add(EVENT_FLIP, crate::hle::kernel::equeue::EVFILT_DISPLAY, 0, udata);
        p.flip_events.push((eq, udata));
        0
    }
    fn sceVideoOutSetBufferAttribute(attr: *mut u32, fmt: u32, tiling: u32, aspect: u32, w: u32, h: u32, pitch: u32) {
        let v = [fmt, tiling, aspect, w, h, pitch, 0, 0, 0, 0];
        for (i, x) in v.iter().enumerate() { *attr.add(i) = *x; }
    }
    fn sceVideoOutRegisterBuffers(h: i32, start: i32, addrs: *const u64, num: i32, attr: *const u32) -> i32 {
        let mut g = PORT.lock();
        let Some(p) = g.as_mut() else { return ERR_INVALID_HANDLE };
        if start < 0 || num <= 0 || start + num > 16 || addrs.is_null() || attr.is_null() { return ERR_INVALID_INDEX; }
        let a = BufferAttr {
            pixel_format: *attr, tiling: *attr.add(1), aspect: *attr.add(2), width: *attr.add(3),
            height: *attr.add(4), pitch: *attr.add(5), option: *attr.add(6),
        };
        for i in 0..num as usize {
            p.buffers[start as usize + i] = Some(DisplayBuffer { addr: *addrs.add(i), attr: a, group: p.groups as i32 });
        }
        let group = p.groups;
        p.groups += 1;
        crate::info!(
            "sceVideoOutRegisterBuffers [{}..{}) {}x{} pitch {} format {:#x} tiling {} -> group {} addrs {:x?}",
            start, start + num, a.width, a.height, a.pitch, a.pixel_format, a.tiling, group,
            (0..num as usize).map(|i| *addrs.add(i)).collect::<Vec<_>>()
        );
        group as i32
    }
    fn sceVideoOutSubmitFlip(h: i32, index: i32, mode: u32, arg: i64) -> i32 {
        submit_flip(h, index, arg, false, None)
    }
    fn sceVideoOutGetFlipStatus(h: i32, st: *mut u64) -> i32 {
        let g = PORT.lock();
        let Some(p) = g.as_ref() else { return ERR_INVALID_HANDLE };
        if st.is_null() { return 0x8029_0001u32 as i32; }
        *st = p.count;
        *st.add(1) = p.process_time;
        *st.add(2) = p.tsc;
        *st.add(3) = p.flip_arg as u64;
        *st.add(4) = p.submit_tsc;
        *st.add(5) = 0;
        let i = st.add(6) as *mut i32;
        let gpu_queued = p.pending.iter().filter(|f| f.gpu).count() as u32;
        *i = (p.gc_unreached + gpu_queued) as i32; // gcQueueNum
        *i.add(1) = (p.gc_unreached as usize + p.pending.len()) as i32; // flipPendingNum
        *i.add(2) = p.current;
        *i.add(3) = 0;
        0
    }
    fn sceVideoOutDeleteFlipEvent(eq: u64, h: i32) -> i32 {
        let mut g = PORT.lock();
        let Some(p) = g.as_mut() else { return ERR_INVALID_HANDLE };
        let Some(q) = crate::hle::kernel::equeue::from_handle(eq) else { return ERR_INVALID_ADDRESS };
        q.remove(EVENT_FLIP, crate::hle::kernel::equeue::EVFILT_DISPLAY);
        p.flip_events.retain(|&(e, _)| e != eq);
        0
    }
    fn sceVideoOutGetEventId(ev: *const crate::hle::kernel::equeue::Kevent) -> i32 {
        if ev.is_null() { return ERR_INVALID_ADDRESS; }
        if (*ev).filter != crate::hle::kernel::equeue::EVFILT_DISPLAY { return ERR_INVALID_EVENT; }
        match (*ev).ident {
            6 => 0,          // flip
            7 | 0x63 => 1,   // vblank
            0x59 => 2,       // pre-vblank start
            0x51 => 8,       // set mode
            0x58 => 12,      // position
            _ => ERR_INVALID_EVENT,
        }
    }
    fn sceVideoOutGetEventData(ev: *const crate::hle::kernel::equeue::Kevent, data: *mut i64) -> i32 {
        if ev.is_null() || data.is_null() { return ERR_INVALID_ADDRESS; }
        if (*ev).filter != crate::hle::kernel::equeue::EVFILT_DISPLAY { return ERR_INVALID_EVENT; }
        // Flip arguments are 48-bit signed above the 16-bit id.
        *data = ((*ev).data as i64) >> 16;
        0
    }
    fn sceVideoOutIsFlipPending(h: i32) -> i32 {
        let g = PORT.lock();
        let Some(p) = g.as_ref() else { return ERR_INVALID_HANDLE };
        (p.gc_unreached as usize + p.pending.len()) as i32
    }
    fn sceVideoOutWaitVblank(h: i32) -> i32 {
        let mut g = PORT.lock();
        let Some(start) = g.as_ref().map(|p| p.vblanks) else { return ERR_INVALID_HANDLE };
        while g.as_ref().is_some_and(|p| p.vblanks == start) {
            VBLANK_CV.wait_for(&mut g, Duration::from_millis(50));
        }
        0
    }
    fn sceVideoOutGetDeviceCapabilityInfo_(h: i32, info: *mut u64) -> i32 {
        if info.is_null() { return ERR_INVALID_ADDRESS; }
        // (Bit 7: BT.2020 PQ, which is HDR10; without it the title renders its SDR path.)
        *info = if game_hdr() { 0x80 } else { 0 };
        0
    }
    fn sceVideoOutModeSetAny_(mode: *mut u8, size: u32) {
        if mode.is_null() { return; }
        std::ptr::write_bytes(mode, 0xFF, size as usize);
        *(mode as *mut u32) = size;
    }
    fn sceVideoOutConfigureOutputMode_(h: i32, reserved: u32, mode: *const u8, options: *const u8) -> i32 {
        if PORT.lock().is_none() { return ERR_INVALID_HANDLE; }
        if reserved != 0 || mode.is_null() { return ERR_INVALID_VALUE; }
        // Mode: {u32 size; u8 encoding, range, colorimetry, depth; u64 refresh; u64 resolution}.
        let colorimetry = *mode.add(6);
        let hdr = colorimetry == 0xC;
        crate::info!("sceVideoOutConfigureOutputMode_: colorimetry {colorimetry:#x} ({})", if hdr { "HDR10" } else { "SDR" });
        if hdr && !game_hdr() || !matches!(colorimetry, 0xFF | 0 | 0xC) { return ERR_INVALID_VALUE; }
        GAMES_HDR.store(hdr, std::sync::atomic::Ordering::Relaxed);
        0
    }
    fn sceVideoOutColorSettingsSetGamma_(settings: *mut f32, gamma: f32) -> i32 {
        if settings.is_null() { return ERR_INVALID_ADDRESS; }
        if !(0.1..=2.0).contains(&gamma) { return ERR_INVALID_VALUE; }
        *settings = gamma;
        0
    }
    fn sceVideoOutAdjustColor_(h: i32, settings: *const f32) -> i32 {
        if settings.is_null() { return ERR_INVALID_ADDRESS; }
        if PORT.lock().is_none() { return ERR_INVALID_HANDLE; }
        let gamma = *settings;
        if (gamma - 1.0).abs() > 1e-3 {
            crate::warn!("sceVideoOutAdjustColor_: display gamma {gamma} requested; output gamma adjustment is not applied");
        }
        0
    }
    fn sceVideoOutSetWindowModeMargins(h: i32, top: i32, bottom: i32) -> i32 { 0 }
    fn sceVideoOutSubmitChangeBufferAttribute(h: i32, group: i32, attr: *const u32) -> i32 {
        let mut g = PORT.lock();
        let Some(p) = g.as_mut() else { return ERR_INVALID_HANDLE };
        if attr.is_null() { return ERR_INVALID_ADDRESS; }
        let a = BufferAttr {
            pixel_format: *attr, tiling: *attr.add(1), aspect: *attr.add(2), width: *attr.add(3),
            height: *attr.add(4), pitch: *attr.add(5), option: *attr.add(6),
        };
        let mut n = 0;
        for b in p.buffers.iter_mut().flatten().filter(|b| b.group == group) {
            b.attr = a;
            n += 1;
        }
        crate::info!("sceVideoOutSubmitChangeBufferAttribute(group {group}): {}x{} pitch {} format {:#x} -> {n} buffers", a.width, a.height, a.pitch, a.pixel_format);
        if n == 0 { ERR_INVALID_VALUE } else { 0 }
    }
    fn sceVideoOutUnregisterBuffers(h: i32, group: i32) -> i32 {
        let mut g = PORT.lock();
        let Some(p) = g.as_mut() else { return ERR_INVALID_HANDLE };
        let mut n = 0;
        for b in p.buffers.iter_mut() {
            if b.is_some_and(|b| b.group == group) { *b = None; n += 1; }
        }
        if n == 0 { ERR_INVALID_VALUE } else { 0 }
    }
    fn sceVideoOutGetResolutionStatus(h: i32, st: *mut u32) -> i32 {
        if st.is_null() { return 0x8029_0001u32 as i32; }
        // (Development: SOTC_VIDEO_SIZE=WxH reports another output size -- what
        // the title renders at for it, native resolution and other shapes.)
        let (w, h) = std::env::var("SOTC_VIDEO_SIZE")
            .ok()
            .and_then(|v| {
                let (w, h) = v.split_once('x')?;
                Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?))
            })
            .unwrap_or((1920, 1080));
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::info!("sceVideoOutGetResolutionStatus: {w}x{h}");
        }
        *st = w; *st.add(1) = h; *st.add(2) = w; *st.add(3) = h;
        *(st.add(4) as *mut u64) = 3; // 59.94 Hz class
        *(st.add(6) as *mut f32) = 50.0;
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceVideoOut", [
        sceVideoOutOpen, sceVideoOutClose, sceVideoOutSetFlipRate, sceVideoOutAddFlipEvent,
        sceVideoOutSetBufferAttribute, sceVideoOutRegisterBuffers, sceVideoOutSubmitFlip, sceVideoOutGetFlipStatus,
        sceVideoOutGetResolutionStatus, sceVideoOutDeleteFlipEvent, sceVideoOutGetEventId, sceVideoOutGetEventData,
        sceVideoOutIsFlipPending, sceVideoOutWaitVblank, sceVideoOutGetDeviceCapabilityInfo_, sceVideoOutModeSetAny_,
        sceVideoOutConfigureOutputMode_, sceVideoOutColorSettingsSetGamma_, sceVideoOutAdjustColor_,
        sceVideoOutSetWindowModeMargins, sceVideoOutSubmitChangeBufferAttribute, sceVideoOutUnregisterBuffers,
    ]);
}

/// Presents a display buffer. Until the GPU renders into Vulkan images, the
/// guest memory contents are shown directly (linear interpretation).
/// Presents a display buffer; when a frame was presented, returns the wait
/// for the renderer lock, the present call's duration and the renderer's
/// time counters (for `pacing`).
fn present_buffer(b: &DisplayBuffer) -> Option<(Duration, Duration, Option<crate::pacing::Prof>)> {
    crate::gpu::vk::try_ctx()?;
    let (w, h, pitch) = (b.attr.width, b.attr.height, b.attr.pitch.max(b.attr.width));
    let t0 = Instant::now();
    let mut g = crate::gpu::render::RENDERER.lock();
    let lock_wait = t0.elapsed();
    let prof = g.as_ref().map(|r| r.prof);
    let rendered = g.as_mut().and_then(|r| r.display_image(b.addr, w, h));
    drop(g);
    let t1 = Instant::now();
    // (Counted for pacing whether or not it reached the screen: a minimized
    // window presents nothing while the title keeps flipping.)
    if let Some((image, iw, ih, format)) = rendered {
        if !crate::gpu::vk::present::present(crate::gpu::vk::present::Source::Image { image, layout: ash::vk::ImageLayout::GENERAL, width: iw, height: ih, format }) {
            crate::pacing::not_displayed();
        }
        return Some((lock_wait, t1.elapsed(), prof));
    }
    if w == 0 || h == 0 || w > 8192 || h > 8192 {
        return None;
    }
    let mut data = vec![0u8; (w * h * 4) as usize];
    unsafe {
        for y in 0..h as usize {
            let src = (b.addr + (y as u64) * pitch as u64 * 4) as *const u8;
            std::ptr::copy_nonoverlapping(src, data.as_mut_ptr().add(y * w as usize * 4), w as usize * 4);
        }
    }
    if !crate::gpu::vk::present::present(crate::gpu::vk::present::Source::Pixels { data, width: w, height: h }) {
        crate::pacing::not_displayed();
    }
    Some((lock_wait, t1.elapsed(), prof))
}

/// SOTC_SCREENSHOT=n1,n2,... writes the displayed image of those flips as PNG.
/// Screenshot requested through the control channel (file name stem).
pub static SHOT_REQUEST: Mutex<Option<String>> = Mutex::new(None);
/// The player's screenshot key (`photo::screenshot`): the next displayed
/// frame into the screenshots folder beside the saves.
pub static PLAYER_SHOT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Screenshot of the image a given GPU frame displays (`traceshot`): frame
/// number (as tagged on its flip) and file name stem.
pub static SHOT_FRAME: Mutex<Option<(u64, String)>> = Mutex::new(None);

/// A burst of screenshots (control `shots <name> <count> [every]`): the
/// displayed frames of the next flips, every `every`-th, as
/// `shot_<name>_<nn>.png` -- flicker shows between consecutive frames, never
/// in one shot. (name, shots left, every, flips to skip, next index)
pub static SHOT_BURST: Mutex<Option<(String, u32, u32, u32, u32)>> = Mutex::new(None);

/// The player's screenshot: the displayed frame as PNG in
/// `<user folder>/screenshots/SOTC_<local date and time>.png`.
fn player_screenshot(b: &DisplayBuffer, flip: u64) {
    let (w, h) = (b.attr.width, b.attr.height);
    let Some(px) = crate::gpu::render::RENDERER.lock().as_mut().and_then(|r| r.capture(b.addr, w, h)) else {
        crate::warn!("screenshot of flip {flip}: no rendered image");
        return;
    };
    let Some(path) = player_shot_path() else { return };
    let _ = std::thread::Builder::new().name("screenshot".into()).spawn(move || {
        let tmp = path.with_extension("png.tmp");
        match std::fs::write(&tmp, crate::gpu::texdump::png(w, h, &px)).and_then(|_| std::fs::rename(&tmp, &path)) {
            Ok(()) => crate::info!("screenshot: {} ({w}x{h})", path.display()),
            Err(e) => crate::warn!("screenshot: {}: {e}", path.display()),
        }
    });
}

/// Where the player's next screenshot goes: `<user folder>/screenshots/SOTC_<local date and time>.png` (the folder made).
pub fn player_shot_path() -> Option<std::path::PathBuf> {
    let p = crate::config::try_paths()?;
    let dir = p.user.join("screenshots");
    let t = unsafe {
        let mut t: windows_sys::Win32::Foundation::SYSTEMTIME = std::mem::zeroed();
        windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t);
        t
    };
    let name = format!("SOTC_{:04}-{:02}-{:02}_{:02}-{:02}-{:02}.png", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
    std::fs::create_dir_all(&dir).ok()?;
    let mut path = dir.join(&name);
    // (Two in one second: the second gets a number.)
    let mut k = 2;
    while path.exists() {
        path = dir.join(name.replace(".png", &format!("_{k}.png")));
        k += 1;
    }
    Some(path)
}

/// A burst kept as a film (`SOTC_SHOTS_RAW=1`): its name, the pictures' size, the pictures (eight-bit RGB, half the size each way)
/// and for each the time it was taken (ms since the start).
static BURST_FILM: Mutex<Option<(String, u32, u32, Vec<u8>, Vec<f64>)>> = Mutex::new(None);

/// Whether bursts are kept as films: no picture encoded while the burst lasts, which in the old renderer held each frame up so long
/// that consecutive pictures lay far apart in time.
fn bursts_raw() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_SHOTS_RAW").is_ok_and(|v| v == "1"))
}

/// A burst's picture into its film; the film written (`film_NAME.raw` and `.txt`, as the native renderer's) after the last.
fn burst_film(name: &str, last: bool, w: u32, h: u32, px: &[u8]) {
    let (sw, sh) = (w / 2, h / 2);
    let mut g = BURST_FILM.lock();
    if g.as_ref().is_none_or(|f| f.0 != name) {
        *g = Some((name.to_string(), sw, sh, Vec::with_capacity((sw * sh * 3) as usize * 120), vec![]));
    }
    let f = g.as_mut().unwrap();
    for y in 0..sh as usize {
        for x in 0..sw as usize {
            for c in 0..3 {
                let at = |dx: usize, dy: usize| px[((2 * y + dy) * w as usize + 2 * x + dx) * 4 + c] as u32;
                f.3.push(((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8);
            }
        }
    }
    f.4.push(crate::log::elapsed_ms() as f64);
    if !last {
        return;
    }
    let (name, sw, sh, data, times) = g.take().unwrap();
    let Some(dir) = crate::run_dir().map(|d| d.to_path_buf()) else { return };
    std::thread::Builder::new()
        .name("film".into())
        .spawn(move || {
            let mut out = Vec::with_capacity(16 + data.len());
            out.extend_from_slice(b"SOTCFILM");
            out.extend_from_slice(&sw.to_le_bytes());
            out.extend_from_slice(&sh.to_le_bytes());
            out.extend_from_slice(&data);
            let txt: String = times.iter().enumerate().map(|(i, t)| format!("{i} {t:.3} {:.3}\n", if i > 0 { t - times[i - 1] } else { 0.0 })).collect();
            let ok = std::fs::write(dir.join(format!("film_{name}.raw")), &out).and_then(|_| std::fs::write(dir.join(format!("film_{name}.txt")), txt));
            if ok.is_ok() {
                crate::info!("shots {name}: film of {} pictures written", times.len());
            }
        })
        .ok();
}

fn maybe_screenshot(b: &DisplayBuffer, flip: u64, frame: u64) {
    let mut burst: Option<(String, bool)> = None;
    let requested = {
        let mut g = SHOT_FRAME.lock();
        match g.as_ref() {
            Some((f, _)) if *f == frame => g.take().map(|(_, n)| n),
            // (Missed: that frame was never displayed.)
            Some((f, _)) if *f < frame && frame != 0 => {
                crate::warn!("traceshot of frame {f} missed (now displaying frame {frame})");
                g.take();
                None
            }
            _ => None,
        }
    }
    .or_else(|| SHOT_REQUEST.lock().take())
    .or_else(|| {
        let mut g = SHOT_BURST.lock();
        let (name, left, every, skip, idx) = g.as_mut()?;
        if *skip > 0 {
            *skip -= 1;
            return None;
        }
        let n = format!("{name}_{idx:02}");
        *idx += 1;
        *left -= 1;
        *skip = every.saturating_sub(1);
        burst = Some((name.clone(), *left == 0));
        if *left == 0 {
            crate::info!("shots {name}: the last at flip {flip}");
            *g = None;
        }
        Some(n)
    });
    let listed = std::env::var("SOTC_SCREENSHOT").is_ok_and(|list| list.split(',').any(|s| s.trim().parse::<u64>().ok() == Some(flip)));
    let player = PLAYER_SHOT.swap(false, std::sync::atomic::Ordering::Relaxed);
    if player {
        player_screenshot(b, flip);
    }
    if requested.is_none() && !listed {
        return;
    }
    let (w, h) = (b.attr.width, b.attr.height);
    let px = crate::gpu::render::RENDERER.lock().as_mut().and_then(|r| r.capture(b.addr, w, h));
    let Some(px) = px else {
        crate::warn!("screenshot of flip {flip}: no rendered image for buffer {:#x}", b.addr);
        return;
    };
    if let Some((name, last)) = burst.as_ref().filter(|_| bursts_raw()) {
        burst_film(name, *last, w, h, &px);
        return;
    }
    if let Some(dir) = crate::gpu::shader_dump::DIR.get().and_then(|d| d.parent()) {
        let path = match &requested {
            Some(name) => dir.join(format!("shot_{name}.png")),
            None => dir.join(format!("flip{flip:05}.png")),
        };
        // Encoded and written off the vblank thread (an encode takes ~0.2 s
        // and would hold up presentation); renamed into place when complete.
        let frames = crate::gpu::recent_frames();
        let spawned = std::thread::Builder::new().name("screenshot".into()).spawn(move || {
            let tmp = path.with_extension("png.tmp");
            if std::fs::write(&tmp, crate::gpu::texdump::png(w, h, &px)).and_then(|_| std::fs::rename(&tmp, &path)).is_ok() {
                crate::info!("screenshot written: {} (flip:draws/dispatches/skipped of the last frames: {frames})", path.display());
            }
        });
        if let Err(e) = spawned {
            crate::warn!("screenshot of flip {flip}: {e}");
        }
    }
}
