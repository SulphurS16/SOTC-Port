//! What the game asks of the console's video output (`libSceVideoOut`): it gives its display buffers and is told of each picture shown.
//! The pictures themselves go to the window by `native::showing`; the display buffers are never drawn to or read.

use crate::hle::Registry;
use crate::{reg, sysv};
use parking_lot::Mutex;
use std::time::Duration;

const ERR_INVALID_HANDLE: i32 = 0x8029_000Bu32 as i32;
const ERR_INVALID_INDEX: i32 = 0x8029_0004u32 as i32;
/// Internal event id of flip events (sceVideoOutGetEventId maps it to 0, Flip).
const EVENT_FLIP: u64 = 6;
const ERR_INVALID_ADDRESS: i32 = 0x8029_0001u32 as i32;
const ERR_INVALID_VALUE: i32 = 0x8029_0002u32 as i32;
const ERR_INVALID_EVENT: i32 = 0x8029_0005u32 as i32;

/// The group of display buffers a buffer was registered with (sceVideoOutRegisterBuffers).
#[derive(Clone, Copy, Debug)]
struct DisplayBuffer {
    group: i32,
}

struct Port {
    buffers: [Option<DisplayBuffer>; 16],
    groups: u32,
    flip_events: Vec<(u64, u64)>,
    count: u64,
    process_time: u64,
    tsc: u64,
    flip_arg: i64,
    current: i32,
}

static PORT: Mutex<Option<Port>> = Mutex::new(None);

/// The game's own frame-rate modes (its `TargetFramesPerSeconds`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameCap {
    /// 30 frames a second in play, as on a PS4 (menus 60).
    Game,
    /// Its 60 frames a second, as on a PS4 Pro.
    Fps60,
    /// Unlocked.
    Off,
}

/// The game's own frame-rate mode in force. The port keeps it in its unlocked one and holds the frame rate itself (`native::frame`, settings.txt `frame_limit`);
/// `SOTC_FRAME_CAP=1` or `60` leaves it in one of the console's for tests (30 as on a PS4, or 60: with `SOTC_FPS` to match).
pub fn frame_cap() -> FrameCap {
    match crate::tune::get(crate::tune::FRAME_CAP) {
        -1 | 0 => FrameCap::Off,
        60 => FrameCap::Fps60,
        _ => FrameCap::Game,
    }
}

/// A frame has been shown: what the game can ask about flips, and its event.
pub fn flipped(index: i32, arg: i64) {
    let mut fired = Vec::new();
    {
        let mut g = PORT.lock();
        let Some(p) = g.as_mut() else { return };
        p.current = index;
        p.count += 1;
        p.flip_arg = arg;
        p.process_time = crate::hle::kernel::time::process_time_us();
        p.tsc = unsafe { core::arch::x86_64::_rdtsc() };
        if p.count <= 3 || p.count % 600 == 0 {
            crate::info!("flip #{} -> buffer {} (arg {:#x})", p.count, index, arg);
        }
        fired.extend(p.flip_events.iter().map(|e| e.0));
    }
    for eq in fired {
        if let Some(q) = unsafe { crate::hle::kernel::equeue::from_handle(eq) } {
            // Hardware layout: the internal id in the low 16 bits, the flip argument above.
            q.trigger(EVENT_FLIP, crate::hle::kernel::equeue::EVFILT_DISPLAY, Some(EVENT_FLIP | ((arg as u64) << 16)), None);
        }
    }
}

/// What the game last asked of the display's gamma (`sceVideoOutAdjustColor_`, 0.1 to 2; f32 bits): its own "Screen Brightness". The picture gets it on its way to the window
/// (`native::showing`).
pub static GAMMA: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0x3F80_0000);
/// The game's picture is HDR10 itself now (BT.2020, PQ).
pub static GAMES_HDR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Whether the game is told that the display takes HDR10: it does then, as Windows has it set, and its own switch on its Display page works.
/// (`SOTC_GAME_HDR=1`: always, for trying where no display does; `0`: never.)
fn game_hdr() -> bool {
    match std::env::var("SOTC_GAME_HDR").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => crate::native::takes_hdr(),
    }
}

/// Screenshot requested through the control channel (file name stem).
pub static SHOT_REQUEST: Mutex<Option<String>> = Mutex::new(None);
/// The player's screenshot key (`photo::screenshot`): the next frame into the screenshots folder beside the saves.
pub static PLAYER_SHOT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// A burst of screenshots (control `shots <name> <count> [every]`): the next frames, every `every`-th, as `shot_<name>_<nn>.png`: flicker shows between
/// consecutive frames, never in one shot. (name, shots left, every, frames to skip, next index)
pub static SHOT_BURST: Mutex<Option<(String, u32, u32, u32, u32)>> = Mutex::new(None);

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

sysv! {
    fn sceVideoOutOpen(user: i32, bus: i32, index: i32, param: *const u8) -> i32 {
        if bus != 0 { return 0x8029_0002u32 as i32; }
        let mut g = PORT.lock();
        if g.is_some() { return 0x8029_0009u32 as i32; } // resource busy
        *g = Some(Port {
            buffers: [None; 16],
            groups: 0,
            flip_events: Vec::new(),
            count: 0,
            process_time: 0,
            tsc: 0,
            flip_arg: 0,
            current: -1,
        });
        drop(g);
        crate::info!("sceVideoOutOpen -> 1");
        1
    }
    fn sceVideoOutClose(h: i32) -> i32 {
        if h != 1 { return ERR_INVALID_HANDLE; }
        0
    }
    /// (How often the console shows a new picture; here `native::frame` holds the rate.)
    fn sceVideoOutSetFlipRate(h: i32, rate: i32) -> i32 {
        if PORT.lock().is_none() { return ERR_INVALID_HANDLE; }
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
        for i in 0..num as usize {
            p.buffers[start as usize + i] = Some(DisplayBuffer { group: p.groups as i32 });
        }
        let group = p.groups;
        p.groups += 1;
        crate::info!("sceVideoOutRegisterBuffers [{start}..{}) {}x{} pitch {} format {:#x} -> group {group}", start + num, *attr.add(3), *attr.add(4), *attr.add(5), *attr);
        group as i32
    }
    /// (A picture without the engine's frame: an empty one, index -1, twice while the game makes its display buffers anew, as it does at its start at every size but
    /// 1920x1080. It counts as shown.)
    fn sceVideoOutSubmitFlip(h: i32, index: i32, mode: u32, arg: i64) -> i32 {
        if h != 1 { return ERR_INVALID_HANDLE; }
        if index >= 16 { return ERR_INVALID_INDEX; }
        flipped(index, arg);
        0
    }
    fn sceVideoOutGetFlipStatus(h: i32, st: *mut u64) -> i32 {
        let g = PORT.lock();
        let Some(p) = g.as_ref() else { return ERR_INVALID_HANDLE };
        if st.is_null() { return 0x8029_0001u32 as i32; }
        *st = p.count;
        *st.add(1) = p.process_time;
        *st.add(2) = p.tsc;
        *st.add(3) = p.flip_arg as u64;
        *st.add(4) = p.tsc;
        *st.add(5) = 0;
        let i = st.add(6) as *mut i32;
        *i = 0; // gcQueueNum
        *i.add(1) = 0; // flipPendingNum: a picture counts as shown when it is handed over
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
        if PORT.lock().is_none() { return ERR_INVALID_HANDLE; }
        0
    }
    /// Until the console's display would begin its next picture, sixty times a second.
    fn sceVideoOutWaitVblank(h: i32) -> i32 {
        if PORT.lock().is_none() { return ERR_INVALID_HANDLE; }
        const EVERY: u64 = 16_667;
        std::thread::sleep(Duration::from_micros(EVERY - crate::hle::kernel::time::process_time_us() % EVERY));
        0
    }
    fn sceVideoOutGetDeviceCapabilityInfo_(h: i32, info: *mut u64) -> i32 {
        if info.is_null() { return ERR_INVALID_ADDRESS; }
        // (Bit 7: BT.2020 PQ, which is HDR10; without it the game draws its ordinary picture.)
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
        if GAMMA.swap(gamma.to_bits(), std::sync::atomic::Ordering::Relaxed) != gamma.to_bits() {
            crate::info!("video: the display's gamma {gamma}, by the game's Screen Brightness");
        }
        0
    }
    fn sceVideoOutSetWindowModeMargins(h: i32, top: i32, bottom: i32) -> i32 { 0 }
    fn sceVideoOutSubmitChangeBufferAttribute(h: i32, group: i32, attr: *const u32) -> i32 {
        let g = PORT.lock();
        let Some(p) = g.as_ref() else { return ERR_INVALID_HANDLE };
        if attr.is_null() { return ERR_INVALID_ADDRESS; }
        let n = p.buffers.iter().flatten().filter(|b| b.group == group).count();
        crate::info!("sceVideoOutSubmitChangeBufferAttribute(group {group}): {}x{} pitch {} format {:#x} -> {n} buffers", *attr.add(3), *attr.add(4), *attr.add(5), *attr);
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
