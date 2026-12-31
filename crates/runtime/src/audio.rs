//! Host audio output for the title's AudioOut ports.
//!
//! Each port queues its blocks as 7.1 frames (FL FR FC LFE BL BR SL SR, port
//! volume applied); whoever feeds the sound device (`sound_windows`, SDL on
//! other systems) mixes the ports into the device's layout: 7.1, 5.1 or
//! stereo, 48 kHz float. An output call blocks while its port has `CAP` frames
//! queued, so the title's mixer is paced by the audio device, as it is by the
//! hardware, but never for longer than `PATIENCE`: a device that takes nothing
//! any more doesn't stop the game. (The way to the device: from the owner's
//! another port, its `audio.rs`, 5995939, since 2026-12-31 on Windows from
//! Another port's; the fades, the limiter and the levels are this port's.)
//!
//! Settings, at once: `audio_device` (the system's own choice, followed when
//! it changes, or a device by name), `audio_channels`, `volume` (0-100: gain
//! (v/100)^2), `mute_unfocused`; with `pause_unfocused` the title's output
//! calls wait while another window is in front (`crate::focus`).
//!
//! Without a device (none present, or SOTC_AUDIO=0) the caller paces output in
//! real time and the audio is discarded; the device's thread looks again every
//! two seconds. SOTC_SOUND=sdl: SDL's way on Windows too. SOTC_AUDIO=silent: everything as usual, but what reaches the
//! device is silence (test runs on a PC somebody uses).
//! SOTC_AUDIO_DUMP=<dir>: each port's stream is also written in stereo to
//! `<dir>/port<N>.f32` (interleaved little-endian float32, 48 kHz).

use parking_lot::{Condvar, Mutex};
use sotc_config::settings::AudioChannels;
use std::collections::VecDeque;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

pub const RATE: u32 = 48000;
/// Frames a port may queue before its output call blocks: two pieces of the
/// device's (20 ms), so that a sound is heard soon; more, up to 43 ms, on a PC
/// that was late with them once.
const QUEUED: usize = 960;
const MOST_QUEUED: usize = 2048;
static CAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(QUEUED);
/// Samples the device takes at a time: 10 ms (SDL's way).
const TOGETHER: u32 = 480;
/// How long an output call waits for the device to take something.
const PATIENCE: std::time::Duration = std::time::Duration::from_millis(250);

struct Port {
    /// Frames in 7.1; its own sound has more than two channels.
    fifo: VecDeque<[f32; 8]>,
    wide: bool,
    /// Has had audio (underruns count only after that).
    started: bool,
    /// Ran dry in the last mix: its next frames fade in (`FADE`).
    dry: bool,
    /// Per-channel gain (sceAudioOutSetVolume, 32768 = 0 dB).
    volume: [f32; 8],
    dump: Option<std::fs::File>,
    wide_dump: Option<std::fs::File>,
    /// Frames still to dump (`start_dump`); unlimited for SOTC_AUDIO_DUMP.
    dump_left: usize,
}

struct Mixer {
    ports: Vec<Option<Port>>,
    /// The device thread is playing.
    playing: bool,
    /// The device takes nothing any more: the clock goes on instead, until it asks again.
    stalled: bool,
    started: bool,
    /// The volume as it is heard, on its way to what it is set to.
    gain: f32,
    /// The output limiter's peak envelope (`mix`).
    limit_env: f32,
    /// With 5.1 or 7.1: each channel's sum of squares and the frames since the
    /// last levels line.
    levels: [f64; 8],
    level_frames: u64,
}

static MIXER: Mutex<Mixer> = Mutex::new(Mixer { ports: Vec::new(), playing: false, stalled: false, started: false, gain: 0.0, limit_env: 0.0, levels: [0.0; 8], level_frames: 0 });
/// What the PC menu set, over settings.txt's: the device (None: settings.txt's),
/// the channels, the volume; and counts the changes.
static LIVE: Mutex<(Option<String>, Option<AudioChannels>)> = Mutex::new((None, None));
static CHANGES: AtomicU32 = AtomicU32::new(0);
/// The master volume in percent (u32::MAX: settings.txt's), and silence while
/// another window is in front.
static VOLUME: AtomicU32 = AtomicU32::new(u32::MAX);
static MUTE: AtomicBool = AtomicBool::new(false);

/// Audio channels, the device from now on (the PC menu): it is opened again.
pub fn set_channels(c: AudioChannels) {
    LIVE.lock().1 = Some(c);
    CHANGES.fetch_add(1, Relaxed);
}
pub fn set_device(name: &str) {
    LIVE.lock().0 = Some(name.to_string());
    CHANGES.fetch_add(1, Relaxed);
}
pub fn set_master(percent: u32) {
    VOLUME.store(percent.min(100), Relaxed);
}
pub fn set_mute_unfocused(on: bool) {
    MUTE.store(on, Relaxed);
}

fn wanted() -> (String, AudioChannels) {
    let l = LIVE.lock();
    (l.0.clone().unwrap_or_else(|| crate::config::settings().audio_device.clone()), l.1.unwrap_or(crate::config::settings().audio_channels))
}
static CV: Condvar = Condvar::new();
/// Frames written to each port's SOTC_AUDIO_DUMP file (for placing logged
/// events in the dump).
static DUMPED: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// The channels the player hears: 2, 6 or 8.
static HEARD: AtomicU32 = AtomicU32::new(2);
/// What the console says of its speakers (`sceAudioOutGetPortState`): the game mixes for as many as there are, where its own effects ask.
pub fn heard() -> u8 {
    HEARD.load(Relaxed) as u8
}

/// Frames written so far to port `idx`'s dump file.
pub fn dumped_frames(idx: usize) -> u64 {
    DUMPED.get(idx).map_or(0, |d| d.load(Relaxed))
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_AUDIO").map(|v| v != "0").unwrap_or(!crate::testrun::no_devices()))
}

pub fn open_port(idx: usize) {
    let dump = std::env::var_os("SOTC_AUDIO_DUMP").and_then(|d| {
        let dir = std::path::PathBuf::from(d);
        let _ = std::fs::create_dir_all(&dir);
        std::fs::File::create(dir.join(format!("port{}.f32", idx + 1))).ok()
    });
    // (SOTC_AUDIO_DUMP_WIDE=1: every channel as well, `port<N>_8.f32`, in Windows' order.)
    let wide_dump = std::env::var_os("SOTC_AUDIO_DUMP").filter(|_| std::env::var_os("SOTC_AUDIO_DUMP_WIDE").is_some()).and_then(|d| std::fs::File::create(std::path::PathBuf::from(d).join(format!("port{}_8.f32", idx + 1))).ok());
    let mut m = MIXER.lock();
    if m.ports.len() <= idx {
        m.ports.resize_with(idx + 1, || None);
    }
    m.ports[idx] = Some(Port { fifo: VecDeque::new(), wide: false, started: false, dry: false, volume: [1.0; 8], dump, wide_dump, dump_left: usize::MAX });
    if !m.started && enabled() {
        m.started = true;
        std::thread::Builder::new().name("sound".into()).spawn(keep_playing).ok();
    }
}

/// Dumps every open port's next `frames` stereo frames to `<dir>/port<N>.f32`
/// (interleaved little-endian float32, 48 kHz).
pub fn start_dump(dir: &std::path::Path, frames: usize) {
    let _ = std::fs::create_dir_all(dir);
    let mut m = MIXER.lock();
    for (i, p) in m.ports.iter_mut().enumerate() {
        if let Some(p) = p {
            p.dump = std::fs::File::create(dir.join(format!("port{}.f32", i + 1))).ok();
            p.dump_left = frames;
        }
    }
    crate::info!("audio: dumping {} s of every port to {}", frames / RATE as usize, dir.display());
}

pub fn close_port(idx: usize) {
    if let Some(p) = MIXER.lock().ports.get_mut(idx) {
        *p = None;
    }
    CV.notify_all();
}

pub fn set_volume(idx: usize, channel: usize, vol: i32) {
    if let Some(Some(p)) = MIXER.lock().ports.get_mut(idx) {
        if channel < 8 {
            p.volume[channel] = (vol.max(0) as f32 / 32768.0).min(4.0);
        }
    }
}

/// One frame of `ch` channels in 7.1's layout (Windows' order: FL FR FC LFE
/// BL BR SL SR). The PS4's 8-channel formats order their surround pairs
/// side then back (L R C LFE Ls Rs Lb Rb); its `_STD` formats (6, 7) are in
/// Windows' order already. Mono and stereo ports go to the front pair.
fn surround(s: &[f32], vol: &[f32; 8], std_order: bool) -> [f32; 8] {
    let g = |i: usize| s[i] * vol[i];
    match s.len() {
        1 => [g(0), g(0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        2 => [g(0), g(1), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        _ if std_order => [g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7)],
        _ => [g(0), g(1), g(2), g(3), g(6), g(7), g(4), g(5)],
    }
}

const C3DB: f32 = 0.7071;
/// A 7.1 frame to stereo; `wide`: its sound has more than the front pair.
fn stereo(f: &[f32; 8], wide: bool) -> [f32; 2] {
    if !wide {
        return [f[0], f[1]];
    }
    let (sl, sr) = (f[4] + f[6], f[5] + f[7]);
    [0.8 * (f[0] + C3DB * f[2] + C3DB * sl), 0.8 * (f[1] + C3DB * f[2] + C3DB * sr)]
}
/// A 7.1 frame added to one of the device's (2; 6: 5.1, the surrounds at the
/// sides; 8), `g` times as loud.
fn add(f: &[f32; 8], wide: bool, g: f32, out: &mut [f32]) {
    match out.len() {
        8 => out.iter_mut().zip(f).for_each(|(o, v)| *o += v * g),
        6 => out.iter_mut().zip([f[0], f[1], f[2], f[3], f[6] + C3DB * f[4], f[7] + C3DB * f[5]]).for_each(|(o, v)| *o += v * g),
        _ => out.iter_mut().zip(stereo(f, wide)).for_each(|(o, v)| *o += v * g),
    }
}

/// Queues one block of `frames` frames with `channels` channels (16-bit or
/// float samples; `std_order`: the PS4's `_STD` 8-channel order) for port
/// `idx`. Returns false when no device plays the audio (the caller then
/// paces in real time).
///
/// # Safety
/// `data` must point to `frames * channels` samples.
pub unsafe fn output(idx: usize, data: *const u8, frames: usize, channels: usize, float: bool, std_order: bool) -> bool {
    crate::focus::wait_while_paused();
    let ch = channels.clamp(1, 8);
    let mut m = MIXER.lock();
    let Some(Some(port)) = m.ports.get_mut(idx) else { return false };
    let vol = port.volume;
    let wide = ch > 2;
    port.wide = wide;
    let mut block = Vec::with_capacity(frames);
    if !data.is_null() {
        let mut frame = [0f32; 8];
        for f in 0..frames {
            for (c, v) in frame.iter_mut().enumerate().take(ch) {
                let i = f * ch + c;
                // SAFETY: the caller's samples, `frames * channels` of them.
                *v = unsafe { if float { (data as *const f32).add(i).read_unaligned() } else { (data as *const i16).add(i).read_unaligned() as f32 / 32768.0 } };
            }
            block.push(surround(&frame[..ch], &vol, std_order));
        }
    }
    if let Some(Some(port)) = m.ports.get_mut(idx) {
        if let Some(f) = &mut port.wide_dump {
            let bytes: Vec<u8> = block.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
            let _ = f.write_all(&bytes);
        }
        if let Some(f) = &mut port.dump {
            // (Dumps stay stereo: `audiodump` and its tools.)
            let n = block.len().min(port.dump_left);
            let bytes: Vec<u8> =
                block[..n].iter().flat_map(|s| stereo(s, wide)).flat_map(|v| v.to_le_bytes()).collect();
            let _ = f.write_all(&bytes);
            port.dump_left -= n;
            if let Some(d) = DUMPED.get(idx) {
                d.fetch_add(n as u64, Relaxed);
            }
            if port.dump_left == 0 {
                port.dump = None;
            }
        }
    }
    if !m.playing || m.stalled {
        return false;
    }
    // Paced by the device: wait while this port has enough queued.
    let since = std::time::Instant::now();
    loop {
        let queued = match m.ports.get(idx) {
            Some(Some(p)) => p.fifo.len(),
            _ => return true,
        };
        if queued < CAP.load(Relaxed) || !m.playing {
            break;
        }
        if since.elapsed() >= PATIENCE {
            crate::warn!("audio: the device takes nothing any more: the game goes on without sound until it does");
            m.stalled = true;
            return false;
        }
        CV.wait_for(&mut m, std::time::Duration::from_millis(50));
    }
    if let Some(Some(p)) = m.ports.get_mut(idx) {
        p.fifo.extend(block);
    }
    m.playing
}

/// Mixes the ports into `out` (interleaved frames of `ch` channels).
fn mix(out: &mut [f32], ch: usize) {
    out.fill(0.0);
    let mut m = MIXER.lock();
    if std::mem::replace(&mut m.stalled, false) {
        crate::info!("audio: the device takes sound again");
    }
    let mut short = 0usize;
    for p in m.ports.iter_mut().flatten() {
        let want = out.len() / ch;
        // (A port that has started and then runs dry: an underrun, heard as a gap.)
        if p.fifo.len() < want && p.started {
            short += want - p.fifo.len();
        }
        if !p.fifo.is_empty() {
            p.started = true;
        }
        // Around a gap the audio fades out and back in (`FADE` frames)
        // instead of stepping to silence and back, which clicked.
        let n = p.fifo.len().min(want);
        let gap = n < want && p.started;
        for (k, frame) in out.chunks_exact_mut(ch).take(n).enumerate() {
            let s = p.fifo.pop_front().unwrap_or([0.0; 8]);
            let mut g = 1.0;
            if p.dry && k < FADE {
                g = (k + 1) as f32 / FADE as f32;
            }
            if gap && n - k <= FADE {
                g *= (n - k) as f32 / (FADE + 1) as f32;
            }
            add(&s, p.wide, g, frame);
        }
        p.dry = gap;
    }
    note_underrun(if crate::focus::paused() { 0 } else { short });
    // (Late once: more is kept ready from then on. Not while the game is held in the background.)
    if short > 0 && !crate::focus::paused() {
        let cap = CAP.load(Relaxed);
        if cap < MOST_QUEUED {
            CAP.store((cap + 256).min(MOST_QUEUED), Relaxed);
        }
    }
    let muted = silent() || (MUTE.load(Relaxed) && !crate::focus::focused());
    let gain = if muted { 0.0 } else { master_gain() };
    // (The downmix of 8 channels each limited at full scale can exceed it:
    // gain reduction - a peak envelope that jumps to each new peak and
    // decays in 100 ms - instead of clipping; the clamp only as a safety.
    // The same over every channel in 7.1.)
    // (Another volume, or silence in the background, comes within `FADE` frames too: from one to the next it clicked.)
    let mut env = m.limit_env;
    let mut now = m.gain;
    let mut levels = [0f64; 8];
    for frame in out.chunks_exact_mut(ch) {
        now += (gain - now).clamp(-1.0 / FADE as f32, 1.0 / FADE as f32);
        let peak = frame.iter().fold(0f32, |a, v| a.max((v * now).abs()));
        env = peak.max(env * LIMIT_DECAY);
        let g = if env > LIMIT { LIMIT / env } else { 1.0 };
        for (c, v) in frame.iter_mut().enumerate() {
            *v = (*v * now * g).clamp(-1.0, 1.0);
            levels[c] += (*v as f64) * (*v as f64);
        }
    }
    m.limit_env = if env < 1e-20 { 0.0 } else { env };
    m.gain = now;
    if ch >= 6 {
        for (a, l) in m.levels.iter_mut().zip(levels) {
            *a += l;
        }
        m.level_frames += (out.len() / ch) as u64;
        if m.level_frames >= RATE as u64 * 10 {
            let n = m.level_frames as f64;
            let db: Vec<String> = m.levels[..ch].iter().map(|s| format!("{:.0}", 10.0 * (s / n).max(1e-12).log10())).collect();
            crate::info!("audio: levels over 10 s, dBFS {}: {}", if ch == 8 { "FL FR FC LFE BL BR SL SR" } else { "FL FR FC LFE SL SR" }, db.join(" "));
            m.levels = [0.0; 8];
            m.level_frames = 0;
        }
    }
    drop(m);
    CV.notify_all();
}

/// The output limiter's level and its envelope's per-frame decay (100 ms).
const LIMIT: f32 = 0.98;
const LIMIT_DECAY: f32 = 0.999_791_7;
/// Frames of the fades around an underrun's gap (~2.7 ms).
const FADE: usize = 128;

/// Underrun statistics: frames the device asked for that a playing port did
/// not have, logged every 10 s while there are any.
fn note_underrun(frames: usize) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    static EVENTS: AtomicU64 = AtomicU64::new(0);
    static LAST: parking_lot::Mutex<Option<std::time::Instant>> = parking_lot::Mutex::new(None);
    if frames > 0 {
        FRAMES.fetch_add(frames as u64, Ordering::Relaxed);
        EVENTS.fetch_add(1, Ordering::Relaxed);
    }
    let mut last = LAST.lock();
    let now = std::time::Instant::now();
    let due = last.is_none_or(|t| now.duration_since(t).as_secs() >= 10);
    if due {
        *last = Some(now);
        let (f, e) = (FRAMES.swap(0, Ordering::Relaxed), EVENTS.swap(0, Ordering::Relaxed));
        if e > 0 {
            crate::info!("audio: {e} underruns in the last 10 s ({f} frames = {:.1} ms of gaps)", f as f64 / RATE as f64 * 1000.0);
        }
    }
}

fn master_gain() -> f32 {
    let v = match VOLUME.load(Relaxed) {
        u32::MAX => crate::config::settings().volume,
        v => v,
    };
    let v = v.min(100) as f32 / 100.0;
    v * v
}

fn silent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_AUDIO").is_ok_and(|v| v == "silent"))
}

/// Whose turn it is to play: a thread that isn't any more ends without touching anything (`keep_playing`).
static TURN: AtomicU32 = AtomicU32::new(0);
/// When the thread that plays began to let its device go; None: it plays, or looks for one.
static LEAVING: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// Sees to it that there is a thread that plays. One that doesn't come back from letting a device go (a driver that hangs) is left alone after a while, and another one takes over.
fn keep_playing() {
    crate::log::set_thread_name("sound");
    crate::cores::away();
    loop {
        let turn = TURN.fetch_add(1, Relaxed) + 1;
        *LEAVING.lock() = None;
        let Ok(t) = std::thread::Builder::new().name("audio-out".into()).spawn(move || device_thread(turn)) else {
            std::thread::sleep(std::time::Duration::from_secs(2));
            continue;
        };
        while !t.is_finished() {
            std::thread::sleep(std::time::Duration::from_millis(500));
            if LEAVING.lock().is_some_and(|t| t.elapsed().as_secs() >= 5) {
                crate::warn!("audio: a device isn't let go: another thread plays from now on");
                break;
            }
        }
    }
}

/// From now on nobody waits for the device: before it is let go, which can take long where it is gone already.
fn leaves(turn: u32) {
    if TURN.load(Relaxed) == turn {
        MIXER.lock().playing = false;
        CV.notify_all();
        *LEAVING.lock() = Some(std::time::Instant::now());
    }
}

/// Looks after the device: opens it, again when the settings ask for another
/// one or it is gone, and until one works.
fn device_thread(turn: u32) {
    crate::log::set_thread_name("audio-out");
    crate::cores::away();
    let mut failures = 0u32;
    while TURN.load(Relaxed) == turn {
        let begun = std::time::Instant::now();
        let r = play(turn);
        if TURN.load(Relaxed) != turn {
            return;
        }
        leaves(turn);
        *LEAVING.lock() = None;
        match r {
            Ok(()) => failures = 0,
            Err(e) => {
                // (One that played and is gone: at once on what is there now.)
                if begun.elapsed().as_secs() >= 5 {
                    failures = 0;
                }
                if failures == 0 {
                    crate::warn!("audio: host output unavailable or lost ({e}); audio is paced in real time without sound until a device works");
                }
                failures += 1;
                std::thread::sleep(std::time::Duration::from_millis(if failures == 1 { 300 } else { 2000 }));
            }
        }
    }
}

/// Windows' own way is taken (`sound_windows`), not SDL's.
#[cfg(windows)]
fn direct() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_SOUND").map_or(true, |v| v != "sdl"))
}

/// Names of the devices that can play (for the PC menu's choice).
pub fn device_names() -> Vec<String> {
    #[cfg(windows)]
    if direct() {
        return crate::sound_windows::look().map(|t| t.all.into_iter().map(|d| d.0).collect()).unwrap_or_default();
    }
    crate::sdl().map(|s| s.sound_devices().into_iter().map(|d| d.name).collect()).unwrap_or_default()
}

/// Which devices there are, once a run.
fn listed(names: &mut dyn Iterator<Item = String>) {
    static LISTED: AtomicBool = AtomicBool::new(false);
    if !LISTED.swap(true, Relaxed) {
        crate::info!("audio: devices {}", names.map(|d| format!("'{d}'")).collect::<Vec<_>>().join(", "));
    }
}

/// It plays: what, for the log, and the game's sound goes there from now on.
fn plays(name: &str, channels: usize, asked: AudioChannels, device: (usize, u32, u32)) {
    HEARD.store(channels as u32, Relaxed);
    crate::info!(
        "audio: '{name}', {} (the device has {} channels; audio_channels {}), {} Hz, {} samples at a time{}",
        match channels {
            8 => "7.1",
            6 => "5.1",
            _ => "stereo",
        },
        device.0,
        asked.key(),
        device.1,
        device.2,
        if silent() { "; silent" } else { "" }
    );
    let mut m = MIXER.lock();
    (m.playing, m.stalled) = (true, false);
    drop(m);
    CV.notify_all();
}

/// Plays on the wanted device until another one is wanted, or the one to play
/// on is another one now (Ok), or it fails (Err).
fn play(turn: u32) -> Result<(), String> {
    let changes = CHANGES.load(Relaxed);
    let (name, channels) = wanted();
    let want = name.to_ascii_lowercase();
    let own = want.is_empty() || want == "auto";
    let missing = || crate::warn!("audio: device '{name}' not found; the system's own choice until it is there");
    let n = match channels {
        AudioChannels::Auto => None,
        AudioChannels::Stereo => Some(2),
        AudioChannels::Six => Some(6),
        AudioChannels::Surround => Some(8),
    };
    #[cfg(windows)]
    if direct() {
        listed(&mut crate::sound_windows::look().unwrap_or_default().all.into_iter().map(|d| d.0));
        let mut opened = |o: &crate::sound_windows::Opened| {
            if !o.asked {
                missing();
            }
            plays(&o.name, o.channels, channels, o.device);
        };
        let mut other = || {
            if TURN.load(Relaxed) != turn {
                return true;
            }
            let other = CHANGES.load(Relaxed) != changes;
            if other {
                crate::info!("audio: other settings, opening the device again");
            }
            other
        };
        return crate::sound_windows::play((!own).then_some(name.as_str()), n, RATE, &mut mix, &mut opened, &mut other, &mut || leaves(turn));
    }
    let sdl = crate::sdl()?;
    let devices = sdl.sound_devices();
    listed(&mut devices.iter().map(|d| d.name.clone()));
    let find = |l: &[sdl::sound::Device]| l.iter().find(|d| d.name.to_ascii_lowercase() == want).or_else(|| l.iter().find(|d| d.name.to_ascii_lowercase().contains(&want))).filter(|_| !own).cloned();
    let chosen = find(&devices);
    if chosen.is_none() && !own {
        missing();
    }
    let out = sdl.play(chosen.as_ref().map(|d| d.id), n, RATE, TOGETHER, Box::new(mix))?;
    plays(&out.name, out.channels, channels, out.device);
    let mut elsewhere = 0;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(200));
        let other = CHANGES.load(Relaxed) != changes;
        if other {
            crate::info!("audio: other settings, opening the device again");
        }
        // (The system's own choice is followed by SDL; a device that was picked and is gone, or back again, is ours to see. Others may come and go. Seen for a second, so that one that flickers
        // settles first.)
        elsewhere = if !own && find(&sdl.sound_devices()) != chosen { elsewhere + 1 } else { 0 };
        if elsewhere >= 5 {
            crate::info!("audio: the device to play on is another one now");
        }
        if other || elsewhere >= 5 || TURN.load(Relaxed) != turn {
            leaves(turn);
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channels_go_where_the_device_has_them() {
        let v = [1.0; 8];
        // The console's eight: L R C LFE, the sides, the back.
        let f = surround(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &v, false);
        assert_eq!(f, [1.0, 2.0, 3.0, 4.0, 7.0, 8.0, 5.0, 6.0]);
        let (mut two, mut six, mut eight) = ([0.0; 2], [0.0; 6], [0.0; 8]);
        add(&f, true, 1.0, &mut two);
        add(&f, true, 1.0, &mut six);
        add(&f, true, 0.5, &mut eight);
        assert_eq!(two, stereo(&f, true));
        assert!((two[0] - 0.8 * (1.0 + C3DB * 3.0 + C3DB * 12.0)).abs() < 1e-5);
        assert_eq!(six[..4], [1.0, 2.0, 3.0, 4.0]);
        assert!((six[4] - (5.0 + C3DB * 7.0)).abs() < 1e-5);
        assert_eq!(eight, f.map(|x| x * 0.5));
        // A stereo sound stays as loud as it is.
        let mut two = [0.0; 2];
        add(&surround(&[0.5, -0.5], &v, false), false, 1.0, &mut two);
        assert_eq!(two, [0.5, -0.5]);
    }
}
