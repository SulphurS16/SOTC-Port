//! Host audio output for the title's AudioOut ports.
//!
//! Each port queues its blocks (downmixed to stereo, port volume applied); a
//! device thread mixes the ports and plays them through WASAPI (shared mode,
//! 48 kHz float stereo; the system converts to the device format). An output
//! call blocks while its port has `MAX_QUEUED` frames queued, so the title's
//! mixer is paced by the audio device, as it is by the hardware.
//!
//! Without a device (none present, initialization failed, or SOTC_AUDIO=0) the
//! caller paces output in real time and the audio is discarded. When the
//! device goes away (unplugged, default device changed) the device thread
//! opens the default device again (every 2 s until one works). The mix is
//! scaled by the master volume of settings.txt (`volume`, 0-100: gain
//! (v/100)^2).
//! SOTC_AUDIO_DUMP=<dir>: each port's stereo stream is also written to
//! `<dir>/port<N>.f32` (interleaved little-endian float32, 48 kHz).

use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::io::Write;

pub const RATE: u32 = 48000;
/// Frames a port may queue before its output call blocks (~43 ms).
const MAX_QUEUED: usize = 2048;

struct Port {
    /// Frames in the output's layout (`Mixer::out_ch` channels used).
    fifo: VecDeque<[f32; 8]>,
    /// Has had audio (underruns count only after that).
    started: bool,
    /// Ran dry in the last mix: its next frames fade in (`FADE`).
    dry: bool,
    /// Per-channel gain (sceAudioOutSetVolume, 32768 = 0 dB).
    volume: [f32; 8],
    dump: Option<std::fs::File>,
    /// Frames still to dump (`start_dump`); unlimited for SOTC_AUDIO_DUMP.
    dump_left: usize,
}

struct Mixer {
    ports: Vec<Option<Port>>,
    /// The device thread is playing.
    playing: bool,
    started: bool,
    /// The output limiter's peak envelope (`mix`).
    limit_env: f32,
    /// The output's channels: 2 (stereo, the ports downmixed) or 8 (7.1,
    /// Windows' order FL FR FC LFE BL BR SL SR).
    out_ch: usize,
    /// 7.1: each channel's sum of squares and the frames since the last
    /// levels line (`note_levels`).
    levels: [f64; 8],
    level_frames: u64,
}

static MIXER: Mutex<Mixer> = Mutex::new(Mixer { ports: Vec::new(), playing: false, started: false, limit_env: 0.0, out_ch: 2, levels: [0.0; 8], level_frames: 0 });
/// The device is opened again with the channels of the setting in force
/// (the PC menu's Audio Channels).
static REOPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The setting in force (0: settings.txt's; 1 auto, 2 stereo, 3 7.1).
static LIVE_CHANNELS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Audio channels from now on (the PC menu): the device is opened again.
pub fn set_channels(c: sotc_config::settings::AudioChannels) {
    use sotc_config::settings::AudioChannels;
    let v = match c {
        AudioChannels::Auto => 1,
        AudioChannels::Stereo => 2,
        AudioChannels::Surround => 3,
    };
    LIVE_CHANNELS.store(v, std::sync::atomic::Ordering::Relaxed);
    REOPEN.store(true, std::sync::atomic::Ordering::Relaxed);
}

fn channels_setting() -> sotc_config::settings::AudioChannels {
    use sotc_config::settings::AudioChannels;
    match LIVE_CHANNELS.load(std::sync::atomic::Ordering::Relaxed) {
        1 => AudioChannels::Auto,
        2 => AudioChannels::Stereo,
        3 => AudioChannels::Surround,
        _ => crate::config::settings().audio_channels,
    }
}
static CV: Condvar = Condvar::new();
/// Frames written to each port's SOTC_AUDIO_DUMP file (for placing logged
/// events in the dump).
static DUMPED: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Frames written so far to port `idx`'s dump file.
pub fn dumped_frames(idx: usize) -> u64 {
    DUMPED.get(idx).map_or(0, |d| d.load(std::sync::atomic::Ordering::Relaxed))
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
    let mut m = MIXER.lock();
    if m.ports.len() <= idx {
        m.ports.resize_with(idx + 1, || None);
    }
    m.ports[idx] = Some(Port { fifo: VecDeque::new(), started: false, dry: false, volume: [1.0; 8], dump, dump_left: usize::MAX });
    if !m.started && enabled() {
        m.started = true;
        std::thread::Builder::new().name("audio-out".into()).spawn(device_thread).ok();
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

/// Downmixes one frame of `ch` channels (PS4 order: FL FR FC LFE, then the
/// surround pairs) to stereo.
fn downmix(s: &[f32], vol: &[f32; 8]) -> [f32; 2] {
    let g = |i: usize| s[i] * vol[i];
    match s.len() {
        1 => [g(0), g(0)],
        2 => [g(0), g(1)],
        _ => {
            const C: f32 = 0.7071;
            let (l, r, c) = (g(0), g(1), g(2));
            let (sl, sr) = (g(4) + g(6), g(5) + g(7));
            [0.8 * (l + C * c + C * sl), 0.8 * (r + C * c + C * sr)]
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

/// A 7.1 frame (Windows' order) to stereo, for dumps.
fn surround_to_stereo(f: &[f32; 8]) -> [f32; 2] {
    const C: f32 = 0.7071;
    let (sl, sr) = (f[4] + f[6], f[5] + f[7]);
    [0.8 * (f[0] + C * f[2] + C * sl), 0.8 * (f[1] + C * f[2] + C * sr)]
}

/// Queues one block of `frames` frames with `channels` channels (16-bit or
/// float samples; `std_order`: the PS4's `_STD` 8-channel order) for port
/// `idx`. Returns false when no device plays the audio (the caller then
/// paces in real time).
///
/// # Safety
/// `data` must point to `frames * channels` samples.
pub unsafe fn output(idx: usize, data: *const u8, frames: usize, channels: usize, float: bool, std_order: bool) -> bool {
    let ch = channels.clamp(1, 8);
    let mut m = MIXER.lock();
    let Some(Some(port)) = m.ports.get(idx) else { return false };
    let vol = port.volume;
    let wide = m.out_ch == 8;
    let mut block = Vec::with_capacity(frames);
    if !data.is_null() {
        let mut frame = [0f32; 8];
        for f in 0..frames {
            for (c, v) in frame.iter_mut().enumerate().take(ch) {
                let i = f * ch + c;
                *v = if float { std::ptr::read_unaligned((data as *const f32).add(i)) } else { std::ptr::read_unaligned((data as *const i16).add(i)) as f32 / 32768.0 };
            }
            block.push(if wide {
                surround(&frame[..ch], &vol, std_order)
            } else {
                let [l, r] = downmix(&frame[..ch], &vol);
                [l, r, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            });
        }
    }
    if let Some(Some(port)) = m.ports.get_mut(idx) {
        if let Some(f) = &mut port.dump {
            // (Dumps stay stereo: `audiodump` and its tools.)
            let n = block.len().min(port.dump_left);
            let bytes: Vec<u8> =
                block[..n].iter().flat_map(|s| if wide { surround_to_stereo(s) } else { [s[0], s[1]] }).flat_map(|v| v.to_le_bytes()).collect();
            let _ = f.write_all(&bytes);
            port.dump_left -= n;
            if let Some(d) = DUMPED.get(idx) {
                d.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
            }
            if port.dump_left == 0 {
                port.dump = None;
            }
        }
    }
    if !m.playing {
        return false;
    }
    // Paced by the device: wait while this port has enough queued.
    loop {
        let queued = match m.ports.get(idx) {
            Some(Some(p)) => p.fifo.len(),
            _ => return true,
        };
        if queued < MAX_QUEUED || !m.playing {
            break;
        }
        CV.wait_for(&mut m, std::time::Duration::from_millis(100));
    }
    if let Some(Some(p)) = m.ports.get_mut(idx) {
        p.fifo.extend(block);
    }
    m.playing
}

/// Mixes the ports into `out` (interleaved frames of `Mixer::out_ch`
/// channels).
fn mix(out: &mut [f32]) {
    out.fill(0.0);
    let mut m = MIXER.lock();
    let ch = m.out_ch;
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
            for (o, v) in frame.iter_mut().zip(s.iter()) {
                *o += v * g;
            }
        }
        p.dry = gap;
    }
    note_underrun(short);
    let gain = master_gain();
    // (The downmix of 8 channels each limited at full scale can exceed it:
    // gain reduction - a peak envelope that jumps to each new peak and
    // decays in 100 ms - instead of clipping; the clamp only as a safety.
    // The same over every channel in 7.1.)
    let mut env = m.limit_env;
    let mut levels = [0f64; 8];
    for frame in out.chunks_exact_mut(ch) {
        let peak = frame.iter().fold(0f32, |a, v| a.max((v * gain).abs()));
        env = peak.max(env * LIMIT_DECAY);
        let g = if env > LIMIT { LIMIT / env } else { 1.0 };
        for (c, v) in frame.iter_mut().enumerate() {
            *v = (*v * gain * g).clamp(-1.0, 1.0);
            levels[c] += (*v as f64) * (*v as f64);
        }
    }
    m.limit_env = if env < 1e-20 { 0.0 } else { env };
    if ch == 8 {
        for (a, l) in m.levels.iter_mut().zip(levels) {
            *a += l;
        }
        m.level_frames += (out.len() / ch) as u64;
        if m.level_frames >= RATE as u64 * 10 {
            let n = m.level_frames as f64;
            let db: Vec<String> = m.levels.iter().map(|s| format!("{:.0}", 10.0 * (s / n).max(1e-12).log10())).collect();
            crate::info!("audio: 7.1 levels over 10 s, dBFS FL FR FC LFE BL BR SL SR: {}", db.join(" "));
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
    static G: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *G.get_or_init(|| {
        let v = crate::config::settings().volume.min(100) as f32 / 100.0;
        v * v
    })
}

fn device_thread() {
    crate::log::set_thread_name("audio-out");
    // (It waits on the device's event and mixes a buffer's worth per wake:
    // time-critical, so a busy CPU does not leave the device without data.)
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL};
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) };
    }
    let mut failures = 0u32;
    loop {
        let r = unsafe { run_device() };
        MIXER.lock().playing = false;
        CV.notify_all();
        if let Err(e) = r {
            if failures == 0 {
                crate::warn!("audio: host output unavailable or lost ({e}); audio is paced in real time without sound until a device works");
            }
            failures += 1;
        }
        // (A change of channels opens the device again at once.)
        if !REOPEN.swap(false, std::sync::atomic::Ordering::Relaxed) {
            std::thread::sleep(std::time::Duration::from_secs(2));
        }
    }
}

/// 7.1 in Windows' layout: WAVEFORMATEXTENSIBLE, float, channel mask
/// FL FR FC LFE BL BR SL SR.
#[repr(C, packed(1))]
struct WaveFormatExtensible {
    format: windows::Win32::Media::Audio::WAVEFORMATEX,
    valid_bits: u16,
    channel_mask: u32,
    sub_format: windows::core::GUID,
}

/// KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.
const SUBTYPE_FLOAT: windows::core::GUID = windows::core::GUID::from_u128(0x00000003_0000_0010_8000_00aa00389b71);

unsafe fn run_device() -> windows::core::Result<()> {
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Media::Audio::*;
    use windows::Win32::System::Com::*;
    use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
    let enumerator: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
    let device = enumerator.GetDefaultAudioEndpoint(eRender, eConsole)?;
    let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
    // The layout: 7.1 when the setting asks, or (auto) when the device mixes
    // six channels or more; Windows fits 7.1 to the device's own channels.
    let device_ch = {
        let p = client.GetMixFormat()?;
        let n = (*p).nChannels;
        CoTaskMemFree(Some(p as *const _));
        n
    };
    use sotc_config::settings::AudioChannels;
    let ch: u16 = match channels_setting() {
        AudioChannels::Stereo => 2,
        AudioChannels::Surround => 8,
        AudioChannels::Auto => {
            if device_ch >= 6 {
                8
            } else {
                2
            }
        }
    };
    let wf = WaveFormatExtensible {
        format: WAVEFORMATEX {
            wFormatTag: if ch == 2 { 3 } else { 0xFFFE }, // WAVE_FORMAT_IEEE_FLOAT / EXTENSIBLE
            nChannels: ch,
            nSamplesPerSec: RATE,
            nAvgBytesPerSec: RATE * 4 * ch as u32,
            nBlockAlign: 4 * ch,
            wBitsPerSample: 32,
            cbSize: if ch == 2 { 0 } else { 22 },
        },
        valid_bits: 32,
        channel_mask: 0x63F,
        sub_format: SUBTYPE_FLOAT,
    };
    // 30 ms shared-mode buffer; rate/format conversion by the audio engine.
    client.Initialize(
        AUDCLNT_SHAREMODE_SHARED,
        AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
        300_000,
        0,
        &wf as *const WaveFormatExtensible as *const WAVEFORMATEX,
        None,
    )?;
    let event = CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
    client.SetEventHandle(HANDLE(event as _))?;
    let render: IAudioRenderClient = client.GetService()?;
    let total = client.GetBufferSize()?;
    client.Start()?;
    crate::info!(
        "audio: WASAPI shared-mode output, 48 kHz float {} (the device mixes {device_ch} channels; audio_channels {}), buffer {total} frames, volume {}%",
        if ch == 8 { "7.1" } else { "stereo" },
        channels_setting().key(),
        crate::config::settings().volume
    );
    {
        // (Queued frames are in the old layout: dropped.)
        let mut m = MIXER.lock();
        if m.out_ch != ch as usize {
            for p in m.ports.iter_mut().flatten() {
                p.fifo.clear();
            }
            m.out_ch = ch as usize;
        }
        m.playing = true;
    }
    CV.notify_all();
    let ch = ch as usize;
    let mut buf = vec![0f32; total as usize * ch];
    loop {
        WaitForSingleObject(event, 100);
        if REOPEN.load(std::sync::atomic::Ordering::Relaxed) {
            let _ = client.Stop();
            return Ok(());
        }
        let padding = client.GetCurrentPadding()?;
        let n = total.saturating_sub(padding);
        if n == 0 {
            continue;
        }
        let out = &mut buf[..n as usize * ch];
        mix(out);
        let p = render.GetBuffer(n)? as *mut f32;
        std::ptr::copy_nonoverlapping(out.as_ptr(), p, out.len());
        render.ReleaseBuffer(n, 0)?;
    }
}
