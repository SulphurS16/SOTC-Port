//! Windows' own way to a sound device (WASAPI, shared with other programs), with no library between: from another port (`crates/runtime/src/audio.rs` there, 2026-12-31).
//!
//! Until then this went through SDL here too. A player's onboard sound (a Realtek USB codec, which drops out now and then) was gone for a moment three times, SDL never came back from closing it, and
//! the game waited for a device that took nothing any more. Now:
//! - One thread plays. A device that is gone ends it with an error within a moment, and nothing of the game's waits for that (`audio::output`).
//! - Another looks once a second at what there is (asking takes a while at times). The device is opened again only when the one to play on is another one now: gone, back, or the system's own choice
//!   changed. Others may come and go.
//! - A thread that doesn't come back from letting a device go is left alone, and another one plays (`audio::device_thread`).

use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};
use windows::Win32::Devices::FunctionDiscovery::PKEY_Device_FriendlyName;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Media::Audio::*;
use windows::Win32::System::Com::*;
use windows::core::{Interface, PCWSTR};
use windows_sys::Win32::Foundation::CloseHandle;
use windows_sys::Win32::System::Threading::{AvSetMmThreadCharacteristicsW, CreateEventW, GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL, WaitForSingleObject};

/// The devices that can play, by name and by Windows' own word for each, and which one it would choose.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct There {
    pub all: Vec<(String, String)>,
    pub standard: String,
}

fn id_of(d: &IMMDevice) -> String {
    // SAFETY: a string of the system's, freed.
    unsafe {
        let Ok(p) = d.GetId() else { return String::new() };
        let s = p.to_string().unwrap_or_default();
        CoTaskMemFree(Some(p.0 as *const _));
        s
    }
}

fn enumerator() -> windows::core::Result<IMMDeviceEnumerator> {
    // SAFETY: COM on this thread (it may be there already), then a plain object.
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
    }
}

/// What there is now.
pub fn look() -> windows::core::Result<There> {
    let e = enumerator()?;
    let mut t = There::default();
    // SAFETY: plain questions.
    unsafe {
        let list = e.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE)?;
        for i in 0..list.GetCount()? {
            // (One that goes this very moment is left out.)
            let Ok(d) = list.Item(i) else { continue };
            let name = d.OpenPropertyStore(STGM_READ).and_then(|s| s.GetValue(&PKEY_Device_FriendlyName)).map(|v| v.to_string()).unwrap_or_default();
            if !name.is_empty() {
                t.all.push((name, id_of(&d)));
            }
        }
        t.standard = e.GetDefaultAudioEndpoint(eRender, eConsole).map(|d| id_of(&d)).unwrap_or_default();
    }
    Ok(t)
}

/// The device that plays: Windows' word for it, whether it is the one that was asked for, or the system's own choice.
#[derive(Clone)]
struct Plays {
    id: String,
    asked: bool,
    own: bool,
}
static PLAYS: Mutex<Option<Plays>> = Mutex::new(None);
impl Plays {
    /// Whether it still is the one to play on. (One that only stands in for another never is.)
    fn still(&self, e: &IMMDeviceEnumerator) -> bool {
        // SAFETY: plain questions.
        unsafe {
            if self.own {
                return e.GetDefaultAudioEndpoint(eRender, eConsole).is_ok_and(|d| id_of(&d) == self.id);
            }
            let wide: Vec<u16> = self.id.encode_utf16().chain([0]).collect();
            self.asked && e.GetDevice(PCWSTR(wide.as_ptr())).and_then(|d| d.GetState()).is_ok_and(|s| s == DEVICE_STATE_ACTIVE)
        }
    }
}

impl There {
    /// The device to play on: the one of that name (or with it in its name), else the system's choice; and whether it is the one that was asked for.
    pub fn choose(&self, want: Option<&str>) -> (String, bool) {
        let want = want.map(str::to_lowercase);
        let named = want.as_ref().and_then(|w| self.all.iter().find(|d| d.0.to_lowercase() == *w).or_else(|| self.all.iter().find(|d| d.0.to_lowercase().contains(w))));
        match named {
            Some(d) => (d.1.clone(), true),
            None => (self.standard.clone(), want.is_none()),
        }
    }
    fn name(&self, id: &str) -> String {
        self.all.iter().find(|d| d.1 == id).map(|d| d.0.clone()).unwrap_or_default()
    }
}

/// What the thread that looks saw last.
static SEEN: Mutex<Option<Arc<There>>> = Mutex::new(None);
fn watch() {
    static ON: AtomicBool = AtomicBool::new(false);
    if ON.swap(true, Relaxed) {
        return;
    }
    let looks = || {
        crate::cores::away();
        let e = enumerator().ok();
        loop {
            std::thread::sleep(Duration::from_secs(1));
            // (All of them are looked at only when what plays isn't it any more: that takes 5 ms with ten devices.)
            let plays = PLAYS.lock().clone();
            if plays.zip(e.as_ref()).is_some_and(|(p, e)| p.still(e)) {
                // (What was seen while it flickered no longer counts.)
                *SEEN.lock() = None;
                continue;
            }
            if let Ok(t) = look() {
                *SEEN.lock() = Some(Arc::new(t));
            }
        }
    };
    if std::thread::Builder::new().name("sound devices".into()).spawn(looks).is_err() {
        ON.store(false, Relaxed);
    }
}

/// A device that plays.
pub struct Opened {
    pub name: String,
    /// It is the one that was asked for.
    pub asked: bool,
    pub channels: usize,
    /// What it has itself: channels, samples a second, how many it takes at once.
    pub device: (usize, u32, u32),
}

/// As many channels as are heard: those of the device, but no more than there are speakers.
fn automatic(has: usize, speakers: u32) -> usize {
    let (back, side) = (speakers & 0x30 != 0, speakers & 0x600 != 0);
    match has {
        8.. if speakers == 0 || back && side => 8,
        6.. if speakers == 0 || back || side => 6,
        _ => 2,
    }
}

/// `SOTC_SOUND_LOSES=<seconds>[,stuck]`, a test: a device that is gone after so long, or (`stuck`) takes nothing any more for five seconds.
fn loses() -> Option<(Duration, bool)> {
    let v = std::env::var("SOTC_SOUND_LOSES").ok()?;
    let (s, how) = v.split_once(',').unwrap_or((&v, ""));
    Some((Duration::from_secs_f32(s.trim().parse().ok()?), how.trim() == "stuck"))
}

struct Event(windows_sys::Win32::Foundation::HANDLE);
impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: ours.
        unsafe { CloseHandle(self.0) };
    }
}

/// Plays what `mix` fills in (samples, channels) on the device `want` names (None: the system's own choice), in `channels` channels (None: as many as it has) and `rate` samples a second, until `other`
/// says that something else is wanted, or the device to play on is another one now: Ok. Err: it can't, or it is gone. `opened` is told when it plays, `leaves` before the device is let go.
pub fn play(want: Option<&str>, channels: Option<usize>, rate: u32, mix: Mix, opened: &mut dyn FnMut(&Opened), other: &mut dyn FnMut() -> bool, leaves: &mut dyn FnMut()) -> Result<(), String> {
    // SAFETY: this thread's own objects, used here only.
    unsafe { run(want, channels, rate, mix, opened, other, leaves) }.map_err(|e| e.to_string())
}
type Mix<'a> = &'a mut dyn FnMut(&mut [f32], usize);

/// Tells when it goes: made after what it is told of, so before that.
struct Leaves<'a>(&'a mut dyn FnMut());
impl Drop for Leaves<'_> {
    fn drop(&mut self) {
        (self.0)();
    }
}

unsafe fn run(want: Option<&str>, channels: Option<usize>, rate: u32, mix: Mix, opened: &mut dyn FnMut(&Opened), other: &mut dyn FnMut() -> bool, leaves: &mut dyn FnMut()) -> windows::core::Result<()> {
    let there = look()?;
    let (id, asked) = there.choose(want);
    *SEEN.lock() = None;
    *PLAYS.lock() = Some(Plays { id: id.clone(), asked, own: want.is_none() });
    watch();
    // SAFETY: as COM has it: pointers to what lives here, objects that count themselves.
    unsafe {
        let wide: Vec<u16> = id.encode_utf16().chain([0]).collect();
        let e = enumerator()?;
        let device = if id.is_empty() { e.GetDefaultAudioEndpoint(eRender, eConsole)? } else { e.GetDevice(PCWSTR(wide.as_ptr()))? };
        let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
        // (For Windows' own sorting of programs: a game.)
        if let Ok(c) = client.cast::<IAudioClient2>() {
            let p = AudioClientProperties { cbSize: size_of::<AudioClientProperties>() as u32, eCategory: AudioCategory_GameMedia, ..Default::default() };
            let _ = c.SetClientProperties(&p);
        }
        let own = client.GetMixFormat()?;
        let (has, its_rate) = ((*own).nChannels as usize, (*own).nSamplesPerSec);
        CoTaskMemFree(Some(own as *const _));
        // (The speakers that are there by Windows' own set-up, a bit for each; 0: nobody told it. A screen or a receiver can take eight channels where only two speakers stand, and what comes from the
        // middle and the sides was never heard there.)
        let there_are = device.OpenPropertyStore(STGM_READ).and_then(|s| s.GetValue(&PKEY_AudioEndpoint_PhysicalSpeakers)).ok().and_then(|v| u32::try_from(&v).ok()).unwrap_or(0);
        let n = channels.unwrap_or_else(|| automatic(has, there_are));
        // Front left and right; with the centre, the deep one and the sides; with the back as well.
        let mask = match n {
            8 => 0x63F,
            6 => 0x60F,
            _ => 0x3,
        };
        let format = WAVEFORMATEXTENSIBLE {
            Format: WAVEFORMATEX { wFormatTag: 0xFFFE, nChannels: n as u16, nSamplesPerSec: rate, nAvgBytesPerSec: rate * 4 * n as u32, nBlockAlign: 4 * n as u16, wBitsPerSample: 32, cbSize: 22 },
            Samples: WAVEFORMATEXTENSIBLE_0 { wValidBitsPerSample: 32 },
            dwChannelMask: mask,
            // (Numbers with a point, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.)
            SubFormat: windows::core::GUID::from_u128(0x00000003_0000_0010_8000_00aa00389b71),
        };
        // (Room for 40 ms; how much of it is used is decided below. Another rate or number of channels is Windows' to turn into the device's.)
        client.Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY, 400_000, 0, &format.Format, None)?;
        let event = Event(CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()));
        client.SetEventHandle(HANDLE(event.0 as _))?;
        let render: IAudioRenderClient = client.GetService()?;
        let total = client.GetBufferSize()?;
        let mut period = 0;
        client.GetDevicePeriod(Some(&mut period), None)?;
        // (In samples: what the device takes at a time, 10 ms as a rule.)
        let period = ((period.max(0) as u64 * rate as u64 / 10_000_000) as u32).clamp(rate / 1000, total / 2);
        // It waits on the device's event and mixes a piece each time: before everything else, or a busy processor leaves the device without data.
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
        let mut index = 0;
        AvSetMmThreadCharacteristicsW(windows_sys::w!("Pro Audio"), &mut index);
        client.Start()?;
        opened(&Opened { name: there.name(&id), asked, channels: n, device: (has, its_rate, period) });
        let _leaves = Leaves(leaves);
        // Two pieces are kept ready, so that a sound is heard soon; more on a PC that was late with them.
        let mut ready = (2 * period).min(total);
        let mut buf = vec![0f32; total as usize * n];
        let (begun, loses) = (Instant::now(), loses());
        let mut elsewhere = 0u32;
        let mut looked = Instant::now();
        let mut taken = Instant::now();
        loop {
            WaitForSingleObject(event.0, 100);
            if other() {
                let _ = client.Stop();
                return Ok(());
            }
            // (Seen twice, so that a device that flickers settles first.)
            if looked.elapsed() >= Duration::from_secs(1) {
                looked = Instant::now();
                let seen = SEEN.lock().clone();
                let now = seen.map(|s| s.choose(want).0).filter(|s| !s.is_empty());
                elsewhere = if now.is_some_and(|now| now != id) { elsewhere + 1 } else { 0 };
                if elsewhere >= 2 {
                    crate::info!("audio: the device to play on is another one now");
                    let _ = client.Stop();
                    return Ok(());
                }
            }
            match loses {
                Some((after, true)) if begun.elapsed() > after && begun.elapsed() < after + Duration::from_secs(5) => continue,
                Some((after, false)) if begun.elapsed() > after => return Err(AUDCLNT_E_DEVICE_INVALIDATED.into()),
                _ => {}
            }
            let waiting = client.GetCurrentPadding()?;
            if waiting == 0 && begun.elapsed() > Duration::from_secs(1) && ready < total {
                ready = (ready + period / 2).min(total);
            }
            let k = ready.saturating_sub(waiting);
            if k == 0 {
                // (One that takes nothing any more and doesn't say why.)
                if taken.elapsed() > Duration::from_secs(4) {
                    return Err(windows::core::Error::new(AUDCLNT_E_DEVICE_INVALIDATED, "it takes nothing any more"));
                }
                continue;
            }
            taken = Instant::now();
            let out = &mut buf[..k as usize * n];
            mix(out, n);
            let p = render.GetBuffer(k)? as *mut f32;
            std::ptr::copy_nonoverlapping(out.as_ptr(), p, out.len());
            render.ReleaseBuffer(k, 0)?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How long a look takes (`cargo test -p sotc -- --ignored --nocapture a_look`).
    #[test]
    #[ignore]
    fn a_look_at_the_devices() {
        let n = look().unwrap().all.len();
        let t = Instant::now();
        for _ in 0..50 {
            look().unwrap();
        }
        println!("{n} devices, {:.2} ms a look", t.elapsed().as_secs_f64() * 1e3 / 50.0);
        let (e, l) = (enumerator().unwrap(), look().unwrap());
        for own in [true, false] {
            let (p, t) = (Plays { id: l.standard.clone(), asked: true, own }, Instant::now());
            for _ in 0..50 {
                assert!(p.still(&e));
            }
            println!("{:.2} ms whether it is still that one", t.elapsed().as_secs_f64() * 1e3 / 50.0);
        }
    }

    #[test]
    fn no_more_channels_than_speakers() {
        // (Nothing known: as many as the device has.)
        assert_eq!([1, 2, 6, 8].map(|n| automatic(n, 0)), [2, 2, 6, 8]);
        // All of 7.1; 5.1 with its pair at the sides or at the back; two speakers behind a device that takes eight.
        assert_eq!([0x63F, 0x60F, 0x3F, 0x3].map(|s| automatic(8, s)), [8, 6, 6, 2]);
        assert_eq!(automatic(2, 0x63F), 2);
    }

    #[test]
    fn the_device_asked_for_or_the_systems_own() {
        let d = |n: &str, i: &str| (n.to_string(), i.to_string());
        let mut t = There { all: vec![d("Speakers (Realtek USB2.0 Audio)", "a"), d("Headphones (Realtek USB2.0 Audio)", "b"), d("VG27B (NVIDIA High Definition Audio)", "c")], standard: "c".into() };
        assert_eq!(t.choose(None), ("c".into(), true));
        assert_eq!(t.choose(Some("headphones (realtek usb2.0 audio)")), ("b".into(), true));
        assert_eq!(t.choose(Some("VG27B")), ("c".into(), true));
        // Another one goes or comes: nothing changes for this one.
        t.all.remove(0);
        assert_eq!(t.choose(Some("Headphones (Realtek USB2.0 Audio)")), ("b".into(), true));
        // It goes itself: the system's own until it is back.
        t.all.remove(0);
        assert_eq!(t.choose(Some("Headphones (Realtek USB2.0 Audio)")), ("c".into(), false));
        assert_eq!(t.name("c"), "VG27B (NVIDIA High Definition Audio)");
    }
}
