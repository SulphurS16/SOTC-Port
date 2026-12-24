//! The PC settings menu inside the title's own Settings (docs/PC-SETTINGS.md): the
//! title's UI scene and string tables, rewritten on the player's machine from the
//! player's files when the title opens its archives (`hle::kernel::vpak`), and the
//! title's Settings machinery extended to the port's options (`hooks`).
//! `SOTC_PCMENU=0` leaves the title's files and code as they are.
//!
//! The rows are the port's settings (settings.txt): a row's values are the
//! setting's values, each with its text in the title's string tables (keys of the
//! menu's own, added to every language's table: English text, no translations
//! yet; the title's own On/Off where they fit). A change is saved at once and
//! applied where the port can (the game's effects through its console, the
//! display mode through the window); the rest at the next start, as the row's
//! tooltip says.

pub mod hooks;
pub mod oodle;
pub mod pointer;
pub mod saves;
pub mod scene;

use crate::hle::kernel::vpak;
use parking_lot::Mutex;
use sotc_config::settings::{AntiAliasing, Aspect, CAMERA_DISTANCE, EDGE_MAX, Upscaling, FOV_MAX, FOV_MIN};
use std::sync::OnceLock;

/// The title's UI string tables (`text/common/_cmn/ui.<lang>.ctxt`, pakN).
pub const LANGUAGES: [&str; 23] = [
    "ar", "da", "de", "en-gb", "en", "es-419", "es", "fi", "fr", "it", "ja", "ko", "nl", "no", "pl", "pt-br", "pt", "ru", "sv", "th", "tr", "zh-mo",
    "zh",
];

const OPTIONS_SCENE: &str = "scripts/shadow/ui/_cmn/options.cgpr";
const MAIN_SCENE: &str = "scripts/shadow/ui/_cmn/mainmenu.cgpr";
/// What is shown before the first game: language, the first settings, brightness.
const BOOT_SCENE: &str = "scripts/shadow/ui/_cmn/uiboot.cgpr";
/// The PS4 Pro's choice between 60 pictures a second and a finer picture ("Graphics Mode"): here the resolution and the frame rate have rows of their own, and it does nothing.
const PRO_ROW: &str = "PS4ProMode";
/// The main menu's last entry, which ends the program: the words are the pause menu's own ("Quit Game", in every language).
const QUIT: &str = "quit_game";
const QUIT_LABEL: &str = "UI_RETURN_TO_TITLE_MENU";

/// When a row's change takes effect.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    /// At once.
    Now,
    /// At the next start (the tooltip says so).
    Restart,
}

pub enum Kind {
    /// Left/right through values: (the setting's value, its text's key).
    Choice(Vec<(String, String)>),
    /// Opens a page (index into `Menu::pages`).
    Page(usize),
    /// A button doing something (`saves::action`).
    Action,
}

/// Where a row's value lives.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Store {
    Settings,
    /// input.txt (the mouse's settings).
    Input,
    /// A control's binding (index into `bindings::CONTROLS`): value 0 shows its
    /// key, value 1 waits for a new one (`capture_input`).
    Binding(usize),
    /// The same of a controller's buttons (`capture_pad`).
    PadBinding(usize),
    /// A trophy's state (read-only: 0 locked, 1 unlocked; `achievements`).
    Trophy(u32),
}

pub struct Row {
    /// The settings.txt or input.txt key (rows that open a page: the page's
    /// name; binding rows: the control's name).
    pub id: String,
    pub label: String,
    pub tooltip: Option<String>,
    pub kind: Kind,
    pub effect: Effect,
    pub store: Store,
}

pub struct Page {
    /// The scene object's name, which the page opens by.
    pub name: String,
    pub title: String,
    pub rows: Vec<usize>,
}

pub struct Menu {
    pub rows: Vec<Row>,
    pub pages: Vec<Page>,
    /// The menu's strings (key, English text).
    pub strings: Vec<(String, String)>,
    values: Mutex<Vec<u32>>,
    /// Each input's text key, by its input.txt name.
    input_keys: std::collections::HashMap<String, String>,
    /// Hidden trophies' rows: (trophy, label key, tooltip key); each key's
    /// shown text under the same key + `_SHOWN`.
    hidden: Vec<(u32, String, String)>,
}

/// String keys the title's text lookup answers with another key's text
/// (`hooks`: its entry compares the key hash with each pair's first and
/// takes the second): a hidden trophy's label and tooltip, the hidden
/// text's key while hidden, its shown text's once unlocked or with
/// `hidden_trophies = show`. [count, (from, to)...]; the count is set once,
/// after the pairs.
pub static REDIRECTS: [std::sync::atomic::AtomicU32; 1 + 2 * MAX_REDIRECTS] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 + 2 * MAX_REDIRECTS];
pub const MAX_REDIRECTS: usize = 128;

/// `hidden_trophies` as the menu last set it.
static SHOW_HIDDEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The hidden rows' texts for the trophies unlocked now and the setting:
/// after an unlock, a change of the setting, and once at the start.
pub fn trophies_changed() {
    use std::sync::atomic::Ordering;
    let Some(m) = menu() else { return };
    let unlocked = crate::hle::libs::online::trophies_unlocked();
    let show = SHOW_HIDDEN.load(Ordering::Relaxed);
    let mut n = 0;
    for (id, label, tip) in &m.hidden {
        let open = show || unlocked.contains(&(*id as i32));
        for key in [label, tip] {
            if n >= MAX_REDIRECTS {
                break;
            }
            let from = bpdata::ctxt::fnv1a(key);
            let to = if open { bpdata::ctxt::fnv1a(&format!("{key}_SHOWN")) } else { from };
            REDIRECTS[1 + 2 * n].store(from, Ordering::Relaxed);
            REDIRECTS[2 + 2 * n].store(to, Ordering::Release);
            n += 1;
        }
    }
    REDIRECTS[0].store(n as u32, Ordering::Release);
}

static MENU: OnceLock<Menu> = OnceLock::new();

fn menu() -> Option<&'static Menu> {
    MENU.get()
}

/// The Settings list's entry opens the first page.
const ENTRY_LABEL: &str = "PC_O_ENTRY";

struct Builder {
    rows: Vec<Row>,
    strings: Vec<(String, String)>,
    current: sotc_config::kv::KvFile,
    store: Store,
}

impl Builder {
    fn text(&mut self, key: String, text: &str) -> String {
        if !self.strings.iter().any(|s| s.0 == key) {
            self.strings.push((key.clone(), text.to_string()));
        }
        key
    }

    /// A row of `values` (settings value, English text; "ON"/"OFF" take the
    /// title's own On/Off).
    fn choice(&mut self, id: &str, label: &str, tooltip: Option<&str>, values: &[(String, String)], effect: Effect) -> usize {
        let label = self.text(format!("PC_O_{}", id.to_ascii_uppercase()), label);
        let tip = match (tooltip, effect) {
            (Some(t), Effect::Restart) => Some(format!("{t} Takes effect the next time the game starts.")),
            (Some(t), Effect::Now) => Some(t.to_string()),
            (None, Effect::Restart) => Some("Takes effect the next time the game starts.".to_string()),
            (None, Effect::Now) => None,
        };
        let tooltip = tip.map(|t| self.text(format!("PC_T_{}", id.to_ascii_uppercase()), &t));
        let vals = values
            .iter()
            .enumerate()
            .map(|(i, (v, t))| {
                let key = match t.as_str() {
                    "ON" => "UI_TOGGLE_ON".to_string(),
                    "OFF" => "UI_TOGGLE_OFF".to_string(),
                    _ => self.text(format!("PC_V_{}_{i}", id.to_ascii_uppercase()), t),
                };
                (v.clone(), key)
            })
            .collect();
        self.rows.push(Row { id: id.into(), label, tooltip, kind: Kind::Choice(vals), effect, store: self.store });
        self.rows.len() - 1
    }

    /// A row opening a page.
    fn page_row(&mut self, page: usize, name: &str, label: &str, tooltip: &str) -> usize {
        let label = self.text(format!("PC_O_{}", name.to_ascii_uppercase()), label);
        let tooltip = Some(self.text(format!("PC_T_{}", name.to_ascii_uppercase()), tooltip));
        self.rows.push(Row { id: name.into(), label, tooltip, kind: Kind::Page(page), effect: Effect::Now, store: Store::Settings });
        self.rows.len() - 1
    }

    /// A button row (`Kind::Action`, its id the action's).
    fn action(&mut self, id: &str, label: &str, tooltip: &str) -> usize {
        let label = self.text(format!("PC_O_{}", id.to_ascii_uppercase()), label);
        let tooltip = Some(self.text(format!("PC_T_{}", id.to_ascii_uppercase()), tooltip));
        self.rows.push(Row { id: id.into(), label, tooltip, kind: Kind::Action, effect: Effect::Now, store: Store::Settings });
        self.rows.len() - 1
    }

    /// A control's row for a controller's button.
    fn pad_binding(&mut self, ci: usize) -> usize {
        let c = &sotc_config::bindings::CONTROLS[ci];
        let label = self.text(format!("PC_O_BIND_{}", c.name.to_ascii_uppercase()), c.label);
        let vals = vec![(String::new(), String::new()), ("capture".to_string(), "PC_V_PADCAPTURE".to_string())];
        self.rows.push(Row { id: format!("pad.{}", c.name), label, tooltip: Some("PC_T_PADBIND".to_string()), kind: Kind::Choice(vals), effect: Effect::Now, store: Store::PadBinding(ci) });
        self.rows.len() - 1
    }

    /// A control's binding row.
    fn binding(&mut self, ci: usize) -> usize {
        let c = &sotc_config::bindings::CONTROLS[ci];
        let label = self.text(format!("PC_O_BIND_{}", c.name.to_ascii_uppercase()), c.label);
        let tooltip = Some("PC_T_BIND".to_string());
        let vals = vec![(String::new(), String::new()), ("capture".to_string(), "PC_V_CAPTURE".to_string())];
        self.rows.push(Row { id: c.name.into(), label, tooltip, kind: Kind::Choice(vals), effect: Effect::Now, store: Store::Binding(ci) });
        self.rows.len() - 1
    }
}

fn vals(list: &[(&str, &str)]) -> Vec<(String, String)> {
    list.iter().map(|(v, t)| (v.to_string(), t.to_string())).collect()
}

const ON_OFF: &[(&str, &str)] = &[("off", "OFF"), ("on", "ON")];

/// The row that sets several others (`sotc_config::presets`), and what it says when they are at none of its steps.
const PRESET: &str = "preset";
const CUSTOM: &str = "custom";

/// Display modes of the primary monitor (WIDTHxHEIGHT, largest first) and
/// their refresh rates.
fn display_modes() -> (Vec<(u32, u32)>, Vec<u32>) {
    use windows_sys::Win32::Graphics::Gdi::{DEVMODEW, EnumDisplaySettingsW};
    let mut sizes = Vec::new();
    let mut rates = Vec::new();
    unsafe {
        let mut dm: DEVMODEW = std::mem::zeroed();
        dm.dmSize = std::mem::size_of::<DEVMODEW>() as u16;
        let mut i = 0;
        while EnumDisplaySettingsW(std::ptr::null(), i, &mut dm) != 0 {
            i += 1;
            if dm.dmBitsPerPel != 32 || dm.dmPelsWidth < 1024 || dm.dmPelsHeight < 600 {
                continue;
            }
            let s = (dm.dmPelsWidth, dm.dmPelsHeight);
            if !sizes.contains(&s) {
                sizes.push(s);
            }
            if dm.dmDisplayFrequency >= 50 && !rates.contains(&dm.dmDisplayFrequency) {
                rates.push(dm.dmDisplayFrequency);
            }
        }
    }
    sizes.sort_by(|a, b| (b.0 * b.1).cmp(&(a.0 * a.1)).then(b.0.cmp(&a.0)));
    rates.sort_unstable_by(|a, b| b.cmp(a));
    (sizes, rates)
}

/// The value list with the current setting in it (a value the file holds that
/// the list lacks is added, as written).
fn with_current(mut v: Vec<(String, String)>, current: Option<&str>) -> Vec<(String, String)> {
    if let Some(c) = current {
        if !v.iter().any(|(x, _)| x.eq_ignore_ascii_case(c)) {
            v.push((c.to_string(), c.to_string()));
        }
    }
    v
}

fn build() -> Menu {
    let s = crate::config::settings();
    let mut current = sotc_config::kv::KvFile::parse("");
    s.store(&mut current);
    let mut b = Builder { rows: Vec::new(), strings: Vec::new(), current, store: Store::Settings };
    b.text(ENTRY_LABEL.into(), "PC");
    let (sizes, rates) = display_modes();
    let cur = |b: &Builder, k: &str| b.current.get(k).map(str::to_string);

    let mut pc = Vec::new();
    pc.push(b.choice(
        "display_mode",
        "Display Mode",
        Some("Windowed, borderless (the whole screen, no mode change) or exclusive full screen. Alt+Enter switches too."),
        &vals(&[("windowed", "Windowed"), ("borderless", "Borderless"), ("fullscreen", "Full Screen")]),
        Effect::Now,
    ));
    let there = crate::gpu::vk::window::monitors();
    if there.len() > 1 {
        let mut v = vals(&[("primary", "Main")]);
        v.extend(there);
        let v = with_current(v, cur(&b, "monitor").as_deref());
        pc.push(b.choice("monitor", "Monitor", Some("The monitor the game is shown on. Main: the one Windows calls that."), &v, Effect::Now));
    }
    let mut res = vals(&[("desktop", "Desktop")]);
    res.extend(sizes.iter().map(|(w, h)| (format!("{w}x{h}"), format!("{w} x {h}"))));
    let res = with_current(res, cur(&b, "resolution").as_deref());
    pc.push(b.choice("resolution", "Full Screen Resolution", Some("The screen's mode in exclusive full screen."), &res, Effect::Now));
    let mut hz = vals(&[("desktop", "Desktop")]);
    hz.extend(rates.iter().map(|r| (r.to_string(), format!("{r} Hz"))));
    let hz = with_current(hz, cur(&b, "refresh_rate").as_deref());
    pc.push(b.choice("refresh_rate", "Refresh Rate", Some("The screen's refresh rate in exclusive full screen."), &hz, Effect::Now));
    let mut rr = vals(&[("display", "Display")]);
    for (w, h) in [(1280, 720), (1600, 900), (1920, 1080), (2560, 1440), (3200, 1800), (3840, 2160)] {
        rr.push((format!("{w}x{h}"), format!("{w} x {h}")));
    }
    let rr = with_current(rr, cur(&b, "render_resolution").as_deref());
    pc.push(b.choice(
        "render_resolution",
        "Render Resolution",
        Some("The resolution of the game's picture. Display: the screen's or the window's own. With Upscaling the game renders below it and the anti-aliasing choice brings the picture up to it."),
        &rr,
        Effect::Restart,
    ));
    let most = sotc_config::settings::render_scale_max(crate::gpu::vk::window::display_height());
    if most > 100 {
        let v: Vec<(String, String)> = (100..=200).step_by(25).filter(|n| *n <= most.next_multiple_of(25)).map(|n| (n.to_string(), format!("{n}%"))).collect();
        let v = with_current(v, cur(&b, "render_scale").as_deref());
        pc.push(b.choice(
            "render_scale",
            "Render Scale",
            Some("With Render Resolution on Display: the picture is drawn larger than the screen and brought down to it, for the smoothest edges. For strong graphics cards. (Smaller than the screen: Upscaling.)"),
            &v,
            Effect::Restart,
        ));
    }
    let aspects: Vec<(String, String)> =
        Aspect::ALL.iter().map(|a| (a.key().to_string(), if *a == Aspect::Display { "Display".to_string() } else { a.key().to_string() })).collect();
    pc.push(b.choice(
        "aspect_ratio",
        "Aspect Ratio",
        Some("The picture's shape: the display's own, or a fixed one (16:10 and the ultrawide 21:9 and 32:9)."),
        &aspects,
        Effect::Restart,
    ));
    if crate::native::on() {
        // (The native renderer: the game runs unlocked and keeps its speed at any rate; the port holds the limit.)
        let lim = vals(&[
            ("display", "Display"),
            ("none", "None"),
            ("30", "30"),
            ("60", "60"),
            ("90", "90"),
            ("120", "120"),
            ("144", "144"),
            ("165", "165"),
            ("240", "240"),
        ]);
        let lim = with_current(lim, cur(&b, "frame_limit").as_deref());
        pc.push(b.choice(
            "frame_limit",
            "Frame Rate Limit",
            Some("The most frames a second the game draws: the display's refresh rate, none, or a number (settings.txt takes any from 20 to 1000). The game keeps its speed at every rate."),
            &lim,
            Effect::Now,
        ));
        pc.push(b.choice(
            "in_between_frames",
            "In-Between Frames",
            Some("Between two frames of the game's the scene is drawn again for moments on the way from one to the next, as many as the display and the graphics card have room for. Smoother motion where the processor holds the frame rate back; the controls feel as before."),
            &vals(&[("off", "Off"), ("on", "On")]),
            Effect::Now,
        ));
        pc.push(b.choice(
            "perf_overlay",
            "Performance Overlay",
            Some("Frames a second, the 1 % low (the rate of the slowest frames), the frame time and the load of the processor and the graphics card, in the top left corner."),
            &vals(&[("off", "Off"), ("on", "On")]),
            Effect::Now,
        ));
    } else {
        pc.push(b.choice(
            "frame_cap",
            "Frame Rate",
            Some("The game's own frame-rate modes: 30, 60 (as on a PS4 Pro) or unlocked. The game keeps real-time speed in each."),
            &vals(&[("game", "30"), ("60", "60"), ("off", "Unlocked")]),
            Effect::Now,
        ));
    }
    pc.push(b.choice(
        "vsync",
        "V-Sync",
        Some("On: no tearing. Off: lowest latency, may tear. Fast: no tearing, no waiting, where the driver offers it."),
        &vals(&[("on", "On"), ("off", "Off"), ("fast", "Fast")]),
        Effect::Now,
    ));
    pc.push(b.choice(
        "low_latency",
        "Low Latency",
        Some("Each frame begins as late as the graphics card allows, so what you do is seen sooner. On works on every card. Reflex is NVIDIA's own way; Boost keeps the card's clock up for it."),
        // (Reflex only where the card has it.)
        &vals(if crate::native::latency::has_reflex() { &[("off", "Off"), ("on", "On"), ("reflex", "NVIDIA Reflex"), ("boost", "Reflex + Boost")] } else { &[("off", "Off"), ("on", "On")] }),
        Effect::Now,
    ));
    pc.push(b.choice(
        "audio_channels",
        "Audio Channels",
        Some("The game mixes 7.1 surround. Auto: as many channels as the sound device has."),
        &vals(&[("auto", "Auto"), ("stereo", "Stereo"), ("5.1", "5.1 Surround"), ("7.1", "7.1 Surround")]),
        Effect::Now,
    ));
    let mut devices = vec![("auto".to_string(), "The System's Choice".to_string())];
    if !crate::testrun::no_devices() {
        devices.extend(crate::audio::device_names().into_iter().map(|n| (n.clone(), n)));
    }
    let devices = with_current(devices, cur(&b, "audio_device").as_deref());
    pc.push(b.choice("audio_device", "Sound Device", Some("Where the game is heard. The system's choice is followed when it changes."), &devices, Effect::Now));
    let volumes: Vec<(String, String)> = (0..=20).map(|v| ((v * 5).to_string(), format!("{}%", v * 5))).collect();
    let volumes = with_current(volumes, cur(&b, "volume").as_deref());
    pc.push(b.choice("volume", "Master Volume", Some("On top of the game's own volumes."), &volumes, Effect::Now));
    pc.push(b.choice("mute_unfocused", "Mute in Background", Some("No sound while another window is in front."), &vals(ON_OFF), Effect::Now));
    pc.push(b.choice("pause_unfocused", "Pause in Background", Some("The whole game waits while another window is in front."), &vals(ON_OFF), Effect::Now));
    // (Only the upscalers this PC can run, as far as can be told before
    // their first use: `upscale::available`.)
    let mut missing = Vec::new();
    let aa: Vec<(String, String)> = AntiAliasing::ALL
        .iter()
        .filter(|a| match crate::gpu::upscale::available(crate::gpu::upscale::Method::from_setting(**a)) {
            Ok(()) => true,
            Err(why) => {
                missing.push(why);
                false
            }
        })
        .map(|a| {
            let t = match a {
                AntiAliasing::Game => "Game (TAA)",
                AntiAliasing::Fsr => "AMD FSR",
                AntiAliasing::Dlss => "NVIDIA DLSS",
                AntiAliasing::Xess => "Intel XeSS",
            };
            (a.key().to_string(), t.to_string())
        })
        .collect();
    for why in &missing {
        crate::info!("PC menu: anti-aliasing: {why}: not listed");
    }
    let aa = with_current(aa, cur(&b, "anti_aliasing").as_deref());
    pc.push(b.choice(
        "anti_aliasing",
        "Anti-Aliasing",
        Some(
            "The game's own temporal anti-aliasing, or NVIDIA DLSS, AMD FSR or Intel XeSS in its place (at Native upscaling: DLAA, FSR Native AA, XeSS Native AA). DLSS needs an NVIDIA RTX card and NVIDIA's nvngx_dlss.dll in the upscalers folder (not included; see the readme).",
        ),
        &aa,
        Effect::Now,
    ));
    let ups: Vec<(String, String)> = Upscaling::ALL
        .iter()
        .map(|u| (u.key().to_string(), if *u == Upscaling::Native { u.label().to_string() } else { format!("{} ({:.0}%)", u.label(), u.scale() * 100.0) }))
        .collect();
    pc.push(b.choice(
        "upscaling",
        "Upscaling",
        Some(
            "Renders below the output resolution (the percentage per side) and lets the anti-aliasing choice bring the picture up: faster, a little softer; menus and the HUD stay sharp. Native: no upscaling. With the game's TAA: its own smooth scaling.",
        ),
        &ups,
        Effect::Restart,
    ));
    let fov: Vec<(String, String)> = (FOV_MIN..=FOV_MAX).step_by(5).map(|f| (f.to_string(), format!("{f}%"))).collect();
    let fov = with_current(fov, cur(&b, "field_of_view").as_deref());
    pc.push(b.choice(
        "field_of_view",
        "Field of View",
        Some("The camera's field of view, in percent of the game's own (which changes with the camera: riding, climbing, cutscenes)."),
        &fov,
        Effect::Now,
    ));
    if crate::native::on() {
        let v: Vec<(String, String)> = CAMERA_DISTANCE.step_by(10).map(|n| (n.to_string(), format!("{n}%"))).collect();
        let v = with_current(v, cur(&b, "camera_distance").as_deref());
        pc.push(b.choice("camera_distance", "Camera Distance", Some("How far the camera stands off Wander and Agro, in percent of the game's own. Rocks and walls push it nearer as always."), &v, Effect::Now));
        let sizes = |b: &Builder, id: &str| {
            let v: Vec<(String, String)> = (60..=150).step_by(10).map(|n| (n.to_string(), format!("{n}%"))).collect();
            with_current(v, cur(b, id).as_deref())
        };
        let v = sizes(&b, "hud_size");
        pc.push(b.choice("hud_size", "HUD Size", Some("How large the display of strength, stamina and weapons and the hints are while playing."), &v, Effect::Now));
        let v = sizes(&b, "menu_size");
        pc.push(b.choice("menu_size", "Menu Size", Some("How large menus, the map and texts are."), &v, Effect::Now));
        let v: Vec<(String, String)> = (0..=EDGE_MAX).map(|n| (n.to_string(), format!("{n}%"))).collect();
        pc.push(b.choice("edge_distance", "Distance from the Edges", Some("How far the HUD and the menus stay from the picture's edges, for televisions that cut them off or to have them nearer to the middle."), &v, Effect::Now));
        let (w, h) = crate::gpu::vk::window::output_size();
        if w * 9 > h * 16 + h / 4 || w * 9 + h / 4 < h * 16 {
            pc.push(b.choice(
                "hud_width",
                "HUD Width",
                Some("On screens of another shape than 16:9: whether the HUD stands where the menus are, or at the sides of a wider picture."),
                &vals(&[("16:9", "16:9"), ("21:9", "21:9"), ("full", "Full")]),
                Effect::Now,
            ));
        }
        pc.push(b.choice(
            "cutscene_bars",
            "Cutscene Bars",
            Some("The black bars above and below cutscenes. Auto: as the game has them, but none on screens as wide as what they leave."),
            &vals(&[("auto", "Auto"), ("on", "ON"), ("off", "OFF")]),
            Effect::Now,
        ));
    }
    let sharp: Vec<(String, String)> = std::iter::once(("0".to_string(), "Off".to_string())).chain((10..=100).step_by(10).map(|v| (v.to_string(), format!("{v}%")))).collect();
    let sharp = with_current(sharp, cur(&b, "sharpening").as_deref());
    pc.push(b.choice(
        "sharpening",
        "Sharpening",
        Some("Sharpens the finished picture, most where it is soft (contrast-adaptive, as AMD's CAS)."),
        &sharp,
        Effect::Now,
    ));
    pc.push(b.choice(
        "hdr",
        "HDR",
        Some("Auto: HDR while Windows' HDR is on for the display. Then the game's own HDR can be chosen on its Display page (from the next start on, if Windows' was off)."),
        &vals(&[("auto", "Auto"), ("off", "Off")]),
        Effect::Now,
    ));
    let whites: Vec<(String, String)> = (100..=400).step_by(20).map(|n| (n.to_string(), format!("{n} nits"))).collect();
    let whites = with_current(whites, cur(&b, "hdr_white").as_deref());
    pc.push(b.choice(
        "hdr_white",
        "HDR White Level",
        Some("With HDR on the display but not in the game: how bright the game's white is. About your monitor's brightness for everyday windows (200 for most)."),
        &whites,
        Effect::Now,
    ));
    pc.push(b.choice(
        "texture_filtering",
        "Texture Filtering",
        Some("Anisotropic filtering: textures stay sharp at an angle. Game: as on the PS4."),
        &vals(&[("game", "Game"), ("2x", "2x"), ("4x", "4x"), ("8x", "8x"), ("16x", "16x")]),
        Effect::Now,
    ));
    if crate::native::on() {
        let v = vals(&[("auto", "Auto"), ("1024", "1 GB"), ("1536", "1.5 GB"), ("2048", "2 GB"), ("3072", "3 GB"), ("4096", "4 GB"), ("5120", "5 GB")]);
        let v = with_current(v, cur(&b, "texture_memory").as_deref());
        pc.push(b.choice(
            "texture_memory",
            "Texture Memory",
            Some("How much video memory the game's textures may take. With less, far ones are coarser and near ones come later. Auto: as much as the graphics card has left."),
            &v,
            Effect::Now,
        ));
    }
    if crate::native::on() {
        // (No setting of its own: what the rows it stands for come to.)
        let mut v = vals(&[(CUSTOM, "Custom")]);
        v.extend(vals(&sotc_config::presets::NAMES));
        let now = sotc_config::presets::at(|k| b.current.get(k).map(str::to_string)).map_or(CUSTOM, |k| sotc_config::presets::NAMES[k].0);
        b.current.set(PRESET, now);
        pc.push(b.choice(PRESET, "Graphics Preset", Some("Sets Level of Detail, Shadow Distance, Shadow Sharpness, Foliage Distance and Texture Filtering together. Custom: each as you chose it."), &v, Effect::Now));
    }
    let levels = vals(&[("low", "Low"), ("ps4", "PS4"), ("high", "High"), ("ultra", "Ultra")]);
    pc.push(b.choice(
        "detail",
        "Level of Detail",
        Some("How far the finer models and textures reach. PS4: as on the PS4; High and Ultra reach further (more GPU time), Low less."),
        &levels,
        Effect::Now,
    ));
    pc.push(b.choice(
        "shadows",
        "Shadow Distance",
        Some("How far the sun's shadows reach. PS4: as on the PS4; High and Ultra reach further (more GPU time), Low less."),
        &levels,
        Effect::Now,
    ));
    if crate::native::on() {
        let v = vals(&[("1024", "PS4"), ("2048", "High"), ("4096", "Ultra")]);
        pc.push(b.choice("shadow_maps", "Shadow Sharpness", Some("How finely the sun's shadows are drawn, near and far. PS4: as on the PS4; High and Ultra are sharper (more GPU time and video memory)."), &v, Effect::Restart));
        pc.push(b.choice(
            "foliage",
            "Foliage Distance",
            Some("How far off grass and small plants still grow. PS4: as on the PS4; High and Ultra further (more GPU time), Low less."),
            &levels,
            Effect::Now,
        ));
    }
    pc.push(b.choice("motion_blur", "Motion Blur", Some("Off: no motion blur, whatever the Display page's Motion Blur slider is set to."), &vals(ON_OFF), Effect::Now));
    pc.push(b.choice("film_grain", "Film Grain", Some("Off: no film grain, even with a display filter's Film Grain on (Display > Filter)."), &vals(ON_OFF), Effect::Now));
    pc.push(b.choice("depth_of_field", "Depth of Field", Some("The blur of what is out of focus, in cutscenes and some views. Off: everything sharp."), &vals(ON_OFF), Effect::Now));
    pc.push(b.choice("bloom", "Bloom", Some("The glow around bright light."), &vals(ON_OFF), Effect::Now));
    pc.push(b.choice(
        "scaling",
        "Scaling",
        Some("Where the window's shape differs from the picture's: fit keeps the shape (black bars), stretch fills the window."),
        &vals(&[("fit", "Fit"), ("stretch", "Stretch")]),
        Effect::Now,
    ));
    pc.push(b.choice("filter", "Scaling Filter", Some("Smooth (bilinear) or sharp (nearest pixel) scaling."), &vals(&[("smooth", "Smooth"), ("sharp", "Sharp")]), Effect::Now));
    pc.push(b.choice(
        "intro_logos",
        "Intro Logos",
        Some("The logos at the start (SIE, JAPAN Studio, Bluepoint): shown, or skipped straight to the title."),
        &vals(&[("show", "Show"), ("skip", "Skip")]),
        Effect::Restart,
    ));
    // (The native renderer has every effect made before it is first drawn, and records as fast as the game asks: neither is a choice there.)
    if !crate::native::on() {
        pc.push(b.choice(
            "new_shaders",
            "New Effects",
            Some("The first time the game shows an effect its shader is compiled. Wait: the game pauses for a moment. Skip: no pause, the effect may be missing for a moment."),
            &vals(&[("wait", "Wait"), ("skip", "Skip")]),
            Effect::Now,
        ));
        pc.push(b.choice(
            "recording_threads",
            "Recording Threads",
            Some("Extra threads recording the game's drawing beside the main one. They need free processor cores."),
            &vals(&[("auto", "Auto"), ("0", "Off"), ("1", "1"), ("2", "2"), ("3", "3"), ("4", "4")]),
            Effect::Now,
        ));
    }
    pc.push(b.page_row(1, "kbm", "Keyboard and Mouse", "The mouse's settings and the keys and buttons of each control."));
    pc.push(b.page_row(4, "controller", "Controller", "Vibration, the sticks, and which button does what, for controllers of every make."));
    pc.push(b.page_row(2, "saves", "Saves", "The save folder, automatic backups, and saves imported from a PS4."));
    pc.push(b.page_row(3, "achievements", "Achievements", "The game's trophies: those unlocked and those still to come."));

    let saves = vec![
        b.action("save_folder", "Save Folder", "Choose the folder for your saves (they are copied there)."),
        b.action("open_saves", "Open Save Folder", "Shows your saves in Explorer."),
        b.choice(
            "save_backups",
            "Automatic Backups",
            Some("A dated copy of each save the game writes, at most every five minutes, the newest 20 kept."),
            &vals(ON_OFF),
            Effect::Now,
        ),
        b.action("open_backups", "Open Backups Folder", "Shows the backups in Explorer. To go back to one, import it."),
        b.action(
            "import_saves",
            "Import Saves",
            "A decrypted PS4 save (its folder, as a PS4 save tool exports it), a folder of saves or a backup: put in place the next time the game starts.",
        ),
    ];

    // The keyboard and mouse page: input.txt.
    let mut input = sotc_config::kv::KvFile::parse("");
    crate::input::bindings().store(&mut input);
    let settings_kv = std::mem::replace(&mut b.current, input);
    b.store = Store::Input;
    let mut kbm = Vec::new();
    kbm.push(b.choice("mouse_look", "Mouse Look", Some("The mouse turns the camera: raw movement, no acceleration, smoothing or dead zone."), &vals(ON_OFF), Effect::Now));
    let sens: Vec<(String, String)> =
        ["0.25", "0.5", "0.75", "1", "1.25", "1.5", "1.75", "2", "2.5", "3", "4", "5"].iter().map(|v| (v.to_string(), v.to_string())).collect();
    for (id, label) in [("mouse_sensitivity_x", "Horizontal Sensitivity"), ("mouse_sensitivity_y", "Vertical Sensitivity")] {
        let v = with_current(sens.clone(), cur(&b, id).as_deref());
        kbm.push(b.choice(id, label, Some("How far the camera turns for the mouse's movement."), &v, Effect::Now));
    }
    kbm.push(b.choice("mouse_invert_x", "Invert Horizontal", None, &vals(ON_OFF), Effect::Now));
    kbm.push(b.choice("mouse_invert_y", "Invert Vertical", None, &vals(ON_OFF), Effect::Now));
    kbm.push(b.choice(
        "menu_mouse",
        "Mouse in Menus",
        Some("In menus the left button confirms, the right goes back and the wheel moves the selection."),
        &vals(ON_OFF),
        Effect::Now,
    ));
    // (A settings.txt row on this page: the store switches for it.)
    let input_kv = std::mem::replace(&mut b.current, settings_kv);
    b.store = Store::Settings;
    kbm.push(b.choice(
        "button_prompts",
        "Button Prompts",
        Some("The buttons the game shows: those of the device you use (Auto), or always one kind."),
        &vals(&[("auto", "Auto"), ("keyboard", "Keyboard and Mouse"), ("xbox", "Xbox"), ("playstation", "PlayStation")]),
        Effect::Now,
    ));
    let settings_kv = std::mem::replace(&mut b.current, input_kv);
    b.store = Store::Input;
    b.text("PC_T_BIND".into(), "Left or right, then press the new key or mouse button for it. Escape cancels.");
    b.text("PC_V_CAPTURE".into(), "Press a key...");
    for ci in 0..sotc_config::bindings::CONTROLS.len() {
        kbm.push(b.binding(ci));
    }
    // The controller's page.
    let mut pad = Vec::new();
    let percent = |l: &[u32]| -> Vec<(String, String)> { l.iter().map(|v| (v.to_string(), if *v == 0 { "Off".into() } else { format!("{v}%") })).collect() };
    let v = with_current(percent(&[0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]), cur(&b, "vibration").as_deref());
    pad.push(b.choice("vibration", "Vibration Strength", Some("How strongly the controller vibrates."), &v, Effect::Now));
    let v = with_current(percent(&[0, 5, 10, 15, 20, 25, 30, 40, 50]), cur(&b, "stick_dead_zone").as_deref());
    pad.push(b.choice("stick_dead_zone", "Stick Dead Zone", Some("How far a stick may be from its middle and still count as let go, for worn sticks. Off: only the game's own."), &v, Effect::Now));
    b.text("PC_T_PADBIND".into(), "Left or right, then press the controller's new button for it. Without a press it stays as it is.");
    b.text("PC_V_PADCAPTURE".into(), "Press a button...");
    for ci in 0..sotc_config::bindings::CONTROLS.len() {
        if sotc_config::bindings::pad_control(sotc_config::bindings::CONTROLS[ci].control) {
            pad.push(b.pad_binding(ci));
        }
    }
    let mouse_kv = std::mem::replace(&mut b.current, settings_kv);
    // Every input's name as a string (the binding rows show them).
    let mut input_keys = std::collections::HashMap::new();
    let mut inputs: Vec<sotc_config::bindings::Input> = (1..=254u8).map(sotc_config::bindings::Input::Key).collect();
    inputs.extend((0..5).map(sotc_config::bindings::Input::Mouse));
    inputs.extend([sotc_config::bindings::Input::WheelUp, sotc_config::bindings::Input::WheelDown]);
    for i in inputs {
        let name = sotc_config::bindings::input_name(i);
        let key = b.text(format!("PC_KEY_{}", name.to_ascii_uppercase()), &sotc_config::bindings::input_label(i));
        input_keys.insert(name, key);
    }
    input_keys.insert(String::new(), b.text("PC_KEY_NONE".into(), "None"));
    // (A controller's buttons by what they are called on it: Xbox's, PlayStation's.)
    for &(_, name, xbox, playstation) in sotc_config::bindings::PAD_INPUTS {
        for (kind, label) in [("X", xbox), ("P", playstation)] {
            let key = b.text(format!("PC_PAD_{kind}_{}", name.to_ascii_uppercase()), label);
            input_keys.insert(format!("{kind}:{name}"), key);
        }
    }

    // The achievements page: whether hidden trophies show, then a row per
    // trophy, its state read live; a hidden one's name and details come
    // through the text lookup's redirects (`trophies_changed`) once it is
    // unlocked or shown.
    // (settings.txt rows: the store the keyboard page left as input.txt's.)
    b.store = Store::Settings;
    let mut trophies = vec![b.action(
        "trophy_names",
        "Trophy Names",
        "The names and details are encrypted in the game's files. If your own tools have decrypted them (TROPCONF.SFM, TROP.SFM), choose the folder they are in. Shown from the next start. Without them the trophies unlock all the same.",
    )];
    trophies.push(b.choice(
        "hidden_trophies",
        "Hidden Trophies",
        Some("Hide: a hidden trophy's name and details stay secret until it is unlocked, as on the PS4. Show: every trophy's (spoilers)."),
        &vals(&[("hide", "Hide"), ("show", "Show")]),
        Effect::Now,
    ));
    let mut hidden = Vec::new();
    for t in &crate::achievements::set().trophies {
        let name = t.name.clone().unwrap_or_else(|| format!("Trophy {}", t.id + 1));
        let grade = match t.grade {
            Some('P') => "Platinum. ",
            Some('G') => "Gold. ",
            Some('S') => "Silver. ",
            Some('B') => "Bronze. ",
            _ => "",
        };
        let tip = match &t.detail {
            Some(d) => format!("{grade}{d}"),
            None => format!("{grade}Its name and details need the trophy set prepared (sotc-prep trophies, with the PS4 trophy key)."),
        };
        b.store = Store::Trophy(t.id);
        let id = format!("trophy_{}", t.id);
        if t.hidden && t.name.is_some() {
            let row = b.choice(&id, "Hidden Trophy", Some(&format!("{grade}A hidden trophy: unlock it to see what it is.")), &vals(&[("locked", "Locked"), ("unlocked", "Unlocked")]), Effect::Now);
            let (label, tooltip) = (b.rows[row].label.clone(), b.rows[row].tooltip.clone().unwrap_or_default());
            b.text(format!("{label}_SHOWN"), &name);
            b.text(format!("{tooltip}_SHOWN"), &tip);
            hidden.push((t.id, label, tooltip));
            trophies.push(row);
        } else {
            trophies.push(b.choice(&id, &name, Some(&tip), &vals(&[("locked", "Locked"), ("unlocked", "Unlocked")]), Effect::Now));
        }
    }
    b.store = Store::Settings;
    // (In the main menu, not on a page.)
    b.action(QUIT, "Quit Game", "");
    let title = b.text("PC_TITLE".into(), "PC");
    let kbm_title = b.text("PC_TITLE_KBM".into(), "Keyboard and Mouse");
    let pad_title = b.text("PC_TITLE_CONTROLLER".into(), "Controller");
    let saves_title = b.text("PC_TITLE_SAVES".into(), "Saves");
    let achievements_title = b.text("PC_TITLE_ACHIEVEMENTS".into(), "Achievements");
    let pages = vec![
        Page { name: "PCSettings".into(), title, rows: pc },
        Page { name: "PCKeyboardMouse".into(), title: kbm_title, rows: kbm },
        Page { name: "PCSaves".into(), title: saves_title, rows: saves },
        Page { name: "PCAchievements".into(), title: achievements_title, rows: trophies },
        Page { name: "PCController".into(), title: pad_title, rows: pad },
    ];
    let values = b
        .rows
        .iter()
        .map(|r| match (&r.kind, r.store) {
            (Kind::Choice(v), Store::Settings | Store::Input) => {
                let kv = if r.store == Store::Input { &mouse_kv } else { &b.current };
                let c = kv.get(&r.id).unwrap_or("");
                v.iter().position(|(x, _)| x.eq_ignore_ascii_case(c)).unwrap_or(0) as u32
            }
            _ => 0,
        })
        .collect();
    SHOW_HIDDEN.store(s.hidden_trophies, std::sync::atomic::Ordering::Relaxed);
    Menu { rows: b.rows, pages, strings: b.strings, values: Mutex::new(values), input_keys, hidden }
}

/// The option ids' hashes in rows (and the pages' events'): CRC-32 of a name in
/// the PC menu's own namespace, so no title hash is taken.
pub fn option_hash(id: &str) -> u32 {
    bpdata::scene::crc32(&format!("pcmenu/option/{id}"))
}

pub fn event_hash(page: &str) -> u32 {
    bpdata::scene::crc32(&format!("pcmenu/page/{page}"))
}

pub fn action_hash(id: &str) -> u32 {
    bpdata::scene::crc32(&format!("pcmenu/action/{id}"))
}

/// The action rows, in event order (after the pages').
fn actions(m: &Menu) -> impl Iterator<Item = &Row> {
    m.rows.iter().filter(|r| matches!(r.kind, Kind::Action))
}

pub fn option_for_hash(h: u32) -> Option<u32> {
    menu()?.rows.iter().position(|r| matches!(r.kind, Kind::Choice(_)) && option_hash(&r.id) == h).map(|i| i as u32)
}

/// Events: the pages', then the action rows'.
pub fn event_for_hash(h: u32) -> Option<u32> {
    let m = menu()?;
    let page = m.pages.iter().position(|p| event_hash(&p.name) == h);
    page.or_else(|| actions(m).position(|r| action_hash(&r.id) == h).map(|i| m.pages.len() + i)).map(|i| i as u32)
}

pub fn value(i: u32) -> u32 {
    let Some(m) = menu() else { return 0 };
    if let Some(Store::Trophy(id)) = m.rows.get(i as usize).map(|r| r.store) {
        return crate::hle::libs::online::trophies_unlocked().contains(&(id as i32)) as u32;
    }
    m.values.lock().get(i as usize).copied().unwrap_or(0)
}

/// Rows showing a state the menu cannot change (a trophy's).
pub fn read_only(i: u32) -> bool {
    menu().and_then(|m| m.rows.get(i as usize)).is_some_and(|r| matches!(r.store, Store::Trophy(_)))
}

pub fn count(i: u32) -> u32 {
    match menu().and_then(|m| m.rows.get(i as usize)).map(|r| &r.kind) {
        Some(Kind::Choice(v)) => v.len() as u32,
        _ => 0,
    }
}

/// The key of a row's value's text (a binding row's value 0: its control's
/// first input's).
pub fn value_key(i: u32, v: u32) -> Option<&'static str> {
    let m = menu()?;
    let r = m.rows.get(i as usize)?;
    if let (Store::Binding(ci), 0) = (r.store, v) {
        let c = sotc_config::bindings::CONTROLS[ci].control;
        let b = crate::input::bindings();
        let name = b.inputs(c).first().map(|i| sotc_config::bindings::input_name(*i)).unwrap_or_default();
        return m.input_keys.get(&name).map(String::as_str);
    }
    if let (Store::PadBinding(ci), 0) = (r.store, v) {
        let b = crate::input::bindings();
        let kind = if crate::controllers::connected() == Some(crate::controllers::Kind::PlayStation) { "P" } else { "X" };
        let name = b.pad_inputs(sotc_config::bindings::CONTROLS[ci].control).first().map(|i| format!("{kind}:{}", sotc_config::bindings::pad_input_name(*i))).unwrap_or_default();
        return m.input_keys.get(&name).map(String::as_str);
    }
    match &r.kind {
        Kind::Choice(vals) => vals.get(v as usize).map(|(_, k)| k.as_str()),
        Kind::Page(_) | Kind::Action => None,
    }
}

/// The binding row waiting for a new input (row index + 1; 0: none).
static CAPTURE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A key or mouse button pressed in the game window (window.rs): taken as the
/// waiting binding row's new input (Escape cancels). True: the input is used up.
pub fn capture_input(input: sotc_config::bindings::Input) -> bool {
    use std::sync::atomic::Ordering;
    let row = CAPTURE.load(Ordering::Relaxed);
    if row == 0 || CAPTURE.compare_exchange(row, 0, Ordering::AcqRel, Ordering::Relaxed).is_err() {
        return false;
    }
    let Some(m) = menu() else { return false };
    let i = row - 1;
    let ci = match m.rows[i].store {
        Store::Binding(ci) => ci,
        // (A key while a controller's button is waited for: only Escape means anything.)
        _ if input != sotc_config::bindings::Input::Key(0x1B) => {
            CAPTURE.store(row, Ordering::Relaxed);
            return false;
        }
        _ => 0,
    };
    m.values.lock()[i] = 0;
    if input == sotc_config::bindings::Input::Key(0x1B) {
        crate::info!("PC menu: binding of {} kept", m.rows[i].id);
        return true;
    }
    let c = sotc_config::bindings::CONTROLS[ci].control;
    let mut b = (*crate::input::bindings()).clone();
    b.unbind_elsewhere(input, c);
    b.set_slot(c, 0, Some(input));
    crate::info!("PC menu: {} bound to {}", m.rows[i].id, sotc_config::bindings::input_name(input));
    crate::input::set_bindings(b);
    true
}

/// A button newly pressed on a controller: the waiting row's new one. True: it is used up.
pub fn capture_pad(input: sotc_config::bindings::PadInput) -> bool {
    use std::sync::atomic::Ordering;
    let row = CAPTURE.load(Ordering::Relaxed);
    let Some(m) = menu().filter(|_| row != 0) else { return false };
    let Store::PadBinding(ci) = m.rows[row - 1].store else { return false };
    if CAPTURE.compare_exchange(row, 0, Ordering::AcqRel, Ordering::Relaxed).is_err() {
        return false;
    }
    m.values.lock()[row - 1] = 0;
    let mut b = (*crate::input::bindings()).clone();
    b.set_pad(sotc_config::bindings::CONTROLS[ci].control, Some(input));
    crate::info!("PC menu: {} on the controller: {}", m.rows[row - 1].id, sotc_config::bindings::pad_input_name(input));
    crate::input::set_bindings(b);
    true
}

/// A controller's button waited for in vain (`apply`): the row is as it was.
fn capture_ends(row: usize, turn: u32) {
    use std::sync::atomic::Ordering;
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(10));
        let Some(m) = menu() else { return };
        if TURN.load(Ordering::Relaxed) == turn && CAPTURE.compare_exchange(row, 0, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            m.values.lock()[row - 1] = 0;
            crate::info!("PC menu: {} kept", m.rows[row - 1].id);
        }
    });
}
/// Counts the times a new input was waited for.
static TURN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// An event: a page's NUL-terminated name, or 0 (an action row's, done here).
pub fn event(ev: u32) -> u64 {
    static NAMES: OnceLock<Vec<std::ffi::CString>> = OnceLock::new();
    let Some(m) = menu() else { return 0 };
    let names = NAMES.get_or_init(|| m.pages.iter().map(|p| std::ffi::CString::new(p.name.as_str()).unwrap()).collect());
    if let Some(n) = names.get(ev as usize) {
        return n.as_ptr() as u64;
    }
    if let Some(r) = actions(m).nth(ev as usize - m.pages.len()) {
        crate::info!("PC menu: {}", r.id);
        if r.id == QUIT { quit() } else { saves::action(&r.id) }
    }
    0
}

/// A row's new value (the title's SetValue on its UI thread, or its apply on
/// the game update thread): saved, and applied where it takes effect at once.
pub fn apply(i: u32, v: u32) {
    let Some(m) = menu() else { return };
    let Some(r) = m.rows.get(i as usize) else { return };
    let Kind::Choice(vals) = &r.kind else { return };
    let Some((setting, _)) = vals.get(v as usize) else {
        crate::warn!("PC menu: {}: no value {v}", r.id);
        return;
    };
    // (A trophy's state is the game's to change.)
    if let Store::Trophy(_) = r.store {
        return;
    }
    let old = std::mem::replace(&mut m.values.lock()[i as usize], v);
    if old == v {
        return;
    }
    match r.store {
        Store::Binding(_) | Store::PadBinding(_) => {
            use std::sync::atomic::Ordering;
            if v == 1 {
                let turn = TURN.fetch_add(1, Ordering::Relaxed) + 1;
                CAPTURE.store(i as usize + 1, Ordering::Relaxed);
                crate::info!("PC menu: {}: waiting for a {}", r.id, if matches!(r.store, Store::Binding(_)) { "key" } else { "controller's button" });
                if matches!(r.store, Store::PadBinding(_)) {
                    capture_ends(i as usize + 1, turn);
                }
            } else {
                let _ = CAPTURE.compare_exchange(i as usize + 1, 0, Ordering::AcqRel, Ordering::Relaxed);
            }
            return;
        }
        Store::Input => {
            let (b, errs) = sotc_config::bindings::Bindings::parse(&format!("{} = {setting}", r.id), Some(&crate::input::bindings()));
            if !errs.is_empty() {
                crate::warn!("PC menu: {}: {errs:?}", r.id);
                return;
            }
            crate::info!("PC menu: {} = {setting} (input.txt)", r.id);
            crate::input::set_bindings(b);
            return;
        }
        Store::Settings => {}
        Store::Trophy(_) => return,
    }
    if r.id == PRESET {
        crate::info!("PC menu: {PRESET} = {setting}");
        for (id, value) in sotc_config::presets::sets(setting) {
            let at = m.rows.iter().position(|r| r.id == id).and_then(|i| match &m.rows[i].kind {
                Kind::Choice(v) => v.iter().position(|x| x.0 == value).map(|k| (i, k)),
                _ => None,
            });
            if let Some((i, k)) = at {
                apply(i as u32, k as u32);
            }
        }
        return;
    }
    if sotc_config::presets::ROWS.iter().any(|x| x.0 == r.id) {
        // (The preset's row shows what they come to now.)
        let now = sotc_config::presets::at(|k| setting_of(m, k)).map_or(0, |k| k as u32 + 1);
        if let Some(i) = m.rows.iter().position(|r| r.id == PRESET) {
            m.values.lock()[i] = now;
        }
    }
    crate::info!("PC menu: {} = {setting}", r.id);
    crate::config::persist(&r.id, setting);
    let on = setting == "on";
    // (Depth of field: `r_dofEnable` leaves the title's ApplyDOF pass as it is,
    // run 20261101-165346; its override with zero amounts takes the blur
    // out. Motion blur and bloom: their passes go, the same run.)
    let con: Vec<String> = match r.id.as_str() {
        "motion_blur" => vec![format!("r_motionBlurEnable {}", on as u32)],
        "film_grain" => vec![format!("filmGrain_enable {}", on as u32)],
        "depth_of_field" if on => vec!["r_dofEnable 1".into(), "r_dofOverrideEnable 0".into()],
        "depth_of_field" => vec!["r_dofEnable 0".into(), "r_dofNearAmount 0".into(), "r_dofFarAmount 0".into(), "r_dofOverrideEnable 1".into()],
        "bloom" => vec![format!("r_bloomEnable {}", on as u32)],
        // (Both levels' variables: the other from its row.)
        "detail" => crate::quality::commands(crate::quality::parse(setting), crate::quality::parse(&setting_of(m, "shadows").unwrap_or_default())),
        "shadows" => crate::quality::commands(crate::quality::parse(&setting_of(m, "detail").unwrap_or_default()), crate::quality::parse(setting)),
        _ => Vec::new(),
    };
    for c in con {
        match crate::devcon::run_now(&c) {
            Ok(r) => crate::info!("PC menu: '{c}' returned {r}"),
            Err(e) => crate::warn!("PC menu: '{c}': {e}"),
        }
    }
    live(m, &r.id, setting);
    if r.id == "display_mode" {
        let mode = match setting.as_str() {
            "borderless" => sotc_config::settings::DisplayMode::Borderless,
            "fullscreen" => sotc_config::settings::DisplayMode::Fullscreen,
            _ => sotc_config::settings::DisplayMode::Windowed,
        };
        if let Err(e) = crate::gpu::vk::window::request_mode(Some(mode)) {
            crate::warn!("PC menu: display mode: {e}");
        }
    }
}

/// The current setting of another row (its value in the menu).
fn setting_of(m: &Menu, id: &str) -> Option<String> {
    let i = m.rows.iter().position(|r| r.id == id)?;
    let Kind::Choice(vals) = &m.rows[i].kind else { return None };
    let v = *m.values.lock().get(i)?;
    vals.get(v as usize).map(|(s, _)| s.clone())
}

/// Settings the port applies while the game runs.
fn live(m: &Menu, id: &str, setting: &str) {
    use crate::config::{Filter, FrameCap, Scaling, VSync};
    match id {
        "frame_limit" => crate::config::set_frame_limit(match setting {
            "none" => crate::config::FrameLimit::None,
            "display" => crate::config::FrameLimit::Display,
            v => v.parse().ok().filter(|n| (20..=1000).contains(n)).map_or(crate::config::FrameLimit::Display, crate::config::FrameLimit::Fps),
        }),
        "perf_overlay" => crate::overlay::set(setting == "on"),
        "in_between_frames" => crate::native::in_between(setting == "on"),
        "frame_cap" => crate::title_patches::set_frame_mode(
            match setting {
                "60" => FrameCap::Fps60,
                "off" => FrameCap::Off,
                _ => FrameCap::Game,
            },
            true,
        ),
        "vsync" => {
            crate::config::set_vsync(match setting {
                "off" => VSync::Off,
                "fast" => VSync::Fast,
                _ => VSync::On,
            });
            // (The swapchain is made again with the new present mode.)
            crate::gpu::vk::window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        "scaling" => crate::config::set_scaling(if setting == "stretch" { Scaling::Stretch } else { Scaling::Fit }),
        "filter" => crate::config::set_filter(if setting == "sharp" { Filter::Sharp } else { Filter::Smooth }),
        "new_shaders" => {
            let _ = crate::tune::set("new_shaders", if setting == "skip" { "1" } else { "0" });
        }
        "save_backups" => crate::hle::libs::savedata::set_auto_backups(setting == "on"),
        "hidden_trophies" => {
            SHOW_HIDDEN.store(setting == "show", std::sync::atomic::Ordering::Relaxed);
            trophies_changed();
        }
        "audio_channels" => crate::audio::set_channels(match setting {
            "stereo" => sotc_config::settings::AudioChannels::Stereo,
            "5.1" => sotc_config::settings::AudioChannels::Six,
            "7.1" => sotc_config::settings::AudioChannels::Surround,
            _ => sotc_config::settings::AudioChannels::Auto,
        }),
        "audio_device" => crate::audio::set_device(setting),
        "volume" => crate::audio::set_master(setting.parse().unwrap_or(100)),
        "mute_unfocused" => crate::audio::set_mute_unfocused(setting == "on"),
        "pause_unfocused" => crate::focus::set_pause(setting == "on"),
        "button_prompts" => {
            use sotc_config::settings::ButtonPrompts;
            crate::config::set_button_prompts(match setting {
                "playstation" => ButtonPrompts::Controller,
                "xbox" => ButtonPrompts::Xbox,
                "keyboard" => ButtonPrompts::Keyboard,
                _ => ButtonPrompts::Auto,
            });
            crate::prompts::update();
        }
        "low_latency" => crate::latency::set_mode(match setting {
            "on" => sotc_config::settings::LowLatency::On,
            "reflex" => sotc_config::settings::LowLatency::Reflex,
            "boost" => sotc_config::settings::LowLatency::Boost,
            _ => sotc_config::settings::LowLatency::Off,
        }),
        "monitor" => crate::gpu::vk::window::set_monitor(setting),
        "field_of_view" => crate::fov::set(setting.parse().unwrap_or(100)),
        "camera_distance" => crate::native::camera::set_distance(setting.parse().unwrap_or(100)),
        "hud_size" | "menu_size" | "edge_distance" | "hud_width" | "cutscene_bars" => crate::native::hud::set(id, setting),
        "foliage" => crate::native::patches::set_reach(crate::native::patches::percent(crate::quality::parse(setting))),
        "texture_memory" => crate::native::pool::CHOSEN.store(setting.parse().unwrap_or(0), std::sync::atomic::Ordering::Relaxed),
        "sharpening" => crate::gpu::vk::post::set_sharpening(setting.parse().unwrap_or(0)),
        "hdr" => crate::gpu::vk::set_hdr(Some(setting != "off"), None),
        "hdr_white" => crate::gpu::vk::set_hdr(None, setting.parse().ok()),
        "anti_aliasing" => {
            if let Some(&a) = sotc_config::settings::AntiAliasing::ALL.iter().find(|a| a.key() == setting) {
                crate::gpu::upscale::set_method(crate::gpu::upscale::Method::from_setting(a));
            }
        }
        "texture_filtering" => {
            let _ = crate::tune::set("aniso", if setting == "game" { "0" } else { setting.trim_end_matches('x') });
            crate::native::texture_filtering(crate::gpu::resources::forced_aniso());
        }
        "recording_threads" => {
            let n = if setting == "auto" { crate::gpu::par::auto_workers().to_string() } else { setting.to_string() };
            let _ = crate::tune::set("par", &n);
        }
        "resolution" | "refresh_rate" => {
            let res = setting_of(m, "resolution").and_then(|r| {
                let (w, h) = r.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?))
            });
            let hz = setting_of(m, "refresh_rate").and_then(|r| r.parse().ok()).unwrap_or(0);
            if let Err(e) = crate::gpu::vk::window::set_exclusive(res, hz) {
                crate::warn!("PC menu: exclusive mode: {e}");
            }
        }
        _ => {}
    }
}

/// Title arguments for the effects the player switched off (the game starts
/// with them on).
pub fn title_args() -> Vec<String> {
    let s = crate::config::settings();
    let mut a = Vec::new();
    for (on, var) in [(s.motion_blur, "r_motionBlurEnable"), (s.film_grain, "filmGrain_enable"), (s.depth_of_field, "r_dofEnable"), (s.bloom, "r_bloomEnable")] {
        if !on {
            a.push(format!("+{var}=0"));
        }
    }
    if !s.depth_of_field {
        a.extend(["+r_dofNearAmount=0", "+r_dofFarAmount=0", "+r_dofOverrideEnable=1"].map(String::from));
    }
    a.extend(crate::quality::title_args(s.detail, s.shadows));
    if s.skip_logos {
        a.push("+skipSplash=1".into());
    }
    a
}

fn build_scene(orig: &[u8]) -> Result<Vec<u8>, String> {
    if !INSTALLED.load(std::sync::atomic::Ordering::Relaxed) {
        return Err("the hooks are not in".into());
    }
    let m = menu().ok_or("no menu")?;
    let (dec, footer) = bpdata::resource::contents(orig, &|p, n, k| oodle::decompress(p, n, k))?;
    let mut s = bpdata::scene::Scene::parse(&dec)?;
    let entry = scene::EntrySpec { name: m.pages[0].name.clone(), label: ENTRY_LABEL.into(), event_hash: event_hash(&m.pages[0].name) };
    let pages: Vec<scene::PageSpec> = m
        .pages
        .iter()
        .map(|p| scene::PageSpec {
            name: p.name.clone(),
            title: p.title.clone(),
            rows: p
                .rows
                .iter()
                .map(|&i| {
                    let r = &m.rows[i];
                    let (kind, hash) = match r.kind {
                        Kind::Choice(_) if matches!(r.store, Store::Trophy(_)) => (scene::RowKind::Status, option_hash(&r.id)),
                        Kind::Choice(_) => (scene::RowKind::Choice, option_hash(&r.id)),
                        Kind::Page(pg) => (scene::RowKind::Button, event_hash(&m.pages[pg].name)),
                        Kind::Action => (scene::RowKind::Button, action_hash(&r.id)),
                    };
                    scene::RowSpec { name: format!("PC_{}", r.id), kind, label: r.label.clone(), tooltip: r.tooltip.clone(), hash }
                })
                .collect(),
        })
        .collect();
    scene::build(&mut s, &entry, &pages)?;
    if crate::native::on() {
        scene::without(&mut s.tops, PRO_ROW);
    }
    let out = s.to_bytes();
    crate::info!("PC menu: {OPTIONS_SCENE}: {} -> {} bytes, {} page(s), {} rows", dec.len(), out.len(), pages.len(), m.rows.len());
    Ok(bpdata::resource::stored(&out, &footer))
}

fn build_main(orig: &[u8]) -> Result<Vec<u8>, String> {
    if !INSTALLED.load(std::sync::atomic::Ordering::Relaxed) {
        return Err("the hooks are not in".into());
    }
    let (dec, footer) = bpdata::resource::contents(orig, &|p, n, k| oodle::decompress(p, n, k))?;
    let mut s = bpdata::scene::Scene::parse(&dec)?;
    scene::main_menu(&mut s, &scene::EntrySpec { name: "PCQuitGame".into(), label: QUIT_LABEL.into(), event_hash: action_hash(QUIT) })?;
    crate::info!("PC menu: {MAIN_SCENE}: Quit Game");
    Ok(bpdata::resource::stored(&s.to_bytes(), &footer))
}

fn build_boot(orig: &[u8]) -> Result<Vec<u8>, String> {
    let (dec, footer) = bpdata::resource::contents(orig, &|p, n, k| oodle::decompress(p, n, k))?;
    let mut s = bpdata::scene::Scene::parse(&dec)?;
    let n = scene::without(&mut s.tops, PRO_ROW);
    crate::info!("PC menu: {BOOT_SCENE}: {n} rows of the PS4 Pro's taken out");
    if n == 0 { Err("it has none".into()) } else { Ok(bpdata::resource::stored(&s.to_bytes(), &footer)) }
}

/// The game's own end of the program: asked first where there is a picture to ask in.
fn quit() {
    if !crate::ask::can() {
        return crate::gpu::vk::window::close();
    }
    let mut b = crate::ask::empty();
    crate::ask::answers(&mut b, String::new(), true);
    b.title = hooks::game_text(QUIT_LABEL).unwrap_or_else(|| "Quit Game".into());
    b.at = 1;
    b.done = Box::new(|a| if a == Some(0) { crate::gpu::vk::window::close() });
    crate::ask::open(b);
}

pub fn enabled() -> bool {
    !std::env::var("SOTC_PCMENU").is_ok_and(|v| v == "0")
}

/// Whether the hooks are in (the scene gets the PC pages only then).
static INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The hooks in the title's code (title_patches::apply, at load).
pub fn install(p: &mut crate::patch::Patcher) {
    if !enabled() {
        return;
    }
    match hooks::install(p) {
        Ok(()) => {
            INSTALLED.store(true, std::sync::atomic::Ordering::Relaxed);
            crate::info!("PC menu: the title's Settings answer the port's rows");
        }
        Err(e) => crate::warn!("PC menu: not installed: {e}"),
    }
}

pub fn init() {
    if !enabled() {
        crate::info!("PC menu: off (SOTC_PCMENU=0): the title's menus as they are");
        return;
    }
    let m = MENU.get_or_init(build);
    trophies_changed();
    crate::info!("PC menu: {} rows on {} page(s), {} strings, {} hidden trophies", m.rows.len(), m.pages.len(), m.strings.len(), m.hidden.len());
    // (For `tools/run/rows.py`, which goes through them: = a choice, * a key or button, > a page, ! a button.)
    for p in &m.pages {
        let l: Vec<String> = p.rows.iter().map(|&i| format!("{}{}", match m.rows[i].kind { _ if matches!(m.rows[i].store, Store::Binding(_) | Store::PadBinding(_)) => '*', Kind::Choice(_) => '=', Kind::Page(_) => '>', Kind::Action => '!' }, m.rows[i].id)).collect();
        crate::info!("PC menu: rows of {}: {}", p.name, l.join(" "));
    }
    for lang in LANGUAGES {
        vpak::register(
            &format!("text/common/_cmn/ui.{lang}.ctxt"),
            Box::new(move |orig| {
                let m = menu().ok_or("no menu")?;
                let items: Vec<(&str, &str)> = m.strings.iter().map(|(k, t)| (k.as_str(), t.as_str())).collect();
                Ok(bpdata::ctxt::set(orig, &items))
            }),
        );
    }
    vpak::register(OPTIONS_SCENE, Box::new(build_scene));
    vpak::register(MAIN_SCENE, Box::new(build_main));
    if crate::native::on() {
        vpak::register(BOOT_SCENE, Box::new(build_boot));
    }
}
