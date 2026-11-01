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
pub mod scene;

use crate::hle::kernel::vpak;
use parking_lot::Mutex;
use sotc_config::settings::{AntiAliasing, Aspect, FOV_MAX, FOV_MIN};
use std::sync::OnceLock;

/// The title's UI string tables (`text/common/_cmn/ui.<lang>.ctxt`, pakN).
pub const LANGUAGES: [&str; 23] = [
    "ar", "da", "de", "en-gb", "en", "es-419", "es", "fi", "fr", "it", "ja", "ko", "nl", "no", "pl", "pt-br", "pt", "ru", "sv", "th", "tr", "zh-mo",
    "zh",
];

const OPTIONS_SCENE: &str = "scripts/shadow/ui/_cmn/options.cgpr";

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
}

pub struct Row {
    /// The settings.txt key (rows that open a page: the page's name).
    pub id: String,
    pub label: String,
    pub tooltip: Option<String>,
    pub kind: Kind,
    pub effect: Effect,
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
        self.rows.push(Row { id: id.into(), label, tooltip, kind: Kind::Choice(vals), effect });
        self.rows.len() - 1
    }
}

fn vals(list: &[(&str, &str)]) -> Vec<(String, String)> {
    list.iter().map(|(v, t)| (v.to_string(), t.to_string())).collect()
}

const ON_OFF: &[(&str, &str)] = &[("off", "OFF"), ("on", "ON")];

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
    let mut b = Builder { rows: Vec::new(), strings: Vec::new(), current };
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
    let mut res = vals(&[("desktop", "Desktop")]);
    res.extend(sizes.iter().map(|(w, h)| (format!("{w}x{h}"), format!("{w} × {h}"))));
    let res = with_current(res, cur(&b, "resolution").as_deref());
    pc.push(b.choice("resolution", "Full Screen Resolution", Some("The screen's mode in exclusive full screen."), &res, Effect::Restart));
    let mut hz = vals(&[("desktop", "Desktop")]);
    hz.extend(rates.iter().map(|r| (r.to_string(), format!("{r} Hz"))));
    let hz = with_current(hz, cur(&b, "refresh_rate").as_deref());
    pc.push(b.choice("refresh_rate", "Refresh Rate", Some("The screen's refresh rate in exclusive full screen."), &hz, Effect::Restart));
    let mut rr = vals(&[("display", "Display")]);
    for (w, h) in [(1280, 720), (1600, 900), (1920, 1080), (2560, 1440), (3200, 1800), (3840, 2160)] {
        rr.push((format!("{w}x{h}"), format!("{w} × {h}")));
    }
    let rr = with_current(rr, cur(&b, "render_resolution").as_deref());
    pc.push(b.choice(
        "render_resolution",
        "Render Resolution",
        Some("The resolution the game draws at. Display: the screen's or the window's own."),
        &rr,
        Effect::Restart,
    ));
    let aspects: Vec<(String, String)> =
        Aspect::ALL.iter().map(|a| (a.key().to_string(), if *a == Aspect::Display { "Display".to_string() } else { a.key().to_string() })).collect();
    pc.push(b.choice(
        "aspect_ratio",
        "Aspect Ratio",
        Some("The picture's shape: the display's own, or a fixed one (16:10 and the ultrawide 21:9 and 32:9)."),
        &aspects,
        Effect::Restart,
    ));
    pc.push(b.choice(
        "frame_cap",
        "Frame Rate",
        Some("The game's own frame-rate modes: 30, 60 (as on a PS4 Pro) or unlocked. The game keeps real-time speed in each."),
        &vals(&[("game", "30"), ("60", "60"), ("off", "Unlocked")]),
        Effect::Restart,
    ));
    pc.push(b.choice(
        "vsync",
        "V-Sync",
        Some("On: no tearing. Off: lowest latency, may tear. Fast: no tearing, no waiting, where the driver offers it."),
        &vals(&[("on", "On"), ("off", "Off"), ("fast", "Fast")]),
        Effect::Restart,
    ));
    let aa: Vec<(String, String)> = AntiAliasing::ALL
        .iter()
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
    pc.push(b.choice(
        "anti_aliasing",
        "Anti-Aliasing",
        Some("The game's own temporal anti-aliasing or an upscaler's, at the same render resolution: image quality, not frame rate."),
        &aa,
        Effect::Restart,
    ));
    let fov: Vec<(String, String)> = (FOV_MIN..=FOV_MAX).step_by(5).map(|f| (f.to_string(), format!("{f}%"))).collect();
    let fov = with_current(fov, cur(&b, "field_of_view").as_deref());
    pc.push(b.choice("field_of_view", "Field of View", Some("The camera's field of view, in percent of the game's."), &fov, Effect::Restart));
    pc.push(b.choice("motion_blur", "Motion Blur", None, &vals(ON_OFF), Effect::Now));
    pc.push(b.choice("film_grain", "Film Grain", None, &vals(ON_OFF), Effect::Now));
    pc.push(b.choice("depth_of_field", "Depth of Field", None, &vals(ON_OFF), Effect::Now));
    pc.push(b.choice("bloom", "Bloom", None, &vals(ON_OFF), Effect::Now));
    pc.push(b.choice(
        "scaling",
        "Scaling",
        Some("Where the window's shape differs from the picture's: fit keeps the shape (black bars), stretch fills the window."),
        &vals(&[("fit", "Fit"), ("stretch", "Stretch")]),
        Effect::Restart,
    ));
    pc.push(b.choice("filter", "Scaling Filter", Some("Smooth (bilinear) or sharp (nearest pixel) scaling."), &vals(&[("smooth", "Smooth"), ("sharp", "Sharp")]), Effect::Restart));
    pc.push(b.choice(
        "new_shaders",
        "New Effects",
        Some("The first time the game shows an effect its shader is compiled. Wait: the game pauses for a moment. Skip: no pause, the effect may be missing for a moment."),
        &vals(&[("wait", "Wait"), ("skip", "Skip")]),
        Effect::Restart,
    ));
    pc.push(b.choice(
        "recording_threads",
        "Recording Threads",
        Some("Extra threads recording the game's drawing beside the main one. They need free processor cores."),
        &vals(&[("auto", "Auto"), ("0", "Off"), ("1", "1"), ("2", "2"), ("3", "3"), ("4", "4")]),
        Effect::Restart,
    ));
    let title = b.text("PC_TITLE".into(), "PC");
    let pages = vec![Page { name: "PCSettings".into(), title, rows: pc }];
    let values = b
        .rows
        .iter()
        .map(|r| match &r.kind {
            Kind::Choice(v) => {
                let c = b.current.get(&r.id).unwrap_or("");
                v.iter().position(|(x, _)| x.eq_ignore_ascii_case(c)).unwrap_or(0) as u32
            }
            Kind::Page(_) => 0,
        })
        .collect();
    Menu { rows: b.rows, pages, strings: b.strings, values: Mutex::new(values) }
}

/// The option ids' hashes in rows (and the pages' events'): CRC-32 of a name in
/// the PC menu's own namespace, so no title hash is taken.
pub fn option_hash(id: &str) -> u32 {
    bpdata::scene::crc32(&format!("pcmenu/option/{id}"))
}

pub fn event_hash(page: &str) -> u32 {
    bpdata::scene::crc32(&format!("pcmenu/page/{page}"))
}

pub fn option_for_hash(h: u32) -> Option<u32> {
    menu()?.rows.iter().position(|r| matches!(r.kind, Kind::Choice(_)) && option_hash(&r.id) == h).map(|i| i as u32)
}

pub fn event_for_hash(h: u32) -> Option<u32> {
    menu()?.pages.iter().position(|p| event_hash(&p.name) == h).map(|i| i as u32)
}

pub fn value(i: u32) -> u32 {
    menu().and_then(|m| m.values.lock().get(i as usize).copied()).unwrap_or(0)
}

pub fn count(i: u32) -> u32 {
    match menu().and_then(|m| m.rows.get(i as usize)).map(|r| &r.kind) {
        Some(Kind::Choice(v)) => v.len() as u32,
        _ => 0,
    }
}

/// The key of a row's value's text.
pub fn value_key(i: u32, v: u32) -> Option<&'static str> {
    match &menu()?.rows.get(i as usize)?.kind {
        Kind::Choice(vals) => vals.get(v as usize).map(|(_, k)| k.as_str()),
        Kind::Page(_) => None,
    }
}

/// A page event: the page's NUL-terminated name, or 0.
pub fn event(ev: u32) -> u64 {
    static NAMES: OnceLock<Vec<std::ffi::CString>> = OnceLock::new();
    let Some(m) = menu() else { return 0 };
    let names = NAMES.get_or_init(|| m.pages.iter().map(|p| std::ffi::CString::new(p.name.as_str()).unwrap()).collect());
    names.get(ev as usize).map_or(0, |n| n.as_ptr() as u64)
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
    let old = std::mem::replace(&mut m.values.lock()[i as usize], v);
    if old == v {
        return;
    }
    crate::info!("PC menu: {} = {setting}", r.id);
    crate::config::persist(&r.id, setting);
    let on = setting == "on";
    let con = match r.id.as_str() {
        "motion_blur" => Some(format!("r_motionBlurEnable {}", on as u32)),
        "film_grain" => Some(format!("filmGrain_enable {}", on as u32)),
        "depth_of_field" => Some(format!("r_dofEnable {}", on as u32)),
        "bloom" => Some(format!("r_bloomEnable {}", on as u32)),
        _ => None,
    };
    if let Some(c) = con {
        match crate::devcon::run_now(&c) {
            Ok(r) => crate::info!("PC menu: '{c}' returned {r}"),
            Err(e) => crate::warn!("PC menu: '{c}': {e}"),
        }
    }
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
                        Kind::Choice(_) => (scene::RowKind::Choice, option_hash(&r.id)),
                        Kind::Page(pg) => (scene::RowKind::Button, event_hash(&m.pages[pg].name)),
                    };
                    scene::RowSpec { name: format!("PC_{}", r.id), kind, label: r.label.clone(), tooltip: r.tooltip.clone(), hash }
                })
                .collect(),
        })
        .collect();
    scene::build(&mut s, &entry, &pages)?;
    let out = s.to_bytes();
    crate::info!("PC menu: {OPTIONS_SCENE}: {} -> {} bytes, {} page(s), {} rows", dec.len(), out.len(), pages.len(), m.rows.len());
    Ok(bpdata::resource::stored(&out, &footer))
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
    crate::info!("PC menu: {} rows on {} page(s), {} strings", m.rows.len(), m.pages.len(), m.strings.len());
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
}
