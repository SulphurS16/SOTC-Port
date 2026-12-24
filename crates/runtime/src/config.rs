//! The build's paths and the player's settings (crate sotc-config), resolved
//! once at startup, and player-facing error messages.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
pub use sotc_config::paths::{Layout, Paths};
pub use sotc_config::settings::{DisplayMode, Filter, FrameCap, FrameLimit, NewShaders, Scaling, Settings, VSync};

static PATHS: OnceLock<Paths> = OnceLock::new();
static SETTINGS: OnceLock<Settings> = OnceLock::new();
static SAFE_MODE: AtomicBool = AtomicBool::new(false);
static DIALOGS: AtomicBool = AtomicBool::new(false);

/// Loads the settings for `paths`. Safe mode uses the defaults (keeping
/// only where the game files are) and leaves the files alone. Returns the
/// messages about lines that could not be used.
pub fn init(paths: Paths, safe_mode: bool, dialogs: bool) -> Vec<String> {
    SAFE_MODE.store(safe_mode, Ordering::Relaxed);
    DIALOGS.store(dialogs, Ordering::Relaxed);
    let file = paths.settings_file();
    let (mut s, errs) = Settings::load(&file);
    if safe_mode {
        s = Settings { game_dir: s.game_dir, update_dir: s.update_dir, ..Settings::default() };
    } else if !file.exists() {
        // The first start: settings chosen for this PC (`sotc_config::auto`;
        // a development layout keeps its window), in a commented file to edit.
        let hw = crate::hwprobe::probe();
        let (values, summary) = sotc_config::auto::choose(&hw);
        let mut f = sotc_config::kv::KvFile::parse(sotc_config::settings::TEMPLATE);
        for (k, v) in values.iter().filter(|(k, _)| !(paths.layout == Layout::Dev && *k == "display_mode")) {
            f.set(k, v);
        }
        let (chosen, _) = Settings::from_kv(&f);
        s = chosen;
        let _ = std::fs::create_dir_all(&paths.user);
        let text = format!("# Chosen for this PC at the first start: {summary}.\n{}", f.text());
        let _ = std::fs::write(&file, text.replace('\n', "\r\n"));
        let set: Vec<String> = values.iter().map(|(k, v)| format!("{k} = {v}")).collect();
        FIRST_START.set(format!("{summary}; {}", set.join(", "))).ok();
    }
    PATHS.set(paths).ok();
    SETTINGS.set(s).ok();
    errs
}

/// The first start's hardware and the settings chosen for it (logged).
static FIRST_START: OnceLock<String> = OnceLock::new();

pub fn first_start() -> Option<&'static str> {
    FIRST_START.get().map(String::as_str)
}

pub fn paths() -> &'static Paths {
    PATHS.get().expect("config::init")
}

pub fn try_paths() -> Option<&'static Paths> {
    PATHS.get()
}

pub fn settings() -> &'static Settings {
    SETTINGS.get_or_init(Settings::default)
}

/// The native renderer's frame limit the PC menu set (0: settings.txt's; 1: none; 2: the display's; n >= 20: n frames a second).
static LIVE_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub fn set_frame_limit(l: FrameLimit) {
    LIVE_LIMIT.store(match l {
        FrameLimit::None => 1,
        FrameLimit::Display => 2,
        FrameLimit::Fps(n) => n.max(20),
    }, std::sync::atomic::Ordering::Relaxed);
}

/// The native renderer's frame limit in force (the PC menu's change, else settings.txt's).
pub fn frame_limit() -> FrameLimit {
    match LIVE_LIMIT.load(std::sync::atomic::Ordering::Relaxed) {
        0 => settings().frame_limit,
        1 => FrameLimit::None,
        2 => FrameLimit::Display,
        n => FrameLimit::Fps(n),
    }
}

// Settings the PC menu changes while the game runs (0: settings.txt's).
static LIVE_VSYNC: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static LIVE_SCALING: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static LIVE_FILTER: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

static LIVE_PROMPTS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The button prompts in force (the PC menu's change, else settings.txt's).
pub fn button_prompts() -> sotc_config::settings::ButtonPrompts {
    use sotc_config::settings::ButtonPrompts;
    match LIVE_PROMPTS.load(Ordering::Relaxed) {
        1 => ButtonPrompts::Auto,
        2 => ButtonPrompts::Controller,
        3 => ButtonPrompts::Keyboard,
        4 => ButtonPrompts::Xbox,
        _ => settings().button_prompts,
    }
}

pub fn set_button_prompts(p: sotc_config::settings::ButtonPrompts) {
    use sotc_config::settings::ButtonPrompts;
    LIVE_PROMPTS.store(
        match p {
            ButtonPrompts::Auto => 1,
            ButtonPrompts::Controller => 2,
            ButtonPrompts::Keyboard => 3,
            ButtonPrompts::Xbox => 4,
        },
        Ordering::Relaxed,
    );
}

/// V-sync in force (the PC menu's change, else `SOTC_VSYNC` for test runs, else settings.txt's).
pub fn vsync() -> VSync {
    match LIVE_VSYNC.load(Ordering::Relaxed) {
        1 => VSync::On,
        2 => VSync::Off,
        3 => VSync::Fast,
        _ => match std::env::var("SOTC_VSYNC").as_deref() {
            Ok("off") => VSync::Off,
            Ok("fast") => VSync::Fast,
            Ok("on") => VSync::On,
            _ => settings().vsync,
        },
    }
}

pub fn set_vsync(v: VSync) {
    LIVE_VSYNC.store(
        match v {
            VSync::On => 1,
            VSync::Off => 2,
            VSync::Fast => 3,
        },
        Ordering::Relaxed,
    );
}

/// Scaling in force (the PC menu's change, else settings.txt's).
pub fn scaling() -> Scaling {
    match LIVE_SCALING.load(Ordering::Relaxed) {
        1 => Scaling::Fit,
        2 => Scaling::Stretch,
        _ => settings().scaling,
    }
}

pub fn set_scaling(s: Scaling) {
    LIVE_SCALING.store(if s == Scaling::Stretch { 2 } else { 1 }, Ordering::Relaxed);
}

/// The scaling filter in force (the PC menu's change, else settings.txt's).
pub fn filter() -> Filter {
    match LIVE_FILTER.load(Ordering::Relaxed) {
        1 => Filter::Smooth,
        2 => Filter::Sharp,
        _ => settings().filter,
    }
}

pub fn set_filter(f: Filter) {
    LIVE_FILTER.store(if f == Filter::Sharp { 2 } else { 1 }, Ordering::Relaxed);
}

pub fn safe_mode() -> bool {
    SAFE_MODE.load(Ordering::Relaxed)
}

/// Player-facing message boxes (off in development runs, which are driven
/// by scripts).
pub fn dialogs() -> bool {
    DIALOGS.load(Ordering::Relaxed)
}

/// Rewrites one setting in settings.txt, e.g. the display mode after
/// Alt+Enter (not in safe mode, nor by a test run).
pub fn persist(key: &str, value: &str) {
    if safe_mode() || crate::testrun::keeps_settings() {
        return;
    }
    let Some(p) = try_paths() else { return };
    let file = p.settings_file();
    match sotc_config::kv::KvFile::load(&file) {
        Ok(mut f) => {
            f.set(key, value);
            if let Err(e) = f.save(&file) {
                crate::warn!("settings: writing {}: {e}", file.display());
            }
        }
        Err(e) => crate::warn!("settings: reading {}: {e}", file.display()),
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Logs an error for the player and, with dialogs on, shows it in a
/// message box (waits until it is closed).
pub fn user_error(title: &str, text: &str) {
    crate::error!("{title}: {text}");
    crate::log::try_flush();
    if dialogs() {
        let text = crate::log::redact(text).into_owned();
        let (t, m) = (wide(title), wide(&text));
        unsafe {
            use windows_sys::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MB_OK, MB_SETFOREGROUND, MessageBoxW};
            MessageBoxW(std::ptr::null_mut(), m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONERROR | MB_SETFOREGROUND);
        }
    }
}
