//! Display, frame-rate, audio and game-file settings (`settings.txt` in the
//! user folder). Settings change presentation only - never the game's
//! speed, physics or behaviour. Unknown names and bad values are reported
//! and leave that setting at its default.

use crate::kv::{KvFile, strip_comment};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayMode {
    Windowed,
    /// The monitor's full area without a mode change.
    Borderless,
    /// Exclusive: the monitor switches to `resolution` / `refresh_rate`.
    Fullscreen,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VSync {
    /// FIFO: no tearing.
    On,
    /// Immediate: lowest latency, tears.
    Off,
    /// Mailbox: no tearing, the newest frame shown (when the driver offers it).
    Fast,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scaling {
    /// The frame's 16:9 shape kept (black bars where the window differs).
    Fit,
    Stretch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Smooth,
    Sharp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameCap {
    /// The game's own limit (its flip rate: 30 fps in play).
    Game,
    /// The game's own 60 fps mode (its `TargetFramesPerSeconds` ConVar set
    /// to FPS_60 at start: the title then flips at 60 Hz in play).
    Fps60,
    /// The game's unlocked mode (FPS_Unlocked) and no limit of the port's.
    Off,
}

/// The frame-rate limit of the native renderer (`frame_limit`); the game runs in its unlocked mode under it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameLimit {
    /// No limit (V-Sync, where it is on, still waits for the display).
    None,
    /// The display's own refresh rate.
    Display,
    /// So many frames a second (20 to 1000).
    Fps(u32),
}

/// The system language the game is told (`system_code`, the first variant's
/// code). This game keeps every language's menu and subtitle text in its pak
/// archives (`text/**/<name>.<lang>.ctxt`; also cs, el, th, which system
/// codes 23 and 27 did not select: English shown), and a language setting of
/// its own (asked at its first start, Settings > Language): with it saved,
/// the system language changes nothing -- german (code 4), czech and thai
/// each showed the English menu (runs 20261027-150708, -150922, -151137).
/// The picture's shape: the display's own, or a fixed ratio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aspect {
    Display,
    R16x9,
    R16x10,
    R21x9,
    R32x9,
}

impl Aspect {
    pub const ALL: [Aspect; 5] = [Aspect::Display, Aspect::R16x9, Aspect::R16x10, Aspect::R21x9, Aspect::R32x9];

    pub fn key(self) -> &'static str {
        match self {
            Aspect::Display => "display",
            Aspect::R16x9 => "16:9",
            Aspect::R16x10 => "16:10",
            Aspect::R21x9 => "21:9",
            Aspect::R32x9 => "32:9",
        }
    }

    /// The shape as width:height (None: the display's own).
    pub fn ratio(self) -> Option<(u32, u32)> {
        match self {
            Aspect::Display => None,
            Aspect::R16x9 => Some((16, 9)),
            Aspect::R16x10 => Some((16, 10)),
            Aspect::R21x9 => Some((64, 27)),
            Aspect::R32x9 => Some((32, 9)),
        }
    }
}

/// Anti-aliasing: the game's own temporal AA, or an upscaler's at the same
/// render resolution (image quality, not frame rate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AntiAliasing {
    Game,
    Fsr,
    Dlss,
    Xess,
}

impl AntiAliasing {
    pub const ALL: [AntiAliasing; 4] = [AntiAliasing::Game, AntiAliasing::Fsr, AntiAliasing::Dlss, AntiAliasing::Xess];

    pub fn key(self) -> &'static str {
        match self {
            AntiAliasing::Game => "game",
            AntiAliasing::Fsr => "fsr",
            AntiAliasing::Dlss => "dlss",
            AntiAliasing::Xess => "xess",
        }
    }
}

/// Upscaling: the game renders below the output size and the anti-aliasing
/// choice brings the picture up (DLSS, FSR or XeSS; the game's own TAA: its
/// own smooth scaling), the HUD and menus drawn at the output size. Native:
/// the render size is the output size (DLAA, FSR and XeSS Native AA).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Upscaling {
    Native,
    UltraQuality,
    Quality,
    Balanced,
    Performance,
    UltraPerformance,
}

impl Upscaling {
    pub const ALL: [Upscaling; 6] = [Upscaling::Native, Upscaling::UltraQuality, Upscaling::Quality, Upscaling::Balanced, Upscaling::Performance, Upscaling::UltraPerformance];

    pub fn key(self) -> &'static str {
        match self {
            Upscaling::Native => "native",
            Upscaling::UltraQuality => "ultra_quality",
            Upscaling::Quality => "quality",
            Upscaling::Balanced => "balanced",
            Upscaling::Performance => "performance",
            Upscaling::UltraPerformance => "ultra_performance",
        }
    }

    /// The render size's fraction of the output size, per side (the
    /// vendors' common ratios: 1.3x, 1.5x, 1.72x, 2x and 3x).
    pub fn scale(self) -> f32 {
        match self {
            Upscaling::Native => 1.0,
            Upscaling::UltraQuality => 0.77,
            Upscaling::Quality => 0.667,
            Upscaling::Balanced => 0.58,
            Upscaling::Performance => 0.5,
            Upscaling::UltraPerformance => 0.333,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Upscaling::Native => "Native",
            Upscaling::UltraQuality => "Ultra Quality",
            Upscaling::Quality => "Quality",
            Upscaling::Balanced => "Balanced",
            Upscaling::Performance => "Performance",
            Upscaling::UltraPerformance => "Ultra Performance",
        }
    }
}

/// A quality level of the game's own settings: below the PS4's, the PS4's,
/// or above it (`detail`, `shadows`; the runtime's `quality` turns them into
/// the title's console variables).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quality {
    Low,
    Ps4,
    High,
    Ultra,
}

impl Quality {
    pub const ALL: [Quality; 4] = [Quality::Low, Quality::Ps4, Quality::High, Quality::Ultra];

    pub fn key(self) -> &'static str {
        match self {
            Quality::Low => "low",
            Quality::Ps4 => "ps4",
            Quality::High => "high",
            Quality::Ultra => "ultra",
        }
    }
}

/// How wide the HUD spreads on screens wider than 16:9.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HudWidth {
    /// As on a 16:9 screen, where the menus are.
    Game,
    R21x9,
    Full,
}

impl HudWidth {
    pub const ALL: [HudWidth; 3] = [HudWidth::Game, HudWidth::R21x9, HudWidth::Full];

    pub fn key(self) -> &'static str {
        match self {
            HudWidth::Game => "16:9",
            HudWidth::R21x9 => "21:9",
            HudWidth::Full => "full",
        }
    }
}

/// The black bars above and below cutscenes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bars {
    /// As the game has them, but none where the picture is as wide already.
    Auto,
    On,
    Off,
}

impl Bars {
    pub const ALL: [Bars; 3] = [Bars::Auto, Bars::On, Bars::Off];

    pub fn key(self) -> &'static str {
        match self {
            Bars::Auto => "auto",
            Bars::On => "on",
            Bars::Off => "off",
        }
    }
}

/// Sizes of the HUD and the menus (percent of the game's), and how much of the picture stays free at each edge (percent).
pub const UI_SIZE: std::ops::RangeInclusive<u32> = 50..=150;
pub const EDGE_MAX: u32 = 10;

/// The sizes offered for the sun's shadow maps.
pub const SHADOW_MAPS: [u32; 3] = [1024, 2048, 4096];

/// Field of view range (percent of the game's).
pub const FOV_MIN: u32 = 50;
pub const FOV_MAX: u32 = 150;
/// How far the camera may stand off, percent of the game's.
pub const CAMERA_DISTANCE: std::ops::RangeInclusive<u32> = 70..=200;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Language {
    English,
    Spanish,
    French,
    Portuguese,
    German,
    Italian,
    Dutch,
    Russian,
    Polish,
    Finnish,
    Swedish,
    Danish,
    Norwegian,
    Turkish,
    Arabic,
    Japanese,
    Korean,
    ChineseTraditional,
    ChineseSimplified,
}

impl Language {
    pub const ALL: [Language; 19] = [
        Language::English,
        Language::Spanish,
        Language::French,
        Language::Portuguese,
        Language::German,
        Language::Italian,
        Language::Dutch,
        Language::Russian,
        Language::Polish,
        Language::Finnish,
        Language::Swedish,
        Language::Danish,
        Language::Norwegian,
        Language::Turkish,
        Language::Arabic,
        Language::Japanese,
        Language::Korean,
        Language::ChineseTraditional,
        Language::ChineseSimplified,
    ];

    /// The settings.txt value.
    pub fn key(self) -> &'static str {
        match self {
            Language::English => "english",
            Language::Spanish => "spanish",
            Language::French => "french",
            Language::Portuguese => "portuguese",
            Language::German => "german",
            Language::Italian => "italian",
            Language::Dutch => "dutch",
            Language::Russian => "russian",
            Language::Polish => "polish",
            Language::Finnish => "finnish",
            Language::Swedish => "swedish",
            Language::Danish => "danish",
            Language::Norwegian => "norwegian",
            Language::Turkish => "turkish",
            Language::Arabic => "arabic",
            Language::Japanese => "japanese",
            Language::Korean => "korean",
            Language::ChineseTraditional => "chinese-traditional",
            Language::ChineseSimplified => "chinese-simplified",
        }
    }

    /// The language's variants, preferred first: the console's system-language
    /// code and a three-letter code naming it (`variant_label`).
    pub fn variants(self) -> &'static [(i32, &'static str)] {
        match self {
            Language::English => &[(1, "enu"), (18, "ene")],
            Language::Spanish => &[(20, "esl"), (3, "ess")],
            Language::French => &[(22, "frc"), (2, "frf")],
            Language::Portuguese => &[(17, "ptb"), (7, "ptp")],
            Language::German => &[(4, "ger")],
            Language::Italian => &[(5, "ita")],
            Language::Dutch => &[(6, "dut")],
            Language::Russian => &[(8, "rus")],
            Language::Polish => &[(16, "pol")],
            Language::Finnish => &[(12, "fin")],
            Language::Swedish => &[(13, "swe")],
            Language::Danish => &[(14, "dan")],
            Language::Norwegian => &[(15, "nor")],
            Language::Turkish => &[(19, "tur")],
            Language::Arabic => &[(21, "ara")],
            Language::Japanese => &[(0, "jpn")],
            Language::Korean => &[(9, "kor")],
            Language::ChineseTraditional => &[(10, "zht")],
            Language::ChineseSimplified => &[(11, "zhc")],
        }
    }

    /// The name shown to players, in that language (its preferred variant).
    pub fn label(self) -> &'static str {
        variant_label(self.variants()[0].1)
    }

    /// The console's system-language code of the preferred variant.
    pub fn system_code(self) -> i32 {
        self.variants()[0].0
    }
}

/// The name of a language variant (archive code), in that language.
pub fn variant_label(code: &str) -> &'static str {
    match code {
        "enu" => "English",
        "ene" => "English (UK)",
        "esl" => "Español (Latinoamérica)",
        "ess" => "Español (España)",
        "frc" => "Français (Canada)",
        "frf" => "Français",
        "ptb" => "Português (Brasil)",
        "ptp" => "Português (Portugal)",
        "ger" => "Deutsch",
        "ita" => "Italiano",
        "dut" => "Nederlands",
        "rus" => "Русский",
        "pol" => "Polski",
        "fin" => "Suomi",
        "swe" => "Svenska",
        "dan" => "Dansk",
        "nor" => "Norsk",
        "tur" => "Türkçe",
        "ara" => "العربية",
        "jpn" => "日本語",
        "kor" => "한국어",
        "zht" => "繁體中文",
        "zhc" => "简体中文",
        _ => "?",
    }
}

/// What a frame does with an effect whose shader is still being compiled
/// (the first time the game shows it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NewShaders {
    /// Waits for the compile: the game pauses for a moment.
    Wait,
    /// Draws the frame without that effect until its shader is ready: no
    /// pause, the effect may be missing for a moment. (Only effects that
    /// change nothing the game reads back: the rest are waited for.)
    Skip,
}

/// The audio's channels: as many as the sound device has (auto), or always
/// stereo, 5.1 or 7.1 (then fitted to the device's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioChannels {
    Auto,
    Stereo,
    Six,
    Surround,
}

impl AudioChannels {
    pub fn key(self) -> &'static str {
        match self {
            AudioChannels::Auto => "auto",
            AudioChannels::Stereo => "stereo",
            AudioChannels::Six => "5.1",
            AudioChannels::Surround => "7.1",
        }
    }
}

/// The on-screen button prompts: those of the device in use (auto), or
/// always one kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ButtonPrompts {
    Auto,
    /// A PlayStation controller's, as the game has them.
    Controller,
    Xbox,
    Keyboard,
}

impl ButtonPrompts {
    pub fn key(self) -> &'static str {
        match self {
            ButtonPrompts::Auto => "auto",
            ButtonPrompts::Controller => "playstation",
            ButtonPrompts::Xbox => "xbox",
            ButtonPrompts::Keyboard => "keyboard",
        }
    }
}

/// Lower input lag: the game's next frame starts only as the GPU is ready
/// for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LowLatency {
    Off,
    /// The port's own way, on every card.
    On,
    /// NVIDIA's Reflex (elsewhere as On).
    Reflex,
    /// Reflex, and the GPU's clocks kept up (elsewhere as On).
    Boost,
}

impl LowLatency {
    pub fn key(self) -> &'static str {
        match self {
            LowLatency::Off => "off",
            LowLatency::On => "on",
            LowLatency::Reflex => "reflex",
            LowLatency::Boost => "boost",
        }
    }
}

/// Render resolutions accepted (widths past 3840 for ultrawide shapes).
pub const RENDER_MIN: (u32, u32) = (640, 360);
pub const RENDER_MAX: (u32, u32) = (7680, 2160);

pub fn render_size_ok((w, h): (u32, u32)) -> bool {
    (RENDER_MIN.0..=RENDER_MAX.0).contains(&w) && (RENDER_MIN.1..=RENDER_MAX.1).contains(&h)
}

/// Sizes of the game's budget for textures, MiB; its own is the last.
pub const TEXTURE_MEMORY: std::ops::RangeInclusive<u32> = 384..=5120;

/// How much larger than the display the picture may be drawn (percent, `render_scale`), as far as RENDER_MAX lets it.
pub const RENDER_SCALE_MAX: u32 = 200;
/// The largest of those that still changes something on a display so high.
pub fn render_scale_max(h: u32) -> u32 {
    (RENDER_MAX.1 * 100 / h.max(1)).clamp(100, RENDER_SCALE_MAX)
}

/// The render size below `output` by `scale` (an upscaling mode): its width
/// a multiple of 16 and its height even, the output's shape kept, within the
/// accepted range.
pub fn scaled_render_size(output: (u32, u32), scale: f32) -> (u32, u32) {
    let w = ((output.0 as f32 * scale).round() as u32 & !15).clamp(RENDER_MIN.0, output.0.max(RENDER_MIN.0));
    let h = (((w as u64 * output.1 as u64) / output.0.max(1) as u64) as u32 & !1).clamp(RENDER_MIN.1, output.1.max(RENDER_MIN.1));
    (w, h)
}

/// The render size for a display area (`render_resolution = display`): the
/// largest 16:9 size inside it in the accepted range, its width a multiple
/// of 16 and its height even (as in all the game's own display modes).
pub fn render_size_for(w: u32, h: u32) -> (u32, u32) {
    render_size_shaped(w, h, Some((16, 9)))
}

/// The largest size of the shape `ratio` (width:height; None: the area's own)
/// inside a display area and the accepted range, its width a multiple of 16
/// and its height even.
pub fn render_size_shaped(w: u32, h: u32, ratio: Option<(u32, u32)>) -> (u32, u32) {
    let (rn, rd) = ratio.unwrap_or((w.max(1), h.max(1)));
    let (w, h) = (w.min(RENDER_MAX.0) as u64, h.min(RENDER_MAX.1) as u64);
    let (rn, rd) = (rn as u64, rd as u64);
    let (fw, fh) = if w * rd <= h * rn { (w, w * rd / rn) } else { (h * rn / rd, h) };
    let fw = (fw as u32 & !15).max(RENDER_MIN.0);
    let fh = if ratio.is_some() { ((fw as u64 * rd / rn) as u32) & !1 } else { fh as u32 & !1 };
    (fw, fh.max(RENDER_MIN.1))
}

/// The windowed client size on a monitor with work area `work`: the
/// configured size (within the work area), else the largest 16:9 size
/// within 3/4 of the work area (exactly 16:9, width a multiple of 32: the
/// display render size is then the window's).
pub fn window_size(s: &Settings, work: (u32, u32)) -> (u32, u32) {
    let (ww, wh) = work;
    if s.window_width >= 320 && s.window_height >= 180 {
        return (s.window_width.min(ww), s.window_height.min(wh));
    }
    let w = ((ww as u64 * 3 / 4).min(wh as u64 * 3 / 4 * 16 / 9) as u32).max(320) & !31;
    (w, w * 9 / 16)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub display_mode: DisplayMode,
    /// "primary" or a monitor's device name (`\\.\DISPLAY2`).
    pub monitor: String,
    /// Windowed client size; 0 = automatic.
    pub window_width: u32,
    pub window_height: u32,
    /// Exclusive fullscreen mode; None = the monitor's current mode.
    pub resolution: Option<(u32, u32)>,
    /// Exclusive fullscreen refresh rate in Hz; 0 = the current one.
    pub refresh_rate: u32,
    /// The size the game renders at; None = the display's (16:9 inside the
    /// fullscreen mode, the monitor, or the window's client area).
    pub render_resolution: Option<(u32, u32)>,
    /// With `render_resolution = display`: the picture drawn so much larger and brought down to it (percent, 100-RENDER_SCALE_MAX).
    pub render_scale: u32,
    pub vsync: VSync,
    pub scaling: Scaling,
    pub filter: Filter,
    pub frame_cap: FrameCap,
    pub frame_limit: FrameLimit,
    /// The performance overlay in a corner of the picture (native renderer): frame rate, 1 % low, frame time, load.
    pub perf_overlay: bool,
    /// Pictures between the game's own frames where there is room for them (native renderer).
    pub in_between_frames: bool,
    pub new_shaders: NewShaders,
    pub low_latency: LowLatency,
    pub button_prompts: ButtonPrompts,
    pub audio_channels: AudioChannels,
    /// The sound device by its name, or "auto": the system's own choice, followed when that changes.
    pub audio_device: String,
    /// Silent while another window is in front; the whole game waiting then.
    pub mute_unfocused: bool,
    pub pause_unfocused: bool,
    /// Sharpening of the finished frame, 0-100 (0: off).
    pub sharpening: u32,
    /// HDR10 output where the display is in HDR mode (Windows' HDR on).
    pub hdr: bool,
    /// HDR10 output: the game's white in nits.
    pub hdr_white: u32,
    /// Threads that record the graphics queue's long runs of draws beside
    /// its own (0 off, up to 4; None: auto, by the logical processor count).
    pub recording_threads: Option<u32>,
    /// "auto" or part of a GPU's name (or its index in the device list).
    pub gpu: String,
    /// Master volume 0-100.
    pub volume: u32,
    pub aspect: Aspect,
    /// Field of view, percent of the game's (FOV_MIN-FOV_MAX).
    pub field_of_view: u32,
    /// How far the camera stands off who it follows, percent of the game's (CAMERA_DISTANCE).
    pub camera_distance: u32,
    /// The HUD's and the menus' size, percent of the game's (UI_SIZE).
    pub hud_size: u32,
    pub menu_size: u32,
    /// How far both stay from the picture's edges, percent of it (0-EDGE_MAX).
    pub edge_distance: u32,
    pub hud_width: HudWidth,
    pub cutscene_bars: Bars,
    pub motion_blur: bool,
    pub film_grain: bool,
    pub depth_of_field: bool,
    pub bloom: bool,
    pub anti_aliasing: AntiAliasing,
    /// Rendering below the output size, brought up by `anti_aliasing`.
    pub upscaling: Upscaling,
    /// Anisotropic filtering forced on the game's textures: 2-16, 0 the game's own.
    pub texture_filtering: u32,
    /// Video memory the game's textures may take, MiB (0: by the card, TEXTURE_MEMORY).
    pub texture_memory: u32,
    /// Level of detail: how far finer models and textures reach.
    pub detail: Quality,
    /// Sun shadows: how far they reach.
    pub shadows: Quality,
    /// Points a side of each of the sun's shadow maps (SHADOW_MAPS; the game's: 1024). From the next start.
    pub shadow_maps: u32,
    /// How far grass and small plants grow in view.
    pub foliage: Quality,
    /// Hidden trophies' names and details shown before they are unlocked.
    pub hidden_trophies: bool,
    /// The logos at the start skipped (the title's `+skipSplash=1`).
    pub skip_logos: bool,
    /// Timestamped copies of the saves the game writes.
    pub save_backups: bool,
    /// Where `saves` and `save-backups` live; None: the user folder.
    pub save_dir: Option<PathBuf>,
    pub language: Language,
    pub game_dir: Option<PathBuf>,
    pub update_dir: Option<PathBuf>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            display_mode: DisplayMode::Windowed,
            monitor: "primary".into(),
            window_width: 0,
            window_height: 0,
            resolution: None,
            refresh_rate: 0,
            render_resolution: None,
            render_scale: 100,
            vsync: VSync::On,
            scaling: Scaling::Fit,
            filter: Filter::Smooth,
            frame_cap: FrameCap::Game,
            frame_limit: FrameLimit::Display,
            perf_overlay: false,
            in_between_frames: false,
            // (Skip: on a first play, waiting for each new effect's compile
            // made a walk at Valus present 42 frames in 75 s against 139 --
            // run 20261102-023511.)
            new_shaders: NewShaders::Skip,
            low_latency: LowLatency::Off,
            button_prompts: ButtonPrompts::Auto,
            audio_channels: AudioChannels::Auto,
            audio_device: "auto".into(),
            mute_unfocused: false,
            pause_unfocused: false,
            sharpening: 0,
            hdr: true,
            hdr_white: 200,
            // (auto, as a first start chooses: `auto::choose`.)
            recording_threads: None,
            gpu: "auto".into(),
            volume: 100,
            aspect: Aspect::Display,
            field_of_view: 100,
            camera_distance: 100,
            hud_size: 100,
            menu_size: 100,
            edge_distance: 0,
            hud_width: HudWidth::Game,
            cutscene_bars: Bars::Auto,
            motion_blur: true,
            film_grain: true,
            depth_of_field: true,
            bloom: true,
            anti_aliasing: AntiAliasing::Game,
            upscaling: Upscaling::Native,
            texture_filtering: 0,
            texture_memory: 0,
            detail: Quality::Ps4,
            shadows: Quality::Ps4,
            shadow_maps: 1024,
            foliage: Quality::Ps4,
            hidden_trophies: false,
            skip_logos: false,
            save_backups: true,
            save_dir: None,
            language: Language::English,
            game_dir: None,
            update_dir: None,
        }
    }
}

/// The commented file written on first use.
pub const TEMPLATE: &str = "\
# Shadow of the Colossus (sotc): display and game settings. Edit this file
# with any text editor; changes apply the next time the game starts. Delete
# the file to get the defaults back.

# windowed, borderless (the whole monitor, no mode change) or fullscreen
# (exclusive: the monitor switches to `resolution` and `refresh_rate`).
# Alt+Enter or F11 switches between windowed and full screen while playing.
display_mode = windowed
# primary, or a monitor's device name such as \\\\.\\DISPLAY2.
monitor = primary
# Window client size in pixels; 0 = automatic (16:9, about 3/4 of the screen).
window_width = 0
window_height = 0
# Exclusive fullscreen: WIDTHxHEIGHT and Hz, or desktop (the current mode).
resolution = desktop
refresh_rate = desktop
# The resolution the game renders at (set when it starts): display = the
# screen's (the fullscreen resolution, the monitor's for borderless, the
# window's size for windowed; 16:9 within it), or WIDTHxHEIGHT, e.g.
# 1280x720 (faster) or 3840x2160 (sharper, slower).
render_resolution = display
# With render_resolution = display: how much larger than the screen the picture
# is drawn before it is brought down to it, percent (100-200, up to 2160 lines):
# the smoothest edges, for strong graphics cards. Below the screen's size:
# upscaling.
render_scale = 100
# on (no tearing), off (lowest latency, may tear) or fast (no tearing, no
# waiting; where the driver offers it).
vsync = on
# Where the window's size differs from the rendered frame's: fit keeps the
# frame's 16:9 shape (black bars where the window's shape differs), stretch
# fills the window.
scaling = fit
# smooth (bilinear) or sharp (nearest pixel) scaling.
filter = smooth
# game = the game's own frame-rate limit (30 fps in play); 60 = the game's
# own 60 fps mode (as on a PS4 Pro), meant for machines that draw 60 frames
# a second; off = the game's unlocked mode, no limit. The game keeps
# real-time speed while it draws at least 10 frames a second.
frame_cap = game
# The native renderer's limit (the game runs in its unlocked mode and keeps its
# speed at any rate): display = the display's refresh rate; none = no limit;
# or a number of frames a second, 20 to 1000.
frame_limit = display
# The performance overlay (native renderer): on = frames a second, the 1 % low,
# the frame time and the processor's and the graphics card's load in the top
# left corner; off = none.
perf_overlay = off
# In-between frames (native renderer): on = between two frames of the game's the
# port draws the scene again for moments on the way from one to the next, as
# many as the display and the graphics card have room for: smoother motion where
# the processor is what limits the frame rate; the game itself goes on at its
# own rate. off = none.
in_between_frames = off
# The first time the game shows an effect, its shader is compiled: skip =
# the frame is drawn without that effect meanwhile (no pause, the effect may
# be missing for a moment; effects whose results the game reads are always
# waited for); wait = the game pauses until it is ready. On a first play every
# new place has many such effects, and waiting turns walking into seconds-long
# pauses; once compiled they come from the graphics driver's cache in about a
# millisecond and the two settings play alike.
new_shaders = skip
# Lower input lag: the game begins each frame only as the graphics card is
# ready for it: off, on (the port's own way, on every card), reflex (NVIDIA's)
# or boost (reflex, with the card's clock kept up).
low_latency = off
# The on-screen button prompts: auto (those of the device in use: keys and
# mouse buttons, an Xbox controller's or a PlayStation one's buttons), or
# always one kind: playstation, xbox or keyboard.
button_prompts = auto
# The audio's channels: auto (as many as the sound device has: 7.1, 5.1 or
# stereo), stereo, 5.1 or 7.1 (fitted to the device's).
audio_channels = auto
# The sound device: auto (the system's own choice, followed when it changes)
# or a device by its name or a part of it.
audio_device = auto
# While another window is in front: no sound; the whole game waits.
mute_unfocused = off
pause_unfocused = off
# Sharpening of the finished picture (contrast-adaptive, as AMD's CAS), 0-100;
# 0 = off.
sharpening = 0
# HDR displays: auto (a real HDR10 picture while Windows' HDR is on for the
# display; else as SDR) or off (SDR, which Windows shows dimmer with HDR on).
hdr = auto
# HDR10: how bright the game's white is, in nits (80-1000; 200 suits most
# HDR monitors' SDR brightness).
hdr_white = 200
# Extra threads recording the game's long runs of draws beside the main one
# (0-4 or auto; 0 = off). Same picture either way; they need free processor
# cores. auto = 4 with 20 or more logical processors, 2 with 12 or more,
# else 0: on a 6-core/12-thread laptop with nothing else running, two made
# the heaviest scene's frames ~12% shorter and others level (while another
# game ran there they had made frames 7-16% longer); on a 12-core/24-thread
# desktop four beat two by up to ~12% where the game draws most.
recording_threads = auto
# auto (a discrete GPU first) or part of the graphics card's name.
gpu = auto
# Master volume, 0-100.
volume = 100
# The picture's shape: display (the display's own) or 16:9, 16:10, 21:9, 32:9.
aspect_ratio = display
# Field of view, percent of the game's (50-150).
field_of_view = 100
# How far the camera stands off Wander and Agro, percent of the game's (70-200).
camera_distance = 100
# The size of the HUD and of the menus, percent of the game's (50-150), and how
# much of the picture stays free of them at each edge, percent of it (0-10).
hud_size = 100
menu_size = 100
edge_distance = 0
# How wide the HUD spreads on screens wider than 16:9: 16:9 (where the menus
# are), 21:9 or full.
hud_width = 16:9
# The black bars above and below cutscenes: auto (as the game has them, but none
# on screens as wide as what they leave), on or off.
cutscene_bars = auto
# The game's effects, on or off.
motion_blur = on
film_grain = on
depth_of_field = on
bloom = on
# Anti-aliasing: game (its own temporal AA), fsr (AMD FSR), dlss (NVIDIA
# DLSS; needs an RTX card and NVIDIA's nvngx_dlss.dll in the upscalers
# folder) or xess (Intel XeSS).
anti_aliasing = game
# Upscaling (set when the game starts): native (the game renders at the
# output size: DLAA, FSR Native AA, XeSS Native AA) or below it, brought up
# by the anti-aliasing choice -- ultra_quality (77% per side), quality (67%),
# balanced (58%), performance (50%) or ultra_performance (33%). Faster, a
# little softer; the menus and HUD stay sharp. With the game's TAA: its own
# smooth scaling.
upscaling = native
# Texture filtering: game (as on the PS4) or 2x, 4x, 8x, 16x anisotropic
# filtering (sharper textures at an angle; 16x costs a little GPU time).
texture_filtering = game
# Video memory the game's textures may take: auto (by the graphics card and what
# else uses it), or MiB (384-5120, the game's own).
texture_memory = auto
# Level of detail and shadows: low (below the PS4), ps4, high or ultra (above it:
# finer models further away; shadows further and sharper -- more GPU time).
detail = ps4
shadows = ps4
# How sharp the sun's shadows are: 1024 (as on the PS4), 2048 or 4096 points a
# side of each of their maps (from the next start), and how far grass and small
# plants grow in view: low, ps4, high or ultra.
shadow_maps = 1024
foliage = ps4
# Achievements: the names and details of hidden trophies before they are
# unlocked -- hide (as on the PS4) or show.
hidden_trophies = hide
# The logos at the start (SIE, JAPAN Studio, Bluepoint): show or skip.
intro_logos = show
# Copies of the saves the game writes, with their date and time, in
# save-backups beside the saves (the newest 20 kept): on or off.
save_backups = on
# The folder holding the saves and save-backups: empty = the user folder.
save_dir =
# The console language the game is told. The game keeps a language setting
# of its own (asked at its first start; Settings > Language in its main
# menu), which decides once it exists. english, spanish, french, portuguese,
# german, italian, dutch, russian, polish, finnish, swedish, danish,
# norwegian, turkish, arabic, japanese, korean, chinese-traditional or
# chinese-simplified.
language = english
# The game folders: empty = the copy sotc-prep prepared.
game_dir =
update_dir =
";

impl Settings {
    /// Settings from a file's text over the defaults, with a message per
    /// line that could not be used.
    pub fn parse(text: &str) -> (Settings, Vec<String>) {
        Self::from_kv(&KvFile::parse(text))
    }

    pub fn from_kv(f: &KvFile) -> (Settings, Vec<String>) {
        let mut s = Settings::default();
        let mut errs = Vec::new();
        for (_, k, raw) in f.entries() {
            // (Paths are taken as written: they may contain '#'.)
            let v = if k.ends_with("_dir") || k == "monitor" || k == "audio_device" { raw } else { strip_comment(raw) };
            let lv = v.to_ascii_lowercase();
            let bad = |what: &str| format!("settings.txt: '{k} = {v}': want {what}");
            let num = |v: &str| v.parse::<u32>().ok();
            match k.as_str() {
                "display_mode" => match lv.as_str() {
                    "windowed" | "window" => s.display_mode = DisplayMode::Windowed,
                    "borderless" => s.display_mode = DisplayMode::Borderless,
                    "fullscreen" | "exclusive" => s.display_mode = DisplayMode::Fullscreen,
                    _ => errs.push(bad("windowed, borderless or fullscreen")),
                },
                "monitor" => s.monitor = if v.is_empty() { "primary".into() } else { v.to_string() },
                "window_width" => match num(v) {
                    Some(n) => s.window_width = n,
                    None => errs.push(bad("a number of pixels")),
                },
                "window_height" => match num(v) {
                    Some(n) => s.window_height = n,
                    None => errs.push(bad("a number of pixels")),
                },
                "resolution" => {
                    if lv == "desktop" || lv.is_empty() {
                        s.resolution = None;
                    } else {
                        match lv.split_once('x').and_then(|(w, h)| Some((num(w.trim())?, num(h.trim())?))).filter(|&(w, h)| w >= 320 && h >= 200) {
                            Some(r) => s.resolution = Some(r),
                            None => errs.push(bad("WIDTHxHEIGHT or desktop")),
                        }
                    }
                }
                "refresh_rate" => {
                    if lv == "desktop" || lv.is_empty() {
                        s.refresh_rate = 0;
                    } else {
                        match num(lv.trim_end_matches("hz").trim()) {
                            Some(n) => s.refresh_rate = n,
                            None => errs.push(bad("a rate in Hz or desktop")),
                        }
                    }
                }
                "render_resolution" => {
                    if lv == "display" || lv == "auto" || lv.is_empty() {
                        s.render_resolution = None;
                    } else {
                        match lv.split_once('x').and_then(|(w, h)| Some((num(w.trim())?, num(h.trim())?))).filter(|&r| render_size_ok(r)) {
                            Some(r) => s.render_resolution = Some(r),
                            None => errs.push(bad(&format!(
                                "WIDTHxHEIGHT ({}x{} to {}x{}) or display",
                                RENDER_MIN.0, RENDER_MIN.1, RENDER_MAX.0, RENDER_MAX.1
                            ))),
                        }
                    }
                }
                "render_scale" => match num(lv.trim_end_matches('%').trim()).filter(|n| (100..=RENDER_SCALE_MAX).contains(n)) {
                    Some(n) => s.render_scale = n,
                    None => errs.push(bad(&format!("100-{RENDER_SCALE_MAX}"))),
                },
                "vsync" => match lv.as_str() {
                    "on" | "fifo" => s.vsync = VSync::On,
                    "off" | "immediate" => s.vsync = VSync::Off,
                    "fast" | "mailbox" => s.vsync = VSync::Fast,
                    _ => errs.push(bad("on, off or fast")),
                },
                "scaling" => match lv.as_str() {
                    "fit" => s.scaling = Scaling::Fit,
                    "stretch" => s.scaling = Scaling::Stretch,
                    _ => errs.push(bad("fit or stretch")),
                },
                "filter" => match lv.as_str() {
                    "smooth" | "linear" => s.filter = Filter::Smooth,
                    "sharp" | "nearest" => s.filter = Filter::Sharp,
                    _ => errs.push(bad("smooth or sharp")),
                },
                "frame_cap" => match lv.as_str() {
                    "game" | "30" => s.frame_cap = FrameCap::Game,
                    "60" => s.frame_cap = FrameCap::Fps60,
                    "off" | "uncapped" | "0" => s.frame_cap = FrameCap::Off,
                    _ => errs.push(bad("game, 60 or off")),
                },
                "frame_limit" => match lv.as_str() {
                    "none" | "off" | "0" | "unlimited" => s.frame_limit = FrameLimit::None,
                    "display" | "screen" | "refresh" => s.frame_limit = FrameLimit::Display,
                    v => match num(v.trim_end_matches("fps").trim()).filter(|n| (20..=1000).contains(n)) {
                        Some(n) => s.frame_limit = FrameLimit::Fps(n),
                        None => errs.push(bad("display, none or 20 to 1000")),
                    },
                },
                "new_shaders" => match lv.as_str() {
                    "wait" => s.new_shaders = NewShaders::Wait,
                    "skip" => s.new_shaders = NewShaders::Skip,
                    _ => errs.push(bad("wait or skip")),
                },
                "sharpening" => match num(lv.trim_end_matches('%').trim()).filter(|&n| n <= 100) {
                    Some(n) => s.sharpening = n,
                    None => errs.push(bad("0-100")),
                },
                "in_between_frames" => match lv.as_str() {
                    "on" | "yes" | "1" => s.in_between_frames = true,
                    "off" | "no" | "0" => s.in_between_frames = false,
                    _ => errs.push(bad("on or off")),
                },
                "perf_overlay" => match lv.as_str() {
                    "on" | "yes" | "1" => s.perf_overlay = true,
                    "off" | "no" | "0" => s.perf_overlay = false,
                    _ => errs.push(bad("on or off")),
                },
                "hdr" => match lv.as_str() {
                    "auto" | "on" => s.hdr = true,
                    "off" => s.hdr = false,
                    _ => errs.push(bad("auto or off")),
                },
                "hdr_white" => match num(lv.trim_end_matches("nits").trim()).filter(|n| (80..=1000).contains(n)) {
                    Some(n) => s.hdr_white = n,
                    None => errs.push(bad("80-1000 (nits)")),
                },
                "audio_channels" => match lv.as_str() {
                    "auto" => s.audio_channels = AudioChannels::Auto,
                    "stereo" | "2.0" => s.audio_channels = AudioChannels::Stereo,
                    "5.1" => s.audio_channels = AudioChannels::Six,
                    "7.1" | "surround" => s.audio_channels = AudioChannels::Surround,
                    _ => errs.push(bad("auto, stereo, 5.1 or 7.1")),
                },
                "audio_device" => s.audio_device = if v.is_empty() || lv == "default" { "auto".into() } else { v.to_string() },
                "mute_unfocused" | "pause_unfocused" => match lv.as_str() {
                    "on" | "off" if k == "mute_unfocused" => s.mute_unfocused = lv == "on",
                    "on" | "off" => s.pause_unfocused = lv == "on",
                    _ => errs.push(bad("on or off")),
                },
                "button_prompts" => match lv.as_str() {
                    "auto" => s.button_prompts = ButtonPrompts::Auto,
                    "playstation" | "controller" | "pad" => s.button_prompts = ButtonPrompts::Controller,
                    "xbox" => s.button_prompts = ButtonPrompts::Xbox,
                    "keyboard" | "kbm" => s.button_prompts = ButtonPrompts::Keyboard,
                    _ => errs.push(bad("auto, playstation, xbox or keyboard")),
                },
                "low_latency" => match lv.as_str() {
                    "off" => s.low_latency = LowLatency::Off,
                    "on" => s.low_latency = LowLatency::On,
                    "reflex" => s.low_latency = LowLatency::Reflex,
                    "boost" => s.low_latency = LowLatency::Boost,
                    _ => errs.push(bad("off, on, reflex or boost")),
                },
                "recording_threads" => match num(v).filter(|&n| n <= 4) {
                    _ if lv == "auto" || lv.is_empty() => s.recording_threads = None,
                    Some(n) => s.recording_threads = Some(n),
                    None => errs.push(bad("auto or 0-4")),
                },
                "gpu" => s.gpu = if v.is_empty() { "auto".into() } else { v.to_string() },
                "volume" => match num(v).filter(|&n| n <= 100) {
                    Some(n) => s.volume = n,
                    None => errs.push(bad("0-100")),
                },
                "aspect_ratio" => match Aspect::ALL.iter().find(|a| a.key() == lv) {
                    Some(&a) => s.aspect = a,
                    None => errs.push(bad("display, 16:9, 16:10, 21:9 or 32:9")),
                },
                "field_of_view" => match num(lv.trim_end_matches('%').trim()).filter(|n| (FOV_MIN..=FOV_MAX).contains(n)) {
                    Some(n) => s.field_of_view = n,
                    None => errs.push(bad(&format!("{FOV_MIN}-{FOV_MAX}"))),
                },
                "camera_distance" => match num(lv.trim_end_matches('%').trim()).filter(|n| CAMERA_DISTANCE.contains(n)) {
                    Some(n) => s.camera_distance = n,
                    None => errs.push(bad(&format!("{}-{}", CAMERA_DISTANCE.start(), CAMERA_DISTANCE.end()))),
                },
                "hud_size" | "menu_size" => match num(lv.trim_end_matches('%').trim()).filter(|n| UI_SIZE.contains(n)) {
                    Some(n) => *(if k == "hud_size" { &mut s.hud_size } else { &mut s.menu_size }) = n,
                    None => errs.push(bad(&format!("{}-{}", UI_SIZE.start(), UI_SIZE.end()))),
                },
                "edge_distance" => match num(lv.trim_end_matches('%').trim()).filter(|n| *n <= EDGE_MAX) {
                    Some(n) => s.edge_distance = n,
                    None => errs.push(bad(&format!("0-{EDGE_MAX}"))),
                },
                "cutscene_bars" => match Bars::ALL.iter().find(|b| b.key() == lv) {
                    Some(&b) => s.cutscene_bars = b,
                    None => errs.push(bad("auto, on or off")),
                },
                "hud_width" => match HudWidth::ALL.iter().find(|w| w.key() == lv) {
                    Some(&w) => s.hud_width = w,
                    None => errs.push(bad("16:9, 21:9 or full")),
                },
                "motion_blur" | "film_grain" | "depth_of_field" | "bloom" => match lv.as_str() {
                    "on" | "off" => {
                        let on = lv == "on";
                        match k.as_str() {
                            "motion_blur" => s.motion_blur = on,
                            "film_grain" => s.film_grain = on,
                            "depth_of_field" => s.depth_of_field = on,
                            _ => s.bloom = on,
                        }
                    }
                    _ => errs.push(bad("on or off")),
                },
                "anti_aliasing" => match AntiAliasing::ALL.iter().find(|a| a.key() == lv) {
                    Some(&a) => s.anti_aliasing = a,
                    None => errs.push(bad("game, fsr, dlss or xess")),
                },
                "upscaling" => match Upscaling::ALL.iter().find(|u| u.key() == lv.replace(' ', "_")) {
                    Some(&u) => s.upscaling = u,
                    None => errs.push(bad("native, ultra_quality, quality, balanced, performance or ultra_performance")),
                },
                "save_backups" => match lv.as_str() {
                    "on" => s.save_backups = true,
                    "off" => s.save_backups = false,
                    _ => errs.push(bad("on or off")),
                },
                "intro_logos" => match lv.as_str() {
                    "show" | "on" => s.skip_logos = false,
                    "skip" | "off" => s.skip_logos = true,
                    _ => errs.push(bad("show or skip")),
                },
                "hidden_trophies" => match lv.as_str() {
                    "hide" | "hidden" | "off" => s.hidden_trophies = false,
                    "show" | "shown" | "on" => s.hidden_trophies = true,
                    _ => errs.push(bad("hide or show")),
                },
                "save_dir" => s.save_dir = (!v.is_empty()).then(|| PathBuf::from(v)),
                "shadow_maps" => match num(v).filter(|n| SHADOW_MAPS.contains(n)) {
                    Some(n) => s.shadow_maps = n,
                    None => errs.push(bad("1024, 2048 or 4096")),
                },
                "detail" | "shadows" | "foliage" => match Quality::ALL.iter().find(|q| q.key() == lv) {
                    Some(&q) if k == "detail" => s.detail = q,
                    Some(&q) if k == "foliage" => s.foliage = q,
                    Some(&q) => s.shadows = q,
                    None => errs.push(bad("low, ps4, high or ultra")),
                },
                "texture_memory" => match lv.as_str() {
                    "auto" | "0" => s.texture_memory = 0,
                    v => match num(v).filter(|n| TEXTURE_MEMORY.contains(n)) {
                        Some(n) => s.texture_memory = n,
                        None => errs.push(bad(&format!("auto or {}-{}", TEXTURE_MEMORY.start(), TEXTURE_MEMORY.end()))),
                    },
                },
                "texture_filtering" => match lv.trim_end_matches('x') {
                    "game" | "" => s.texture_filtering = 0,
                    n => match num(n).filter(|n| [2, 4, 8, 16].contains(n)) {
                        Some(n) => s.texture_filtering = n,
                        None => errs.push(bad("game, 2x, 4x, 8x or 16x")),
                    },
                },
                // (The first four also by their first two letters, as before.)
                "language" => match Language::ALL.iter().enumerate().find(|&(i, l)| l.key() == lv || (i < 4 && l.key()[..2] == lv)) {
                    Some((_, &l)) => s.language = l,
                    None => errs.push(bad("english, spanish, french, portuguese, german, italian, japanese, ... (the file's comment lists them)")),
                },
                "game_dir" => s.game_dir = (!v.is_empty()).then(|| PathBuf::from(v)),
                "update_dir" => s.update_dir = (!v.is_empty()).then(|| PathBuf::from(v)),
                // (The imported another launcher's setting, in files written
                // before it was dropped: ignored.)
                "close_launcher" => {}
                _ => errs.push(format!("settings.txt: unknown setting '{k}'")),
            }
        }
        (s, errs)
    }

    /// Loads `path` (the defaults if it does not exist yet).
    pub fn load(path: &Path) -> (Settings, Vec<String>) {
        match KvFile::load(path) {
            Ok(f) => Self::from_kv(&f),
            Err(e) => (Settings::default(), vec![format!("{}: {e}", path.display())]),
        }
    }

    /// Writes every setting into `f` (other lines kept).
    pub fn store(&self, f: &mut KvFile) {
        let mode = match self.display_mode {
            DisplayMode::Windowed => "windowed",
            DisplayMode::Borderless => "borderless",
            DisplayMode::Fullscreen => "fullscreen",
        };
        f.set("display_mode", mode);
        f.set("monitor", &self.monitor);
        f.set("window_width", &self.window_width.to_string());
        f.set("window_height", &self.window_height.to_string());
        f.set("resolution", &self.resolution.map_or("desktop".to_string(), |(w, h)| format!("{w}x{h}")));
        f.set("refresh_rate", &if self.refresh_rate == 0 { "desktop".to_string() } else { self.refresh_rate.to_string() });
        f.set("render_resolution", &self.render_resolution.map_or("display".to_string(), |(w, h)| format!("{w}x{h}")));
        f.set("render_scale", &self.render_scale.to_string());
        f.set("vsync", match self.vsync {
            VSync::On => "on",
            VSync::Off => "off",
            VSync::Fast => "fast",
        });
        f.set("scaling", match self.scaling {
            Scaling::Fit => "fit",
            Scaling::Stretch => "stretch",
        });
        f.set("filter", match self.filter {
            Filter::Smooth => "smooth",
            Filter::Sharp => "sharp",
        });
        f.set("frame_cap", match self.frame_cap {
            FrameCap::Game => "game",
            FrameCap::Fps60 => "60",
            FrameCap::Off => "off",
        });
        let limit = match self.frame_limit {
            FrameLimit::None => "none".to_string(),
            FrameLimit::Display => "display".to_string(),
            FrameLimit::Fps(n) => n.to_string(),
        };
        f.set("frame_limit", &limit);
        f.set("perf_overlay", if self.perf_overlay { "on" } else { "off" });
        f.set("in_between_frames", if self.in_between_frames { "on" } else { "off" });
        f.set("new_shaders", match self.new_shaders {
            NewShaders::Wait => "wait",
            NewShaders::Skip => "skip",
        });
        f.set("low_latency", self.low_latency.key());
        f.set("button_prompts", self.button_prompts.key());
        f.set("audio_channels", self.audio_channels.key());
        f.set("audio_device", &self.audio_device);
        f.set("mute_unfocused", if self.mute_unfocused { "on" } else { "off" });
        f.set("pause_unfocused", if self.pause_unfocused { "on" } else { "off" });
        f.set("sharpening", &self.sharpening.to_string());
        f.set("hdr", if self.hdr { "auto" } else { "off" });
        f.set("hdr_white", &self.hdr_white.to_string());
        f.set("recording_threads", &self.recording_threads.map_or("auto".to_string(), |n| n.to_string()));
        f.set("gpu", &self.gpu);
        f.set("volume", &self.volume.to_string());
        f.set("aspect_ratio", self.aspect.key());
        f.set("field_of_view", &self.field_of_view.to_string());
        f.set("camera_distance", &self.camera_distance.to_string());
        f.set("hud_size", &self.hud_size.to_string());
        f.set("menu_size", &self.menu_size.to_string());
        f.set("edge_distance", &self.edge_distance.to_string());
        f.set("hud_width", self.hud_width.key());
        f.set("cutscene_bars", self.cutscene_bars.key());
        let on_off = |b: bool| if b { "on" } else { "off" };
        f.set("motion_blur", on_off(self.motion_blur));
        f.set("film_grain", on_off(self.film_grain));
        f.set("depth_of_field", on_off(self.depth_of_field));
        f.set("bloom", on_off(self.bloom));
        f.set("anti_aliasing", self.anti_aliasing.key());
        f.set("upscaling", self.upscaling.key());
        f.set("texture_filtering", &if self.texture_filtering == 0 { "game".to_string() } else { format!("{}x", self.texture_filtering) });
        f.set("texture_memory", &if self.texture_memory == 0 { "auto".to_string() } else { self.texture_memory.to_string() });
        f.set("detail", self.detail.key());
        f.set("shadows", self.shadows.key());
        f.set("shadow_maps", &self.shadow_maps.to_string());
        f.set("foliage", self.foliage.key());
        f.set("hidden_trophies", if self.hidden_trophies { "show" } else { "hide" });
        f.set("intro_logos", if self.skip_logos { "skip" } else { "show" });
        f.set("save_backups", on_off(self.save_backups));
        f.set("save_dir", &self.save_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_default());
        f.set("language", self.language.key());
        f.set("game_dir", &self.game_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_default());
        f.set("update_dir", &self.update_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_default());
    }

    /// Saves into `path`, keeping the file's comments (the commented
    /// template for a new file).
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut f = KvFile::load(path)?;
        if f.entries().next().is_none() {
            f = KvFile::parse(TEMPLATE);
        }
        self.store(&mut f);
        f.save(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_is_the_defaults() {
        let (s, errs) = Settings::parse(TEMPLATE);
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(s, Settings::default());
        assert_eq!(s.monitor, "primary");
    }

    #[test]
    fn values_and_errors() {
        let (s, errs) = Settings::parse(
            "display_mode = Borderless\nresolution = 2560x1440\nrefresh_rate = 144hz\nvsync = fast # tear-free\nvolume = 70\ngame_dir = D:\\Games #1\\another port\nframe_cap = 45\nbogus = 1\nwindow_width = wide\n",
        );
        assert_eq!(s.display_mode, DisplayMode::Borderless);
        assert_eq!(s.resolution, Some((2560, 1440)));
        assert_eq!(s.refresh_rate, 144);
        assert_eq!(s.vsync, VSync::Fast);
        assert_eq!(s.volume, 70);
        assert_eq!(s.game_dir, Some(PathBuf::from("D:\\Games #1\\another port")));
        assert_eq!(s.frame_cap, FrameCap::Game);
        assert_eq!(errs.len(), 3, "{errs:?}");
        let (s, errs) = Settings::parse("frame_cap = 60 # experimental\n");
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(s.frame_cap, FrameCap::Fps60);
    }

    #[test]
    fn languages_and_their_variants() {
        // (The first four also by two letters: "po" is Portuguese, not Polish.)
        for (v, l) in [("sp", Language::Spanish), ("po", Language::Portuguese), ("german", Language::German), ("japanese", Language::Japanese), ("chinese-simplified", Language::ChineseSimplified)] {
            let (s, errs) = Settings::parse(&format!("language = {v}\n"));
            assert!(errs.is_empty(), "{v}: {errs:?}");
            assert_eq!(s.language, l, "{v}");
        }
        assert_eq!(Settings::parse("language = klingon\n").1.len(), 1);
        assert_eq!(Language::English.system_code(), 1);
        assert_eq!(variant_label("ene"), "English (UK)");
        assert_eq!(Language::Japanese.label(), "日本語");
        // Every variant's code is a distinct system-language code.
        let mut codes: Vec<i32> = Language::ALL.iter().flat_map(|l| l.variants().iter().map(|v| v.0)).collect();
        let n = codes.len();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), n);
        assert_eq!(codes, (0..=22).collect::<Vec<i32>>());
        // (A file from before the launcher setting was dropped still loads.)
        assert!(Settings::parse("close_launcher = on\n").1.is_empty());
    }

    #[test]
    fn render_resolution() {
        let (s, errs) = Settings::parse("render_resolution = 2560x1440\n");
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(s.render_resolution, Some((2560, 1440)));
        let (s, errs) = Settings::parse("render_resolution = 8000x5000\n");
        assert_eq!((s.render_resolution, errs.len()), (None, 1));
        assert_eq!(render_size_for(1920, 1080), (1920, 1080));
        assert_eq!(render_size_for(1440, 810), (1440, 810));
        assert_eq!(render_size_for(1920, 1200), (1920, 1080));
        assert_eq!(render_size_for(3440, 1440), (2560, 1440));
        assert_eq!(render_size_for(1366, 768), (1360, 764));
        assert_eq!(render_size_for(5120, 2880), (3840, 2160));
        assert_eq!(render_size_for(300, 200), (640, 360));
        // Other shapes: a 3440x1440 screen's own, 21:9 and 32:9 inside 16:9
        // screens (letterboxed), 16:9 inside an ultrawide one.
        assert_eq!(render_size_shaped(3440, 1440, None), (3440, 1440));
        assert_eq!(render_size_shaped(2560, 1440, Some((64, 27))), (2560, 1080));
        assert_eq!(render_size_shaped(5120, 1440, None), (5120, 1440));
        assert_eq!(render_size_shaped(3840, 2160, Some((32, 9))), (3840, 1080));
        assert_eq!(render_size_shaped(3440, 1440, Some((16, 9))), (2560, 1440));
        assert_eq!(render_size_shaped(1920, 1200, Some((16, 10))), (1920, 1200));
        // Upscaling's render sizes: the output's shape, width a multiple of
        // 16, at least the accepted minimum.
        assert_eq!(scaled_render_size((1920, 1080), Upscaling::Quality.scale()), (1280, 720));
        assert_eq!(scaled_render_size((1920, 1080), Upscaling::Performance.scale()), (960, 540));
        assert_eq!(scaled_render_size((1920, 1080), Upscaling::UltraPerformance.scale()), (640, 360));
        assert_eq!(scaled_render_size((1920, 1080), Upscaling::Balanced.scale()), (1104, 620));
        assert_eq!(scaled_render_size((3840, 2160), Upscaling::Quality.scale()), (2560, 1440));
        assert_eq!(scaled_render_size((2560, 1080), Upscaling::Quality.scale()), (1696, 714));
        assert_eq!(scaled_render_size((1280, 720), Upscaling::UltraPerformance.scale()), (640, 360));
        // Automatic windows render 1:1 (work areas of 2560x1440, 1920x1080
        // and 1366x768 screens).
        let s = Settings::default();
        for work in [(2560, 1392), (1920, 1032), (1366, 728), (3840, 2112)] {
            let (w, h) = window_size(&s, work);
            assert_eq!(render_size_for(w, h), (w, h), "{work:?}");
        }
        assert_eq!(window_size(&s, (2560, 1392)), (1856, 1044));
    }

    #[test]
    fn store_round_trips() {
        let s = Settings {
            display_mode: DisplayMode::Fullscreen,
            monitor: r"\\.\DISPLAY2".into(),
            resolution: Some((1920, 1080)),
            render_resolution: Some((1280, 720)),
            render_scale: 150,
            refresh_rate: 60,
            vsync: VSync::Off,
            filter: Filter::Sharp,
            frame_cap: FrameCap::Fps60,
            new_shaders: NewShaders::Skip,
            recording_threads: None,
            aspect: Aspect::R21x9,
            field_of_view: 115,
            camera_distance: 130,
            hud_size: 80,
            menu_size: 110,
            edge_distance: 5,
            hud_width: HudWidth::Full,
            cutscene_bars: Bars::Off,
            motion_blur: false,
            bloom: false,
            anti_aliasing: AntiAliasing::Fsr,
            upscaling: Upscaling::Balanced,
            detail: Quality::Ultra,
            shadows: Quality::Low,
            shadow_maps: 2048,
            foliage: Quality::High,
            texture_memory: 2048,
            game_dir: Some(PathBuf::from(r"E:\Games\CUSA08809")),
            hidden_trophies: true,
            skip_logos: true,
            save_backups: false,
            low_latency: LowLatency::Boost,
            button_prompts: ButtonPrompts::Keyboard,
            audio_channels: AudioChannels::Surround,
            audio_device: "Speakers (USB # 2)".into(),
            mute_unfocused: true,
            pause_unfocused: true,
            sharpening: 40,
            hdr: false,
            hdr_white: 320,
            save_dir: Some(PathBuf::from(r"D:\Saves\SOTC")),
            ..Settings::default()
        };
        let mut f = KvFile::parse(TEMPLATE);
        s.store(&mut f);
        let (back, errs) = Settings::from_kv(&f);
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(back, s);
        assert!(f.text().starts_with("# Shadow of the Colossus (sotc)"));
    }
}
