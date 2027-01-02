//! Display, frame-rate, audio and game-file settings (`settings.txt` in the
//! user folder). Settings change presentation only - never the game's
//! speed, physics or behaviour. Unknown names and bad values are reported
//! and leave that setting at its default.

use crate::kv::{KvFile, strip_comment};
use crate::languages::{self, Language};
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
    /// Sharper than bilinear, without its blur.
    Bicubic,
    Smooth,
    Sharp,
}

/// The frame-rate limit (`frame_limit`); the game runs in its unlocked mode under it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameLimit {
    /// No limit (V-Sync, where it is on, still waits for the display).
    None,
    /// The display's own refresh rate.
    Display,
    /// So many frames a second (20 to 1000).
    Fps(u32),
}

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

/// A maker's upscaler in the place of the game's own temporal anti-aliasing (`upscaling`): from as large as the picture (its native AA) or from below that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Upscaling {
    /// The game's own, at the size `render_scale` says.
    Off,
    Dlss,
    Fsr,
    Xess,
}

impl Upscaling {
    pub const ALL: [Upscaling; 4] = [Upscaling::Off, Upscaling::Dlss, Upscaling::Fsr, Upscaling::Xess];

    pub fn key(self) -> &'static str {
        match self {
            Upscaling::Off => "off",
            Upscaling::Dlss => "dlss",
            Upscaling::Fsr => "fsr",
            Upscaling::Xess => "xess",
        }
    }
}

/// How large the scene is drawn for it (`upscaling_quality`), by the makers' own steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpscalingQuality {
    Native,
    Quality,
    Balanced,
    Performance,
    UltraPerformance,
}

impl UpscalingQuality {
    pub const ALL: [UpscalingQuality; 5] = [UpscalingQuality::Native, UpscalingQuality::Quality, UpscalingQuality::Balanced, UpscalingQuality::Performance, UpscalingQuality::UltraPerformance];

    pub fn key(self) -> &'static str {
        match self {
            UpscalingQuality::Native => "native",
            UpscalingQuality::Quality => "quality",
            UpscalingQuality::Balanced => "balanced",
            UpscalingQuality::Performance => "performance",
            UpscalingQuality::UltraPerformance => "ultra_performance",
        }
    }

    /// The render size's fraction of the output size, per side (the
    /// vendors' common ratios: 1.5x, 1.72x, 2x and 3x).
    pub fn scale(self) -> f32 {
        match self {
            UpscalingQuality::Native => 1.0,
            UpscalingQuality::Quality => 0.667,
            UpscalingQuality::Balanced => 0.58,
            UpscalingQuality::Performance => 0.5,
            UpscalingQuality::UltraPerformance => 0.333,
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

/// How far models keep their detail and plants grow: one of the presets' four steps, or beyond the last of them, in percent of the game's own (no preset goes there, 2026-12-31).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reach {
    Step(Quality),
    Beyond(u32),
}

/// What the four steps of Detail Distance and Foliage Distance come to, in percent of the game's own, and what there is beyond them.
pub const DETAIL: ([u32; 4], &[u32]) = ([67, 100, 133, 200], &[300, 400, 600, 800]);
pub const FOLIAGE: ([u32; 4], &[u32]) = ([60, 100, 130, 170], &[230, 300, 400]);

impl Reach {
    /// By its name in the settings.
    pub fn of(v: &str, (_, beyond): ([u32; 4], &[u32])) -> Option<Reach> {
        let v = v.trim_end_matches('%').trim();
        Quality::ALL.iter().find(|q| q.key() == v).map(|&q| Reach::Step(q)).or_else(|| v.parse().ok().filter(|n| beyond.contains(n)).map(Reach::Beyond))
    }
    pub fn key(self) -> String {
        match self {
            Reach::Step(q) => q.key().to_string(),
            Reach::Beyond(n) => n.to_string(),
        }
    }
    pub fn percent(self, (steps, _): ([u32; 4], &[u32])) -> u32 {
        match self {
            Reach::Step(q) => steps[Quality::ALL.iter().position(|&x| x == q).unwrap_or(1)],
            Reach::Beyond(n) => n,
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

/// The performance overlay in a corner of the picture (`perf_overlay`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Overlay {
    Off,
    /// Only how many pictures a second are shown.
    Fps,
    Detailed,
}

impl Overlay {
    pub const ALL: [Overlay; 3] = [Overlay::Off, Overlay::Fps, Overlay::Detailed];

    pub fn key(self) -> &'static str {
        match self {
            Overlay::Off => "off",
            Overlay::Fps => "fps",
            Overlay::Detailed => "detailed",
        }
    }
    /// (One switch for all of it until 2026-12-28.)
    pub fn parse(v: &str) -> Option<Overlay> {
        match v {
            "on" | "yes" | "1" => Some(Overlay::Detailed),
            "no" | "0" => Some(Overlay::Off),
            _ => Overlay::ALL.into_iter().find(|o| o.key() == v),
        }
    }
}

/// Sizes of the HUD and the menus (percent of the game's), and how much of the picture stays free at each edge (percent).
pub const UI_SIZE: std::ops::RangeInclusive<u32> = 50..=150;
pub const EDGE_MAX: u32 = 10;

/// The sizes offered for the sun's shadow maps.
pub const SHADOW_MAPS: [u32; 3] = [1024, 2048, 4096];

/// Field of view, in degrees from side to side on a 16:9 screen: the game's own while playing (67.6 where one stands on the plain, 2026-12-28, `fov ?`), and how far it goes. (In percent of the game's
/// until then.)
pub const FOV: u32 = 68;
pub const FOV_MIN: u32 = 60;
pub const FOV_MAX: u32 = 110;
/// What the game's own angles, from top to bottom, are to be multiplied by for so many degrees.
pub fn fov_factor(degrees: u32) -> f32 {
    let upright = |d: u32| ((d.clamp(FOV_MIN, FOV_MAX) as f32).to_radians() / 2.0).tan() * 9.0 / 16.0;
    upright(degrees).atan() / upright(FOV).atan()
}
/// How far the camera may stand off, percent of the game's.
pub const CAMERA_DISTANCE: std::ops::RangeInclusive<u32> = 70..=200;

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

/// Pictures between the game's own frames: none, as many as the card has time for, or always so many. (The choices of another port.)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Between {
    Off,
    Auto,
    Always(u32),
}
impl Between {
    /// (By how many times the game's own frames there are: "2x" has one between two.)
    pub fn key(self) -> &'static str {
        match self {
            Between::Off => "off",
            Between::Auto => "auto",
            Between::Always(1) => "2x",
            Between::Always(2) => "3x",
            Between::Always(_) => "4x",
        }
    }
    /// ("on" is what it was called before there were numbers; 1, 2 and 3 were how many lie between two, until 2026-12-28.)
    pub fn parse(v: &str) -> Option<Between> {
        Some(match v {
            "off" | "no" | "0" => Between::Off,
            "auto" | "on" | "yes" => Between::Auto,
            "2x" | "1" => Between::Always(1),
            "3x" | "2" => Between::Always(2),
            "4x" | "3" => Between::Always(3),
            _ => return None,
        })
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
    /// AMD's Anti-Lag 2 (elsewhere as On).
    AntiLag,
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
            LowLatency::AntiLag => "antilag",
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

/// How large the scene is drawn without an upscaler, of the picture each way (percent, `render_scale`): above 100 as far as RENDER_MAX lets it.
pub const RENDER_SCALE_MIN: u32 = 50;
pub const RENDER_SCALE_MAX: u32 = 200;
/// The largest of those that still changes something on a display so high.
pub fn render_scale_max(h: u32) -> u32 {
    (RENDER_MAX.1 * 100 / h.max(1)).clamp(100, RENDER_SCALE_MAX)
}

/// The render size below `output` by `scale`: its width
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
/// resolution the player chose, or the size they pulled the window to
/// (within the work area), else the largest 16:9 size
/// within 3/4 of the work area (exactly 16:9, width a multiple of 32: the
/// display render size is then the window's).
pub fn window_size(s: &Settings, work: (u32, u32)) -> (u32, u32) {
    let (ww, wh) = work;
    if let Some((w, h)) = s.render_resolution {
        // (As large as fits, in its own shape.)
        let k = (ww as f32 / w as f32).min(wh as f32 / h as f32).min(1.0);
        return if k < 1.0 { ((w as f32 * k) as u32 & !1, (h as f32 * k) as u32 & !1) } else { (w, h) };
    }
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
    /// Without an upscaler: the scene drawn so much larger or smaller than the picture (percent, RENDER_SCALE_MIN-RENDER_SCALE_MAX).
    pub render_scale: u32,
    pub vsync: VSync,
    pub scaling: Scaling,
    pub filter: Filter,
    pub frame_limit: FrameLimit,
    pub perf_overlay: Overlay,
    /// Pictures between the game's own frames.
    pub in_between_frames: Between,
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
    /// HDR10 output: the game's white in nits (0: as bright as the system shows other windows).
    pub hdr_white: u32,
    /// "auto" or part of a GPU's name (or its index in the device list).
    pub gpu: String,
    /// Master volume 0-100.
    pub volume: u32,
    pub aspect: Aspect,
    /// Field of view, degrees (FOV_MIN-FOV_MAX; the game's own: FOV).
    pub field_of_view: u32,
    /// How far the camera stands off who it follows, percent of the game's (CAMERA_DISTANCE).
    pub camera_distance: u32,
    /// The camera goes back behind who it follows by itself, as the game has it.
    pub auto_center_camera: bool,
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
    pub vignette: bool,
    pub upscaling: Upscaling,
    pub upscaling_quality: UpscalingQuality,
    /// Anisotropic filtering forced on the game's textures: 2-16, 0 the game's own.
    pub texture_filtering: u32,
    /// Video memory the game's textures may take, MiB (0: by the card, TEXTURE_MEMORY).
    pub texture_memory: u32,
    /// Level of detail: how far finer models and textures reach.
    pub detail: Reach,
    /// Sun shadows: how far they reach.
    pub shadows: Quality,
    /// Points a side of each of the sun's shadow maps (SHADOW_MAPS; the game's: 1024). From the next start.
    pub shadow_maps: u32,
    /// The sun's shadows and the ambient occlusion by rays, where the card can.
    pub ray_traced_shadows: bool,
    pub ray_traced_occlusion: bool,
    /// How far grass and small plants grow in view.
    pub foliage: Reach,
    /// Plants cast shadows as far as on a PS4 Pro (24 m), not as on a PS4 (8 m).
    pub foliage_shadows: bool,
    /// Hidden trophies' names and details shown before they are unlocked.
    pub hidden_trophies: bool,
    /// The logos at the start skipped (the title's `+skipSplash=1`).
    pub skip_logos: bool,
    /// How many timestamped copies of the saves the game writes are kept (0: none are made).
    pub save_backups: u32,
    /// Where `saves` and `save-backups` live; None: the user folder.
    pub save_dir: Option<PathBuf>,
    /// The game's language; None: the system's.
    pub language: Option<&'static Language>,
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
            // (Off since 2026-12-28, the owner's word: it reacts fastest.)
            vsync: VSync::Off,
            scaling: Scaling::Fit,
            filter: Filter::Bicubic,
            frame_limit: FrameLimit::Display,
            perf_overlay: Overlay::Off,
            in_between_frames: Between::Auto,
            low_latency: LowLatency::On,
            button_prompts: ButtonPrompts::Auto,
            audio_channels: AudioChannels::Auto,
            audio_device: "auto".into(),
            mute_unfocused: false,
            pause_unfocused: false,
            sharpening: 0,
            // (Off until the player wants it, as the owner has it in another port, 2026-12-23.)
            hdr: false,
            hdr_white: 0,
            // (auto, as a first start chooses: `auto::choose`.)
            gpu: "auto".into(),
            volume: 100,
            aspect: Aspect::Display,
            field_of_view: FOV,
            camera_distance: 100,
            auto_center_camera: true,
            hud_size: 100,
            menu_size: 100,
            edge_distance: 0,
            hud_width: HudWidth::Game,
            cutscene_bars: Bars::Auto,
            motion_blur: true,
            film_grain: true,
            depth_of_field: true,
            bloom: true,
            vignette: true,
            upscaling: Upscaling::Off,
            upscaling_quality: UpscalingQuality::Quality,
            texture_filtering: 0,
            texture_memory: 0,
            detail: Reach::Step(Quality::Ps4),
            shadows: Quality::Ps4,
            shadow_maps: 1024,
            ray_traced_shadows: false,
            ray_traced_occlusion: false,
            foliage: Reach::Step(Quality::Ps4),
            foliage_shadows: false,
            hidden_trophies: false,
            skip_logos: false,
            save_backups: crate::saves::KEEP,
            save_dir: None,
            language: None,
            game_dir: None,
            update_dir: None,
        }
    }
}

/// The commented file written on first use. (Its notes are short, without colons and semicolons, as the menus' texts.)
pub const TEMPLATE: &str = "\
# Shadow of the Colossus, the PC port. The game's PC menu and the launcher change all of this too.
# What is changed here counts from the next start on. Without this file the defaults come back.

# windowed, borderless or fullscreen
display_mode = windowed
# primary, or the monitor's name
monitor = primary
# The window's size in pixels, 0 is automatic
window_width = 0
window_height = 0
# The screen's own resolution in fullscreen, desktop follows render_resolution
resolution = desktop
# The screen's rate in fullscreen, desktop leaves it alone
refresh_rate = desktop
# The size of the picture, display or a size such as 1920x1080
render_resolution = display
# Without upscaling, 50 to 200 percent, higher is sharper, lower is faster
render_scale = 100
# on, off or fast
vsync = off
# How the picture fits a window of another shape, fit or stretch
scaling = fit
# How the picture is enlarged, bicubic, smooth or sharp
filter = bicubic
# The highest FPS, frames in between included, display, none or a number from 20 to 1000
frame_limit = display
# Shows the FPS in the corner, off, fps or detailed
perf_overlay = off
# Extra real frames drawn by the graphics card, off, auto, 2x, 3x or 4x
in_between_frames = auto
# off, on, reflex, boost or antilag
low_latency = on
# The buttons the menus show, auto, keyboard, xbox or playstation
button_prompts = auto
# auto, stereo, 5.1 or 7.1
audio_channels = auto
# auto, or the device's name
audio_device = auto
# While another window is in front
mute_unfocused = off
pause_unfocused = off
# 0 to 100
sharpening = 0
# auto or off, it needs HDR turned on in the system
hdr = off
# How bright white is in HDR, desktop or 80 to 1000 nits
hdr_white = desktop
# auto, or part of the graphics card's name
gpu = auto
# 0 to 100
volume = 100
# display, 16:9, 16:10, 21:9 or 32:9
aspect_ratio = display
# In degrees, 60 to 110
field_of_view = 68
# Percent of the game's own, 70 to 200
camera_distance = 100
# The camera turns back behind you while you move, on or off
auto_center_camera = on
# Percent of the game's own, 50 to 150
hud_size = 100
menu_size = 100
# How far the HUD stays from the screen's edges, 0 to 10 percent
edge_distance = 0
# On wide screens, 16:9, 21:9 or full
hud_width = 16:9
# Black bars in cutscenes, auto, on or off
cutscene_bars = auto
# The game's effects, on or off
motion_blur = on
film_grain = on
depth_of_field = on
bloom = on
vignette = on
# off, dlss, fsr or xess
upscaling = off
# native, quality, balanced, performance or ultra_performance
upscaling_quality = quality
# game, 2x, 4x, 8x or 16x
texture_filtering = game
# auto, or megabytes from 384 to 5120
texture_memory = auto
# low, ps4, high or ultra, or in percent of the game's own 300, 400, 600 or 800
detail = ps4
# low, ps4, high or ultra
shadows = ps4
# How sharp the sun's shadows are, 1024, 2048 or 4096
shadow_maps = 1024
# Exact shadows of the sun and shading where things meet, by rays, on or off, needs a card with ray tracing
ray_traced_shadows = off
ray_traced_occlusion = off
# low, ps4, high or ultra, or in percent of the game's own 230, 300 or 400
foliage = ps4
# How far away plants cast shadows, ps4 or pro
foliage_shadows = ps4
# The names of hidden trophies, hide or show
hidden_trophies = hide
# The logos at the start, show or skip
intro_logos = show
# How many backups of your saves to keep, none or 1 to 200
save_backups = 20
# The folder for saves, empty is the port's own
save_dir =
# auto, en, en-gb, de, fr, it, es, es-419, pt, pt-br, nl, da, fi, no, sv, pl, tr, ru, ar, th, ja, ko, zh or zh-mo
language = auto
# The folder of the game
game_dir =
update_dir =
";

/// A file from before 2026-12-28, by its `anti_aliasing`, which is gone: what it says as it is said now. (Whoever writes a setting into a file has it renewed first; whoever reads one, what was read.)
/// The makers' upscalers have a setting and a quality of their own since, the render scale is there without them only, the view has degrees, and a language is called as its text files are.
pub fn renew(f: &mut KvFile) {
    let of = |f: &KvFile, k: &str| f.get(k).map(|v| strip_comment(v).trim().to_ascii_lowercase()).unwrap_or_default();
    // (Until 0.1.4 they came only with a Foliage Distance beyond the presets. High and Max have them since 0.1.5, and stay what they are for whoever has chosen one.)
    let far = |v: &str| Reach::of(v, FOLIAGE).is_some_and(|r| r.percent(FOLIAGE) > 100);
    if of(f, "foliage_shadows").is_empty() && far(&of(f, "foliage")) {
        f.set("foliage_shadows", "pro");
    }
    let by = of(f, "anti_aliasing");
    if by.is_empty() {
        return;
    }
    f.remove("anti_aliasing");
    let step = match of(f, "upscaling").as_str() {
        "ultra_quality" => "quality".to_string(),
        s if UpscalingQuality::ALL.iter().any(|q| q.key() == s) => s.to_string(),
        _ => "native".to_string(),
    };
    if by == "game" {
        // (The game's own drew the picture smaller as well: so large now.)
        let small = UpscalingQuality::ALL.iter().find(|q| q.key() == step).map_or(1.0, |q| q.scale());
        if small < 0.99 {
            f.set("render_scale", &((small * 10.0).round() as u32 * 10).max(RENDER_SCALE_MIN).to_string());
        }
        f.set("upscaling", "off");
        f.set("upscaling_quality", "quality");
    } else {
        f.set("upscaling", &by);
        f.set("upscaling_quality", &step);
        f.set("render_scale", "100");
    }
    // (A share of the game's own angle until then.)
    let view = of(f, "field_of_view").trim_end_matches('%').trim().parse::<f32>().unwrap_or(100.0) / 100.0;
    let upright = ((FOV as f32).to_radians() / 2.0).tan() * 9.0 / 16.0;
    let degrees = 2.0 * ((upright.atan() * view).tan() * 16.0 / 9.0).atan().to_degrees();
    f.set("field_of_view", &(degrees.round() as u32).clamp(FOV_MIN, FOV_MAX).to_string());
    if let Some(l) = languages::of(&of(f, "language")) {
        f.set("language", l.code);
    }
    // (On was what every file began with; off is now.)
    if of(f, "vsync") == "on" {
        f.set("vsync", "off");
    }
}

impl Settings {
    /// Settings from a file's text over the defaults, with a message per
    /// line that could not be used.
    pub fn parse(text: &str) -> (Settings, Vec<String>) {
        Self::from_kv(&KvFile::parse(text))
    }

    pub fn from_kv(f: &KvFile) -> (Settings, Vec<String>) {
        let mut f = f.clone();
        renew(&mut f);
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
                "render_scale" => match num(lv.trim_end_matches('%').trim()).filter(|n| (RENDER_SCALE_MIN..=RENDER_SCALE_MAX).contains(n)) {
                    Some(n) => s.render_scale = n,
                    None => errs.push(bad(&format!("{RENDER_SCALE_MIN}-{RENDER_SCALE_MAX}"))),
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
                    "bicubic" => s.filter = Filter::Bicubic,
                    "smooth" | "linear" => s.filter = Filter::Smooth,
                    "sharp" | "nearest" => s.filter = Filter::Sharp,
                    _ => errs.push(bad("bicubic, smooth or sharp")),
                },
                "frame_limit" => match lv.as_str() {
                    "none" | "off" | "0" | "unlimited" => s.frame_limit = FrameLimit::None,
                    "display" | "screen" | "refresh" => s.frame_limit = FrameLimit::Display,
                    v => match num(v.trim_end_matches("fps").trim()).filter(|n| (20..=1000).contains(n)) {
                        Some(n) => s.frame_limit = FrameLimit::Fps(n),
                        None => errs.push(bad("display, none or 20 to 1000")),
                    },
                },
                "sharpening" => match num(lv.trim_end_matches('%').trim()).filter(|&n| n <= 100) {
                    Some(n) => s.sharpening = n,
                    None => errs.push(bad("0-100")),
                },
                "in_between_frames" => match Between::parse(&lv) {
                    Some(b) => s.in_between_frames = b,
                    None => errs.push(bad("off, auto, 2x, 3x or 4x")),
                },
                "perf_overlay" => match Overlay::parse(&lv) {
                    Some(o) => s.perf_overlay = o,
                    None => errs.push(bad("off, fps or detailed")),
                },
                "hdr" => match lv.as_str() {
                    "auto" | "on" => s.hdr = true,
                    "off" => s.hdr = false,
                    _ => errs.push(bad("auto or off")),
                },
                "hdr_white" => match num(lv.trim_end_matches("nits").trim()).filter(|n| (80..=1000).contains(n)) {
                    _ if lv == "desktop" => s.hdr_white = 0,
                    Some(n) => s.hdr_white = n,
                    None => errs.push(bad("desktop or 80-1000 (nits)")),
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
                    "antilag" => s.low_latency = LowLatency::AntiLag,
                    _ => errs.push(bad("off, on, reflex, boost or antilag")),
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
                "field_of_view" => match num(&lv).filter(|n| (FOV_MIN..=FOV_MAX).contains(n)) {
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
                "motion_blur" | "film_grain" | "depth_of_field" | "bloom" | "vignette" | "ray_traced_shadows" | "ray_traced_occlusion" | "auto_center_camera" => match lv.as_str() {
                    "on" | "off" => {
                        let on = lv == "on";
                        match k.as_str() {
                            "motion_blur" => s.motion_blur = on,
                            "film_grain" => s.film_grain = on,
                            "depth_of_field" => s.depth_of_field = on,
                            "vignette" => s.vignette = on,
                            "ray_traced_shadows" => s.ray_traced_shadows = on,
                            "ray_traced_occlusion" => s.ray_traced_occlusion = on,
                            "auto_center_camera" => s.auto_center_camera = on,
                            _ => s.bloom = on,
                        }
                    }
                    _ => errs.push(bad("on or off")),
                },
                "upscaling" => match Upscaling::ALL.iter().find(|a| a.key() == lv) {
                    Some(&a) => s.upscaling = a,
                    None => errs.push(bad("off, dlss, fsr or xess")),
                },
                "upscaling_quality" => match UpscalingQuality::ALL.iter().find(|u| u.key() == lv.replace(' ', "_")) {
                    Some(&u) => s.upscaling_quality = u,
                    None => errs.push(bad("native, quality, balanced, performance or ultra_performance")),
                },
                "save_backups" => match lv.as_str() {
                    "none" | "off" | "0" => s.save_backups = 0,
                    // (What it was called before there were numbers.)
                    "on" => s.save_backups = crate::saves::KEEP,
                    v => match num(v).filter(|n| (1..=crate::saves::KEEP_MAX).contains(n)) {
                        Some(n) => s.save_backups = n,
                        None => errs.push(bad(&format!("none or 1-{}", crate::saves::KEEP_MAX))),
                    },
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
                "shadows" => match Quality::ALL.iter().find(|q| q.key() == lv) {
                    Some(&q) => s.shadows = q,
                    None => errs.push(bad("low, ps4, high or ultra")),
                },
                "detail" => match Reach::of(&lv, DETAIL) {
                    Some(r) => s.detail = r,
                    None => errs.push(bad("low, ps4, high or ultra, or 300, 400, 600 or 800")),
                },
                "foliage" => match Reach::of(&lv, FOLIAGE) {
                    Some(r) => s.foliage = r,
                    None => errs.push(bad("low, ps4, high or ultra, or 230, 300 or 400")),
                },
                "foliage_shadows" => match lv.as_str() {
                    "ps4" => s.foliage_shadows = false,
                    "pro" => s.foliage_shadows = true,
                    _ => errs.push(bad("ps4 or pro")),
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
                "language" if lv.is_empty() || lv == languages::AUTO => s.language = None,
                "language" => match languages::of(&lv) {
                    Some(l) => s.language = Some(l),
                    None => errs.push(bad("auto, en, de, fr, ... (the file's comment lists them)")),
                },
                "game_dir" => s.game_dir = (!v.is_empty()).then(|| PathBuf::from(v)),
                "update_dir" => s.update_dir = (!v.is_empty()).then(|| PathBuf::from(v)),
                // (Settings of earlier versions, which files written then still hold: they have no meaning any more.)
                "close_launcher" | "frame_cap" | "new_shaders" | "recording_threads" => {}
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
            Filter::Bicubic => "bicubic",
            Filter::Smooth => "smooth",
            Filter::Sharp => "sharp",
        });
        let limit = match self.frame_limit {
            FrameLimit::None => "none".to_string(),
            FrameLimit::Display => "display".to_string(),
            FrameLimit::Fps(n) => n.to_string(),
        };
        f.set("frame_limit", &limit);
        f.set("perf_overlay", self.perf_overlay.key());
        f.set("in_between_frames", self.in_between_frames.key());
        f.set("low_latency", self.low_latency.key());
        f.set("button_prompts", self.button_prompts.key());
        f.set("audio_channels", self.audio_channels.key());
        f.set("audio_device", &self.audio_device);
        f.set("mute_unfocused", if self.mute_unfocused { "on" } else { "off" });
        f.set("pause_unfocused", if self.pause_unfocused { "on" } else { "off" });
        f.set("sharpening", &self.sharpening.to_string());
        f.set("hdr", if self.hdr { "auto" } else { "off" });
        f.set("hdr_white", &if self.hdr_white == 0 { "desktop".to_string() } else { self.hdr_white.to_string() });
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
        f.set("ray_traced_shadows", on_off(self.ray_traced_shadows));
        f.set("ray_traced_occlusion", on_off(self.ray_traced_occlusion));
        f.set("vignette", on_off(self.vignette));
        f.set("auto_center_camera", on_off(self.auto_center_camera));
        f.set("upscaling", self.upscaling.key());
        f.set("upscaling_quality", self.upscaling_quality.key());
        f.set("texture_filtering", &if self.texture_filtering == 0 { "game".to_string() } else { format!("{}x", self.texture_filtering) });
        f.set("texture_memory", &if self.texture_memory == 0 { "auto".to_string() } else { self.texture_memory.to_string() });
        f.set("detail", &self.detail.key());
        f.set("shadows", self.shadows.key());
        f.set("shadow_maps", &self.shadow_maps.to_string());
        f.set("foliage", &self.foliage.key());
        f.set("foliage_shadows", if self.foliage_shadows { "pro" } else { "ps4" });
        f.set("hidden_trophies", if self.hidden_trophies { "show" } else { "hide" });
        f.set("intro_logos", if self.skip_logos { "skip" } else { "show" });
        f.set("save_backups", &if self.save_backups == 0 { "none".to_string() } else { self.save_backups.to_string() });
        f.set("save_dir", &self.save_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_default());
        f.set("language", self.language.map_or(languages::AUTO, |l| l.code));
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
        renew(&mut f);
        self.store(&mut f);
        f.save(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_is_the_defaults() {
        assert!(TEMPLATE.lines().filter(|l| l.starts_with('#')).all(|l| !l.replace(":9", "").replace(":10", "").contains([':', ';'])));
        let (s, errs) = Settings::parse(TEMPLATE);
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(s, Settings::default());
        assert_eq!(s.monitor, "primary");
    }

    #[test]
    fn values_and_errors() {
        let (s, errs) = Settings::parse(
            "display_mode = Borderless\nresolution = 2560x1440\nrefresh_rate = 144hz\nvsync = fast # tear-free\nvolume = 70\ngame_dir = D:\\Games #1\\another port\nframe_limit = 5\nbogus = 1\nwindow_width = wide\n",
        );
        assert_eq!(s.display_mode, DisplayMode::Borderless);
        assert_eq!(s.resolution, Some((2560, 1440)));
        assert_eq!(s.refresh_rate, 144);
        assert_eq!(s.vsync, VSync::Fast);
        assert_eq!(s.volume, 70);
        assert_eq!(s.game_dir, Some(PathBuf::from("D:\\Games #1\\another port")));
        assert_eq!(errs.len(), 3, "{errs:?}");
        // (Settings of earlier versions say nothing any more, and are no mistake.)
        let (_, errs) = Settings::parse("frame_cap = 60 # experimental\nnew_shaders = wait\nrecording_threads = 2\n");
        assert!(errs.is_empty(), "{errs:?}");
    }

    /// Files from before backups and frames in between had numbers.
    #[test]
    fn older_values_still_hold() {
        for (v, n) in [("on", crate::saves::KEEP), ("off", 0), ("none", 0), ("5", 5)] {
            let (s, errs) = Settings::parse(&format!("save_backups = {v}\n"));
            assert_eq!((s.save_backups, errs.len()), (n, 0), "{v}");
        }
        assert_eq!(Settings::parse("save_backups = 500\n").1.len(), 1);
        for (v, b) in [("on", Between::Auto), ("off", Between::Off), ("2", Between::Always(2)), ("2x", Between::Always(1)), ("4x", Between::Always(3))] {
            assert_eq!(Settings::parse(&format!("in_between_frames = {v}\n")).0.in_between_frames, b, "{v}");
        }
        for (v, o) in [("on", Overlay::Detailed), ("off", Overlay::Off), ("fps", Overlay::Fps)] {
            assert_eq!(Settings::parse(&format!("perf_overlay = {v}\n")).0.perf_overlay, o, "{v}");
        }
    }

    /// A file from before the upscalers had a setting of their own means the same as it did; one from after isn't touched.
    #[test]
    fn a_file_from_before_is_renewed() {
        let of = |t: &str| {
            let (s, errs) = Settings::parse(t);
            assert!(errs.is_empty(), "{errs:?}");
            (s.upscaling, s.upscaling_quality, s.render_scale, s.field_of_view, s.language.map(|l| l.code))
        };
        assert_eq!(of("anti_aliasing = game\nupscaling = native\nrender_scale = 150\nfield_of_view = 100\nlanguage = german\n"), (Upscaling::Off, UpscalingQuality::Quality, 150, FOV, Some("de")));
        assert_eq!(of("anti_aliasing = dlss\nupscaling = ultra_quality\nfield_of_view = 120\nlanguage = english\n"), (Upscaling::Dlss, UpscalingQuality::Quality, 100, 79, Some("en")));
        assert_eq!(of("anti_aliasing = game\nupscaling = performance\nfield_of_view = 50\n"), (Upscaling::Off, UpscalingQuality::Quality, 50, FOV_MIN, None));
        assert_eq!(of("upscaling = fsr\nupscaling_quality = balanced\nrender_scale = 70\nfield_of_view = 100\n"), (Upscaling::Fsr, UpscalingQuality::Balanced, 70, 100, None));
        // Written back it is a file of today's, with its other lines.
        // (Plants' shadows came with a far Foliage Distance: High and Max are still High and Max, with them.)
        for (foliage, far, step) in [("ps4", false, 1), ("low", false, 0), ("high", true, 3), ("ultra", true, 4), ("300", true, 9)] {
            let rows = crate::presets::sets(crate::presets::NAMES.get(step).map_or("ps4", |n| n.0));
            let old: String = rows.iter().filter(|r| r.0 != "foliage" && r.0 != "foliage_shadows").map(|(k, v)| format!("{k} = {v}\n")).collect();
            let (s, errs) = Settings::parse(&format!("{old}foliage = {foliage}\n"));
            assert!(errs.is_empty() && s.foliage_shadows == far, "{foliage}: {errs:?}");
            let mut f = KvFile::parse("");
            s.store(&mut f);
            assert_eq!(crate::presets::at(|k| f.get(k).map(str::to_string)), (step < 5).then_some(step), "{foliage}");
        }
        assert!(!Settings::parse("foliage = ultra\nfoliage_shadows = ps4\n").0.foliage_shadows);
        let mut f = KvFile::parse("# mine\nanti_aliasing = fsr # soft\nupscaling = balanced\nvolume = 70\n");
        renew(&mut f);
        let once = f.text();
        renew(&mut f);
        assert!(f.text() == once && once.starts_with("# mine") && f.get("anti_aliasing").is_none() && f.get("volume") == Some("70") && f.get("upscaling") == Some("fsr"), "{once}");
    }

    #[test]
    fn the_view_in_degrees() {
        assert!((fov_factor(FOV) - 1.0).abs() < 1e-6 && fov_factor(FOV_MIN) < 0.9 && fov_factor(FOV_MAX) > 1.4);
    }

    #[test]
    fn languages() {
        for (v, l) in [("spanish", Some("es-419")), ("de", Some("de")), ("Zh-MO", Some("zh-mo")), ("auto", None), ("", None)] {
            let (s, errs) = Settings::parse(&format!("language = {v}\n"));
            assert!(errs.is_empty(), "{v}: {errs:?}");
            assert_eq!(s.language.map(|l| l.code), l, "{v}");
        }
        assert_eq!(Settings::parse("language = klingon\n").1.len(), 1);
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
        assert_eq!(scaled_render_size((1920, 1080), UpscalingQuality::Quality.scale()), (1280, 720));
        assert_eq!(scaled_render_size((1920, 1080), UpscalingQuality::Performance.scale()), (960, 540));
        assert_eq!(scaled_render_size((1920, 1080), UpscalingQuality::UltraPerformance.scale()), (640, 360));
        assert_eq!(scaled_render_size((1920, 1080), UpscalingQuality::Balanced.scale()), (1104, 620));
        assert_eq!(scaled_render_size((3840, 2160), UpscalingQuality::Quality.scale()), (2560, 1440));
        assert_eq!(scaled_render_size((2560, 1080), UpscalingQuality::Quality.scale()), (1696, 714));
        assert_eq!(scaled_render_size((1280, 720), UpscalingQuality::UltraPerformance.scale()), (640, 360));
        // Automatic windows render 1:1 (work areas of 2560x1440, 1920x1080
        // and 1366x768 screens).
        let s = Settings::default();
        for work in [(2560, 1392), (1920, 1032), (1366, 728), (3840, 2112)] {
            let (w, h) = window_size(&s, work);
            assert_eq!(render_size_for(w, h), (w, h), "{work:?}");
        }
        assert_eq!(window_size(&s, (2560, 1392)), (1856, 1044));
        // One of the player's own is the window's, too.
        let of = |z| window_size(&Settings { render_resolution: Some(z), window_width: 700, window_height: 400, ..Settings::default() }, (2560, 1392));
        assert_eq!((of((1920, 1080)), of((2560, 1440)), of((3440, 1440))), ((1920, 1080), (2474, 1392), (2560, 1070)));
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
            vsync: VSync::Fast,
            filter: Filter::Sharp,
            aspect: Aspect::R21x9,
            field_of_view: 95,
            camera_distance: 130,
            auto_center_camera: false,
            hud_size: 80,
            menu_size: 110,
            edge_distance: 5,
            hud_width: HudWidth::Full,
            cutscene_bars: Bars::Off,
            motion_blur: false,
            bloom: false,
            vignette: false,
            upscaling: Upscaling::Fsr,
            upscaling_quality: UpscalingQuality::Balanced,
            perf_overlay: Overlay::Fps,
            in_between_frames: Between::Always(2),
            language: languages::of("ja"),
            detail: Reach::Beyond(400),
            shadows: Quality::Low,
            shadow_maps: 2048,
            ray_traced_shadows: true,
            ray_traced_occlusion: true,
            foliage: Reach::Step(Quality::High),
            foliage_shadows: true,
            texture_memory: 2048,
            game_dir: Some(PathBuf::from(r"E:\Games\CUSA08809")),
            hidden_trophies: true,
            skip_logos: true,
            save_backups: 50,
            low_latency: LowLatency::Boost,
            button_prompts: ButtonPrompts::Keyboard,
            audio_channels: AudioChannels::Surround,
            audio_device: "Speakers (USB # 2)".into(),
            mute_unfocused: true,
            pause_unfocused: true,
            sharpening: 40,
            hdr: true,
            hdr_white: 320,
            save_dir: Some(PathBuf::from(r"D:\Saves\SOTC")),
            ..Settings::default()
        };
        let mut f = KvFile::parse(TEMPLATE);
        s.store(&mut f);
        let (back, errs) = Settings::from_kv(&f);
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(back, s);
        assert!(f.text().starts_with("# Shadow of the Colossus"));
    }
}
