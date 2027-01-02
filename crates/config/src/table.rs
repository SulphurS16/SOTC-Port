//! Every PC setting once, for the pages in the game's menus and for the launcher: its key in settings.txt or input.txt, its name, what it does, what it can be set to and how
//! each value reads; and the pages they stand on.
//!
//! Pages, their order, names, help and what the settings can be are those of another port, which their other ports take over (2026-12-28; its `crates/config/src/list.rs` and `shown.rs`);
//! what this port alone has stands among them. All of it is short, without colons and semicolons, in every language, and reads like any PC game's settings (docs/WORDS.md; a test holds it to what can
//! be counted).
//!
//! One row stands for several settings (`sets`, `now`): the preset. Some of settings.txt's and input.txt's have no row (`HIDDEN`): a player has no use for them.

use crate::languages;
use crate::presets;
use crate::settings::{CAMERA_DISTANCE, EDGE_MAX, FOV, FOV_MAX, FOV_MIN, Overlay, RENDER_SCALE_MAX, RENDER_SCALE_MIN, Upscaling, UpscalingQuality, render_scale_max};

pub struct Def {
    pub key: &'static str,
    pub label: &'static str,
    pub help: &'static str,
    /// On or off, by these two values.
    pub switch: Option<[&'static str; 2]>,
    /// In input.txt instead of settings.txt.
    pub input: bool,
    /// It is read once, at the start.
    pub later: bool,
}

const fn row(key: &'static str, label: &'static str, help: &'static str) -> Def {
    Def { key, label, help, switch: None, input: false, later: false }
}
const fn switch(key: &'static str, label: &'static str, help: &'static str) -> Def {
    Def { switch: Some(["off", "on"]), ..row(key, label, help) }
}
const fn input(d: Def) -> Def {
    Def { input: true, ..d }
}
const fn later(d: Def) -> Def {
    Def { later: true, ..d }
}

/// The row that stands for several settings.
pub const PRESET: &str = "preset";
/// The preset's value where the settings are at none of its steps.
pub const CUSTOM: &str = "custom";
/// The value that stands for a number of the player's own.
pub const OWN: &str = "own";
/// This one stands on the launcher's first page; in the game it is the game's own, on its Language page.
pub const LANGUAGE: &str = "language";
/// What is said of one that is read at the start.
pub const RESTART: &str = "Needs a game restart.";
/// What settings.txt and input.txt hold that has no row: what a window of another shape or size gets, the picture's shape (each resolution has its own), the mouse switched off.
pub const HIDDEN: [&str; 10] = ["window_width", "window_height", "resolution", "aspect_ratio", "scaling", "filter", "gpu", "mouse_look", "menu_mouse", "release_mouse"];

#[rustfmt::skip]
pub const DEFS: &[Def] = &[
    row("display_mode", "Window Mode", "Alt+Enter switches between a window and the whole screen."),
    row("monitor", "Monitor", "The screen the game is on."),
    row("render_resolution", "Resolution", "Automatic matches your screen."),
    row("refresh_rate", "Refresh Rate", "How often your screen shows a new picture."),
    row("frame_limit", "Frame Rate Limit", "The highest FPS the game may reach, frames in between included."),
    row("vsync", "V-Sync", "Stops screen tearing. Off reacts fastest."),
    row("in_between_frames", "Frames In Between", "Extra real frames drawn by the graphics card. Automatic adds them when it has power to spare."),
    row("low_latency", "Low Latency", "Makes the game react faster to what you press."),
    Def { switch: Some(["off", "auto"]), ..row("hdr", "HDR", "Brighter lights and richer colors on an HDR screen.") },
    row("hdr_white", "HDR Brightness", "The brightness of white in HDR."),

    row("upscaling", "Upscaling", "Raises the FPS by rendering fewer pixels and filling in the rest. Also smooths edges."),
    row("upscaling_quality", "Upscaling Quality", "Native AA renders at full resolution and looks best. Ultra Performance is fastest."),
    row("render_scale", "Render Scale", "Higher is sharper, lower is faster."),
    row(PRESET, "Quality Preset", "Sets textures, shadows and detail together."),
    row("texture_memory", "Texture Quality", "Low uses less VRAM."),
    row("texture_filtering", "Texture Filtering", "Keeps textures sharp at an angle."),
    row("shadow_maps", "Shadow Quality", "How sharp shadows are."),
    row("shadows", "Shadow Distance", "How far away shadows are drawn."),
    row("detail", "Detail Distance", "LOD distance of objects. Higher reduces pop-in but costs FPS."),
    row("foliage", "Foliage Distance", "LOD distance of grass and plants. Higher reduces pop-in but costs FPS."),
    row("foliage_shadows", "Foliage Shadows", "How far away plants cast shadows."),
    switch("ray_traced_shadows", "Ray-Traced Shadows", "More realistic shadows from the sun. Needs a fast graphics card."),
    switch("ray_traced_occlusion", "Ray-Traced AO", "More realistic shading in corners. Needs a fast graphics card."),
    row("field_of_view", "Field of View", "How much you see at once."),
    row("camera_distance", "Camera Distance", "How far the camera stays behind you."),

    row("sharpening", "Sharpening", "Makes the picture crisper."),
    switch("motion_blur", "Motion Blur", "Blurs fast movement."),
    switch("depth_of_field", "Depth of Field", "Blurs what is out of focus."),
    switch("bloom", "Bloom", "A glow around bright lights."),
    switch("vignette", "Vignette", "Darker corners of the picture."),
    switch("film_grain", "Film Grain", "Fine noise over the picture."),

    row("volume", "Volume", "How loud the game is."),
    row("audio_device", "Audio Device", "Where the sound comes out."),
    row("audio_channels", "Speaker Setup", "Automatic matches your audio device."),
    switch("mute_unfocused", "Mute in Background", "Mutes the game while another window is in front."),

    row("hud_size", "HUD Size", "The size of the HUD."),
    row("hud_width", "HUD Width", "How far the HUD spreads out on an ultrawide screen."),
    row("edge_distance", "HUD Edge Distance", "How far the HUD stays from the edges of the screen."),
    row("menu_size", "Menu Size", "The size of the menus."),
    row("cutscene_bars", "Cutscene Bars", "Black bars in cutscenes. Automatic hides them on an ultrawide screen."),
    row("perf_overlay", "Performance Overlay", "Shows the FPS and more in the corner."),
    later(row(LANGUAGE, "Language", "The language of the menus and texts.")),
    Def { switch: Some(["show", "skip"]), ..row("intro_logos", "Skip Intro Logos", "Starts at the title screen.") },
    switch("pause_unfocused", "Pause in Background", "Pauses the game while another window is in front."),

    input(row("mouse_sensitivity_x", "Mouse Sensitivity", "How fast the mouse turns the camera.")),
    input(row("mouse_sensitivity_y", "Vertical Sensitivity", "How fast the mouse looks up and down.")),
    input(switch("mouse_invert_x", "Invert Mouse X", "Moving the mouse right looks left.")),
    input(switch("mouse_invert_y", "Invert Mouse Y", "Moving the mouse forward looks down.")),
    switch("auto_center_camera", "Auto-Center Camera", "Turns the camera back behind you while you move."),
    row("button_prompts", "Button Prompts", "The buttons the game shows. Automatic follows what you play with."),
    input(row("vibration", "Vibration", "How strongly the controller vibrates.")),
    input(row("stick_dead_zone", "Stick Dead Zone", "How far a stick has to move before the game reacts.")),

    row("save_backups", "Backups to Keep", "How many backups to keep."),
    Def { switch: Some(["hide", "show"]), ..row("hidden_trophies", "Hidden Trophies", "Shows the names of hidden trophies.") },
];

pub fn def(key: &str) -> Option<&'static Def> {
    DEFS.iter().find(|d| d.key == key)
}

/// A page of the game's PC menu, and a tab of the launcher.
#[derive(Clone, Copy, Debug)]
pub struct Page {
    pub name: &'static str,
    pub help: &'static str,
    /// Its settings in order. (What else there is, keys and buttons, folders, trophies, is on pages of each program's own.)
    pub keys: &'static [&'static str],
}

#[rustfmt::skip]
pub const PAGES: [Page; 6] = [
    Page { name: "Display", help: "Window, resolution, frame rate and HDR.", keys: &["display_mode", "monitor", "render_resolution", "refresh_rate", "frame_limit", "vsync", "in_between_frames", "low_latency", "hdr", "hdr_white"] },
    Page { name: "Graphics", help: "Upscaling, quality, ray tracing and the camera.", keys: &["upscaling", "upscaling_quality", "render_scale", PRESET, "texture_memory", "texture_filtering", "shadow_maps", "shadows", "detail", "foliage", "foliage_shadows", "ray_traced_shadows", "ray_traced_occlusion", "field_of_view", "camera_distance"] },
    Page { name: "Effects", help: "Sharpening, blur, glow and other effects.", keys: &["sharpening", "motion_blur", "depth_of_field", "bloom", "vignette", "film_grain"] },
    Page { name: "Audio", help: "Volume and speakers.", keys: &["volume", "audio_device", "audio_channels", "mute_unfocused"] },
    Page { name: "Interface", help: "HUD, menus and overlay.", keys: &["hud_size", "hud_width", "edge_distance", "menu_size", "cutscene_bars", "perf_overlay", "intro_logos", "pause_unfocused"] },
    Page { name: "Controls", help: "Mouse and button prompts.", keys: &["mouse_sensitivity_x", "mouse_sensitivity_y", "mouse_invert_x", "mouse_invert_y", "auto_center_camera", "button_prompts", "vibration", "stick_dead_zone"] },
];
/// The page of that name.
pub fn page(name: &str) -> Option<&'static Page> {
    PAGES.iter().find(|p| p.name == name)
}

/// What this PC offers, for the values that depend on it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Here {
    /// The screens' names, the sizes and rates they can be set to, how large the picture is where the player leaves it to the port, and the rate in use.
    pub monitors: Vec<String>,
    pub sizes: Vec<(u32, u32)>,
    pub rates: Vec<u32>,
    pub screen: Option<(u32, u32)>,
    pub hz: Option<u32>,
    /// Whether the screen is set to HDR (None: not known).
    pub hdr: Option<bool>,
    /// Devices that play sound.
    pub sound: Vec<String>,
    /// The languages the player's copy holds, by settings.txt's names (none: not looked at yet).
    pub languages: Vec<&'static str>,
    pub dlss: bool,
    pub fsr: bool,
    pub xess: bool,
    pub reflex: bool,
    /// AMD's Anti-Lag 2 in the card's driver.
    pub anti_lag: bool,
    /// A card that could do DLSS, NVIDIA's file there or not.
    pub rtx: bool,
    /// Programs can ask what a ray meets.
    pub rays: bool,
    /// The game has said what the card can do. (Until then nothing is said of what it can't.)
    pub known: bool,
}

impl Here {
    fn flags(&self) -> [(&'static str, bool); 7] {
        [("dlss", self.dlss), ("fsr", self.fsr), ("xess", self.xess), ("reflex", self.reflex), ("antilag", self.anti_lag), ("rtx", self.rtx), ("rays", self.rays)]
    }
    /// As the game writes it down for the launcher (`Paths::this_pc`). The screens change too often to be in it.
    pub fn text(&self) -> String {
        let mut s = String::from("# What the game found on this PC, for the launcher.\n");
        for (k, v) in self.flags() {
            s += &format!("{k} = {}\n", if v { "on" } else { "off" });
        }
        for d in &self.sound {
            s += &format!("sound = {}\n", d.replace(['\r', '\n'], " "));
        }
        s
    }
    pub fn read(text: &str) -> Here {
        let mut h = Here { known: !text.trim().is_empty(), ..Here::default() };
        for (k, v) in text.lines().filter_map(crate::kv::split_line) {
            match k.as_str() {
                "dlss" => h.dlss = v == "on",
                "fsr" => h.fsr = v == "on",
                "xess" => h.xess = v == "on",
                "reflex" => h.reflex = v == "on",
                "antilag" => h.anti_lag = v == "on",
                "rtx" => h.rtx = v == "on",
                "rays" => h.rays = v == "on",
                "sound" => h.sound.push(v.to_string()),
                _ => {}
            }
        }
        h
    }
    /// The card could do DLSS, but NVIDIA's file for it isn't there: it stands in the list all the same, and whoever chooses it is asked whether to fetch that.
    pub fn lacks_dlss(&self) -> bool {
        self.rtx && !self.dlss
    }
}

pub const RATES: [u32; 7] = [30, 60, 90, 120, 144, 165, 240];
/// The resolutions offered besides what the screen can show: a picture may be larger than its screen, or of another shape.
pub const SIZES: [(u32, u32); 14] = [
    (1280, 720), (1280, 800), (1600, 900), (1920, 1080), (1920, 1200), (2560, 1080), (2560, 1440), (2560, 1600), (3440, 1440), (3840, 1080), (3840, 1600), (3840, 2160), (5120, 1440), (5120, 2160),
];
pub const SCALES: [u32; 9] = [50, 60, 70, 80, 90, 100, 125, 150, 200];

/// The settings that need a card with ray tracing.
fn by_rays(key: &str) -> bool {
    matches!(key, "ray_traced_shadows" | "ray_traced_occlusion")
}
/// What a setting is for, or why there is nothing to choose in it on this PC. (With that it needs a restart: `Def::later`.)
pub fn help(d: &Def, here: &Here) -> &'static str {
    if by_rays(d.key) && here.known && !here.rays { "This graphics card has no ray tracing." } else { d.help }
}

/// Settings that may do nothing as the others are (`idle`).
pub const IDLE: [&str; 10] = ["monitor", "refresh_rate", "hdr", "hdr_white", "upscaling_quality", "render_scale", "ray_traced_shadows", "ray_traced_occlusion", "hud_width", "mute_unfocused"];
/// What `idle` says.
pub const REASONS: [&str; 9] = [
    "You have only one screen.", "Only used in Fullscreen.", "Turn on HDR in your system's display settings first.", "Only used with HDR.", "Only used with Upscaling.", "Only used without Upscaling.",
    "This graphics card has no ray tracing.", "Only used on an ultrawide screen.", "The game already pauses in the background.",
];
/// Why a setting does nothing as things are: it is greyed out then, and says so. None: it counts. `get`: the settings as their files have them.
pub fn idle(key: &str, get: impl Fn(&str) -> Option<String>, here: &Here) -> Option<&'static str> {
    let of = |k: &str| get(k).unwrap_or_default();
    let upscales = !matches!(of("upscaling").as_str(), "" | "off");
    let wide = || {
        let own = of("render_resolution");
        let size = own.split_once('x').and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?))).or(here.screen);
        size.is_none_or(|(w, h): (u32, u32)| w as f32 / h.max(1) as f32 > 1.8)
    };
    match key {
        "monitor" if here.monitors.len() == 1 => Some("You have only one screen."),
        "refresh_rate" if of("display_mode") != "fullscreen" => Some("Only used in Fullscreen."),
        "hdr" if here.hdr == Some(false) => Some("Turn on HDR in your system's display settings first."),
        "hdr_white" if here.hdr == Some(false) || of("hdr") == "off" => Some("Only used with HDR."),
        "upscaling_quality" if !upscales => Some("Only used with Upscaling."),
        "render_scale" if upscales => Some("Only used without Upscaling."),
        k if by_rays(k) && here.known && !here.rays => Some("This graphics card has no ray tracing."),
        "hud_width" if !wide() => Some("Only used on an ultrawide screen."),
        "mute_unfocused" if of("pause_unfocused") == "on" => Some("The game already pauses in the background."),
        _ => None,
    }
}

/// How a resolution reads: with its shape where it is wider than most screens.
fn size_name((w, h): (u32, u32)) -> String {
    match w as f32 / h.max(1) as f32 {
        r if r > 3.2 => format!("{w} x {h} (Super Ultrawide)"),
        r if r > 2.2 => format!("{w} x {h} (Ultrawide)"),
        _ => format!("{w} x {h}"),
    }
}
/// What the four steps of these come to, of what the PS4 has (`settings::Quality`; the runtime's `quality` and `native::patches`), and what there is beyond them.
const REACHES: [(&str, ([u32; 4], &[u32])); 3] = [("detail", crate::settings::DETAIL), ("shadows", ([60, 100, 160, 240], &[])), ("foliage", crate::settings::FOLIAGE)];

/// What a setting can be set to here, and how each value reads; `now`, what it is, among them.
pub fn values(key: &str, here: &Here, now: &str) -> Vec<(String, String)> {
    let s = |a: &str, b: &str| (a.to_string(), b.to_string());
    let list = |l: &[(&str, &str)]| l.iter().map(|(a, b)| s(a, b)).collect::<Vec<_>>();
    // (Of the game's own.)
    let reads = |n: u32| if n == 100 { "100 % (Original)".to_string() } else { format!("{n} %") };
    let of_the_games = |l: &mut dyn Iterator<Item = u32>| l.map(|n| (n.to_string(), reads(n))).collect::<Vec<_>>();
    let percent = |l: &mut dyn Iterator<Item = u32>| l.map(|n| (n.to_string(), format!("{n} %"))).collect::<Vec<_>>();
    // (0.75 of the usual, 75 %.)
    let share = |n: f32| (format!("{n}"), format!("{} %", (n * 1000.0).round() / 10.0));
    if let Some([no, yes]) = def(key).and_then(|d| d.switch) {
        // (What the card can't do isn't offered; where it is on it can always be put off.)
        return if by_rays(key) && !here.rays && now != yes { list(&[(no, "Off")]) } else { list(&[(no, "Off"), (yes, "On")]) };
    }
    let mut v = match key {
        "frame_limit" => {
            let mut v: Vec<(String, String)> = RATES.iter().map(|n| (n.to_string(), n.to_string())).collect();
            v.push(("display".to_string(), here.hz.filter(|n| *n > 0).map_or("Match Screen".into(), |hz| format!("Match Screen ({hz})"))));
            v.push(s("none", "Unlimited"));
            v
        }
        "vsync" => list(&[("on", "On"), ("fast", "Fast"), ("off", "Off")]),
        "low_latency" => {
            // (NVIDIA's and AMD's ways where the card has them; one that is set without them does as On does, and reads so.)
            let on = if matches!(now, "reflex" | "boost") && !here.reflex || now == "antilag" && !here.anti_lag { now } else { "on" };
            let mut v = list(&[("off", "Off"), (on, "On")]);
            if here.reflex {
                v.extend(list(&[("reflex", "NVIDIA Reflex"), ("boost", "Reflex + Boost")]));
            }
            if here.anti_lag {
                v.extend(list(&[("antilag", "AMD Anti-Lag 2")]));
            }
            v
        }
        "in_between_frames" => list(&[("off", "Off"), ("auto", "Automatic"), ("2x", "2x"), ("3x", "3x"), ("4x", "4x")]),
        "render_resolution" => {
            let mut l: Vec<(u32, u32)> = here.sizes.iter().copied().filter(|z| z.0 >= 1280 && z.1 >= 720 && z.0 % 2 == 0 && z.1 % 2 == 0 && crate::settings::render_size_ok(*z)).chain(SIZES).collect();
            l.sort_by_key(|z| (z.0 * z.1, z.0));
            l.dedup();
            let own = here.screen.map_or("Automatic".into(), |(w, h)| format!("Automatic ({w} x {h})"));
            std::iter::once(("display".to_string(), own)).chain(l.into_iter().map(|z| (format!("{}x{}", z.0, z.1), size_name(z)))).collect()
        }
        "display_mode" => list(&[("windowed", "Windowed"), ("borderless", "Borderless"), ("fullscreen", "Fullscreen")]),
        "monitor" => std::iter::once(s("primary", "Automatic")).chain(here.monitors.iter().map(|n| s(n, n))).collect(),
        "refresh_rate" => std::iter::once(s("desktop", "Automatic")).chain(here.rates.iter().map(|r| (r.to_string(), format!("{r} Hz")))).collect(),
        // (The player's own mix is no step to go to: it is named where the settings are one.)
        PRESET => list(&presets::NAMES).into_iter().chain((now == CUSTOM).then(|| s(CUSTOM, "Custom"))).collect(),
        k if REACHES.iter().any(|r| r.0 == k) => {
            let (steps, beyond) = REACHES.iter().find(|r| r.0 == k).map_or(([100; 4], &[][..]), |r| r.1);
            crate::settings::Quality::ALL.iter().zip(steps).map(|(q, p)| (q.key().to_string(), reads(p))).chain(beyond.iter().map(|&p| (p.to_string(), reads(p)))).collect()
        }
        "shadow_maps" => list(&[("1024", "Original (PS4)"), ("2048", "High"), ("4096", "Max")]),
        "foliage_shadows" => list(&[("ps4", "Original (PS4)"), ("pro", "Original (PS4 Pro)")]),
        "texture_filtering" => list(&[("game", "Original (PS4)"), ("2x", "2x"), ("4x", "4x"), ("8x", "8x"), ("16x", "16x")]),
        // (How much of the card's memory the game's textures may take, in MiB: its own number is the last.)
        "texture_memory" => list(&[("auto", "Automatic"), ("1024", "Low"), ("5120", "Original (PS4)")]),
        // (In degrees. Not all of the game's letters have the sign for them.)
        "field_of_view" => {
            let mut l: Vec<u32> = (FOV_MIN..=FOV_MAX).step_by(5).chain([FOV]).collect();
            l.sort_unstable();
            l.dedup();
            l.into_iter().map(|n| (n.to_string(), if n == FOV { format!("{n} (Original)") } else { n.to_string() })).collect()
        }
        "camera_distance" => of_the_games(&mut CAMERA_DISTANCE.step_by(10)),
        "upscaling" => {
            // (The makers' that this PC can run, and the one that is set if it can't.)
            let can = |a: Upscaling| match a {
                Upscaling::Off => true,
                Upscaling::Dlss => here.dlss || here.rtx,
                Upscaling::Fsr => here.fsr,
                Upscaling::Xess => here.xess,
            };
            let name = |a: Upscaling| match a {
                Upscaling::Off => "Off",
                Upscaling::Dlss => "NVIDIA DLSS",
                Upscaling::Fsr => "AMD FSR",
                Upscaling::Xess => "Intel XeSS",
            };
            Upscaling::ALL.into_iter().filter(|a| can(*a) || a.key() == now).map(|a| s(a.key(), name(a))).collect()
        }
        "upscaling_quality" => {
            let name = |q: UpscalingQuality| match q {
                UpscalingQuality::Native => "Native AA",
                UpscalingQuality::Quality => "Quality",
                UpscalingQuality::Balanced => "Balanced",
                UpscalingQuality::Performance => "Performance",
                UpscalingQuality::UltraPerformance => "Ultra Performance",
            };
            UpscalingQuality::ALL.into_iter().map(|q| s(q.key(), name(q))).collect()
        }
        "render_scale" => {
            // (No finer than 2160 lines, which is the most the game's targets take.)
            let most = here.screen.map_or(RENDER_SCALE_MAX, |z| render_scale_max(z.1)).next_multiple_of(25);
            debug_assert!(SCALES[0] == RENDER_SCALE_MIN);
            let name = |n: u32| match n { 100 => "100 % (Native)".to_string(), 200 => "200 % (Supersampling)".to_string(), n => format!("{n} %") };
            SCALES.into_iter().filter(|n| *n <= most).map(|n| (n.to_string(), name(n))).collect()
        }
        "sharpening" => std::iter::once(s("0", "Off")).chain(percent(&mut (10..=100).step_by(10))).collect(),
        "hdr_white" => std::iter::once(s("desktop", "Match Desktop")).chain([80, 100, 150, 200, 250, 300, 400].map(|n| (n.to_string(), format!("{n} nits")))).collect(),
        "hud_size" | "menu_size" => percent(&mut (60..=150).step_by(10)),
        "edge_distance" => percent(&mut (0..=EDGE_MAX)),
        "hud_width" => list(&[("16:9", "Centered"), ("21:9", "21:9"), ("full", "Full Width")]),
        "cutscene_bars" => list(&[("auto", "Automatic"), ("on", "On"), ("off", "Off")]),
        "perf_overlay" => list(&[(Overlay::Off.key(), "Off"), (Overlay::Fps.key(), "FPS Only"), (Overlay::Detailed.key(), "Detailed")]),
        // (Each in its own words; those the player's copy hasn't got aren't offered.)
        LANGUAGE => {
            let there = |l: &&languages::Language| here.languages.is_empty() || here.languages.contains(&l.code) || l.code == now;
            std::iter::once(s(languages::AUTO, "Automatic")).chain(languages::ALL.iter().filter(there).map(|l| s(l.code, l.name))).collect()
        }
        "mouse_sensitivity_x" | "mouse_sensitivity_y" => {
            let own = (key == "mouse_sensitivity_y").then(|| s("same", "Same as Above"));
            own.into_iter().chain([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0].map(share)).collect()
        }
        "button_prompts" => list(&[("auto", "Automatic"), ("keyboard", "Keyboard & Mouse"), ("xbox", "Xbox"), ("playstation", "PlayStation")]),
        "vibration" => std::iter::once(s("0", "Off")).chain(percent(&mut (10..=100).step_by(10))).collect(),
        "stick_dead_zone" => std::iter::once(s("0", "Off")).chain(percent(&mut [5, 10, 15, 20, 25, 30, 40, 50].into_iter())).collect(),
        "audio_channels" => list(&[("auto", "Automatic"), ("stereo", "Stereo"), ("5.1", "5.1 Surround"), ("7.1", "7.1 Surround")]),
        "audio_device" => std::iter::once(s("auto", "Automatic")).chain(here.sound.iter().map(|n| s(n, n))).collect(),
        "volume" => percent(&mut (0..=100).step_by(5)),
        "save_backups" => list(&[("none", "Off"), ("5", "5"), ("10", "10"), ("20", "20"), ("50", "50"), ("100", "100")]),
        _ => return Vec::new(),
    };
    // (Something of the player's own, written into the file: where it belongs among numbers and sizes, else last.)
    if !now.is_empty() && index(&v, now).is_none() {
        let size = now.split_once('x').and_then(|(w, h)| Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?)));
        let own = match (key, now.parse::<f32>()) {
            ("frame_limit", Ok(_)) => format!("{now} (Custom)"),
            ("hdr_white", Ok(_)) => format!("{now} nits"),
            ("refresh_rate", Ok(_)) => format!("{now} Hz"),
            ("mouse_sensitivity_x" | "mouse_sensitivity_y", Ok(n)) => share(n).1,
            ("save_backups" | "field_of_view", Ok(_)) => now.to_string(),
            ("texture_memory", Ok(n)) => format!("{n} MB"),
            ("render_resolution", _) if size.is_some() => size_name(size.unwrap_or_default()),
            (_, Ok(_)) => format!("{now} %"),
            _ => now.to_string(),
        };
        let numbers = |f: &dyn Fn(&str) -> Option<f64>| {
            let n = f(now)?;
            let l: Vec<Option<f64>> = v.iter().map(|x| f(&x.0)).collect();
            let first = l.iter().position(|x| x.is_some())?;
            Some(l.iter().position(|x| x.is_some_and(|x| x > n)).unwrap_or(first + l.iter().flatten().count()))
        };
        let at = numbers(&|t| t.parse().ok()).or_else(|| numbers(&|t| t.split_once('x').and_then(|(w, h)| Some(w.parse::<f64>().ok()? * h.parse::<f64>().ok()?))));
        v.insert(at.unwrap_or(v.len()), (now.to_string(), own));
    }
    v
}

/// Which of the values that is; numbers by what they come to.
pub fn index(values: &[(String, String)], now: &str) -> Option<usize> {
    let number = now.parse::<f32>().ok();
    values.iter().position(|(v, _)| v.eq_ignore_ascii_case(now) || number.is_some() && v.parse::<f32>().ok() == number)
}

/// What a row is at, by the settings as their file has them.
pub fn now(key: &str, get: impl Fn(&str) -> Option<String>) -> String {
    let of = |k: &str| get(k).unwrap_or_default();
    match key {
        PRESET => presets::at(|k| get(k)).map_or(CUSTOM, |k| presets::NAMES[k].0).to_string(),
        // (What files from before they were called so say.)
        "in_between_frames" => crate::settings::Between::parse(&of(key)).map_or(of(key), |b| b.key().into()),
        "perf_overlay" => Overlay::parse(&of(key)).map_or(of(key), |o| o.key().into()),
        "save_backups" => match of(key).as_str() {
            "on" => crate::saves::KEEP.to_string(),
            "off" | "0" => "none".into(),
            n => n.into(),
        },
        _ => of(key),
    }
}

/// What a row's new value sets in the file.
pub fn sets(key: &str, value: &str) -> Vec<(&'static str, String)> {
    match key {
        PRESET => presets::sets(value),
        _ => def(key).map(|d| (d.key, value.to_string())).into_iter().collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::Bindings;
    use crate::kv::KvFile;
    use crate::settings::Settings;

    fn everything() -> Here {
        Here {
            monitors: vec!["A".into(), "B".into()],
            sizes: vec![(2560, 1440), (1024, 768), (3440, 1440)],
            rates: vec![165, 60],
            screen: Some((2560, 1440)),
            hz: Some(165),
            hdr: Some(true),
            sound: vec!["Speakers".into()],
            languages: vec!["en", "de"],
            dlss: true,
            fsr: true,
            xess: true,
            reflex: true,
            anti_lag: false,
            rtx: true,
            rays: true,
            known: true,
        }
    }
    /// Both files as they come.
    fn files() -> (KvFile, KvFile) {
        let (mut s, mut b) = (KvFile::parse(""), KvFile::parse(""));
        Settings::default().store(&mut s);
        Bindings::default().store(&mut b);
        (s, b)
    }

    #[test]
    fn every_value_offered_is_one_its_file_takes() {
        let (settings, input) = files();
        for here in [everything(), Here::default()] {
            for d in DEFS {
                let of = |k: &str| if d.input { &input } else { &settings }.get(k).map(str::to_string);
                let at = now(d.key, of);
                let v = values(d.key, &here, &at);
                assert!(!v.is_empty() && index(&v, &at).is_some(), "{}: {at}", d.key);
                for (value, name) in &v {
                    assert!(!name.is_empty(), "{} {value}", d.key);
                    let set = sets(d.key, value);
                    assert!(value == CUSTOM || !set.is_empty(), "{} {value}", d.key);
                    let text: String = set.iter().map(|(k, v)| format!("{k} = {v}\n")).collect();
                    let errs = if d.input { Bindings::parse(&text, None).1 } else { Settings::parse(&text).1 };
                    assert!(errs.is_empty(), "{}: {errs:?}", d.key);
                    // The row then shows it.
                    let mut f = if d.input { input.clone() } else { settings.clone() };
                    set.iter().for_each(|(k, v)| f.set(k, v));
                    if value != CUSTOM {
                        assert_eq!(&now(d.key, |k| f.get(k).map(str::to_string)), value, "{}", d.key);
                    }
                }
            }
        }
    }

    #[test]
    fn every_setting_has_its_place() {
        let on_pages: Vec<&str> = PAGES.iter().flat_map(|p| p.keys).copied().collect();
        for (i, k) in on_pages.iter().enumerate() {
            assert!(def(k).is_some() && !on_pages[..i].contains(k), "{k}");
        }
        // (On the launcher's first page, and on the pages of saves and achievements, which have more than settings.)
        for d in DEFS {
            assert!(on_pages.contains(&d.key) || matches!(d.key, LANGUAGE | "save_backups" | "hidden_trophies"), "{}", d.key);
        }
        // Whatever the files hold has a row or is known to have none.
        let (s, b) = files();
        let bound = |k: &str| crate::bindings::CONTROLS.iter().any(|c| k == c.name || k.strip_prefix("pad.") == Some(c.name));
        for (_, k, _) in s.entries().chain(b.entries()) {
            assert!(def(&k).is_some() || HIDDEN.contains(&k.as_str()) || k.ends_with("_dir") || bound(&k), "{k}");
        }
    }

    /// The owner's wish: short, and no colon or semicolon; and every one of them has its translations.
    #[test]
    fn texts_are_short_plain_and_listed() {
        let mut texts: Vec<String> = PAGES.iter().flat_map(|p| [p.name.to_string(), p.help.to_string()]).chain([RESTART.to_string()]).collect();
        for d in DEFS {
            assert!(d.label.chars().count() <= 22, "{}", d.label);
            texts.extend([d.label.to_string(), d.help.to_string()]);
            texts.extend(values(d.key, &Here { sound: vec![], monitors: vec![], ..everything() }, "").into_iter().map(|v| v.1));
        }
        texts.extend(IDLE.iter().filter_map(|k| idle(k, |_| None, &Here { known: true, hdr: Some(false), monitors: vec!["A".into()], screen: Some((1920, 1080)), ..Here::default() })).map(str::to_string));
        let names = ["PlayStation", "Xbox", "NVIDIA DLSS", "AMD FSR", "Intel XeSS", "NVIDIA Reflex", "Reflex + Boost", "AMD Anti-Lag 2"];
        for t in &texts {
            // (Shapes like 21:9 keep their colon; names, and numbers with what they count, are the same in every language.)
            let same = names.contains(&t.as_str()) || languages::ALL.iter().any(|l| l.name == t) || t.chars().filter(|c| c.is_alphabetic()).count() <= 4 && t.starts_with(|c: char| c.is_ascii_digit());
            assert!((same || !t.contains([':', ';'])) && t.chars().count() <= 100, "{t}");
            assert!(same || crate::words::listed(t), "not in words/en.txt: {t}");
        }
    }

    #[test]
    fn what_is_the_players_own_is_shown() {
        let here = everything();
        let at = |k: &str, now: &str| {
            let v = values(k, &here, now);
            let i = index(&v, now).unwrap();
            (i, v[i].1.clone())
        };
        assert_eq!(at("frame_limit", "157"), (5, "157 (Custom)".into()));
        assert_eq!(at("frame_limit", "300"), (7, "300 (Custom)".into()));
        assert_eq!(at("frame_limit", "display"), (7, "Match Screen (165)".into()));
        assert_eq!(at("mouse_sensitivity_x", "1.0"), (9, "100 %".into()));
        assert_eq!(at("mouse_sensitivity_x", "0.65"), (6, "65 %".into()));
        assert_eq!((at("mouse_sensitivity_y", "same"), at("mouse_sensitivity_y", "0.333")), ((0, "Same as Above".into()), (4, "33.3 %".into())));
        assert_eq!((at("save_backups", "none"), at("save_backups", "7")), ((0, "Off".into()), (2, "7".into())));
        assert_eq!((at("render_resolution", "display").1, at("render_resolution", "3440x1440").1, at("render_resolution", "5120x1440").1), ("Automatic (2560 x 1440)".into(), "3440 x 1440 (Ultrawide)".into(), "5120 x 1440 (Super Ultrawide)".into()));
        assert_eq!((at("render_resolution", "1360x764"), at("render_resolution", "2048x1152").1), ((3, "1360 x 764".into()), "2048 x 1152".into()));
        assert_eq!((at("volume", "37"), at("field_of_view", "82"), at("texture_memory", "2048")), ((8, "37 %".into()), (6, "82".into()), (2, "2048 MB".into())));
        assert_eq!((at("field_of_view", "68").1, at("detail", "ps4").1, at("shadows", "low").1, at("render_scale", "100").1), ("68 (Original)".into(), "100 % (Original)".into(), "60 %".into(), "100 % (Native)".into()));
        assert_eq!((at("low_latency", "reflex").1, at("language", "de").1, at("in_between_frames", "2x").1), ("NVIDIA Reflex".into(), "Deutsch".into(), "2x".into()));
        // (On a PC without Reflex it reads as what it does.)
        assert_eq!(values("low_latency", &Here::default(), "boost")[1], ("boost".to_string(), "On".to_string()));
        assert_eq!(values("low_latency", &Here::default(), "antilag")[1], ("antilag".to_string(), "On".to_string()));
        assert_eq!(values("low_latency", &Here { anti_lag: true, ..Here::default() }, "antilag").last().unwrap().1, "AMD Anti-Lag 2");
        // (Only the languages this copy has, and the one that is set.)
        assert_eq!((values("language", &here, "auto").len(), values("language", &here, "ja").len(), values("language", &Here::default(), "auto").len()), (3, 4, languages::ALL.len() + 1));
    }

    #[test]
    fn what_the_card_cant_do_is_shown_and_says_why() {
        let (none, d) = (Here { known: true, ..Here::default() }, def("ray_traced_shadows").unwrap());
        assert_eq!((values(d.key, &none, "off").len(), values(d.key, &none, "on").len(), values(d.key, &everything(), "off").len()), (1, 2, 2));
        assert_eq!((help(d, &none), help(d, &everything()), help(d, &Here::default())), ("This graphics card has no ray tracing.", d.help, d.help));
        assert_eq!(help(def("volume").unwrap(), &none), "How loud the game is.");
        // DLSS stands in the list of every RTX card, with NVIDIA's file or without.
        let names = |h: &Here| values("upscaling", h, "off").into_iter().map(|v| v.0).collect::<Vec<_>>();
        let bare = Here { rtx: true, fsr: true, known: true, ..Here::default() };
        assert_eq!((names(&bare), names(&none)), (vec!["off".to_string(), "dlss".into(), "fsr".into()], vec!["off".to_string()]));
        assert!(bare.lacks_dlss() && !everything().lacks_dlss() && !none.lacks_dlss());
    }

    #[test]
    fn what_does_nothing_now_says_why() {
        let (mut f, _) = files();
        let here = everything();
        let why = |f: &KvFile, k: &str| idle(k, |k| f.get(k).map(str::to_string), &here);
        assert_eq!([why(&f, "refresh_rate"), why(&f, "upscaling_quality"), why(&f, "render_scale"), why(&f, "hud_width"), why(&f, "monitor")], [Some("Only used in Fullscreen."), Some("Only used with Upscaling."), None, Some("Only used on an ultrawide screen."), None]);
        for (k, v) in [("display_mode", "fullscreen"), ("upscaling", "fsr"), ("hdr", "off"), ("render_resolution", "3440x1440"), ("pause_unfocused", "on")] {
            f.set(k, v);
        }
        assert_eq!([why(&f, "refresh_rate"), why(&f, "upscaling_quality"), why(&f, "render_scale"), why(&f, "hud_width"), why(&f, "hdr")], [None, None, Some("Only used without Upscaling."), None, None]);
        assert!(why(&f, "hdr_white").is_some() && why(&f, "mute_unfocused").is_some());
        for k in PAGES.iter().flat_map(|p| p.keys) {
            let why = idle(k, |k| f.get(k).map(str::to_string), &Here { known: true, hdr: Some(false), monitors: vec!["A".into()], ..Here::default() });
            assert!(IDLE.contains(k) || why.is_none(), "{k}");
            assert!(why.is_none_or(|w| REASONS.contains(&w)), "{k}");
        }
    }

    /// The player's own mix of settings is named, but isn't among the steps to choose from.
    #[test]
    fn a_mix_of_ones_own() {
        let names = |now: &str| values(PRESET, &everything(), now).into_iter().map(|v| v.1).collect::<Vec<_>>();
        assert_eq!((names("ps4"), names(CUSTOM)), (vec!["Low".to_string(), "Original (PS4)".into(), "Original (PS4 Pro)".into(), "High".into(), "Max".into()], vec!["Low".to_string(), "Original (PS4)".into(), "Original (PS4 Pro)".into(), "High".into(), "Max".into(), "Custom".into()]));
    }

    #[test]
    fn what_older_files_say() {
        let of = |key: &str, v: &'static str| now(key, |_| Some(v.into()));
        assert_eq!((of("save_backups", "on"), of("save_backups", "off"), of("save_backups", "50")), ("20".into(), "none".into(), "50".into()));
        assert_eq!((of("in_between_frames", "on"), of("in_between_frames", "off"), of("in_between_frames", "2"), of("perf_overlay", "on")), ("auto".into(), "off".into(), "3x".into(), "detailed".into()));
    }

    #[test]
    fn what_a_pc_offers_is_read_as_it_was_written() {
        let h = Here { monitors: vec![], sizes: vec![], rates: vec![], screen: None, hz: None, hdr: None, languages: vec![], ..everything() };
        assert_eq!(Here::read(&h.text()), h);
        assert_eq!(Here::read(""), Here::default());
    }
}
