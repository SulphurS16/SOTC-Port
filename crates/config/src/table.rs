//! Every PC setting once, for the pages in the game's menus and for the launcher: its key in settings.txt or input.txt, its name, what it does, what it can be set to and how
//! each value reads; and the pages they stand on.
//!
//! All texts here are short, without colons and semicolons, in every language (the owner, 2026-12-24; a test holds them to it). Where a setting does what one of another port
//!  port does it has that one's name and words, and stands in that one's order (its `crates/config/src/list.rs` and `shown.rs`), so that both ports read alike.
//!
//! Three rows stand for several settings or for a part of one (`sets`, `now`): the preset, the render scale (`render_scale` above the screen's size, `upscaling` below it) and the
//! window's size.

use crate::presets;
use crate::settings::{AntiAliasing, Aspect, CAMERA_DISTANCE, EDGE_MAX, FOV_MAX, FOV_MIN, RENDER_SCALE_MAX, Upscaling, render_scale_max};

pub struct Def {
    pub key: &'static str,
    pub label: &'static str,
    pub help: &'static str,
    /// On or off, by these two values.
    pub switch: Option<[&'static str; 2]>,
    /// In input.txt instead of settings.txt.
    pub input: bool,
}

const fn row(key: &'static str, label: &'static str, help: &'static str) -> Def {
    Def { key, label, help, switch: None, input: false }
}
const fn switch(key: &'static str, label: &'static str, help: &'static str) -> Def {
    Def { switch: Some(["off", "on"]), ..row(key, label, help) }
}
const fn input(d: Def) -> Def {
    Def { input: true, ..d }
}

/// The rows that stand for several settings.
pub const PRESET: &str = "preset";
pub const SCALE: &str = "scale";
pub const WINDOW: &str = "window_size";
/// The preset's value where the settings are at none of its steps.
pub const CUSTOM: &str = "custom";
/// The value that stands for a number of the player's own.
pub const OWN: &str = "own";

#[rustfmt::skip]
pub const DEFS: &[Def] = &[
    row("frame_limit", "Frame Rate Limit", "The most frames per second."),
    row("vsync", "V-Sync", "Stops tearing. Off has the least delay."),
    row("low_latency", "Low Latency", "Starts each frame as late as possible for faster response."),
    row("in_between_frames", "Frames In Between", "Draws more frames for smoother motion when the card has time."),
    row("render_resolution", "Resolution", "The size of the picture."),
    row("aspect_ratio", "Aspect Ratio", "The shape of the picture."),
    row("display_mode", "Window Mode", "Alt+Enter switches between a window and the whole screen."),
    row(WINDOW, "Window Size", "The size of the window."),
    row("scaling", "Image Fit", "How the picture fits a window of another shape."),
    row("monitor", "Monitor", "The screen the game is on."),
    row("refresh_rate", "Refresh Rate", "The screen's rate in fullscreen."),
    switch("perf_overlay", "Performance Overlay", "Shows the frame rate and more in the corner."),

    row(PRESET, "Quality Preset", "Sets filtering, shadows and detail together."),
    row("texture_filtering", "Texture Filtering", "Keeps textures sharp at an angle."),
    row("texture_memory", "Texture Memory", "How much video memory textures may use."),
    row("shadow_maps", "Shadow Quality", "How sharp shadows are."),
    row("shadows", "Shadow Distance", "How far shadows reach."),
    row("detail", "Detail Distance", "How far away models keep their detail."),
    row("foliage", "Foliage Distance", "How far away grass and small plants grow."),
    switch("ray_traced_occlusion", "Ray-Traced AO", "Truer shading in corners."),
    switch("ray_traced_shadows", "Ray-Traced Shadows", "Truer shadows of the sun."),
    row("field_of_view", "Field of View", "How much you see at once."),
    row("camera_distance", "Camera Distance", "How far the camera stays behind you."),

    row("anti_aliasing", "Anti-Aliasing", "Smooths edges. DLSS, FSR and XeSS also upscale at a lower Render Scale."),
    row(SCALE, "Render Scale", "Lower is faster. Higher is smoother."),
    row("sharpening", "Sharpening", "Makes the picture crisper."),
    row("filter", "Window Scaling", "How the picture is enlarged to the window. Bicubic is sharper."),
    Def { switch: Some(["off", "auto"]), ..row("hdr", "HDR", "Needs HDR turned on in the system.") },
    row("hdr_white", "HDR Brightness", "How bright white is in HDR."),
    row("hud_size", "HUD Size", "The size of the HUD."),
    row("edge_distance", "HUD Edge Distance", "How far the HUD stays from the screen's edges."),
    row("hud_width", "HUD Width", "Where the HUD sits on wide screens."),
    row("menu_size", "Menu Size", "The size of the menus."),
    row("cutscene_bars", "Cutscene Bars", "Black bars in cutscenes. Automatic leaves them out on wide screens."),

    switch("motion_blur", "Motion Blur", "Blurs fast movement."),
    switch("depth_of_field", "Depth of Field", "Blurs what is out of focus."),
    switch("bloom", "Bloom", "A glow around bright lights."),
    switch("vignette", "Vignette", "Darker corners of the picture."),
    switch("film_grain", "Film Grain", "Fine noise over the picture."),

    input(switch("mouse_look", "Mouse Look", "The mouse turns the camera.")),
    input(row("mouse_sensitivity_x", "Mouse Sensitivity", "How fast the mouse turns the camera.")),
    input(row("mouse_sensitivity_y", "Vertical Sensitivity", "How fast the mouse turns the camera up and down.")),
    input(switch("mouse_invert_x", "Invert Mouse X", "Moving the mouse right looks left.")),
    input(switch("mouse_invert_y", "Invert Mouse Y", "Moving the mouse forward looks down.")),
    input(switch("menu_mouse", "Mouse in Menus", "Left click selects. Right click goes back.")),
    row("button_prompts", "Button Prompts", "The buttons the game shows. Automatic follows the last device used."),
    input(row("vibration", "Vibration", "How strongly the controller vibrates.")),
    input(row("stick_dead_zone", "Stick Dead Zone", "How far a worn stick may rest from its middle.")),

    row("audio_channels", "Speaker Setup", "Automatic follows the audio device."),
    row("audio_device", "Audio Device", "The device that plays the sound."),
    row("volume", "Volume", "How loud the game is."),
    switch("mute_unfocused", "Mute in Background", "Mutes the game while another window is in front."),
    switch("pause_unfocused", "Pause in Background", "Pauses the game while another window is in front."),
    Def { switch: Some(["show", "skip"]), ..row("intro_logos", "Skip Intro Logos", "Starts at the title screen.") },
    row("save_backups", "Save Backups", "How many backups to keep."),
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
    /// Its settings in order. (What else stands on it is each program's own: keys and buttons, folders, trophies.)
    pub keys: &'static [&'static str],
}

#[rustfmt::skip]
pub const PAGES: [Page; 6] = [
    Page { name: "Display", help: "Frame rate, resolution, screen and window.", keys: &["frame_limit", "vsync", "low_latency", "in_between_frames", "render_resolution", "aspect_ratio", "display_mode", WINDOW, "scaling", "monitor", "refresh_rate", "perf_overlay"] },
    Page { name: "Graphics", help: "Quality, ray tracing and the camera.", keys: &[PRESET, "texture_filtering", "texture_memory", "shadow_maps", "shadows", "detail", "foliage", "ray_traced_occlusion", "ray_traced_shadows", "field_of_view", "camera_distance"] },
    Page { name: "Image", help: "Anti-aliasing, upscaling, HUD and menus.", keys: &["anti_aliasing", SCALE, "sharpening", "filter", "hdr", "hdr_white", "hud_size", "edge_distance", "hud_width", "menu_size", "cutscene_bars"] },
    Page { name: "Effects", help: "Blur, glow and other effects.", keys: &["motion_blur", "depth_of_field", "bloom", "vignette", "film_grain"] },
    Page { name: "Controls", help: "Mouse, button prompts, keys and buttons.", keys: &["mouse_look", "mouse_sensitivity_x", "mouse_sensitivity_y", "mouse_invert_x", "mouse_invert_y", "menu_mouse", "button_prompts", "vibration", "stick_dead_zone"] },
    Page { name: "General", help: "Sound, logos and more.", keys: &["audio_channels", "audio_device", "volume", "mute_unfocused", "pause_unfocused", "intro_logos"] },
];
/// The pages by what they are for.
pub const DISPLAY: usize = 0;
pub const GRAPHICS: usize = 1;
pub const IMAGE: usize = 2;
pub const EFFECTS: usize = 3;
pub const CONTROLS: usize = 4;
pub const GENERAL: usize = 5;

/// What this PC offers, for the values that depend on it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Here {
    /// The screens' names, the rates they have, and the size and rate of the one in use.
    pub monitors: Vec<String>,
    pub rates: Vec<u32>,
    pub screen: Option<(u32, u32)>,
    pub hz: Option<u32>,
    /// Devices that play sound.
    pub sound: Vec<String>,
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
}

pub const RATES: [u32; 7] = [30, 60, 90, 120, 144, 165, 240];
/// The render resolutions offered besides the screen's own.
pub const SIZES: [(u32, u32); 6] = [(1280, 720), (1600, 900), (1920, 1080), (2560, 1440), (3200, 1800), (3840, 2160)];

fn on(v: &str) -> bool {
    matches!(v, "on" | "auto" | "show" | "skip")
}

/// The settings that need a card with ray tracing.
fn by_rays(key: &str) -> bool {
    matches!(key, "ray_traced_shadows" | "ray_traced_occlusion")
}
/// What a setting is for, or why there is nothing to choose in it on this PC.
pub fn help(d: &Def, here: &Here) -> &'static str {
    if by_rays(d.key) && here.known && !here.rays { "This graphics card has no ray tracing." } else { d.help }
}

/// What a setting can be set to here, and how each value reads; `now`, what it is, among them.
pub fn values(key: &str, here: &Here, now: &str) -> Vec<(String, String)> {
    let s = |a: &str, b: &str| (a.to_string(), b.to_string());
    let list = |l: &[(&str, &str)]| l.iter().map(|(a, b)| s(a, b)).collect::<Vec<_>>();
    let percent = |l: &mut dyn Iterator<Item = u32>| l.map(|n| (n.to_string(), format!("{n} %"))).collect::<Vec<_>>();
    let size = |(w, h): (u32, u32)| (format!("{w}x{h}"), format!("{w} x {h}"));
    // (0.75 of the usual, 75 %.)
    let share = |n: f32| (format!("{n}"), format!("{} %", (n * 1000.0).round() / 10.0));
    if let Some([no, yes]) = def(key).and_then(|d| d.switch) {
        // (Skipping and showing are both "on" for what the row asks.)
        debug_assert!(!on(no) || matches!(no, "show"));
        // (What the card can't do isn't offered; where it is on it can always be put off.)
        return if by_rays(key) && !here.rays && now != yes { list(&[(no, "Off")]) } else { list(&[(no, "Off"), (yes, "On")]) };
    }
    let mut v = match key {
        "frame_limit" => {
            let mut v: Vec<(String, String)> = RATES.iter().map(|n| (n.to_string(), n.to_string())).collect();
            v.push(("display".to_string(), here.hz.filter(|n| *n > 0).map_or("Display".into(), |hz| format!("Display ({hz})"))));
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
        "in_between_frames" => list(&[("off", "Off"), ("auto", "Automatic"), ("1", "1"), ("2", "2"), ("3", "3")]),
        "render_resolution" => std::iter::once(("display".to_string(), here.screen.map_or("Automatic".into(), |(w, h)| format!("Automatic ({w} x {h})")))).chain(SIZES.map(size)).collect(),
        "aspect_ratio" => Aspect::ALL.iter().map(|a| s(a.key(), &if *a == Aspect::Display { "Automatic".to_string() } else { a.key().replace(':', "/") })).collect(),
        "display_mode" => list(&[("windowed", "Windowed"), ("borderless", "Borderless"), ("fullscreen", "Fullscreen")]),
        "monitor" => std::iter::once(s("primary", "Automatic")).chain(here.monitors.iter().map(|n| s(n, n))).collect(),
        "refresh_rate" => std::iter::once(s("desktop", "Automatic")).chain(here.rates.iter().map(|r| (r.to_string(), format!("{r} Hz")))).collect(),
        WINDOW => std::iter::once(s("0x0", "Automatic")).chain(SIZES[..4].iter().map(|z| size(*z))).collect(),
        "scaling" => list(&[("fit", "Black Bars"), ("stretch", "Stretch")]),
        // (The player's own mix is no step to go to: it is named where the settings are one.)
        PRESET => list(&presets::NAMES).into_iter().chain((now == CUSTOM).then(|| s(CUSTOM, "Custom"))).collect(),
        "detail" | "shadows" | "foliage" => list(&presets::NAMES),
        "shadow_maps" => list(&[("1024", "PS4"), ("2048", "High"), ("4096", "Max")]),
        "texture_filtering" => list(&[("game", "PS4"), ("2x", "2x"), ("4x", "4x"), ("8x", "8x"), ("16x", "16x")]),
        "texture_memory" => list(&[("auto", "Automatic"), ("1024", "1 GB"), ("1536", "1.5 GB"), ("2048", "2 GB"), ("3072", "3 GB"), ("4096", "4 GB"), ("5120", "5 GB")]),
        "field_of_view" => percent(&mut (FOV_MIN..=FOV_MAX).step_by(5)),
        "camera_distance" => percent(&mut CAMERA_DISTANCE.step_by(10)),
        "anti_aliasing" => {
            // (The makers' that this PC can run, and the one that is set if it can't.)
            let can = |a: AntiAliasing| match a {
                AntiAliasing::Game => true,
                AntiAliasing::Dlss => here.dlss,
                AntiAliasing::Fsr => here.fsr,
                AntiAliasing::Xess => here.xess,
            };
            let name = |a: AntiAliasing| match a {
                AntiAliasing::Game => "Game's Filter",
                AntiAliasing::Dlss => "NVIDIA DLSS",
                AntiAliasing::Fsr => "AMD FSR",
                AntiAliasing::Xess => "Intel XeSS",
            };
            [AntiAliasing::Game, AntiAliasing::Dlss, AntiAliasing::Fsr, AntiAliasing::Xess].into_iter().filter(|a| can(*a) || a.key() == now).map(|a| s(a.key(), name(a))).collect()
        }
        SCALE => {
            // (No finer than 2160 lines, which is the most the game's targets take.)
            let most = here.screen.map_or(RENDER_SCALE_MAX, |z| render_scale_max(z.1)).next_multiple_of(25);
            let mut v: Vec<(String, String)> = [200, 175, 150, 125].into_iter().filter(|n| *n <= most).map(|n| (n.to_string(), if n == 200 { "200 % (Supersampling)".into() } else { format!("{n} %") })).collect();
            v.extend(Upscaling::ALL.iter().map(|u| (u.key().to_string(), format!("{:.0} % ({})", u.scale() * 100.0, u.label()))));
            v
        }
        "sharpening" => std::iter::once(s("0", "Off")).chain(percent(&mut (10..=100).step_by(10))).collect(),
        "filter" => list(&[("bicubic", "Bicubic"), ("smooth", "Bilinear"), ("sharp", "Sharp Pixels")]),
        "hdr_white" => std::iter::once(s("desktop", "Same as Desktop")).chain([80, 100, 150, 200, 250, 300, 400].map(|n| (n.to_string(), format!("{n} nits")))).collect(),
        "hud_size" | "menu_size" => percent(&mut (60..=150).step_by(10)),
        "edge_distance" => percent(&mut (0..=EDGE_MAX)),
        "hud_width" => list(&[("16:9", "Centred"), ("21:9", "21/9"), ("full", "Full Width")]),
        "cutscene_bars" => list(&[("auto", "Automatic"), ("on", "On"), ("off", "Off")]),
        "mouse_sensitivity_x" | "mouse_sensitivity_y" => {
            let own = (key == "mouse_sensitivity_y").then(|| s("same", "Same"));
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
    // (Something of the player's own, written into the file: where it belongs among numbers, else last.)
    if !now.is_empty() && index(&v, now).is_none() {
        let own = match (key, now.parse::<f32>()) {
            ("frame_limit", Ok(_)) => format!("{now} (Custom)"),
            ("hdr_white", Ok(_)) => format!("{now} nits"),
            ("refresh_rate", Ok(_)) => format!("{now} Hz"),
            ("mouse_sensitivity_x" | "mouse_sensitivity_y", Ok(n)) => share(n).1,
            ("save_backups", Ok(_)) => now.to_string(),
            ("texture_memory", Ok(n)) => format!("{n} MB"),
            (_, Ok(_)) => format!("{now} %"),
            _ => now.replace('x', if now.bytes().all(|b| b.is_ascii_digit() || b == b'x') { " x " } else { "x" }),
        };
        let at = now.parse::<f32>().ok().and_then(|n| {
            let numbers: Vec<Option<f32>> = v.iter().map(|x| x.0.parse().ok()).collect();
            let first = numbers.iter().position(|x| x.is_some())?;
            // (Numbers that go down are the render scale's, which has its place for each.)
            Some(numbers.iter().position(|x| x.is_some_and(|x| x > n)).unwrap_or(first + numbers.iter().flatten().count()))
        });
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
        PRESET => presets::at(&of_some(&get)).map_or(CUSTOM, |k| presets::NAMES[k].0).to_string(),
        SCALE => match (of("upscaling").as_str(), of("render_scale")) {
            ("" | "native", s) if s.parse::<u32>().is_ok_and(|n| n > 100) => s,
            ("", _) => Upscaling::Native.key().into(),
            (u, _) => u.to_string(),
        },
        WINDOW => format!("{}x{}", or_zero(&of("window_width")), or_zero(&of("window_height"))),
        // (What files from before they had numbers say.)
        "in_between_frames" if of(key) == "on" => "auto".into(),
        "save_backups" => match of(key).as_str() {
            "on" => crate::saves::KEEP.to_string(),
            "off" | "0" => "none".into(),
            n => n.into(),
        },
        _ => of(key),
    }
}
fn or_zero(v: &str) -> &str {
    if v.is_empty() { "0" } else { v }
}
fn of_some(get: &impl Fn(&str) -> Option<String>) -> impl Fn(&str) -> Option<String> + '_ {
    move |k| get(k)
}

/// What a row's new value sets in the file.
pub fn sets(key: &str, value: &str) -> Vec<(&'static str, String)> {
    match key {
        PRESET => presets::sets(value),
        SCALE => match value.parse::<u32>() {
            Ok(n) => vec![("render_scale", n.to_string()), ("upscaling", Upscaling::Native.key().into())],
            Err(_) => vec![("render_scale", "100".into()), ("upscaling", value.into())],
        },
        WINDOW => {
            let (w, h) = value.split_once('x').unwrap_or(("0", "0"));
            vec![("window_width", w.trim().into()), ("window_height", h.trim().into())]
        }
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
        Here { monitors: vec!["A".into(), "B".into()], rates: vec![165, 60], screen: Some((2560, 1440)), hz: Some(165), sound: vec!["Speakers".into()], dlss: true, fsr: true, xess: true, reflex: true, anti_lag: false, rtx: true, rays: true, known: true }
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
        // (On the pages of saves and achievements, which have more than settings.)
        for d in DEFS {
            assert!(on_pages.contains(&d.key) || matches!(d.key, "save_backups" | "hidden_trophies"), "{}", d.key);
        }
    }

    /// The owner's wish: short, and no colon or semicolon.
    #[test]
    fn texts_are_short_and_plain() {
        let mut texts: Vec<String> = PAGES.iter().flat_map(|p| [p.name.to_string(), p.help.to_string()]).collect();
        for d in DEFS {
            assert!(d.label.chars().count() <= 22, "{}", d.label);
            texts.extend([d.label.to_string(), d.help.to_string()]);
            texts.extend(values(d.key, &everything(), "").into_iter().map(|v| v.1));
        }
        for t in &texts {
            assert!(!t.contains([':', ';']) && t.chars().count() <= 75, "{t}");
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
        assert_eq!(at("frame_limit", "display"), (7, "Display (165)".into()));
        assert_eq!(at("mouse_sensitivity_x", "1.0"), (9, "100 %".into()));
        assert_eq!(at("mouse_sensitivity_x", "0.65"), (6, "65 %".into()));
        assert_eq!((at("mouse_sensitivity_y", "same"), at("mouse_sensitivity_y", "0.333")), ((0, "Same".into()), (4, "33.3 %".into())));
        assert_eq!((at("save_backups", "none"), at("save_backups", "7")), ((0, "Off".into()), (2, "7".into())));
        assert_eq!(at("render_resolution", "3440x1440").1, "3440 x 1440");
        assert_eq!(at("volume", "37"), (8, "37 %".into()));
        assert_eq!(at("aspect_ratio", "16:9").1, "16/9");
        assert_eq!(at("low_latency", "reflex").1, "NVIDIA Reflex");
        // (On a PC without Reflex it reads as what it does.)
        assert_eq!(values("low_latency", &Here::default(), "boost")[1], ("boost".to_string(), "On".to_string()));
        assert_eq!(values("low_latency", &Here::default(), "antilag")[1], ("antilag".to_string(), "On".to_string()));
        assert_eq!(values("low_latency", &Here { anti_lag: true, ..Here::default() }, "antilag").last().unwrap().1, "AMD Anti-Lag 2");
    }

    #[test]
    fn what_the_card_cant_do_is_shown_and_says_why() {
        let (none, d) = (Here { known: true, ..Here::default() }, def("ray_traced_shadows").unwrap());
        assert_eq!((values(d.key, &none, "off").len(), values(d.key, &none, "on").len(), values(d.key, &everything(), "off").len()), (1, 2, 2));
        assert_eq!((help(d, &none), help(d, &everything()), help(d, &Here::default())), ("This graphics card has no ray tracing.", d.help, d.help));
        assert_eq!(help(def("volume").unwrap(), &none), "How loud the game is.");
    }

    /// The player's own mix of settings is named, but isn't among the steps to choose from.
    #[test]
    fn a_mix_of_ones_own() {
        let names = |now: &str| values(PRESET, &everything(), now).into_iter().map(|v| v.1).collect::<Vec<_>>();
        assert_eq!((names("ps4"), names(CUSTOM)), (vec!["Low".to_string(), "PS4".into(), "High".into(), "Max".into()], vec!["Low".to_string(), "PS4".into(), "High".into(), "Max".into(), "Custom".into()]));
    }

    #[test]
    fn what_older_files_say() {
        let of = |key: &str, v: &'static str| now(key, |_| Some(v.into()));
        assert_eq!((of("save_backups", "on"), of("save_backups", "off"), of("save_backups", "50")), ("20".into(), "none".into(), "50".into()));
        assert_eq!((of("in_between_frames", "on"), of("in_between_frames", "off"), of("in_between_frames", "2")), ("auto".into(), "off".into(), "2".into()));
    }

    #[test]
    fn what_a_pc_offers_is_read_as_it_was_written() {
        let h = Here { monitors: vec![], rates: vec![], screen: None, hz: None, ..everything() };
        assert_eq!(Here::read(&h.text()), h);
        assert_eq!(Here::read(""), Here::default());
    }
}
