//! Settings chosen for the PC at the first start (no settings.txt yet): how fast the graphics card is (a short measurement, `hwprobe`) and what a frame of the game costs tell
//! how large the picture can be drawn and how fine; the card's memory how large its textures. Estimates: one card is known (an RTX 4090), the others are told from it by one
//! kind of work. The player changes any of them in the game's Settings, PC Settings.

/// What the runtime found (`hwprobe`).
#[derive(Clone, Debug, Default)]
pub struct Hardware {
    pub gpu_name: String,
    /// PCI vendor id (0x10de NVIDIA, 0x1002 AMD, 0x8086 Intel).
    pub gpu_vendor: u32,
    pub discrete: bool,
    /// NVIDIA's DLSS can run: an RTX card, and NVIDIA's own file for it is there (it doesn't come with the port).
    pub dlss: bool,
    /// The largest device-local memory heap, MiB.
    pub vram_mib: u64,
    /// A step of work of the kind the game's frames are made of, milliseconds.
    pub step_ms: Option<f32>,
    /// A step of sums alone.
    pub sums_ms: Option<f32>,
    /// Logical processors.
    pub threads: usize,
    pub ram_mib: u64,
    /// The display's current mode: width, height, refresh rate.
    pub display: Option<(u32, u32, u32)>,
}

/// Those steps on the card the frames below were measured with.
const STEP: f32 = 0.17;
const SUMS: f32 = 0.10;
/// A card in the processor shares its power and the PC's memory with everything else, and the short measurement sees it at its fastest. (The Arc of a Core Ultra 9 185H has a seventeenth of that card's arithmetic and
/// took fifty times as long for the game on battery, a player's log of 2026-12-31.)
const SHARED: f32 = 1.5;
/// A frame at the plain before the Shrine, the heaviest place known, on that card with detail and shadows as on the PS4 (2026-12-24, the shortest of many): millions of points
/// and milliseconds.
const FRAMES: [(f32, f32); 4] = [(0.92, 2.6), (2.07, 3.9), (3.69, 4.8), (8.29, 7.3)];
/// What a frame there may take, for 60 a second also where more goes on.
const GOAL: f32 = 13.5;

/// What of such a frame is work that takes a slower card longer: a part of its own and one by the points. The rest of a frame on that fast card is what lies between one piece of work and the
/// next, and no slower card takes more of it. (Told by the consoles, which draw the same with the same programs: by its arithmetic a PS4 Pro is a twentieth of that card and has 1080 lines in
/// 16.7 ms, a PS4 a forty-fifth, in 33. This says 25 and 53, half as much again, for whatever a PC does worse. Until 2026-12-26 the whole frame counted as work: 77 and 175 ms, and an
/// RTX 2070 would have been given 720 lines brought up from 360.)
const WORK: (f32, f32) = (0.3, 0.39);

/// Milliseconds a frame of so many million points takes on a card `slower` times as slow as that one.
fn frame_ms(points: f32, slower: f32) -> f32 {
    let i = FRAMES.iter().position(|f| points <= f.0).unwrap_or(FRAMES.len() - 1).max(1);
    let ((x0, y0), (x1, y1)) = (FRAMES[i - 1], FRAMES[i]);
    (y0 + (points - x0) * (y1 - y0) / (x1 - x0)).max(1.2) + (slower - 1.0) * (WORK.0 + WORK.1 * points)
}
/// Milliseconds it takes to bring a picture up to so many million points (on that card 0.4 to 0.7 at 2560x1440, by the maker, 2026-12-23).
fn upscaled_ms(points: f32, slower: f32) -> f32 {
    0.3 + 0.035 * points * slower
}

/// How many times as slow as that card. (Not measured: by its memory and kind.)
///
/// Whichever of the two steps says more. The first is over as soon as the card's caches have given out its textures, and there a slow card is nearly as good as a fast one: until 2027-01-02 it counted alone, and
/// that Arc, six to nine times as slow by it, was given the whole of 1920x1200 without an upscaler and 14 frames a second (issue 12).
fn slower(h: &Hardware) -> f32 {
    let shared = if h.discrete { 1.0 } else { SHARED };
    match h.step_ms {
        Some(ms) if ms > 0.0 => (ms / STEP).max(h.sums_ms.unwrap_or(0.0) / SUMS).max(0.3) * shared,
        _ if !h.discrete => 30.0,
        _ if h.vram_mib < 3500 => 10.0,
        _ if h.vram_mib < 7500 => 6.0,
        _ => 3.0,
    }
}

/// The first settings file: the template with what was chosen for this PC, and a line that says so. (Of `summary` the card's name, which it begins with.)
pub fn first_file<'a>(values: impl IntoIterator<Item = (&'a str, &'a str)>, summary: &str) -> String {
    let mut f = crate::kv::KvFile::parse(crate::settings::TEMPLATE);
    values.into_iter().for_each(|(k, v)| f.set(k, v));
    format!("# Chosen for this PC and its {}.\n{}", summary.split(" (").next().unwrap_or("graphics card"), f.text()).replace("\r\n", "\n").replace('\n', "\r\n")
}

/// The settings.txt values for the hardware (key, value), and a summary line.
pub fn choose(h: &Hardware) -> (Vec<(&'static str, String)>, String) {
    use crate::settings::UpscalingQuality;
    let slow = slower(h);
    let (dw, dh, _) = h.display.unwrap_or((1920, 1080, 60));
    // Drawn as large as the screen where the card can; else smaller and brought up to it; on the slowest, up to less than the screen.
    let lines = |n: u32| ((dw * n / dh.max(1)) & !15, n);
    // (No larger than leaves the card's memory room for the game's textures: a million points take some 200 MiB, all else at least 2.5 GB.)
    let most = match h.vram_mib {
        1..=5500 => 1080,
        5501..=7500 => 1440,
        _ => u32::MAX,
    };
    let screens = [if dh > most { lines(most) } else { (dw, dh) }, lines(1080), lines(720)];
    let scales = [UpscalingQuality::Native, UpscalingQuality::Quality, UpscalingQuality::Balanced, UpscalingQuality::Performance];
    let ms = |(w, hh): (u32, u32), s: f32| {
        let points = (w * hh) as f32 / 1e6;
        frame_ms(points * s * s, slow) + if s < 1.0 { upscaled_ms(points, slow) } else { 0.0 }
    };
    // (Too slow for that at any size: 1080 lines brought up from half of them while that stays at the console's 30 a second, a smaller picture for slower ones still.)
    let small = if dh <= 1200 { screens[0] } else { screens[1] };
    let mut picked = (if ms(small, 0.5) <= 34.0 { small } else { screens[2] }, UpscalingQuality::Performance);
    'all: for &screen in screens[..2].iter().filter(|s| s.1 <= dh) {
        for u in scales {
            if ms(screen, u.scale()) <= GOAL {
                picked = (screen, u);
                break 'all;
            }
        }
    }
    let (screen, scale) = picked;
    let mut v: Vec<(&'static str, String)> = vec![("display_mode", "borderless".into())];
    v.push(("render_resolution", if screen == (dw, dh) { "display".into() } else { format!("{}x{}", screen.0, screen.1) }));
    if scale != UpscalingQuality::Native {
        // (Each maker's own where the card has what it needs, AMD's elsewhere. DLSS once the player has fetched it.)
        let by = match h.gpu_vendor {
            0x10de if h.dlss => "dlss",
            0x8086 => "xess",
            _ => "fsr",
        };
        v.extend([("upscaling", by.to_string()), ("upscaling_quality", scale.key().to_string())]);
    }
    // Finer than the PS4 where there is room for it, coarser where the picture is brought up from half its size.
    let whole = ms(screen, 1.0);
    let level = match scale {
        UpscalingQuality::Native if whole <= 5.5 && most > 1440 => "ultra",
        UpscalingQuality::Native if whole <= 9.0 && most > 1080 => "high",
        UpscalingQuality::Performance => "low",
        _ => "ps4",
    };
    v.extend(crate::presets::sets(level));
    let display = h.display.map_or("unknown".to_string(), |(w, hh, hz)| format!("{w}x{hh} {hz} Hz"));
    let summary = format!(
        "{} ({}, {} MiB, {}), {} logical processors, {} MiB of memory, display {display}: about {:.0} ms a frame at the heaviest place",
        h.gpu_name,
        if h.discrete { "discrete" } else { "integrated" },
        h.vram_mib,
        h.step_ms.map_or("its speed not measured".to_string(), |s| format!("a step of work in {s:.2} ms, of sums in {:.2}, {slow:.1} times an RTX 4090's", h.sums_ms.unwrap_or(0.0))),
        h.threads,
        h.ram_mib,
        ms(screen, scale.scale())
    );
    (v, summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hw(slow: f32, vendor: u32, name: &str, display: (u32, u32)) -> Hardware {
        Hardware { gpu_name: name.into(), gpu_vendor: vendor, discrete: slow < 30.0, dlss: name.contains("RTX 20"), vram_mib: 8192, step_ms: Some(STEP * slow), sums_ms: None, threads: 12, ram_mib: 16384, display: Some((display.0, display.1, 60)) }
    }
    fn of(v: &[(&'static str, String)], k: &str) -> String {
        v.iter().find(|x| x.0 == k).map_or(String::new(), |x| x.1.clone())
    }

    #[test]
    fn as_large_as_the_card_can() {
        // (How many times as slow: by the makers' figures for each card's arithmetic.)
        let on = |slow: f32, vendor: u32, name: &str, display: (u32, u32)| {
            let (v, _) = choose(&hw(slow, vendor, name, display));
            [of(&v, "render_resolution"), of(&v, "upscaling_quality"), of(&v, "detail"), of(&v, "upscaling")]
        };
        // This card on a 1440p screen: everything. Half and a fifth of it: the whole screen, no finer than it bears.
        assert_eq!(on(1.0, 0x10de, "RTX 4090", (2560, 1440)), ["display", "", "ultra", ""]);
        assert_eq!(on(2.8, 0x10de, "RTX 4070", (2560, 1440)), ["display", "", "high", ""]);
        assert_eq!(on(6.5, 0x10de, "RTX 3060", (1920, 1080)), ["display", "", "ps4", ""]);
        // Slower ones draw smaller, each with what it has to bring the picture up.
        assert_eq!(on(11.0, 0x10de, "RTX 2070", (2560, 1440)), ["display", "balanced", "ps4", "dlss"]);
        assert_eq!(on(13.4, 0x1002, "RX 580", (1920, 1080)), ["display", "quality", "ps4", "fsr"]);
        assert_eq!(on(27.7, 0x10de, "GTX 1650", (1920, 1080)), ["display", "performance", "low", "fsr"]);
        assert_eq!(on(16.4, 0x10de, "GTX 1660", (3440, 1440))[0], "2576x1080");
        // (An RTX card whose player hasn't fetched NVIDIA's file.)
        assert_eq!(on(11.0, 0x10de, "RTX 3050", (2560, 1440))[3], "fsr");
        // Those in the processor.
        assert_eq!(on(37.0, 0x8086, "Iris Xe", (1920, 1080)), ["display", "performance", "low", "xess"]);
        assert_eq!(on(70.0, 0x8086, "UHD 770", (1920, 1080)), ["1280x720", "performance", "low", "xess"]);
        assert!(choose(&hw(37.0, 0x8086, "Iris Xe", (1920, 1080))).1.contains("integrated"));
    }

    /// The step of textures flatters slow cards: the sums count as well. (That Arc, by its arithmetic; its first step is what its settings came from. And a fast card in a processor.)
    #[test]
    fn sums_count_too() {
        let on = |step: f32, sums: f32, discrete: bool, display: (u32, u32)| {
            let (v, _) = choose(&Hardware { discrete, step_ms: Some(STEP * step), sums_ms: Some(SUMS * sums), ..hw(1.0, 0x8086, "Arc", display) });
            [of(&v, "render_resolution"), of(&v, "upscaling_quality"), of(&v, "detail"), of(&v, "upscaling")]
        };
        assert_eq!(on(8.0, 17.2, false, (1920, 1200)), ["display", "performance", "low", "xess"]);
        assert_eq!(on(2.5, 4.5, false, (2560, 1600)), ["display", "quality", "ps4", "xess"]);
        assert_eq!(on(1.0, 1.0, true, (2560, 1440)), ["display", "", "ultra", ""]);
    }

    /// A fast card with little memory on a large screen: a picture its memory holds, shown as large as the screen.
    #[test]
    fn as_large_as_its_memory_holds() {
        let on = |vram_mib: u64, slow: f32, display: (u32, u32)| {
            let (v, _) = choose(&Hardware { vram_mib, ..hw(slow, 0x10de, "RTX 3050", display) });
            (of(&v, "render_resolution"), of(&v, "detail"))
        };
        assert_eq!(on(4096, 1.0, (3840, 2160)), ("1920x1080".into(), "ps4".into()));
        assert_eq!(on(4096, 1.0, (3440, 1440)).0, "2576x1080");
        assert_eq!(on(4096, 5.0, (1920, 1080)).0, "display");
        assert_eq!(on(6144, 1.0, (3840, 2160)), ("2560x1440".into(), "high".into()));
        assert_eq!(on(6144, 1.0, (2560, 1440)).0, "display");
        assert_eq!(on(12288, 1.0, (3840, 2160)).0, "display");
    }

    #[test]
    fn frames_by_points() {
        // That card as it was measured; the consoles at 1080 lines slower than they are, but not twice.
        assert!((frame_ms(3.69, 1.0) - 4.8).abs() < 0.01 && (frame_ms(2.07, 1.0) - 3.9).abs() < 0.01);
        assert!((16.7..33.4).contains(&frame_ms(2.07, 19.7)) && (33.4..66.8).contains(&frame_ms(2.07, 45.0)));
        assert!(frame_ms(0.4, 1.0) < 2.6 && frame_ms(14.7, 1.0) > 10.0);
    }

    #[test]
    fn choices_parse() {
        for h in [hw(20.0, 0x8086, "a", (1920, 1200)), hw(5.0, 0x1002, "b", (3440, 1440)), hw(0.8, 0x10de, "c", (3840, 2160)), Hardware::default()] {
            let (v, _) = choose(&h);
            let mut f = crate::kv::KvFile::parse(crate::settings::TEMPLATE);
            for (k, val) in &v {
                f.set(k, val);
            }
            let (_, errs) = crate::settings::Settings::from_kv(&f);
            assert!(errs.is_empty(), "{errs:?}");
        }
    }
}
