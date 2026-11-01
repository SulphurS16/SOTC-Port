//! Settings chosen for the PC at the first start (no settings.txt yet): the
//! graphics card, processor threads, memory and display put the PC in a tier,
//! and the tier picks the settings that differ from the defaults. Estimates
//! from the hardware's figures, not measurements: the player changes any of
//! them in the game's Settings > PC.

/// What the runtime found (`hwprobe`).
#[derive(Clone, Debug, Default)]
pub struct Hardware {
    pub gpu_name: String,
    /// PCI vendor id (0x10de NVIDIA, 0x1002 AMD, 0x8086 Intel).
    pub gpu_vendor: u32,
    pub discrete: bool,
    /// The largest device-local memory heap, MiB.
    pub vram_mib: u64,
    /// Logical processors.
    pub threads: usize,
    pub ram_mib: u64,
    /// The display's current mode: width, height, refresh rate.
    pub display: Option<(u32, u32, u32)>,
}

/// 0: integrated graphics or a small system; 1: entry; 2: mid; 3: strong.
pub fn tier(h: &Hardware) -> u8 {
    let gpu = if !h.discrete {
        0
    } else if h.vram_mib < 3500 {
        1
    } else if h.vram_mib < 7500 {
        2
    } else {
        3
    };
    let cpu = match h.threads {
        0..=5 => 1,
        6..=11 => 2,
        _ => 3,
    };
    let ram = if h.ram_mib < 11_000 { 1 } else { 3 };
    gpu.min(cpu).min(ram)
}

pub const TIER_NAMES: [&str; 4] = ["integrated or small", "entry", "mid-range", "strong"];

/// The settings.txt values for the hardware (key, value), and a summary line.
pub fn choose(h: &Hardware) -> (Vec<(&'static str, String)>, String) {
    let t = tier(h);
    let mut v: Vec<(&'static str, String)> = vec![("display_mode", "borderless".into())];
    // (The screen's own resolution from mid-range up -- above 1920x1080 the
    // game's PS4 Pro path, with its higher detail; the PS4's 1920x1080 for an
    // entry PC, 1280x720 on integrated graphics.)
    v.push(("render_resolution", ["1280x720", "1920x1080", "display", "display"][t as usize].into()));
    v.push(("texture_filtering", ["game", "4x", "8x", "16x"][t as usize].into()));
    // (The game's own detail and shadows: below the PS4 on integrated
    // graphics, above it from a mid-range card up.)
    v.push(("detail", ["low", "ps4", "high", "ultra"][t as usize].into()));
    v.push(("shadows", ["low", "ps4", "high", "ultra"][t as usize].into()));
    v.push(("frame_cap", if t >= 2 { "60" } else { "game" }.into()));
    // (Reflex and Anti-Lag 2 on the cards that have them; the port's own
    // limit elsewhere costs frame rate on a card already at its limit.)
    let driver_latency = h.discrete && matches!(h.gpu_vendor, 0x10de | 0x1002);
    v.push(("low_latency", if driver_latency && t >= 1 { "on" } else { "off" }.into()));
    v.push(("recording_threads", "auto".into()));
    let display = h.display.map_or("unknown".to_string(), |(w, hh, hz)| format!("{w}x{hh} {hz} Hz"));
    let summary = format!(
        "{} ({}, {} MiB), {} logical processors, {} MiB of memory, display {display}: {} PC",
        h.gpu_name,
        if h.discrete { "discrete" } else { "integrated" },
        h.vram_mib,
        h.threads,
        h.ram_mib,
        TIER_NAMES[t as usize]
    );
    (v, summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hw(discrete: bool, vram: u64, threads: usize, ram: u64) -> Hardware {
        Hardware { gpu_name: "test".into(), gpu_vendor: 0x10de, discrete, vram_mib: vram, threads, ram_mib: ram, display: Some((2560, 1440, 165)) }
    }

    #[test]
    fn tiers() {
        assert_eq!(tier(&hw(false, 2048, 16, 32768)), 0);
        assert_eq!(tier(&hw(true, 2048, 16, 32768)), 1);
        assert_eq!(tier(&hw(true, 6144, 12, 16384)), 2);
        assert_eq!(tier(&hw(true, 24576, 24, 65536)), 3);
        // (The weakest part decides.)
        assert_eq!(tier(&hw(true, 24576, 4, 65536)), 1);
        assert_eq!(tier(&hw(true, 24576, 24, 8192)), 1);
    }

    #[test]
    fn choices_parse() {
        for h in [hw(false, 2048, 8, 16384), hw(true, 6144, 12, 16384), hw(true, 24576, 24, 65536)] {
            let (v, summary) = choose(&h);
            assert!(summary.contains("test"));
            let mut f = crate::kv::KvFile::parse(crate::settings::TEMPLATE);
            for (k, val) in &v {
                f.set(k, val);
            }
            let (_, errs) = crate::settings::Settings::from_kv(&f);
            assert!(errs.is_empty(), "{errs:?}");
        }
    }
}
