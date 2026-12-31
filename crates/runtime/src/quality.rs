//! The game's own quality settings below and above the PS4's (settings.txt
//! `detail`, `shadows`; the PC menu): the title's console variables, set at
//! its start (`pcmenu::title_args`) and live (`devcon`). The PS4 values, read
//! from the title's settings block (eboot 0x2EA8EE8, its registrations' offsets
//! from their initializers; run 20261101-195104): the level of detail picked
//! as if the view were 1080 lines high whatever the render size
//! (`r_forceViewportHeightForPixelSizeCalc`), the sun's shadows to 250 m with
//! cascade splits at 2.6, 8, 24 and 100.

use sotc_config::settings::{DETAIL, Quality, Reach};

/// The level of detail's viewport height. (The console lets no more than 2160 through by itself: `native::lods::install`.)
fn lod_height(r: Reach) -> u32 {
    match r {
        Reach::Step(Quality::Low) => 720,
        Reach::Step(Quality::High) => 1440,
        r => r.percent(DETAIL) * 1080 / 100,
    }
}

/// The sun shadows' reach relative to the PS4's.
fn shadow_scale(q: Quality) -> f32 {
    match q {
        Quality::Low => 0.6,
        Quality::Ps4 => 1.0,
        Quality::High => 1.6,
        Quality::Ultra => 2.4,
    }
}

/// The console variables for a detail and a shadows level: (name, value).
/// Only the far cascade's split and the reach scale: the near cascades keep
/// the PS4's splits (and so their texel density -- scaling them too spread
/// the first cascade's map over 6.2 m instead of 2.6 at Ultra).
pub fn convars(detail: Reach, shadows: Quality) -> Vec<(&'static str, String)> {
    let k = shadow_scale(shadows);
    let f = |v: f32| format!("{v:.2}");
    vec![
        ("r_forceViewportHeightForPixelSizeCalc", lod_height(detail).to_string()),
        ("sunShadowMaxDistance", f(250.0 * k)),
        ("sunShadowCascadeDistance0", f(2.6)),
        ("sunShadowCascadeDistance1", f(8.0)),
        ("sunShadowCascadeDistance2", f(24.0)),
        ("sunShadowCascadeDistance3", f(100.0 * k)),
    ]
}

/// As the title's start-up arguments (the PS4's own left out).
pub fn title_args(detail: Reach, shadows: Quality) -> Vec<String> {
    let mut a = Vec::new();
    for (n, v) in convars(detail, shadows) {
        let is_lod = n.starts_with("r_forceViewport");
        if (is_lod && detail != Reach::Step(Quality::Ps4)) || (!is_lod && shadows != Quality::Ps4) {
            a.push(format!("+{n}={v}"));
        }
    }
    a
}

/// As console commands (live changes).
pub fn commands(detail: Reach, shadows: Quality) -> Vec<String> {
    convars(detail, shadows).into_iter().map(|(n, v)| format!("{n} {v}")).collect()
}

pub fn parse(s: &str) -> Quality {
    Quality::ALL.iter().copied().find(|q| q.key() == s).unwrap_or(Quality::Ps4)
}
pub fn detail(s: &str) -> Reach {
    Reach::of(s, DETAIL).unwrap_or(Reach::Step(Quality::Ps4))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ps4_level_adds_no_arguments() {
        let ps4 = Reach::Step(Quality::Ps4);
        assert!(title_args(ps4, Quality::Ps4).is_empty());
        let a = title_args(detail("ultra"), Quality::Low);
        assert!(a.contains(&"+r_forceViewportHeightForPixelSizeCalc=2160".to_string()));
        assert!(a.contains(&"+sunShadowMaxDistance=150.00".to_string()));
        assert!(a.contains(&"+sunShadowCascadeDistance0=2.60".to_string()));
        assert!(a.contains(&"+sunShadowCascadeDistance3=60.00".to_string()));
        assert_eq!(commands(ps4, Quality::Ps4)[1], "sunShadowMaxDistance 250.00");
        // The steps as they always were, and what is beyond them.
        assert_eq!(["low", "ps4", "high", "ultra", "300", "800", "7"].map(|s| lod_height(detail(s))), [720, 1080, 1440, 2160, 3240, 8640, 1080]);
    }
}
