//! On cards with little memory the game's meshes come to the card as they are read, and leave it for what is needed more (`gnm::still`).

use super::core;

/// Once a frame.
pub fn tend() {
    let Some(s) = &core().arena.still else { return };
    if let Some(l) = core().wishes.as_ref().and_then(|w| w.heat()) {
        s.feel(l);
    }
    s.sort(super::wishes::wanted());
}

/// What the game's meshes have and want of the card's memory; nothing where all of them always lie there.
pub fn wants() -> gnm::still::Wants {
    core().arena.still.as_ref().map_or_else(Default::default, |s| s.wants())
}

/// Textures have enough beside all meshes.
pub fn roomy(yes: bool) {
    if let Some(s) = &core().arena.still {
        s.roomy(yes);
    }
}

pub fn status() -> Option<String> {
    core().arena.still.as_ref().map(|s| s.status())
}

/// `native heat`: how much of each maker's meshes was read in the last seconds.
pub fn tell() {
    let Some(s) = &core().arena.still else { return crate::warn!("native: all meshes lie on the card (SOTC_HEAT=1)") };
    crate::info!("native: {}", s.status());
    for ((from, flags), [n, all, some, read]) in super::buffers::by_maker(&|a| s.has(a), &|a| s.warm(a)).iter().take(40) {
        crate::info!("native:   maker +{from:#x} flags {flags:#x}: {some} of {n} buffers read, {:.1} of {:.1} MiB", *read as f64 / 1048576.0, *all as f64 / 1048576.0);
    }
}
