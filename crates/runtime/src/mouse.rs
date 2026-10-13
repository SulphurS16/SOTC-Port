//! Mouse look: raw mouse motion (WM_INPUT counts, no pointer acceleration)
//! while the output window holds the mouse, handed to the title's camera by
//! a code patch (`title_patches`): each camera update takes the counts
//! gathered since the last one and turns them into yaw (and pitch) by the
//! sensitivity, outside the stick's dead zone, acceleration and inertia.
//!
//! A click in the window captures the mouse (cursor hidden and kept in the
//! window); F1 or leaving the window releases it. Settings (environment):
//! `SOTC_MOUSE_SENS` degrees per count (0.04), `SOTC_MOUSE_INVERT_Y=1`,
//! `SOTC_MOUSE_CAMERA=0` (no camera patch). The `mouse <dx> <dy>` control
//! command adds counts as if the mouse had moved (tests).

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};

/// What the camera patch reads (its code holds this address): counts since
/// its last update (taken with an atomic exchange), radians per count, and
/// whether the right stick the title reads is the mouse's stand-in.
#[repr(C, align(16))]
pub struct Slots {
    /// Horizontal counts, right positive.
    pub yaw: AtomicI32,
    /// Vertical counts, down positive.
    pub pitch: AtomicI32,
    /// f32 bits: radians per horizontal count.
    pub yaw_scale: AtomicU32,
    /// f32 bits: radians per vertical count (the sign sets the direction).
    pub pitch_scale: AtomicU32,
    /// 1 while the pad's right stick is deflected for the mouse (`pad`):
    /// the camera patch then ignores the stick.
    pub fake_stick: AtomicU32,
}

pub static SLOTS: Slots = Slots { yaw: AtomicI32::new(0), pitch: AtomicI32::new(0), yaw_scale: AtomicU32::new(0), pitch_scale: AtomicU32::new(0), fake_stick: AtomicU32::new(0) };

/// The title turns its camera by the stick only in its manual camera modes,
/// which it enters while the right stick is deflected: while mouse counts
/// are pending (and the stick is centred), the pad reports the right stick
/// half deflected in the motion's direction, and the camera patch drops that
/// stand-in deflection from the yaw/pitch integration (`fake_stick`).
pub fn pad(rx: &mut u8, ry: &mut u8) {
    let (dx, dy) = (SLOTS.yaw.load(Ordering::Acquire), SLOTS.pitch.load(Ordering::Acquire));
    let centred = |v: u8| v.abs_diff(0x80) < 0x20;
    if (dx == 0 && dy == 0) || !centred(*rx) || !centred(*ry) || !crate::title_patches::mouse_camera_installed() {
        SLOTS.fake_stick.store(0, Ordering::Release);
        return;
    }
    let deflect = |d: i32| match d.signum() {
        1 => 0xC0,
        -1 => 0x40,
        _ => 0x80,
    };
    // (Mostly vertical motion still deflects the stick sideways a little:
    // either axis alone would do, both keep the direction.)
    *rx = deflect(dx);
    *ry = deflect(dy);
    SLOTS.fake_stick.store(1, Ordering::Release);
}

/// The window holds the mouse (motion goes to the camera).
pub static CAPTURED: AtomicBool = AtomicBool::new(false);

/// Counts gathered at most (about two full turns at the default
/// sensitivity): motion while no camera update takes it (menus,
/// cutscenes, another camera) must not swing the view later.
const MAX_PENDING: i32 = 20_000;

fn env_f32(name: &str) -> Option<f32> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// Whether the camera patch is wanted (`SOTC_MOUSE_CAMERA`, default on).
pub fn camera_patch_enabled() -> bool {
    std::env::var("SOTC_MOUSE_CAMERA").map(|v| v.trim() != "0").unwrap_or(true)
}

/// Sets the scales from the settings; returns (degrees per count, inverted).
pub fn init() -> (f32, bool) {
    let deg = env_f32("SOTC_MOUSE_SENS").filter(|d| d.is_finite() && *d > 0.0).unwrap_or(0.04);
    let invert = std::env::var("SOTC_MOUSE_INVERT_Y").is_ok_and(|v| v.trim() == "1");
    let rad = deg.to_radians();
    SLOTS.yaw_scale.store(rad.to_bits(), Ordering::Relaxed);
    SLOTS.pitch_scale.store((if invert { -rad } else { rad }).to_bits(), Ordering::Relaxed);
    (deg, invert)
}

fn add(slot: &AtomicI32, d: i32) {
    let _ = slot.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |v| Some(v.saturating_add(d).clamp(-MAX_PENDING, MAX_PENDING)));
}

/// Raw motion from the window (counts), kept while the mouse is captured.
pub fn motion(dx: i32, dy: i32) {
    if CAPTURED.load(Ordering::Relaxed) {
        add(&SLOTS.yaw, dx);
        add(&SLOTS.pitch, dy);
    }
}

/// Motion regardless of capture (the `mouse` control command).
pub fn inject(dx: i32, dy: i32) {
    add(&SLOTS.yaw, dx);
    add(&SLOTS.pitch, dy);
}

/// Drops motion not yet taken (on release).
pub fn clear() {
    SLOTS.yaw.store(0, Ordering::Relaxed);
    SLOTS.pitch.store(0, Ordering::Relaxed);
}

/// Tests using `SLOTS` take this (they run in parallel).
#[cfg(test)]
pub static TEST_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_motion_is_bounded() {
        let _g = TEST_LOCK.lock();
        clear();
        inject(MAX_PENDING - 10, 0);
        inject(100, 0);
        assert_eq!(SLOTS.yaw.load(Ordering::Relaxed), MAX_PENDING);
        clear();
        assert_eq!(SLOTS.yaw.load(Ordering::Relaxed), 0);
    }
}
