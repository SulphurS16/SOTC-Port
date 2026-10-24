//! Mouse look: the camera turn the input layer computes from raw mouse
//! motion (`input::mouse_motion`: WM_INPUT counts, no pointer acceleration,
//! sensitivity and inversion from the bindings in `input.txt`) handed to the
//! title's camera by a code patch (`title_patches`): each camera update
//! takes the turn gathered since the last one and adds it to yaw and pitch,
//! outside the stick's dead zone, acceleration and inertia.
//!
//! A click in the window captures the mouse (cursor hidden and kept in the
//! window); F1 or leaving the window releases it (`gpu::vk::window`).
//! `SOTC_MOUSE_CAMERA=0`: no camera patch (the input layer then moves the
//! right stick). The `mouse <dx> <dy>` control command adds counts as if the
//! mouse had moved (tests).

use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

/// What the camera patch reads (its code holds this address): the turn
/// since its last update in `UNIT`s (taken with an atomic exchange), radians
/// per unit, and whether the right stick the title reads is the mouse's
/// stand-in.
#[repr(C, align(16))]
pub struct Slots {
    /// Yaw, right positive.
    pub yaw: AtomicI32,
    /// Pitch, down positive.
    pub pitch: AtomicI32,
    /// f32 bits: radians per yaw unit.
    pub yaw_scale: AtomicU32,
    /// f32 bits: radians per pitch unit.
    pub pitch_scale: AtomicU32,
    /// 1 while the pad's right stick is deflected for the mouse (`pad`):
    /// the camera patch then ignores the stick.
    pub fake_stick: AtomicU32,
}

/// Radians per unit of the pending turn (micro-radians: 0.04 degrees, one
/// count at sensitivity 1, are 698 units).
const UNIT: f32 = 1e-6;

pub static SLOTS: Slots = Slots { yaw: AtomicI32::new(0), pitch: AtomicI32::new(0), yaw_scale: AtomicU32::new(UNIT.to_bits()), pitch_scale: AtomicU32::new(UNIT.to_bits()), fake_stick: AtomicU32::new(0) };

/// The title turns its camera by the stick only in its manual camera modes,
/// which it enters while the right stick is deflected: while a turn is
/// pending (and the stick is centred), the pad reports the right stick half
/// deflected in the turn's direction, and the camera patch drops that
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

/// The most turn gathered (two full turns): motion while no camera update
/// takes it (menus, cutscenes, another camera) must not swing the view
/// later.
const MAX_PENDING: i32 = (4.0 * std::f32::consts::PI / UNIT) as i32;

/// Whether the camera patch is wanted (`SOTC_MOUSE_CAMERA`, default on).
pub fn camera_patch_enabled() -> bool {
    std::env::var("SOTC_MOUSE_CAMERA").map(|v| v.trim() != "0").unwrap_or(true)
}

fn add(slot: &AtomicI32, d: i32) {
    let _ = slot.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |v| Some(v.saturating_add(d).clamp(-MAX_PENDING, MAX_PENDING)));
}

/// Adds a turn (radians; yaw right positive, pitch down positive) for the
/// camera's next update.
pub fn add_turn(yaw: f32, pitch: f32) {
    add(&SLOTS.yaw, (yaw / UNIT).round() as i32);
    add(&SLOTS.pitch, (pitch / UNIT).round() as i32);
}

/// Drops the turn not yet taken.
#[cfg(test)]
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
    fn pending_turn_is_bounded() {
        let _g = TEST_LOCK.lock();
        clear();
        add_turn(4.0 * std::f32::consts::PI - 0.001, 0.0);
        add_turn(1.0, -0.5);
        assert_eq!(SLOTS.yaw.load(Ordering::Relaxed), MAX_PENDING);
        assert_eq!(SLOTS.pitch.load(Ordering::Relaxed), -500_000);
        clear();
        assert_eq!(SLOTS.yaw.load(Ordering::Relaxed), 0);
    }
}
