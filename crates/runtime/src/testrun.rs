//! Test runs on a PC somebody uses. `--behind`: the game's window stays behind all others and never takes the focus;
//! `--headless`: no window. Either way no keyboard, mouse or controller is read, nothing vibrates and nothing sounds: the
//! game is driven by the control file alone. (The idea of the window behind: another port, `window.rs`.)

use std::sync::atomic::{AtomicBool, Ordering};

static BEHIND: AtomicBool = AtomicBool::new(false);
static NO_DEVICES: AtomicBool = AtomicBool::new(false);

/// Set once from the command line, before anything looks for devices.
pub fn set(behind: bool, headless: bool) {
    BEHIND.store(behind && !headless, Ordering::Relaxed);
    NO_DEVICES.store(behind || headless, Ordering::Relaxed);
}

/// The window stays behind the others.
pub fn behind() -> bool {
    BEHIND.load(Ordering::Relaxed)
}

/// No keyboard, mouse or controller is read, no controller vibrates, nothing is heard.
pub fn no_devices() -> bool {
    NO_DEVICES.load(Ordering::Relaxed)
}
