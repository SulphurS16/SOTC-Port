//! Whether the game's window is in front, and the whole game held while it isn't (settings.txt `pause_unfocused`, the PC menu's Pause in Background): its frames and
//! its sound wait where they would wait for the console's hardware. (From another port, its `window.rs`, 5995939.)

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};
use std::time::Duration;

static PAUSE: AtomicBool = AtomicBool::new(false);
/// For test runs, whose window never is in front: `focus on|off|auto`; `focus leave|back`: as if the player tabbed out and came back; `focus pause|go`: the setting on or off.
static PRETENDED: AtomicU8 = AtomicU8::new(0);

pub fn set_pause(on: bool) {
    PAUSE.store(on, Relaxed);
}
pub fn pretend(what: &str) -> Result<(), String> {
    if let "pause" | "go" = what {
        set_pause(what == "pause");
        return Ok(());
    }
    if let "leave" | "back" = what {
        crate::window::test_focus(what == "back");
        PRETENDED.store(if what == "back" { 1 } else { 2 }, Relaxed);
        return Ok(());
    }
    PRETENDED.store(["auto", "on", "off"].iter().position(|w| *w == what).ok_or("focus on|off|auto")? as u8, Relaxed);
    Ok(())
}
pub fn focused() -> bool {
    match PRETENDED.load(Relaxed) {
        1 => true,
        2 => false,
        _ => crate::testrun::no_devices() || crate::window::in_front(),
    }
}
pub fn paused() -> bool {
    PAUSE.load(Relaxed) && !focused()
}

/// Called where a frame begins and by the sound's output: returns once the window is in front again.
pub fn wait_while_paused() {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !paused() {
        return;
    }
    if !SAID.swap(true, Relaxed) {
        crate::info!("paused: another window is in front");
    }
    while paused() {
        std::thread::sleep(Duration::from_millis(15));
    }
    if SAID.swap(false, Relaxed) {
        crate::info!("goes on");
    }
}
