//! Photo tools on keys of their own (input.txt `photo_mode`, `free_camera`,
//! `screenshot`): the game's photo mode opened in play whatever its own Enable
//! Photo Mode option (the debug ConVar `nico_PhotoModeForceEnabled`, then the
//! Modern layout's d-pad down, which opens it: STATUS gap 5's photo mode
//! notes), the game's debug camera as a free camera (`toggleDebugCam`: it
//! flies anywhere, through walls; the mouse turns it through the right stick
//! meanwhile), and screenshots of the displayed frame into the screenshots
//! folder beside the saves. The console commands run on the game's update
//! thread (`devcon::run`), in play.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static FORCED: AtomicBool = AtomicBool::new(false);
static FREE_CAMERA: AtomicBool = AtomicBool::new(false);
/// d-pad down held until this frame (photo mode opening).
static DOWN_FROM: AtomicU64 = AtomicU64::new(0);
static DOWN_UNTIL: AtomicU64 = AtomicU64::new(0);

fn frame() -> u64 {
    crate::picture::FRAMES.load(Ordering::Relaxed)
}

/// The photo mode key in play.
pub fn photo_mode() {
    let now = frame();
    if !FORCED.load(Ordering::Relaxed) {
        match crate::devcon::run("nico_PhotoModeForceEnabled 1") {
            Ok(()) => {
                FORCED.store(true, Ordering::Relaxed);
                crate::info!("photo: photo mode allowed in play (nico_PhotoModeForceEnabled 1)");
            }
            Err(e) => {
                crate::warn!("photo: photo mode: {e}");
                return;
            }
        }
        // (The press waits for the ConVar: a few frames.)
        DOWN_FROM.store(now + 4, Ordering::Relaxed);
        DOWN_UNTIL.store(now + 7, Ordering::Relaxed);
    } else {
        DOWN_FROM.store(now, Ordering::Relaxed);
        DOWN_UNTIL.store(now + 3, Ordering::Relaxed);
    }
}

/// The free camera key: the debug camera on or off.
pub fn toggle_free_camera() {
    let on = !FREE_CAMERA.load(Ordering::Relaxed);
    match crate::devcon::run(&format!("toggleDebugCam {}", on as u8)) {
        Ok(()) => {
            FREE_CAMERA.store(on, Ordering::Relaxed);
            crate::info!("photo: free camera {}", if on { "on" } else { "off" });
        }
        Err(e) => crate::warn!("photo: free camera: {e}"),
    }
}

/// Whether the free camera flies (mouse motion goes to the right stick).
pub fn free_camera() -> bool {
    FREE_CAMERA.load(Ordering::Relaxed)
}

/// The screenshot key.
pub fn screenshot() {
    crate::hle::libs::videoout::PLAYER_SHOT.store(true, Ordering::Relaxed);
}

/// The pad buttons the photo tools hold this read (photo mode's d-pad down).
pub fn buttons() -> u32 {
    let f = frame();
    if f >= DOWN_FROM.load(Ordering::Relaxed) && f < DOWN_UNTIL.load(Ordering::Relaxed) { sotc_config::bindings::BTN_DOWN } else { 0 }
}
