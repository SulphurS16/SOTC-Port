//! What the player's settings ask of the finished picture on its way to the window, as they stand now (the PC page's rows change them at once): sharpening, HDR, how a
//! picture of another size or shape is fitted into the window, texture filtering. `native::showing` carries it out.

use parking_lot::Mutex;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

/// How many frames of the game's have been drawn.
pub static FRAMES: AtomicU64 = AtomicU64::new(0);

/// Sharpness, 0 to 1 (a float's bits; 0: off).
static SHARP: AtomicU32 = AtomicU32::new(0);

pub fn set_sharpening(percent: u32) {
    SHARP.store((percent.min(100) as f32 / 100.0).to_bits(), Relaxed);
}
/// The sharpness asked for, 0 to 1 (0: off).
pub fn sharpness() -> f32 {
    f32::from_bits(SHARP.load(Relaxed))
}

/// settings.txt `hdr` and `hdr_white` as they are now.
static HDR_ON: AtomicBool = AtomicBool::new(true);
static HDR_WHITE_NITS: AtomicU32 = AtomicU32::new(0);

fn hdr_init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let s = crate::config::settings();
        HDR_ON.store(s.hdr, Relaxed);
        HDR_WHITE_NITS.store(s.hdr_white, Relaxed);
    });
}

/// Whether HDR output is wanted, and Windows' HDR is on for the monitor (`window::hdr`).
pub fn hdr_wanted() -> bool {
    hdr_init();
    HDR_ON.load(Relaxed) && crate::window::hdr()
}

/// How bright an ordinary picture's white is on an HDR display, in nits: as the player set it, else as bright as the system shows its other windows there.
pub fn hdr_white() -> f32 {
    hdr_init();
    match HDR_WHITE_NITS.load(Relaxed) {
        0 => crate::window::desktop_white(),
        n => n as f32,
    }
}

/// The PC page's HDR rows: the window's images are made again with them.
pub fn set_hdr(on: Option<bool>, white: Option<u32>) {
    hdr_init();
    if let Some(on) = on {
        HDR_ON.store(on, Relaxed);
    }
    if let Some(w) = white {
        HDR_WHITE_NITS.store(w, Relaxed);
    }
    crate::window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// The anisotropy the player wants of the game's texture filtering (settings.txt `texture_filtering`; 0: the game's own), and `tune aniso` for tests.
pub fn texture_filtering() -> u32 {
    match crate::tune::get(crate::tune::ANISO) {
        -1 => crate::config::settings().texture_filtering,
        v => v.clamp(0, 16) as u32,
    }
}

/// Where the last picture went in the window: (x0, y0, x1, y1) of so many points: the menus' pointer finds its place in the picture with it.
pub static LAST: Mutex<((i32, i32, i32, i32), (u32, u32))> = Mutex::new(((0, 0, 0, 0), (0, 0)));

/// Where a picture of `sw` by `sh` goes in a window of `dw` by `dh`: all of it (`scaling = stretch`), or the largest area of the picture's shape in the middle (`fit`; the
/// rest black).
pub fn place(sw: u32, sh: u32, dw: u32, dh: u32) -> (i32, i32, i32, i32) {
    let r = if crate::config::scaling() == crate::config::Scaling::Stretch || sw == 0 || sh == 0 { (0, 0, dw as i32, dh as i32) } else { fitted(sw, sh, dw, dh) };
    *LAST.lock() = (r, (dw, dh));
    r
}

/// A picture up to 1 % smaller than the window each way is shown point for point in the middle (as 1360x764 on a screen of 1366x768); otherwise it is scaled to fit.
fn fitted(sw: u32, sh: u32, dw: u32, dh: u32) -> (i32, i32, i32, i32) {
    if sw <= dw && sh <= dh && (dw - sw) * 100 <= dw && (dh - sh) * 100 <= dh {
        let (x, y) = ((dw - sw) / 2, (dh - sh) / 2);
        return (x as i32, y as i32, (x + sw) as i32, (y + sh) as i32);
    }
    let (sw, sh, dw, dh) = (sw as u64, sh as u64, dw as u64, dh as u64);
    // As wide as the window if that is narrower than the picture.
    let (w, h) = if dw * sh <= dh * sw { (dw, (dw * sh + sw / 2) / sw) } else { ((dh * sw + sh / 2) / sh, dh) };
    let (x, y) = ((dw - w) / 2, (dh - h) / 2);
    (x as i32, y as i32, (x + w) as i32, (y + h) as i32)
}

#[cfg(test)]
mod tests {
    #[test]
    fn fit() {
        use super::fitted;
        assert_eq!(fitted(1920, 1080, 1920, 1080), (0, 0, 1920, 1080));
        assert_eq!(fitted(1920, 1080, 2560, 1440), (0, 0, 2560, 1440));
        // 16:10: bars above and below; 21:9: at the sides.
        assert_eq!(fitted(1920, 1080, 1920, 1200), (0, 60, 1920, 1140));
        assert_eq!(fitted(1920, 1080, 3440, 1440), (440, 0, 3000, 1440));
        assert_eq!(fitted(1920, 1080, 1280, 1024), (0, 152, 1280, 872));
        // Nearly the window's size: point for point.
        assert_eq!(fitted(1360, 764, 1366, 768), (3, 2, 1363, 766));
        assert_eq!(fitted(1280, 720, 1366, 768), (0, 0, 1365, 768));
    }
}
