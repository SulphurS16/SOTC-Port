//! Output window (Win32) running its own message loop thread.
//!
//! Display modes (settings.txt, `config`): windowed (resizable), borderless
//! (the monitor's whole area, no mode change) and fullscreen (exclusive:
//! the monitor switches to the chosen resolution and refresh rate while the
//! window is active; the desktop mode comes back on Alt+Tab and at exit).
//! Alt+Enter or F11 switches between windowed and full screen (borderless,
//! or exclusive when that is the configured mode); the choice is kept in
//! settings.txt. The process is per-monitor DPI aware (main.rs): sizes are
//! physical pixels, and a window moved to a monitor of another scale takes
//! the size Windows suggests. Display changes (resolution, monitors added or
//! removed) refit full-screen windows to their monitor.
//!
//! Keyboard state comes from key messages (left/right modifiers kept apart).
//! The mouse is read as raw input (relative counts, no pointer acceleration)
//! while it is captured: a click into the window captures it (cursor hidden
//! and confined), losing focus or the release key (`input.txt`) frees it.

use crate::config::DisplayMode;
use parking_lot::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU32, AtomicU64, Ordering};
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::HiDpi::{AdjustWindowRectExForDpi, GetDpiForWindow};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{MAPVK_VK_TO_CHAR, MAPVK_VSC_TO_VK_EX, MapVirtualKeyW, ReleaseCapture, SetCapture};
use windows_sys::Win32::UI::Input::{GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER, RID_INPUT, RIM_TYPEMOUSE, RegisterRawInputDevices};
use windows_sys::Win32::UI::WindowsAndMessaging::*;

pub struct Window {
    pub hwnd: isize,
    pub hinstance: isize,
}

static WINDOW: OnceLock<Window> = OnceLock::new();
/// What a surface is made from: the program's handle, the window's.
pub fn handles() -> Option<(isize, isize)> {
    WINDOW.get().map(|w| (w.hinstance, w.hwnd))
}
pub static CLOSED: AtomicBool = AtomicBool::new(false);
/// The game is the active app (WM_ACTIVATEAPP).
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// When the game last became that.
static CAME: Mutex<Option<std::time::Instant>> = Mutex::new(None);
pub fn came_lately() -> bool {
    CAME.lock().is_some_and(|t| t.elapsed().as_millis() < 2000)
}
/// As if the player had closed the window.
pub fn close() {
    if let Some(w) = WINDOW.get() {
        unsafe { PostMessageW(w.hwnd as HWND, WM_CLOSE, 0, 0) };
    }
}
/// The game's window is the one in front.
pub fn in_front() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}
static RESIZED: Mutex<Option<&'static str>> = Mutex::new(None);
/// The window's images are to be made anew with the next frame, and why (for the log).
pub fn resized(why: &'static str) {
    *RESIZED.lock() = Some(why);
}
/// Whether they are, once.
pub fn to_make_anew() -> Option<&'static str> {
    RESIZED.lock().take()
}
pub static CLIENT_W: AtomicU32 = AtomicU32::new(1280);
pub static CLIENT_H: AtomicU32 = AtomicU32::new(720);
/// Virtual-key states (true = down). Shift, Ctrl and Alt are recorded as
/// their left/right codes (VK_LSHIFT...); the generic codes are set too.
pub static KEYS: [AtomicBool; 256] = [const { AtomicBool::new(false) }; 256];

/// The mouse is captured (raw counts and buttons go to the game).
pub static CAPTURED: AtomicBool = AtomicBool::new(false);
/// Raw mouse counts accumulated while captured (taken by `take_mouse`).
static MOUSE_DX: AtomicI64 = AtomicI64::new(0);
static MOUSE_DY: AtomicI64 = AtomicI64::new(0);
/// Wheel notches (WHEEL_DELTA units / 120) accumulated while captured.
static WHEEL: AtomicI32 = AtomicI32::new(0);
/// Mouse buttons down while captured: bit 0 left, 1 right, 2 middle, 3/4 side buttons.
pub static MOUSE_BUTTONS: AtomicU32 = AtomicU32::new(0);
/// Virtual key that releases the captured mouse (set from `input.txt`).
pub static RELEASE_KEY: AtomicU32 = AtomicU32::new(0x70); // F1

/// The window's display state (the ui thread changes it).
struct Display {
    mode: DisplayMode,
    /// The full-screen mode Alt+Enter switches to.
    full: DisplayMode,
    /// The windowed placement to return to from full screen.
    windowed: Option<RECT>,
    /// Exclusive mode: (width, height, refresh Hz; 0 = current).
    exclusive: (u32, u32, u32),
}

static DISPLAY: Mutex<Display> = Mutex::new(Display { mode: DisplayMode::Windowed, full: DisplayMode::Borderless, windowed: None, exclusive: (0, 0, 0) });

/// The display mode the window is in now.
pub fn display_mode() -> DisplayMode {
    DISPLAY.lock().mode
}

/// Posted to the window: switch the display mode (WPARAM 0 toggle, 1
/// windowed, 2 borderless, 3 fullscreen).
const WM_APP_DISPLAY: u32 = WM_APP + 10;
/// Posted to the window: pointer mode on (WPARAM 1) or off.
const WM_APP_POINTER: u32 = WM_APP + 11;
/// Posted to the window: run a closure on its thread (LPARAM: a boxed
/// `Box<dyn FnOnce(isize) + Send>`, `run_on_window`).
const WM_APP_CALL: u32 = WM_APP + 12;

/// Runs `f` on the window's thread with the window's handle: dialogs the
/// window owns are modal there, and the window keeps its display mode (a
/// dialog of another thread is another application to exclusive full screen).
pub fn run_on_window(f: Box<dyn FnOnce(isize) + Send>) -> bool {
    let Some(w) = WINDOW.get() else { return false };
    let p = Box::into_raw(Box::new(f));
    if unsafe { PostMessageW(w.hwnd as HWND, WM_APP_CALL, 0, p as isize) } == 0 {
        drop(unsafe { Box::from_raw(p) });
        return false;
    }
    true
}

/// Menus with the mouse pointer (`pcmenu::pointer`): the cursor shown and free,
/// clicks counted for the menu instead of capturing the mouse.
static POINTER_MODE: AtomicBool = AtomicBool::new(false);
/// The player let the mouse go by its key: a click into the window takes it again, nothing else.
static FREED: AtomicBool = AtomicBool::new(false);
/// The window came to the front by a click on it: the mouse is taken once it is over the picture with no button down, so that its frame can still be dragged.
static LATER: AtomicBool = AtomicBool::new(false);
/// `focus leave|back` in a test run, whose window never is in front: whether it counts as in front.
static PRETENDED: AtomicBool = AtomicBool::new(true);

/// Whether the mouse belongs to the game now: its window is in front, no menu with the pointer is open, and the player hasn't let it go. (Until 2026-12-26 only a click took it, and after
/// tabbing out and back, or when play began for the first time, the view stood still until the player clicked.)
fn takes(front: bool, pointer: bool, freed: bool) -> bool {
    front && !pointer && !freed
}
/// Takes the mouse or lets it go, as things stand. (On the window's thread.)
unsafe fn settle(hwnd: HWND) {
    let front = if crate::testrun::no_devices() { PRETENDED.load(Ordering::Relaxed) } else { unsafe { GetForegroundWindow() == hwnd } };
    let take = takes(front, POINTER_MODE.load(Ordering::Relaxed), FREED.load(Ordering::Relaxed)) && crate::input::mouse_capture_enabled();
    if take && LATER.load(Ordering::Relaxed) {
        return;
    }
    if take != CAPTURED.load(Ordering::Relaxed) {
        crate::info!("input: the mouse is {}", if take { "the game's" } else { "let go" });
        unsafe { if take { capture(hwnd) } else { release() } };
    }
}
/// The window is in front now, or no longer; `click`: by a click on it.
unsafe fn turned(hwnd: HWND, front: bool, click: bool) {
    LATER.store(front && click && DISPLAY.lock().mode == DisplayMode::Windowed, Ordering::Relaxed);
    if !front {
        // (Who comes back finds the mouse as if it had never been let go.)
        FREED.store(false, Ordering::Relaxed);
        unsafe { release() };
        clear_input();
    } else {
        unsafe { settle(hwnd) };
    }
}
/// For test runs: as if the player tabbed out, and came back.
pub fn test_focus(front: bool) {
    PRETENDED.store(front, Ordering::Relaxed);
    if let Some(w) = WINDOW.get() {
        let h = w.hwnd;
        run_on_window(Box::new(move |_| unsafe { turned(h as HWND, front, false) }));
    }
}
static POINTER_LEFT: AtomicU32 = AtomicU32::new(0);
static POINTER_RIGHT: AtomicU32 = AtomicU32::new(0);

/// Where the pointer was when its left button went down (the canvas), and, once it is up again, when and where that was; how far the wheel has gone since the start: for the menus' own
/// thread (`hand`).
type Held = ((f32, f32), Option<(std::time::Instant, (f32, f32))>);
static HELD: parking_lot::Mutex<Option<Held>> = parking_lot::Mutex::new(None);
static WHEEL_WAY: AtomicI32 = AtomicI32::new(0);
/// So long it still counts as held where it was let go: the menus look once a frame, and what was drawn along goes to its end.
const LET_GO: std::time::Duration = std::time::Duration::from_millis(80);
fn holds() -> bool {
    HELD.lock().is_some_and(|h| h.1.is_none())
}
/// The window hears of the mouse wherever it is, from the button's going down until it is up (a click may close the menu it was made in: it is let go all the same).
static GRABBED: AtomicBool = AtomicBool::new(false);
/// Up again. False: it wasn't held.
fn let_go() -> bool {
    let at = pointer_at();
    let mut h = HELD.lock();
    match h.as_mut().filter(|h| h.1.is_none()) {
        Some(h) => {
            h.1 = Some((std::time::Instant::now(), at.unwrap_or(h.0)));
            true
        }
        None => false,
    }
}

/// The pointer as it is now.
pub struct Hand {
    pub at: Option<(f32, f32)>,
    /// Where it was pressed, while it is held.
    pub held: Option<(f32, f32)>,
    pub wheel: i32,
}
pub fn hand() -> Hand {
    let wheel = WHEEL_WAY.load(Ordering::Relaxed);
    let h = *HELD.lock();
    match h {
        Some((from, Some((when, at)))) if when.elapsed() < LET_GO => Hand { at: Some(at), held: Some(from), wheel },
        Some((_, Some(_))) | None => Hand { at: pointer_at(), held: None, wheel },
        Some((from, None)) => Hand { at: pointer_at(), held: Some(from), wheel },
    }
}

/// Control `pointer <x> <y> down` / `up` and `pointer wheel <n>` (tests).
pub fn test_hold(down: bool) {
    if down {
        let at = pointer_at();
        *HELD.lock() = at.map(|a| (a, None));
    } else {
        let_go();
    }
}
pub fn test_wheel(n: i32) {
    WHEEL_WAY.fetch_add(n, Ordering::Relaxed);
    WHEEL.fetch_add(n, Ordering::Relaxed);
}

/// A canvas point standing in for the cursor (control `pointer`, tests).
static TEST_POINTER: parking_lot::Mutex<Option<(f32, f32)>> = parking_lot::Mutex::new(None);

/// Control `pointer <x> <y> [click|rclick]` / `pointer -`: the cursor at that
/// canvas point (1920 x 1080), clicked if asked, as a mouse would.
pub fn test_pointer(p: Option<(f32, f32)>, left: bool, right: bool) {
    *TEST_POINTER.lock() = p;
    if left {
        POINTER_LEFT.fetch_add(1, Ordering::Relaxed);
    }
    if right {
        POINTER_RIGHT.fetch_add(1, Ordering::Relaxed);
    }
}

/// Pointer mode on or off (the pad read, at each menu change).
pub fn set_pointer_mode(on: bool) {
    if POINTER_MODE.swap(on, Ordering::SeqCst) != on {
        crate::info!("input: menu pointer {}", if on { "on" } else { "off" });
        *HELD.lock() = None;
        if let Some(w) = WINDOW.get() {
            unsafe { PostMessageW(w.hwnd as HWND, WM_APP_POINTER, on as usize, 0) };
        }
    }
}

/// The cursor on the 1920 x 1080 UI canvas (None outside the picture or the
/// window), and whether the left and right buttons were clicked since the
/// last call.
pub fn pointer_state() -> (Option<(f32, f32)>, bool, bool) {
    let left = POINTER_LEFT.swap(0, Ordering::Relaxed) > 0;
    let right = POINTER_RIGHT.swap(0, Ordering::Relaxed) > 0;
    (pointer_at(), left, right)
}

fn pointer_at() -> Option<(f32, f32)> {
    if let Some(p) = *TEST_POINTER.lock() {
        return Some(p);
    }
    if crate::testrun::behind() {
        return None;
    }
    let w = WINDOW.get()?;
    let mut p = POINT { x: 0, y: 0 };
    let ok = unsafe { GetCursorPos(&mut p) != 0 && ScreenToClient(w.hwnd as HWND, &mut p) != 0 };
    let ((x0, y0, x1, y1), _) = *crate::picture::LAST.lock();
    if !ok || x1 <= x0 || y1 <= y0 {
        return None;
    }
    // (Held, it goes on past the picture's edge: a bar is drawn to its end that way.)
    if (p.x < x0 || p.y < y0 || p.x >= x1 || p.y >= y1) && !holds() {
        return None;
    }
    // (The canvas at 16:9 in a frame of another shape: `title_patches::hud_scale`.)
    let (ku, kv) = crate::title_patches::hud_scale();
    let u = ((p.x - x0) as f32 / (x1 - x0) as f32 - 0.5) * ku + 0.5;
    let v = ((p.y - y0) as f32 / (y1 - y0) as f32 - 0.5) * kv + 0.5;
    if (!(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v)) && !holds() {
        return None;
    }
    Some((u * 1920.0, v * 1080.0))
}

/// Switches the display mode from another thread (control `display`):
/// None toggles as Alt+Enter does.
pub fn request_mode(m: Option<DisplayMode>) -> Result<(), String> {
    let w = WINDOW.get().ok_or("no window (headless run)")?;
    let code = match m {
        None => 0,
        Some(DisplayMode::Windowed) => 1,
        Some(DisplayMode::Borderless) => 2,
        Some(DisplayMode::Fullscreen) => 3,
    };
    unsafe { PostMessageW(w.hwnd as HWND, WM_APP_DISPLAY, code, 0) };
    Ok(())
}

/// Another refresh rate for exclusive fullscreen while the game runs (the PC
/// menu; 0: the desktop's), taken at once when the window is in it.
pub fn set_exclusive_rate(hz: u32) -> Result<(), String> {
    let full = {
        let mut d = DISPLAY.lock();
        d.exclusive.2 = hz;
        d.mode == DisplayMode::Fullscreen
    };
    if full { request_mode(Some(DisplayMode::Fullscreen)) } else { Ok(()) }
}

/// The monitor whose display mode was switched (device name, NUL-terminated).
static SWITCHED: Mutex<Option<Vec<u16>>> = Mutex::new(None);

pub fn key_down(vk: u8) -> bool {
    KEYS[vk as usize].load(Ordering::Relaxed)
}

/// The frame (flip) up to which a key counts as down after it went down
/// (`take_pressed`; 0: none): a tap shorter than the title's frames still
/// reaches it -- at a few frames a second a quick Escape fell between two
/// pad reads (run 20261101-192722), and the title opens its pause menu only
/// for Options held over more than one frame (1-frame presses never did,
/// 2-frame ones did: runs 20261101-180016, -192722).
static PRESSED: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];
const TAP_FRAMES: u64 = 2;

/// The keys tapped recently, for this pad read.
pub fn take_pressed() -> [bool; 256] {
    let now = crate::picture::FRAMES.load(Ordering::Relaxed);
    std::array::from_fn(|i| {
        let until = PRESSED[i].load(Ordering::Relaxed);
        until != 0 && now <= until
    })
}

/// Raw mouse counts and wheel notches since the previous call.
pub fn take_mouse() -> (i64, i64, i32) {
    (MOUSE_DX.swap(0, Ordering::Relaxed), MOUSE_DY.swap(0, Ordering::Relaxed), WHEEL.swap(0, Ordering::Relaxed))
}

/// Until when (process ms) injected motion counts as captured mouse input.
static INJECTED_UNTIL: AtomicI64 = AtomicI64::new(0);

/// Debug (control `mouse <dx> <dy> [ms]`): raw counts as if the captured
/// mouse had moved, spread evenly over `ms` (5 ms steps).
pub fn inject_mouse(dx: i64, dy: i64, ms: u64) {
    let steps = (ms / 5).max(1) as i64;
    INJECTED_UNTIL.store(crate::log::elapsed_ms() as i64 + ms as i64 + 500, Ordering::Relaxed);
    let _ = std::thread::Builder::new().name("mouse-inject".into()).spawn(move || {
        let (mut sx, mut sy) = (0i64, 0i64);
        for i in 1..=steps {
            let (tx, ty) = (dx * i / steps, dy * i / steps);
            if !crate::input::mouse_motion(tx - sx, ty - sy) {
                MOUSE_DX.fetch_add(tx - sx, Ordering::Relaxed);
                MOUSE_DY.fetch_add(ty - sy, Ordering::Relaxed);
            }
            (sx, sy) = (tx, ty);
            if i < steps {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    });
}

/// As a hand moves a mouse (control `mouse hand SECONDS [seed] [reports a second]`): strokes of all lengths, short ones and long flicks, each quick in its middle, some turned back at once, a
/// little trembling, rests between them. The way it went, a line for each report (ms since the start, counts to the right and down so far), goes into `hand.txt` of the run's folder.
pub fn by_hand(seconds: f64, seed: u64, rate: f64) {
    INJECTED_UNTIL.store(crate::log::elapsed_ms() as i64 + (seconds * 1e3) as i64 + 500, Ordering::Relaxed);
    let _ = std::thread::Builder::new().name("mouse-hand".into()).spawn(move || {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut dice = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let (t0, start) = (crate::log::elapsed_ms(), std::time::Instant::now());
        let (mut at, mut told) = ([0.0f64; 2], [0i64; 2]);
        // (The stroke under way: from where, how far, since when, how long. A rest is one of no length.)
        let (mut from, mut far, mut since, mut long) = ([0.0f64; 2], [0.0f64; 2], 0.0f64, 0.0f64);
        let mut last = 1.0;
        let mut out = String::new();
        let mut n = 0u64;
        loop {
            let t = start.elapsed().as_secs_f64();
            if t >= seconds {
                break;
            }
            // (All reports due since the last look, each at its own moment.)
            while (n as f64) < t * rate {
                let t = n as f64 / rate;
                n += 1;
                if t >= since + long {
                    from = [0, 1].map(|i| from[i] + far[i]);
                    since = t;
                    if far != [0.0; 2] && dice() < 0.35 {
                        (far, long) = ([0.0; 2], 0.03 + 0.35 * dice());
                    } else {
                        // (From 40 to 2,500 counts, as many short ones as long; back the other way more often than on.)
                        let way = 40.0 * (62.5f64).powf(dice());
                        last = if dice() < 0.65 { -last } else { last };
                        let up = (dice() - 0.5) * 0.5 * way - from[1] * 0.4;
                        far = [last * way, up.clamp(-500.0, 500.0)];
                        long = 0.07 + 0.045 * (way / 40.0).ln() * (0.7 + 0.8 * dice());
                    }
                }
                let u = ((t - since) / long.max(1e-6)).clamp(0.0, 1.0);
                let part = u * u * u * (10.0 + u * (6.0 * u - 15.0));
                let shake = 0.8 * (t * 59.0).sin() * (t * 7.3).sin();
                at = [from[0] + far[0] * part + shake, from[1] + far[1] * part + 0.6 * shake];
                let to = at.map(|v| v.round() as i64);
                let d = [to[0] - told[0], to[1] - told[1]];
                told = to;
                if d != [0; 2] && !crate::input::mouse_motion(d[0], d[1]) {
                    MOUSE_DX.fetch_add(d[0], Ordering::Relaxed);
                    MOUSE_DY.fetch_add(d[1], Ordering::Relaxed);
                }
                // (When the game was told, not when the hand was there.)
                out += &format!("{:.3} {} {}\n", t0 + start.elapsed().as_secs_f64() * 1e3, told[0], told[1]);
            }
            std::thread::sleep(std::time::Duration::from_micros(400));
        }
        let _ = at;
        if let Some(d) = crate::run_dir() {
            let _ = std::fs::write(d.join("hand.txt"), out);
            crate::info!("mouse: the hand rests, {n} reports in hand.txt");
        }
    });
}

/// The same in one piece (`mouse turns`).
pub fn told_mouse(dx: i64, dy: i64) {
    INJECTED_UNTIL.store(crate::log::elapsed_ms() as i64 + 500, Ordering::Relaxed);
    if (dx, dy) != (0, 0) && !crate::input::mouse_motion(dx, dy) {
        MOUSE_DX.fetch_add(dx, Ordering::Relaxed);
        MOUSE_DY.fetch_add(dy, Ordering::Relaxed);
    }
}

/// Mouse input is live: captured, or injected motion pending.
pub fn mouse_live() -> bool {
    CAPTURED.load(Ordering::Relaxed) || crate::log::elapsed_ms() as i64 <= INJECTED_UNTIL.load(Ordering::Relaxed)
}

const VK_SHIFT: usize = 0x10;
const VK_CONTROL: usize = 0x11;
const VK_MENU: usize = 0x12;
const VK_RETURN: u32 = 0x0D;
const VK_F4: u32 = 0x73;
const VK_F11: u32 = 0x7A;

/// The left/right-specific key of a key message (Shift by scan code, Ctrl
/// and Alt by the extended-key flag).
fn specific_vk(wp: WPARAM, lp: LPARAM) -> usize {
    let vk = wp & 0xFF;
    let extended = (lp >> 24) & 1 != 0;
    match vk {
        VK_SHIFT => {
            let sc = ((lp >> 16) & 0xFF) as u32;
            let v = unsafe { MapVirtualKeyW(sc, MAPVK_VSC_TO_VK_EX) } as usize;
            if v == 0xA1 { 0xA1 } else { 0xA0 }
        }
        VK_CONTROL => {
            if extended {
                0xA3
            } else {
                0xA2
            }
        }
        VK_MENU => {
            if extended {
                0xA5
            } else {
                0xA4
            }
        }
        v => v,
    }
}

fn set_key(wp: WPARAM, lp: LPARAM, down: bool) {
    if down {
        KBM_ACTIVITY.store(true, Ordering::Relaxed);
    }
    set_vk(specific_vk(wp, lp), down);
}

/// Keyboard or mouse input since the last pad read (`take_kbm_activity`:
/// which device the prompts show, `prompts`).
static KBM_ACTIVITY: AtomicBool = AtomicBool::new(false);

pub fn take_kbm_activity() -> bool {
    KBM_ACTIVITY.swap(false, Ordering::Relaxed)
}

/// Debug (control `key <input> [ms]`): a key (virtual-key code, modifiers
/// by their left/right codes) or a mouse button (bit, as `MOUSE_BUTTONS`)
/// held for `ms` as if pressed in the window.
pub fn inject_input(vk: Option<u8>, button: Option<u8>, ms: u64) {
    // (As a press in the window: a binding row of the PC menu waiting for an
    // input takes it.)
    let input = vk.map(sotc_config::bindings::Input::Key).or(button.map(sotc_config::bindings::Input::Mouse));
    if input.is_some_and(crate::pcmenu::capture_input) {
        return;
    }
    KBM_ACTIVITY.store(true, Ordering::Relaxed);
    let set = move |down: bool| {
        if let Some(vk) = vk {
            set_vk(vk as usize, down);
        }
        if let Some(b) = button {
            if down {
                MOUSE_BUTTONS.fetch_or(1 << b, Ordering::Relaxed);
            } else {
                MOUSE_BUTTONS.fetch_and(!(1 << b), Ordering::Relaxed);
            }
        }
    };
    set(true);
    let _ = std::thread::Builder::new().name("key-inject".into()).spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(ms));
        set(false);
    });
}

fn set_vk(vk: usize, down: bool) {
    KEYS[vk].store(down, Ordering::Relaxed);
    if down {
        PRESSED[vk].store(crate::picture::FRAMES.load(Ordering::Relaxed) + TAP_FRAMES, Ordering::Relaxed);
    }
    // The generic modifier is down while either side is.
    let generic = match vk {
        0xA0 | 0xA1 => Some((VK_SHIFT, 0xA0, 0xA1)),
        0xA2 | 0xA3 => Some((VK_CONTROL, 0xA2, 0xA3)),
        0xA4 | 0xA5 => Some((VK_MENU, 0xA4, 0xA5)),
        _ => None,
    };
    if let Some((g, l, r)) = generic {
        KEYS[g].store(KEYS[l].load(Ordering::Relaxed) || KEYS[r].load(Ordering::Relaxed), Ordering::Relaxed);
    }
}

fn clear_input() {
    for k in KEYS.iter() {
        k.store(false, Ordering::Relaxed);
    }
    for p in PRESSED.iter() {
        p.store(0, Ordering::Relaxed);
    }
    MOUSE_BUTTONS.store(0, Ordering::Relaxed);
    MOUSE_DX.store(0, Ordering::Relaxed);
    MOUSE_DY.store(0, Ordering::Relaxed);
    WHEEL.store(0, Ordering::Relaxed);
}

/// Confines the (hidden) cursor to the client area.
unsafe fn clip(hwnd: HWND) {
    let mut r = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    unsafe {
        GetClientRect(hwnd, &mut r);
        let mut tl = POINT { x: r.left, y: r.top };
        let mut br = POINT { x: r.right, y: r.bottom };
        ClientToScreen(hwnd, &mut tl);
        ClientToScreen(hwnd, &mut br);
        let screen = RECT { left: tl.x, top: tl.y, right: br.x, bottom: br.y };
        ClipCursor(&screen);
    }
}

unsafe fn capture(hwnd: HWND) {
    if CAPTURED.swap(true, Ordering::SeqCst) {
        return;
    }
    // (A test run takes nothing of the screen's.)
    if !crate::testrun::no_devices() {
        unsafe {
            clip(hwnd);
            ShowCursor(0);
        }
    }
    MOUSE_DX.store(0, Ordering::Relaxed);
    MOUSE_DY.store(0, Ordering::Relaxed);
}

unsafe fn release() {
    if !CAPTURED.swap(false, Ordering::SeqCst) {
        return;
    }
    if !crate::testrun::no_devices() {
        unsafe {
            ClipCursor(std::ptr::null());
            ShowCursor(1);
        }
    }
    MOUSE_BUTTONS.store(0, Ordering::Relaxed);
}

unsafe fn raw_input(lp: LPARAM) {
    let mut ri: RAWINPUT = unsafe { std::mem::zeroed() };
    let mut size = std::mem::size_of::<RAWINPUT>() as u32;
    let n = unsafe { GetRawInputData(lp as HRAWINPUT, RID_INPUT, &mut ri as *mut RAWINPUT as *mut _, &mut size, std::mem::size_of::<RAWINPUTHEADER>() as u32) };
    if n == u32::MAX || ri.header.dwType != RIM_TYPEMOUSE || !CAPTURED.load(Ordering::Relaxed) {
        return;
    }
    let m = unsafe { ri.data.mouse };
    KBM_ACTIVITY.store(true, Ordering::Relaxed);
    // (Absolute-position devices such as tablets and remote desktops are not
    // raw counts: MOUSE_MOVE_ABSOLUTE.)
    // (Into the game camera at once - `input::mouse_motion` - or kept for
    // the pad read.)
    if m.usFlags & 1 == 0 && !crate::input::mouse_motion(m.lLastX as i64, m.lLastY as i64) {
        MOUSE_DX.fetch_add(m.lLastX as i64, Ordering::Relaxed);
        MOUSE_DY.fetch_add(m.lLastY as i64, Ordering::Relaxed);
    }
    let flags = unsafe { m.Anonymous.Anonymous.usButtonFlags } as u32;
    let data = unsafe { m.Anonymous.Anonymous.usButtonData } as i16;
    for b in 0..5 {
        let (down, up) = (1u32 << (2 * b), 2u32 << (2 * b));
        // (A binding row of the PC menu waiting for an input takes it.)
        if flags & down != 0 && !crate::pcmenu::capture_input(sotc_config::bindings::Input::Mouse(b as u8)) {
            MOUSE_BUTTONS.fetch_or(1 << b, Ordering::Relaxed);
        }
        if flags & up != 0 {
            MOUSE_BUTTONS.fetch_and(!(1 << b), Ordering::Relaxed);
        }
    }
    if flags & RI_MOUSE_WHEEL as u32 != 0 {
        let wheel = if data > 0 { sotc_config::bindings::Input::WheelUp } else { sotc_config::bindings::Input::WheelDown };
        if data == 0 || !crate::pcmenu::capture_input(wheel) {
            WHEEL.fetch_add(data as i32 / 120, Ordering::Relaxed);
        }
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// A monitor: its handle, whole area, work area (without the taskbar) and
/// device name (NUL-terminated).
struct Monitor {
    handle: HMONITOR,
    rect: RECT,
    work: RECT,
    device: Vec<u16>,
}

unsafe fn monitor_info(h: HMONITOR) -> Option<Monitor> {
    let mut mi: MONITORINFOEXW = unsafe { std::mem::zeroed() };
    mi.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
    if unsafe { GetMonitorInfoW(h, &mut mi as *mut MONITORINFOEXW as *mut MONITORINFO) } == 0 {
        return None;
    }
    let n = mi.szDevice.iter().position(|&c| c == 0).unwrap_or(mi.szDevice.len());
    let mut device = mi.szDevice[..n].to_vec();
    device.push(0);
    Some(Monitor { handle: h, rect: mi.monitorInfo.rcMonitor, work: mi.monitorInfo.rcWork, device })
}

unsafe extern "system" fn enum_monitor(h: HMONITOR, _dc: HDC, _r: *mut RECT, data: LPARAM) -> windows_sys::core::BOOL {
    let v = unsafe { &mut *(data as *mut Vec<HMONITOR>) };
    v.push(h);
    1
}

/// The monitor named in settings (its own name, as `monitors` has it, or a
/// device name such as \\.\DISPLAY2), or the primary one.
unsafe fn find_monitor(name: &str) -> Option<Monitor> {
    let mut hs: Vec<HMONITOR> = Vec::new();
    unsafe { EnumDisplayMonitors(std::ptr::null_mut(), std::ptr::null(), Some(enum_monitor), &mut hs as *mut Vec<HMONITOR> as LPARAM) };
    let all: Vec<Monitor> = hs.into_iter().filter_map(|h| unsafe { monitor_info(h) }).collect();
    let dev = |m: &Monitor| String::from_utf16_lossy(&m.device[..m.device.len() - 1]);
    if !name.eq_ignore_ascii_case("primary") {
        let names = named(&all);
        if let Some(i) = all.iter().position(|m| dev(m).eq_ignore_ascii_case(name)).or_else(|| names.iter().position(|n| n.eq_ignore_ascii_case(name))) {
            return all.into_iter().nth(i);
        }
        crate::warn!("display: monitor '{name}' not found; using the primary monitor");
    }
    let primary = unsafe { MonitorFromWindow(std::ptr::null_mut(), MONITOR_DEFAULTTOPRIMARY) };
    unsafe { monitor_info(primary) }
}

fn text(w: &[u16]) -> String {
    String::from_utf16_lossy(&w[..w.iter().position(|&c| c == 0).unwrap_or(w.len())])
}

/// The monitors that are on, as Windows lists them, each with its device name.
fn display_paths() -> Vec<(windows_sys::Win32::Devices::Display::DISPLAYCONFIG_PATH_INFO, String)> {
    use windows_sys::Win32::Devices::Display::*;
    let mut out = Vec::new();
    // SAFETY: Windows' own calls, with buffers as large as it asked for.
    unsafe {
        let (mut np, mut nm) = (0u32, 0u32);
        if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut np, &mut nm) != 0 {
            return out;
        }
        let mut paths: Vec<DISPLAYCONFIG_PATH_INFO> = (0..np).map(|_| std::mem::zeroed()).collect();
        let mut modes: Vec<DISPLAYCONFIG_MODE_INFO> = (0..nm).map(|_| std::mem::zeroed()).collect();
        if QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &mut np, paths.as_mut_ptr(), &mut nm, modes.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return out;
        }
        for p in &paths[..(np as usize).min(paths.len())] {
            let mut from: DISPLAYCONFIG_SOURCE_DEVICE_NAME = std::mem::zeroed();
            from.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
            from.header.size = std::mem::size_of_val(&from) as u32;
            (from.header.adapterId, from.header.id) = (p.sourceInfo.adapterId, p.sourceInfo.id);
            if DisplayConfigGetDeviceInfo(&mut from.header) == 0 {
                out.push((*p, text(&from.viewGdiDeviceName)));
            }
        }
    }
    out
}

/// What a monitor calls itself ("DELL U2720Q"), by its device name; nothing where it doesn't say.
fn monitor_names() -> Vec<(String, String)> {
    use windows_sys::Win32::Devices::Display::*;
    let name = |p: &DISPLAYCONFIG_PATH_INFO| {
        // SAFETY: Windows' own call, with a buffer as large as it says.
        unsafe {
            let mut to: DISPLAYCONFIG_TARGET_DEVICE_NAME = std::mem::zeroed();
            to.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME;
            to.header.size = std::mem::size_of_val(&to) as u32;
            (to.header.adapterId, to.header.id) = (p.targetInfo.adapterId, p.targetInfo.id);
            (DisplayConfigGetDeviceInfo(&mut to.header) == 0).then(|| text(&to.monitorFriendlyDeviceName))
        }
    };
    display_paths().into_iter().filter_map(|(p, device)| Some((device, name(&p)?))).collect()
}

/// A monitor's HDR as Windows has it: the display takes it, it is switched on.
fn hdr_of(p: &windows_sys::Win32::Devices::Display::DISPLAYCONFIG_PATH_INFO) -> (bool, bool) {
    use windows_sys::Win32::Devices::Display::*;
    /// Windows 11 24H2's answer (`DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO_2`, kind 15).
    #[repr(C)]
    struct Newer {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER,
        bits: u32,
        encoding: i32,
        per_channel: u32,
        /// 0 ordinary, 1 wide colours, 2 HDR.
        mode: i32,
    }
    // SAFETY: Windows' own calls, with buffers as large as they say.
    unsafe {
        let mut n: Newer = std::mem::zeroed();
        (n.header.r#type, n.header.size) = (15, std::mem::size_of_val(&n) as u32);
        (n.header.adapterId, n.header.id) = (p.targetInfo.adapterId, p.targetInfo.id);
        if DisplayConfigGetDeviceInfo(&mut n.header) == 0 {
            return (n.bits & 1 << 4 != 0, n.mode == 2);
        }
        // (Before that: bit 0 the display takes it, 1 on, 2 wide colours only, 3 switched off by force.)
        let mut o: DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO = std::mem::zeroed();
        (o.header.r#type, o.header.size) = (DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO, std::mem::size_of_val(&o) as u32);
        (o.header.adapterId, o.header.id) = (p.targetInfo.adapterId, p.targetInfo.id);
        let v = if DisplayConfigGetDeviceInfo(&mut o.header) == 0 { o.Anonymous.value } else { 0 };
        (v & 1 != 0, v & 0b1110 == 0b10)
    }
}

/// Whether the monitor the window is on shows HDR now: Windows' own switch for it. The graphics driver isn't to be asked: NVIDIA's offers HDR for each display that
/// could take it, switched on or not (2026-12-24), and where it is off Windows makes an ordinary picture of what comes, far too bright.
/// (`SOTC_DISPLAY_HDR=1` or `0`: as if it were on or off.)
pub fn hdr() -> bool {
    static SAID: AtomicU32 = AtomicU32::new(u32::MAX);
    match std::env::var("SOTC_DISPLAY_HDR").as_deref() {
        Ok("1") => return true,
        Ok("0") => return false,
        _ => {}
    }
    // SAFETY: the game's own window.
    let Some(m) = WINDOW.get().and_then(|w| unsafe { window_monitor(w.hwnd as HWND) }) else { return false };
    let device = text(&m.device);
    // (One picture may go to several displays.)
    let all: Vec<(bool, bool)> = display_paths().iter().filter(|p| p.1.eq_ignore_ascii_case(&device)).map(|p| hdr_of(&p.0)).collect();
    let (can, on) = (all.iter().any(|a| a.0), !all.is_empty() && all.iter().all(|a| a.1));
    let now = can as u32 | (on as u32) << 1;
    if SAID.swap(now, Ordering::Relaxed) != now {
        crate::info!("display: {}", if on { "HDR is on" } else if can { "it takes HDR, but Windows' HDR is off for it" } else { "no HDR" });
    }
    on
}

/// What to call each of these: its own name, the second of one name "name (2)", as SDL has them for the launcher (`sdl::window::names`).
fn named(l: &[Monitor]) -> Vec<String> {
    let names = monitor_names();
    let mut out: Vec<String> = Vec::new();
    let mut plain: Vec<String> = Vec::new();
    for m in l {
        let device = String::from_utf16_lossy(&m.device[..m.device.len() - 1]);
        let name = names.iter().find(|n| n.0.eq_ignore_ascii_case(&device)).map(|n| n.1.trim().to_string()).filter(|n| !n.is_empty()).unwrap_or_else(|| "Display".into());
        let n = plain.iter().filter(|p| **p == name).count();
        out.push(if n == 0 { name.clone() } else { format!("{name} ({})", n + 1) });
        plain.push(name);
    }
    out
}
/// The monitors there are, by name.
pub fn monitors() -> Vec<String> {
    let mut hs: Vec<HMONITOR> = Vec::new();
    // SAFETY: the callback gets this list.
    unsafe { EnumDisplayMonitors(std::ptr::null_mut(), std::ptr::null(), Some(enum_monitor), &mut hs as *mut Vec<HMONITOR> as LPARAM) };
    let l: Vec<Monitor> = hs.into_iter().filter_map(|h| unsafe { monitor_info(h) }).collect();
    named(&l)
}

/// How large the monitor is that the settings name.
pub fn screen_size() -> Option<(u32, u32)> {
    // SAFETY: plain questions.
    let m = unsafe { find_monitor(&crate::config::now().monitor) }?;
    Some(((m.rect.right - m.rect.left).max(0) as u32, (m.rect.bottom - m.rect.top).max(0) as u32))
}
/// The sizes it can show.
pub fn screen_sizes() -> Vec<(u32, u32)> {
    let mut l = Vec::new();
    // SAFETY: plain questions, into a record of ours.
    unsafe {
        let Some(m) = find_monitor(&crate::config::now().monitor) else { return l };
        let mut dm: DEVMODEW = std::mem::zeroed();
        dm.dmSize = std::mem::size_of::<DEVMODEW>() as u16;
        for i in 0.. {
            if EnumDisplaySettingsW(m.device.as_ptr(), i, &mut dm) == 0 {
                break;
            }
            let z = (dm.dmPelsWidth, dm.dmPelsHeight);
            if dm.dmBitsPerPel == 32 && !l.contains(&z) {
                l.push(z);
            }
        }
    }
    l
}
/// The rates it can show, the highest first.
pub fn screen_rates() -> Vec<u32> {
    let mut l = Vec::new();
    // SAFETY: plain questions, into a record of ours.
    unsafe {
        let Some(m) = find_monitor(&crate::config::now().monitor) else { return l };
        let mut dm: DEVMODEW = std::mem::zeroed();
        dm.dmSize = std::mem::size_of::<DEVMODEW>() as u16;
        for i in 0.. {
            if EnumDisplaySettingsW(m.device.as_ptr(), i, &mut dm) == 0 {
                break;
            }
            if dm.dmBitsPerPel == 32 && dm.dmDisplayFrequency >= 50 && !l.contains(&dm.dmDisplayFrequency) {
                l.push(dm.dmDisplayFrequency);
            }
        }
    }
    l.sort_unstable_by(|a, b| b.cmp(a));
    l
}
/// How often it shows a picture (Hz; None: it doesn't say).
pub fn screen_hz() -> Option<u32> {
    // SAFETY: plain questions, into a record of ours.
    unsafe {
        let m = find_monitor(&crate::config::now().monitor)?;
        let mut dm: DEVMODEW = std::mem::zeroed();
        dm.dmSize = std::mem::size_of::<DEVMODEW>() as u16;
        (EnumDisplaySettingsW(m.device.as_ptr(), ENUM_CURRENT_SETTINGS, &mut dm) != 0 && dm.dmDisplayFrequency > 1).then_some(dm.dmDisplayFrequency)
    }
}

/// How bright the desktop's ordinary windows are on the game's monitor while it is in HDR (nits; Windows' "SDR content brightness"), as last looked at.
static DESKTOP_WHITE: AtomicU32 = AtomicU32::new(0);
pub fn desktop_white() -> f32 {
    if DESKTOP_WHITE.load(Ordering::Relaxed) == 0 {
        look_at_white();
    }
    DESKTOP_WHITE.load(Ordering::Relaxed) as f32
}
/// Looked at when the game starts, comes to the front, or the displays change: whoever moves Windows' slider does it in another window.
fn look_at_white() {
    use windows_sys::Win32::Devices::Display::*;
    // SAFETY: the game's own window; Windows' own call, with a buffer as large as it says.
    let white = unsafe {
        let device = WINDOW.get().and_then(|w| window_monitor(w.hwnd as HWND)).map(|m| text(&m.device));
        display_paths().iter().filter(|p| device.as_ref().is_none_or(|d| p.1.eq_ignore_ascii_case(d))).find_map(|(p, _)| {
            let mut l: DISPLAYCONFIG_SDR_WHITE_LEVEL = std::mem::zeroed();
            (l.header.r#type, l.header.size) = (DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, std::mem::size_of_val(&l) as u32);
            (l.header.adapterId, l.header.id) = (p.targetInfo.adapterId, p.targetInfo.id);
            // (A thousand stand for 80 nits.)
            (DisplayConfigGetDeviceInfo(&mut l.header) == 0).then_some(l.SDRWhiteLevel * 80 / 1000)
        })
    };
    DESKTOP_WHITE.store(white.unwrap_or(200).clamp(80, 1000), Ordering::Relaxed);
}

/// The game goes to that monitor ("primary" or a device name), in the way it is shown now.
pub fn set_monitor(name: &str) {
    if crate::testrun::behind() {
        return;
    }
    let name = name.to_string();
    run_on_window(Box::new(move |hwnd| {
        let hwnd = hwnd as HWND;
        // SAFETY: the window's own thread.
        unsafe {
            let (Some(to), Some(from)) = (find_monitor(&name), window_monitor(hwnd)) else { return };
            if to.device == from.device {
                return;
            }
            let mode = DISPLAY.lock().mode;
            if mode == DisplayMode::Fullscreen {
                restore_display();
            }
            // (A window lands in the middle; it is measured again there: the monitor may have another scale.)
            let (cw, ch) = windowed_client(&to);
            SetWindowPos(hwnd, HWND_TOP, to.work.left + 1, to.work.top + 1, 320, 180, SWP_NOZORDER);
            let (fw, fh) = frame_for_client(hwnd, cw, ch);
            let x = to.work.left + ((to.work.right - to.work.left) - fw).max(0) / 2;
            let y = to.work.top + ((to.work.bottom - to.work.top) - fh).max(0) / 2;
            DISPLAY.lock().windowed = Some(RECT { left: x, top: y, right: x + fw, bottom: y + fh });
            crate::info!("display: to the monitor {}", String::from_utf16_lossy(&to.device[..to.device.len() - 1]));
            apply_mode(hwnd, mode);
        }
    }));
}

/// The key where a US keyboard has a letter (`bindings::PLACE`).
pub fn key_there(letter: u8) -> Option<u8> {
    let place = *sotc_config::bindings::LETTER_PLACES.get(letter.wrapping_sub(b'A') as usize)?;
    // SAFETY: a plain question.
    Some(unsafe { MapVirtualKeyW(place as u32, MAPVK_VSC_TO_VK_EX) } as u8).filter(|k| *k != 0)
}

/// What stands on a key of the player's keyboard (`bindings::SIGN`).
pub fn key_sign(vk: u8) -> Option<char> {
    // SAFETY: a plain question. (The highest bit: it only puts an accent on the next letter.)
    char::from_u32(unsafe { MapVirtualKeyW(vk as u32, MAPVK_VK_TO_CHAR) } & 0xFFFF).filter(|c| *c != '\0')
}

/// The window gets the size the settings say now, in the middle of its monitor, where it is one.
pub fn set_window_size() {
    if crate::testrun::behind() {
        return;
    }
    run_on_window(Box::new(|hwnd| {
        let hwnd = hwnd as HWND;
        // SAFETY: the window's own thread.
        unsafe {
            let Some(m) = window_monitor(hwnd) else { return };
            let (cw, ch) = windowed_client(&m);
            let (fw, fh) = frame_for_client(hwnd, cw, ch);
            let (x, y) = (m.work.left + ((m.work.right - m.work.left) - fw).max(0) / 2, m.work.top + ((m.work.bottom - m.work.top) - fh).max(0) / 2);
            let mut d = DISPLAY.lock();
            d.windowed = Some(RECT { left: x, top: y, right: x + fw, bottom: y + fh });
            let is_one = d.mode == DisplayMode::Windowed;
            drop(d);
            if is_one {
                SetWindowPos(hwnd, HWND_NOTOPMOST, x, y, fw, fh, SWP_NOZORDER | SWP_NOACTIVATE);
            }
        }
    }));
}

/// The refresh rate of the monitor the window is on (Hz; 0: unknown), looked up again at most every two seconds.
pub fn refresh_hz() -> u32 {
    static AT: Mutex<Option<(std::time::Instant, u32)>> = Mutex::new(None);
    let mut g = AT.lock();
    if let Some((t, hz)) = *g {
        if t.elapsed() < std::time::Duration::from_secs(2) {
            return hz;
        }
    }
    let hz = WINDOW
        .get()
        .and_then(|w| unsafe { window_monitor(w.hwnd as HWND) })
        .map_or(0, |m| {
            let mut dm: DEVMODEW = unsafe { std::mem::zeroed() };
            dm.dmSize = std::mem::size_of::<DEVMODEW>() as u16;
            if unsafe { EnumDisplaySettingsW(m.device.as_ptr(), ENUM_CURRENT_SETTINGS, &mut dm) } != 0 { dm.dmDisplayFrequency } else { 0 }
        });
    *g = Some((std::time::Instant::now(), hz));
    hz
}

unsafe fn window_monitor(hwnd: HWND) -> Option<Monitor> {
    unsafe { monitor_info(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)) }
}

const WINDOWED_STYLE: WINDOW_STYLE = WS_OVERLAPPEDWINDOW;
const FULL_STYLE: WINDOW_STYLE = WS_POPUP;

/// The window rect for a client size at the window's DPI.
unsafe fn frame_for_client(hwnd: HWND, w: i32, h: i32) -> (i32, i32) {
    let mut r = RECT { left: 0, top: 0, right: w, bottom: h };
    let dpi = unsafe { GetDpiForWindow(hwnd) }.max(96);
    unsafe { AdjustWindowRectExForDpi(&mut r, WINDOWED_STYLE, 0, 0, dpi) };
    (r.right - r.left, r.bottom - r.top)
}

/// The default windowed client size on a monitor: settings, else the
/// largest 16:9 area within 3/4 of its work area.
fn windowed_client(m: &Monitor) -> (i32, i32) {
    let work = ((m.work.right - m.work.left).max(0) as u32, (m.work.bottom - m.work.top).max(0) as u32);
    let (w, h) = sotc_config::settings::window_size(&crate::config::now(), work);
    (w as i32, h as i32)
}

/// How large things are drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    /// The scene: the picture's size, or below it (Render Scale), and brought up to it by the game or an upscaler.
    pub render: (u32, u32),
    /// The picture that is shown, menus and HUD included.
    pub output: (u32, u32),
    /// Points a side of the sun's shadow maps.
    pub shadows: u32,
}
/// Those in force: the game is told at its start (`title_patches`) and at each change (`native::targets`).
static SIZES: parking_lot::RwLock<Option<Sizes>> = parking_lot::RwLock::new(None);
/// The player holds the window's edge or its title.
static DRAGGED: AtomicBool = AtomicBool::new(false);
/// They may have changed: looked at when the next frame begins.
static SIZES_ASKED: AtomicBool = AtomicBool::new(false);
/// What a test asks for in place of the settings (`native size`).
pub static SIZES_TOLD: Mutex<Option<Sizes>> = Mutex::new(None);

pub fn sizes() -> Sizes {
    if let Some(s) = *SIZES.read() {
        return s;
    }
    let s = wanted_sizes();
    *SIZES.write().get_or_insert(s)
}
pub fn render_size() -> (u32, u32) {
    sizes().render
}
pub fn output_size() -> (u32, u32) {
    sizes().output
}
/// Whether the scene is drawn smaller than the picture.
pub fn upscaling() -> bool {
    let s = sizes();
    s.render.0 < s.output.0
}
/// A setting they come from, the window or the screen has changed.
pub fn sizes_changed() {
    SIZES_ASKED.store(true, Ordering::SeqCst);
}
/// Other sizes than those in force, where something changed.
pub fn other_sizes() -> Option<Sizes> {
    if !SIZES_ASKED.swap(false, Ordering::SeqCst) {
        return None;
    }
    let s = SIZES_TOLD.lock().unwrap_or_else(wanted_sizes);
    (s != sizes()).then_some(s)
}
pub fn set_sizes(s: Sizes) {
    *SIZES.write() = Some(s);
}

/// The sizes by the settings as they are now. The picture's: the setting `render_resolution`, or the display's -- the exclusive mode, the monitor (borderless) or the window's client
/// area (windowed) -- in the shape of `aspect_ratio` (the display's own by default). The scene's: by the upscaler's quality, or without one by the render scale. For test runs `SOTC_RENDER_SIZE`,
/// `SOTC_DISPLAY_SCALE`, `SOTC_RENDER_SCALE` and `SOTC_SHADOW_MAPS` stand for what the file says, until the menu changes it.
fn wanted_sizes() -> Sizes {
    use sotc_config::settings::{Upscaling, render_scale_max, render_size_ok, render_size_shaped, scaled_render_size};
    let (s, file) = (crate::config::now(), crate::config::settings());
    let number = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<f32>().ok());
    let told = std::env::var("SOTC_RENDER_SIZE").ok().and_then(|v| v.split_once('x').and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?)))).filter(|&r| render_size_ok(r));
    let told = told.filter(|_| s.render_resolution == file.render_resolution);
    let as_filed = (s.upscaling, s.upscaling_quality, s.render_scale) == (file.upscaling, file.upscaling_quality, file.render_scale);
    let scale = number("SOTC_DISPLAY_SCALE").filter(|_| as_filed).map(|v| v as u32);
    // (An upscaler has its own quality in the place of the render scale.)
    let percent = if s.upscaling == Upscaling::Off { s.render_scale } else { 100 };
    // (Drawn larger than it is shown, as far as the accepted sizes go.)
    let larger = |h: u32| scale.unwrap_or(percent).min(render_scale_max(h)).max(100);
    let output = match told.or(s.render_resolution.filter(|_| scale.is_none())) {
        Some((w, h)) if larger(h) > 100 => render_size_shaped(w * larger(h) / 100, h * larger(h) / 100, None),
        Some(z) => z,
        None => (|| {
            let Some(m) = (unsafe { find_monitor(&s.monitor) }) else { return (1920, 1080) };
            let full = ((m.rect.right - m.rect.left).max(0) as u32, (m.rect.bottom - m.rect.top).max(0) as u32);
            let (w, h) = match s.display_mode {
                _ if WINDOW.get().is_some() => (CLIENT_W.load(Ordering::Relaxed), CLIENT_H.load(Ordering::Relaxed)),
                DisplayMode::Fullscreen => exclusive_size(&s).unwrap_or(full),
                DisplayMode::Borderless => full,
                DisplayMode::Windowed => {
                    let (w, h) = windowed_client(&m);
                    (w as u32, h as u32)
                }
            };
            render_size_shaped(w * larger(h) / 100, h * larger(h) / 100, s.aspect.ratio())
        })(),
    };
    let own = if s.upscaling == Upscaling::Off { percent.min(100) as f32 / 100.0 } else { s.upscaling_quality.scale() };
    let k = number("SOTC_RENDER_SCALE").filter(|k| (0.25..=1.0).contains(k) && as_filed).unwrap_or(own);
    let shadows = number("SOTC_SHADOW_MAPS").filter(|_| s.shadow_maps == file.shadow_maps).map_or(s.shadow_maps, |v| v as u32);
    Sizes { render: if k < 0.999 { scaled_render_size(output, k) } else { output }, output, shadows }
}

/// The screen's mode in exclusive fullscreen (None: the desktop's): the one the file names, else the picture's size where the screen has such a mode.
fn exclusive_size(s: &crate::config::Settings) -> Option<(u32, u32)> {
    s.resolution.or_else(|| {
        let want = s.render_resolution?;
        // SAFETY: plain questions, into a record of ours.
        unsafe {
            let m = find_monitor(&s.monitor)?;
            let mut dm: DEVMODEW = std::mem::zeroed();
            dm.dmSize = std::mem::size_of::<DEVMODEW>() as u16;
            let mut i = 0;
            while EnumDisplaySettingsW(m.device.as_ptr(), i, &mut dm) != 0 {
                if (dm.dmPelsWidth, dm.dmPelsHeight) == want {
                    return Some(want);
                }
                i += 1;
            }
            None
        }
    })
}

/// Switches the monitor to the exclusive mode (only what differs from its
/// current mode); false if Windows refused.
unsafe fn switch_display(m: &Monitor, mode: (u32, u32, u32)) -> bool {
    let mut dm: DEVMODEW = unsafe { std::mem::zeroed() };
    dm.dmSize = std::mem::size_of::<DEVMODEW>() as u16;
    if unsafe { EnumDisplaySettingsW(m.device.as_ptr(), ENUM_CURRENT_SETTINGS, &mut dm) } == 0 {
        return false;
    }
    let (w, h, hz) = mode;
    let want_w = if w > 0 { w } else { dm.dmPelsWidth };
    let want_h = if h > 0 { h } else { dm.dmPelsHeight };
    let want_hz = if hz > 0 { hz } else { dm.dmDisplayFrequency };
    if (want_w, want_h, want_hz) == (dm.dmPelsWidth, dm.dmPelsHeight, dm.dmDisplayFrequency) {
        return true;
    }
    dm.dmPelsWidth = want_w;
    dm.dmPelsHeight = want_h;
    dm.dmDisplayFrequency = want_hz;
    dm.dmFields = DM_PELSWIDTH | DM_PELSHEIGHT | DM_DISPLAYFREQUENCY;
    let r = unsafe { ChangeDisplaySettingsExW(m.device.as_ptr(), &dm, std::ptr::null_mut(), CDS_FULLSCREEN, std::ptr::null()) };
    if r == DISP_CHANGE_SUCCESSFUL {
        crate::info!("display: {} switched to {want_w}x{want_h} @ {want_hz} Hz", String::from_utf16_lossy(&m.device[..m.device.len() - 1]));
        *SWITCHED.lock() = Some(m.device.clone());
        true
    } else {
        crate::warn!("display: switching to {want_w}x{want_h} @ {want_hz} Hz failed ({r}); staying at the desktop mode");
        false
    }
}

/// Returns a monitor switched for exclusive fullscreen to its desktop mode
/// (any thread; also at exit and after a crash). True if one was switched.
pub fn restore_display() -> bool {
    let dev = SWITCHED.lock().take();
    let Some(dev) = dev else { return false };
    unsafe { ChangeDisplaySettingsExW(dev.as_ptr(), std::ptr::null(), std::ptr::null_mut(), 0, std::ptr::null()) };
    crate::info!("display: desktop mode restored");
    true
}

/// Puts the window into `mode` (ui thread). (No lock is held across calls
/// that send messages: the window procedure takes the same locks.)
unsafe fn apply_mode(hwnd: HWND, mode: DisplayMode) {
    // (A test run never covers the screen or changes its mode; borderless it lies behind every other window, where it is asked for: `SOTC_BEHIND=borderless`.)
    let behind = crate::testrun::behind();
    let mode = match mode {
        DisplayMode::Borderless if behind && std::env::var("SOTC_BEHIND").is_ok_and(|v| v == "borderless") => mode,
        _ if behind => DisplayMode::Windowed,
        _ => mode,
    };
    let (was, exclusive) = {
        let d = DISPLAY.lock();
        (d.mode, d.exclusive)
    };
    unsafe {
        if was == DisplayMode::Windowed && mode != DisplayMode::Windowed {
            let mut r = RECT { left: 0, top: 0, right: 0, bottom: 0 };
            GetWindowRect(hwnd, &mut r);
            DISPLAY.lock().windowed = Some(r);
        }
        if was == DisplayMode::Fullscreen && mode != DisplayMode::Fullscreen {
            restore_display();
        }
        let windowed = {
            let mut d = DISPLAY.lock();
            d.mode = mode;
            d.windowed
        };
        match mode {
            DisplayMode::Windowed => {
                SetWindowLongPtrW(hwnd, GWL_STYLE, (WINDOWED_STYLE | WS_VISIBLE) as isize);
                let r = match windowed {
                    Some(r) => r,
                    None => {
                        let m = window_monitor(hwnd).unwrap_or_else(|| find_monitor("primary").expect("a monitor"));
                        let (cw, ch) = windowed_client(&m);
                        let (fw, fh) = frame_for_client(hwnd, cw, ch);
                        let x = m.work.left + ((m.work.right - m.work.left) - fw).max(0) / 2;
                        let y = m.work.top + ((m.work.bottom - m.work.top) - fh).max(0) / 2;
                        RECT { left: x, top: y, right: x + fw, bottom: y + fh }
                    }
                };
                SetWindowPos(hwnd, HWND_NOTOPMOST, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_FRAMECHANGED | SWP_SHOWWINDOW | if crate::testrun::behind() { SWP_NOACTIVATE } else { 0 });
            }
            DisplayMode::Borderless | DisplayMode::Fullscreen => {
                let Some(mut m) = window_monitor(hwnd) else { return };
                if mode == DisplayMode::Fullscreen && switch_display(&m, exclusive) {
                    // (The monitor's area changes with its mode.)
                    m = monitor_info(m.handle).unwrap_or(m);
                }
                SetWindowLongPtrW(hwnd, GWL_STYLE, (FULL_STYLE | WS_VISIBLE) as isize);
                let r = m.rect;
                let (over, still) = if behind { (HWND_BOTTOM, SWP_NOACTIVATE) } else { (HWND_TOP, 0) };
                SetWindowPos(hwnd, over, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_FRAMECHANGED | SWP_SHOWWINDOW | still);
            }
        }
    }
    crate::info!("display: {mode:?}");
    resized("another display mode");
}

fn mode_name(m: DisplayMode) -> &'static str {
    match m {
        DisplayMode::Windowed => "windowed",
        DisplayMode::Borderless => "borderless",
        DisplayMode::Fullscreen => "fullscreen",
    }
}

/// Alt+Enter / F11: windowed <-> the full-screen mode.
unsafe fn toggle_full(hwnd: HWND) {
    let (cur, full) = {
        let d = DISPLAY.lock();
        (d.mode, d.full)
    };
    let next = if cur == DisplayMode::Windowed { full } else { DisplayMode::Windowed };
    unsafe { apply_mode(hwnd, next) };
    crate::config::persist("display_mode", mode_name(next));
}

/// Keeps a full-screen window covering its monitor (after display changes).
unsafe fn refit(hwnd: HWND) {
    let mode = DISPLAY.lock().mode;
    if mode == DisplayMode::Windowed {
        return;
    }
    unsafe {
        if let Some(m) = window_monitor(hwnd) {
            let r = m.rect;
            SetWindowPos(hwnd, HWND_TOP, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE);
        }
    }
    resized("fitted to its monitor");
}

/// Records the windowed client size in settings.txt (after a resize by the user).
unsafe fn remember_size(hwnd: HWND) {
    if DISPLAY.lock().mode != DisplayMode::Windowed {
        return;
    }
    let mut r = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    unsafe { GetClientRect(hwnd, &mut r) };
    let (w, h) = (r.right - r.left, r.bottom - r.top);
    if w >= 320 && h >= 180 {
        crate::config::persist("window_width", &w.to_string());
        crate::config::persist("window_height", &h.to_string());
    }
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    if crate::testrun::behind() {
        match msg {
            WM_MOUSEACTIVATE => return MA_NOACTIVATEANDEAT as LRESULT,
            WM_KEYDOWN | WM_SYSKEYDOWN | WM_KEYUP | WM_SYSKEYUP | WM_CHAR | WM_SYSCHAR | WM_INPUT | WM_MOUSEFIRST..=WM_MOUSELAST | WM_ACTIVATE | WM_ACTIVATEAPP => return 0,
            WM_WINDOWPOSCHANGING => {
                // Whatever moves it in the stack puts it last again.
                let p = unsafe { &mut *(lp as *mut WINDOWPOS) };
                p.hwndInsertAfter = HWND_BOTTOM;
                p.flags = (p.flags & !SWP_NOZORDER) | SWP_NOACTIVATE;
            }
            _ => {}
        }
    }
    match msg {
        WM_CLOSE => {
            CLOSED.store(true, Ordering::SeqCst);
            0
        }
        WM_SIZE => {
            let w = (lp & 0xFFFF) as u32;
            let h = ((lp >> 16) & 0xFFFF) as u32;
            if w > 0 && h > 0 {
                CLIENT_W.store(w, Ordering::Relaxed);
                CLIENT_H.store(h, Ordering::Relaxed);
                resized("its size changed");
                // (While its edge is dragged the picture is only scaled: the game draws for the new size when it is let go.)
                if !DRAGGED.load(Ordering::Relaxed) {
                    sizes_changed();
                }
            }
            if CAPTURED.load(Ordering::Relaxed) {
                unsafe { clip(hwnd) };
            }
            0
        }
        WM_ENTERSIZEMOVE => {
            DRAGGED.store(true, Ordering::Relaxed);
            0
        }
        WM_MOVE => {
            // (Another monitor may be set to HDR where this one isn't: the window's images are made anew.)
            static ON: AtomicI64 = AtomicI64::new(0);
            let m = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) } as i64;
            let was = ON.swap(m, Ordering::Relaxed);
            if was != 0 && was != m {
                resized("another monitor");
            }
            if CAPTURED.load(Ordering::Relaxed) {
                unsafe { clip(hwnd) };
            }
            0
        }
        WM_EXITSIZEMOVE => {
            DRAGGED.store(false, Ordering::Relaxed);
            sizes_changed();
            unsafe { remember_size(hwnd) };
            0
        }
        WM_GETMINMAXINFO => {
            let mi = unsafe { &mut *(lp as *mut MINMAXINFO) };
            mi.ptMinTrackSize = POINT { x: 320, y: 200 };
            0
        }
        WM_DPICHANGED => {
            // Windows' suggestion keeps the window's size on the new scale.
            if DISPLAY.lock().mode == DisplayMode::Windowed {
                let r = unsafe { &*(lp as *const RECT) };
                unsafe { SetWindowPos(hwnd, std::ptr::null_mut(), r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE) };
            } else {
                unsafe { refit(hwnd) };
            }
            0
        }
        WM_DISPLAYCHANGE => {
            // (Logged: a mode change nobody asked for -- a driver taking a
            // borderless window for exclusive fullscreen -- shows here.)
            crate::info!("display: the monitor's mode changed to {}x{} ({} bits per pixel) in {:?} mode", lp & 0xFFFF, (lp >> 16) & 0xFFFF, wp, DISPLAY.lock().mode);
            unsafe { refit(hwnd) };
            // (Windows' HDR switched on or off comes this way as well.)
            look_at_white();
            resized("the monitor's mode changed");
            unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
        }
        WM_ACTIVATEAPP => {
            // Exclusive fullscreen: the desktop mode while switched away.
            let active = wp != 0;
            // (While the game is the active app the display and the PC stay
            // awake: a pad's input does not count as the user's for
            // Windows' idle timers -- another port issue #19's class.)
            ACTIVE.store(active, Ordering::Relaxed);
            if active {
                look_at_white();
                *CAME.lock() = Some(std::time::Instant::now());
            }
            unsafe {
                use windows_sys::Win32::System::Power::{ES_CONTINUOUS, ES_DISPLAY_REQUIRED, ES_SYSTEM_REQUIRED, SetThreadExecutionState};
                SetThreadExecutionState(if active { ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED } else { ES_CONTINUOUS });
            }
            if DISPLAY.lock().mode == DisplayMode::Fullscreen {
                if active {
                    unsafe {
                        ShowWindow(hwnd, SW_RESTORE);
                        apply_mode(hwnd, DisplayMode::Fullscreen);
                    }
                } else if restore_display() {
                    unsafe { ShowWindow(hwnd, SW_MINIMIZE) };
                }
            }
            unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
        }
        WM_INPUT => unsafe {
            raw_input(lp);
            DefWindowProcW(hwnd, msg, wp, lp)
        },
        WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN if POINTER_MODE.load(Ordering::Relaxed) => {
            KBM_ACTIVITY.store(true, Ordering::Relaxed);
            // (Menus with the pointer: a click is the menu's.)
            match msg {
                WM_LBUTTONDOWN => {
                    POINTER_LEFT.fetch_add(1, Ordering::Relaxed);
                    let at = pointer_at();
                    *HELD.lock() = at.map(|a| (a, None));
                    GRABBED.store(true, Ordering::Relaxed);
                    unsafe { SetCapture(hwnd) };
                }
                WM_RBUTTONDOWN => _ = POINTER_RIGHT.fetch_add(1, Ordering::Relaxed),
                _ => {}
            }
            0
        }
        WM_LBUTTONUP if GRABBED.swap(false, Ordering::Relaxed) => {
            let_go();
            unsafe { ReleaseCapture() };
            0
        }
        WM_CAPTURECHANGED => {
            GRABBED.store(false, Ordering::Relaxed);
            let_go();
            0
        }
        WM_MOUSEWHEEL if POINTER_MODE.load(Ordering::Relaxed) => {
            KBM_ACTIVITY.store(true, Ordering::Relaxed);
            let delta = ((wp >> 16) & 0xFFFF) as u16 as i16;
            WHEEL.fetch_add(delta as i32 / 120, Ordering::Relaxed);
            WHEEL_WAY.fetch_add(delta as i32 / 120, Ordering::Relaxed);
            0
        }
        WM_APP_CALL => {
            let f = unsafe { Box::from_raw(lp as *mut Box<dyn FnOnce(isize) + Send>) };
            f(hwnd as isize);
            0
        }
        WM_APP_POINTER => {
            if wp != 0 {
                FREED.store(false, Ordering::Relaxed);
            }
            unsafe { settle(hwnd) };
            0
        }
        WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN => {
            // (Where the player let it go, or came back by this click: it is not a game input.)
            FREED.store(false, Ordering::Relaxed);
            LATER.store(false, Ordering::Relaxed);
            unsafe { settle(hwnd) };
            0
        }
        WM_MOUSEMOVE if LATER.load(Ordering::Relaxed) => {
            // (No button down: MK_LBUTTON and the others.)
            if wp & 0x73 == 0 {
                LATER.store(false, Ordering::Relaxed);
                unsafe { settle(hwnd) };
            }
            0
        }
        WM_KEYDOWN | WM_SYSKEYDOWN => {
            let vk = (wp & 0xFF) as u32;
            let alt = (lp >> 29) & 1 != 0;
            let repeat = (lp >> 30) & 1 != 0;
            if vk == RELEASE_KEY.load(Ordering::Relaxed) && CAPTURED.load(Ordering::Relaxed) {
                FREED.store(true, Ordering::Relaxed);
                unsafe { settle(hwnd) };
                return 0;
            }
            // Alt+Enter and F11 switch the display mode (not game input).
            if (vk == VK_RETURN && alt) || vk == VK_F11 {
                if !repeat {
                    unsafe { toggle_full(hwnd) };
                }
                return 0;
            }
            if !repeat && crate::pcmenu::capture_input(sotc_config::bindings::Input::Key(specific_vk(wp, lp) as u8)) {
                return 0;
            }
            if !repeat && POINTER_MODE.load(Ordering::Relaxed) {
                // (What moved a menu's selection, in the log.)
                crate::info!("input: key {vk:#04x} in a menu");
            }
            set_key(wp, lp, true);
            // Alt+F4 still closes the window.
            if msg == WM_SYSKEYDOWN && vk == VK_F4 {
                return unsafe { DefWindowProcW(hwnd, msg, wp, lp) };
            }
            0
        }
        WM_KEYUP | WM_SYSKEYUP => {
            set_key(wp, lp, false);
            0
        }
        // (No menu beep for Alt+key combinations.)
        WM_SYSCHAR => 0,
        WM_APP_DISPLAY => {
            match wp {
                0 => unsafe { toggle_full(hwnd) },
                1 => unsafe { apply_mode(hwnd, DisplayMode::Windowed) },
                2 => unsafe { apply_mode(hwnd, DisplayMode::Borderless) },
                _ => unsafe { apply_mode(hwnd, DisplayMode::Fullscreen) },
            }
            0
        }
        WM_ACTIVATE => {
            // (The window's own answer first: it takes the keyboard. 2: by a click.)
            let r = unsafe { DefWindowProcW(hwnd, msg, wp, lp) };
            unsafe { turned(hwnd, wp & 0xFFFF != 0, wp & 0xFFFF == 2) };
            r
        }
        WM_SETFOCUS => {
            unsafe { settle(hwnd) };
            0
        }
        // (The screen saver and the monitor's power-off ask the active
        // window first: refused while the game is in front -- the execution
        // state above does not stop a screen saver.)
        WM_SYSCOMMAND if ACTIVE.load(Ordering::Relaxed) && matches!((wp & 0xFFF0) as u32, SC_SCREENSAVE | SC_MONITORPOWER) => 0,
        WM_KILLFOCUS => {
            *HELD.lock() = None;
            if GRABBED.swap(false, Ordering::Relaxed) {
                unsafe { ReleaseCapture() };
            }
            unsafe { turned(hwnd, false, false) };
            0
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wp, lp) },
    }
}

/// Creates the window on a dedicated thread (in the display mode of the
/// settings) and waits until it exists.
pub fn create(title: &str) -> Result<&'static Window, String> {
    if let Some(w) = WINDOW.get() {
        return Ok(w);
    }
    let (tx, rx) = std::sync::mpsc::channel::<Result<(isize, isize), String>>();
    let title = title.to_string();
    std::thread::Builder::new()
        .name("ui".into())
        .spawn(move || unsafe {
            crate::log::set_thread_name("ui");
            // (Raw mouse input goes from here into the game camera: handled
            // at once even while the GPU threads, above normal, keep cores
            // busy. The thread waits for messages otherwise.)
            {
                use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
            }
            let s = crate::config::settings();
            {
                let mut d = DISPLAY.lock();
                d.full = if s.display_mode == DisplayMode::Fullscreen { DisplayMode::Fullscreen } else { DisplayMode::Borderless };
                // (The screen takes the picture's own size, where it has it, unless the file names another.)
                let mode = exclusive_size(s);
                d.exclusive = (mode.map_or(0, |r| r.0), mode.map_or(0, |r| r.1), s.refresh_rate);
            }
            let hinst = GetModuleHandleW(std::ptr::null());
            let class = wide("sotc_window");
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(wndproc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                // (Resource 1, when the executable has an icon.)
                hIcon: LoadIconW(hinst, 1 as _),
                hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
                hbrBackground: GetStockObject(BLACK_BRUSH) as HBRUSH,
                lpszMenuName: std::ptr::null(),
                lpszClassName: class.as_ptr(),
                hIconSm: std::ptr::null_mut(),
            };
            RegisterClassExW(&wc);
            let Some(m) = find_monitor(&s.monitor) else {
                let _ = tx.send(Err("no monitor found".into()));
                return;
            };
            let (cw, ch) = windowed_client(&m);
            let t = wide(&title);
            // Created hidden at the monitor's work area, sized for its DPI below.
            let behind = crate::testrun::behind();
            let hwnd = CreateWindowExW(
                if behind { WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW } else { 0 },
                class.as_ptr(),
                t.as_ptr(),
                WINDOWED_STYLE,
                m.work.left,
                m.work.top,
                cw,
                ch,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hinst,
                std::ptr::null(),
            );
            if hwnd.is_null() {
                let _ = tx.send(Err("CreateWindowExW failed".into()));
                return;
            }
            // Raw mouse input (generic desktop page, mouse usage) for this window.
            let dev = RAWINPUTDEVICE { usUsagePage: 1, usUsage: 2, dwFlags: 0, hwndTarget: hwnd };
            if !behind && RegisterRawInputDevices(&dev, 1, std::mem::size_of::<RAWINPUTDEVICE>() as u32) == 0 {
                crate::warn!("raw mouse input unavailable: mouse look disabled");
            }
            let (fw, fh) = frame_for_client(hwnd, cw, ch);
            let x = m.work.left + ((m.work.right - m.work.left) - fw).max(0) / 2;
            let y = m.work.top + ((m.work.bottom - m.work.top) - fh).max(0) / 2;
            SetWindowPos(hwnd, std::ptr::null_mut(), x, y, fw, fh, SWP_NOZORDER | SWP_NOACTIVATE);
            DISPLAY.lock().windowed = Some(RECT { left: x, top: y, right: x + fw, bottom: y + fh });
            crate::info!(
                "display: monitor {} ({}x{}, DPI {}), windowed client {cw}x{ch}",
                String::from_utf16_lossy(&m.device[..m.device.len() - 1]),
                m.rect.right - m.rect.left,
                m.rect.bottom - m.rect.top,
                GetDpiForWindow(hwnd)
            );
            apply_mode(hwnd, s.display_mode);
            let mut r = RECT { left: 0, top: 0, right: 0, bottom: 0 };
            GetClientRect(hwnd, &mut r);
            CLIENT_W.store((r.right - r.left).max(1) as u32, Ordering::Relaxed);
            CLIENT_H.store((r.bottom - r.top).max(1) as u32, Ordering::Relaxed);
            if behind {
                ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                SetWindowPos(hwnd, HWND_BOTTOM, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
                crate::info!("window: a test run, kept behind the others; no keyboard, mouse or controller is read");
            } else {
                ShowWindow(hwnd, SW_SHOW);
                SetForegroundWindow(hwnd);
            }
            let _ = tx.send(Ok((hwnd as isize, hinst as isize)));
            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        })
        .map_err(|e| format!("ui thread: {e}"))?;
    let (hwnd, hinstance) = rx.recv().map_err(|e| format!("ui thread died: {e}"))??;
    WINDOW.set(Window { hwnd, hinstance }).ok();
    Ok(WINDOW.get().unwrap())
}
