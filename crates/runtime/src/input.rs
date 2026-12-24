//! Host input aggregation for the DualShock 4 pad: controllers of every make
//! (`crate::controllers`), the output window's keyboard and mouse (bindings of
//! both in the user folder's `input.txt`, sotc_config::bindings, written with
//! the defaults on first use), and a scripted timeline for reproducible runs.
//!
//! Default keyboard layout (window focused; sotc_config::bindings::DEFAULTS;
//! the game's Modern controls): W/A/S/D move (Left Ctrl: walk) · Space or
//!   Enter jump / confirm (Cross) · left button or F attack (Square) · Left
//!   Shift or Mouse4 grab (R2) · right button or Q aim, the sword's light
//!   (R1) · E horse (Triangle) · C or Backspace roll / back (Circle) · R or
//!   the middle button camera focus (L1) · V or Mouse5 view colossus (L2) ·
//!   X R3 · B L3 · arrow keys or 1/P/2/3 d-pad (unequip, photo mode, ranged
//!   weapon, sword) · I/J/K/L camera · Escape pause / back · Tab Options · M
//!   world map (touchpad).
//! Escape (`pause_back`) is Options while playing and Circle - back - in
//! menus (`title_patches::in_menu`: the title's UI manager has menus open --
//! the main menu, the pause menu and their pages; cutscenes count as
//! playing, so Escape opens their pause menu); the choice is made when the key goes down. In menus the
//! mouse buttons select (left: Cross) and go back (right: Circle) and the
//! wheel moves the selection (d-pad), instead of their bindings
//! (`menu_mouse`); a button keeps its meaning until released.
//! Mouse: a click into the window captures it (raw counts, no pointer
//! acceleration); F1 or leaving the window releases it. Mouse look turns the
//! game camera by the raw counts (`title_patches` camera hook: no dead zone,
//! response curve or smoothing; sensitivity per axis). It is never turned
//! into right-stick input: while that camera is not updating (menus, other
//! camera modes) the motion is dropped (logged while playing); only without
//! the camera hook does it drive the right stick.
//!
//! Scripted input (`SOTC_INPUT`): `flip:buttons[:hold]` entries separated by
//! `;`, e.g. `SOTC_INPUT=700:cross;760:down:3;800:cross`. `buttons` joins names
//! with `+` (cross, circle, square, triangle, up, down, left, right, l1, r1,
//! l2, r2, l3, r3, options, touchpad, ls_up/down/left/right,
//! rs_up/down/left/right). Each press lasts `hold` GPU flips (default 6).

use std::sync::OnceLock;
pub use sotc_config::bindings::{
    BTN_CIRCLE, BTN_CROSS, BTN_DOWN, BTN_L1, BTN_L2, BTN_L3, BTN_LEFT, BTN_OPTIONS, BTN_R1, BTN_R2, BTN_R3, BTN_RIGHT, BTN_SQUARE, BTN_TOUCHPAD, BTN_TRIANGLE, BTN_UP,
};
use sotc_config::bindings::{Bindings, Control, Input, PadInput, Stick};

/// Pad state in DS4 terms (sticks 0..255, centre 0x80; y grows downwards).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PadState {
    pub buttons: u32,
    pub lx: u8,
    pub ly: u8,
    pub rx: u8,
    pub ry: u8,
    pub l2: u8,
    pub r2: u8,
    /// Up to two fingers on the touchpad (`TOUCH`).
    pub touch: [Option<(u16, u16)>; 2],
    /// Acceleration in g with gravity, about the axes to the right, up and
    /// towards the player; turning in rad/s.
    pub motion: ([f32; 3], [f32; 3]),
}
/// The DualShock 4's touchpad, in its own points.
pub const TOUCH: (u16, u16) = (1920, 943);

impl Default for PadState {
    fn default() -> Self {
        PadState { buttons: 0, lx: 0x80, ly: 0x80, rx: 0x80, ry: 0x80, l2: 0, r2: 0, touch: [None; 2], motion: ([0.0, 1.0, 0.0], [0.0; 3]) }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Step {
    flip: u64,
    hold: u64,
    buttons: u32,
    sticks: Vec<Stick>,
}

fn parse_name(n: &str) -> Option<Result<u32, Stick>> {
    Some(match n {
        "cross" | "x" => Ok(BTN_CROSS),
        "circle" | "o" => Ok(BTN_CIRCLE),
        "square" => Ok(BTN_SQUARE),
        "triangle" => Ok(BTN_TRIANGLE),
        "up" => Ok(BTN_UP),
        "down" => Ok(BTN_DOWN),
        "left" => Ok(BTN_LEFT),
        "right" => Ok(BTN_RIGHT),
        "l1" => Ok(BTN_L1),
        "r1" => Ok(BTN_R1),
        "l2" => Ok(BTN_L2),
        "r2" => Ok(BTN_R2),
        "l3" => Ok(BTN_L3),
        "r3" => Ok(BTN_R3),
        "options" | "start" => Ok(BTN_OPTIONS),
        "touchpad" => Ok(BTN_TOUCHPAD),
        "ls_up" => Err(Stick::LUp),
        "ls_down" => Err(Stick::LDown),
        "ls_left" => Err(Stick::LLeft),
        "ls_right" => Err(Stick::LRight),
        "rs_up" => Err(Stick::RUp),
        "rs_down" => Err(Stick::RDown),
        "rs_left" => Err(Stick::RLeft),
        "rs_right" => Err(Stick::RRight),
        _ => return None,
    })
}

fn parse_script(s: &str) -> Result<Vec<Step>, String> {
    let mut steps = Vec::new();
    for entry in s.split(';').map(str::trim).filter(|e| !e.is_empty()) {
        let parts: Vec<&str> = entry.split(':').collect();
        if parts.len() < 2 || parts.len() > 3 {
            return Err(format!("bad entry '{entry}' (want flip:buttons[:hold])"));
        }
        let flip = parts[0].trim().parse::<u64>().map_err(|_| format!("bad flip in '{entry}'"))?;
        let hold = match parts.get(2) {
            Some(h) => h.trim().parse::<u64>().map_err(|_| format!("bad hold in '{entry}'"))?.max(1),
            None => 6,
        };
        let mut step = Step { flip, hold, buttons: 0, sticks: Vec::new() };
        for name in parts[1].split('+').map(|n| n.trim().to_ascii_lowercase()) {
            match parse_name(&name) {
                Some(Ok(b)) => step.buttons |= b,
                Some(Err(st)) => step.sticks.push(st),
                None => return Err(format!("unknown button '{name}' in '{entry}'")),
            }
        }
        steps.push(step);
    }
    Ok(steps)
}

fn script() -> &'static [Step] {
    static SCRIPT: OnceLock<Vec<Step>> = OnceLock::new();
    SCRIPT.get_or_init(|| match std::env::var("SOTC_INPUT") {
        Ok(s) => match parse_script(&s) {
            Ok(v) => {
                crate::info!("input script: {} steps", v.len());
                v
            }
            Err(e) => {
                crate::error!("SOTC_INPUT ignored: {e}");
                Vec::new()
            }
        },
        Err(_) => Vec::new(),
    })
}

fn apply_stick(st: &mut PadState, s: Stick) {
    match s {
        Stick::LUp => st.ly = 0,
        Stick::LDown => st.ly = 255,
        Stick::LLeft => st.lx = 0,
        Stick::LRight => st.lx = 255,
        Stick::RUp => st.ry = 0,
        Stick::RDown => st.ry = 255,
        Stick::RLeft => st.rx = 0,
        Stick::RRight => st.rx = 255,
    }
}

/// Presses scheduled at run time (control channel), relative to the flip at
/// which they were requested.
static LIVE: parking_lot::Mutex<Vec<Step>> = parking_lot::Mutex::new(Vec::new());

/// Presses held for a stretch of real time (process milliseconds) instead of
/// a number of flips: the same input at any frame rate.
static LIVE_MS: parking_lot::Mutex<Vec<(f64, f64, Step)>> = parking_lot::Mutex::new(Vec::new());

/// Schedules a press of `names` (joined with '+') held for `ms` milliseconds
/// of real time from now.
pub fn press_ms(names: &str, ms: u64) -> Result<(), String> {
    let mut steps = parse_script(&format!("0:{names}:1"))?;
    let now = crate::log::elapsed_ms();
    let mut live = LIVE_MS.lock();
    live.retain(|s| s.1 > now);
    for s in steps.drain(..) {
        live.push((now, now + ms as f64, s));
    }
    Ok(())
}

/// Schedules a press of `names` (joined with '+') for `hold` flips starting
/// at the next flip.
pub fn press_now(names: &str, hold: u64) -> Result<(), String> {
    let flip = crate::picture::FRAMES.load(std::sync::atomic::Ordering::Relaxed) + 1;
    let mut steps = parse_script(&format!("{flip}:{names}:{}", hold.max(1)))?;
    let mut live = LIVE.lock();
    live.retain(|s| s.flip + s.hold > flip);
    live.append(&mut steps);
    Ok(())
}

/// Ends the scheduled presses of `names` (joined with '+'; buttons and stick
/// directions) now: long holds such as a grip can be let go mid-session.
/// Returns how many scheduled presses lost something.
pub fn release(names: &str) -> Result<usize, String> {
    let gone = parse_script(&format!("0:{names}:1"))?.remove(0);
    let strip = |s: &mut Step| {
        let before = (s.buttons, s.sticks.len());
        s.buttons &= !gone.buttons;
        s.sticks.retain(|st| !gone.sticks.contains(st));
        before != (s.buttons, s.sticks.len())
    };
    let mut n = 0;
    let mut live = LIVE.lock();
    for s in live.iter_mut() {
        n += strip(s) as usize;
    }
    live.retain(|s| s.buttons != 0 || !s.sticks.is_empty());
    let mut live_ms = LIVE_MS.lock();
    for (_, _, s) in live_ms.iter_mut() {
        n += strip(s) as usize;
    }
    live_ms.retain(|(_, _, s)| s.buttons != 0 || !s.sticks.is_empty());
    Ok(n)
}

/// Schedules `count` presses of the buttons in `names` (comma-separated, in
/// turn), one every `every` flips from the next flip, each held `hold` flips:
/// the title's "spells" (the opening's, the glyph screen after a game over)
/// end after many alternating face-button presses.
pub fn mash(names: &str, count: u64, every: u64, hold: u64) -> Result<(), String> {
    let list: Vec<&str> = names.split(',').filter(|n| !n.is_empty()).collect();
    if list.is_empty() || count == 0 {
        return Err("mash: expected <buttons,...> <count> [every flips] [hold flips]".into());
    }
    let flip = crate::picture::FRAMES.load(std::sync::atomic::Ordering::Relaxed) + 1;
    let (every, hold) = (every.max(1), hold.max(1).min(every.max(1)));
    let mut steps = Vec::new();
    for k in 0..count.min(10_000) {
        steps.append(&mut parse_script(&format!("{}:{}:{hold}", flip + k * every, list[k as usize % list.len()]))?);
    }
    let mut live = LIVE.lock();
    live.retain(|s| s.flip + s.hold > flip);
    live.append(&mut steps);
    Ok(())
}

fn scripted(st: &mut PadState, flip: u64) {
    for step in LIVE.lock().iter() {
        if flip >= step.flip && flip < step.flip + step.hold {
            st.buttons |= step.buttons;
            for &s in &step.sticks {
                apply_stick(st, s);
            }
        }
    }
    let now = crate::log::elapsed_ms();
    for (a, b, step) in LIVE_MS.lock().iter() {
        if now >= *a && now < *b {
            st.buttons |= step.buttons;
            for &s in &step.sticks {
                apply_stick(st, s);
            }
        }
    }
    static LOGGED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    for (i, step) in script().iter().enumerate() {
        if flip >= step.flip && flip < step.flip + step.hold {
            st.buttons |= step.buttons;
            for &s in &step.sticks {
                apply_stick(st, s);
            }
            if LOGGED.fetch_max(i + 1, std::sync::atomic::Ordering::Relaxed) <= i {
                crate::info!("input script: flip {flip} step {i} ({:#x} {:?}) for {} flips", step.buttons, step.sticks, step.hold);
            }
        }
    }
}

/// A stick's two axes (-32768 to 32767 each) as the DS4 has them; `dead`: the
/// share of its way around the middle that counts as let go.
fn stick(x: i16, y: i16, dead: f32) -> (u8, u8) {
    let (x, y) = ((x as f32 / 32767.0).max(-1.0), (y as f32 / 32767.0).max(-1.0));
    let far = (x * x + y * y).sqrt();
    let k = if dead <= 0.0 { 1.0 } else if far <= dead { 0.0 } else { (far - dead) / (1.0 - dead) / far };
    let to = |v: f32| (127.5 + v * k * 127.5).round().clamp(0.0, 255.0) as u8;
    // (The middle is 0x80 on the console.)
    let to = |v: f32| if v * k == 0.0 { 0x80 } else { to(v) };
    (to(x), to(y))
}
/// A trigger as the DS4 has it.
fn trigger(v: i16) -> u8 {
    (v.max(0) as u32 * 255 / 32767) as u8
}

/// Buttons of a controller the game doesn't hear of until they are let go
/// (one just given to a control in the menu), as SDL's bits; the triggers'
/// two above them.
static QUIET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// What is held on a controller as bits: SDL's, and the triggers' two.
fn held(g: &crate::controllers::State) -> u32 {
    g.buttons | ((trigger(g.triggers[0]) > 30) as u32) << 30 | ((trigger(g.triggers[1]) > 30) as u32) << 31
}
fn bit(i: PadInput) -> u32 {
    match i {
        PadInput::LT => 1 << 30,
        PadInput::RT => 1 << 31,
        i => crate::controllers::bit(i),
    }
}

/// The controllers through their bindings; true: they were used since the last
/// read.
fn gamepad(st: &mut PadState, photo: &mut u32) -> bool {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    let Some(g) = crate::controllers::state() else { return false };
    static BEFORE: AtomicU32 = AtomicU32::new(0);
    let mut now = held(&g);
    let fresh = now & !BEFORE.swap(now, Relaxed);
    // (The menu waits for a button for one of the controls.)
    if fresh != 0 {
        if let Some(&(i, ..)) = sotc_config::bindings::PAD_INPUTS.iter().find(|p| fresh & bit(p.0) != 0) {
            if crate::pcmenu::capture_pad(i) {
                QUIET.store(now, Relaxed);
            }
        }
    }
    let quiet = QUIET.load(Relaxed) & now;
    QUIET.store(quiet, Relaxed);
    now &= !quiet;
    let s = settings();
    for (control, inputs) in &s.pad {
        let value = inputs
            .iter()
            .map(|&i| match i {
                _ if now & bit(i) == 0 => 0,
                PadInput::LT => trigger(g.triggers[0]),
                PadInput::RT => trigger(g.triggers[1]),
                _ => 255,
            })
            .max()
            .unwrap_or(0);
        if value == 0 {
            continue;
        }
        match *control {
            Control::Button(BTN_L2) => st.l2 = st.l2.max(value),
            Control::Button(BTN_R2) => st.r2 = st.r2.max(value),
            Control::Button(b) => st.buttons |= b,
            Control::PhotoMode => *photo |= 1,
            Control::FreeCamera => *photo |= 2,
            Control::Screenshot => *photo |= 4,
            _ => {}
        }
    }
    let dead = s.dead_zone as f32 / 100.0;
    (st.lx, st.ly) = stick(g.sticks[0], g.sticks[1], dead);
    (st.rx, st.ry) = stick(g.sticks[2], g.sticks[3], dead);
    st.touch = g.touch.map(|t| t.map(|(x, y)| ((x * (TOUCH.0 - 1) as f32) as u16, (y * (TOUCH.1 - 1) as f32) as u16)));
    if let Some((a, t)) = g.motion {
        st.motion = (a.map(|v| v / 9.80665), t);
    }
    static USED: AtomicU32 = AtomicU32::new(0);
    let used = crate::controllers::used();
    USED.swap(used, Relaxed) != used
}

/// The bindings the PC menu set (`set_bindings`), replacing the loaded ones.
static CHANGED: parking_lot::RwLock<Option<std::sync::Arc<Bindings>>> = parking_lot::RwLock::new(None);

/// The keyboard and mouse bindings in effect.
pub fn bindings() -> std::sync::Arc<Bindings> {
    settings()
}

/// New bindings from the PC menu: in effect at once, saved to input.txt (not
/// in safe mode).
pub fn set_bindings(b: Bindings) {
    crate::window::RELEASE_KEY.store(b.release_key as u32, std::sync::atomic::Ordering::Relaxed);
    if UNREAD.load(std::sync::atomic::Ordering::Relaxed) {
        crate::achievements::notice("Your keys can't be saved this time", "input.txt could not be read at the start");
    } else if !crate::config::safe_mode() && !crate::testrun::keeps_settings() {
        if let Some(p) = crate::config::try_paths() {
            if let Err(e) = b.save(&p.input_file()) {
                crate::warn!("input: saving {}: {e}", p.input_file().display());
            }
        }
    }
    *CHANGED.write() = Some(std::sync::Arc::new(b));
    crate::prompts::update();
}

/// The bindings in effect, as a reference for one call's use.
fn settings() -> std::sync::Arc<Bindings> {
    if let Some(b) = CHANGED.read().as_ref() {
        return b.clone();
    }
    static LOADED: OnceLock<std::sync::Arc<Bindings>> = OnceLock::new();
    LOADED.get_or_init(|| std::sync::Arc::new(loaded().clone())).clone()
}

/// input.txt is there and couldn't be read at the start: the default keys count for this time, and nothing is written over the player's.
static UNREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The keyboard and mouse bindings: input.txt over the defaults (safe mode:
/// the defaults, the file left alone).
fn loaded() -> &'static Bindings {
    static S: OnceLock<Bindings> = OnceLock::new();
    S.get_or_init(|| {
        let s = match crate::config::try_paths() {
            Some(p) if !crate::config::safe_mode() => {
                let path = p.input_file();
                if !sotc_config::files::there(&path) {
                    let _ = std::fs::create_dir_all(&p.user);
                    if let Err(e) = std::fs::write(&path, sotc_config::bindings::DEFAULTS.replace('\n', "\r\n")) {
                        crate::warn!("could not write {}: {e}", path.display());
                    }
                }
                match Bindings::load(&path) {
                    Ok((b, errs)) => {
                        for e in errs {
                            crate::warn!("{e} (that line ignored)");
                        }
                        b
                    }
                    Err(e) => {
                        crate::warn!("{} can't be read now ({e}): the default keys this time, and nothing is written there", path.display());
                        UNREAD.store(true, std::sync::atomic::Ordering::Relaxed);
                        Bindings::default()
                    }
                }
            }
            _ => Bindings::default(),
        };
        if menu_mouse_off() {
            crate::info!("input: the menu pointer off (SOTC_MENU_MOUSE=0)");
        }
        let conflicts = s.conflicts();
        if !conflicts.is_empty() {
            let list: Vec<String> = conflicts.iter().map(|(i, cs)| format!("{} -> {} controls", sotc_config::bindings::input_name(*i), cs.len())).collect();
            crate::info!("input: inputs bound to several controls (all of them act): {}", list.join(", "));
        }
        crate::window::RELEASE_KEY.store(s.release_key as u32, std::sync::atomic::Ordering::Relaxed);
        s
    })
}

/// SOTC_MENU_MOUSE=0, for driven sessions: no menu pointer -- a mouse
/// resting over the window in a Remote Desktop session jittered a few pixels
/// and re-selected "New Game" 54 times while the driver pressed Up towards
/// Continue, run 20261108-181816. tools/drive.ps1 sets it. Applied where the
/// setting is used, not to the bindings: the PC menu shows input.txt's value
/// and saves it unchanged (a sweep's step and back had written the session's
/// "off" into input.txt, run 20261109-134720).
fn menu_mouse_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| std::env::var("SOTC_MENU_MOUSE").is_ok_and(|v| v.trim() == "0"))
}

/// The menu mouse in effect (`menu_mouse_off`).
fn menu_mouse(s: &Bindings) -> bool {
    s.menu_mouse && !menu_mouse_off()
}

/// Whether a click captures the mouse (mouse look, menu mouse or a mouse
/// button bound).
pub fn mouse_capture_enabled() -> bool {
    let s = settings();
    s.mouse_look || menu_mouse(&s) || s.map.iter().any(|(_, ins)| ins.iter().any(|i| !matches!(i, Input::Key(_))))
}

/// Wheel notches turn into presses of this length.
const WHEEL_PRESS_MS: f64 = 120.0;

struct MouseState {
    /// When the previous pad read sampled the mouse (process ms).
    last: f64,
    /// Right-stick deflection given then, reused by reads in quick succession.
    rs: (f32, f32),
    wheel_up_until: f64,
    wheel_down_until: f64,
    /// The wheel presses were made in a menu (d-pad up/down).
    wheel_menu: bool,
    /// Mouse buttons pressed in a menu (bits as `MOUSE_BUTTONS`), held as
    /// menu input until released.
    menu_buttons: u32,
    /// The buttons down at the previous read.
    prev_buttons: u32,
    /// The button `pause_back` gave when it went down (held until released).
    pause_latch: Option<u32>,
}

static MOUSE: parking_lot::Mutex<MouseState> =
    parking_lot::Mutex::new(MouseState { last: 0.0, rs: (0.0, 0.0), wheel_up_until: 0.0, wheel_down_until: 0.0, wheel_menu: false, menu_buttons: 0, prev_buttons: 0, pause_latch: None });

/// Raw counts per second that give a full right-stick deflection at
/// sensitivity 1 (mouse look where the game camera hook does not apply).
const FULL_RATE: f32 = 2500.0;

/// Camera turn per raw count at sensitivity 1 (degrees; 9,000 counts per
/// full turn, e.g. 29 cm at 800 counts per inch).
const DEG_PER_COUNT: f32 = 0.04;

/// Samples the mouse for one pad read: the right-stick deflection the motion
/// since the previous read amounts to, and the wheel presses active now.
fn mouse_sample(s: &Bindings, m: &mut MouseState, in_menu: bool) -> ((f32, f32), bool, bool) {
    use crate::window;
    let now = crate::log::elapsed_ms();
    let captured = window::mouse_live();
    let dt = now - m.last;
    // (Reads within a few milliseconds of each other share one sample.)
    if dt >= 4.0 || !captured {
        let (dx, dy, wheel) = window::take_mouse();
        m.last = now;
        let sx = if s.invert_x { -1.0 } else { 1.0 } * s.sensitivity_x;
        let sy = if s.invert_y { -1.0 } else { 1.0 } * s.sensitivity_y;
        let rad = DEG_PER_COUNT.to_radians();
        m.rs = (0.0, 0.0);
        if !captured || !s.mouse_look {
        } else if !crate::photo::free_camera() && crate::title_patches::add_camera_turn(-(dx as f32) * rad * sx, -(dy as f32) * rad * sy) {
            // Straight into the game camera (right: turn right; forward: look up).
        } else if crate::photo::free_camera() || !crate::title_patches::camera_hooked() {
            // (The free camera -- the game's debug camera -- turns by the
            // right stick only.)
            // (No camera hook - another executable, SOTC_MOUSE_CAMERA=0: the
            // right stick is the only way.)
            let secs = (dt.min(250.0) / 1000.0) as f32;
            let k = 1.0 / FULL_RATE / secs.max(1e-3);
            m.rs = ((dx as f32 * k * sx).clamp(-1.0, 1.0), (dy as f32 * k * sy).clamp(-1.0, 1.0));
        } else if !in_menu && (dx != 0 || dy != 0) {
            // The game camera is not updating (another camera is in charge):
            // the motion is dropped, never turned into stick input.
            note_dropped_motion(dx.unsigned_abs() + dy.unsigned_abs());
        }
        if wheel != 0 {
            m.wheel_menu = in_menu && menu_mouse(s);
            if m.wheel_menu {
                crate::info!("input: wheel {wheel} in a menu");
            }
        }
        if wheel > 0 {
            m.wheel_up_until = now + WHEEL_PRESS_MS;
        } else if wheel < 0 {
            m.wheel_down_until = now + WHEEL_PRESS_MS;
        }
    }
    (m.rs, now < m.wheel_up_until, now < m.wheel_down_until)
}

/// Raw mouse motion as it arrives (the window's raw input, injected test
/// motion): with the camera hook, straight into the game camera's pending
/// turn, so its next update has every count up to that moment. Taken at the
/// game's pad reads instead (one a frame), motion that came after a read
/// waited a frame more - up to 33 ms at 30 fps. False: the motion is for
/// the pad read (no camera hook: the right stick; `tune mouse_direct 0`).
pub fn mouse_motion(dx: i64, dy: i64) -> bool {
    if crate::tune::get(crate::tune::MOUSE_DIRECT) == 0 || !crate::title_patches::camera_hooked() {
        return false;
    }
    let s = settings();
    if !s.mouse_look || (dx == 0 && dy == 0) {
        return true;
    }
    let sx = if s.invert_x { -1.0 } else { 1.0 } * s.sensitivity_x;
    let sy = if s.invert_y { -1.0 } else { 1.0 } * s.sensitivity_y;
    let rad = DEG_PER_COUNT.to_radians();
    // (Right: turn right; forward: look up. The motion is dropped while the
    // game camera is not updating - menus, other camera modes.)
    if !crate::title_patches::add_camera_turn(-(dx as f32) * rad * sx, -(dy as f32) * rad * sy) && crate::title_patches::in_menu() != Some(true) {
        note_dropped_motion(dx.unsigned_abs() + dy.unsigned_abs());
    }
    true
}

/// Mouse motion dropped while playing because the game camera was not
/// updating (logged every 10 s while it happens: other camera modes to hook).
fn note_dropped_motion(counts: u64) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTS: AtomicU64 = AtomicU64::new(0);
    static LAST: parking_lot::Mutex<f64> = parking_lot::Mutex::new(0.0);
    COUNTS.fetch_add(counts, Ordering::Relaxed);
    let now = crate::log::elapsed_ms();
    let mut last = LAST.lock();
    if now - *last >= 10_000.0 {
        *last = now;
        let n = COUNTS.swap(0, Ordering::Relaxed);
        crate::info!("mouse: {n} counts of motion dropped (flip {}): the game camera is not updating", crate::picture::FRAMES.load(Ordering::Relaxed));
    }
}

/// `photo`: the photo tools' keys: bit 0 photo mode, 1 free camera, 2
/// screenshot.
fn keyboard_mouse(st: &mut PadState, mut photo: u32) {
    use crate::window;
    let s = settings();
    // Menus: the title's UI manager has menus open (the main menu, the
    // pause menu and their pages; `title_patches::in_menu`).
    let in_menu = crate::title_patches::in_menu() == Some(true);
    {
        // (Logged at each change: 1 play, 2 menu.)
        static CONTEXT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        let c = if in_menu { 2 } else { 1 };
        if CONTEXT.swap(c, std::sync::atomic::Ordering::Relaxed) != c {
            crate::info!("input: {} (keyboard/mouse menu mapping {})", if in_menu { "menu" } else { "play" }, if in_menu { "on" } else { "off" });
        }
    }
    // The pointer in menus (`pcmenu::pointer`): the cursor shown and free
    // while a menu is open, the row under it selected, a click confirming.
    let asked = crate::ask::is_open();
    let pointer = menu_mouse(&s) && (asked || in_menu && crate::pcmenu::enabled());
    window::set_pointer_mode(pointer);
    if pointer && asked {
        let (point, left, right) = window::pointer_state();
        let (_, _, wheel) = window::take_mouse();
        crate::ask::point(point, left, right, wheel.signum() as i32);
    } else if pointer {
        let (point, left, right) = window::pointer_state();
        st.buttons |= crate::pcmenu::pointer::buttons(point, left);
        if right {
            st.buttons |= BTN_CIRCLE;
        }
    } else {
        crate::pcmenu::pointer::clear();
    }
    let mut m = MOUSE.lock();
    let (rs, wheel_up, wheel_down) = mouse_sample(&s, &mut m, in_menu);
    let buttons = window::MOUSE_BUTTONS.load(std::sync::atomic::Ordering::Relaxed);
    // (Keys tapped since the previous read count as down for this one.)
    let tapped = window::take_pressed();
    // Mouse buttons pressed in a menu stay menu input until released (and
    // buttons held from play stay play input).
    m.menu_buttons &= buttons;
    if menu_mouse(&s) && (in_menu || asked) {
        m.menu_buttons |= buttons & !m.prev_buttons;
    }
    m.prev_buttons = buttons;
    let menu_buttons = m.menu_buttons;
    let wheel_menu = m.wheel_menu;
    // (What the port asks has the mouse to itself: `ask::point`.)
    if menu_buttons & 1 != 0 && !asked {
        st.buttons |= BTN_CROSS;
    }
    if menu_buttons & 2 != 0 && !asked {
        st.buttons |= BTN_CIRCLE;
    }
    if wheel_menu && wheel_up {
        st.buttons |= BTN_UP;
    }
    if wheel_menu && wheel_down {
        st.buttons |= BTN_DOWN;
    }
    let active = |i: &Input| match *i {
        Input::Key(k) => window::key_down(k) || tapped[k as usize],
        Input::Mouse(b) => buttons & !menu_buttons & (1 << b) != 0,
        Input::WheelUp => wheel_up && !wheel_menu,
        Input::WheelDown => wheel_down && !wheel_menu,
    };
    let mut dirs: Vec<Stick> = Vec::new();
    let mut walk = false;
    let mut pause = false;
    for (control, inputs) in &s.map {
        if !inputs.iter().any(active) {
            continue;
        }
        match *control {
            Control::Button(b) => st.buttons |= b,
            Control::Stick(d) => dirs.push(d),
            Control::Walk => walk = true,
            Control::PauseBack => pause = true,
            Control::PhotoMode => photo |= 1,
            Control::FreeCamera => photo |= 2,
            Control::Screenshot => photo |= 4,
        }
    }
    {
        // (Acted on when they go down.)
        static HELD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let down = photo & !HELD.swap(photo, std::sync::atomic::Ordering::Relaxed);
        if down & 1 != 0 && !in_menu {
            crate::photo::photo_mode();
        }
        if down & 2 != 0 && !in_menu {
            crate::photo::toggle_free_camera();
        }
        if down & 4 != 0 {
            crate::photo::screenshot();
        }
        st.buttons |= crate::photo::buttons();
    }
    // Pause / back: decided when it goes down.
    if pause {
        let b = *m.pause_latch.get_or_insert(if in_menu { BTN_CIRCLE } else { BTN_OPTIONS });
        st.buttons |= b;
    } else {
        m.pause_latch = None;
    }
    drop(m);
    if st.buttons & BTN_L2 != 0 {
        st.l2 = 255;
    }
    if st.buttons & BTN_R2 != 0 {
        st.r2 = 255;
    }
    let full = if walk { 0.5 } else { 1.0 };
    let axis_keys = |neg: Stick, pos: Stick, cur: u8, scale: f32| -> u8 {
        match (dirs.contains(&neg), dirs.contains(&pos)) {
            (true, false) => (128.0 - 128.0 * scale).round().clamp(0.0, 255.0) as u8,
            (false, true) => (127.0 + 128.0 * scale).round().clamp(0.0, 255.0) as u8,
            _ => cur,
        }
    };
    st.lx = axis_keys(Stick::LLeft, Stick::LRight, st.lx, full);
    st.ly = axis_keys(Stick::LUp, Stick::LDown, st.ly, full);
    st.rx = axis_keys(Stick::RLeft, Stick::RRight, st.rx, 1.0);
    st.ry = axis_keys(Stick::RUp, Stick::RDown, st.ry, 1.0);
    // Mouse look adds to the right stick (keys or a controller may also move it).
    if rs != (0.0, 0.0) {
        let add = |cur: u8, d: f32| ((cur as f32 - 128.0) / 127.0 + d).clamp(-1.0, 1.0);
        let to_u8 = |v: f32| (128.0 + v * 127.0).round().clamp(0.0, 255.0) as u8;
        st.rx = to_u8(add(st.rx, rs.0));
        st.ry = to_u8(add(st.ry, rs.1));
    }
}

/// Current combined pad state.
pub fn pad_state() -> PadState {
    let mut st = PadState::default();
    let mut photo = 0;
    let pad = gamepad(&mut st, &mut photo);
    // (The device in use, for the button prompts.)
    crate::prompts::set_device(crate::window::take_kbm_activity(), pad);
    keyboard_mouse(&mut st, photo);
    scripted(&mut st, crate::picture::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
    if st.l2 > 30 {
        st.buttons |= BTN_L2;
    }
    if st.r2 > 30 {
        st.buttons |= BTN_R2;
    }
    if st.buttons & BTN_L2 != 0 {
        st.l2 = st.l2.max(255);
    }
    if st.buttons & BTN_R2 != 0 {
        st.r2 = st.r2.max(255);
    }
    // (The port asks the player something: none of it is the game's.)
    if crate::ask::pad(&st) {
        return PadState::default();
    }
    // Mouse look: the stick deflection that keeps the title's camera in its
    // manual mode while the mouse moves (see `crate::mouse::pad`).
    crate::mouse::pad(&mut st.rx, &mut st.ry);
    st
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn script_parses_and_applies() {
        let s = parse_script("700:cross; 760:down+ls_left:3 ;800:Cross").unwrap();
        assert_eq!(s.len(), 3);
        assert_eq!(s[0], Step { flip: 700, hold: 6, buttons: BTN_CROSS, sticks: vec![] });
        assert_eq!(s[1].buttons, BTN_DOWN);
        assert_eq!(s[1].sticks, vec![Stick::LLeft]);
        assert_eq!(s[1].hold, 3);
        assert!(parse_script("700:jump").is_err());
        assert!(parse_script("x:cross").is_err());
    }

    #[test]
    fn sticks_go_all_the_way_and_rest_in_the_middle() {
        assert_eq!(stick(0, 0, 0.0), (0x80, 0x80));
        assert_eq!(stick(-32768, 32767, 0.0), (0, 255));
        assert_eq!(stick(32767, -32768, 0.2), (255, 0));
        // A tenth of the way: let go with a fifth as dead zone; the rest goes evenly from there.
        assert_eq!(stick(3277, 0, 0.2), (0x80, 0x80));
        assert_eq!(stick(19660, 0, 0.2), (191, 0x80));
        assert_eq!((trigger(32767), trigger(0), trigger(-5)), (255, 0, 0));
    }

    #[test]
    fn release_ends_scheduled_presses() {
        press_now("r2", 30000).unwrap();
        press_now("square+ls_up", 50).unwrap();
        assert_eq!(release("r2+ls_up").unwrap(), 2);
        let live = LIVE.lock();
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].buttons, BTN_SQUARE);
        assert!(live[0].sticks.is_empty());
    }
}
