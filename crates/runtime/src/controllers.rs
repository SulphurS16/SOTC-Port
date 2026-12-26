//! Controllers of every make (`sdl::pads`: Xbox, DualShock 4, DualSense, Nintendo's, the Steam Deck's own, whatever else SDL or `gamecontrollerdb.txt` beside the program
//! knows), by cable or Bluetooth, plugged in at any time. A thread of their own reads them a thousand times a second, so the game finds them as they are now and what
//! was tapped between two of its frames isn't lost. Several at once are one to the game: the buttons of all, the trigger pulled further, the stick pushed further; the
//! one used last vibrates, and its buttons are the ones the menus show (`prompts`).
//!
//! (From another port, its `crates/runtime/src/controllers.rs`, 5995939, fitted to this one.)
//!
//! A test run behind the user's windows reads none of them, only those that aren't there: control `pad plug xbox|playstation|nintendo`, `pad press <inputs> [<ms>]`
//! (names as in input.txt, joined by +, also `LS=<x>,<y>`, `RS=<x>,<y>`, `LT=<0..1>`, `RT=`, `Touch=<x>,<y>`, `Held=<x>,<y>,<z>` acceleration in g and
//! `Turn=<x>,<y>,<z>` in rad/s), `pad move <how>` (moved as a hand moves one, with what is held, for half a second: `left`, `right`, `up`, `down`, `shake`, `roll_left`,
//! `roll_right`, `tip_up`, `tip_down`, `turn_left`, `turn_right`), `pad unplug`.

use parking_lot::Mutex;
use sdl::pads::{Pads, Virtual, button};
pub use sdl::pads::{Kind, State};
use sotc_config::bindings::{PadInput, parse_pad_input};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

#[derive(Default)]
struct Now {
    /// All of them as one; None without any.
    state: Option<State>,
    /// Pressed since the game last looked.
    tapped: u32,
    /// Whose they are.
    kinds: Vec<Kind>,
    /// Buttons and triggers that were held as the game's window came back to the front.
    stale: (u32, [bool; 2]),
}
static NOW: Mutex<Now> = Mutex::new(Now { state: None, tapped: 0, kinds: Vec::new(), stale: (0, [false; 2]) });
/// The kind of the one used last: 0 none yet, 1 Xbox and others, 2 PlayStation.
static LAST: AtomicU8 = AtomicU8::new(0);
/// Counts what is done with them.
static USED: AtomicU32 = AtomicU32::new(0);
/// The vibration wanted: the strong motor in the upper half, the weak one in the lower.
static SHAKE: AtomicU32 = AtomicU32::new(0);
static MOTION: AtomicBool = AtomicBool::new(false);
/// The colour of their lights: red, green and blue in the lower three bytes, the highest one not 0 once there is one.
static LIGHT: AtomicU32 = AtomicU32::new(0);

enum Order {
    Plug(Kind),
    Unplug,
    Press(State, Duration),
    Move(fn(f32) -> Motion),
}
type Motion = ([f32; 3], [f32; 3]);
static ORDERS: Mutex<Vec<Order>> = Mutex::new(Vec::new());

/// Starts the thread, once. (A test run behind the user's windows starts it only for controllers that aren't there.)
pub fn start() {
    if !crate::testrun::no_devices() {
        run();
    }
}

fn run() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new().name("controllers".into()).spawn(|| {
            crate::log::set_thread_name("controllers");
            crate::cores::away();
            if let Err(e) = read() {
                crate::warn!("controllers: none can be read: {e}");
            }
        });
    });
}

/// Everything there is as one controller.
fn all(pads: &Pads) -> Option<State> {
    let mut out: Option<State> = None;
    for (_, s) in pads.each() {
        let Some(o) = out.as_mut() else {
            out = Some(*s);
            continue;
        };
        o.buttons |= s.buttons;
        for (a, b) in o.triggers.iter_mut().zip(s.triggers) {
            *a = (*a).max(b);
        }
        let far = |x: i16, y: i16| (x as i64).pow(2) + (y as i64).pow(2);
        for i in [0, 2] {
            if far(s.sticks[i], s.sticks[i + 1]) > far(o.sticks[i], o.sticks[i + 1]) {
                (o.sticks[i], o.sticks[i + 1]) = (s.sticks[i], s.sticks[i + 1]);
            }
        }
        if o.touch == [None; 2] {
            o.touch = s.touch;
        }
        o.motion = o.motion.or(s.motion);
    }
    out
}

fn read() -> Result<(), String> {
    let sdl = crate::sdl()?;
    let here = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("gamecontrollerdb.txt")));
    let mut pads = Pads::start(sdl, !crate::testrun::no_devices(), here.as_deref())?;
    let mut unreal: Option<(Virtual, Option<Instant>)> = None;
    let (mut held, mut moves) = (State::default(), None::<(fn(f32) -> Motion, Instant)>);
    let mut before = State::default();
    let mut motion = false;
    let (mut shake, mut light) = (0, 0);
    loop {
        for o in ORDERS.lock().drain(..) {
            match o {
                Order::Plug(k) => {
                    drop(unreal.take());
                    unreal = Some((Virtual::new(sdl, k)?, None));
                }
                Order::Unplug => unreal = None,
                // (With none plugged in one is: such an order was left out without a word until 2026-12-24, and scripts that were to run and turn stood still.)
                Order::Press(s, time) => {
                    if unreal.is_none() {
                        unreal = Some((Virtual::new(sdl, Kind::Xbox)?, None));
                    }
                    if let Some((v, until)) = unreal.as_mut() {
                        v.set(&s);
                        (held, *until) = (s, Some(Instant::now() + time));
                    }
                }
                Order::Move(how) => {
                    if unreal.is_none() {
                        unreal = Some((Virtual::new(sdl, Kind::PlayStation)?, None));
                    }
                    moves = Some((how, Instant::now()));
                }
            }
        }
        if let (Some((how, since)), Some((v, _))) = (moves, unreal.as_ref()) {
            let t = since.elapsed().as_secs_f32();
            let (a, turn) = how(t.min(MOVE));
            v.set(&State { motion: Some((a.map(|v| v * 9.80665), turn)), ..held });
            moves = moves.filter(|_| t < MOVE);
        }
        if let Some((v, until)) = unreal.as_mut() {
            if until.is_some_and(|t| Instant::now() >= t) {
                held = State::default();
                v.set(&State { motion: Some(([0.0, 9.80665, 0.0], [0.0; 3])), ..held });
                *until = None;
            }
            for t in v.told() {
                crate::info!("controllers: the one that isn't there is told: {t}");
            }
        }
        let changed = pads.poll();
        if changed {
            let names: Vec<String> = pads.each().map(|(i, _)| format!("{} ({:04x}:{:04x}, {:?}{}{})", i.name, i.vendor, i.product, i.kind, if i.touch { ", touch" } else { "" }, if i.motion { ", motion" } else { "" })).collect();
            crate::info!("controllers: {}", if names.is_empty() { "none".to_string() } else { names.join("; ") });
        }
        if MOTION.load(Relaxed) && (changed || !motion) {
            motion = true;
            pads.motion(true);
        }
        let state = all(&pads);
        let now = state.unwrap_or_default();
        // (Whose buttons the game shows may be another's now.)
        let mut other = changed;
        let front = crate::focus::focused();
        if front && now.used() && (now.buttons, now.sticks, now.triggers) != (before.buttons, before.sticks, before.triggers) {
            let last = if pads.last().is_some_and(|i| i.kind == Kind::PlayStation) { 2 } else { 1 };
            if LAST.swap(last, Relaxed) != last {
                other = true;
            }
            USED.fetch_add(1, Relaxed);
        }
        {
            let mut n = NOW.lock();
            n.tapped |= now.buttons & !before.buttons;
            n.state = state;
            if changed {
                n.kinds = pads.each().map(|(i, _)| i.kind).collect();
            }
        }
        before = now;
        if other {
            crate::prompts::update();
        }
        let want = LIGHT.load(Relaxed);
        if (std::mem::replace(&mut light, want) != want || changed) && want != 0 {
            pads.light((want >> 16) as u8, (want >> 8) as u8, want as u8);
        }
        let want = if front { SHAKE.load(Relaxed) } else { 0 };
        if std::mem::replace(&mut shake, want) != want {
            pads.vibrate((want >> 16) as u16, want as u16);
        }
        std::thread::sleep(Duration::from_millis(if state.is_some() { 1 } else { 50 }));
    }
}

/// Them all as one, for the game: what was pressed since it last looked counts as pressed.
pub fn state() -> Option<State> {
    let away = !crate::focus::focused();
    let mut n = NOW.lock();
    let n = &mut *n;
    let tapped = std::mem::take(&mut n.tapped);
    n.state.map(|s| counts(s, tapped, away, &mut n.stale))
}
/// What of it is meant for the game. While another window is in front the controller is that one's: nothing of it counts, and what is still held on the way back does once it was let go. (Until
/// 2026-12-26 whoever played something else with the game left open rode on here too. Found by another port.)
fn counts(s: State, tapped: u32, away: bool, stale: &mut (u32, [bool; 2])) -> State {
    const PULLED: i16 = 2000;
    if away {
        *stale = (s.buttons, s.triggers.map(|t| t > PULLED));
        return State { motion: s.motion.map(|_| ([0.0, 9.80665, 0.0], [0.0; 3])), ..State::default() };
    }
    stale.0 &= s.buttons;
    let mut out = State { buttons: (s.buttons | tapped) & !stale.0, ..s };
    for (i, t) in out.triggers.iter_mut().enumerate() {
        stale.1[i] &= *t > PULLED;
        if stale.1[i] {
            *t = 0;
        }
    }
    out
}

/// Whether one is there, and whether it has PlayStation's buttons: the one used last, or the first.
pub fn connected() -> Option<Kind> {
    let n = NOW.lock();
    let sony = match LAST.load(Relaxed) {
        0 => n.kinds.first() == Some(&Kind::PlayStation),
        l => l == 2,
    };
    n.kinds.iter().find(|k| (**k == Kind::PlayStation) == sony).or(n.kinds.first()).copied()
}

/// Changes whenever one of them is used.
pub fn used() -> u32 {
    USED.load(Relaxed)
}

/// The vibration until told otherwise, each motor 0 to 255.
pub fn vibrate(strong: u8, weak: u8) {
    SHAKE.store((strong as u32 * 257) << 16 | weak as u32 * 257, Relaxed);
}

/// The colour of the light of those that have one.
pub fn light(red: u8, green: u8, blue: u8) {
    LIGHT.store(1 << 24 | (red as u32) << 16 | (green as u32) << 8 | blue as u32, Relaxed);
}

/// How they are held and turned is read from now on.
pub fn want_motion() {
    MOTION.store(true, Relaxed);
}

/// What a button of the settings is among SDL's (the triggers aren't).
pub fn bit(i: PadInput) -> u32 {
    match i {
        PadInput::A => button::A,
        PadInput::B => button::B,
        PadInput::X => button::X,
        PadInput::Y => button::Y,
        PadInput::LB => button::LB,
        PadInput::RB => button::RB,
        PadInput::LT | PadInput::RT => 0,
        PadInput::LS => button::LS,
        PadInput::RS => button::RS,
        PadInput::Start => button::START,
        PadInput::Back => button::BACK,
        PadInput::Up => button::UP,
        PadInput::Down => button::DOWN,
        PadInput::Left => button::LEFT,
        PadInput::Right => button::RIGHT,
        PadInput::Touchpad => button::TOUCHPAD,
        PadInput::Share => button::MISC,
        PadInput::Paddle1 => button::PADDLE1,
        PadInput::Paddle2 => button::PADDLE2,
        PadInput::Paddle3 => button::PADDLE3,
        PadInput::Paddle4 => button::PADDLE4,
    }
}

fn parse(text: &str) -> Result<State, String> {
    let mut s = State::default();
    for p in text.split('+') {
        let (name, value) = p.split_once('=').unwrap_or((p, ""));
        let numbers: Vec<f32> = value.split(',').filter_map(|v| v.parse().ok()).collect();
        let full = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0) as i16;
        match (name.to_ascii_lowercase().as_str(), &numbers[..]) {
            ("ls", &[x, y]) => (s.sticks[0], s.sticks[1]) = (full(x), full(y)),
            ("rs", &[x, y]) => (s.sticks[2], s.sticks[3]) = (full(x), full(y)),
            ("lt", v) => s.triggers[0] = full(v.first().copied().unwrap_or(1.0)),
            ("rt", v) => s.triggers[1] = full(v.first().copied().unwrap_or(1.0)),
            ("touch", &[x, y]) => s.touch[0] = Some((x, y)),
            ("held", &[x, y, z]) => s.motion = Some(([x, y, z].map(|v| v * 9.80665), s.motion.map_or([0.0; 3], |m| m.1))),
            ("turn", &[x, y, z]) => s.motion = Some((s.motion.map_or([0.0, 9.80665, 0.0], |m| m.0), [x, y, z])),
            (n, &[]) => s.buttons |= bit(parse_pad_input(n).ok_or_else(|| format!("unknown input '{p}'"))?),
            _ => return Err(format!("'{p}'?")),
        }
    }
    Ok(s)
}

/// How long a movement takes (s).
const MOVE: f32 = 0.5;

/// What a controller feels when a hand moves it like that: acceleration in g (a push to one side ends with one to the other), turning in rad/s.
fn movement(how: &str) -> Option<fn(f32) -> Motion> {
    /// Pushed along an axis and stopped again, a third of a second in all.
    fn push(t: f32, axis: usize, g: f32) -> Motion {
        let mut a = [0.0, 1.0, 0.0];
        if t < 0.33 {
            a[axis] += g * (t / 0.33 * std::f32::consts::TAU).sin();
        }
        (a, [0.0; 3])
    }
    /// Turned about an axis by so many degrees and back again.
    fn turned(t: f32, axis: usize, degrees: f32) -> Motion {
        let (w, most) = (std::f32::consts::TAU / MOVE, degrees.to_radians());
        let (angle, speed) = (most * (1.0 - (t * w).cos()) / 2.0, most * w * (t * w).sin() / 2.0);
        // (Up, as the controller sees it, turns the other way.)
        let up = match axis {
            0 => [0.0, angle.cos(), -angle.sin()],
            2 => [angle.sin(), angle.cos(), 0.0],
            _ => [0.0, 1.0, 0.0],
        };
        let mut s = [0.0; 3];
        s[axis] = speed;
        (up, s)
    }
    Some(match how {
        "right" => |t| push(t, 0, 1.6),
        "left" => |t| push(t, 0, -1.6),
        "up" => |t| push(t, 1, 1.6),
        "down" => |t| push(t, 1, -1.6),
        "shake" => |t| push(t * 2.0 % 0.5, 1, 1.8),
        "roll_left" => |t| turned(t, 2, 50.0),
        "roll_right" => |t| turned(t, 2, -50.0),
        "tip_up" => |t| turned(t, 0, 50.0),
        "tip_down" => |t| turned(t, 0, -50.0),
        "turn_left" => |t| turned(t, 1, 50.0),
        "turn_right" => |t| turned(t, 1, -50.0),
        _ => return None,
    })
}

/// Control `pad ...`, for tests.
pub fn command(args: &[&str]) -> Result<(), String> {
    let o = match args {
        ["plug", kind] => Order::Plug(match *kind {
            "xbox" => Kind::Xbox,
            "playstation" => Kind::PlayStation,
            "nintendo" => Kind::Nintendo,
            _ => return Err("pad plug xbox|playstation|nintendo".into()),
        }),
        ["unplug"] => Order::Unplug,
        ["press", what] => Order::Press(parse(what)?, Duration::from_millis(150)),
        ["press", what, ms] => Order::Press(parse(what)?, Duration::from_millis(ms.parse().map_err(|_| "pad press <inputs> <ms>")?)),
        ["move", how] => Order::Move(movement(how).ok_or_else(|| format!("no movement '{how}'"))?),
        _ => return Err("pad plug <kind>, pad press <inputs> [<ms>], pad move <how>, pad unplug".into()),
    };
    run();
    ORDERS.lock().push(o);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_pressed_for_another_window_never_counts() {
        let (mut stale, a, b) = ((0, [false; 2]), 1 << 3, 1 << 5);
        let with = |buttons: u32, pulled: i16| State { buttons, triggers: [pulled, 0], sticks: [9000, 0, 0, 0], ..State::default() };
        // Away: nothing of it, not what was tapped either.
        assert!(!counts(with(a, 30000), b, true, &mut stale).used());
        // Back with both still held: the stick counts, they do once they were let go.
        let s = counts(with(a, 30000), 0, false, &mut stale);
        assert_eq!((s.buttons, s.triggers[0], s.sticks[0]), (0, 0, 9000));
        assert_eq!(counts(with(a | b, 0), b, false, &mut stale).buttons, b);
        counts(with(0, 0), 0, false, &mut stale);
        let s = counts(with(a, 30000), a, false, &mut stale);
        assert_eq!((s.buttons, s.triggers[0]), (a, 30000));
    }

    #[test]
    fn inputs_by_name() {
        let s = parse("A+Touchpad+LS=-1,0.5+RT+Touch=0.25,0.5").unwrap();
        assert_eq!((s.buttons, s.sticks, s.triggers), (button::A | button::TOUCHPAD, [-32767, 16383, 0, 0], [0, 32767]));
        assert_eq!(s.touch[0], Some((0.25, 0.5)));
        assert!(parse("Jump").is_err());
    }
}
