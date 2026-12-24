//! Button prompts of the device in use (docs/PC-SETTINGS.md "Button prompts"): keys and mouse buttons, an Xbox controller's buttons, or a PlayStation one's, switching while the
//! game runs (`set_device`, from the pad read; settings.txt `button_prompts` for always one kind). The title's pad button textures --
//! `textures/common/ui/_ps4/ps4_*.ctxr` in pak0 -- show what the player has bound to those buttons, in pictures the port draws (`draw`); the game's own stay
//! where a PlayStation controller's button is the one the game has it on.
//!
//! A pad texture is known by its contents: compared with the archive entries as the title decodes them, captured when pak0 opens (`capture`).
//! The renderer tells of every small texture made of a file (`made`); the pad's get other pixels in their place, and their own back, whenever what is to be shown changes
//! (`tend`, once a frame).

mod draw;

use parking_lot::Mutex;
use sotc_config::bindings::{BTN_CIRCLE, BTN_CROSS, BTN_DOWN, BTN_L1, BTN_L2, BTN_L3, BTN_LEFT, BTN_OPTIONS, BTN_R1, BTN_R2, BTN_R3, BTN_RIGHT, BTN_SQUARE, BTN_TOUCHPAD, BTN_TRIANGLE, BTN_UP};
use sotc_config::bindings::{Control, Input, Stick};
use sotc_config::bindings::PadInput;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Weak};

/// The pad textures' archive paths begin so.
pub const PREFIX: &str = "textures/common/ui/_ps4/ps4_";
/// The pad textures as decoded: (name, e.g. "button_cross", bytes).
static ICONS: Mutex<Vec<(String, Vec<u8>)>> = Mutex::new(Vec::new());
/// The device last used: 0 none yet, 1 pad, 2 keyboard and mouse.
static DEVICE: AtomicU8 = AtomicU8::new(0);

/// Whose buttons are shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Look {
    Keys,
    Xbox,
    PlayStation,
}
/// That, as it stands (0 keys, 1 Xbox, 2 PlayStation).
static LOOK: AtomicU8 = AtomicU8::new(2);
/// Goes up whenever pictures may have to change: the look, a binding, a menu opened or closed.
static TURN: AtomicU32 = AtomicU32::new(1);

fn look() -> Look {
    [Look::Keys, Look::Xbox, Look::PlayStation][LOOK.load(Ordering::Relaxed).min(2) as usize]
}

/// A pak0 entry under `PREFIX`, as the title decodes it (`vpak`).
pub fn capture(path: &str, data: Vec<u8>) {
    let name = path.trim_start_matches(PREFIX).trim_end_matches(".ctxr").to_string();
    ICONS.lock().push((name, data));
}

/// The pad read's device (true: keyboard or mouse input this read).
pub fn set_device(kbm: bool, pad: bool) {
    let d = if kbm { 2 } else if pad { 1 } else { return };
    if DEVICE.swap(d, Ordering::Relaxed) != d {
        update();
    }
}

/// What is shown, from the device and the setting (`button_prompts`). Before anything is used: the buttons of a controller that is there, else keys.
pub fn update() {
    use crate::controllers::Kind;
    use sotc_config::settings::ButtonPrompts;
    let controllers = || match crate::controllers::connected() {
        Some(Kind::PlayStation) => Look::PlayStation,
        Some(_) => Look::Xbox,
        None => Look::Keys,
    };
    let l = match crate::config::button_prompts() {
        ButtonPrompts::Auto if DEVICE.load(Ordering::Relaxed) == 2 => Look::Keys,
        ButtonPrompts::Auto => controllers(),
        ButtonPrompts::Controller => Look::PlayStation,
        ButtonPrompts::Xbox => Look::Xbox,
        ButtonPrompts::Keyboard => Look::Keys,
    };
    let n = [Look::Keys, Look::Xbox, Look::PlayStation].iter().position(|x| *x == l).unwrap() as u8;
    if LOOK.swap(n, Ordering::Relaxed) != n {
        crate::info!("prompts: {}", ["keys and mouse buttons", "an Xbox controller's buttons", "a PlayStation controller's buttons"][n as usize]);
    }
    TURN.fetch_add(1, Ordering::Relaxed);
}

/// Control `prompts auto|playstation|xbox|keyboard`: the setting's choice, for now.
pub fn command(what: &str) -> Result<(), String> {
    use sotc_config::settings::ButtonPrompts;
    crate::config::set_button_prompts(match what {
        "auto" => ButtonPrompts::Auto,
        "playstation" => ButtonPrompts::Controller,
        "xbox" => ButtonPrompts::Xbox,
        "keyboard" => ButtonPrompts::Keyboard,
        _ => return Err("prompts auto|playstation|xbox|keyboard".into()),
    });
    update();
    Ok(())
}

/// The picture shown now for one of the pad's textures, `n` points square (the game's own as large as it is): four bytes a point.
pub fn picture(icon: &str, n: usize) -> Option<Vec<u8>> {
    match label_for(icon) {
        Some(l) => Some(draw::draw(&l, n)),
        None => ICONS.lock().iter().find(|i| i.0 == icon).and_then(|i| crate::letters::picture(&i.1)).map(|p| p.1),
    }
}
/// Changes with what the pictures show.
pub fn turn() -> u32 {
    TURN.load(Ordering::Relaxed)
}

/// The pad's textures it made: which picture, the texture's number, its image, and what it shows (empty: the game's own).
struct Made {
    icon: usize,
    id: u32,
    image: Weak<gnm::gpu::Image>,
    shows: String,
}
static MADE: Mutex<Vec<Made>> = Mutex::new(Vec::new());
/// Bytes in front of the pixels in the pad textures' entries.
const FRONT: usize = 63;
/// How many points square they are.
const POINTS: usize = 128;

/// A texture of that number was made of a file, 8-bit by four and `POINTS` square: is it one of the pad's? `pixels`: its largest level as it lies in the file.
///
/// # Safety
/// `pixels` points to that level, `POINTS`² * 4 bytes.
pub unsafe fn made(id: u32, image: &Arc<gnm::gpu::Image>, pixels: *const u8) {
    // SAFETY: the caller's word.
    let own = unsafe { std::slice::from_raw_parts(pixels, POINTS * POINTS * 4) };
    let Some(icon) = ICONS.lock().iter().position(|(_, e)| e.get(FRONT..FRONT + own.len()) == Some(own)) else { return };
    let mut l = MADE.lock();
    l.retain(|m| m.id != id && m.image.strong_count() > 0);
    l.push(Made { icon, id, image: Arc::downgrade(image), shows: String::new() });
    TURN.fetch_add(1, Ordering::Relaxed);
}

/// Once a frame: the pad's textures show what they are to show now.
pub fn tend(textures: &gnm::textures::Textures) {
    static DONE: Mutex<(u32, bool, usize)> = Mutex::new((0, false, 0));
    let now = (TURN.load(Ordering::Relaxed), in_menu(), crate::letters::font().is_some() as usize);
    let mut done = DONE.lock();
    if *done == now {
        return;
    }
    let icons = ICONS.lock();
    let mut n = 0;
    for m in MADE.lock().iter_mut() {
        let (Some(i), Some((name, entry))) = (m.image.upgrade(), icons.get(m.icon)) else { continue };
        let label = label_for(name);
        let key = label.as_ref().map_or(String::new(), Label::key);
        if key == m.shows {
            continue;
        }
        let side = i.desc.width as usize;
        let sent = match &label {
            Some(l) => textures.put(m.id, &draw::levels(draw::draw(l, side), side)),
            // SAFETY: the whole entry as the title decodes it, its levels behind each other.
            None => unsafe { textures.upload(m.id, entry[FRONT..].as_ptr(), 0..=(POINTS.ilog2())).map(|_| ()) },
        };
        match sent {
            Ok(()) => (m.shows, n) = (key, n + 1),
            Err(e) => crate::warn!("prompts: {name}: {e}"),
        }
    }
    if n > 0 {
        crate::info!("prompts: {n} pictures changed");
    }
    *done = now;
}

/// What a picture shows.
#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Label {
    Key(String),
    Sign(Sign),
    /// Arrow keys: 0 up, 1 right, 2 down, 3 left.
    Arrows(Vec<u8>),
    /// A mouse with that button lit (0 left, 1 right, 2 middle); 3: no
    /// button (mouse motion); 4/5: the wheel turned up/down.
    Mouse(u8),
    Pad(Look, PadInput),
}

/// Keys known by the sign on them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sign {
    Space,
    Enter,
    Shift,
    Tab,
    Back,
}

impl Label {
    fn key(&self) -> String {
        match self {
            Label::Sign(s) => format!("sign {s:?}"),
            Label::Key(s) => format!("key {s}"),
            Label::Arrows(l) => format!("arrows {l:?}"),
            Label::Mouse(b) => format!("mouse {b}"),
            Label::Pad(l, i) => format!("{l:?} {i:?}"),
        }
    }
}

fn short(i: Input) -> Label {
    match i {
        Input::Mouse(b @ 0..=2) => Label::Mouse(b),
        Input::Mouse(b) => Label::Key(format!("M{}", b + 1)),
        Input::WheelUp => Label::Mouse(4),
        Input::WheelDown => Label::Mouse(5),
        Input::Key(k) => {
            let n = sotc_config::bindings::key_name(k);
            let s = match n.as_str() {
                "Escape" => "Esc",
                "Backspace" => return Label::Sign(Sign::Back),
                "Space" => return Label::Sign(Sign::Space),
                "Enter" => return Label::Sign(Sign::Enter),
                "Tab" => return Label::Sign(Sign::Tab),
                "LShift" | "RShift" | "Shift" => return Label::Sign(Sign::Shift),
                "LCtrl" | "RCtrl" | "Ctrl" => "Ctrl",
                "LAlt" | "RAlt" | "Alt" => "Alt",
                "Up" => return Label::Arrows(vec![0]),
                "Right" => return Label::Arrows(vec![1]),
                "Down" => return Label::Arrows(vec![2]),
                "Left" => return Label::Arrows(vec![3]),
                "PageUp" => "PgUp",
                "PageDown" => "PgDn",
                "Delete" => "Del",
                "Insert" => "Ins",
                "CapsLock" => "Caps",
                _ => return Label::Key(n.strip_prefix("Numpad").map_or(n.clone(), |d| format!("Num{d}"))),
            };
            Label::Key(s.to_string())
        }
    }
}

/// The pad's textures that stand for a button, and which.
const PAD_BUTTONS: [(&str, u32); 17] = [
    ("button_cross", BTN_CROSS),
    ("button_circle", BTN_CIRCLE),
    ("button_square", BTN_SQUARE),
    ("button_triangle", BTN_TRIANGLE),
    ("l1", BTN_L1),
    ("l2", BTN_L2),
    ("l3", BTN_L3),
    ("r1", BTN_R1),
    ("r2", BTN_R2),
    ("r3", BTN_R3),
    ("dpad_u", BTN_UP),
    ("dpad_d", BTN_DOWN),
    ("dpad_d_full", BTN_DOWN),
    ("dpad_l", BTN_LEFT),
    ("dpad_r", BTN_RIGHT),
    ("options", BTN_OPTIONS),
    ("touchpad", BTN_TOUCHPAD),
];
#[cfg(test)]
const PAD_ICONS: [&str; 17] = {
    let mut l = [""; 17];
    let mut i = 0;
    while i < 17 {
        l[i] = PAD_BUTTONS[i].0;
        i += 1;
    }
    l
};
/// What does it on a PlayStation controller as the game has it: its own picture shows that.
fn theirs(button: u32) -> PadInput {
    match button {
        BTN_CROSS => PadInput::A,
        BTN_CIRCLE => PadInput::B,
        BTN_SQUARE => PadInput::X,
        BTN_TRIANGLE => PadInput::Y,
        BTN_L1 => PadInput::LB,
        BTN_L2 => PadInput::LT,
        BTN_L3 => PadInput::LS,
        BTN_R1 => PadInput::RB,
        BTN_R2 => PadInput::RT,
        BTN_R3 => PadInput::RS,
        BTN_UP => PadInput::Up,
        BTN_DOWN => PadInput::Down,
        BTN_LEFT => PadInput::Left,
        BTN_RIGHT => PadInput::Right,
        BTN_OPTIONS => PadInput::Start,
        _ => PadInput::Touchpad,
    }
}

/// The picture for a pad texture on a controller; None: the game's own.
fn pad_label(icon: &str, look: Look) -> Option<Label> {
    let button = PAD_BUTTONS.iter().find(|p| p.0 == icon)?.1;
    let b = crate::input::bindings();
    let l = b.pad_inputs(Control::Button(button));
    let own = theirs(button);
    // (An Xbox controller has no touchpad: what else does it.)
    let i = if look == Look::Xbox { *l.iter().find(|i| **i != PadInput::Touchpad).or(l.first())? } else if l.contains(&own) { own } else { *l.first()? };
    // (The direction buttons look the same on all.)
    let same = i == own && (look == Look::PlayStation || matches!(i, PadInput::Up | PadInput::Down | PadInput::Left | PadInput::Right));
    (!same).then_some(Label::Pad(look, i))
}

/// The game's menus are open.
fn in_menu() -> bool {
    crate::title_patches::in_menu() == Some(true)
}

/// The picture for a pad texture; None: the game's own. With keys: the first one bound to its button (in menus
/// Enter for Cross and the back key for Circle when bound), the left stick's
/// four keys, the mouse for the right stick while mouse look is on.
fn label_for(icon: &str) -> Option<Label> {
    if look() != Look::Keys {
        return pad_label(icon, look());
    }
    let b = crate::input::bindings();
    let menu = in_menu();
    let first = |c: Control| b.inputs(c).first().copied();
    let button = |btn: u32| first(Control::Button(btn));
    let prefer = |c: Control, want: Input| b.inputs(c).iter().copied().find(|&i| i == want);
    let input = match icon {
        "button_cross" if menu => prefer(Control::Button(BTN_CROSS), Input::Key(0x0D)).or_else(|| button(BTN_CROSS)),
        "button_circle" if menu => first(Control::PauseBack).or_else(|| button(BTN_CIRCLE)),
        "options" if !menu => first(Control::PauseBack).or_else(|| button(BTN_OPTIONS)),
        "share" => button(BTN_TOUCHPAD),
        "dpad_lr" | "dpad_ud" => {
            let (a, z) = if icon == "dpad_lr" { (BTN_LEFT, BTN_RIGHT) } else { (BTN_UP, BTN_DOWN) };
            return match (short(button(a)?), short(button(z)?)) {
                (Label::Key(a), Label::Key(z)) => Some(Label::Key(format!("{a} {z}"))),
                (Label::Arrows(a), Label::Arrows(z)) => Some(Label::Arrows([a, z].concat())),
                (l, _) => Some(l),
            };
        }
        n if n == "stick_l" || n.starts_with("wiggle_left") => {
            let keys: Vec<String> = [Stick::LUp, Stick::LLeft, Stick::LDown, Stick::LRight]
                .iter()
                .filter_map(|&s| first(Control::Stick(s)))
                .filter_map(|i| match short(i) {
                    Label::Key(t) if t.chars().count() == 1 => Some(t),
                    _ => None,
                })
                .collect();
            return Some(Label::Key(if keys.len() == 4 { keys.concat() } else { "Move".into() }));
        }
        n if n == "stick_r" || n.starts_with("wiggle_right") => {
            if b.mouse_look {
                return Some(Label::Mouse(3));
            }
            first(Control::Stick(Stick::RUp))
        }
        n => button(PAD_BUTTONS.iter().find(|p| p.0 == n)?.1),
    }?;
    Some(short(input))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_controllers_own_buttons() {
        // As they are bound from the start: a PlayStation controller's are all the game's own pictures, an Xbox one's none but the direction buttons.
        assert!(PAD_ICONS.iter().all(|i| pad_label(i, Look::PlayStation).is_none()));
        assert!(pad_label("button_cross", Look::Xbox) == Some(Label::Pad(Look::Xbox, PadInput::A)));
        assert!(pad_label("touchpad", Look::Xbox) == Some(Label::Pad(Look::Xbox, PadInput::Back)));
        assert!(pad_label("dpad_u", Look::Xbox).is_none() && pad_label("stick_l", Look::Xbox).is_none());
        assert_eq!(PAD_ICONS[16], "touchpad");
    }
}
