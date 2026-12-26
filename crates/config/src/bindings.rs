//! Bindings (`input.txt` in the user folder): every DualShock 4 button and
//! stick direction can be driven by keys and mouse inputs, any number of them,
//! every button by a controller's buttons too (`pad.<control>`), plus the
//! mouse-look settings. Unknown names and bad values are reported and leave
//! that line's control at its default.

use crate::kv::{KvFile, split_line, strip_comment};
use std::path::Path;

pub const BTN_L3: u32 = 0x2;
pub const BTN_R3: u32 = 0x4;
pub const BTN_OPTIONS: u32 = 0x8;
pub const BTN_UP: u32 = 0x10;
pub const BTN_RIGHT: u32 = 0x20;
pub const BTN_DOWN: u32 = 0x40;
pub const BTN_LEFT: u32 = 0x80;
pub const BTN_L2: u32 = 0x100;
pub const BTN_R2: u32 = 0x200;
pub const BTN_L1: u32 = 0x400;
pub const BTN_R1: u32 = 0x800;
pub const BTN_TRIANGLE: u32 = 0x1000;
pub const BTN_CIRCLE: u32 = 0x2000;
pub const BTN_CROSS: u32 = 0x4000;
pub const BTN_SQUARE: u32 = 0x8000;
pub const BTN_TOUCHPAD: u32 = 0x100000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stick {
    LUp,
    LDown,
    LLeft,
    LRight,
    RUp,
    RDown,
    RLeft,
    RRight,
}

/// A bindable host input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Input {
    /// A Windows virtual-key code (left/right modifiers apart: 0xA0-0xA5).
    Key(u8),
    /// Mouse button bit (0 left, 1 right, 2 middle, 3/4 side buttons).
    Mouse(u8),
    WheelUp,
    WheelDown,
}

/// A controller's buttons and triggers, by where they sit on an Xbox
/// controller and what they are called there (A is a DualSense's Cross).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PadInput {
    A,
    B,
    X,
    Y,
    LB,
    RB,
    LT,
    RT,
    LS,
    RS,
    /// Menu; a PlayStation controller's Options.
    Start,
    /// View; Share or Create.
    Back,
    Up,
    Down,
    Left,
    Right,
    /// The touch surface pressed down.
    Touchpad,
    /// One more: the Xbox Series' Share, a DualSense's microphone button.
    Share,
    /// On the back: the right and left upper ones, the right and left lower ones.
    Paddle1,
    Paddle2,
    Paddle3,
    Paddle4,
}

/// Their names in input.txt, on an Xbox controller and on a PlayStation one.
pub const PAD_INPUTS: &[(PadInput, &str, &str, &str)] = &[
    (PadInput::A, "A", "A", "Cross"),
    (PadInput::B, "B", "B", "Circle"),
    (PadInput::X, "X", "X", "Square"),
    (PadInput::Y, "Y", "Y", "Triangle"),
    (PadInput::LB, "LB", "LB", "L1"),
    (PadInput::RB, "RB", "RB", "R1"),
    (PadInput::LT, "LT", "LT", "L2"),
    (PadInput::RT, "RT", "RT", "R2"),
    (PadInput::LS, "LS", "LS", "L3"),
    (PadInput::RS, "RS", "RS", "R3"),
    (PadInput::Start, "Start", "Menu", "Options"),
    (PadInput::Back, "Back", "View", "Create"),
    (PadInput::Up, "DpadUp", "D-pad Up", "D-pad Up"),
    (PadInput::Down, "DpadDown", "D-pad Down", "D-pad Down"),
    (PadInput::Left, "DpadLeft", "D-pad Left", "D-pad Left"),
    (PadInput::Right, "DpadRight", "D-pad Right", "D-pad Right"),
    (PadInput::Touchpad, "Touchpad", "Touchpad", "Touchpad"),
    (PadInput::Share, "Share", "Share", "Microphone"),
    (PadInput::Paddle1, "Paddle1", "Paddle 1", "Paddle 1"),
    (PadInput::Paddle2, "Paddle2", "Paddle 2", "Paddle 2"),
    (PadInput::Paddle3, "Paddle3", "Paddle 3", "Paddle 3"),
    (PadInput::Paddle4, "Paddle4", "Paddle 4", "Paddle 4"),
];

pub fn pad_input_name(i: PadInput) -> &'static str {
    PAD_INPUTS.iter().find(|p| p.0 == i).map_or("A", |p| p.1)
}
pub fn parse_pad_input(name: &str) -> Option<PadInput> {
    PAD_INPUTS.iter().find(|p| p.1.eq_ignore_ascii_case(name.trim())).map(|p| p.0)
}

/// The controls a controller's buttons can be given to: all but the stick
/// directions, which are the sticks', and what only keys need.
pub fn pad_control(c: Control) -> bool {
    !matches!(c, Control::Stick(_) | Control::PauseBack | Control::Walk)
}

/// What a binding drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Control {
    Button(u32),
    Stick(Stick),
    /// Left stick at half deflection while held.
    Walk,
    /// Options while playing, Circle (back) in menus.
    PauseBack,
    /// The game's photo mode (opened in play, whatever its own option).
    PhotoMode,
    /// The free camera (the game's debug camera: flies anywhere).
    FreeCamera,
    /// A screenshot into the screenshots folder.
    Screenshot,
}

pub struct ControlInfo {
    /// The name in input.txt.
    pub name: &'static str,
    pub control: Control,
    /// What a player calls it.
    pub label: &'static str,
}

const fn ci(name: &'static str, control: Control, label: &'static str) -> ControlInfo {
    ControlInfo { name, control, label }
}

/// Every bindable control, in the order it is shown in.
pub const CONTROLS: &[ControlInfo] = &[
    ci("ls_up", Control::Stick(Stick::LUp), "Move Forward"),
    ci("ls_down", Control::Stick(Stick::LDown), "Move Back"),
    ci("ls_left", Control::Stick(Stick::LLeft), "Move Left"),
    ci("ls_right", Control::Stick(Stick::LRight), "Move Right"),
    ci("walk", Control::Walk, "Walk (Hold)"),
    ci("cross", Control::Button(BTN_CROSS), "Jump, Confirm"),
    ci("square", Control::Button(BTN_SQUARE), "Attack"),
    ci("r2", Control::Button(BTN_R2), "Grab"),
    ci("r1", Control::Button(BTN_R1), "Aim"),
    ci("triangle", Control::Button(BTN_TRIANGLE), "Call and Ride Agro"),
    ci("circle", Control::Button(BTN_CIRCLE), "Roll, Back"),
    ci("l1", Control::Button(BTN_L1), "Focus Camera"),
    ci("l2", Control::Button(BTN_L2), "Look at Colossus"),
    ci("r3", Control::Button(BTN_R3), "Right Stick (Press)"),
    ci("l3", Control::Button(BTN_L3), "Left Stick (Press)"),
    ci("up", Control::Button(BTN_UP), "Put Weapon Away"),
    ci("down", Control::Button(BTN_DOWN), "D-pad Down"),
    ci("left", Control::Button(BTN_LEFT), "Bow"),
    ci("right", Control::Button(BTN_RIGHT), "Sword"),
    ci("rs_up", Control::Stick(Stick::RUp), "Camera Up"),
    ci("rs_down", Control::Stick(Stick::RDown), "Camera Down"),
    ci("rs_left", Control::Stick(Stick::RLeft), "Camera Left"),
    ci("rs_right", Control::Stick(Stick::RRight), "Camera Right"),
    ci("pause_back", Control::PauseBack, "Pause, Back"),
    ci("options", Control::Button(BTN_OPTIONS), "Pause Menu"),
    ci("touchpad", Control::Button(BTN_TOUCHPAD), "World Map"),
    ci("photo_mode", Control::PhotoMode, "Photo Mode"),
    ci("free_camera", Control::FreeCamera, "Free Camera"),
    ci("screenshot", Control::Screenshot, "Screenshot"),
];

/// The commented file written on first use (also the defaults). (Its notes are short, without colons and semicolons, as the menus' texts.)
pub const DEFAULTS: &str = "\
# Shadow of the Colossus, the PC port. The game's PC menu and the launcher change all of this too.
# What is changed here counts from the next start on. Without this file the defaults come back.
#
# Each control has one or more keys, with commas between them, or none. The controls are the PS4 controller's.
# ls is the left stick, rs the right one. walk halves the left stick. pause_back is Options in play and Circle in menus.
# Keys are A-Z, 0-9, F1-F24, Space, Enter, Escape, Tab, Backspace, LShift, RShift, LCtrl, RCtrl, LAlt, RAlt, Up, Down,
# Left, Right, Insert, Delete, Home, End, PageUp, PageDown, Numpad0-Numpad9, Minus, Equals, LBracket, RBracket,
# Semicolon, Quote, Comma, Period, Slash, Backslash, Grave, CapsLock, and vkXX for any other by its code.
# The mouse has MouseLeft, MouseRight, MouseMiddle, Mouse4, Mouse5, WheelUp and WheelDown.

ls_up = W
ls_down = S
ls_left = A
ls_right = D
walk = LCtrl
cross = Space, Enter
# Hold to raise the sword, press again to stab
square = MouseLeft, F
r2 = LShift, Mouse4
r1 = MouseRight, Q
# Agro
triangle = E
circle = C, Backspace
l1 = R, MouseMiddle
l2 = V, Mouse5
r3 = X
l3 = B
up = Up, 1
down = Down, P
left = Left, 2
right = Right, 3
rs_up = I
rs_down = K
rs_left = J
rs_right = L
pause_back = Escape
options = Tab
# The world map
touchpad = M
photo_mode = F10
free_camera = F9
screenshot = F12

# The mouse turns the camera as it moves, without acceleration or smoothing
mouse_look = on
mouse_sensitivity_x = 1.0
# Up and down, same or a number of its own
mouse_sensitivity_y = same
mouse_invert_x = off
mouse_invert_y = off
# Lets the mouse out of the window
release_mouse = F1
# In menus the left button selects, the right one goes back
menu_mouse = on

# The controller's buttons, by where they are on an Xbox controller, so A is Cross. They are A, B, X, Y, LB, RB, LT, RT,
# LS, RS, Start, Back, DpadUp, DpadDown, DpadLeft, DpadRight, Touchpad, Share and Paddle1 to Paddle4.
pad.cross = A
pad.square = X
pad.r2 = RT
pad.r1 = RB
pad.triangle = Y
pad.circle = B
pad.l1 = LB
pad.l2 = LT
pad.r3 = RS
pad.l3 = LS
pad.up = DpadUp
pad.down = DpadDown
pad.left = DpadLeft
pad.right = DpadRight
pad.options = Start
pad.touchpad = Touchpad, Back
pad.photo_mode = none
pad.free_camera = none
pad.screenshot = none
# Percent
vibration = 100
# How far a worn stick may rest from its middle, 0 to 50 percent
stick_dead_zone = 0
";

/// Named keys: (name, virtual-key code). The first name of a code is the
/// one written back.
const NAMED_KEYS: &[(&str, u8)] = &[
    ("Space", 0x20),
    ("Enter", 0x0D),
    ("Return", 0x0D),
    ("Escape", 0x1B),
    ("Esc", 0x1B),
    ("Tab", 0x09),
    ("Backspace", 0x08),
    ("Shift", 0x10),
    ("LShift", 0xA0),
    ("RShift", 0xA1),
    ("Ctrl", 0x11),
    ("Control", 0x11),
    ("LCtrl", 0xA2),
    ("RCtrl", 0xA3),
    ("Alt", 0x12),
    ("LAlt", 0xA4),
    ("RAlt", 0xA5),
    ("Up", 0x26),
    ("Down", 0x28),
    ("Left", 0x25),
    ("Right", 0x27),
    ("Insert", 0x2D),
    ("Delete", 0x2E),
    ("Home", 0x24),
    ("End", 0x23),
    ("PageUp", 0x21),
    ("PageDown", 0x22),
    ("Minus", 0xBD),
    ("Equals", 0xBB),
    ("LBracket", 0xDB),
    ("RBracket", 0xDD),
    ("Semicolon", 0xBA),
    ("Quote", 0xDE),
    ("Comma", 0xBC),
    ("Period", 0xBE),
    ("Slash", 0xBF),
    ("Backslash", 0xDC),
    ("Grave", 0xC0),
    ("CapsLock", 0x14),
    ("NumpadMultiply", 0x6A),
    ("NumpadAdd", 0x6B),
    ("NumpadSubtract", 0x6D),
    ("NumpadDecimal", 0x6E),
    ("NumpadDivide", 0x6F),
    ("NumLock", 0x90),
    ("ScrollLock", 0x91),
    ("Pause", 0x13),
    ("PrintScreen", 0x2C),
    ("LWin", 0x5B),
    ("RWin", 0x5C),
    ("Menu", 0x5D),
    ("Oem102", 0xE2),
];

const MOUSE_NAMES: [&str; 5] = ["MouseLeft", "MouseRight", "MouseMiddle", "Mouse4", "Mouse5"];

/// The virtual-key code of a key name (case-insensitive).
pub fn key_code(name: &str) -> Option<u8> {
    let n = name.trim().to_ascii_lowercase();
    let b = n.as_bytes();
    if b.len() == 1 && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit()) {
        return Some(b[0].to_ascii_uppercase());
    }
    if let Some(f) = n.strip_prefix('f').and_then(|d| d.parse::<u8>().ok()).filter(|f| (1..=24).contains(f)) {
        return Some(0x6F + f);
    }
    if let Some(d) = n.strip_prefix("numpad").and_then(|d| d.parse::<u8>().ok()).filter(|d| *d <= 9) {
        return Some(0x60 + d);
    }
    if let Some(h) = n.strip_prefix("vk").and_then(|h| u8::from_str_radix(h, 16).ok()).filter(|&v| v != 0) {
        return Some(h);
    }
    NAMED_KEYS.iter().find(|(k, _)| k.eq_ignore_ascii_case(&n)).map(|&(_, v)| v)
}

/// The virtual-key code of a key by where it sits (USB's number for it, as SDL gives it). `letter`: what is written on it on the player's own keyboard, for those that move
/// from one layout to another; signs go by a US keyboard's.
pub fn code_of(key: u16, letter: Option<char>) -> Option<u8> {
    const SIGNS: [(u16, u8); 12] = [(45, 0xBD), (46, 0xBB), (47, 0xDB), (48, 0xDD), (49, 0xDC), (51, 0xBA), (52, 0xDE), (53, 0xC0), (54, 0xBC), (55, 0xBE), (56, 0xBF), (100, 0xE2)];
    const REST: [(u16, u8); 32] = [
        (40, 0x0D), (41, 0x1B), (42, 0x08), (43, 0x09), (44, 0x20), (57, 0x14), (70, 0x2C), (71, 0x91), (72, 0x13), (73, 0x2D), (74, 0x24), (75, 0x21), (76, 0x2E), (77, 0x23), (78, 0x22), (79, 0x27),
        (80, 0x25), (81, 0x28), (82, 0x26), (83, 0x90), (84, 0x6F), (85, 0x6A), (86, 0x6D), (87, 0x6B), (88, 0x0D), (98, 0x60), (99, 0x6E), (101, 0x5D), (224, 0xA2), (225, 0xA0), (226, 0xA4), (227, 0x5B),
    ];
    Some(match key {
        4..=29 => letter.filter(char::is_ascii_alphabetic).map_or(b'A' + (key - 4) as u8, |c| c.to_ascii_uppercase() as u8),
        30..=38 => b'1' + (key - 30) as u8,
        39 => b'0',
        58..=69 => 0x70 + (key - 58) as u8,
        89..=97 => 0x61 + (key - 89) as u8,
        104..=115 => 0x7C + (key - 104) as u8,
        228 => 0xA3,
        229 => 0xA1,
        230 => 0xA5,
        231 => 0x5C,
        // (A letter where a US keyboard has a sign: M on a French one.)
        _ if SIGNS.iter().any(|s| s.0 == key) && letter.is_some_and(|c| c.is_ascii_alphabetic()) => letter?.to_ascii_uppercase() as u8,
        _ => SIGNS.iter().chain(&REST).find(|k| k.0 == key)?.1,
    })
}

/// The input.txt name of a key.
pub fn key_name(vk: u8) -> String {
    match vk {
        b'A'..=b'Z' | b'0'..=b'9' => (vk as char).to_string(),
        0x70..=0x87 => format!("F{}", vk - 0x6F),
        0x60..=0x69 => format!("Numpad{}", vk - 0x60),
        _ => match NAMED_KEYS.iter().find(|(_, v)| *v == vk) {
            Some((k, _)) => k.to_string(),
            None => format!("vk{vk:02X}"),
        },
    }
}

pub fn parse_input(name: &str) -> Option<Input> {
    let n = name.trim();
    if let Some(i) = MOUSE_NAMES.iter().position(|m| m.eq_ignore_ascii_case(n)) {
        return Some(Input::Mouse(i as u8));
    }
    if n.eq_ignore_ascii_case("wheelup") {
        return Some(Input::WheelUp);
    }
    if n.eq_ignore_ascii_case("wheeldown") {
        return Some(Input::WheelDown);
    }
    key_code(n).map(Input::Key)
}

/// The input.txt name of an input.
pub fn input_name(i: Input) -> String {
    match i {
        Input::Key(k) => key_name(k),
        Input::Mouse(b) => MOUSE_NAMES.get(b as usize).copied().unwrap_or("MouseLeft").to_string(),
        Input::WheelUp => "WheelUp".into(),
        Input::WheelDown => "WheelDown".into(),
    }
}

/// What stands on one of the keys that carry other signs on other keyboards, by the system that knows the player's; set once by whoever shows keys.
pub static SIGN: std::sync::OnceLock<fn(u8) -> Option<char>> = std::sync::OnceLock::new();

/// Which key the player's keyboard has where a US one has a letter (both by their codes, A is 0x41); set once, as `SIGN`, before anything asks for the defaults.
pub static PLACE: std::sync::OnceLock<fn(u8) -> Option<u8>> = std::sync::OnceLock::new();

/// The scan codes of a US keyboard's letters, A to Z, for whoever asks the system what sits there.
pub const LETTER_PLACES: [u8; 26] =
    [0x1E, 0x30, 0x2E, 0x20, 0x12, 0x21, 0x22, 0x23, 0x17, 0x24, 0x25, 0x26, 0x32, 0x31, 0x18, 0x19, 0x10, 0x13, 0x1F, 0x14, 0x16, 0x2F, 0x11, 0x2D, 0x15, 0x2C];

/// `DEFAULTS` for the player's own keyboard: the keys stay where they are, whatever is written on them. (W, A, S and D are Z, Q, S and D on a French keyboard.)
pub fn defaults() -> &'static str {
    static OURS: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    OURS.get_or_init(|| by_place(DEFAULTS, |k| PLACE.get().and_then(|f| f(k))))
}

/// The default keys with each letter replaced by what `there` has in its place. (M, the map's, keeps its letter where a sign has its place and no other default the letter.)
fn by_place(text: &str, there: impl Fn(u8) -> Option<u8>) -> String {
    let there = |k: u8| there(k).unwrap_or(k);
    let letter = |t: &str| t.trim().bytes().next().filter(|c| t.trim().len() == 1 && c.is_ascii_uppercase());
    let of_keys = |l: &str| !l.starts_with(['#', ' ']) && l.split_once('=').is_some_and(|(n, _)| CONTROLS.iter().any(|c| c.name == n.trim()));
    let taken: Vec<u8> = text.lines().filter(|l| of_keys(l)).flat_map(|l| l.split_once('=').map_or("", |x| x.1).split(',')).filter_map(letter).filter(|k| *k != b'M').map(there).collect();
    let line = |l: &str| {
        let Some((n, v)) = l.split_once('=').filter(|_| of_keys(l)) else { return l.to_string() };
        let keys = v.split(',').map(|t| match letter(t) {
            Some(b'M') if !there(b'M').is_ascii_uppercase() && !taken.contains(&b'M') => "M".into(),
            Some(k) => key_name(there(k)),
            None => t.trim().to_string(),
        });
        format!("{n}= {}", keys.collect::<Vec<_>>().join(", "))
    };
    text.lines().map(|l| line(l) + "\n").collect()
}

/// How an input is shown.
pub fn input_label(i: Input) -> String {
    let n = input_name(i);
    if let Input::Key(k @ (0xBA..=0xC0 | 0xDB..=0xDF | 0xE2)) = i {
        if let Some(c) = SIGN.get().and_then(|f| f(k)).filter(|c| !c.is_control() && !c.is_whitespace()) {
            return c.to_uppercase().collect();
        }
    }
    if let Some(d) = n.strip_prefix("Numpad").filter(|d| d.len() == 1) {
        return format!("Numpad {d}");
    }
    let fixed = [
        ("Escape", "Esc"),
        ("ScrollLock", "Scroll Lock"),
        ("Menu", "Menu Key"),
        ("LShift", "Left Shift"),
        ("RShift", "Right Shift"),
        ("LCtrl", "Left Ctrl"),
        ("RCtrl", "Right Ctrl"),
        ("LAlt", "Left Alt"),
        ("RAlt", "Right Alt"),
        ("MouseLeft", "Left Mouse Button"),
        ("MouseRight", "Right Mouse Button"),
        ("MouseMiddle", "Middle Mouse Button"),
        ("Mouse4", "Mouse Button 4"),
        ("Mouse5", "Mouse Button 5"),
        ("WheelUp", "Wheel Up"),
        ("WheelDown", "Wheel Down"),
        ("PageUp", "Page Up"),
        ("PageDown", "Page Down"),
        ("CapsLock", "Caps Lock"),
        ("NumLock", "Num Lock"),
        ("PrintScreen", "Print Screen"),
        ("NumpadMultiply", "Numpad *"),
        ("NumpadAdd", "Numpad +"),
        ("NumpadSubtract", "Numpad -"),
        ("NumpadDecimal", "Numpad ."),
        ("NumpadDivide", "Numpad /"),
        ("Up", "Up Arrow"),
        ("Down", "Down Arrow"),
        ("Left", "Left Arrow"),
        ("Right", "Right Arrow"),
        ("Grave", "`"),
    ];
    fixed.iter().find(|(k, _)| *k == n).map(|(_, v)| v.to_string()).unwrap_or(n)
}

pub fn control_info(c: Control) -> Option<&'static ControlInfo> {
    CONTROLS.iter().find(|i| i.control == c)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bindings {
    /// Every control of CONTROLS, in that order, with its inputs.
    pub map: Vec<(Control, Vec<Input>)>,
    /// Those of them a controller's buttons can be given to, with theirs.
    pub pad: Vec<(Control, Vec<PadInput>)>,
    /// Of a controller's vibration, and of a stick's way (%).
    pub vibration: u8,
    pub dead_zone: u8,
    pub mouse_look: bool,
    pub sensitivity_x: f32,
    /// (As the other one while `same`.)
    pub sensitivity_y: f32,
    pub same: bool,
    pub invert_x: bool,
    pub invert_y: bool,
    pub release_key: u8,
    pub menu_mouse: bool,
}

fn flag(v: &str) -> Option<bool> {
    match v.to_ascii_lowercase().as_str() {
        "on" | "true" | "yes" | "1" => Some(true),
        "off" | "false" | "no" | "0" => Some(false),
        _ => None,
    }
}

fn on_off(b: bool) -> &'static str {
    if b { "on" } else { "off" }
}

impl Default for Bindings {
    fn default() -> Self {
        Bindings::parse(defaults(), None).0
    }
}

impl Bindings {
    /// The bindings of a file's text over `base` (the defaults if None): a
    /// binding line replaces that control's inputs. Returns a message per
    /// line that could not be used.
    pub fn parse(text: &str, base: Option<&Bindings>) -> (Bindings, Vec<String>) {
        let mut b = match base {
            Some(b) => b.clone(),
            None => Bindings {
                map: CONTROLS.iter().map(|c| (c.control, Vec::new())).collect(),
                pad: CONTROLS.iter().filter(|c| pad_control(c.control)).map(|c| (c.control, Vec::new())).collect(),
                vibration: 100,
                dead_zone: 0,
                mouse_look: true,
                sensitivity_x: 1.0,
                sensitivity_y: 1.0,
                same: true,
                invert_x: false,
                invert_y: false,
                release_key: 0x70,
                menu_mouse: true,
            },
        };
        let mut errs = Vec::new();
        for raw in text.lines() {
            let Some((k, v)) = split_line(raw) else { continue };
            let v = strip_comment(v);
            let line = raw.trim();
            let sens = |v: &str| v.parse::<f32>().ok().filter(|x| x.is_finite() && *x > 0.0 && *x <= 100.0);
            match k.as_str() {
                "mouse_look" | "mouse_invert_x" | "mouse_invert_y" | "menu_mouse" => match flag(v) {
                    Some(f) => match k.as_str() {
                        "mouse_look" => b.mouse_look = f,
                        "mouse_invert_x" => b.invert_x = f,
                        "mouse_invert_y" => b.invert_y = f,
                        _ => b.menu_mouse = f,
                    },
                    None => errs.push(format!("input.txt: '{line}': want on or off")),
                },
                "mouse_sensitivity_y" if v.eq_ignore_ascii_case("same") => b.same = true,
                // (The single setting of earlier versions sets both axes.)
                "mouse_sensitivity" | "mouse_sensitivity_x" | "mouse_sensitivity_y" => match sens(v) {
                    Some(x) => match k.as_str() {
                        "mouse_sensitivity_x" => b.sensitivity_x = x,
                        "mouse_sensitivity_y" => (b.sensitivity_y, b.same) = (x, false),
                        _ => (b.sensitivity_x, b.same) = (x, true),
                    },
                    None => errs.push(format!("input.txt: '{line}': want a number above 0 (up to 100)")),
                },
                "vibration" | "stick_dead_zone" => match v.trim_end_matches('%').trim().parse::<u8>().ok().filter(|x| *x <= if k == "vibration" { 100 } else { 50 }) {
                    Some(x) if k == "vibration" => b.vibration = x,
                    Some(x) => b.dead_zone = x,
                    None => errs.push(format!("input.txt: '{line}': want a percentage (vibration 0 to 100, stick_dead_zone 0 to 50)")),
                },
                _ if k.starts_with("pad.") => {
                    let Some(e) = CONTROLS.iter().find(|c| c.name == &k[4..]).and_then(|c| b.pad.iter_mut().find(|p| p.0 == c.control)) else {
                        errs.push(format!("input.txt: '{line}': unknown control '{k}'"));
                        continue;
                    };
                    let mut l = Vec::new();
                    let names = v.split(',').map(str::trim).filter(|n| !n.is_empty() && !n.eq_ignore_ascii_case("none"));
                    match names.map(|n| parse_pad_input(n).ok_or(n)).collect::<Result<Vec<_>, _>>() {
                        Ok(all) => {
                            all.into_iter().for_each(|i| if !l.contains(&i) { l.push(i) });
                            e.1 = l;
                        }
                        Err(n) => errs.push(format!("input.txt: '{line}': unknown controller button '{n}'")),
                    }
                }
                "release_mouse" => match key_code(v) {
                    Some(c) => b.release_key = c,
                    None => errs.push(format!("input.txt: '{line}': unknown key '{v}'")),
                },
                _ => {
                    let Some(info) = CONTROLS.iter().find(|c| c.name == k) else {
                        errs.push(format!("input.txt: '{line}': unknown control '{k}'"));
                        continue;
                    };
                    let mut inputs = Vec::new();
                    let mut ok = true;
                    if !v.eq_ignore_ascii_case("none") {
                        for name in v.split(',').map(str::trim).filter(|n| !n.is_empty()) {
                            match parse_input(name) {
                                Some(i) if !inputs.contains(&i) => inputs.push(i),
                                Some(_) => {}
                                None => {
                                    errs.push(format!("input.txt: '{line}': unknown input '{name}'"));
                                    ok = false;
                                }
                            }
                        }
                    }
                    if ok {
                        if let Some(e) = b.map.iter_mut().find(|(c, _)| *c == info.control) {
                            e.1 = inputs;
                        }
                    }
                }
            }
        }
        if b.same {
            b.sensitivity_y = b.sensitivity_x;
        }
        (b, errs)
    }

    /// The bindings in `path` (the defaults if there is none) and what in it wasn't understood. `Err`: it is there and can't be read now, and must not be written over.
    pub fn load(path: &Path) -> std::io::Result<(Bindings, Vec<String>)> {
        let defaults = Bindings::default();
        Ok(match crate::files::read_text(path)? {
            Some(t) => Bindings::parse(&t, Some(&defaults)),
            None => (defaults, Vec::new()),
        })
    }

    pub fn inputs(&self, c: Control) -> &[Input] {
        self.map.iter().find(|(x, _)| *x == c).map(|(_, v)| v.as_slice()).unwrap_or(&[])
    }

    /// Sets input `slot` (0 or 1) of a control; None clears it. Slots past
    /// the end append.
    pub fn set_slot(&mut self, c: Control, slot: usize, input: Option<Input>) {
        let Some(e) = self.map.iter_mut().find(|(x, _)| *x == c) else { return };
        match input {
            Some(i) => {
                e.1.retain(|x| *x != i);
                if slot < e.1.len() {
                    e.1[slot] = i;
                } else {
                    e.1.push(i);
                }
            }
            None => {
                if slot < e.1.len() {
                    e.1.remove(slot);
                }
            }
        }
    }

    pub fn pad_inputs(&self, c: Control) -> &[PadInput] {
        self.pad.iter().find(|(x, _)| *x == c).map(|(_, v)| v.as_slice()).unwrap_or(&[])
    }

    /// A controller's button is the control's from now on, alone; no other
    /// control keeps it. (None: the control has none.)
    pub fn set_pad(&mut self, c: Control, input: Option<PadInput>) {
        for (x, v) in self.pad.iter_mut() {
            if *x == c {
                *v = input.into_iter().collect();
            } else if let Some(i) = input {
                v.retain(|y| *y != i);
            }
        }
    }

    /// Removes an input from every control except `keep`.
    pub fn unbind_elsewhere(&mut self, i: Input, keep: Control) {
        for (c, v) in self.map.iter_mut() {
            if *c != keep {
                v.retain(|x| *x != i);
            }
        }
    }

    /// The controls an input is bound to.
    pub fn bound_to(&self, i: Input) -> Vec<Control> {
        self.map.iter().filter(|(_, v)| v.contains(&i)).map(|(c, _)| *c).collect()
    }

    /// Inputs bound to more than one control.
    pub fn conflicts(&self) -> Vec<(Input, Vec<Control>)> {
        let mut out: Vec<(Input, Vec<Control>)> = Vec::new();
        for (_, v) in &self.map {
            for &i in v {
                if out.iter().any(|(x, _)| *x == i) {
                    continue;
                }
                let cs = self.bound_to(i);
                if cs.len() > 1 {
                    out.push((i, cs));
                }
            }
        }
        out
    }

    /// Writes every binding and mouse setting into `f` (other lines kept).
    pub fn store(&self, f: &mut KvFile) {
        for info in CONTROLS {
            let v = self.inputs(info.control);
            let text = if v.is_empty() { "none".to_string() } else { v.iter().map(|&i| input_name(i)).collect::<Vec<_>>().join(", ") };
            f.set(info.name, &text);
        }
        for info in CONTROLS.iter().filter(|c| pad_control(c.control)) {
            let v = self.pad_inputs(info.control);
            let text = if v.is_empty() { "none".to_string() } else { v.iter().map(|&i| pad_input_name(i)).collect::<Vec<_>>().join(", ") };
            f.set(&format!("pad.{}", info.name), &text);
        }
        f.set("vibration", &self.vibration.to_string());
        f.set("stick_dead_zone", &self.dead_zone.to_string());
        f.set("mouse_look", on_off(self.mouse_look));
        f.remove("mouse_sensitivity");
        f.set("mouse_sensitivity_x", &format!("{}", self.sensitivity_x));
        f.set("mouse_sensitivity_y", &if self.same { "same".to_string() } else { format!("{}", self.sensitivity_y) });
        f.set("mouse_invert_x", on_off(self.invert_x));
        f.set("mouse_invert_y", on_off(self.invert_y));
        f.set("release_mouse", &key_name(self.release_key));
        f.set("menu_mouse", on_off(self.menu_mouse));
    }

    /// Saves into `path`, keeping the file's comments (the commented
    /// defaults for a new file).
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut f = KvFile::load(path)?;
        if f.entries().next().is_none() {
            f = KvFile::parse(defaults());
        }
        self.store(&mut f);
        f.save(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_parse_cleanly() {
        assert!(DEFAULTS.lines().filter(|l| l.starts_with('#')).all(|l| !l.contains([':', ';'])));
        assert!(CONTROLS.iter().all(|c| !c.label.contains([':', ';']) && c.label.len() <= 19));
        let (b, errs) = Bindings::parse(DEFAULTS, None);
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(b.map.len(), CONTROLS.len());
        assert!(b.map.iter().all(|(_, v)| !v.is_empty() && v.len() <= 2), "every control has one or two default inputs");
        assert_eq!(b.inputs(Control::Button(BTN_CROSS)), &[Input::Key(0x20), Input::Key(0x0D)]);
        assert_eq!(b.inputs(Control::Button(BTN_SQUARE)), &[Input::Mouse(0), Input::Key(b'F')]);
        assert_eq!(b.inputs(Control::Button(BTN_R2)), &[Input::Key(0xA0), Input::Mouse(3)]);
        assert_eq!(b.inputs(Control::Button(BTN_TRIANGLE)), &[Input::Key(b'E')]);
        assert!(b.mouse_look && b.menu_mouse);
        assert_eq!(b.release_key, 0x70);
        assert!(b.conflicts().is_empty(), "{:?}", b.conflicts());
    }

    #[test]
    fn default_keys_stay_in_their_places() {
        let on = |pairs: &'static [(u8, u8)]| by_place(DEFAULTS, move |k| pairs.iter().find(|p| p.0 == k).map(|p| p.1));
        assert_eq!(on(&[]), DEFAULTS);
        let keys = |t: &str, name: &str| t.lines().find_map(|l| l.strip_prefix(name)?.strip_prefix(" = ").map(str::to_string)).unwrap();
        let clean = |t: &str| {
            let (b, errs) = Bindings::parse(t, None);
            assert!(errs.is_empty(), "{errs:?}");
            let all: Vec<_> = b.map.iter().flat_map(|c| &c.1).collect();
            assert_eq!(all.iter().collect::<std::collections::HashSet<_>>().len(), all.len(), "a key twice");
        };
        // A French keyboard: A and Q, Z and W changed places, a comma where M is; M itself is elsewhere.
        let french = on(&[(b'Q', b'A'), (b'W', b'Z'), (b'A', b'Q'), (b'Z', b'W'), (b'M', 0xBC)]);
        clean(&french);
        assert_eq!(["ls_up", "ls_left", "ls_down", "ls_right", "r1", "touchpad", "pad.cross", "cross"].map(|n| keys(&french, n)), ["Z", "Q", "S", "D", "MouseRight, A", "M", "A", "Space, Enter"]);
        // Dvorak: a comma where W is.
        let dvorak = on(&[
            (b'Q', 0xDE), (b'W', 0xBC), (b'E', 0xBE), (b'R', b'P'), (b'I', b'C'), (b'P', b'L'), (b'S', b'O'), (b'D', b'E'), (b'F', b'U'), (b'J', b'H'), (b'K', b'T'), (b'L', b'N'),
            (b'X', b'Q'), (b'C', b'J'), (b'V', b'K'), (b'B', b'X'),
        ]);
        clean(&dvorak);
        assert_eq!(["ls_up", "ls_left", "ls_down", "ls_right", "touchpad"].map(|n| keys(&dvorak, n)), ["Comma", "A", "O", "E", "M"]);
    }

    #[test]
    fn user_lines_override_defaults() {
        let d = Bindings::default();
        let (b, errs) = Bindings::parse("triangle = Space, MouseRight\ncircle = none\nmouse_sensitivity = 2.5 # faster\nmouse_sensitivity_y = 0.5\nmouse_invert_y = on\njump = Space\ncross = Hyper\n", Some(&d));
        assert_eq!(errs.len(), 2, "{errs:?}");
        assert_eq!(b.inputs(Control::Button(BTN_TRIANGLE)), &[Input::Key(0x20), Input::Mouse(1)]);
        assert!(b.inputs(Control::Button(BTN_CIRCLE)).is_empty());
        // (A bad line keeps the control's previous inputs.)
        assert_eq!(b.inputs(Control::Button(BTN_CROSS)), d.inputs(Control::Button(BTN_CROSS)));
        assert_eq!((b.sensitivity_x, b.sensitivity_y, b.same), (2.5, 0.5, false));
        assert!(b.invert_y && !b.invert_x);
        // (Up and down as fast as sideways, until it has a number of its own; also when only the other one changes.)
        let of = |text: &str, base: &Bindings| Bindings::parse(text, Some(base)).0;
        assert_eq!((of("mouse_sensitivity_x = 3", &d).sensitivity_y, of("mouse_sensitivity = 3", &b).sensitivity_y, of("mouse_sensitivity_x = 3", &b).sensitivity_y), (3.0, 3.0, 0.5));
        assert_eq!(of("mouse_sensitivity_y = same", &b).sensitivity_y, 2.5);
        let c = b.conflicts();
        assert_eq!(
            c,
            vec![
                (Input::Key(0x20), vec![Control::Button(BTN_CROSS), Control::Button(BTN_TRIANGLE)]),
                (Input::Mouse(1), vec![Control::Button(BTN_R1), Control::Button(BTN_TRIANGLE)]),
            ]
        );
    }

    #[test]
    fn slots_and_store_round_trip() {
        let mut b = Bindings::default();
        let jump = Control::Button(BTN_CROSS);
        b.set_slot(jump, 1, Some(Input::WheelUp));
        assert_eq!(b.inputs(jump), &[Input::Key(0x20), Input::WheelUp]);
        b.set_slot(jump, 0, Some(Input::Key(0x5B)));
        assert_eq!(b.inputs(jump), &[Input::Key(0x5B), Input::WheelUp]);
        b.set_slot(Control::Button(BTN_SQUARE), 0, Some(Input::Key(0x5B)));
        assert_eq!(b.bound_to(Input::Key(0x5B)).len(), 2);
        b.unbind_elsewhere(Input::Key(0x5B), jump);
        assert_eq!(b.bound_to(Input::Key(0x5B)), vec![jump]);
        b.set_slot(jump, 0, None);
        assert_eq!(b.inputs(jump), &[Input::WheelUp]);
        (b.sensitivity_x, b.sensitivity_y) = (1.75, 1.75);
        b.release_key = 0x7A;
        let mut f = KvFile::parse("# mine\nmouse_sensitivity = 3\ncircle = E\n");
        b.store(&mut f);
        assert!(f.text().starts_with("# mine\r\n"));
        assert_eq!(f.get("mouse_sensitivity"), None);
        let (back, errs) = Bindings::parse(&f.text(), None);
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(back, b);
    }

    #[test]
    fn controllers_have_buttons_of_their_own() {
        let mut b = Bindings::default();
        assert_eq!(b.pad_inputs(Control::Button(BTN_CROSS)), &[PadInput::A]);
        assert_eq!(b.pad_inputs(Control::Button(BTN_TOUCHPAD)), &[PadInput::Touchpad, PadInput::Back]);
        assert!(b.pad_inputs(Control::Stick(Stick::LUp)).is_empty());
        assert_eq!((b.vibration, b.dead_zone), (100, 0));
        // Every button and trigger but the extra ones does something, and none of them two things.
        for &(i, ..) in &PAD_INPUTS[..17] {
            assert_eq!(b.pad.iter().filter(|p| p.1.contains(&i)).count(), 1, "{i:?}");
        }
        b.set_pad(Control::Button(BTN_R2), Some(PadInput::LB));
        assert_eq!(b.pad_inputs(Control::Button(BTN_R2)), &[PadInput::LB]);
        assert!(b.pad_inputs(Control::Button(BTN_L1)).is_empty());
        let mut f = KvFile::parse(DEFAULTS);
        b.store(&mut f);
        let (back, errs) = Bindings::parse(&f.text(), None);
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(back, b);
        // An older file has no such lines: the defaults hold. A wrong one leaves its control alone.
        let (c, errs) = Bindings::parse("cross = E\npad.cross = Q\npad.ls_up = A\nvibration = 40\nstick_dead_zone = 60\n", Some(&Bindings::default()));
        assert_eq!(errs.len(), 3, "{errs:?}");
        assert_eq!((c.pad_inputs(Control::Button(BTN_CROSS)), c.vibration, c.dead_zone), (&[PadInput::A][..], 40, 0));
    }

    #[test]
    fn key_names_round_trip() {
        assert_eq!(key_code("a"), Some(b'A'));
        assert_eq!(key_code("F12"), Some(0x7B));
        assert_eq!(key_code("numpad5"), Some(0x65));
        assert_eq!(key_code("LCtrl"), Some(0xA2));
        assert_eq!(key_code("esc"), Some(0x1B));
        assert_eq!(key_code("vk5b"), Some(0x5B));
        assert_eq!(key_code("nope"), None);
        for vk in 1..=255u8 {
            assert_eq!(key_code(&key_name(vk)), Some(vk), "vk {vk:#x} -> {}", key_name(vk));
        }
        for i in [Input::Mouse(0), Input::Mouse(4), Input::WheelUp, Input::WheelDown, Input::Key(0x20)] {
            assert_eq!(parse_input(&input_name(i)), Some(i));
        }
        assert_eq!((input_label(Input::Key(0xA0)), input_label(Input::Key(0x1B))), ("Left Shift".into(), "Esc".into()));
    }

    #[test]
    fn a_key_is_known_by_its_place() {
        assert_eq!((code_of(26, None), code_of(26, Some('z')), code_of(30, Some('&'))), (Some(b'W'), Some(b'Z'), Some(b'1')));
        assert_eq!((code_of(225, None), code_of(58, None), code_of(82, None), code_of(51, Some('m')), code_of(51, Some('\u{f6}'))), (Some(0xA0), Some(0x70), Some(0x26), Some(b'M'), Some(0xBA)));
        // Every key there is a name for is somewhere on the keyboard, but the few no keyboard sends.
        let all: Vec<u8> = (0..=231).filter_map(|k| code_of(k, None)).collect();
        for &(name, vk) in NAMED_KEYS {
            assert!(all.contains(&vk) || matches!(vk, 0x10..=0x12), "{name}");
        }
    }
}
