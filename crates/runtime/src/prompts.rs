//! Keyboard and mouse button prompts (docs/PC-SETTINGS.md "Button prompts"):
//! while keyboard and mouse are the device in use (`set_device`, from the pad
//! read; settings.txt `button_prompts`), the title's pad button textures --
//! `textures/common/ui/_ps4/ps4_*.ctxr` in pak0 -- are drawn as key caps of the
//! keys bound to those buttons.
//!
//! The renderer asks `substitute` at each sampled-texture lookup. A pad
//! texture is known by its contents: compared with the archive entries as the
//! title decodes them, captured when pak0 opens (`capture`). It gets the T#
//! of a key cap drawn here (GDI, 4x supersampled: a dark rounded cap, light
//! edge, the key's name in a serif face, mouse buttons as a mouse) into
//! runtime-owned guest memory as linear RGBA8 -- the renderer uploads and
//! caches it like any texture. Caps are made once per label and kept.

use crate::gpu::desc::Tsharp;
use parking_lot::Mutex;
use sotc_config::bindings::{BTN_CIRCLE, BTN_CROSS, BTN_DOWN, BTN_L1, BTN_L2, BTN_L3, BTN_LEFT, BTN_OPTIONS, BTN_R1, BTN_R2, BTN_R3, BTN_RIGHT, BTN_SQUARE, BTN_TOUCHPAD, BTN_TRIANGLE, BTN_UP};
use sotc_config::bindings::{Control, Input, Stick};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// The pad textures' archive paths begin so.
pub const PREFIX: &str = "textures/common/ui/_ps4/ps4_";
/// Key cap images: this size, linear RGBA8.
const SIZE: u32 = 256;
const CAP_BYTES: u64 = (SIZE * SIZE * 4) as u64;
/// Key caps the guest memory holds (made as needed, kept).
const SLOTS: u64 = 48;

/// The pad textures as decoded: (name, e.g. "button_cross", bytes).
static ICONS: Mutex<Vec<(String, Vec<u8>)>> = Mutex::new(Vec::new());
/// Textures looked at: (base, width, height, dfmt) -> the icon, or none.
static SEEN: Mutex<Option<HashMap<(u64, u32, u32, u8), Option<usize>>>> = Mutex::new(None);
/// Key caps made: label -> guest address.
static CAPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);
/// The caps' guest memory and the next free slot.
static POOL: Mutex<(u64, u64)> = Mutex::new((0, 0));
/// Key caps shown now.
pub static ACTIVE: AtomicBool = AtomicBool::new(false);
/// The device last used: 0 none yet, 1 pad, 2 keyboard and mouse.
static DEVICE: AtomicU8 = AtomicU8::new(0);

/// At start (before the renderer runs): the caps' guest memory.
pub fn init() {
    let size = SLOTS * CAP_BYTES;
    let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ;
    match crate::mem::MEM.write().alloc_internal(size, prot, "key-caps") {
        Ok(base) => *POOL.lock() = (base, 0),
        Err(e) => crate::warn!("prompts: no guest memory for key caps ({e:?}): the pad's prompts stay"),
    }
    update();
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

/// `ACTIVE` from the device and the setting (`button_prompts`).
pub fn update() {
    use sotc_config::settings::ButtonPrompts;
    let on = match crate::config::button_prompts() {
        ButtonPrompts::Auto => DEVICE.load(Ordering::Relaxed) == 2,
        ButtonPrompts::Controller => false,
        ButtonPrompts::Keyboard => true,
    };
    if ACTIVE.swap(on, Ordering::Relaxed) != on {
        crate::info!("prompts: {}", if on { "keys and mouse buttons" } else { "the pad's buttons" });
    }
}

/// The T# to sample in place of `t` (a pad prompt while keys are shown).
pub fn substitute(t: &Tsharp) -> Option<Tsharp> {
    // (Candidates: square 2D textures of a prompt's sizes.)
    if t.ty != crate::gpu::desc::T_2D || t.width != t.height || !(64..=512).contains(&t.width) {
        return None;
    }
    let icon = identify(t)?;
    let name = ICONS.lock().get(icon)?.0.clone();
    let label = label_for(&name)?;
    let base = cap(&label)?;
    Some(Tsharp {
        base,
        dfmt: 10,
        nfmt: if t.nfmt == 9 { 9 } else { 0 },
        width: SIZE,
        height: SIZE,
        depth: 1,
        pitch: SIZE,
        dst_sel: t.dst_sel,
        base_level: 0,
        last_level: 0,
        tiling_index: 8,
        pow2_pad: false,
        ty: crate::gpu::desc::T_2D,
        base_array: 0,
        last_array: 0,
    })
}

/// Which pad texture `t` holds (by a 64-byte window of its contents found in
/// a decoded archive entry), cached by texture.
fn identify(t: &Tsharp) -> Option<usize> {
    let key = (t.base, t.width, t.height, t.dfmt);
    if let Some(r) = SEEN.lock().get_or_insert_with(HashMap::new).get(&key) {
        return *r;
    }
    let r = match_contents(t);
    if let Some(i) = r {
        crate::info!("prompts: texture {:#x} {}x{} dfmt {} nfmt {} tiling {} levels {}..{} is the pad's {}", t.base, t.width, t.height, t.dfmt, t.nfmt, t.tiling_index, t.base_level, t.last_level, ICONS.lock()[i].0);
    } else if std::env::var_os("SOTC_PROMPTS_DEBUG").is_some() {
        crate::info!("prompts: texture {:#x} {}x{} dfmt {} nfmt {} tiling {} levels {}..{}: no pad texture", t.base, t.width, t.height, t.dfmt, t.nfmt, t.tiling_index, t.base_level, t.last_level);
    }
    SEEN.lock().get_or_insert_with(HashMap::new).insert(key, r);
    r
}

fn match_contents(t: &Tsharp) -> Option<usize> {
    let icons = ICONS.lock();
    if icons.is_empty() {
        return None;
    }
    // (Level 0's first bytes; the pad textures are mostly transparent: a
    // window with a few non-zero bytes -- 32-bit texels with one channel
    // set give one in four.)
    let (bits, _) = crate::gpu::resources::element_bits(t.dfmt);
    let level0 = (t.width as u64 * t.height as u64 * bits.max(4) as u64 / 8) as usize;
    if !crate::mem::readable(t.base, level0 as u64) {
        return None;
    }
    let data = unsafe { std::slice::from_raw_parts(t.base as *const u8, level0) };
    // (Where level 0 sits in the archive entries: found once, by a window
    // of the first texture of their size class -- 128x128 RGBA8, 64 KiB --
    // that appears in one; the entries share one header and size. Then the
    // whole of level 0 is compared: the pad textures share their dark disc,
    // which a window alone matched in all of them, run 20261101-155858.)
    let mut delta = DELTA.lock();
    let d = match *delta {
        Some(d) => d,
        None => {
            if level0 != 65536 {
                return None;
            }
            let at = (0..data.len().saturating_sub(64)).step_by(16).find(|&o| data[o..o + 64].iter().filter(|&&b| b != 0).count() >= 10)?;
            let window = &data[at..at + 64];
            let p = icons.iter().find_map(|(_, e)| e.windows(64).position(|w| w == window))?;
            let d = p as isize - at as isize;
            *delta = Some(d);
            d
        }
    };
    if d < 0 {
        return None;
    }
    icons.iter().position(|(_, e)| e.get(d as usize..d as usize + level0) == Some(data))
}

/// Where a pad texture's data starts in its archive entry, less where it
/// starts in guest memory (`match_contents`).
static DELTA: Mutex<Option<isize>> = Mutex::new(None);

/// What a cap shows.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Label {
    Text(String),
    /// A mouse with that button lit (0 left, 1 right, 2 middle); 3: no
    /// button (mouse motion); 4/5: the wheel turned up/down.
    Mouse(u8),
}

impl Label {
    fn key(&self) -> String {
        match self {
            Label::Text(s) => format!("t:{s}"),
            Label::Mouse(b) => format!("m:{b}"),
        }
    }
}

fn short(i: Input) -> Label {
    match i {
        Input::Mouse(b @ 0..=2) => Label::Mouse(b),
        Input::Mouse(b) => Label::Text(format!("M{}", b + 1)),
        Input::WheelUp => Label::Mouse(4),
        Input::WheelDown => Label::Mouse(5),
        Input::Key(k) => {
            let n = sotc_config::bindings::key_name(k);
            let s = match n.as_str() {
                "Escape" => "Esc",
                "Backspace" => "Back",
                "LShift" | "RShift" | "Shift" => "Shift",
                "LCtrl" | "RCtrl" | "Ctrl" => "Ctrl",
                "LAlt" | "RAlt" | "Alt" => "Alt",
                "Up" => "\u{2191}",
                "Down" => "\u{2193}",
                "Left" => "\u{2190}",
                "Right" => "\u{2192}",
                "PageUp" => "PgUp",
                "PageDown" => "PgDn",
                "Delete" => "Del",
                "Insert" => "Ins",
                "CapsLock" => "Caps",
                _ => return Label::Text(n.strip_prefix("Numpad").map_or(n.clone(), |d| format!("Num{d}"))),
            };
            Label::Text(s.to_string())
        }
    }
}

/// The cap for a pad texture: the first key bound to its button (in menus
/// Enter for Cross and the back key for Circle when bound), the left stick's
/// four keys, the mouse for the right stick while mouse look is on.
fn label_for(icon: &str) -> Option<Label> {
    let b = crate::input::bindings();
    let menu = crate::gpu::vk::window::pointer_mode();
    let first = |c: Control| b.inputs(c).first().copied();
    let button = |btn: u32| first(Control::Button(btn));
    let prefer = |c: Control, want: Input| b.inputs(c).iter().copied().find(|&i| i == want);
    let input = match icon {
        "button_cross" => (if menu { prefer(Control::Button(BTN_CROSS), Input::Key(0x0D)) } else { None }).or_else(|| button(BTN_CROSS)),
        "button_circle" => (if menu { first(Control::PauseBack) } else { None }).or_else(|| button(BTN_CIRCLE)),
        "button_square" => button(BTN_SQUARE),
        "button_triangle" => button(BTN_TRIANGLE),
        "l1" => button(BTN_L1),
        "l2" => button(BTN_L2),
        "l3" => button(BTN_L3),
        "r1" => button(BTN_R1),
        "r2" => button(BTN_R2),
        "r3" => button(BTN_R3),
        "dpad_u" => button(BTN_UP),
        "dpad_d" | "dpad_d_full" => button(BTN_DOWN),
        "dpad_l" => button(BTN_LEFT),
        "dpad_r" => button(BTN_RIGHT),
        "options" => (if menu { None } else { first(Control::PauseBack) }).or_else(|| button(BTN_OPTIONS)),
        "touchpad" | "share" => button(BTN_TOUCHPAD),
        "dpad_lr" | "dpad_ud" => {
            let (a, z) = if icon == "dpad_lr" { (BTN_LEFT, BTN_RIGHT) } else { (BTN_UP, BTN_DOWN) };
            let (Some(a), Some(z)) = (button(a), button(z)) else { return None };
            let (Label::Text(a), Label::Text(z)) = (short(a), short(z)) else { return None };
            return Some(Label::Text(format!("{a} {z}")));
        }
        n if n == "stick_l" || n.starts_with("wiggle_left") => {
            let keys: Vec<String> = [Stick::LUp, Stick::LLeft, Stick::LDown, Stick::LRight]
                .iter()
                .filter_map(|&s| first(Control::Stick(s)))
                .filter_map(|i| match short(i) {
                    Label::Text(t) if t.chars().count() == 1 => Some(t),
                    _ => None,
                })
                .collect();
            return Some(Label::Text(if keys.len() == 4 { keys.concat() } else { "Move".into() }));
        }
        n if n == "stick_r" || n.starts_with("wiggle_right") => {
            if crate::input::bindings().mouse_look {
                return Some(Label::Mouse(3));
            }
            first(Control::Stick(Stick::RUp))
        }
        _ => None,
    }?;
    Some(short(input))
}

/// The cap's guest address (drawn the first time).
fn cap(label: &Label) -> Option<u64> {
    let key = label.key();
    if let Some(&a) = CAPS.lock().get_or_insert_with(HashMap::new).get(&key) {
        return Some(a);
    }
    let addr = {
        let mut p = POOL.lock();
        if p.0 == 0 || p.1 >= SLOTS {
            return None;
        }
        p.1 += 1;
        p.0 + (p.1 - 1) * CAP_BYTES
    };
    let px = unsafe { draw(label) };
    unsafe { std::ptr::copy_nonoverlapping(px.as_ptr(), addr as *mut u8, px.len()) };
    crate::info!("prompts: key cap '{key}' drawn at {addr:#x}");
    CAPS.lock().get_or_insert_with(HashMap::new).insert(key, addr);
    Some(addr)
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// The cap as RGBA8 (`SIZE` square): drawn at 4x in three masks -- the cap's
/// face, its edge, the glyph -- then reduced and coloured.
unsafe fn draw(label: &Label) -> Vec<u8> {
    use windows_sys::Win32::Graphics::Gdi::*;
    const S: i32 = SIZE as i32 * 4;
    unsafe {
        let dc = CreateCompatibleDC(std::ptr::null_mut());
        let mut bmi: BITMAPINFO = std::mem::zeroed();
        bmi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
        bmi.bmiHeader.biWidth = S;
        bmi.bmiHeader.biHeight = -S;
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;
        let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
        let bmp = CreateDIBSection(dc, &bmi, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
        let old = SelectObject(dc, bmp);
        let px = bits as *mut u32;
        let n = (S * S) as usize;
        let white = 0x00FF_FFFF;
        let (m, r) = (S * 6 / 100, S * 24 / 100);
        let mut mask = |f: &dyn Fn()| -> Vec<u8> {
            std::ptr::write_bytes(px, 0, n);
            f();
            GdiFlush();
            (0..n).map(|i| (*px.add(i) >> 16) as u8).collect()
        };
        let face = mask(&|| {
            let br = CreateSolidBrush(white);
            let ob = SelectObject(dc, br);
            let op = SelectObject(dc, GetStockObject(NULL_PEN));
            RoundRect(dc, m, m, S - m, S - m, r * 2, r * 2);
            SelectObject(dc, op);
            SelectObject(dc, ob);
            DeleteObject(br);
        });
        let edge = mask(&|| {
            let pen = CreatePen(PS_SOLID, S * 3 / 100, white);
            let op = SelectObject(dc, pen);
            let ob = SelectObject(dc, GetStockObject(NULL_BRUSH));
            RoundRect(dc, m + S / 60, m + S / 60, S - m - S / 60, S - m - S / 60, r * 2, r * 2);
            SelectObject(dc, ob);
            SelectObject(dc, op);
            DeleteObject(pen);
        });
        let glyph = mask(&|| match label {
            Label::Text(t) => draw_text(dc, t, S, m),
            Label::Mouse(b) => draw_mouse(dc, *b, S),
        });
        SelectObject(dc, old);
        DeleteObject(bmp);
        DeleteDC(dc);
        // Reduce 4x4 and colour: a dark face (as the pad prompts' discs), a
        // light edge, a near-white glyph.
        let sz = SIZE as usize;
        let mut out = vec![0u8; sz * sz * 4];
        let cov = |v: &Vec<u8>, x: usize, y: usize| -> f32 {
            let mut s = 0u32;
            for dy in 0..4 {
                for dx in 0..4 {
                    s += v[(y * 4 + dy) * S as usize + x * 4 + dx] as u32;
                }
            }
            s as f32 / (16.0 * 255.0)
        };
        for y in 0..sz {
            for x in 0..sz {
                let (f, e, g) = (cov(&face, x, y), cov(&edge, x, y), cov(&glyph, x, y));
                let mut c = [34.0f32, 33.0, 31.0];
                for (k, v) in c.iter_mut().enumerate() {
                    *v += ([206.0, 203.0, 196.0][k] - *v) * e;
                    *v += ([244.0, 242.0, 236.0][k] - *v) * g;
                }
                let a = (f * 0.9).max(e).max(g);
                let o = (y * sz + x) * 4;
                out[o..o + 3].copy_from_slice(&c.map(|v| v.round() as u8));
                out[o + 3] = (a * 255.0).round() as u8;
            }
        }
        out
    }
}

/// The key's name, centred, as large as fits (a serif face as the game's).
unsafe fn draw_text(dc: windows_sys::Win32::Graphics::Gdi::HDC, text: &str, s: i32, m: i32) {
    use windows_sys::Win32::Foundation::{RECT, SIZE as WSIZE};
    use windows_sys::Win32::Graphics::Gdi::*;
    unsafe {
        SetBkMode(dc, TRANSPARENT as i32);
        SetTextColor(dc, 0x00FF_FFFF);
        let w = wide(text);
        let len = w.len() as i32 - 1;
        let room = s - 2 * m - s / 8;
        let mut height = s * 52 / 100;
        loop {
            let face = wide("Palatino Linotype");
            let font = CreateFontW(-height, 0, 0, 0, 600, 0, 0, 0, DEFAULT_CHARSET as u32, OUT_TT_PRECIS as u32, CLIP_DEFAULT_PRECIS as u32, ANTIALIASED_QUALITY as u32, (DEFAULT_PITCH | FF_ROMAN) as u32, face.as_ptr());
            let of = SelectObject(dc, font);
            let mut ext: WSIZE = std::mem::zeroed();
            GetTextExtentPoint32W(dc, w.as_ptr(), len, &mut ext);
            if ext.cx <= room || height <= s / 8 {
                let mut rc = RECT { left: 0, top: 0, right: s, bottom: s };
                DrawTextW(dc, w.as_ptr(), len, &mut rc, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
                SelectObject(dc, of);
                DeleteObject(font);
                return;
            }
            SelectObject(dc, of);
            DeleteObject(font);
            height = height * 9 / 10;
        }
    }
}

/// A mouse: its body, the buttons' split, the lit button (or the wheel and
/// an arrow for a wheel turn; none for motion).
unsafe fn draw_mouse(dc: windows_sys::Win32::Graphics::Gdi::HDC, button: u8, s: i32) {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::Graphics::Gdi::*;
    unsafe {
        let (w, h) = (s * 34 / 100, s * 52 / 100);
        let (x0, y0) = ((s - w) / 2, (s - h) / 2 + s / 40);
        let split = y0 + h * 42 / 100;
        let white = 0x00FF_FFFF;
        let pen = CreatePen(PS_SOLID, s / 36, white);
        let op = SelectObject(dc, pen);
        let ob = SelectObject(dc, GetStockObject(NULL_BRUSH));
        RoundRect(dc, x0, y0, x0 + w, y0 + h, w, w);
        MoveToEx(dc, x0, split, std::ptr::null_mut());
        LineTo(dc, x0 + w, split);
        MoveToEx(dc, s / 2, y0, std::ptr::null_mut());
        LineTo(dc, s / 2, split);
        SelectObject(dc, ob);
        // The lit button: its half of the body above the split.
        let rgn = CreateRoundRectRgn(x0, y0, x0 + w, y0 + h, w, w);
        SelectClipRgn(dc, rgn);
        let br = CreateSolidBrush(white);
        let lit = match button {
            0 => Some((x0, s / 2)),
            1 => Some((s / 2, x0 + w)),
            _ => None,
        };
        if let Some((l, r)) = lit {
            let rc = windows_sys::Win32::Foundation::RECT { left: l, top: y0, right: r, bottom: split };
            FillRect(dc, &rc, br);
        }
        SelectClipRgn(dc, std::ptr::null_mut());
        DeleteObject(rgn);
        if matches!(button, 2 | 4 | 5) {
            let (ww, wh) = (w / 6, h / 5);
            let ob = SelectObject(dc, br);
            RoundRect(dc, s / 2 - ww / 2, y0 + h / 12, s / 2 + ww / 2, y0 + h / 12 + wh, ww, ww);
            SelectObject(dc, ob);
        }
        if matches!(button, 4 | 5) {
            // (An arrow beside the mouse: up or down.)
            let (ax, ah) = (x0 + w + s / 10, s / 8);
            let (tip, base) = if button == 4 { (y0 + h / 8, y0 + h / 8 + ah) } else { (y0 + h / 8 + ah, y0 + h / 8) };
            let pts = [POINT { x: ax, y: tip }, POINT { x: ax - s / 18, y: base }, POINT { x: ax + s / 18, y: base }];
            let ob = SelectObject(dc, br);
            Polygon(dc, pts.as_ptr(), 3);
            SelectObject(dc, ob);
        }
        SelectObject(dc, op);
        DeleteObject(pen);
        DeleteObject(br);
    }
}
