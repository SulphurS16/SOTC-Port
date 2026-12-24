//! What the console's system asks or says over the game's picture -- the list of saves, a question, a message -- in the picture itself, in the manner of the game's own menus: a
//! light veil over the game, dark words in its menu font (`letters`), the black mark beside what is chosen, and the buttons of the device in use. By keyboard, mouse or controller:
//! while a box is open the game hears nothing of them (`pad`, `point`), and what closed it stays the port's until it is let go.
//!
//! One box at a time (`open`); whoever shows the picture asks for what there is to see (`seen`).

use crate::input::{BTN_CIRCLE, BTN_CROSS, BTN_DOWN, BTN_L1, BTN_LEFT, BTN_OPTIONS, BTN_R1, BTN_RIGHT, BTN_UP, PadState};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Four bytes a point.
#[derive(Clone, Default)]
pub struct Picture {
    pub size: [usize; 2],
    pub px: Vec<u8>,
}
/// Something to choose: a line, smaller ones under it, one at the right, a picture in front.
#[derive(Clone, Default)]
pub struct Row {
    pub title: String,
    pub lines: Vec<String>,
    pub side: String,
    pub picture: Option<Picture>,
}
type Done = Box<dyn FnOnce(Option<usize>) + Send>;

pub struct Box_ {
    pub title: String,
    pub text: String,
    pub rows: Vec<Row>,
    /// The row chosen first.
    pub at: usize,
    /// It can be left without an answer.
    pub back: bool,
    /// What the game calls going back and confirming.
    pub words: [String; 2],
    /// Told the row, or None.
    pub done: Done,
}

/// A box to fill in: nothing in it yet, with the game's words for its buttons. (On a thread of the game's.)
pub fn empty() -> Box_ {
    let word = |k: &str, else_: &str| crate::pcmenu::hooks::game_text(k).unwrap_or_else(|| else_.into());
    Box_ { title: String::new(), text: String::new(), rows: Vec::new(), at: 0, back: true, words: [word("UI_BACK_BUTTON", "BACK"), word("UI_CONFIRM_BUTTON", "CONFIRM")], done: Box::new(|_| {}) }
}
/// A text with its answers: yes and no for a question, else one to go on. (On a thread of the game's.)
pub fn answers(b: &mut Box_, text: String, question: bool) {
    let word = |k: &str, else_: &str| crate::pcmenu::hooks::game_text(k).unwrap_or_else(|| else_.into());
    let row = |t: String| Row { title: t, ..Row::default() };
    b.text = text;
    b.rows = if question { vec![row(word("UI_CONFIRM_YES", "Yes")), row(word("UI_CONFIRM_NO", "No"))] } else { vec![row(word("TCR_CONTROLLER_DISCONNECT_BUTTON", "OK"))] };
    b.back = question;
}

struct Open {
    what: Box_,
    first: usize,
    since: Instant,
}
static OPEN: Mutex<Option<Open>> = Mutex::new(None);
/// Goes up with everything there is to see.
static CHANGES: AtomicU32 = AtomicU32::new(0);
/// Buttons held when a box closed: not the game's until they are let go.
static HELD: AtomicU32 = AtomicU32::new(0);
static WAS_OPEN: AtomicBool = AtomicBool::new(false);

/// Test runs answer by themselves, as long as nobody says otherwise (`ask on`).
static ALLOWED: AtomicBool = AtomicBool::new(false);
pub fn command(args: &[&str]) -> Result<(), String> {
    match args {
        ["on"] => ALLOWED.store(true, Relaxed),
        ["off"] => ALLOWED.store(false, Relaxed),
        ["try"] => {
            let row = |t: &str| Row { title: t.into(), ..Row::default() };
            open(Box_ { title: "Load Game".into(), text: "The saved data is damaged and can't be read. Go on with the last backup of it, made on the day before, or leave everything as it is?".into(), rows: vec![row("Yes"), row("No")], at: 1, back: true, words: ["BACK".into(), "CONFIRM".into()], done: Box::new(|a| crate::info!("ask: answered {a:?}")) });
        }
        _ => return Err("ask on|off|try".into()),
    }
    Ok(())
}
/// Whether the player is asked (else the caller answers for them): there is a picture to do it in.
pub fn can() -> bool {
    crate::native::on() && crate::letters::font().is_some() && (!crate::testrun::no_devices() || ALLOWED.load(Relaxed))
}

pub fn is_open() -> bool {
    OPEN.lock().is_some()
}

/// False: another one is open.
pub fn open(what: Box_) -> bool {
    let mut o = OPEN.lock();
    if o.is_some() {
        return false;
    }
    crate::info!("ask: '{}' {} ({} choices)", what.title, what.text, what.rows.len());
    let at = what.at.min(what.rows.len().saturating_sub(1));
    let mut n = Open { what: Box_ { at, ..what }, first: 0, since: Instant::now() };
    n.follow();
    *o = Some(n);
    CHANGES.fetch_add(1, Relaxed);
    true
}

/// It is over, with that row or none.
fn finish(answer: Option<usize>) {
    let Some(o) = OPEN.lock().take() else { return };
    CHANGES.fetch_add(1, Relaxed);
    (o.what.done)(answer);
}
/// Gone without an answer: whoever asked needs it no more.
pub fn close() {
    if OPEN.lock().take().is_some() {
        CHANGES.fetch_add(1, Relaxed);
    }
}

impl Open {
    fn tall(&self) -> bool {
        self.what.rows.iter().any(|r| r.picture.is_some() || !r.lines.is_empty())
    }
    /// Rows shown at once, how high each is, and where the first begins (on a stage of 1920 by 1080).
    fn room(&self) -> (usize, f32, f32) {
        if self.tall() { (5, 152.0, 212.0) } else { (12, 45.0, 420.0 + 45.0 * self.text().len() as f32) }
    }
    fn text(&self) -> Vec<String> {
        wrap(&self.what.text, 1240.0 / SMALL)
    }
    /// The chosen row is among those shown.
    fn follow(&mut self) {
        let n = self.room().0;
        self.first = self.first.clamp(self.what.at.saturating_sub(n - 1), self.what.at);
    }
    fn go(&mut self, by: isize) {
        let n = self.what.rows.len();
        if n > 0 {
            // (Round at the ends, as the game's own lists.)
            self.what.at = (self.what.at as isize + by).rem_euclid(n as isize) as usize;
            self.follow();
        }
    }
}

/// The controls as the game would get them. True: they aren't the game's.
pub fn pad(st: &PadState) -> bool {
    let open = is_open();
    if !open {
        if WAS_OPEN.swap(false, Relaxed) {
            HELD.store(st.buttons, Relaxed);
        }
        let held = HELD.load(Relaxed) & st.buttons;
        HELD.store(held, Relaxed);
        return held != 0;
    }
    // (What was held as it opened chooses nothing.)
    static BEFORE: AtomicU32 = AtomicU32::new(0);
    static AGAIN: Mutex<Option<(u32, Instant)>> = Mutex::new(None);
    let mut now = st.buttons;
    for (far, up, down) in [(st.ly, BTN_UP, BTN_DOWN), (st.lx, BTN_LEFT, BTN_RIGHT)] {
        now |= if far < 50 { up } else if far > 205 { down } else { 0 };
    }
    let before = BEFORE.swap(now, Relaxed);
    if !WAS_OPEN.swap(true, Relaxed) {
        return true;
    }
    let mut new = now & !before;
    // (Held, a direction goes on: after four tenths of a second, then eleven a second.)
    let ways = now & (BTN_UP | BTN_DOWN | BTN_L1 | BTN_R1);
    let mut again = AGAIN.lock();
    match &mut *again {
        Some((w, at)) if *w == ways && ways != 0 => {
            if Instant::now() >= *at {
                new |= ways;
                *at = Instant::now() + Duration::from_millis(90);
            }
        }
        a => *a = (ways != 0).then(|| (ways, Instant::now() + Duration::from_millis(400))),
    }
    drop(again);
    let mut end = None;
    if let Some(o) = OPEN.lock().as_mut() {
        let was = (o.what.at, o.first);
        let page = o.room().0 as isize;
        for (b, by) in [(BTN_UP, -1), (BTN_DOWN, 1)] {
            if new & b != 0 {
                o.go(by);
            }
        }
        for (b, by) in [(BTN_L1, -page), (BTN_R1, page)] {
            if new & b != 0 {
                o.what.at = o.what.at.saturating_add_signed(by).min(o.what.rows.len().saturating_sub(1));
                o.follow();
            }
        }
        if (o.what.at, o.first) != was {
            CHANGES.fetch_add(1, Relaxed);
        }
        if new & BTN_CROSS != 0 && !o.what.rows.is_empty() {
            end = Some(Some(o.what.at));
        } else if new & (BTN_CIRCLE | BTN_OPTIONS) != 0 && o.what.back {
            end = Some(None);
        }
    }
    if let Some(a) = end {
        finish(a);
    }
    true
}

/// The mouse: where it is on the stage of 1920 by 1080, and whether its buttons were clicked. What it points at is chosen, a click confirms, the right button goes back.
/// `turn`: rows the wheel was turned by.
pub fn point(at: Option<(f32, f32)>, left: bool, right: bool, turn: i32) {
    static LAST: Mutex<Option<(f32, f32)>> = Mutex::new(None);
    let mut end = None;
    if let Some(o) = OPEN.lock().as_mut() {
        let (n, high, top) = o.room();
        let was = (o.what.at, o.first);
        if turn != 0 {
            o.go((-turn) as isize);
        }
        let under = at.filter(|p| (280.0..1660.0).contains(&p.0)).map(|p| ((p.1 - top) / high).floor()).filter(|r| (0.0..n as f32).contains(r)).map(|r| o.first + r as usize).filter(|r| *r < o.what.rows.len());
        // (A mouse that rests leaves the choice to the keys.)
        let moved = std::mem::replace(&mut *LAST.lock(), at) != at;
        if let Some(r) = under.filter(|_| moved || left) {
            o.what.at = r;
        }
        if (o.what.at, o.first) != was {
            CHANGES.fetch_add(1, Relaxed);
        }
        if left && under.is_some() {
            end = Some(under);
        } else if right && o.what.back {
            end = Some(None);
        }
    }
    if let Some(a) = end {
        finish(a);
    }
}

// --- To see -------------------------------------------------------------------------------------------------------------------------------------------

/// Points of the stage a unit of the font: the titles, the rows, what is said under them.
const LARGE: f32 = 1.42;
const PLAIN: f32 = 1.08;
const SMALL: f32 = 0.94;
const DARK: [f32; 3] = [18.0, 18.0, 17.0];
const GREY: [f32; 3] = [84.0, 83.0, 80.0];

/// A text in lines at most so wide, in units of the font.
fn wrap(text: &str, wide: f32) -> Vec<String> {
    let Some(f) = crate::letters::font() else { return vec![text.to_string()] };
    let mut out = Vec::new();
    for part in text.replace("\\n", "\n").split('\n').filter(|p| !p.is_empty()) {
        let mut line = String::new();
        for word in part.split_whitespace() {
            let longer = if line.is_empty() { word.to_string() } else { format!("{line} {word}") };
            if !line.is_empty() && f.width(&longer) > wide {
                out.push(std::mem::replace(&mut line, word.to_string()));
            } else {
                line = longer;
            }
        }
        out.push(line);
    }
    out
}

/// Colours times how much they cover, over a picture of so many points.
struct Canvas {
    w: usize,
    h: usize,
    /// Points a point of the stage, and where the stage begins.
    k: f32,
    left: f32,
    px: Vec<u8>,
}
impl Canvas {
    fn over(&mut self, x: i32, y: i32, c: [f32; 3], a: f32) {
        if a <= 0.0 || x < 0 || y < 0 || x as usize >= self.w || y as usize >= self.h {
            return;
        }
        let p = &mut self.px[(y as usize * self.w + x as usize) * 4..][..4];
        for (v, c) in p.iter_mut().zip(c) {
            *v = (c * a + *v as f32 * (1.0 - a)).round() as u8;
        }
        p[3] = (255.0 * a + p[3] as f32 * (1.0 - a)).round() as u8;
    }
    /// A text that stands on `y`, from `x` on, or ending there.
    fn text(&mut self, t: &str, x: f32, y: f32, size: f32, c: [f32; 3], ends: bool) {
        let Some(f) = crate::letters::font() else { return };
        let x = if ends { x - f.width(t) * size } else { x };
        let (x, y, k) = (self.left + x * self.k, y * self.k, size * self.k);
        f.write(t, x, y, k, |px, py, d| self.over(px, py, c, (d + 0.5).clamp(0.0, 1.0)));
    }
    /// The game's mark: a triangle that points right.
    fn mark(&mut self, x: f32, y: f32, r: f32, down: bool) {
        let (cx, cy, r) = (self.left + x * self.k, y * self.k, r * self.k);
        for py in (cy - r - 1.0) as i32..=(cy + r + 1.0) as i32 {
            for px in (cx - r - 1.0) as i32..=(cx + r + 1.0) as i32 {
                let (dx, dy) = (px as f32 + 0.5 - cx, py as f32 + 0.5 - cy);
                let (dx, dy) = if down { (dy, dx) } else { (dx, dy) };
                // (Three sides: the back one, and two that meet at the tip.)
                let d = (dx + r * 0.6).min((r * 0.7 - dx - dy.abs() * 1.3) / 1.64);
                self.over(px, py, DARK, (d + 0.5).clamp(0.0, 1.0));
            }
        }
    }
    /// A picture in a room of the stage.
    fn picture(&mut self, p: &Picture, x: f32, y: f32, w: f32, h: f32) {
        let ([pw, ph], (x0, y0)) = (p.size, (self.left + x * self.k, y * self.k));
        if pw == 0 || ph == 0 || p.px.len() < pw * ph * 4 {
            return;
        }
        let (tw, th) = (w * self.k, h * self.k);
        // (Smaller than it is: the mean of what falls on a point.)
        let each = ((pw as f32 / tw).ceil().max(1.0) as usize).min(8);
        for ty in 0..th as i32 {
            for tx in 0..tw as i32 {
                let mut s = [0f32; 4];
                for k in 0..each * each {
                    let u = (tx as f32 + ((k % each) as f32 + 0.5) / each as f32) / tw * pw as f32 - 0.5;
                    let v = (ty as f32 + ((k / each) as f32 + 0.5) / each as f32) / th * ph as f32 - 0.5;
                    let (fx, fy) = (u - u.floor(), v - v.floor());
                    for (dx, dy, a) in [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)] {
                        let (sx, sy) = ((u.floor() as i32 + dx).clamp(0, pw as i32 - 1) as usize, (v.floor() as i32 + dy).clamp(0, ph as i32 - 1) as usize);
                        let q = &p.px[(sy * pw + sx) * 4..][..4];
                        let a = a * q[3] as f32 / 255.0;
                        (0..3).for_each(|c| s[c] += q[c] as f32 * a);
                        s[3] += a;
                    }
                }
                if s[3] > 0.0 {
                    self.over(x0 as i32 + tx, y0 as i32 + ty, [s[0] / s[3], s[1] / s[3], s[2] / s[3]], s[3] / (each * each) as f32);
                }
            }
        }
    }
}

/// What there is to see: words and pictures over a veil, colours times how much they cover.
#[derive(Clone)]
pub struct Seen {
    pub turn: u32,
    pub size: [u32; 2],
    pub px: Arc<Vec<u8>>,
}

/// It for a picture of that size; None: no box is open. The second: how much of it shows yet (it comes within a sixth of a second).
pub fn seen(w: u32, h: u32) -> Option<(Seen, f32)> {
    static LAST: Mutex<Option<Seen>> = Mutex::new(None);
    let o = OPEN.lock();
    let o = o.as_ref()?;
    let part = (o.since.elapsed().as_secs_f32() / 0.16).min(1.0);
    let turn = CHANGES.load(Relaxed) ^ crate::prompts::turn() << 16;
    let mut last = LAST.lock();
    if let Some(l) = last.as_ref().filter(|l| l.turn == turn && l.size == [w, h]) {
        return Some((l.clone(), part));
    }
    let s = Seen { turn, size: [w, h], px: Arc::new(draw(o, w as usize, h as usize)) };
    *last = Some(s.clone());
    Some((s, part))
}

fn draw(o: &Open, w: usize, h: usize) -> Vec<u8> {
    let k = (h as f32 / 1080.0).min(w as f32 / 1920.0);
    let mut c = Canvas { w, h, k, left: (w as f32 - 1920.0 * k) / 2.0, px: vec![0; w * h * 4] };
    let (n, high, top) = o.room();
    let tall = o.tall();
    c.text(&o.what.title, 294.0, if tall { 176.0 } else { 372.0 }, LARGE, DARK, false);
    if !tall {
        for (i, t) in o.text().iter().enumerate() {
            c.text(t, 294.0, 424.0 + 42.0 * i as f32, SMALL, DARK, false);
        }
    }
    for (i, r) in o.what.rows.iter().enumerate().skip(o.first).take(n) {
        let y = top + high * (i - o.first) as f32;
        if i == o.what.at {
            c.mark(308.0, if tall { y + 64.0 } else { y + 22.0 }, 13.0, false);
        }
        if !tall {
            c.text(&r.title, 330.0, y + 33.0, PLAIN, DARK, false);
            continue;
        }
        if let Some(p) = &r.picture {
            c.picture(p, 336.0, y, 228.0, 128.0);
        }
        c.text(&r.title, 592.0, y + 46.0, PLAIN, DARK, false);
        for (l, t) in r.lines.iter().enumerate() {
            c.text(t, 592.0, y + 86.0 + 36.0 * l as f32, SMALL, GREY, false);
        }
        c.text(&r.side, 1640.0, y + 46.0, SMALL, GREY, true);
    }
    // (There is more below, or above.)
    if o.first + n < o.what.rows.len() {
        c.mark(450.0, top + high * n as f32 + 14.0, 12.0, true);
    }
    // The buttons, where the game has them.
    let mut y = 1000.0;
    for (icon, word, there) in [("button_circle", &o.what.words[0], o.what.back), ("button_cross", &o.what.words[1], !o.what.rows.is_empty())] {
        if there {
            c.text(word, 1852.0, y + 9.0, 0.78, DARK, true);
            if let Some(px) = crate::prompts::picture(icon, 128) {
                c.picture(&Picture { size: [128, 128], px }, 1860.0, y - 14.0, 28.0, 28.0);
            }
            y += 34.0;
        }
    }
    c.px
}

/// A picture file (PNG, 8 bits a channel, in one pass) as four bytes a point.
pub fn png(d: &[u8]) -> Option<Picture> {
    let d = d.strip_prefix(b"\x89PNG\r\n\x1a\n")?;
    let (mut at, mut head, mut packed) = (0, None, Vec::new());
    while let Some(h) = d.get(at..at + 8) {
        let n = u32::from_be_bytes(h[..4].try_into().ok()?) as usize;
        let body = d.get(at + 8..at + 8 + n)?;
        match &h[4..] {
            b"IHDR" => head = Some((u32::from_be_bytes(body.get(..4)?.try_into().ok()?) as usize, u32::from_be_bytes(body.get(4..8)?.try_into().ok()?) as usize, body.get(8..13)?.to_vec())),
            b"IDAT" => packed.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        at += 12 + n;
    }
    let (w, h, kind) = head?;
    let n = match kind[..] {
        [8, 0, 0, 0, 0] => 1,
        [8, 2, 0, 0, 0] => 3,
        [8, 6, 0, 0, 0] => 4,
        _ => return None,
    };
    if !(1..=4096).contains(&w) || !(1..=4096).contains(&h) {
        return None;
    }
    let raw = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&packed, (w * n + 1) * h).ok()?;
    let mut rows = vec![0u8; w * n * h];
    for y in 0..h {
        let line = raw.get(y * (w * n + 1)..(y + 1) * (w * n + 1))?;
        for x in 0..w * n {
            let left = if x >= n { rows[y * w * n + x - n] as i32 } else { 0 };
            let up = if y > 0 { rows[(y - 1) * w * n + x] as i32 } else { 0 };
            let both = if x >= n && y > 0 { rows[(y - 1) * w * n + x - n] as i32 } else { 0 };
            let add = match line[0] {
                0 => 0,
                1 => left,
                2 => up,
                3 => (left + up) / 2,
                4 => {
                    let p = left + up - both;
                    let (a, b, c) = ((p - left).abs(), (p - up).abs(), (p - both).abs());
                    if a <= b && a <= c { left } else if b <= c { up } else { both }
                }
                _ => return None,
            };
            rows[y * w * n + x] = line[x + 1].wrapping_add(add as u8);
        }
    }
    let px = rows.chunks_exact(n).flat_map(|p| match n { 1 => [p[0], p[0], p[0], 255], 3 => [p[0], p[1], p[2], 255], _ => [p[0], p[1], p[2], p[3]] }).collect();
    Some(Picture { size: [w, h], px })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choices_go_round_and_stay_in_sight() {
        let rows: Vec<Row> = (0..8).map(|i| Row { title: format!("{i}"), lines: vec!["x".into()], ..Row::default() }).collect();
        let what = Box_ { title: String::new(), text: String::new(), rows, at: 6, back: true, words: Default::default(), done: Box::new(|_| {}) };
        let mut o = Open { what, first: 0, since: Instant::now() };
        o.follow();
        assert_eq!((o.what.at, o.first), (6, 2));
        o.go(2);
        assert_eq!((o.what.at, o.first), (0, 0));
        o.go(-1);
        assert_eq!((o.what.at, o.first), (7, 3));
        for _ in 0..4 {
            o.go(-1);
        }
        assert_eq!((o.what.at, o.first), (3, 3));
    }

    #[test]
    fn pictures_are_read_back() {
        let px: Vec<u8> = (0..6 * 4 * 4).map(|i| if i % 4 == 3 { 255 } else { (i * 37 % 251) as u8 }).collect();
        let p = png(&crate::gpu::texdump::png(6, 4, &px)).unwrap();
        assert_eq!((p.size, p.px), ([6, 4], px));
        assert!(png(b"no picture").is_none());
    }
}
