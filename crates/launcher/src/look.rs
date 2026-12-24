//! How the launcher looks: in the manner of the game's menus, a light veil with dark words and a black mark beside what is chosen; drawn by the processor, with
//! nothing of the game's in it.

use canvas::{Area, Canvas, Colour, Font};
use pages::{Book, Draw, Letters, Look, Page, Rect, Style};

/// The window is so many units high; how wide goes by its shape.
pub const HIGH: f32 = 720.0;
pub const LEAST_WIDE: f32 = 1120.0;
const EDGE: f32 = 72.0;

const DARK: Colour = [0.10, 0.10, 0.09, 1.0];
const GREY: Colour = [0.33, 0.33, 0.30, 1.0];
const PALE: Colour = [0.10, 0.10, 0.09, 0.38];
const WARNS: Colour = [0.52, 0.16, 0.06, 1.0];

const fn style(size: f32) -> Style {
    Style { font: 0, size }
}
const TITLE: Style = style(38.0);
const NOTE: Style = style(18.0);
const SMALL: Style = style(15.0);

pub struct Words(pub Font);
impl Letters for Words {
    fn width(&self, s: Style, text: &str) -> f32 {
        // (Widths go with the size: measured large, so that they don't depend on the window's.)
        self.0.width(100.0, text) * s.size / 100.0
    }
    fn line(&self, s: Style) -> f32 {
        s.size * 1.38
    }
}

/// What a page shows beside its rows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Around {
    /// Under the title: what this is about, or what has just happened.
    pub note: String,
    pub wrong: bool,
    /// Which step of how many of the first start.
    pub step: Option<(usize, usize)>,
    /// How far something is that takes its time.
    pub done: Option<f32>,
    /// What the buttons in use do: their names and what for.
    pub buttons: Vec<(String, String)>,
    pub version: String,
}

/// Where things are on a window of this shape.
pub struct Place {
    pub scale: f32,
    pub wide: f32,
    pub look: Look,
    note: Vec<String>,
}
impl Place {
    pub fn new(px: (usize, usize), around: &Around, words: &Words) -> Place {
        let scale = (px.1 as f32 / HIGH).min(px.0 as f32 / LEAST_WIDE).max(0.1);
        // (On a window higher than its shape the rest is below.)
        let (wide, low) = (px.0 as f32 / scale, HIGH - px.1 as f32 / scale);
        let middle = EDGE + (wide - 2.0 * EDGE) * 0.54;
        let note = if around.note.is_empty() { Vec::new() } else { pages::draw::wrapped(words, NOTE, &around.note, (wide - 2.0 * EDGE).min(900.0)) };
        let top = 564.0 - if note.is_empty() { 0.0 } else { note.len() as f32 * words.line(NOTE) + 26.0 };
        let look = Look {
            list: Rect::new(EDGE - 34.0, low + 96.0, middle, top),
            help: Rect::new(middle + 48.0, low + 96.0, wide - EDGE, top - 4.0),
            heading: style(17.0),
            row: style(21.0),
            help_title: style(21.0),
            help_text: style(17.0),
            step: 35.0,
            apart: 50.0,
            first: 18.0,
            heading_in: 34.0,
            label_in: 34.0,
            value_in: 26.0,
            chosen_in: [0.0, 14.0],
            chosen_high: 33.0,
            bar: [180.0, 9.0],
            scroll: [0.0, 5.0, 42.0],
            text: DARK,
            headings: GREY,
            dim: PALE,
            chosen: [0.10, 0.10, 0.09, 0.075],
            on_chosen: DARK,
            accent: GREY,
            track: [0.10, 0.10, 0.09, 0.08],
        };
        Place { scale, wide, look, note }
    }
    /// A point of the window's picture in units.
    pub fn point(&self, x: f32, y: f32) -> [f32; 2] {
        [x / self.scale, HIGH - y / self.scale]
    }
}

/// A number between 0 and 1 for a place, always the same.
fn hash(x: i32, y: i32) -> f32 {
    let mut n = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
    n = (n ^ (n >> 15)).wrapping_mul(0x2C1B_3C6D);
    n = (n ^ (n >> 12)).wrapping_mul(0x297A_2D39);
    ((n ^ (n >> 15)) & 0xFFFF) as f32 / 65535.0
}
fn noise(x: f32, y: f32) -> f32 {
    let (i, j) = (x.floor(), y.floor());
    let soft = |t: f32| t * t * (3.0 - 2.0 * t);
    let (u, v) = (soft(x - i), soft(y - j));
    let (i, j) = (i as i32, j as i32);
    let a = hash(i, j) + (hash(i + 1, j) - hash(i, j)) * u;
    let b = hash(i, j + 1) + (hash(i + 1, j + 1) - hash(i, j + 1)) * u;
    a + (b - a) * v
}
fn clouds(x: f32, y: f32) -> f32 {
    (0..4).map(|k| { let s = (1 << k) as f32; noise(x * s + 17.0 * k as f32, y * s) / s }).sum::<f32>() / 1.875
}

/// What lies behind everything: mist, and the darker band with ragged edges the game's pages have behind their rows.
fn ground(w: usize, h: usize, scale: f32) -> Canvas {
    let mut c = Canvas::new(w, h);
    let edge = |x: f32, seed: f32| (clouds(x * 0.012, seed) - 0.5) * 26.0 + (clouds(x * 0.09, seed + 5.0) - 0.5) * 7.0;
    let (tops, bottoms): (Vec<f32>, Vec<f32>) = (0..w).map(|x| { let u = x as f32 / scale; (110.0 + edge(u, 3.0), h as f32 / scale - 78.0 + edge(u, 40.0)) }).unzip();
    c.shade(|x, y| {
        let (u, v) = (x as f32 / scale, y as f32 / scale);
        let mist = clouds(u * 0.0042, v * 0.0075) - 0.5;
        let light = 0.80 - 0.10 * (v / (h as f32 / scale)) + mist * 0.10;
        // (A point wide the edge is soft.)
        let inside = ((v - tops[x]) * scale).clamp(0.0, 1.0) * ((bottoms[x] - v) * scale).clamp(0.0, 1.0);
        let l = light - 0.045 * inside;
        [l, l * 0.998, l * 0.965]
    });
    c
}

/// Draws pages.
pub struct Painter {
    pub words: Words,
    behind: Option<(usize, usize, Canvas)>,
}
impl Painter {
    pub fn new() -> Painter {
        let font = Font::new(include_bytes!("../../../assets/fonts/InterVariable.ttf")).expect("the launcher's own font");
        Painter { words: Words(font), behind: None }
    }
    pub fn paint(&mut self, px: (usize, usize), page: &Page, book: &Book, around: &Around) -> Canvas {
        let p = Place::new(px, around, &self.words);
        if self.behind.as_ref().is_none_or(|b| (b.0, b.1) != px) {
            self.behind = Some((px.0, px.1, ground(px.0, px.1, p.scale)));
        }
        let mut c = self.behind.as_ref().unwrap().2.clone();
        let all = c.whole();
        let s = p.scale;
        let font = &self.words.0;
        let text = |c: &mut Canvas, x: f32, y: f32, st: Style, t: &str, colour: Colour, clip: Area| font.write(c, x * s, (HIGH - y) * s, st.size * s, t, colour, clip);
        // The title, a step's number, what there is to say.
        text(&mut c, EDGE, 640.0, TITLE, &page.title, DARK, all);
        if let Some((k, n)) = around.step {
            let t = format!("Step {k} of {n}");
            let w = self.words.width(NOTE, &t);
            text(&mut c, p.wide - EDGE - w, 640.0, NOTE, &t, GREY, all);
        }
        for (i, t) in p.note.iter().enumerate() {
            text(&mut c, EDGE, 568.0 - i as f32 * self.words.line(NOTE), NOTE, t, if around.wrong { WARNS } else { GREY }, all);
        }
        // The rows and the help beside them.
        let area = |r: &Rect| Area::new(r.left * s, (HIGH - r.top) * s, r.right * s, (HIGH - r.bottom) * s);
        for d in book.draw(page, &p.look, &self.words, 1.0) {
            match d {
                Draw::Box { at, colour, clip } => c.rect(area(&at), colour, area(&clip)),
                Draw::Shape { corners, colour, clip } => c.shape(&corners.map(|q| [q[0] * s, (HIGH - q[1]) * s]), colour, area(&clip)),
                Draw::Text { x, y, style, colour, text: t, clip } => {
                    text(&mut c, x, y, style, &t, colour, area(&clip));
                }
            }
        }
        // The mark beside the chosen one.
        if let Some(y) = book.bar_at(&p.look).filter(|_| !page.rows.is_empty()) {
            let (x, r) = (p.look.list.left + 12.0, 8.0);
            c.shape(&[[x * s, (HIGH - y - r) * s], [(x + r * 1.15) * s, (HIGH - y) * s], [x * s, (HIGH - y + r) * s]], DARK, area(&p.look.list));
        }
        // How far it is.
        let low = HIGH - px.1 as f32 / s;
        if let Some(done) = around.done {
            let at = |to: f32| Area::new(EDGE * s, (HIGH - low - 84.0) * s, (EDGE + (p.wide - 2.0 * EDGE) * to) * s, (HIGH - low - 78.0) * s);
            c.rect(at(1.0), [DARK[0], DARK[1], DARK[2], 0.12], all);
            c.rect(at(done.clamp(0.0, 1.0)), DARK, all);
        }
        // The buttons, from the right; the version.
        let mut x = p.wide - EDGE;
        for (button, what) in around.buttons.iter().rev() {
            let (wb, wt) = (self.words.width(SMALL, button) + 14.0, self.words.width(SMALL, what));
            x -= wb;
            c.rect(Area::new(x * s, (HIGH - low - 51.0) * s, (x + wb) * s, (HIGH - low - 29.0) * s), [DARK[0], DARK[1], DARK[2], 0.82], all);
            text(&mut c, x + 7.0, low + 40.0, SMALL, button, [0.87, 0.87, 0.84, 1.0], all);
            x -= wt + 8.0;
            text(&mut c, x, low + 40.0, SMALL, what, DARK, all);
            x -= 26.0;
        }
        text(&mut c, EDGE, low + 40.0, SMALL, &around.version, GREY, all);
        c
    }
}

/// The program's picture: the sword's light falling into the mist. (0xAARRGGBB a point, `n` wide and high.)
pub fn icon(n: usize) -> Vec<u32> {
    let f = n as f32;
    let mut out = Vec::with_capacity(n * n);
    for y in 0..n {
        for x in 0..n {
            let (u, v) = ((x as f32 + 0.5) / f, (y as f32 + 0.5) / f);
            // A round stone; soft at its edge.
            let r = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
            let a = ((0.485 - r) * f + 0.5).clamp(0.0, 1.0);
            let stone = 0.17 + 0.10 * clouds(u * 3.0, v * 3.0) - 0.12 * (r / 0.5).powi(3);
            // The light: from below on the left to above on the right, narrow where it begins.
            let (along, across) = ((u - 0.17) * 0.62 + (0.86 - v) * 0.785, ((u - 0.17) * 0.785 - (0.86 - v) * 0.62).abs());
            let half = 0.012 + 0.17 * along.max(0.0);
            let beam = if along > 0.0 { ((half - across) / (half * 0.55)).clamp(0.0, 1.0) * (1.0 - along * 0.55) } else { 0.0 };
            let rgb = [stone + beam * 0.72, stone * 1.03 + beam * 0.74, stone * 0.93 + beam * 0.62].map(|c| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u32);
            out.push(((a * 255.0 + 0.5) as u32) << 24 | rgb[0] << 16 | rgb[1] << 8 | rgb[2]);
        }
    }
    out
}
