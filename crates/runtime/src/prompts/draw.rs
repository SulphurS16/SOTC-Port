//! The pictures of keys, mouse buttons and controllers' buttons, drawn by the port in the manner of the game's own: dark, rounded, lit from above, white letters with a dark edge
//! (the game's menu font, `letters`). In 128ths of a picture's side, whatever its size. No system's drawing or fonts are needed.

use super::{Label, Look, Sign};
use sotc_config::bindings::PadInput;

type Color = [f32; 3];
const WHITE: Color = [246.0, 244.0, 238.0];
/// What is meant of a picture with several parts (as in the game's own of the direction buttons).
const LIT: Color = [0.0, 214.0, 255.0];

/// How far inside a shape a point is, in 128ths (outside: below 0).
trait Shape: Fn(f32, f32) -> f32 {}
impl<F: Fn(f32, f32) -> f32> Shape for F {}

fn disc(cx: f32, cy: f32, r: f32) -> impl Shape {
    move |x, y| r - (x - cx).hypot(y - cy)
}
/// A box about its middle, its upper and its lower corners round.
fn rounded(cx: f32, cy: f32, hw: f32, hh: f32, r: [f32; 2]) -> impl Shape {
    move |x, y| {
        let r = if y < cy { r[0] } else { r[1] };
        let (qx, qy) = ((x - cx).abs() - hw + r, (y - cy).abs() - hh + r);
        r - qx.max(0.0).hypot(qy.max(0.0)) - qx.max(qy).min(0.0)
    }
}
fn line(a: [f32; 2], b: [f32; 2], half: f32) -> impl Shape {
    move |x, y| {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let t = (((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy).max(1e-6)).clamp(0.0, 1.0);
        half - (x - a[0] - t * dx).hypot(y - a[1] - t * dy)
    }
}
/// Of corners in the order of a clock's hand.
fn polygon<const N: usize>(p: [[f32; 2]; N]) -> impl Shape {
    move |x, y| {
        let mut d = f32::MAX;
        for i in 0..N {
            let (a, b) = (p[i], p[(i + 1) % N]);
            let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
            d = d.min((ex * (y - a[1]) - ey * (x - a[0])) / ex.hypot(ey).max(1e-6));
        }
        d
    }
}
fn ring(s: impl Shape, half: f32) -> impl Shape {
    move |x, y| half - s(x, y).abs()
}
fn both(a: impl Shape, b: impl Shape) -> impl Shape {
    move |x, y| a(x, y).min(b(x, y))
}
fn either(a: impl Shape, b: impl Shape) -> impl Shape {
    move |x, y| a(x, y).max(b(x, y))
}
fn within(s: impl Shape, by: f32) -> impl Shape {
    move |x, y| s(x, y) - by
}

struct Canvas {
    n: usize,
    /// Points a 128th.
    k: f32,
    /// Colours times how much they cover, and that.
    px: Vec<[f32; 4]>,
}

impl Canvas {
    fn new(n: usize) -> Canvas {
        Canvas { n, k: n as f32 / 128.0, px: vec![[0.0; 4]; n * n] }
    }
    fn over(&mut self, i: usize, c: Color, a: f32) {
        let p = &mut self.px[i];
        for (v, c) in p.iter_mut().zip(c) {
            *v = c * a + *v * (1.0 - a);
        }
        p[3] = a + p[3] * (1.0 - a);
    }
    fn fill(&mut self, s: impl Shape, c: impl Fn(f32, f32) -> (Color, f32)) {
        for i in 0..self.px.len() {
            let (x, y) = (((i % self.n) as f32 + 0.5) / self.k, ((i / self.n) as f32 + 0.5) / self.k);
            let a = (s(x, y) * self.k + 0.5).clamp(0.0, 1.0);
            if a > 0.0 {
                let (c, b) = c(x, y);
                self.over(i, c, a * b);
            }
        }
    }
    fn plain(&mut self, s: impl Shape, c: Color) {
        self.fill(s, |_, _| (c, 1.0));
    }
    /// A button's body: a black edge, dark and lit from above.
    fn body(&mut self, s: impl Shape, top: f32, bottom: f32) {
        let part = move |y: f32| ((y - top) / (bottom - top)).clamp(0.0, 1.0);
        self.plain(&s, [6.0, 6.0, 6.0]);
        self.fill(within(&s, 3.5), |_, y| ([78.0, 77.0, 73.0].map(|v: f32| v + (20.0 - v) * part(y).powf(0.7)), 1.0));
        self.fill(ring(within(&s, 5.0), 1.1), |_, y| ([190.0, 188.0, 180.0], 0.55 * (1.0 - part(y)).powi(3)));
    }
    /// What stands on it: a dark edge about it first.
    fn mark(&mut self, s: impl Shape, c: Color) {
        self.fill(within(&s, -3.0), |_, _| ([8.0, 8.0, 8.0], 0.85));
        self.plain(s, c);
    }
    /// Text in the middle of a room, as large as fits: at most so high (its capitals), at most so wide.
    fn text(&mut self, t: &str, cx: f32, cy: f32, high: f32, wide: f32, c: Color) {
        let Some(f) = crate::letters::font() else { return };
        let w = f.width(t).max(1.0);
        let k = (high / crate::letters::CAPITAL).min(wide / w);
        let (n, scale) = (self.n as i32, k * self.k);
        let mut inside = vec![f32::MIN; self.px.len()];
        f.write(t, (cx - w * k / 2.0) * self.k, (cy + crate::letters::CAPITAL * k / 2.0) * self.k, scale, |x, y, d| {
            if (0..n).contains(&x) && (0..n).contains(&y) {
                let i = (y * n + x) as usize;
                inside[i] = inside[i].max(d);
            }
        });
        // (A little bolder than it is written: it is small on the screen, and lies on dark.)
        let bold = 0.6 * scale;
        for (i, d) in inside.into_iter().enumerate().filter(|(_, d)| *d > f32::MIN) {
            self.over(i, [8.0, 8.0, 8.0], 0.85 * (d + bold + 2.2 * self.k + 0.5).clamp(0.0, 1.0));
            self.over(i, c, (d + bold + 0.5).clamp(0.0, 1.0));
        }
    }
    fn done(self) -> Vec<u8> {
        self.px.into_iter().flat_map(|p| if p[3] <= 0.0 { [0; 4] } else { [p[0] / p[3], p[1] / p[3], p[2] / p[3], p[3] * 255.0].map(|v| v.round().clamp(0.0, 255.0) as u8) }).collect()
    }
}

/// An arrowhead: 0 up, 1 right, 2 down, 3 left.
fn arrow(cx: f32, cy: f32, r: f32, way: u8) -> impl Shape {
    let p = [[0.0, -r], [r * 0.92, r * 0.72], [-r * 0.92, r * 0.72]].map(|[x, y]| {
        let [x, y] = match way {
            0 => [x, y],
            1 => [-y, x],
            2 => [-x, -y],
            _ => [y, -x],
        };
        [cx + x, cy + y]
    });
    polygon(p)
}

fn key(c: &mut Canvas, letters: usize) {
    let (w, h) = if letters <= 2 { (50.0, 50.0) } else { (60.0, 42.0) };
    c.body(rounded(64.0, 64.0, w, h, [15.0, 15.0]), 64.0 - h, 64.0 + h);
}

/// The signs keyboards have on their longest keys: words would be too small to read where the game shows a prompt a quarter of an inch high.
fn sign(c: &mut Canvas, s: Sign) {
    key(c, if s == Sign::Space { 3 } else { 1 });
    let w = 4.2;
    match s {
        Sign::Space => c.mark(either(line([28.0, 72.0], [100.0, 72.0], w), either(line([28.0, 56.0], [28.0, 72.0], w), line([100.0, 56.0], [100.0, 72.0], w))), WHITE),
        Sign::Enter => c.mark(either(either(line([92.0, 40.0], [92.0, 74.0], w), line([92.0, 74.0], [52.0, 74.0], w)), arrow(46.0, 74.0, 17.0, 3)), WHITE),
        Sign::Shift => c.mark(either(polygon([[64.0, 28.0], [98.0, 66.0], [30.0, 66.0]]), rounded(64.0, 78.0, 15.0, 18.0, [0.0; 2])), WHITE),
        Sign::Tab => c.mark(either(either(line([30.0, 64.0], [76.0, 64.0], w), arrow(78.0, 64.0, 17.0, 1)), line([100.0, 44.0], [100.0, 84.0], w)), WHITE),
        Sign::Back => c.mark(either(line([98.0, 64.0], [52.0, 64.0], w), arrow(46.0, 64.0, 19.0, 3)), WHITE),
    }
}

/// The mouse: what of it is meant (0 left, 1 right, 2 the wheel pressed, 3 moved, 4 and 5 the wheel turned up and down).
fn mouse(c: &mut Canvas, what: u8) {
    let hull = || rounded(64.0, 66.0, 33.0, 48.0, [30.0, 33.0]);
    c.body(hull(), 18.0, 114.0);
    let inner = || within(hull(), 5.0);
    match what {
        0 => c.plain(both(inner(), rounded(38.0, 38.0, 24.5, 20.0, [0.0; 2])), LIT),
        1 => c.plain(both(inner(), rounded(90.0, 38.0, 24.5, 20.0, [0.0; 2])), LIT),
        _ => {}
    }
    let edge = [150.0, 148.0, 142.0];
    c.plain(both(inner(), either(line([20.0, 60.0], [108.0, 60.0], 1.3), line([64.0, 20.0], [64.0, 60.0], 1.3))), edge);
    c.mark(rounded(64.0, 40.0, 5.0, 11.0, [5.0, 5.0]), if matches!(what, 2 | 4 | 5) { LIT } else { edge });
    match what {
        3 => {
            for (x, way) in [(14.0, 3), (114.0, 1)] {
                c.mark(arrow(x, 66.0, 10.0, way), WHITE);
            }
        }
        4 | 5 => c.mark(arrow(113.0, 40.0, 11.0, if what == 4 { 0 } else { 2 }), WHITE),
        _ => {}
    }
}

/// The four direction buttons, one lit: 0 up, 1 right, 2 down, 3 left.
fn directions(c: &mut Canvas, lit: u8) {
    let arm = |k: u8| {
        let (x, y) = [(0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)][k as usize];
        (64.0 + x * 35.0, 64.0 + y * 35.0, if x == 0.0 { 17.0 } else { 23.0 }, if x == 0.0 { 23.0 } else { 17.0 })
    };
    let cross = || either(rounded(64.0, 64.0, 17.0, 58.0, [6.0; 2]), rounded(64.0, 64.0, 58.0, 17.0, [6.0; 2]));
    c.body(cross(), 6.0, 122.0);
    let (x, y, w, h) = arm(lit);
    c.plain(both(within(cross(), 4.0), rounded(x, y, w, h, [3.0; 2])), LIT);
}

fn pad(c: &mut Canvas, look: Look, i: PadInput) {
    let sony = look == Look::PlayStation;
    let round = |c: &mut Canvas| c.body(disc(64.0, 64.0, 56.0), 8.0, 120.0);
    let shoulder = |c: &mut Canvas, t: &str| {
        c.body(rounded(64.0, 64.0, 56.0, 34.0, [8.0, 32.0]), 30.0, 98.0);
        c.text(t, 64.0, 63.0, 34.0, 80.0, WHITE);
    };
    let trigger = |c: &mut Canvas, t: &str| {
        c.body(rounded(64.0, 64.0, 50.0, 52.0, [44.0, 9.0]), 12.0, 116.0);
        c.text(t, 64.0, 70.0, 36.0, 74.0, WHITE);
    };
    match i {
        PadInput::A | PadInput::B | PadInput::X | PadInput::Y if !sony => {
            round(c);
            let (t, color) = match i {
                PadInput::A => ("A", [112.0, 200.0, 62.0]),
                PadInput::B => ("B", [232.0, 66.0, 56.0]),
                PadInput::X => ("X", [72.0, 146.0, 246.0]),
                _ => ("Y", [248.0, 196.0, 44.0]),
            };
            c.text(t, 64.0, 64.0, 62.0, 84.0, color);
        }
        PadInput::A => {
            round(c);
            for (a, b) in [([38.0, 38.0], [90.0, 90.0]), ([90.0, 38.0], [38.0, 90.0])] {
                c.plain(line(a, b, 2.4), [150.0, 164.0, 236.0]);
            }
        }
        PadInput::B => {
            round(c);
            c.plain(ring(disc(64.0, 64.0, 29.0), 2.4), [226.0, 32.0, 18.0]);
        }
        PadInput::X => {
            round(c);
            c.plain(ring(rounded(64.0, 64.0, 26.0, 26.0, [0.5; 2]), 2.4), [224.0, 138.0, 142.0]);
        }
        PadInput::Y => {
            round(c);
            let p = [[64.0, 32.0], [95.0, 86.0], [33.0, 86.0]];
            for k in 0..3 {
                c.plain(line(p[k], p[(k + 1) % 3], 2.4), [36.0, 226.0, 76.0]);
            }
        }
        PadInput::LB => shoulder(c, if sony { "L1" } else { "LB" }),
        PadInput::RB => shoulder(c, if sony { "R1" } else { "RB" }),
        PadInput::LT => trigger(c, if sony { "L2" } else { "LT" }),
        PadInput::RT => trigger(c, if sony { "R2" } else { "RT" }),
        PadInput::LS | PadInput::RS => {
            round(c);
            c.plain(ring(disc(64.0, 64.0, 42.0), 1.6), [12.0, 12.0, 12.0]);
            c.text(match (i, sony) { (PadInput::LS, true) => "L3", (PadInput::LS, _) => "LS", (_, true) => "R3", _ => "RS" }, 64.0, 64.0, 36.0, 72.0, WHITE);
        }
        PadInput::Up => directions(c, 0),
        PadInput::Right => directions(c, 1),
        PadInput::Down => directions(c, 2),
        PadInput::Left => directions(c, 3),
        // (Two pages one behind the other; three lines.)
        PadInput::Back if !sony => {
            round(c);
            c.mark(ring(rounded(55.0, 55.0, 19.0, 15.0, [2.0; 2]), 2.6), WHITE);
            c.mark(ring(rounded(74.0, 74.0, 19.0, 15.0, [2.0; 2]), 2.6), WHITE);
            c.plain(rounded(74.0, 74.0, 16.0, 12.0, [0.0; 2]), [30.0, 30.0, 29.0]);
        }
        PadInput::Start if !sony => {
            round(c);
            for y in [46.0, 64.0, 82.0] {
                c.mark(line([40.0, y], [88.0, y], 3.0), WHITE);
            }
        }
        PadInput::Back | PadInput::Start => {
            c.body(rounded(64.0, 82.0, 24.0, 40.0, [24.0; 2]), 42.0, 122.0);
            c.text(if i == PadInput::Start { "OPTIONS" } else { "CREATE" }, 64.0, 20.0, 26.0, 122.0, WHITE);
        }
        PadInput::Touchpad => {
            c.body(rounded(64.0, 64.0, 60.0, 38.0, [8.0; 2]), 26.0, 102.0);
            c.mark(ring(disc(64.0, 64.0, 15.0), 2.4), WHITE);
            c.mark(disc(64.0, 64.0, 5.0), WHITE);
        }
        PadInput::Share => {
            round(c);
            c.mark(either(line([64.0, 44.0], [64.0, 76.0], 3.0), arrow(64.0, 42.0, 12.0, 0)), WHITE);
            c.mark(either(line([42.0, 84.0], [86.0, 84.0], 3.0), either(line([42.0, 72.0], [42.0, 84.0], 3.0), line([86.0, 72.0], [86.0, 84.0], 3.0))), WHITE);
        }
        PadInput::Paddle1 | PadInput::Paddle2 | PadInput::Paddle3 | PadInput::Paddle4 => {
            c.body(rounded(64.0, 64.0, 30.0, 56.0, [28.0, 12.0]), 8.0, 120.0);
            c.text(match i { PadInput::Paddle1 => "P1", PadInput::Paddle2 => "P2", PadInput::Paddle3 => "P3", _ => "P4" }, 64.0, 66.0, 30.0, 44.0, WHITE);
        }
    }
}

/// A picture `n` points square: four bytes a point, colours as the screen has them, not multiplied by the fourth.
pub fn draw(label: &Label, n: usize) -> Vec<u8> {
    let mut c = Canvas::new(n);
    match label {
        Label::Key(t) => {
            let letters = t.chars().count();
            key(&mut c, letters);
            c.text(t, 64.0, 64.0, if letters == 1 { 52.0 } else { 40.0 }, if letters <= 2 { 76.0 } else { 100.0 }, WHITE);
        }
        Label::Arrows(l) => {
            key(&mut c, if l.len() == 1 { 1 } else { 3 });
            for (i, &way) in l.iter().enumerate() {
                let x = 64.0 + (i as f32 - (l.len() - 1) as f32 / 2.0) * 44.0;
                c.mark(arrow(x, 64.0, if l.len() == 1 { 24.0 } else { 17.0 }, way), WHITE);
            }
        }
        Label::Sign(s) => sign(&mut c, *s),
        Label::Mouse(what) => mouse(&mut c, *what),
        Label::Pad(look, i) => pad(&mut c, *look, *i),
    }
    c.done()
}

/// A picture and all its smaller ones, down to one point.
pub fn levels(first: Vec<u8>, n: usize) -> Vec<Vec<u8>> {
    let mut out = vec![first];
    let mut n = n;
    while n > 1 {
        let (from, m) = (out.last().unwrap(), n / 2);
        let mut l = Vec::with_capacity(m * m * 4);
        for i in 0..m * m {
            let at = |dx: usize, dy: usize| &from[((i / m * 2 + dy) * n + i % m * 2 + dx) * 4..][..4];
            let four = [at(0, 0), at(1, 0), at(0, 1), at(1, 1)];
            let a: u32 = four.iter().map(|p| p[3] as u32).sum();
            l.extend((0..3).map(|c| if a == 0 { 0 } else { (four.iter().map(|p| p[c] as u32 * p[3] as u32).sum::<u32>() / a) as u8 }));
            l.push((a / 4) as u8);
        }
        out.push(l);
        n = m;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_and_levels() {
        assert_eq!(disc(64.0, 64.0, 10.0)(64.0, 64.0), 10.0);
        assert!((rounded(64.0, 64.0, 20.0, 10.0, [4.0; 2])(64.0, 64.0) - 10.0).abs() < 1e-4);
        assert!(rounded(64.0, 64.0, 20.0, 10.0, [8.0; 2])(83.9, 73.9) < 0.0 && polygon([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])(5.0, 5.0) == 5.0);
        let px = draw(&Label::Mouse(0), 64);
        // Its left button is lit, its right one isn't; beside it there is nothing.
        let at = |x: usize, y: usize| <[u8; 4]>::try_from(&px[(y * 64 + x) * 4..][..4]).unwrap();
        assert!(at(25, 22)[2] > 240 && at(25, 22)[0] < 30 && at(39, 22)[2] < 100 && at(2, 2)[3] == 0);
        let l = levels(px, 64);
        assert_eq!(l.iter().map(Vec::len).collect::<Vec<_>>(), [16384, 4096, 1024, 256, 64, 16, 4]);
    }

    /// All pictures on one sheet, to look at (`SOTC_FONT_FILES` for the letters; `SOTC_PROMPT_SHEET` where to).
    #[test]
    fn sheet() {
        let (Some(d), Some(to)) = (std::env::var_os("SOTC_FONT_FILES"), std::env::var_os("SOTC_PROMPT_SHEET")) else { return };
        for p in [crate::letters::TABLE, crate::letters::PICTURE] {
            crate::letters::capture(p, std::fs::read(std::path::Path::new(&d).join(p.replace('/', "_"))).unwrap());
        }
        let mut l: Vec<Label> = ["W", "E", "1", "F", "Q", "Esc", "Tab", "Shift", "Ctrl", "Space", "Enter", "Back", "WASD", "F10", "M4", "M", "PgDn", "Num5"].iter().map(|t| Label::Key(t.to_string())).collect();
        l.extend([Label::Arrows(vec![0]), Label::Arrows(vec![3, 1])]);
        l.extend([Sign::Space, Sign::Enter, Sign::Shift, Sign::Tab, Sign::Back].map(Label::Sign));
        l.extend((0..6).map(Label::Mouse));
        for look in [Look::Xbox, Look::PlayStation] {
            l.extend(sotc_config::bindings::PAD_INPUTS.iter().map(|p| Label::Pad(look, p.0)));
        }
        let (n, across) = (128usize, 13usize);
        let (w, h) = (across * 140, l.len().div_ceil(across) * 140);
        let mut out = [96u8, 104, 84, 255].repeat(w * h);
        for (i, x) in l.iter().enumerate() {
            let px = draw(x, n);
            for (k, p) in px.chunks_exact(4).enumerate() {
                let o = ((i / across * 140 + 6 + k / n) * w + i % across * 140 + 6 + k % n) * 4;
                for c in 0..3 {
                    out[o + c] = ((p[c] as u32 * p[3] as u32 + out[o + c] as u32 * (255 - p[3] as u32)) / 255) as u8;
                }
            }
        }
        std::fs::write(to, crate::gpu::texdump::png(w as u32, h as u32, &out)).unwrap();
    }
}
