//! Pictures drawn by the processor: shapes with smooth edges, pictures and text, in points of a plain picture in memory. For what must work where no graphics card
//! or driver does: a launcher, a first message. Nothing here knows of windows or of who asks.

mod font;
mod png;

pub use font::Font;
pub use png::{decode, encode};

/// Red, green, blue, and how strong: 0 to 1.
pub type Colour = [f32; 4];

/// A picture: rows from the top, a word a point (0xFFRRGGBB: always opaque).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Canvas {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u32>,
}

/// What is drawn on: left, top, right, bottom, in points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Area {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}
impl Area {
    pub const fn new(left: f32, top: f32, right: f32, bottom: f32) -> Area {
        Area { left, top, right, bottom }
    }
    pub fn and(&self, o: &Area) -> Area {
        let (left, top) = (self.left.max(o.left), self.top.max(o.top));
        Area { left, top, right: self.right.min(o.right).max(left), bottom: self.bottom.min(o.bottom).max(top) }
    }
}

fn mixed(under: u32, c: [f32; 3], a: f32) -> u32 {
    let one = |s: u32, v: f32| {
        let u = (under >> s & 255) as f32;
        ((u + (v * 255.0 - u) * a + 0.5) as u32).min(255) << s
    };
    0xFF00_0000 | one(16, c[0]) | one(8, c[1]) | one(0, c[2])
}

impl Canvas {
    pub fn new(w: usize, h: usize) -> Canvas {
        Canvas { w, h, px: vec![0xFF00_0000; w * h] }
    }
    pub fn whole(&self) -> Area {
        Area::new(0.0, 0.0, self.w as f32, self.h as f32)
    }
    /// The point gets so much (0 to 1) of the colour.
    #[inline]
    pub fn put(&mut self, x: usize, y: usize, c: Colour, much: f32) {
        let a = (c[3] * much).clamp(0.0, 1.0);
        if a > 0.0 && x < self.w && y < self.h {
            let p = &mut self.px[y * self.w + x];
            *p = mixed(*p, [c[0], c[1], c[2]], a);
        }
    }
    /// Every point its own colour.
    pub fn shade(&mut self, f: impl Fn(usize, usize) -> [f32; 3]) {
        for y in 0..self.h {
            for x in 0..self.w {
                self.px[y * self.w + x] = mixed(0, f(x, y), 1.0);
            }
        }
    }
    /// A box, its edges as far into their points as they reach.
    pub fn rect(&mut self, at: Area, c: Colour, clip: Area) {
        let a = at.and(&clip).and(&self.whole());
        if a.right <= a.left || a.bottom <= a.top {
            return;
        }
        let part = |lo: f32, hi: f32, k: usize| (hi.min(k as f32 + 1.0) - lo.max(k as f32)).clamp(0.0, 1.0);
        for y in a.top as usize..(a.bottom.ceil() as usize).min(self.h) {
            let v = part(a.top, a.bottom, y);
            for x in a.left as usize..(a.right.ceil() as usize).min(self.w) {
                self.put(x, y, c, v * part(a.left, a.right, x));
            }
        }
    }
    /// Corners one after the other round a shape without dents; its edges smooth (sixteen looks a point across, four down).
    pub fn shape(&mut self, corners: &[[f32; 2]], c: Colour, clip: Area) {
        const DOWN: usize = 4;
        let clip = clip.and(&self.whole());
        let (top, bottom) = corners.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p[1]), b.max(p[1])));
        let mut row = vec![0f32; self.w + 1];
        for y in top.max(clip.top) as usize..(bottom.min(clip.bottom).ceil().max(0.0) as usize).min(self.h) {
            row.iter_mut().for_each(|r| *r = 0.0);
            let mut any = false;
            for k in 0..DOWN {
                let at = y as f32 + (k as f32 + 0.5) / DOWN as f32;
                if at < clip.top || at >= clip.bottom {
                    continue;
                }
                let (mut from, mut to) = (f32::MAX, f32::MIN);
                for i in 0..corners.len() {
                    let (a, b) = (corners[i], corners[(i + 1) % corners.len()]);
                    if (a[1] <= at) != (b[1] <= at) {
                        let x = a[0] + (b[0] - a[0]) * (at - a[1]) / (b[1] - a[1]);
                        (from, to) = (from.min(x), to.max(x));
                    }
                }
                let (from, to) = (from.max(clip.left), to.min(clip.right));
                if to <= from {
                    continue;
                }
                any = true;
                for x in from as usize..(to.ceil() as usize).min(self.w) {
                    row[x] += (to.min(x as f32 + 1.0) - from.max(x as f32)).clamp(0.0, 1.0) / DOWN as f32;
                }
            }
            if any {
                for (x, r) in row[..self.w].iter().enumerate().filter(|r| *r.1 > 0.0) {
                    let p = &mut self.px[y * self.w + x];
                    *p = mixed(*p, [c[0], c[1], c[2]], (c[3] * r).clamp(0.0, 1.0));
                }
            }
        }
    }
    /// Another picture made to fit an area (each point the mean of what falls into it).
    pub fn picture(&mut self, from: &Canvas, at: Area, strength: f32, clip: Area) {
        let a = at.and(&clip).and(&self.whole());
        let (sx, sy) = (from.w as f32 / (at.right - at.left).max(1.0), from.h as f32 / (at.bottom - at.top).max(1.0));
        for y in a.top.ceil() as usize..(a.bottom as usize).min(self.h) {
            let (v0, v1) = ((y as f32 - at.top) * sy, (y as f32 + 1.0 - at.top) * sy);
            for x in a.left.ceil() as usize..(a.right as usize).min(self.w) {
                let (u0, u1) = ((x as f32 - at.left) * sx, (x as f32 + 1.0 - at.left) * sx);
                let (mut sum, mut n) = ([0f32; 3], 0f32);
                for v in v0 as usize..(v1.ceil() as usize).max(v0 as usize + 1).min(from.h) {
                    for u in u0 as usize..(u1.ceil() as usize).max(u0 as usize + 1).min(from.w) {
                        let p = from.px[v * from.w + u];
                        (0..3).for_each(|k| sum[k] += (p >> (16 - 8 * k) & 255) as f32);
                        n += 1.0;
                    }
                }
                if n > 0.0 {
                    self.put(x, y, [sum[0] / n / 255.0, sum[1] / n / 255.0, sum[2] / n / 255.0, strength], 1.0);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WHITE: Colour = [1.0; 4];

    #[test]
    fn a_box_reaches_as_far_into_a_point_as_it_does() {
        let mut c = Canvas::new(4, 3);
        let all = c.whole();
        c.rect(Area::new(1.0, 1.0, 2.5, 2.0), WHITE, all);
        assert_eq!(c.px[4 + 1], 0xFFFF_FFFF);
        assert_eq!(c.px[4 + 2] & 255, 128);
        assert_eq!((c.px[0], c.px[4 + 3], c.px[8 + 1]), (0xFF00_0000, 0xFF00_0000, 0xFF00_0000));
        // Nothing beyond the clip or the picture.
        c.rect(Area::new(-5.0, -5.0, 50.0, 50.0), WHITE, Area::new(0.0, 0.0, 1.0, 1.0));
        assert_eq!((c.px[0], c.px[1]), (0xFFFF_FFFF, 0xFF00_0000));
    }
    #[test]
    fn a_shape_fills_half_of_what_its_slope_cuts() {
        let mut c = Canvas::new(8, 8);
        let all = c.whole();
        c.shape(&[[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]], WHITE, all);
        assert_eq!(c.px[0], 0xFFFF_FFFF);
        assert_eq!(c.px[63], 0xFF00_0000);
        let slope = c.px[3 * 8 + 4] & 255;
        assert!((100..160).contains(&slope), "{slope}");
    }
    #[test]
    fn a_picture_made_smaller_is_the_mean() {
        let mut from = Canvas::new(2, 2);
        from.px = vec![0xFF00_0000, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFF00_0000];
        let mut c = Canvas::new(1, 1);
        let all = c.whole();
        c.picture(&from, all, 1.0, all);
        assert_eq!(c.px[0] & 255, 128);
    }
}
