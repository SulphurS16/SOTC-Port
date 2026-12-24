//! Letters of a TrueType font, made as large as asked once and kept.

use crate::{Area, Canvas, Colour};
use std::cell::RefCell;
use std::collections::HashMap;

/// A letter as large as it was asked for: its size, where it lies from the pen on the line, how full each point is.
struct Made {
    size: [usize; 2],
    at: [f32; 2],
    full: Vec<u8>,
}
pub struct Font {
    font: fontdue::Font,
    made: RefCell<HashMap<(char, u32), Made>>,
}

/// Quarters of a point: how finely sizes count.
fn quarters(size: f32) -> u32 {
    (size * 4.0).round().max(1.0) as u32
}

impl Font {
    pub fn new(file: &[u8]) -> Result<Font, String> {
        let font = fontdue::Font::from_bytes(file, fontdue::FontSettings::default()).map_err(str::to_string)?;
        Ok(Font { font, made: RefCell::default() })
    }
    pub fn has(&self, c: char) -> bool {
        self.font.lookup_glyph_index(c) != 0
    }
    /// How far the pen goes over a text.
    pub fn width(&self, size: f32, text: &str) -> f32 {
        let (mut x, mut last) = (0.0, None);
        for c in text.chars() {
            x += self.apart(last, c, size) + self.font.metrics(c, size).advance_width;
            last = Some(c);
        }
        x
    }
    fn apart(&self, last: Option<char>, c: char, size: f32) -> f32 {
        last.and_then(|l| self.font.horizontal_kern(l, c, size)).unwrap_or(0.0)
    }
    /// From one line to the next.
    pub fn line(&self, size: f32) -> f32 {
        self.font.horizontal_line_metrics(size).map_or(size * 1.25, |m| m.new_line_size)
    }
    /// How far the line letters stand on lies below the middle of the capitals.
    pub fn below(&self, size: f32) -> f32 {
        self.font.metrics('H', size).height as f32 * 0.5
    }
    /// A text from `x` on, its capitals' middle at the height `y`. Where the pen ends.
    #[allow(clippy::too_many_arguments)]
    pub fn write(&self, on: &mut Canvas, x: f32, y: f32, size: f32, text: &str, colour: Colour, clip: Area) -> f32 {
        let q = quarters(size);
        let clip = clip.and(&on.whole());
        let line = (y + self.below(size)).round();
        let (mut pen, mut last) = (x, None);
        let mut made = self.made.borrow_mut();
        for c in text.chars() {
            pen += self.apart(last, c, size);
            last = Some(c);
            let m = made.entry((c, q)).or_insert_with(|| {
                let (m, full) = self.font.rasterize(c, q as f32 / 4.0);
                Made { size: [m.width, m.height], at: [m.xmin as f32, m.ymin as f32], full }
            });
            // (Between two points across: shared by both.)
            let left = pen + m.at[0];
            let (whole, rest) = (left.floor(), left - left.floor());
            let top = line - m.at[1] - m.size[1] as f32;
            for r in 0..m.size[1] {
                let py = top + r as f32;
                if py < clip.top || py >= clip.bottom {
                    continue;
                }
                for k in 0..=m.size[0] {
                    let px = whole + k as f32;
                    if px < clip.left || px >= clip.right {
                        continue;
                    }
                    let of = |k: usize| if k < m.size[0] { m.full[r * m.size[0] + k] as f32 } else { 0.0 };
                    let much = of(k) * (1.0 - rest) + if k > 0 { of(k - 1) * rest } else { 0.0 };
                    if much > 0.0 {
                        on.put(px as usize, py as usize, colour, much / 255.0);
                    }
                }
            }
            pen += self.font.metrics(c, size).advance_width;
        }
        pen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_is_as_wide_as_its_pen_goes() {
        let f = Font::new(include_bytes!("../../../assets/fonts/InterVariable.ttf")).unwrap();
        let mut c = Canvas::new(300, 40);
        let all = c.whole();
        let end = f.write(&mut c, 10.0, 20.0, 24.0, "Shadow of the Colossus", [1.0; 4], all);
        assert!((end - 10.0 - f.width(24.0, "Shadow of the Colossus")).abs() < 0.01);
        // Something was written, and only about the line.
        let rows: Vec<bool> = (0..40).map(|y| c.px[y * 300..][..300].iter().any(|p| *p != 0xFF00_0000)).collect();
        assert!(rows[20] && !rows[2] && !rows[38]);
    }
}
