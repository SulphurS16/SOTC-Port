//! Text in the game's own menu fonts, drawn by the port wherever it says something itself: button prompts, notes, boxes. Read from the player's copy when the game opens its
//! archives: `text/shadow/fonts/_ps4/menu-default.cfon` (43 units a line) with its picture `_ps4/menu-default_0.ctxr`, 1024 x 2048 points of which the fourth byte says how far
//! a point is from a letter's edge: a letter is sharp at every size. Those for Arabic, Chinese, Japanese, Korean and Thai come when the game opens them (`for_language`,
//! `pcmenu::fonts`); `Letters` takes each letter from the font that has it.
//!
//! The table: records of 36 bytes, one a letter (left edge, step, top edge, the cell's width and height, its height in points: six half words, then the cell in the
//! picture: from, to), and further on the letters' code points in the same order, as whole words. A cell is 8 units wider than its letter on every side.

use std::sync::OnceLock;

/// Units from a line's top to where its letters stand.
pub const BASE: f32 = 33.0;
/// How high a capital letter is.
pub const CAPITAL: f32 = 21.0;
pub const MARGIN: f32 = 8.0;
/// Bytes a letter has in a font's table.
pub const RECORD: usize = 36;
/// Where the records begin, and how many there are.
const RECORDS: usize = 0x1A;
const COUNT: usize = 0x16;

#[derive(Clone, Copy, Debug)]
struct Glyph {
    left: f32,
    step: f32,
    top: f32,
    size: [f32; 2],
    from: [f32; 2],
    to: [f32; 2],
}

pub struct Font {
    glyphs: Vec<(char, Glyph)>,
    /// How far inside a letter each point is, and the picture's size.
    field: Vec<u8>,
    size: [usize; 2],
    /// Units from a line's top to where its letters stand.
    base: f32,
}

pub const TABLE: &str = "text/shadow/fonts/_ps4/menu-default.cfon";
pub const PICTURE: &str = "text/shadow/fonts/_ps4/_ps4/menu-default_0.ctxr";

static FONT: OnceLock<Font> = OnceLock::new();
static PARTS: parking_lot::Mutex<[Option<Vec<u8>>; 2]> = parking_lot::Mutex::new([None, None]);
/// The fonts of other scripts the game has opened, by its names for their languages.
static OTHERS: parking_lot::Mutex<Vec<(&'static str, &'static Font)>> = parking_lot::Mutex::new(Vec::new());

/// The letters for what is said now: the ordinary font, and before it that of the language the game is played in, where that has one of its own.
#[derive(Clone, Copy)]
pub struct Letters {
    own: Option<&'static Font>,
    plain: &'static Font,
}
/// They, once the game's archives are open.
pub fn font() -> Option<Letters> {
    let now = sotc_config::words::spoken();
    let own = OTHERS.lock().iter().find(|f| f.0 == now).map(|f| f.1);
    FONT.get().map(|plain| Letters { own, plain })
}
/// A language's own font, both files unpacked.
pub fn for_language(language: &'static str, table: &[u8], picture: &[u8]) {
    match Font::read(table, picture) {
        Ok(f) => {
            crate::info!("letters: the game's menu font for {language}, {} of them", f.glyphs.len());
            let mut l = OTHERS.lock();
            // (Kept for good: whoever draws holds it without asking.)
            l.retain(|o| o.0 != language);
            l.push((language, Box::leak(Box::new(f))));
        }
        Err(e) => crate::warn!("letters: the game's menu font for {language} can't be read: {e}"),
    }
}

impl Letters {
    /// The font that has a letter. (An ASCII letter comes from the ordinary one, so that numbers and names look the same everywhere.)
    fn of(&self, c: char) -> Option<(&'static Font, &'static Glyph)> {
        let l = [self.own.filter(|_| !c.is_ascii()), Some(self.plain), self.own];
        l.into_iter().flatten().find_map(|f| Some((f, f.glyph(c)?)))
    }
    pub fn has(&self, c: char) -> bool {
        sotc_config::words::drawn(&c.to_string()).chars().all(|c| self.of(c).is_some())
    }
    /// How wide a text is, in units.
    pub fn width(&self, text: &str) -> f32 {
        sotc_config::words::drawn(text).chars().filter_map(|c| self.of(c)).map(|g| g.1.step).sum()
    }
    /// As `Font::write`, each letter by the font that has it, all on one line.
    pub fn write(&self, text: &str, x: f32, y: f32, k: f32, mut put: impl FnMut(i32, i32, f32)) -> f32 {
        let mut pen = x;
        for (f, g) in sotc_config::words::drawn(text).chars().filter_map(|c| self.of(c)) {
            f.letter(g, pen, y + (BASE - f.base) * k, k, &mut put);
            pen += g.step * k;
        }
        pen
    }
}

/// One of the two files, unpacked as the game does it.
pub fn capture(path: &str, data: Vec<u8>) {
    let mut p = PARTS.lock();
    p[(path == PICTURE) as usize] = Some(data);
    if let [Some(table), Some(picture)] = &*p {
        match Font::read(table, picture) {
            Ok(f) => {
                crate::info!("letters: the game's menu font, {} of them", f.glyphs.len());
                let _ = FONT.set(f);
            }
            Err(e) => crate::warn!("letters: the game's menu font can't be read: {e}"),
        }
        *p = [None, None];
    }
}

fn word(d: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(d.get(at..at + 4)?.try_into().ok()?))
}
fn half(d: &[u8], at: usize) -> f32 {
    d.get(at..at + 2).map_or(0.0, |b| i16::from_le_bytes([b[0], b[1]]) as f32)
}
fn float(d: &[u8], at: usize) -> Option<f32> {
    word(d, at).map(f32::from_bits).filter(|x| (0.0..=1.0).contains(x) && (*x == 0.0 || *x > 1e-4))
}

/// A picture of the game's files with four bytes a point (`.ctxr`: 63 bytes in front of the pixels, the console's description of it among them): its size, its largest level
/// row by row.
pub fn picture(d: &[u8]) -> Option<([usize; 2], Vec<u8>)> {
    const FRONT: usize = 63;
    // (The description's second to fourth words, wherever they stand: 8-bit by four, flat.)
    let at = (0x18..0x34).find(|&i| word(d, i).is_some_and(|w| w >> 20 & 0x3F == 10) && word(d, i + 8).is_some_and(|w| w >> 28 == 9))?;
    let (w2, w3) = (word(d, at + 4)?, word(d, at + 8)?);
    let (w, h, tiling) = ((w2 & 0x3FFF) + 1, (w2 >> 14 & 0x3FFF) + 1, w3 >> 20 & 0x1F);
    if !(8..=8192).contains(&w) || !(8..=8192).contains(&h) {
        return None;
    }
    let m = *gnm::tiling::mip_levels(w, h, w, 1, 32, tiling as u8, false, 1, 1, gnm::tiling::Slices::Layers).first()?;
    let from = d.get(FRONT + m.offset as usize..FRONT + (m.offset + m.slice_bytes) as usize)?;
    let mut out = vec![0u8; (m.width * m.height * 4) as usize];
    gnm::tiling::detile_slice(from, &mut out, m.width, m.height, m.pitch, m.pheight, 32, m.mode);
    Some(([w as usize, h as usize], out))
}

impl Font {
    pub fn read(table: &[u8], pixels: &[u8]) -> Result<Font, String> {
        // A record for each letter (`pcmenu::fonts` has the whole of the file): six numbers, four shares of the picture, and two lists of letters it stands otherwise beside (Thai's marks).
        let mut records = Vec::new();
        let mut at = RECORDS;
        for _ in 0..half(table, COUNT) as i16 as u16 {
            records.push(at);
            at += RECORD - 8;
            for _ in 0..2 {
                at += 4 + 6 * word(table, at).ok_or("the letters are cut short")? as usize;
            }
        }
        // Behind them which letter has which record.
        let n = word(table, at + 12).filter(|n| (100..=1 << 16).contains(n)).ok_or("no list of letters")? as usize;
        // (The letters' own list says how long it is as well: the engine goes by that.)
        if word(table, at + 16 + 2 * n) != Some(n as u32) {
            return Err("as many letters as places for them aren't there".into());
        }
        let mut glyphs = Vec::with_capacity(n);
        for k in 0..n {
            let place = half(table, at + 16 + 2 * k) as i16 as u16 as usize;
            let (Some(&r), Some(c)) = (records.get(place), word(table, at + 20 + 2 * n + 4 * k).and_then(char::from_u32)) else { return Err("a letter without a record".into()) };
            let s: [f32; 4] = std::array::from_fn(|i| float(table, r + 12 + 4 * i).unwrap_or(0.0));
            if s[2] > s[0] && s[3] > s[1] || c == ' ' {
                glyphs.push((c, Glyph { left: half(table, r), step: half(table, r + 2), top: half(table, r + 4), size: [half(table, r + 6), half(table, r + 8)], from: [s[0], s[1]], to: [s[2], s[3]] }));
            }
        }
        glyphs.sort_by_key(|g| g.0);
        let (size, px) = picture(pixels).ok_or("no picture")?;
        // (Where a capital H stands.)
        let base = glyphs.iter().find(|g| g.0 == 'H').map_or(BASE, |g| g.1.top + g.1.size[1] - 2.0 * MARGIN);
        Ok(Font { glyphs, field: px.chunks_exact(4).map(|p| p[3]).collect(), size, base })
    }

    fn glyph(&self, c: char) -> Option<&Glyph> {
        self.glyphs.binary_search_by_key(&c, |g| g.0).ok().map(|i| &self.glyphs[i].1)
    }
    #[cfg(test)]
    pub fn has(&self, c: char) -> bool {
        self.glyph(c).is_some()
    }
    #[cfg(test)]
    pub fn width(&self, text: &str) -> f32 {
        text.chars().filter_map(|c| self.glyph(c)).map(|g| g.step).sum()
    }
    /// How far inside a letter (outside: below 0) a place of its cell is, in units.
    fn inside(&self, g: &Glyph, x: f32, y: f32) -> f32 {
        let at = |k: usize, v: f32| (g.from[k] + (g.to[k] - g.from[k]) * v / g.size[k].max(1.0)) * self.size[k] as f32 - 0.5;
        let (u, v) = (at(0, x), at(1, y));
        let p = |x: f32, y: f32| self.field[(y.max(0.0) as usize).min(self.size[1] - 1) * self.size[0] + (x.max(0.0) as usize).min(self.size[0] - 1)] as f32;
        let (x0, y0, fx, fy) = (u.floor(), v.floor(), u - u.floor(), v - v.floor());
        let a = (p(x0, y0) * (1.0 - fx) + p(x0 + 1.0, y0) * fx) * (1.0 - fy) + (p(x0, y0 + 1.0) * (1.0 - fx) + p(x0 + 1.0, y0 + 1.0) * fx) * fy;
        (a / 255.0 - 0.5) * 2.0 * MARGIN
    }
    /// A letter whose pen is at `x` and which stands on `y`, `k` points a unit. `put`: a point, and how far inside the letter it is, in points (outside to about 8 units: below 0;
    /// a point of two letters comes twice).
    fn letter(&self, g: &Glyph, x: f32, y: f32, k: f32, put: &mut impl FnMut(i32, i32, f32)) {
        let (x0, y0) = (x + (g.left - MARGIN) * k, y + (g.top - MARGIN - BASE) * k);
        let (w, h) = (g.size[0] * k, g.size[1] * k);
        for py in y0.floor() as i32..=(y0 + h).ceil() as i32 {
            for px in x0.floor() as i32..=(x0 + w).ceil() as i32 {
                let (cx, cy) = ((px as f32 + 0.5 - x0) / k, (py as f32 + 0.5 - y0) / k);
                if (0.0..g.size[0]).contains(&cx) && (0.0..g.size[1]).contains(&cy) {
                    put(px, py, self.inside(g, cx, cy) * k);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With the game's own files, where a run has unpacked them (`SOTC_DUMP_RESOURCES=fonts/_ps4/`; the folder in `SOTC_FONT_FILES`).
    #[test]
    fn the_games_font() {
        let Some(d) = std::env::var_os("SOTC_FONT_FILES").map(std::path::PathBuf::from) else { return };
        let read = |p: &str| std::fs::read(d.join(p.replace('/', "_"))).unwrap();
        let f = Font::read(&read(TABLE), &read(PICTURE)).unwrap();
        assert!(f.glyphs.len() > 230 && "AZaz09!?&".chars().all(|c| f.has(c)));
        assert!((f.width("I") - 11.0).abs() < 4.0 && f.width("Wander") > 80.0);
        // A capital letter: its strokes are inside, a place beside it isn't; it stands on the line and is as high as said.
        let (mut most, mut low, mut high) = (f32::MIN, i32::MIN, i32::MAX);
        f.letter(f.glyph('H').unwrap(), 0.0, 100.0, 4.0, &mut |_, y, d| {
            most = most.max(d);
            if d > 0.0 {
                (low, high) = (low.max(y), high.min(y));
            }
        });
        assert!(most > 3.0, "{most}");
        assert!((low - 99).abs() <= 3 && (low - high - 4 * CAPITAL as i32).abs() <= 6, "{high} to {low}");
    }
}
