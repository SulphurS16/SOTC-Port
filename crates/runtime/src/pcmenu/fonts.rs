//! Letters the game's menu fonts lack. Its Chinese, Japanese and Korean fonts hold only what the game itself says in them (657 to 1,059 letters), and the port's texts need some
//! more. When the game opens such a font, the ones missing for the language in use are drawn from a font of the player's own system and put into both of its files: the table
//! (`menu-default-*.cfon`) and the picture (`menu-default-*_0.ctxr`). Nothing is written to the disk, and the game's archives stay as they are.
//!
//! The table: 12 bytes (1, 0, how much follows), a number, how high a line is, two half words of which the second is how many letters there are; from 0x1A on 36 bytes for each
//! (`letters`), the first 32 empty, more for one that stands otherwise beside some others (two lists behind its 28 bytes, how many and so many of six bytes: Thai's marks); then how many lists follow. A list has a name's hash, a number, how many entries it has, for each the letter's place among the records (half
//! words), the place of the one for unknown letters (a word), and the entries' code points, going up (words). The first list is the ordinary one. Behind the lists the
//! picture's name, its size and three numbers.
//!
//! The picture is a distance field of one point a unit in these fonts: the fourth byte is 128 at a letter's edge and 8 units reach from there to 0 and to 255.

use crate::letters::{self, MARGIN, RECORD};
use std::collections::BTreeSet;
use std::sync::Arc;

/// Where a font's files are, and what they end in.
const AT: &str = "text/shadow/fonts/_ps4/";
/// Where the letters' records begin, and how many letters there are.
const RECORDS: usize = 0x1A;
const COUNT: usize = 0x16;
/// In front of the picture: how many levels it has, how many bytes, and its description's second word.
const FRONT: usize = 63;
const LEVELS: usize = 0x14;
const BYTES: usize = 0x16;
const SECOND: usize = 0x23;

/// The language a menu font is for, by the game's names; None: another file.
fn language(name: &str) -> Option<&'static str> {
    Some(match name {
        "menu-default-japanese" => "ja",
        "menu-default-korean" => "ko",
        "menu-default-chinese-simplified" => "zh-mo",
        "menu-default-chinese-traditional" => "zh",
        "menu-default-arabic" => "ar",
        "menu-default-thai" => "th",
        _ => return None,
    })
}
/// Fonts of the system that have a language's letters, the ones most like the game's first; the second: which of a collection.
fn system(language: &str) -> Vec<(std::path::PathBuf, u32)> {
    let own: &[&str] = match language {
        // (These two have all letters of their scripts.)
        "ar" | "th" => return Vec::new(),
        "ja" => &["YuGothM.ttc", "meiryo.ttc", "msgothic.ttc"],
        "ko" => &["malgun.ttf", "gulim.ttc"],
        // (The game's is written with a brush; the first comes with Windows in this language.)
        "zh" => &["kaiu.ttf", "msjh.ttc", "mingliu.ttc"],
        _ => &["msyh.ttc", "simhei.ttf", "simsun.ttc"],
    };
    let windows = std::env::var_os("SystemRoot").map(std::path::PathBuf::from).unwrap_or_else(|| "C:/Windows".into()).join("Fonts");
    let mut l: Vec<(std::path::PathBuf, u32)> = own.iter().map(|n| (windows.join(n), 0)).collect();
    let region = match language { "ja" => 0, "ko" => 1, "zh" => 3, _ => 2 };
    l.extend(["/usr/share/fonts/opentype/noto", "/usr/share/fonts/noto-cjk", "/usr/share/fonts/google-noto-cjk"].map(|d| (std::path::Path::new(d).join("NotoSansCJK-Regular.ttc"), region)));
    l
}

/// The game opens a file: a menu font's table or picture with the port's letters in it, or None: as it is. Both files are handed to `letters` too, for what the port draws itself.
pub fn opened(path: &str) -> Option<Arc<Vec<u8>>> {
    static MADE: parking_lot::Mutex<Vec<(String, Option<[Arc<Vec<u8>>; 2]>)>> = parking_lot::Mutex::new(Vec::new());
    let rest = path.rsplit_once(AT)?.1;
    let picture = rest.ends_with("_0.ctxr");
    let name = rest.trim_start_matches("_ps4/").trim_end_matches("_0.ctxr").trim_end_matches(".cfon");
    let language = language(name)?;
    let mut l = MADE.lock();
    if !l.iter().any(|m| m.0 == name) {
        let t = std::time::Instant::now();
        let made = whole(name, language);
        match &made {
            Ok((_, n)) => crate::info!("fonts: {name}: {n} letters of the system's put in, {:.0} ms", t.elapsed().as_secs_f64() * 1e3),
            Err(e) => crate::warn!("fonts: {name} stays as it is: {e}"),
        }
        l.push((name.to_string(), made.ok().filter(|m| m.1 > 0).map(|m| m.0)));
    }
    l.iter().find(|m| m.0 == name)?.1.as_ref().map(|m| m[picture as usize].clone())
}

/// Both files of a font with the letters they lack, as the archives have them (`resource::stored`), and how many that were.
fn whole(name: &str, language: &'static str) -> Result<([Arc<Vec<u8>>; 2], usize), String> {
    let read = |p: String| {
        let raw = crate::hle::libs::files::whole(&p).ok_or_else(|| format!("{p} isn't there"))?;
        bpdata::resource::contents(&raw, &|p, n, k| super::oodle::decompress(p, n, k))
    };
    let (mut table, foot) = read(format!("/app0/{AT}{name}.cfon"))?;
    let (mut picture, foot2) = read(format!("/app0/{AT}_ps4/{name}_0.ctxr"))?;
    let mut wanted = sotc_config::words::letters(language);
    // (Names of the player's devices stand in the menu, too.)
    wanted.extend(super::names().iter().flat_map(|n| n.chars()).filter(|c| !c.is_control() && !c.is_ascii()));
    let fonts = system(language);
    let n = if fonts.is_empty() { 0 } else { add(&mut table, &mut picture, &wanted, &fonts)? };
    letters::for_language(language, &table, &picture);
    Ok(([(table, foot), (picture, foot2)].map(|(d, f)| Arc::new(bpdata::resource::ours(&d, &f))), n))
}

fn word(d: &[u8], at: usize) -> u32 {
    d.get(at..at + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()))
}
fn half(d: &[u8], at: usize) -> u16 {
    d.get(at..at + 2).map_or(0, |b| u16::from_le_bytes(b.try_into().unwrap()))
}
fn put(d: &mut [u8], at: usize, v: &[u8]) {
    d[at..at + v.len()].copy_from_slice(v);
}

/// A letter's outline as straight lines, in the font's own units, up is up.
#[derive(Default)]
struct Lines {
    l: Vec<[f32; 4]>,
    first: (f32, f32),
    at: (f32, f32),
}
impl Lines {
    fn to(&mut self, x: f32, y: f32) {
        if self.at != (x, y) {
            self.l.push([self.at.0, self.at.1, x, y]);
        }
        self.at = (x, y);
    }
    fn curve(&mut self, n: usize, f: impl Fn(f32) -> (f32, f32)) {
        for k in 1..=n {
            let (x, y) = f(k as f32 / n as f32);
            self.to(x, y);
        }
    }
}
impl ttf_parser::OutlineBuilder for Lines {
    fn move_to(&mut self, x: f32, y: f32) {
        (self.first, self.at) = ((x, y), (x, y));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.to(x, y);
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let a = self.at;
        self.curve(6, |t| {
            let (p, q, r) = ((1.0 - t) * (1.0 - t), 2.0 * t * (1.0 - t), t * t);
            (a.0 * p + x1 * q + x * r, a.1 * p + y1 * q + y * r)
        });
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let a = self.at;
        self.curve(8, |t| {
            let u = 1.0 - t;
            let (p, q, r, s) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
            (a.0 * p + x1 * q + x2 * r + x * s, a.1 * p + y1 * q + y2 * r + y * s)
        });
    }
    fn close(&mut self) {
        self.to(self.first.0, self.first.1);
    }
}

/// How a font of the system's is written in the game's units: so many of them for one of its own, and where it begins.
#[derive(Clone, Copy, Debug)]
struct Fit {
    scale: f32,
    left: f32,
    /// Where its letters stand, from a line's top.
    base: f32,
    /// How much its strokes grow at each side to be as strong as the game's.
    bold: f32,
    step: i16,
}

/// A letter as it lies in the picture: where from the pen and the line's top, how large with its margin, and its field.
struct Drawn {
    left: i16,
    top: i16,
    size: [usize; 2],
    field: Vec<u8>,
}

/// How far inside a letter (outside: below 0) a point is, by its outline in the same units, down is down.
fn inside(l: &[[f32; 4]], x: f32, y: f32) -> f32 {
    let (mut near, mut turns) = (f32::MAX, 0);
    for &[ax, ay, bx, by] in l {
        let (dx, dy, px, py) = (bx - ax, by - ay, x - ax, y - ay);
        let t = ((px * dx + py * dy) / (dx * dx + dy * dy).max(1e-12)).clamp(0.0, 1.0);
        let (ex, ey) = (px - t * dx, py - t * dy);
        near = near.min(ex * ex + ey * ey);
        if (ay <= y) != (by <= y) {
            let side = dx * py - dy * px;
            if by > ay && side > 0.0 { turns += 1 } else if by <= ay && side < 0.0 { turns -= 1 }
        }
    }
    if turns != 0 { near.sqrt() } else { -near.sqrt() }
}

fn draw(face: &ttf_parser::Face, c: char, f: &Fit) -> Option<Drawn> {
    let mut o = Lines::default();
    let b = face.outline_glyph(face.glyph_index(c)?, &mut o)?;
    let (x0, y0) = (f.left + f.scale * b.x_min as f32, f.base - f.scale * b.y_max as f32);
    let (x1, y1) = (f.left + f.scale * b.x_max as f32, f.base - f.scale * b.y_min as f32);
    let (left, top) = (x0.floor(), y0.floor());
    let size = [(x1.ceil() - left + 2.0 * MARGIN) as usize, (y1.ceil() - top + 2.0 * MARGIN) as usize];
    if size[0] > 96 || size[1] > 96 {
        return None;
    }
    let l: Vec<[f32; 4]> = o.l.iter().map(|[ax, ay, bx, by]| [f.left + f.scale * ax - left + MARGIN, f.base - f.scale * ay - top + MARGIN, f.left + f.scale * bx - left + MARGIN, f.base - f.scale * by - top + MARGIN]).collect();
    let field = (0..size[0] * size[1])
        .map(|i| {
            let d = inside(&l, (i % size[0]) as f32 + 0.5, (i / size[0]) as f32 + 0.5) + f.bold;
            ((0.5 + d / (2.0 * MARGIN)) * 255.0).round().clamp(0.0, 255.0) as u8
        })
        .collect();
    Some(Drawn { left: left as i16, top: top as i16, size, field })
}

/// The picture's size and its largest level's fourth bytes, row by row.
fn field(picture: &[u8]) -> Result<([usize; 2], Vec<u8>), String> {
    let (size, px) = letters::picture(picture).ok_or("the picture isn't as expected")?;
    Ok((size, px.chunks_exact(4).map(|p| p[3]).collect()))
}

/// How the font's letters fit the game's: by those both have.
fn fit(face: &ttf_parser::Face, table: &[u8], codes: &[(char, usize)], size: [usize; 2], px: &[u8]) -> Result<Fit, String> {
    let at = |k: usize| RECORDS + k * RECORD;
    let mut l: Vec<(char, [f32; 4], [f32; 4], i16)> = Vec::new();
    // (Letters that fill their square, of the scripts these fonts are for.)
    for &(c, k) in codes.iter().filter(|c| c.0 as u32 >= 0x4E00 && c.0 as u32 != 0x4E00) {
        let r = at(k);
        let n = |o: usize| half(table, r + o) as i16 as f32;
        let mut o = Lines::default();
        let Some(b) = face.glyph_index(c).and_then(|g| face.outline_glyph(g, &mut o)) else { continue };
        l.push((c, [n(0), n(4), n(6) - 2.0 * MARGIN, n(8) - 2.0 * MARGIN], [b.x_min as f32, b.y_min as f32, b.x_max as f32, b.y_max as f32], n(2) as i16));
        if l.len() == 60 {
            break;
        }
    }
    if l.len() < 10 {
        return Err("too few letters to go by".into());
    }
    let middle = |mut v: Vec<f32>| {
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    };
    let scale = middle(l.iter().map(|(_, g, b, _)| (g[2] + g[3]) / (b[2] - b[0] + b[3] - b[1]).max(1.0)).collect());
    // (By the letters' middles: the game's sizes are whole numbers.)
    let left = middle(l.iter().map(|(_, g, b, _)| g[0] + g[2] / 2.0 - scale * (b[0] + b[2]) / 2.0).collect());
    let base = middle(l.iter().map(|(_, g, b, _)| g[1] + g[3] / 2.0 + scale * (b[1] + b[3]) / 2.0).collect());
    let mut f = Fit { scale, left, base, bold: 0.0, step: middle(l.iter().map(|x| x.3 as f32).collect()) as i16 };
    // As strong as the game's: as many points inside of the same letters.
    let of = |k: usize| -> usize {
        let r = at(k);
        let uv: Vec<f32> = (0..4).map(|i| f32::from_bits(word(table, r + 12 + 4 * i))).collect();
        let (x0, y0, x1, y1) = ((uv[0] * size[0] as f32) as usize, (uv[1] * size[1] as f32) as usize, (uv[2] * size[0] as f32) as usize, (uv[3] * size[1] as f32) as usize);
        (y0..y1.min(size[1])).map(|y| px[y * size[0] + x0..y * size[0] + x1.min(size[0])].iter().filter(|p| **p >= 128).count()).sum()
    };
    let some: Vec<(char, usize)> = l.iter().take(12).filter_map(|x| codes.iter().find(|c| c.0 == x.0).copied()).collect();
    let want: usize = some.iter().map(|x| of(x.1)).sum();
    let (mut lo, mut hi) = (-0.6f32, 1.2f32);
    for _ in 0..7 {
        f.bold = (lo + hi) / 2.0;
        let have: usize = some.iter().filter_map(|x| draw(face, x.0, &f)).map(|d| d.field.iter().filter(|p| **p >= 128).count()).sum();
        if have < want { lo = f.bold } else { hi = f.bold }
    }
    Ok(f)
}

/// Puts the letters a font lacks into its table and its picture (both unpacked); how many.
fn add(table: &mut Vec<u8>, picture: &mut Vec<u8>, wanted: &BTreeSet<char>, fonts: &[(std::path::PathBuf, u32)]) -> Result<usize, String> {
    // The first list.
    let count = half(table, COUNT) as usize;
    let lists = RECORDS + count * RECORD;
    if (0..count).any(|k| table.get(RECORDS + k * RECORD + 28..RECORDS + (k + 1) * RECORD).is_none_or(|b| b != [0; 8])) {
        return Err("its letters stand otherwise beside each other".into());
    }
    let n = word(table, lists + 12) as usize;
    let places = lists + 16;
    let codes = places + 2 * n + 4;
    if n > count || word(table, codes - 4) as usize != n || codes + 4 * n > table.len() || word(table, codes + 4 * 0x20) != 0x20 || word(table, 8) as usize != table.len() - 12 {
        return Err("the table isn't as expected".into());
    }
    let mut list: Vec<(u32, u16)> = (0..n).map(|i| (word(table, codes + 4 * i), half(table, places + 2 * i))).collect();
    let missing: Vec<char> = wanted.iter().copied().filter(|c| !c.is_whitespace() && list.binary_search_by_key(&(*c as u32), |x| x.0).is_err()).collect();
    if missing.is_empty() {
        return Ok(0);
    }
    let (size, px) = field(picture)?;
    let known: Vec<(char, usize)> = list.iter().filter_map(|(c, k)| Some((char::from_u32(*c)?, *k as usize))).collect();
    let data = fonts.iter().find_map(|(p, i)| Some((std::fs::read(p).ok()?, *i))).ok_or("the system has no font for it")?;
    let face = ttf_parser::Face::parse(&data.0, data.1).map_err(|e| e.to_string())?;
    let f = fit(&face, table, &known, size, &px)?;
    crate::info!("fonts: the system's letters fit the game's by {f:?}");
    // Drawn on several threads.
    let (next, made) = (std::sync::atomic::AtomicUsize::new(0), parking_lot::Mutex::new(Vec::new()));
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8) {
            s.spawn(|| {
                while let Some(&c) = missing.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    if let Some(d) = draw(&face, c, &f) {
                        made.lock().push((c, d));
                    }
                }
            });
        }
    });
    let mut made = made.into_inner();
    made.sort_by_key(|m| m.0);
    // Where they go: below all others, one beside the other.
    let last = |t: &[u8]| (0..count).map(|k| f32::from_bits(word(t, RECORDS + k * RECORD + 24))).fold(0f32, f32::max);
    let first = (last(table) * size[1] as f32).ceil() as usize + 1;
    let (mut x, mut y, mut high) = (1usize, first, 0);
    let mut spots = Vec::new();
    for (_, d) in &made {
        if x + d.size[0] + 1 > size[0] {
            (x, y, high) = (1, y + high + 1, 0);
        }
        spots.push((x, y));
        (x, high) = (x + d.size[0] + 1, high.max(d.size[1]));
    }
    let mut tall = size[1];
    while y + high + 1 > tall {
        tall *= 2;
    }
    if tall > 16384 {
        return Err("there is no room for so many".into());
    }
    let mut all = px;
    all.resize(size[0] * tall, 0);
    for ((_, d), (x, y)) in made.iter().zip(&spots) {
        for r in 0..d.size[1] {
            all[(y + r) * size[0] + x..][..d.size[0]].copy_from_slice(&d.field[r * d.size[0]..][..d.size[0]]);
        }
    }
    *picture = painted(picture, [size[0], tall], &all, first)?;
    // The table: every old letter where it is in the larger picture, the new ones behind them.
    let part = size[1] as f32 / tall as f32;
    if part < 1.0 {
        for k in 0..count {
            for o in [16, 24] {
                let at = RECORDS + k * RECORD + o;
                let v = f32::from_bits(word(table, at)) * part;
                put(table, at, &v.to_le_bytes());
            }
        }
    }
    let mut records = Vec::new();
    for (i, ((c, d), (x, y))) in made.iter().zip(&spots).enumerate() {
        let (w, h) = (d.size[0] as i16, d.size[1] as i16);
        for v in [d.left, f.step, d.top, w, h, (h - 2 * MARGIN as i16) * 2] {
            records.extend(v.to_le_bytes());
        }
        for v in [*x as f32 / size[0] as f32, *y as f32 / tall as f32, (x + d.size[0]) as f32 / size[0] as f32, (y + d.size[1]) as f32 / tall as f32] {
            records.extend(v.to_le_bytes());
        }
        records.extend([0u8; 8]);
        list.push((*c as u32, (count + i) as u16));
    }
    list.sort_unstable();
    let mut longer: Vec<u8> = table[lists..lists + 12].to_vec();
    longer.extend((list.len() as u32).to_le_bytes());
    list.iter().for_each(|l| longer.extend(l.1.to_le_bytes()));
    longer.extend((list.len() as u32).to_le_bytes());
    list.iter().for_each(|l| longer.extend(l.0.to_le_bytes()));
    let rest = table[codes + 4 * n..].to_vec();
    table.truncate(lists);
    table.extend(records);
    table.extend(longer);
    let tail = table.len();
    table.extend(rest);
    put(table, COUNT, &((count + made.len()) as u16).to_le_bytes());
    let long = (table.len() - 12) as u32;
    put(table, 8, &long.to_le_bytes());
    if part < 1.0 {
        // (Behind the picture's name: how wide and high it is.)
        let name = table[tail..].windows(6).position(|w| w == b".ctxr\0").ok_or("the picture's name isn't there")?;
        let at = tail + name + 6 + 4;
        let was = word(table, at);
        put(table, at, &(was * (tall / size[1]) as u32).to_le_bytes());
    }
    Ok(made.len())
}

/// The picture's file with this field in it from a row on; above it every level stays the game's own.
fn painted(old: &[u8], size: [usize; 2], field: &[u8], from: usize) -> Result<Vec<u8>, String> {
    use gnm::tiling::{MipLevel, Slices, detile_slice, mip_levels, tile_slice};
    let mut front = old.get(..FRONT).ok_or("the picture is cut short")?.to_vec();
    let color: [u8; 3] = old.get(FRONT..FRONT + 3).ok_or("the picture is cut short")?.try_into().unwrap();
    let (w2, w3) = (word(&front, SECOND + 4), word(&front, SECOND + 8));
    let tiling = (w3 >> 20 & 0x1F) as u8;
    let many = |h: usize| size[0].max(h).ilog2() + 1;
    let levels = many(size[1]);
    // (As many as it can have, as the game's own.)
    let was = (w2 >> 14 & 0x3FFF) as usize + 1;
    if half(&front, LEVELS) as u32 != many(was) || word(&front, BYTES) as usize != old.len() - FRONT {
        return Err("the picture's levels aren't as expected".into());
    }
    put(&mut front, LEVELS, &(levels as u16).to_le_bytes());
    put(&mut front, SECOND + 4, &(w2 & !(0x3FFF << 14) | (size[1] as u32 - 1) << 14).to_le_bytes());
    put(&mut front, SECOND + 8, &(w3 & !(0xF << 16) | (levels - 1) << 16).to_le_bytes());
    let of = |h: usize| mip_levels(size[0] as u32, h as u32, size[0] as u32, 1, 32, tiling, true, many(h), 1, Slices::Layers);
    let bytes = |m: &MipLevel| FRONT + m.offset as usize..FRONT + (m.offset + m.slice_bytes) as usize;
    let (l, theirs) = (of(size[1]), of(was));
    let end = l.iter().map(|m| bytes(m).end).max().ok_or("no levels")?;
    let mut out = vec![0u8; end];
    let (mut now, mut w, mut h) = (field.to_vec(), size[0], size[1]);
    for (k, m) in l.iter().enumerate() {
        let mut px = vec![0u8; (m.width * m.height * 4) as usize];
        for (p, a) in px.chunks_exact_mut(4).zip(&now) {
            p.copy_from_slice(&[color[0], color[1], color[2], *a]);
        }
        if let Some(t) = theirs.get(k) {
            let mut had = vec![0u8; (t.width * t.height * 4) as usize];
            detile_slice(old.get(bytes(t)).ok_or("the picture is cut short")?, &mut had, t.width, t.height, t.pitch, t.pheight, 32, t.mode);
            let rows = (from >> k).min(t.height as usize) * t.width as usize * 4;
            px[..rows].copy_from_slice(&had[..rows]);
        }
        tile_slice(&px, &mut out[bytes(m)], m.width, m.height, m.pitch, m.pheight, 32, m.mode);
        // (The next one: the mean of four.)
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        now = (0..nw * nh)
            .map(|i| {
                let (x, y) = (i % nw * 2, i / nw * 2);
                let p = |x: usize, y: usize| now[y.min(h - 1) * w + x.min(w - 1)] as u32;
                ((p(x, y) + p(x + 1, y) + p(x, y + 1) + p(x + 1, y + 1) + 2) / 4) as u8
            })
            .collect();
        (w, h) = (nw, nh);
    }
    put(&mut front, BYTES, &((end - FRONT) as u32).to_le_bytes());
    out[..FRONT].copy_from_slice(&front);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_square_is_inside_as_far_as_it_is() {
        // Ten by ten, one way round and the other.
        let l = [[0.0, 0.0, 10.0, 0.0], [10.0, 0.0, 10.0, 10.0], [10.0, 10.0, 0.0, 10.0], [0.0, 10.0, 0.0, 0.0]];
        let back: Vec<[f32; 4]> = l.iter().map(|[a, b, c, d]| [*c, *d, *a, *b]).collect();
        for l in [&l[..], &back[..]] {
            assert!((inside(l, 5.0, 3.0) - 3.0).abs() < 1e-4 && (inside(l, 5.0, -2.0) + 2.0).abs() < 1e-4 && (inside(l, 13.0, 14.0) + 5.0).abs() < 1e-4);
        }
    }

    /// With the game's own fonts, where they have been unpacked (`tools/unpack`; the folder in `SOTC_MENU_FONTS`), and this system's: the letters that were there stay as they
    /// were, the new ones are found beside them, and writing the picture back without any gives the same file.
    #[test]
    fn letters_are_added() {
        let Some(d) = std::env::var_os("SOTC_MENU_FONTS").map(std::path::PathBuf::from) else { return };
        // (Each with some letters its script has and the game's font may lack.)
        for (name, language, more) in [
            ("menu-default-japanese", "ja", "質屋距離"),
            ("menu-default-korean", "ko", "창앨뷁"),
            ("menu-default-chinese-simplified", "zh-mo", "键鼠窗"),
            ("menu-default-chinese-traditional", "zh", "鍵鼠窗"),
        ] {
            let (table, picture) = (std::fs::read(d.join(AT).join(format!("{name}.cfon"))).unwrap(), std::fs::read(d.join(AT).join(format!("_ps4/{name}_0.ctxr"))).unwrap());
            let (size, px) = field(&picture).unwrap();
            let again = painted(&picture, size, &px, size[1]).unwrap();
            assert!(again == picture, "{name}: {} bytes differ", again.iter().zip(&picture).filter(|(a, b)| a != b).count());
            let (mut t, mut p) = (table.clone(), picture.clone());
            let wanted: BTreeSet<char> = sotc_config::words::letters(language).into_iter().chain(more.chars()).collect();
            let n = add(&mut t, &mut p, &wanted, &system(language)).unwrap();
            let (old, new) = (letters::Font::read(&table, &picture).unwrap(), letters::Font::read(&t, &p).unwrap());
            println!("{name}: {n} letters added, {} to {} bytes", picture.len(), p.len());
            assert!(n > 0 && wanted.iter().filter(|c| !c.is_whitespace()).all(|c| new.has(*c)), "{name}: without {:?}", wanted.iter().filter(|c| !new.has(**c)).collect::<String>());
            for text in ["AHx19", "%"] {
                assert_eq!(old.width(text), new.width(text));
            }
            if let Some(to) = std::env::var_os("SOTC_MENU_FONTS_OUT") {
                let to = std::path::Path::new(&to);
                std::fs::write(to.join(format!("{name}.cfon")), &t).unwrap();
                std::fs::write(to.join(format!("{name}_0.ctxr")), &p).unwrap();
            }
        }
    }
}
