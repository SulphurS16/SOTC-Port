//! Achievements: the title's trophies (`sceNpTrophyUnlockTrophy`, recorded
//! locally by `hle::libs::online`) shown as a pop-up the port draws over the
//! frame (`gpu::vk::post`) -- the trophy's own icon from the package's
//! `trophy00.trp`, "Trophy Unlocked", its name and grade when the set's names
//! were prepared (`sotc-prep trophies`: encrypted in the package; their
//! decrypted files in `<cache>\trophies`) -- and listed in the PC menu.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Default)]
pub struct Trophy {
    pub id: u32,
    pub name: Option<String>,
    pub detail: Option<String>,
    /// B, S, G or P.
    pub grade: Option<char>,
    pub hidden: bool,
}

pub struct Set {
    pub trophies: Vec<Trophy>,
    trp: Vec<u8>,
    /// TROPnnn.PNG entries: (id, offset, size).
    icons: Vec<(u32, usize, usize)>,
}

fn be32(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(o..o + 4)?.try_into().ok()?))
}

fn be64(b: &[u8], o: usize) -> Option<u64> {
    Some(u64::from_be_bytes(b.get(o..o + 8)?.try_into().ok()?))
}

/// The title's trophy set (read once).
pub fn set() -> &'static Set {
    static SET: OnceLock<Set> = OnceLock::new();
    SET.get_or_init(|| {
        let mut s = Set { trophies: Vec::new(), trp: Vec::new(), icons: Vec::new() };
        if let Some(p) = crate::hle::kernel::fs::host_path_existing("/app0/sce_sys/trophy/trophy00.trp") {
            s.trp = std::fs::read(p).unwrap_or_default();
        }
        let b = &s.trp;
        if b.len() >= 0x60 && b[..4] == [0xDC, 0xA2, 0x4D, 0x00] {
            let n = be32(b, 0x10).unwrap_or(0) as usize;
            for i in 0..n {
                let e = 0x60 + i * 0x40;
                let Some(name) = b.get(e..e + 32) else { break };
                let name = String::from_utf8_lossy(name.split(|&c| c == 0).next().unwrap_or(&[])).into_owned();
                let (Some(off), Some(size)) = (be64(b, e + 32), be64(b, e + 40)) else { break };
                let id = name.strip_prefix("TROP").and_then(|r| r.strip_suffix(".PNG")).and_then(|d| d.parse::<u32>().ok());
                if let Some(id) = id.filter(|_| (off + size) as usize <= b.len()) {
                    s.icons.push((id, off as usize, size as usize));
                }
            }
        }
        s.icons.sort();
        let names = names();
        s.trophies = s.icons.iter().map(|&(id, _, _)| names.iter().find(|t| t.id == id).cloned().unwrap_or(Trophy { id, ..Default::default() })).collect();
        crate::info!("achievements: {} trophies, {} with names{}", s.trophies.len(), s.trophies.iter().filter(|t| t.name.is_some()).count(), if names.is_empty() { " (names not prepared: sotc-prep trophies)" } else { "" });
        s
    })
}

/// The prepared names: TROP_<language>.SFM, else TROP.SFM, with the grades
/// and hidden flags of TROPCONF.SFM.
fn names() -> Vec<Trophy> {
    let dir = sotc_config::paths::Paths::current().cache.join("trophies");
    let lang = crate::hle::libs::app::system_language();
    let main = std::fs::read_to_string(dir.join(format!("TROP_{lang:02}.SFM"))).or_else(|_| std::fs::read_to_string(dir.join("TROP.SFM"))).unwrap_or_default();
    let conf = std::fs::read_to_string(dir.join("TROPCONF.SFM")).unwrap_or_default();
    let mut out = parse(&main);
    for c in parse(&conf) {
        match out.iter_mut().find(|t| t.id == c.id) {
            Some(t) => {
                t.grade = t.grade.or(c.grade);
                t.hidden |= c.hidden;
            }
            None => out.push(c),
        }
    }
    out
}

fn attr(tag: &str, name: &str) -> Option<String> {
    let k = format!("{name}=\"");
    let i = tag.find(&k)? + k.len();
    Some(tag[i..].split('"').next()?.to_string())
}

fn unescape(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&")
}

fn element(body: &str, name: &str) -> Option<String> {
    let open = format!("<{name}>");
    let i = body.find(&open)? + open.len();
    let j = body[i..].find(&format!("</{name}>"))?;
    Some(unescape(body[i..i + j].trim()))
}

/// The `<trophy id=.. hidden=.. ttype=..>` elements of a trophy XML.
fn parse(xml: &str) -> Vec<Trophy> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(i) = rest.find("<trophy ") {
        rest = &rest[i..];
        let Some(end_tag) = rest.find('>') else { break };
        let tag = &rest[..end_tag];
        let body_end = rest.find("</trophy>").unwrap_or(rest.len());
        let body = &rest[end_tag + 1..body_end.max(end_tag + 1)];
        if let Some(id) = attr(tag, "id").and_then(|v| v.parse().ok()) {
            out.push(Trophy {
                id,
                name: element(body, "name"),
                detail: element(body, "detail"),
                grade: attr(tag, "ttype").and_then(|g| g.chars().next()),
                hidden: attr(tag, "hidden").is_some_and(|h| h == "yes"),
            });
        }
        rest = &rest[body_end.min(rest.len())..];
        if rest.starts_with("</trophy>") {
            rest = &rest[9..];
        } else if body_end == rest.len() {
            break;
        }
    }
    out
}

/// A trophy's icon as RGBA (from its PNG in the trophy file).
fn icon(id: u32) -> Option<(u32, u32, Vec<u8>)> {
    let s = set();
    let &(_, off, size) = s.icons.iter().find(|e| e.0 == id)?;
    png_rgba(&s.trp[off..off + size])
}

/// 8-bit RGB or RGBA, non-interlaced PNGs (the trophy icons) as RGBA.
fn png_rgba(png: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    if png.get(..8)? != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let (mut w, mut h, mut ct, mut idat) = (0u32, 0u32, 0u8, Vec::new());
    let mut o = 8;
    while o + 8 <= png.len() {
        let n = be32(png, o)? as usize;
        let ty = png.get(o + 4..o + 8)?;
        let data = png.get(o + 8..o + 8 + n)?;
        match ty {
            b"IHDR" => {
                w = be32(data, 0)?;
                h = be32(data, 4)?;
                if data[8] != 8 || data[12] != 0 {
                    return None;
                }
                ct = data[9];
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        o += 12 + n;
    }
    let bpp = match ct {
        6 => 4,
        2 => 3,
        _ => return None,
    };
    let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&idat).ok()?;
    let stride = w as usize * bpp;
    if raw.len() < (stride + 1) * h as usize {
        return None;
    }
    let mut out = vec![0u8; w as usize * h as usize * 4];
    let mut prev = vec![0u8; stride];
    let mut line = vec![0u8; stride];
    for y in 0..h as usize {
        let f = raw[y * (stride + 1)];
        line.copy_from_slice(&raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)]);
        for x in 0..stride {
            let a = if x >= bpp { line[x - bpp] as i32 } else { 0 };
            let b = prev[x] as i32;
            let c = if x >= bpp { prev[x - bpp] as i32 } else { 0 };
            let p = match f {
                1 => a,
                2 => b,
                3 => (a + b) / 2,
                4 => {
                    let (pa, pb, pc) = ((b - c).abs(), (a - c).abs(), (a + b - 2 * c).abs());
                    if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    }
                }
                _ => 0,
            };
            line[x] = (line[x] as i32 + p) as u8;
        }
        for x in 0..w as usize {
            let o = (y * w as usize + x) * 4;
            out[o..o + 3].copy_from_slice(&line[x * bpp..x * bpp + 3]);
            out[o + 3] = if bpp == 4 { line[x * bpp + 3] } else { 255 };
        }
        std::mem::swap(&mut prev, &mut line);
    }
    Some((w, h, out))
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// The pop-up's text rendered as a coverage mask (`w` x `h`, 4x supersampled
/// by the caller): `lines` of (text, height, weight, top).
unsafe fn text_mask(w: i32, h: i32, lines: &[(&str, i32, i32, i32, i32)]) -> Vec<u8> {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::Graphics::Gdi::*;
    unsafe {
        let dc = CreateCompatibleDC(std::ptr::null_mut());
        let mut bmi: BITMAPINFO = std::mem::zeroed();
        bmi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
        bmi.bmiHeader.biWidth = w;
        bmi.bmiHeader.biHeight = -h;
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;
        let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
        let bmp = CreateDIBSection(dc, &bmi, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
        let old = SelectObject(dc, bmp);
        std::ptr::write_bytes(bits as *mut u8, 0, (w * h * 4) as usize);
        SetBkMode(dc, TRANSPARENT as i32);
        SetTextColor(dc, 0x00FF_FFFF);
        let face = wide("Palatino Linotype");
        for &(text, height, weight, left, top) in lines {
            let font = CreateFontW(-height, 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET as u32, OUT_TT_PRECIS as u32, CLIP_DEFAULT_PRECIS as u32, ANTIALIASED_QUALITY as u32, (DEFAULT_PITCH | FF_ROMAN) as u32, face.as_ptr());
            let of = SelectObject(dc, font);
            let t = wide(text);
            let mut rc = RECT { left, top, right: w - height / 2, bottom: top + height * 2 };
            DrawTextW(dc, t.as_ptr(), t.len() as i32 - 1, &mut rc, DT_LEFT | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS);
            SelectObject(dc, of);
            DeleteObject(font);
        }
        GdiFlush();
        let px = bits as *const u32;
        let mask = (0..(w * h) as usize).map(|i| (*px.add(i) >> 16) as u8).collect();
        SelectObject(dc, old);
        DeleteObject(bmp);
        DeleteDC(dc);
        mask
    }
}

fn grade_name(g: Option<char>) -> &'static str {
    match g {
        Some('P') => "Platinum",
        Some('G') => "Gold",
        Some('S') => "Silver",
        Some('B') => "Bronze",
        _ => "",
    }
}

/// The pop-up for trophy `id` at a frame `frame_h` pixels high: a dark band
/// fading out at its right end, the icon in a light frame, "Trophy
/// Unlocked" and the name in the game's serif style.
pub fn compose(id: u32, frame_h: u32) -> (u32, u32, Vec<u8>) {
    let t = set().trophies.iter().find(|t| t.id == id).cloned().unwrap_or(Trophy { id, ..Default::default() });
    let k = frame_h as f32 / 1080.0;
    let (w, h) = ((560.0 * k) as u32, (112.0 * k) as u32);
    const SS: i32 = 4;
    let (sw, sh) = (w as i32 * SS, h as i32 * SS);
    let pad = (14.0 * k) as i32 * SS;
    let icon_px = h as i32 * SS - 2 * pad;
    let tx = pad * 2 + icon_px;
    let head = match grade_name(t.grade) {
        "" => "Trophy Unlocked".to_string(),
        g => format!("{g} Trophy Unlocked"),
    };
    let name = t.name.clone().unwrap_or_else(|| format!("Trophy {}", t.id + 1));
    let lines = [(head.as_str(), (21.0 * k) as i32 * SS, 500, tx, pad + (6.0 * k) as i32 * SS), (name.as_str(), (30.0 * k) as i32 * SS, 600, tx, pad + (36.0 * k) as i32 * SS)];
    let mask = unsafe { text_mask(sw, sh, &lines) };
    let ic = icon(id);
    let mut out = vec![0u8; (w * h * 4) as usize];
    let ipad = pad / SS;
    let isz = icon_px / SS;
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            // The band: dark, its last fifth fading out.
            let fade = ((w as f32 - x as f32) / (w as f32 * 0.2)).clamp(0.0, 1.0);
            let mut c = [22.0f32, 21.0, 19.0];
            let mut a = 0.82 * fade;
            // The icon, framed by a light line.
            let (ix, iy) = (x - ipad, y - ipad);
            if ix >= -1 && iy >= -1 && ix <= isz && iy <= isz {
                if ix < 0 || iy < 0 || ix == isz || iy == isz {
                    c = [206.0, 203.0, 196.0];
                    a = 1.0;
                } else if let Some((iw, ih, ref rgba)) = ic {
                    let sx = (ix as u32 * iw / isz as u32).min(iw - 1);
                    let sy = (iy as u32 * ih / isz as u32).min(ih - 1);
                    let o = ((sy * iw + sx) * 4) as usize;
                    let ia = rgba[o + 3] as f32 / 255.0;
                    for k2 in 0..3 {
                        c[k2] += (rgba[o + k2] as f32 - c[k2]) * ia;
                    }
                    a = a.max(ia);
                }
            }
            // The text: the heading in the game's warm gray, the name near-white.
            let mut cov = [0f32; 2];
            for dy in 0..SS {
                for dx in 0..SS {
                    let v = mask[((y * SS + dy) * sw + x * SS + dx) as usize] as f32 / 255.0;
                    let line = if y * SS + dy < pad + (34.0 * k) as i32 * SS { 0 } else { 1 };
                    cov[line] += v;
                }
            }
            let (c0, c1) = (cov[0] / (SS * SS) as f32, cov[1] / (SS * SS) as f32);
            for k2 in 0..3 {
                c[k2] += ([186.0, 176.0, 150.0][k2] - c[k2]) * c0;
                c[k2] += ([244.0, 242.0, 236.0][k2] - c[k2]) * c1;
            }
            a = a.max(c0).max(c1);
            let o = ((y as u32 * w + x as u32) * 4) as usize;
            out[o..o + 3].copy_from_slice(&c.map(|v| v.round().clamp(0.0, 255.0) as u8));
            out[o + 3] = (a * 255.0).round() as u8;
        }
    }
    (w, h, out)
}

/// A trophy unlocked for the first time: its pop-up for six seconds.
pub fn unlocked(id: u32) {
    std::thread::Builder::new()
        .name("achievement".into())
        .spawn(move || {
            let (_, fh) = crate::gpu::vk::window::render_size();
            let (w, h, rgba) = compose(id, fh);
            let k = fh as f32 / 1080.0;
            let (fw, _) = crate::gpu::vk::window::render_size();
            // (Top centre, inside the 16:9 HUD area on wider frames.)
            let x = (fw as i32 - w as i32) / 2;
            let y = (40.0 * k) as i32;
            crate::gpu::vk::post::show(crate::gpu::vk::post::Overlay { rgba, w, h, x, y, until: Instant::now() + Duration::from_secs(6), fade: Duration::from_millis(500) });
            crate::info!("achievements: trophy {id} pop-up shown");
        })
        .ok();
}
