//! Achievements: the title's trophies (`sceNpTrophyUnlockTrophy`, recorded
//! locally by `hle::libs::online`, the platinum granted as the console does)
//! shown as a pop-up the port draws over the frame (`gpu::vk::post`) -- the
//! trophy's own icon from the package's `trophy00.trp`, "Trophy Unlocked",
//! its name and grade when the set's names were prepared (`sotc-prep
//! trophies`, or `extract --trophy-key`: encrypted in the package; their
//! decrypted files in `<cache>\trophies` or beside trophy00.trp) -- one
//! after another, and listed in the PC menu.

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
    /// The platinum it counts towards (TROPCONF's `pid`; -1: none).
    pub pid: Option<i32>,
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

/// Where the prepared names may be: `<cache>\trophies` (`sotc-prep
/// trophies --out`), then beside the game's trophy00.trp (`sotc-prep extract
/// --trophy-key`).
fn name_dirs() -> Vec<std::path::PathBuf> {
    let mut dirs = vec![sotc_config::paths::Paths::current().cache.join("trophies")];
    if let Some(p) = crate::hle::kernel::fs::host_path_existing("/app0/sce_sys/trophy") {
        dirs.push(p);
    }
    dirs
}

/// The prepared names: TROP_<language>.SFM, else TROP.SFM, with the grades,
/// hidden flags and platinum links of TROPCONF.SFM.
fn names() -> Vec<Trophy> {
    let lang = crate::hle::libs::app::system_language();
    let Some(dir) = name_dirs().into_iter().find(|d| d.join("TROPCONF.SFM").is_file()) else { return Vec::new() };
    let main = std::fs::read_to_string(dir.join(format!("TROP_{lang:02}.SFM"))).or_else(|_| std::fs::read_to_string(dir.join("TROP.SFM"))).unwrap_or_default();
    let conf = std::fs::read_to_string(dir.join("TROPCONF.SFM")).unwrap_or_default();
    let mut out = parse(&main);
    for c in parse(&conf) {
        match out.iter_mut().find(|t| t.id == c.id) {
            Some(t) => {
                t.grade = t.grade.or(c.grade);
                t.hidden |= c.hidden;
                t.pid = t.pid.or(c.pid);
            }
            None => out.push(c),
        }
    }
    out
}

/// The platinum to grant now: the set's platinum when it is still locked
/// and every trophy counting towards it is unlocked (none without the
/// prepared names: the grades are in the encrypted TROPCONF).
pub fn platinum_due(unlocked: &[i32]) -> Option<u32> {
    platinum_due_in(&set().trophies, unlocked)
}

fn platinum_due_in(trophies: &[Trophy], unlocked: &[i32]) -> Option<u32> {
    let p = trophies.iter().find(|t| t.grade == Some('P'))?.id;
    if unlocked.contains(&(p as i32)) {
        return None;
    }
    let towards: Vec<&Trophy> = trophies.iter().filter(|t| t.pid == Some(p as i32)).collect();
    (!towards.is_empty() && towards.iter().all(|t| unlocked.contains(&(t.id as i32)))).then_some(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_platinum_comes_with_the_last_trophy() {
        let xml = "<trophyconf><trophy id=\"000\" hidden=\"no\" ttype=\"P\" pid=\"-1\"><name>All</name></trophy>\
                   <trophy id=\"001\" hidden=\"no\" ttype=\"G\" pid=\"000\"><name>A</name><detail>Do A</detail></trophy>\
                   <trophy id=\"002\" hidden=\"yes\" ttype=\"B\" pid=\"000\"><name>B &amp; C</name></trophy></trophyconf>";
        let t = parse(xml);
        assert_eq!(t.len(), 3);
        assert_eq!((t[0].grade, t[0].pid, t[1].pid), (Some('P'), Some(-1), Some(0)));
        assert_eq!(t[1].detail.as_deref(), Some("Do A"));
        assert_eq!((t[2].name.as_deref(), t[2].hidden), (Some("B & C"), true));
        assert_eq!(platinum_due_in(&t, &[1]), None);
        assert_eq!(platinum_due_in(&t, &[1, 2]), Some(0));
        assert_eq!(platinum_due_in(&t, &[0, 1, 2]), None);
        // (Without the prepared names no grade is known: no platinum.)
        let bare: Vec<Trophy> = (0..3).map(|id| Trophy { id, ..Default::default() }).collect();
        assert_eq!(platinum_due_in(&bare, &[0, 1, 2]), None);
    }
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
                pid: attr(tag, "pid").and_then(|v| v.parse().ok()),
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
    let (head, name, detail) = words(id);
    card(&head, &name, detail.as_deref(), Some(icon(id)), frame_h)
}

/// What trophy `id`'s pop-up says: a heading, its name, and what it was for.
fn words(id: u32) -> (String, String, Option<String>) {
    let t = set().trophies.iter().find(|t| t.id == id).cloned().unwrap_or(Trophy { id, ..Default::default() });
    let head = match grade_name(t.grade) {
        "" => "Trophy Unlocked".to_string(),
        g => format!("{g} Trophy Unlocked"),
    };
    (head, t.name.unwrap_or_else(|| format!("Trophy {}", t.id + 1)), t.detail)
}

/// A pop-up in the game's font and manner (`ask::card`), as the native renderer shows it; with letters that font lacks, or before it is there, as `card` draws it with
/// the system's. Colours times how much they cover.
fn drawn(head: &str, name: &str, detail: Option<&str>, icon: Option<Option<(u32, u32, Vec<u8>)>>, frame_h: u32) -> ((u32, u32), Vec<u8>) {
    let picture = icon.as_ref().map(|i| i.as_ref().map(|(w, h, px)| crate::ask::Picture { size: [*w as usize, *h as usize], px: px.clone() }));
    // (As large as the HUD.)
    let size = crate::native::hud::HUD.load(std::sync::atomic::Ordering::Relaxed) as f32 / 100.0;
    if let Some(([w, h], px)) = crate::ask::card(head, name, detail, picture, frame_h as f32 / 1080.0 * size) {
        return ((w, h), px);
    }
    let (w, h, mut px) = card(head, name, detail, icon, frame_h);
    for p in px.chunks_exact_mut(4) {
        let a = p[3] as u32;
        (0..3).for_each(|i| p[i] = (p[i] as u32 * a / 255) as u8);
    }
    ((w, h), px)
}

/// The pop-up's card: the heading, the larger line and, for a trophy, its
/// details beside its icon in a light frame (`icon`: Some, its picture when
/// there is one), or the two lines alone (None: a notice).
fn card(head: &str, name: &str, detail: Option<&str>, icon: Option<Option<(u32, u32, Vec<u8>)>>, frame_h: u32) -> (u32, u32, Vec<u8>) {
    let k = frame_h as f32 / 1080.0;
    let (w, h) = if detail.is_some() { ((660.0 * k) as u32, (132.0 * k) as u32) } else { ((560.0 * k) as u32, (112.0 * k) as u32) };
    const SS: i32 = 4;
    let (sw, sh) = (w as i32 * SS, h as i32 * SS);
    let pad = (14.0 * k) as i32 * SS;
    let icon_px = if icon.is_some() { h as i32 * SS - 2 * pad } else { -pad };
    let tx = pad * 2 + icon_px;
    let mut lines = vec![(head, (21.0 * k) as i32 * SS, 500, tx, pad + (6.0 * k) as i32 * SS), (name, (30.0 * k) as i32 * SS, 600, tx, pad + (34.0 * k) as i32 * SS)];
    if let Some(d) = detail {
        lines.push((d, (18.0 * k) as i32 * SS, 400, tx, pad + (74.0 * k) as i32 * SS));
    }
    let mask = unsafe { text_mask(sw, sh, &lines) };
    let framed = icon.is_some();
    let ic = icon.flatten();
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
            if framed && ix >= -1 && iy >= -1 && ix <= isz && iy <= isz {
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
            // The text: the heading in the game's warm gray, the name
            // near-white, the details a lighter gray.
            let mut cov = [0f32; 3];
            for dy in 0..SS {
                for dx in 0..SS {
                    let v = mask[((y * SS + dy) * sw + x * SS + dx) as usize] as f32 / 255.0;
                    let yy = y * SS + dy;
                    let line = if yy < pad + (32.0 * k) as i32 * SS {
                        0
                    } else if yy < pad + (72.0 * k) as i32 * SS {
                        1
                    } else {
                        2
                    };
                    cov[line] += v;
                }
            }
            let cv = cov.map(|v| v / (SS * SS) as f32);
            for k2 in 0..3 {
                c[k2] += ([186.0, 176.0, 150.0][k2] - c[k2]) * cv[0];
                c[k2] += ([244.0, 242.0, 236.0][k2] - c[k2]) * cv[1];
                c[k2] += ([206.0, 200.0, 186.0][k2] - c[k2]) * cv[2];
            }
            a = a.max(cv[0]).max(cv[1]).max(cv[2]);
            let o = ((y as u32 * w + x as u32) * 4) as usize;
            out[o..o + 3].copy_from_slice(&c.map(|v| v.round().clamp(0.0, 255.0) as u8));
            out[o + 3] = (a * 255.0).round() as u8;
        }
    }
    (w, h, out)
}

/// The set's names decrypted with a trophy key the player copied
/// (Achievements > Trophy Names): `sotc_trophy` on the game's trophy00.trp
/// and npbind.dat, written into `<cache>\trophies`; told in a notice. The
/// key itself is not kept.
pub fn key_from_clipboard() {
    names_from_key(clipboard_text());
}

/// As `key_from_clipboard` with the key's text given (control `trophykey`).
pub fn key_from_text(text: &str) {
    names_from_key(Some(text.to_string()));
}

fn names_from_key(text: Option<String>) {
    // (Err: the notice's short line, the log's reason.)
    let r = (|| -> Result<(), (&'static str, String)> {
        let text = text.ok_or(("Copy the key first", "no text on the clipboard".to_string()))?;
        let key = sotc_trophy::parse_key(text.trim()).map_err(|e| ("Not a trophy key", e))?;
        let trp_path = crate::hle::kernel::fs::host_path_existing("/app0/sce_sys/trophy/trophy00.trp").ok_or(("No trophy file found", "the game's sce_sys/trophy/trophy00.trp is missing".to_string()))?;
        let trp = std::fs::read(&trp_path).map_err(|e| ("No trophy file found", format!("{}: {e}", trp_path.display())))?;
        let npbind = crate::hle::kernel::fs::host_path_existing("/app0/sce_sys/npbind.dat").and_then(|p| std::fs::read(p).ok());
        let d = sotc_trophy::decrypt_set(&trp, npbind.as_deref(), &key).map_err(|e| ("This key does not fit", e))?;
        let out = sotc_config::paths::Paths::current().cache.join("trophies");
        sotc_trophy::write_set(&d, &out).map_err(|e| ("Could not save them", e))?;
        crate::info!("achievements: the set {} decrypted with the pasted key into {} ({} files)", d.np_comm_id, out.display(), d.files.len());
        Ok(())
    })();
    match r {
        Ok(()) => notice("Trophy names ready", "Shown from the next start"),
        Err((short, why)) => {
            crate::warn!("achievements: trophy names not decrypted: {why}");
            notice("Trophy names not decrypted", short);
        }
    }
}

/// The clipboard's text (CF_UNICODETEXT).
fn clipboard_text() -> Option<String> {
    use windows_sys::Win32::System::DataExchange::{CloseClipboard, GetClipboardData, OpenClipboard};
    use windows_sys::Win32::System::Memory::{GlobalLock, GlobalUnlock};
    const CF_UNICODETEXT: u32 = 13;
    unsafe {
        if OpenClipboard(std::ptr::null_mut()) == 0 {
            return None;
        }
        let h = GetClipboardData(CF_UNICODETEXT);
        let text = if h.is_null() {
            None
        } else {
            let p = GlobalLock(h as _) as *const u16;
            let t = (!p.is_null()).then(|| {
                let mut n = 0;
                while *p.add(n) != 0 && n < 4096 {
                    n += 1;
                }
                String::from_utf16_lossy(std::slice::from_raw_parts(p, n))
            });
            GlobalUnlock(h as _);
            t
        };
        CloseClipboard();
        text
    }
}

/// A pop-up: a trophy's, or a notice's two lines.
enum Popup {
    Trophy(u32),
    Notice(String, String),
}

/// Pop-ups waiting for the one on screen (a trophy and the platinum it
/// completes come together), and whether their thread runs.
static QUEUE: parking_lot::Mutex<(std::collections::VecDeque<Popup>, bool)> = parking_lot::Mutex::new((std::collections::VecDeque::new(), false));

/// A notice in the pop-up's place (a heading and a line), after the ones
/// before it: what the player should know at once (an upscaler that could
/// not run).
pub fn notice(head: &str, text: &str) {
    crate::info!("notice: {head}: {text}");
    show(Popup::Notice(head.to_string(), text.to_string()));
}

/// How long a pop-up stays (its fade included) before the next one.
const SHOWN: Duration = Duration::from_secs(6);

/// A trophy unlocked for the first time: its pop-up for six seconds, after
/// the ones before it; the PC menu's hidden rows learn of it.
pub fn unlocked(id: u32) {
    crate::pcmenu::trophies_changed();
    show(Popup::Trophy(id));
}

fn show(p: Popup) {
    let mut q = QUEUE.lock();
    q.0.push_back(p);
    if q.1 {
        return;
    }
    q.1 = true;
    drop(q);
    let r = std::thread::Builder::new().name("achievement".into()).spawn(|| {
        loop {
            let next = {
                let mut q = QUEUE.lock();
                let next = q.0.pop_front();
                if next.is_none() {
                    q.1 = false;
                }
                next
            };
            let Some(p) = next else { return };
            let (fw, fh) = crate::gpu::vk::window::output_size();
            if crate::native::on() {
                let (size, px) = match &p {
                    Popup::Trophy(id) => {
                        let (head, name, detail) = words(*id);
                        drawn(&head, &name, detail.as_deref(), Some(icon(*id)), fh)
                    }
                    Popup::Notice(head, text) => drawn(head, text, None, None, fh),
                };
                crate::native::show_card(size, px, SHOWN);
                if let Popup::Trophy(id) = p {
                    crate::info!("achievements: trophy {id} pop-up shown");
                }
                std::thread::sleep(SHOWN + Duration::from_millis(200));
                continue;
            }
            let (w, h, rgba) = match &p {
                Popup::Trophy(id) => compose(*id, fh),
                Popup::Notice(head, text) => card(head, text, None, None, fh),
            };
            let k = fh as f32 / 1080.0;
            // (Top centre, inside the 16:9 HUD area on wider frames.)
            let x = (fw as i32 - w as i32) / 2;
            let y = (40.0 * k) as i32;
            crate::gpu::vk::post::show(crate::gpu::vk::post::Overlay { rgba, w, h, x, y, until: Instant::now() + SHOWN, fade: Duration::from_millis(500) });
            if let Popup::Trophy(id) = p {
                crate::info!("achievements: trophy {id} pop-up shown");
            }
            std::thread::sleep(SHOWN + Duration::from_millis(300));
        }
    });
    if r.is_err() {
        QUEUE.lock().1 = false;
    }
}
