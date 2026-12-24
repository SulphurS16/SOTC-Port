//! How the launcher's words are written: on Windows by the system itself, in its own font for dialogs and with the player's own settings for text, so that they look as in every other window there;
//! elsewhere with the font that comes along, and the system's for the letters it lacks. (After another port, `crates/launcher/src/words.rs`.)

use canvas::{Area, Canvas, Colour, Font};

/// The size of the words, and of those on the button that matters most.
pub const SIZE: f32 = 12.0;
pub const LARGE: f32 = 13.0;

pub trait Words {
    /// How wide a text is, in pixels, `k` of them for a length of 1.
    fn width(&self, t: &str, k: f32, bold: bool) -> f32;
    /// Writes a line whose middle is at the height `y`, from `x` on, inside `clip` (pixels).
    #[allow(clippy::too_many_arguments)]
    fn write(&self, on: &mut Canvas, t: &str, x: f32, y: f32, k: f32, bold: bool, c: Colour, clip: [f32; 4]);
}

/// The font that comes along, and those that stand in for the letters it lacks.
pub struct Own(Vec<Font>);
impl Own {
    pub fn new(language: &str) -> Own {
        let mut l = vec![Font::new(include_bytes!("../../../assets/fonts/InterVariable.ttf")).expect("the launcher's own font")];
        let noto = |name: &str| ["/usr/share/fonts/truetype/noto", "/usr/share/fonts/noto", "/usr/share/fonts/google-noto"].map(|d| format!("{d}/{name}-Regular.ttf")).to_vec();
        let mut files: Vec<String> = match language {
            "ja" => vec!["/System/Library/Fonts/\u{30D2}\u{30E9}\u{30AE}\u{30CE}\u{89D2}\u{30B4}\u{30B7}\u{30C3}\u{30AF} W3.ttc".into(), "C:/Windows/Fonts/YuGothM.ttc".into()],
            "ko" => vec!["/System/Library/Fonts/AppleSDGothicNeo.ttc".into(), "C:/Windows/Fonts/malgun.ttf".into()],
            "zh" => vec!["/System/Library/Fonts/PingFang.ttc".into(), "/System/Library/Fonts/STHeiti Light.ttc".into(), "C:/Windows/Fonts/msjh.ttc".into()],
            "zh-mo" => vec!["/System/Library/Fonts/PingFang.ttc".into(), "/System/Library/Fonts/STHeiti Light.ttc".into(), "C:/Windows/Fonts/msyh.ttc".into()],
            "ar" => [noto("NotoSansArabic"), vec!["/System/Library/Fonts/GeezaPro.ttc".into(), "C:/Windows/Fonts/segoeui.ttf".into()]].concat(),
            "th" => [noto("NotoSansThai"), vec!["/System/Library/Fonts/ThonburiUI.ttc".into(), "C:/Windows/Fonts/LeelawUI.ttf".into()]].concat(),
            _ => Vec::new(),
        };
        if matches!(language, "ja" | "ko" | "zh" | "zh-mo") {
            files.extend(["/usr/share/fonts/opentype/noto", "/usr/share/fonts/noto-cjk", "/usr/share/fonts/google-noto-cjk"].map(|d| format!("{d}/NotoSansCJK-Regular.ttc")));
        }
        l.extend(files.iter().find_map(|p| Font::new(&std::fs::read(p).ok()?).ok()));
        Own(l)
    }
    /// The text in pieces that one font has all letters of.
    fn pieces(&self, t: &str) -> Vec<(&Font, String)> {
        let mut out: Vec<(usize, String)> = Vec::new();
        for c in sotc_config::words::drawn(t).chars() {
            let f = self.0.iter().position(|f| f.has(c)).unwrap_or(0);
            match out.last_mut() {
                Some(p) if p.0 == f || c == ' ' => p.1.push(c),
                _ => out.push((f, c.to_string())),
            }
        }
        out.into_iter().map(|(f, t)| (&self.0[f], t)).collect()
    }
}
fn size(k: f32, bold: bool) -> f32 {
    if bold { LARGE * k } else { SIZE * k }
}
impl Words for Own {
    fn width(&self, t: &str, k: f32, bold: bool) -> f32 {
        self.pieces(t).iter().map(|(f, t)| f.width(size(k, bold), t)).sum()
    }
    fn write(&self, on: &mut Canvas, t: &str, x: f32, y: f32, k: f32, bold: bool, c: Colour, clip: [f32; 4]) {
        let mut x = x;
        for (f, t) in self.pieces(t) {
            x = f.write(on, x, y, size(k, bold), &t, c, Area::new(clip[0], clip[1], clip[2], clip[3]));
        }
    }
}

#[cfg(windows)]
pub mod system {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use windows_sys::Win32::Foundation::SIZE as Extent;
    use windows_sys::Win32::Graphics::Gdi::*;
    use windows_sys::Win32::UI::HiDpi::SystemParametersInfoForDpi;
    use windows_sys::Win32::UI::WindowsAndMessaging::{NONCLIENTMETRICSW, SPI_GETNONCLIENTMETRICS};

    /// The picture a line is written on before it goes back to the window's.
    const WIDE: i32 = 2048;
    const HIGH: i32 = 128;

    /// Windows' own words.
    pub struct Gdi {
        dc: HDC,
        bits: *mut u32,
        fonts: RefCell<HashMap<(i32, bool), HFONT>>,
    }
    impl Gdi {
        pub fn new(language: &str) -> Option<Gdi> {
            // SAFETY: a drawing place in memory and a picture for it, kept until the program ends.
            unsafe {
                let dc = CreateCompatibleDC(std::ptr::null_mut());
                let mut about: BITMAPINFO = std::mem::zeroed();
                about.bmiHeader = BITMAPINFOHEADER { biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32, biWidth: WIDE, biHeight: -HIGH, biPlanes: 1, biBitCount: 32, ..std::mem::zeroed() };
                let mut bits = std::ptr::null_mut();
                let b = CreateDIBSection(dc, &about, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
                if dc.is_null() || b.is_null() || bits.is_null() {
                    return None;
                }
                SelectObject(dc, b as _);
                SetBkMode(dc, TRANSPARENT as _);
                if language == "ar" {
                    SetTextAlign(dc, TA_RTLREADING);
                }
                Some(Gdi { dc, bits: bits as *mut u32, fonts: RefCell::default() })
            }
        }
        /// The font of the system's dialogs, as large as the desktop has it there; the bold one a tenth larger.
        fn font(&self, k: f32, bold: bool) -> HFONT {
            let dpi = (k * 96.0).round() as i32;
            *self.fonts.borrow_mut().entry((dpi, bold)).or_insert_with(|| {
                // SAFETY: a record of the size it says it has.
                unsafe {
                    let mut m: NONCLIENTMETRICSW = std::mem::zeroed();
                    m.cbSize = std::mem::size_of::<NONCLIENTMETRICSW>() as u32;
                    SystemParametersInfoForDpi(SPI_GETNONCLIENTMETRICS, m.cbSize, &mut m as *mut _ as *mut _, 0, dpi as u32);
                    let mut f = m.lfMessageFont;
                    if bold {
                        f.lfHeight = f.lfHeight * 110 / 100;
                        f.lfWeight = 600;
                    }
                    CreateFontIndirectW(&f)
                }
            })
        }
        fn extent(&self, w: &[u16]) -> Extent {
            let mut e = Extent { cx: 0, cy: 0 };
            // SAFETY: the text's letters and their number.
            unsafe { GetTextExtentPoint32W(self.dc, w.as_ptr(), w.len() as i32, &mut e) };
            e
        }
    }
    impl Words for Gdi {
        fn width(&self, t: &str, k: f32, bold: bool) -> f32 {
            let w: Vec<u16> = sotc_config::words::marked(t).encode_utf16().collect();
            // SAFETY: a font made above.
            unsafe { SelectObject(self.dc, self.font(k, bold) as _) };
            self.extent(&w).cx as f32
        }
        fn write(&self, on: &mut Canvas, t: &str, x: f32, y: f32, k: f32, bold: bool, c: Colour, clip: [f32; 4]) {
            let w: Vec<u16> = sotc_config::words::marked(t).encode_utf16().collect();
            // SAFETY: as above.
            unsafe { SelectObject(self.dc, self.font(k, bold) as _) };
            let e = self.extent(&w);
            let (left, top) = (x.round() as i32, (y - e.cy as f32 / 2.0).round() as i32);
            // (With a margin: letters may reach beyond their own width.)
            let (from, high) = (left - 4, e.cy.min(HIGH));
            let wide = (e.cx + 8).min(WIDE);
            let px = |v: f32| v.round() as i32;
            let area = [from.max(px(clip[0])).max(0), top.max(px(clip[1])).max(0), (from + wide).min(px(clip[2])).min(on.w as i32), (top + high).min(px(clip[3])).min(on.h as i32)];
            if area[2] <= area[0] || area[3] <= area[1] {
                return;
            }
            // (Both keep a point as 0x--RRGGBB.)
            let each = |on: &mut Canvas, f: &dyn Fn(&mut [u32], &mut [u32])| {
                for v in area[1]..area[3] {
                    let (at, n) = (v as usize * on.w + area[0] as usize, (area[2] - area[0]) as usize);
                    // SAFETY: a part of a row of the picture made above: `area` is inside of what the line covers.
                    let row = unsafe { std::slice::from_raw_parts_mut(self.bits.add(((v - top) * WIDE + area[0] - from) as usize), n) };
                    f(&mut on.px[at..at + n], row);
                }
            };
            each(on, &|p, q| q.copy_from_slice(p));
            // SAFETY: the text's letters; everything drawn is done before the bits are read.
            unsafe {
                let b = c.map(|v| (v * 255.0).round() as u32);
                SetTextColor(self.dc, b[0] | b[1] << 8 | b[2] << 16);
                TextOutW(self.dc, 4, 0, w.as_ptr(), w.len() as i32);
                GdiFlush();
            }
            each(on, &|p, q| p.iter_mut().zip(q).for_each(|(p, q)| *p = *q | 0xFF00_0000));
        }
    }
}

/// The system's own words where it has some for us, else ours.
pub fn best(language: &str) -> Box<dyn Words> {
    #[cfg(windows)]
    if std::env::var_os("SOTC_LAUNCHER_OWN_FONT").is_none()
        && let Some(g) = system::Gdi::new(language)
    {
        return Box::new(g);
    }
    Box::new(Own::new(language))
}
