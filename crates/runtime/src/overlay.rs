//! The performance overlay in the top left corner of the picture (`perf_overlay` in settings.txt, the PC page's row, `SOTC_OVERLAY=fps|detailed`): how many pictures a second are shown, and in detail
//! the 1 % low, the time from one to the next, the processor's and the graphics card's load and the delay from the controls. One number with all pictures in it, those between the game's frames too
//! (the owner, 2026-12-28; until then these had a line of their own). General: whoever shows a picture says so, and copies the pixels made here into the window's image. The font is the port's own
//! (5 x 7, drawn for it), so nothing of anyone's is in it.

use parking_lot::Mutex;
use sotc_config::settings::Overlay;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// 0: settings.txt's choice; else the PC page's change while the game runs, and one.
static LIVE: AtomicU32 = AtomicU32::new(0);

pub fn set(to: Overlay) {
    LIVE.store(1 + Overlay::ALL.iter().position(|o| *o == to).unwrap_or(0) as u32, Relaxed);
}

fn mode() -> Overlay {
    static TOLD: std::sync::OnceLock<Overlay> = std::sync::OnceLock::new();
    match LIVE.load(Relaxed) {
        0 => *TOLD.get_or_init(|| std::env::var("SOTC_OVERLAY").ok().and_then(|v| Overlay::parse(&v)).unwrap_or(crate::config::settings().perf_overlay)),
        n => Overlay::ALL[(n as usize - 1).min(Overlay::ALL.len() - 1)],
    }
}
pub fn on() -> bool {
    mode() != Overlay::Off
}

/// Glyphs, 5 wide and 7 high: each row's bits, the leftmost the highest of five.
fn glyph(c: char) -> [u8; 7] {
    match c {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '.' => [0, 0, 0, 0, 0, 0x0C, 0x0C],
        '-' => [0, 0, 0, 0x1F, 0, 0, 0],
        _ => [0; 7],
    }
}

/// Text in pixels, 4 bytes each in the order `order` names (indices of red, green, blue, alpha), on a dark box: (width, height,
/// pixels). `scale`: pixels a font pixel.
pub fn draw(lines: &[String], scale: u32, order: [usize; 4]) -> (u32, u32, Vec<u8>) {
    let s = scale.max(1) as usize;
    let (cw, ch, pad) = (6 * s, 9 * s, 4 * s);
    let cols = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0);
    let (w, h) = (cols * cw + 2 * pad - s, lines.len() * ch + 2 * pad - 2 * s);
    let mut px = vec![0u8; w * h * 4];
    let mut put = |x: usize, y: usize, rgba: [u8; 4]| {
        let at = (y * w + x) * 4;
        for (k, v) in rgba.iter().enumerate() {
            px[at + order[k]] = *v;
        }
    };
    for y in 0..h {
        for x in 0..w {
            put(x, y, [16, 16, 16, 255]);
        }
    }
    for (row, l) in lines.iter().enumerate() {
        for (col, c) in l.chars().enumerate() {
            let g = glyph(c.to_ascii_uppercase());
            for (gy, bits) in g.iter().enumerate() {
                for gx in 0..5 {
                    if bits >> (4 - gx) & 1 == 1 {
                        for dy in 0..s {
                            for dx in 0..s {
                                put(pad + col * cw + gx * s + dx, pad + row * ch + gy * s + dy, [235, 235, 235, 255]);
                            }
                        }
                    }
                }
            }
        }
    }
    (w as u32, h as u32, px)
}

struct Stats {
    /// The pictures shown in the last two seconds: when each was, and how long after the one before it (ms).
    shown: std::collections::VecDeque<(Instant, f32)>,
    last: Option<Instant>,
    lines: Vec<String>,
    told: Instant,
    load: Instant,
    cpu_gpu: Option<(f64, f64)>,
}

static STATS: Mutex<Option<Stats>> = Mutex::new(None);

/// A picture went to the display: one of the game's frames, or one between two.
pub fn shown() {
    if !on() {
        return;
    }
    let now = Instant::now();
    let mut g = STATS.lock();
    let s = g.get_or_insert_with(|| Stats { shown: Default::default(), last: None, lines: vec![], told: now - Duration::from_secs(1), load: now - Duration::from_secs(2), cpu_gpu: None });
    if let Some(l) = s.last.replace(now) {
        s.shown.push_back((now, (now - l).as_secs_f32() * 1e3));
    }
    while s.shown.front().is_some_and(|f| now - f.0 > Duration::from_secs(2)) {
        s.shown.pop_front();
    }
}

/// The overlay's lines; new ones twice a second, else the last (with a flag that they're new).
pub fn lines() -> (Vec<String>, bool) {
    let now = Instant::now();
    let mut g = STATS.lock();
    let Some(s) = g.as_mut() else { return (vec![], false) };
    if now - s.told < Duration::from_millis(500) && !s.lines.is_empty() {
        return (s.lines.clone(), false);
    }
    s.told = now;
    // (Over the last half second, but at least so many pictures that a slow game's number stands still.)
    let rate = |t: &mut dyn Iterator<Item = &(Instant, f32)>| {
        let (mut n, mut ms) = (0, 0.0);
        for f in t {
            if n >= 8 && now - f.0 > Duration::from_millis(500) {
                break;
            }
            (n, ms) = (n + 1, ms + f.1);
        }
        if ms > 0.0 { (n as f32 * 1e3 / ms).round() as u32 } else { 0 }
    };
    let fps = rate(&mut s.shown.iter().rev());
    if mode() != Overlay::Detailed {
        s.lines = vec![format!("{fps:>4} FPS")];
        return (s.lines.clone(), true);
    }
    if now - s.load >= Duration::from_secs(1) {
        s.load = now;
        s.cpu_gpu = crate::envmon::load();
    }
    // The 1 % low over two seconds (99 % of the pictures come after a shorter time, said as a rate); the time from one to the next, the middle one.
    let mut t: Vec<f32> = s.shown.iter().map(|f| f.1).collect();
    t.sort_by(f32::total_cmp);
    let q = |p: f32| t.get(((t.len().max(1) - 1) as f32 * p) as usize).copied().unwrap_or(0.0);
    let low = q(0.99);
    let mut l = vec![format!("{fps:>4} FPS  1% LOW {:>4}", if low > 0.0 { (1000.0 / low).round() as u32 } else { 0 }), format!("{:>5.2} MS", q(0.5))];
    if let Some((cpu, gpu)) = s.cpu_gpu {
        l[1] += &format!("  CPU {:>3.0}%  GPU {:>3.0}%", cpu, gpu);
    }
    // (From when the game reads the controls to the card being done with the frame.)
    if let Some(ms) = crate::native::latency::recent() {
        l.push(format!("{ms:>5.1} MS LATENCY"));
    }
    s.lines = l;
    (s.lines.clone(), true)
}

#[cfg(test)]
mod tests {
    #[test]
    fn draws_text() {
        let (w, h, px) = super::draw(&["240 FPS".into(), "1% LOW 198".into()], 2, [2, 1, 0, 3]);
        assert_eq!(px.len(), (w * h * 4) as usize);
        // Some pixels are the text's, the rest the box's.
        assert!(px.chunks(4).any(|p| p[0] == 235) && px.chunks(4).any(|p| p[0] == 16));
    }
}
