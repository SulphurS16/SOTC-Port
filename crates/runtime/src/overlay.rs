//! The performance overlay: frames a second, the 1 % low, the frame time, the processor's and the graphics card's load, in the
//! top left corner of the picture (`perf_overlay` in settings.txt, the PC page's row, `SOTC_OVERLAY=1`). General: the renderer
//! hands it each frame's length and copies the pixels it makes into its picture. The font is the port's own (5 x 7, drawn for
//! it), so nothing of anyone's is in it.

use parking_lot::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// 0: settings.txt's choice; 1 off, 2 on (the PC page's change while the game runs).
static LIVE: AtomicU32 = AtomicU32::new(0);

pub fn set(on: bool) {
    LIVE.store(if on { 2 } else { 1 }, Relaxed);
}

pub fn on() -> bool {
    match LIVE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => std::env::var("SOTC_OVERLAY").map_or_else(|_| crate::config::settings().perf_overlay, |v| v == "1"),
    }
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
    /// Frames of the last two seconds: when each was shown and how long it took (ms).
    frames: std::collections::VecDeque<(Instant, f32)>,
    lines: Vec<String>,
    told: Instant,
    load: Instant,
    cpu_gpu: Option<(f64, f64)>,
    /// Pictures shown that lie between two frames, in the last second.
    between: std::collections::VecDeque<Instant>,
}

static STATS: Mutex<Option<Stats>> = Mutex::new(None);

/// A frame was shown, `ms` after the one before.
pub fn frame(ms: f32) {
    let now = Instant::now();
    let mut g = STATS.lock();
    let s = g.get_or_insert_with(|| Stats { frames: Default::default(), lines: vec![], told: now - Duration::from_secs(1), load: now - Duration::from_secs(2), cpu_gpu: None, between: Default::default() });
    s.frames.push_back((now, ms));
    while s.frames.front().is_some_and(|f| now - f.0 > Duration::from_secs(2)) {
        s.frames.pop_front();
    }
}

/// A picture between two frames was shown.
pub fn between() {
    if let Some(s) = STATS.lock().as_mut() {
        let now = Instant::now();
        s.between.push_back(now);
        while s.between.front().is_some_and(|t| now - *t > Duration::from_secs(1)) {
            s.between.pop_front();
        }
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
    if now - s.load >= Duration::from_secs(1) {
        s.load = now;
        s.cpu_gpu = crate::envmon::load();
    }
    // Frames a second over the last half second; the 1 % low over two seconds (the frame time 99 % of frames are shorter
    // than, as frames a second); the median frame time.
    let half = s.frames.iter().filter(|f| now - f.0 <= Duration::from_millis(500)).count();
    let mut t: Vec<f32> = s.frames.iter().map(|f| f.1).collect();
    t.sort_by(f32::total_cmp);
    let q = |p: f32| t.get(((t.len().max(1) - 1) as f32 * p) as usize).copied().unwrap_or(0.0);
    let low = q(0.99);
    let mut l = vec![format!("{:>4} FPS  1% LOW {:>4}", half * 2, if low > 0.0 { (1000.0 / low).round() as u32 } else { 0 }), format!("{:>5.2} MS", q(0.5))];
    if let Some((cpu, gpu)) = s.cpu_gpu {
        l[1] += &format!("  CPU {:>3.0}%  GPU {:>3.0}%", cpu, gpu);
    }
    // (With pictures between them: how many are shown in all.)
    let more = s.between.iter().filter(|t| now - **t <= Duration::from_millis(500)).count();
    if more > 0 {
        l.push(format!("{:>4} SHOWN WITH IN-BETWEEN", (half + more) * 2));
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
