//! Looking into a frame: any texture or target as a picture file (control command `native look NAME`), and a list of them.

use super::core;
use gnm::gpu::{Access, Buffer, Format, Region, Submission};
use gnm::textures::Texture;
use parking_lot::Mutex;
use std::sync::Arc;

/// Names asked for, and the level and layer.
static ASKED: Mutex<Vec<(String, u32, u32)>> = Mutex::new(Vec::new());

/// `look NAME [level] [layer]`: every texture whose name has NAME in it, as it is at the end of the next frame; `list [NAME]`.
pub fn control(line: &str) {
    let mut w = line.split_whitespace();
    match w.next() {
        Some("look") => {
            let name = w.next().unwrap_or("").to_string();
            let n = |w: Option<&str>| w.and_then(|v| v.parse().ok()).unwrap_or(0);
            let (level, layer) = (n(w.next()), n(w.next()));
            ASKED.lock().push((name, level, layer));
        }
        Some("list") => {
            let name = w.next().unwrap_or("");
            core().textures.each(|i, t| {
                if t.name.contains(name) && (name.is_empty() || !t.name.starts_with("a file's")) {
                    let d = t.image.desc;
                    crate::info!("native: texture {i} {}: {}x{}x{} layers {} mips {} {:?} (seen as {:?}, level {}, layers {}..{}) {:?}", t.name, d.width, d.height, d.depth, d.layers, d.mips, d.format, t.format, t.t.first_mip, t.t.first_layer, t.t.last_layer, t.use_);
                }
            });
        }
        // watch HASH [runs] [words of each table]
        Some("watch") => {
            let name = w.next().unwrap_or("");
            let n = |w: Option<&str>, d| w.and_then(|v| v.parse().ok()).unwrap_or(d);
            gnm::watch::ask(name, n(w.next(), 1), n(w.next(), 256));
        }
        _ => crate::warn!("native: look NAME [level] [layer] | list [NAME] | watch HASH [runs] [words]"),
    }
}

/// A picture on its way: the copy, what it is of.
pub struct Taken {
    b: Buffer,
    w: u32,
    h: u32,
    format: Format,
    name: String,
}

/// Copies of what was asked for, to go behind the frame's lists.
pub fn take(l: &mut Vec<Submission>) -> Vec<Taken> {
    let asked = std::mem::take(&mut *ASKED.lock());
    let mut out = vec![];
    for (name, level, layer) in asked {
        let mut found: Vec<Arc<Texture>> = vec![];
        core().textures.each(|i, t| {
            if (t.name.contains(&name) || name.parse() == Ok(i)) && !found.iter().any(|f| Arc::ptr_eq(&f.image, &t.image)) && found.len() < 8 {
                found.push(t.clone());
            }
        });
        if found.is_empty() {
            crate::warn!("native: no texture is called {name}");
        }
        for (k, t) in found.into_iter().enumerate() {
            match copy(&t, level, layer) {
                Ok((s, mut x)) => {
                    l.push(s);
                    x.name = format!("{}{}", t.name.replace([' ', '\'', '/'], "_"), if k > 0 { format!("_{k}") } else { String::new() });
                    out.push(x);
                }
                Err(e) => crate::warn!("native: {}: {e}", t.name),
            }
        }
    }
    out
}

fn copy(t: &Texture, level: u32, layer: u32) -> Result<(Submission, Taken), String> {
    let g = core().g;
    let d = t.image.desc;
    let (level, deep) = (level.min(d.mips - 1), d.depth > 1);
    let (w, h) = ((d.width >> level).max(1), (d.height >> level).max(1));
    let bytes = if t.is_depth() { 4 } else { d.format.bytes() };
    let size = if d.format.is_block() { (w.div_ceil(4) * h.div_ceil(4) * bytes) as u64 } else { (w * h * bytes) as u64 };
    let b = g.readback_buffer(size)?;
    let mut c = g.commands()?;
    c.buffers(Access::All, Access::CopyFrom);
    c.barriers();
    let r = Region { mip: level, layer: if deep { 0 } else { layer.min(d.layers - 1) }, layers: 1, offset: [0, 0, if deep { layer.min(d.depth - 1) as i32 } else { 0 }], size: [w, h, 1] };
    c.copy_from_image(&t.image, &r, &b, 0, false);
    c.buffers(Access::CopyTo, Access::All);
    Ok((c.finish(), Taken { b, w, h, format: if t.is_depth() { Format(41) } else { t.format }, name: String::new() }))
}

fn half(v: u16) -> f32 {
    let (s, e, m) = ((v >> 15) as u32, (v >> 10 & 31) as u32, (v & 1023) as u32);
    let f = match (e, m) {
        (0, _) => m as f32 / 16_777_216.0,
        (31, 0) => f32::INFINITY,
        (31, _) => f32::NAN,
        _ => f32::from_bits((e + 112) << 23 | m << 13),
    };
    if s != 0 { -f } else { f }
}
/// A float of 11 or 10 bits.
fn small(v: u32, m: u32) -> f32 {
    half(((v >> m & 31) << 10 | (v & ((1 << m) - 1)) << (10 - m)) as u16)
}

/// Writes the pictures once the card has done the submission: `<name>.png`, and a line with the least and largest number.
pub fn save(l: Vec<Taken>, submission: u64) {
    if l.is_empty() {
        return;
    }
    let Some(dir) = crate::run_dir() else { return };
    std::thread::spawn(move || {
        if submission == 0 || !core().g.wait(submission) {
            return;
        }
        for t in l {
            let n = (t.w * t.h) as usize;
            let per = t.format.bytes() as usize;
            if t.format.is_block() || n == 0 {
                crate::warn!("native: {}: no pictures of compressed textures yet", t.name);
                continue;
            }
            // SAFETY: the card is done with the buffer.
            let s = unsafe { std::slice::from_raw_parts(t.b.ptr(), n * per) };
            let mut px: Vec<[f32; 4]> = Vec::with_capacity(n);
            for p in s.chunks_exact(per) {
                let u16_at = |i: usize| u16::from_le_bytes([p[2 * i], p[2 * i + 1]]);
                let u32_at = |i: usize| u32::from_le_bytes([p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]]);
                px.push(match t.format.0 {
                    9 | 10 => [half(u16_at(0)), half(u16_at(1)), half(u16_at(2)), half(u16_at(3))],
                    11 => std::array::from_fn(|i| u16_at(i) as f32 / 65535.0),
                    2 => std::array::from_fn(|i| f32::from_bits(u32_at(i))),
                    16 => [f32::from_bits(u32_at(0)), f32::from_bits(u32_at(1)), 0.0, 1.0],
                    34 => [half(u16_at(0)), half(u16_at(1)), 0.0, 1.0],
                    41 => [f32::from_bits(u32_at(0)); 4],
                    54 => [half(u16_at(0)); 4],
                    24 => {
                        let v = u32_at(0);
                        [(v & 1023) as f32 / 1023.0, (v >> 10 & 1023) as f32 / 1023.0, (v >> 20 & 1023) as f32 / 1023.0, (v >> 30) as f32 / 3.0]
                    }
                    26 => {
                        let v = u32_at(0);
                        [small(v & 0x7FF, 6), small(v >> 11 & 0x7FF, 6), small(v >> 22, 5), 1.0]
                    }
                    _ => match per {
                        1 => [p[0] as f32 / 255.0; 4],
                        2 => [p[0] as f32 / 255.0, p[1] as f32 / 255.0, 0.0, 1.0],
                        _ => std::array::from_fn(|i| p[i] as f32 / 255.0),
                    },
                });
            }
            let one = matches!(t.format.0, 41 | 54);
            let (mut lo, mut hi, mut bad, mut sum) = ([f32::MAX; 4], [f32::MIN; 4], 0, [0f64; 4]);
            for p in &px {
                if p.iter().any(|v| !v.is_finite()) {
                    bad += 1;
                    continue;
                }
                for i in 0..4 {
                    (lo[i], hi[i]) = (lo[i].min(p[i]), hi[i].max(p[i]));
                    sum[i] += p[i] as f64;
                }
            }
            crate::info!("native: {} {}x{} {:?}: least {lo:?}, largest {hi:?}, mean {:?}, {bad} not numbers", t.name, t.w, t.h, t.format, sum.map(|s| (s / n as f64) as f32));
            let mut out = Vec::with_capacity(n * 4);
            for p in &px {
                for i in 0..3 {
                    // (One number: from the least to the largest; colours: by a curve that keeps bright ones apart.)
                    let v = if one { (p[0] - lo[0]) / (hi[0] - lo[0]).max(1e-9) } else if matches!(t.format.0, 2 | 9 | 10 | 16 | 26 | 34) { (p[i].max(0.0) / (1.0 + p[i].max(0.0) * 0.3)).powf(1.0 / 2.2) } else { p[i] };
                    out.push((v.clamp(0.0, 1.0) * 255.0) as u8);
                }
                out.push(255);
            }
            let f = dir.join(format!("look_{}.png", t.name));
            match std::fs::write(&f, crate::gpu::texdump::png(t.w, t.h, &out)) {
                Ok(()) => crate::info!("native: written {}", f.display()),
                Err(e) => crate::warn!("native: {}: {e}", f.display()),
            }
        }
    });
}
