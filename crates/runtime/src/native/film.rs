//! Films for comparing the game at several frame rates (`bytime`): every so many frames a picture, made smaller, into one file.
//!
//! `native film NAME EVERY COUNT [PART]`: from the next frame on, every EVERY-th frame's picture, PART times smaller each way (box filter, 3),
//! COUNT of them, into `film_NAME.raw` of the run's folder: "SOTCFILM", width and height (u32 each), then the pictures, eight-bit RGB.
//! "native: film NAME: N pictures" in the log when it is written. Read by `tools/run/film.py`. Beside it `film_NAME.txt`: for each
//! picture the time its frame ended (ms since the start) and the step the game took for it (ms), to tell a jump after a long frame from
//! something that appears or vanishes (`tools/run/pops.py`); and which part of the way to the next of the engine's frames it lies at (0:
//! it is one; the pictures between them, `between`, are filmed too).

use super::core;
use gnm::gpu::{Buffer, Image, Submission};
use parking_lot::Mutex;
use std::io::Write;
use std::sync::mpsc::{Sender, channel};
use std::sync::Arc;

struct Film {
    name: String,
    every: u32,
    left: u32,
    part: u32,
    seen: u32,
}

static FILM: Mutex<Option<Film>> = Mutex::new(None);

pub fn start(name: &str, every: u32, count: u32, part: u32) {
    let name: String = name.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
    crate::info!("native: film {name}: every {every} frames, {count} pictures, {part} times smaller");
    *FILM.lock() = Some(Film { name, every: every.max(1), left: count.max(1), part: part.clamp(1, 8), seen: 0 });
}

enum Piece {
    Picture { b: Buffer, w: u32, h: u32, submission: u64, ms: f64, step: f32, part: f32 },
    End,
}

/// At a frame's end with its picture (or behind one between two frames, that `way` along): a copy for the film if this one is one of its,
/// recorded into `l`; what is returned hands it to the writer once its submission is known.
pub fn take(i: &Arc<Image>, l: &mut Vec<Submission>, way: f32) -> Option<impl FnOnce(u64) + use<>> {
    static NOW: Mutex<Option<(String, Sender<Piece>)>> = Mutex::new(None);
    let mut g = FILM.lock();
    let f = g.as_mut()?;
    let mut now = NOW.lock();
    if now.as_ref().is_none_or(|w| w.0 != f.name) {
        let path = crate::run_dir()?.join(format!("film_{}.raw", f.name));
        *now = Some((f.name.clone(), writer(path, f.name.clone(), f.part)));
    }
    let n = f.seen;
    f.seen += 1;
    if n % f.every != 0 {
        return None;
    }
    let (s, b) = super::frame::capture(i).map_err(|e| crate::error!("native: film: {e}")).ok()?;
    l.push(s);
    f.left -= 1;
    let last = f.left == 0;
    let to = now.as_ref()?.1.clone();
    if last {
        *g = None;
        *now = None;
    }
    let (w, h) = (i.desc.width, i.desc.height);
    let (ms, step) = (crate::log::elapsed_ms(), crate::bytime::last_step());
    Some(move |submission: u64| {
        let _ = to.send(Piece::Picture { b, w, h, submission, ms, step, part: way });
        if last {
            let _ = to.send(Piece::End);
        }
    })
}

/// The thread that writes one film, picture by picture in their order.
fn writer(path: std::path::PathBuf, name: String, part: u32) -> Sender<Piece> {
    let (to, from) = channel::<Piece>();
    let r = std::thread::Builder::new().name("film".into()).spawn(move || {
        let mut out: Option<std::io::BufWriter<std::fs::File>> = None;
        let mut times = String::new();
        let mut n = 0;
        for p in from {
            match p {
                Piece::End => break,
                Piece::Picture { b, w, h, submission, ms, step, part: way } => {
                    if submission == 0 || !core().g.wait(submission) {
                        continue;
                    }
                    times.push_str(&format!("{n} {ms:.3} {:.3} {way:.3}\n", step * 1000.0));
                    let (sw, sh) = (w / part, h / part);
                    if out.is_none() {
                        let Ok(f) = std::fs::File::create(&path) else { return crate::warn!("native: film {}: can't be written", path.display()) };
                        let mut f = std::io::BufWriter::with_capacity(1 << 22, f);
                        let _ = f.write_all(b"SOTCFILM").and_then(|_| f.write_all(&sw.to_le_bytes())).and_then(|_| f.write_all(&sh.to_le_bytes()));
                        out = Some(f);
                    }
                    // SAFETY: the card is done with the buffer, four bytes a pixel (ten bits a channel).
                    let s = unsafe { std::slice::from_raw_parts(b.ptr() as *const u32, (w * h) as usize) };
                    let mut px = Vec::with_capacity((sw * sh * 3) as usize);
                    let k = part * part;
                    for y in 0..sh {
                        for x in 0..sw {
                            let mut c = [0u32; 3];
                            for dy in 0..part {
                                let row = ((y * part + dy) * w + x * part) as usize;
                                for v in &s[row..row + part as usize] {
                                    c[0] += (v >> 2) & 0xFF;
                                    c[1] += (v >> 12) & 0xFF;
                                    c[2] += (v >> 22) & 0xFF;
                                }
                            }
                            px.extend(c.map(|c| (c / k) as u8));
                        }
                    }
                    if let Some(f) = out.as_mut() {
                        let _ = f.write_all(&px);
                    }
                    n += 1;
                }
            }
        }
        if let Some(mut f) = out {
            let _ = f.flush();
            let _ = std::fs::write(path.with_extension("txt"), times);
        }
        crate::info!("native: film {name}: {n} pictures");
    });
    if let Err(e) = r {
        crate::warn!("native: film: {e}");
    }
    to
}
