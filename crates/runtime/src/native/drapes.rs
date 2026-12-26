//! How fast cloth moves (`native drapes on|tell|off`): the capes, cloths and dresses whose corners the processor makes, each by how far its corners go in a frame seen from the middle of them
//! all, over the frame's time. The same scene at two frame rates has to give the same speeds: 2026-12-26, after the owner saw cloth in a cutscene move much too fast.

use super::patch::rd;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// A piece's half second: when it began (the game's clock), its frames and their time, the ways of its corners in it, the farthest in one frame (as a speed).
#[derive(Clone, Copy, Default)]
struct Bin {
    begun: f64,
    frames: u32,
    time: f64,
    way: f64,
    most: f64,
}
/// How long one is, seconds of the game's clock.
const LONG: f64 = 0.5;

pub static ON: AtomicBool = AtomicBool::new(false);
/// The scene's time (`f64` bits), as the frame last looked at has it.
pub static AT: AtomicU64 = AtomicU64::new(0);
/// By the piece's corners' stream's model: how many corners it has, and its half seconds.
static SEEN: Mutex<Option<HashMap<u64, (u32, Vec<Bin>)>>> = Mutex::new(None);

pub fn clear() {
    *SEEN.lock() = None;
}

/// A piece's corners in this frame and in the one before it.
pub fn went(model: u64, now: u64, before: u64, corners: u32) {
    let step = crate::bytime::last_step() as f64;
    if !(step > 1e-5) || corners < 8 {
        return;
    }
    let each = (corners / 64).max(1);
    // SAFETY: the engine's two sets of corners of a piece it is about to hand on, three numbers each.
    let ways: Vec<[f64; 3]> = (0..corners)
        .step_by(each as usize)
        .map(|k| unsafe {
            let [a, b]: [[f32; 3]; 2] = [rd(now + 12 * k as u64), rd(before + 12 * k as u64)];
            std::array::from_fn(|i| (a[i] - b[i]) as f64)
        })
        .collect();
    let n = ways.len() as f64;
    let mean: [f64; 3] = std::array::from_fn(|i| ways.iter().map(|w| w[i]).sum::<f64>() / n);
    let own = ways.iter().map(|w| (0..3).map(|i| (w[i] - mean[i]).powi(2)).sum::<f64>().sqrt()).sum::<f64>() / n;
    if !own.is_finite() {
        return;
    }
    let mut s = SEEN.lock();
    let l = &mut s.get_or_insert_default().entry(model).or_insert((corners, Vec::new())).1;
    let at = f64::from_bits(AT.load(Relaxed));
    if l.last().is_none_or(|b| at - b.begun >= LONG) {
        l.push(Bin { begun: at, ..Bin::default() });
    }
    let b = l.last_mut().unwrap();
    (b.frames, b.time, b.way, b.most) = (b.frames + 1, b.time + step, b.way + own, b.most.max(own / step));
}

/// What was seen since it was switched on, into `drapes.txt` of the run's folder: a line for each half second of a piece (when, corners, frames, metres a second in the mean and at most).
pub fn write() {
    let s = SEEN.lock();
    let mut l: Vec<String> = s.iter().flatten().flat_map(|(m, (n, b))| b.iter().filter(|b| b.time > 0.0).map(move |b| format!("{:.3} {m:x} {n} {} {:.4} {:.4}", b.begun, b.frames, b.way / b.time, b.most))).collect();
    l.sort_by(|a, b| a.split(' ').next().unwrap().parse::<f64>().unwrap_or(0.0).total_cmp(&b.split(' ').next().unwrap().parse::<f64>().unwrap_or(0.0)));
    let Some(f) = crate::run_dir().map(|d| d.join("drapes.txt")) else { return };
    match std::fs::write(&f, l.join("\n") + "\n") {
        Ok(()) => crate::info!("native: cloth: {} half seconds of {} pieces in {}", l.len(), s.as_ref().map_or(0, |s| s.len()), f.display()),
        Err(e) => crate::warn!("native: cloth: {e}"),
    }
}
