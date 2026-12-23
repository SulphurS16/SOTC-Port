//! How the game's camera moves, where it goes by the picture instead of by time. On the console all pictures are equally long, 33 ms or 17, and
//! none of this shows. Here they are short, and seldom two alike. (Found by the check of a ride's pictures, `watching`, on 2026-12-23: the grass was
//! smeared away in single pictures, what the owner had seen in a ride on 2026-12-21. docs/native/ENGINE.md, "What goes by the frame".)
//!
//! **Shakes** (0x58fa00 adds up to ten at once: the sway at a gallop, a colossus's steps, blows). Each is a motion whose keys lie 1/30 s apart, read
//! with straight lines between them, that begins with its first key as it is, and begins again from there when its last is reached. A first key
//! that isn't nothing, or a last one that isn't the first once more, comes over one picture like any other step. The gallop's sway (44 keys, its
//! last nothing at all, its first 0.16 degrees off) hopped once every 1.47 s, five points at 2560x1440, and since the blur of what moves is as
//! long as the camera is fast, that one picture was smeared as a whole. Here such a step takes 1/30 s at any rate: what is left of it goes evenly
//! over the first key's time.
//!
//! **Dragging** (0x7acfd0). The view turns after who it follows as a trailer does, by how far the place it looks at went in this frame; and that way
//! is smoothed over some frames first. So the turn was as large in a frame of 5 ms as in one of 12: in every turn on horseback one picture was
//! smeared and the next sharp. Here what is kept of it is a speed: before each frame it is brought to that frame's length. And what is too little
//! to count, 3 mm a frame, is as much in a second as on the console: at 240 pictures a second the view didn't turn after a slow walk at all.
//!
//! **What is too small to count** (57 places in the camera's arithmetic): an angle that changes by less than 0.0001 in a frame stays as it is. That is
//! 0.17 degrees a second at 30 pictures and 1.4 at 240, where every movement that eases out would end with a jerk. Here it shrinks with the frame.

use super::patch::{own, rd, redirect, wr};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

own! {
    frame(also): 0x79ec10, fn(f32), frame;
    shake(also): 0x58e2f0, fn(u64, u64, u64, u64, u64, u64, u64) -> u64, shake;
    drag(also): 0x7acfd0, fn(f32, u64, u64, u64) -> u64, drag;
}

/// `native camera 0|1`: as the game has it, or mended.
pub static MENDED: AtomicBool = AtomicBool::new(true);

/// How many keys a motion has (0x5fc5d0).
const KEYS: u64 = 0x5fc5d0;
/// A shake: what it is (its +0x2C: of which kind; 8 of 0x38: one that is added to the camera), the time it is at, in keys, that of the frame
/// before, all the time it ran, its motion.
const TIME: u64 = 0x1C;
const ALL: u64 = 0x2C;
const MOTION: u64 = 0xB8;
/// What a shake is, in words: 43. Those that are added: its turn (twice), its way (twice), the same of the place looked at.
const WORDS: usize = 43;
const ADDED: [usize; 6] = [5, 13, 17, 21, 29, 33];

/// Works out a shake for this frame into `out`.
extern "sysv64" fn shake(out: u64, at: u64, eye: u64, target: u64, a: u64, looked: u64, b: u64) -> u64 {
    let Some(game) = own::shake() else { return 0 };
    // SAFETY: the engine's own objects at the entry of its function, which has nothing but this frame's time from the last call.
    unsafe {
        let what: u64 = rd(at);
        let (now, all): (f32, f32) = (rd(at + TIME), rd(at + ALL));
        let within = what != 0 && rd::<u32>(what + 0x2C) & 0x38 == 8 && (0.0..1.0).contains(&now) && MENDED.load(Relaxed);
        let gap = within.then(|| {
            let read = |key: f32| {
                let kept: [f32; 2] = rd(at + TIME);
                wr(at + TIME, [key, key]);
                let mut o = [0f32; WORDS + 1];
                game(o.as_mut_ptr() as u64, at, eye, target, a, looked, b);
                wr(at + TIME, kept);
                o
            };
            // (In its first round it comes from nothing.)
            let last = if all - now > 0.5 {
                let keys: extern "sysv64" fn(u64) -> u64 = std::mem::transmute(super::patch::base() + KEYS);
                read((keys(rd(at + MOTION)) as i16 as f32 - 1.0).max(0.0))
            } else {
                [0.0; WORDS + 1]
            };
            let first = read(0.0);
            ADDED.map(|k| [0, 1, 2].map(|i| last[k + i] - first[k + i]))
        });
        let r = game(out, at, eye, target, a, looked, b);
        if let (Some(g), true) = (gap, r & 0xFF != 0) {
            for (k, g) in ADDED.iter().zip(g) {
                let p = out + 4 * *k as u64;
                let v: [f32; 3] = rd(p);
                if g.iter().all(|x| x.is_finite()) {
                    wr(p, [0, 1, 2].map(|i| v[i] + g[i] * (1.0 - now)));
                }
            }
        }
        r
    }
}

// --- What is too small to count ---------------------------------------------------------------------------------------------------

/// Radians in a frame, and metres in one, below which the engine leaves things as they are; at 30 pictures a second.
const ANGLE: f32 = 1e-4;
const WAY: f32 = 0.003;
/// Where they are read from instead of the engine's constants (0: not in place).
static LIMITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Functions of the camera's arithmetic that compare an angle's change in a frame with `ANGLE`: from, to (offsets), the engine's constant.
#[rustfmt::skip]
const SMALL: [(u32, u32, u64); 24] = [
    (0x6bbe60, 0x6bbf00, 0x12749c4), (0x6bbf00, 0x6bbfa0, 0x12749d8), (0x6bc0f0, 0x6bc4b0, 0x12749f8), (0x6bc4f0, 0x6bc6d0, 0x1274a18), (0x6bc6d0, 0x6bcae0, 0x1274a38), (0x6bcae0, 0x6bcea0, 0x1274a58),
    (0x6bcea0, 0x6bcf70, 0x1274a78), (0x6bcf70, 0x6bd1b0, 0x1274a84), (0x6bd370, 0x6bd520, 0x1274aa0), (0x6bd520, 0x6bd690, 0x1274ab8), (0x6bd690, 0x6bd7c0, 0x1274ad4), (0x6bd7c0, 0x6bd9f0, 0x1274ae4),
    (0x6bd9f0, 0x6bdab0, 0x1274b00), (0x6bdab0, 0x6bdb20, 0x1274b04), (0x6bdb20, 0x6bdc20, 0x1274b10), (0x6bdc20, 0x6bdcd0, 0x1274b14), (0x6be240, 0x6be330, 0x1274b50), (0x6be330, 0x6be3e0, 0x1274b60),
    (0x6be440, 0x6be510, 0x1274b74), (0x6c1090, 0x6c13f0, 0x1274c40), (0x7abf60, 0x7ac010, 0x1286988), (0x7b8090, 0x7b8440, 0x12871a0), (0x7bc690, 0x7bcbf0, 0x1287224), (0x7bcd80, 0x7bd100, 0x1287234),
];
const MORE_SMALL: [(u32, u32, u64); 2] = [(0x7bd340, 0x7bd950, 0x128723c), (0x7cf490, 0x7d06a0, 0x1288920)];
/// The dragging's two looks at `WAY`.
const LITTLE_WAY: (u32, u32, u64) = (0x7adb80, 0x7adc50, 0x12869c4);

/// Lets those places read our numbers. How many it were (33 all told).
pub fn install(p: &mut crate::patch::Patcher) -> usize {
    let mut n = 0;
    let mut give = |k: usize, v: f32, l: &[(u32, u32, u64)]| {
        let Some(at) = p.alloc_data(&v.to_le_bytes()) else { return crate::error!("native: the camera: no room for its limits") };
        LIMITS[k].store(at, Relaxed);
        for &(lo, hi, from) in l {
            let there = p.image.get(from as usize..from as usize + 4) == Some(&v.to_le_bytes()[..]);
            let m = if there { redirect(p, lo, hi, from, at.wrapping_sub(p.base)) } else { 0 };
            if m == 0 {
                crate::warn!("native: the camera: +{lo:#x} reads another limit");
            }
            n += m;
        }
    };
    give(0, ANGLE, &SMALL);
    give(1, WAY, &[LITTLE_WAY]);
    let (at, base) = (LIMITS[0].load(Relaxed), p.base);
    if at != 0 {
        n += MORE_SMALL.iter().map(|&(lo, hi, from)| redirect(p, lo, hi, from, at.wrapping_sub(base))).sum::<usize>();
    }
    n
}

/// A frame of this length against one of the console's longest.
fn part(step: f32) -> f32 {
    if MENDED.load(Relaxed) && step > 0.0 { (step * 30.0).clamp(0.01, 1.0) } else { 1.0 }
}

/// The cameras' turn in a frame, the step it takes: the limits are for it.
extern "sysv64" fn frame(step: f32) {
    for (l, v) in LIMITS.iter().zip([ANGLE, WAY]) {
        let at = l.load(Relaxed);
        if at != 0 {
            // SAFETY: a slot of ours near the game's code (`install`), read by the thread this runs on.
            unsafe { wr(at, v * part(step)) };
        }
    }
    if let Some(f) = own::frame() {
        f(step);
    }
}

// --- Dragging ----------------------------------------------------------------------------------------------------------------------

/// The filter of the way per frame, in the dragging's part of the camera: its limit, and the two vectors it keeps.
const LIMIT: u64 = 0x17C;
const KEPT: [u64; 2] = [0x184, 0x194];
const FILTERS: f32 = 0.001;

/// Turns the view after what it follows.
extern "sysv64" fn drag(step: f32, at: u64, view: u64, camera: u64) -> u64 {
    // (The step each camera's part was last brought to.)
    static LAST: Mutex<Vec<(u64, f32)>> = Mutex::new(Vec::new());
    if step > 0.0 && step.is_finite() {
        let mut l = LAST.lock();
        let k = l.iter().position(|l| l.0 == at).unwrap_or_else(|| {
            if l.len() > 32 {
                l.clear();
            }
            l.push((at, step));
            l.len() - 1
        });
        let by = step / std::mem::replace(&mut l[k].1, step);
        drop(l);
        // SAFETY: the engine's own object at the entry of its function.
        unsafe {
            let limit: f32 = rd(at + LIMIT);
            if MENDED.load(Relaxed) && by != 1.0 && (0.01..100.0).contains(&by) {
                for k in KEPT {
                    let v: [f32; 3] = rd(at + k);
                    wr(at + k, v.map(|x| x * by));
                }
            }
            if limit > 0.0 && limit <= FILTERS {
                wr(at + LIMIT, FILTERS * part(step));
            }
        }
    }
    own::drag().map_or(0, |f| f(step, at, view, camera))
}
