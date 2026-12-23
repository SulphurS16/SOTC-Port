//! The camera's shakes (0x58fa00 adds up to ten at once: the sway at a gallop, a colossus's steps, blows): each is a motion whose keys lie 1/30 s
//! apart, read with straight lines between them, that begins with its first key as it is, and that begins again from there when its last is
//! reached. On the console, at 30 pictures a second, a first key that isn't nothing, or a last one that isn't the first once more, comes over one
//! picture like any other step. The more pictures, the shorter the time it comes in: the gallop's sway (44 keys, its last nothing at all, its first
//! 0.16 degrees off) hopped once every 1.47 s, five points at 2560x1440 from one picture to the next, and since the blur of what moves is as long as
//! the camera is fast, that one picture was smeared as a whole: the grass was gone in it (found by the check of a ride's pictures, `watching`,
//! runs 20261223-160249 to -163006; what the owner had seen in a ride on 2026-12-21).
//!
//! Here such a step takes 1/30 s at any rate: what is left of it goes evenly over the first key's time.

use super::patch::{own, rd, wr};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

own! {
    shake(also): 0x58e2f0, fn(u64, u64, u64, u64, u64, u64, u64) -> u64, shake;
}

/// `native seams 0|1`: as the game has it, or mended.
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
