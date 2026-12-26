//! How hard Wander is jolted by what he holds on to or stands on, alike at every rate (`ENGINE.md`, "How a colossus shakes him").
//!
//! The movement code (0x6497d0, once a frame for each character) works out how fast the spot under his hands or feet goes: its way in this frame over the frame's length, evened out
//! with what it was (thirty times the frame's length of the new, the rest of the old). Then how hard it is moved: the change of that since the last frame, over the frame's length.
//! The motion graph holds both against fixed numbers, the second against 5, 20, 40 and 80 m/s2 (5, 30 and 60 up and down): from there he sways, staggers, flails, is thrown about.
//! The makers knew that it goes by the frame: they gave it one factor for 30 frames a second (0.75) and one for 60 (0.57), chosen by the display's rate, which is always told as sixty here.
//!
//! Above sixty two things came out differently, one against the other. The evened speed lags more: half of the new in a sixtieth is quicker than an eighth in each of four parts of it, and a
//! fast shake was weaker (run 20261226-002233, half a minute on the first colossus: 95 % within 9.9 m/s2 at 250, 13.0 at 60). And a colossus's body
//! doesn't only glide: where one of its motions takes over from another, or a foot is set right on the ground, a part of it hops by a centimetre or two in a single frame, and over a frame a
//! quarter as long that counts four times as hard (run 20261226-001104: 84 at 250, the hardest there is, for 16 mm that are 20 at 60).
//!
//! So above sixty frames a second each frame goes through what the console does in a sixtieth: the way of the last sixtieth over it, half and half with the evened speed of a sixtieth ago, the
//! change since then over a sixtieth. At sixty and below it is the game's own, with its factor for thirty where the frames are that long.

use crate::native::patch::{base, own, rd, wr};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};

own! {
    moves(also): 0x6497d0, fn(f32, f32, f32, f32, u64, u64, u32, u32, u64, u64), moves;
}

/// The console's frame.
const FRAME: f32 = 1.0 / 60.0;
/// Of the newest change so much counts at once at sixty frames a second, the rest is the last one's (0.9 to the power of half a frame at thirty: the makers' own, whatever was meant).
const NEW: f32 = 0.948_683_3;
/// The factors: for thirty frames a second and for sixty, in the ordinary game and in the easy one (console variables: `playerAccelerationScalar30Hz` and so on; each a
/// pointer to its number).
const FACTORS: [[u64; 2]; 2] = [[0x300ff08, 0x30100b8], [0x300ffe0, 0x3010190]];
/// Whether it is the easy game; the display's record, its rate at +0x28.
const EASY: u64 = 0x7dd090;
const DISPLAY: u64 = 0x2ed3670;

/// A frame on what he is on: how long ago it ended, how long it was, the way what he is on went in it; then as the console would have it at its end: how fast that goes, how hard it is moved
/// (the game's +0x30, and its +0x7C: with a sign, whether it got faster).
#[derive(Clone, Copy)]
struct Was {
    ago: f32,
    long: f32,
    way: [f32; 3],
    fast: [f32; 3],
    moved: [f32; 3],
    signed: f32,
}
static PAST: Mutex<VecDeque<Was>> = Mutex::new(VecDeque::new());
/// `native jolts 0|1`, `SOTC_JOLTS=0`: the game's way.
static ON: AtomicBool = AtomicBool::new(true);
/// `native jolts still`, for tests with a colossus held still by the game's own command (`nico_freezeBoss`): that leaves where its parts were in the frame before as it was, and
/// they seem to go at a speed that grows with the frame rate. What he holds doesn't move then.
pub static STILL: AtomicBool = AtomicBool::new(false);
/// The last jolt as the game had it, for the tests' record (`blows`).
pub static GAMES: AtomicU32 = AtomicU32::new(0);

pub fn install(p: &mut crate::patch::Patcher) {
    if std::env::var("SOTC_JOLTS").is_ok_and(|v| v == "0") {
        ON.store(false, Relaxed);
    }
    crate::native::patch::install(p, &table());
}

pub fn switch(on: bool) {
    ON.store(on, Relaxed);
    PAST.lock().clear();
    crate::info!("jolts: {}", if on { "over the console's frame" } else { "over each frame, as the game has them" });
}

fn size(v: [f32; 3]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// What `past` had a sixtieth ago, between the two frames about that moment; None: he took hold since.
fn then(past: &VecDeque<Was>) -> Option<Was> {
    let k = past.iter().position(|w| w.ago >= FRAME)?;
    let (b, Some(a)) = (past[k], k.checked_sub(1).map(|i| past[i])) else { return Some(past[k]) };
    let t = ((FRAME - a.ago) / (b.ago - a.ago).max(1e-6)).clamp(0.0, 1.0);
    let mix = |x: f32, y: f32| x + (y - x) * t;
    let of = |x: [f32; 3], y: [f32; 3]| std::array::from_fn(|i| mix(x[i], y[i]));
    Some(Was { ago: FRAME, fast: of(a.fast, b.fast), moved: of(a.moved, b.moved), signed: mix(a.signed, b.signed), ..b })
}

/// The frame that ends now, `long` seconds in which what he is on went `way`, as the console's sixty a second have it. `before`: how fast it (or he) went when he took hold.
fn frame(past: &mut VecDeque<Was>, long: f32, way: [f32; 3], before: [f32; 3], factor: f32) -> Was {
    past.iter_mut().for_each(|w| w.ago += long);
    // The way of the last sixtieth, or since he took hold.
    let (mut sum, mut time) = (way, long);
    for w in past.iter() {
        let more = (FRAME - time).min(w.long);
        if more <= 0.0 {
            break;
        }
        (0..3).for_each(|i| sum[i] += w.way[i] * more / w.long.max(1e-6));
        time += more;
    }
    if time > FRAME {
        sum = sum.map(|v| v * FRAME / time);
        time = FRAME;
    }
    let was = then(past);
    let old = was.map_or(before, |w| w.fast);
    let fast: [f32; 3] = std::array::from_fn(|i| 0.5 * sum[i] / time.max(1e-6) + 0.5 * old[i]);
    // (In the console's first frame of a hold there is no change to go by.)
    let (moved, signed) = was.map_or(([0.0; 3], 0.0), |w| {
        let change: [f32; 3] = std::array::from_fn(|i| (fast[i] - w.fast[i]) / FRAME);
        let faster = if size(fast) >= size(w.fast) { 1.0 } else { -1.0 };
        (std::array::from_fn(|i| factor * (NEW * change[i] + (1.0 - NEW) * w.moved[i])), NEW * faster * size(change) + (1.0 - NEW) * w.signed)
    });
    let now = Was { ago: 0.0, long, way, fast, moved, signed };
    past.push_front(now);
    // (One beyond the sixtieth is all it takes.)
    while past.len() > 2 && past[past.len() - 2].ago >= FRAME {
        past.pop_back();
    }
    now
}

/// The factor for frames so long: the two the makers had, between them what lies between.
fn factor(of: [f32; 2], step: f32) -> f32 {
    of[1] + (of[0] - of[1]) * ((step - FRAME) / FRAME).clamp(0.0, 1.0)
}

#[allow(clippy::too_many_arguments)]
extern "sysv64" fn moves(a: f32, b: f32, step: f32, inverse: f32, who: u64, mode: u64, c: u32, d: u32, e: u64, g: u64) {
    let Some(f) = own::moves() else { return };
    crate::exception::fault_if(crate::exception::FROM_HOOK);
    f(a, b, step, inverse, who, mode, c, d, e, g);
    // SAFETY: the game's character, as the function itself finds it (0x611510): its part for moving at +0x120, there its kind +0x530 (2: the player), whether it holds or stands on something
    // +0x140, the record of what that does +0x220 (speed +0, how hard it is moved +0x30, the same with a sign +0x7C).
    unsafe {
        if !matches!(rd::<u8>(who + 0xc), 9 | 0x16) {
            return;
        }
        let part = who + 0x120;
        let on = rd::<u64>(part + 0x220);
        if rd::<i16>(part + 0x530) != 2 || on == 0 {
            return;
        }
        let (fast, last, was, signed) = (rd::<[f32; 3]>(on), rd::<[f32; 3]>(on + 0x10), rd::<[f32; 3]>(on + 0x30), rd::<f32>(on + 0x7c));
        GAMES.store(size(was).to_bits(), Relaxed);
        if STILL.load(Relaxed) {
            for at in [0, 0x10, 0x30] {
                wr(on + at, [0.0f32; 3]);
            }
            return wr(on + 0x7c, 0.0f32);
        }
        let mut past = PAST.lock();
        if rd::<u8>(part + 0x140) == 0 || !ON.load(Relaxed) || !(step > 0.0) {
            return past.clear();
        }
        let display = rd::<u64>(base() + DISPLAY);
        let easy: extern "sysv64" fn() -> u8 = std::mem::transmute(base() + EASY);
        let of = FACTORS[(easy() != 0) as usize].map(|p| rd::<f32>(rd::<u64>(base() + p)));
        if step >= FRAME * 0.99 {
            // As the game has it, but for the factor.
            past.clear();
            if display != 0 && rd::<f32>(display + 0x28) > 30.0 && of[1] > 0.0 {
                let more = factor(of, step) / of[1];
                wr(on + 0x30, was.map(|v| v * more));
            }
            return;
        }
        // (The first frame of a hold: the game has no change to go by, and it begins from here.)
        if was == [0.0; 3] && signed == 0.0 {
            past.clear();
        }
        // The way in this frame, from the evened speed: so much of the new was taken into it. (Where it hardly moves in a hold's first frame the game takes the new as it is.)
        let share = (step * 30.0).min(1.0);
        let whole = past.is_empty() && fast.iter().all(|v| v.abs() <= 0.001);
        let way = std::array::from_fn(|i| if whole { fast[i] } else { last[i] + (fast[i] - last[i]) / share } * step);
        let now = frame(&mut past, step, way, last, of[1]);
        wr(on, now.fast);
        wr(on + 0x30, now.moved);
        wr(on + 0x7c, now.signed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hardest jolt of what goes by `way(t)`, after the first second, and how long there are jolts over 5; as the game works it out in frames of 1/hz s, or as the port does.
    fn jolts(hz: f32, mended: bool, way: impl Fn(f32) -> f32) -> (f32, f32) {
        let step = 1.0 / hz;
        let (mut fast, mut past, mut own, mut most, mut lasts) = (0.0f32, VecDeque::new(), 0.0f32, 0.0f32, 0.0f32);
        for i in 1..(hz * 3.0) as i32 {
            let raw = (way(i as f32 * step) - way((i - 1) as f32 * step)) / step;
            let share = (step * 30.0).min(1.0);
            let before = fast;
            fast += (raw - before) * share;
            let new = 0.9f32.powf(step * 30.0);
            own = 0.57 * (new * (fast - before) / step + (1.0 - new) * own);
            let j = if mended {
                let w = [before + (fast - before) / share, 0.0, 0.0].map(|v| v * step);
                let now = frame(&mut past, step, w, [before, 0.0, 0.0], 0.57);
                // (What the port writes back is what the game goes on from.)
                fast = now.fast[0];
                now.moved[0]
            } else {
                own
            };
            if i as f32 * step > 1.0 {
                most = most.max(j.abs());
                lasts += if j.abs() > 5.0 { step } else { 0.0 };
            }
        }
        (most, lasts)
    }

    /// Something that hops by 16 mm in one frame, whatever its length.
    #[test]
    fn a_hop_jolts_alike_at_every_rate() {
        let hop = |hz: f32, mended| jolts(hz, mended, |t| if t > 2.0 { 0.016 } else { 0.0 });
        let (at60, lasts) = hop(60.0, false);
        assert!((10.0..20.0).contains(&at60), "{at60}");
        for hz in [90.0, 120.0, 144.0, 250.0, 500.0, 1000.0] {
            let (m, l) = hop(hz, true);
            assert!((m / at60 - 1.0).abs() < 0.03, "{hz}: {m}, not {at60}");
            assert!((l - lasts).abs() < 0.015, "{hz}: for {l} s, not {lasts}");
        }
        assert!(hop(250.0, false).0 > at60 * 3.5, "the game's own at 250");
    }

    /// Something shaken to and fro, slowly and as fast as a colossus shakes itself: as hard at every rate as at sixty, which the game's own isn't.
    #[test]
    fn a_shake_is_as_hard_at_every_rate() {
        for turns in [2.0f32, 5.0, 8.0, 11.0] {
            let shake = |hz: f32, mended| jolts(hz, mended, |t| 0.05 * (t * turns * std::f32::consts::TAU).sin()).0;
            let at60 = shake(60.0, false);
            for hz in [90.0, 144.0, 250.0, 500.0] {
                let m = shake(hz, true);
                assert!((m / at60 - 1.0).abs() < 0.08, "{turns} a second at {hz}: {m}, not {at60}");
            }
            // (Shown to be needed: a fast shake is a tenth weaker by the game's own way.)
            assert!(turns < 8.0 || shake(250.0, false) < at60 * 0.92, "the game's own at 250");
        }
    }

    /// Long and short frames in turns give what even ones do.
    #[test]
    fn uneven_frames() {
        let way = |t: f32| 0.05 * (t * 40.0).sin();
        let (mut past, mut t, mut most) = (VecDeque::new(), 0.0f32, 0.0f32);
        for i in 0..900 {
            let step = [1.0 / 300.0, 1.0 / 90.0, 1.0 / 700.0][i % 3];
            let w = way(t + step) - way(t);
            t += step;
            let now = frame(&mut past, step, [w, 0.0, 0.0], [0.0; 3], 0.57);
            most = if t > 1.0 { most.max(now.moved[0].abs()) } else { 0.0 };
        }
        let even = jolts(60.0, false, way).0;
        assert!((most / even - 1.0).abs() < 0.08, "{most}, not {even}");
    }

    #[test]
    fn factors() {
        assert_eq!(factor([0.75, 0.57], 1.0 / 60.0), 0.57);
        assert!((factor([0.75, 0.57], 1.0 / 30.0) - 0.75).abs() < 1e-4);
        assert!((0.6..0.7).contains(&factor([0.75, 0.57], 1.0 / 45.0)));
    }
}
