//! What the game's physics does by so much a frame, made so much a time (`ENGINE.md`, "Shares a frame").
//!
//! The PS2 game counted in thirtieths of a second. The remake's makers gave most of it a length of step (their helper 0x56dc70 raises a share to the power of
//! step x 30), but some places still keep, take or add a fixed share once a frame: how fast Wander slows on a slope he falls onto, how he swings from a grip, the
//! spring of his hips and of a rope, the scabbard at his side, an arrow in water. On the console those frames were a sixtieth of a second (a thirtieth in its other mode); at 240 a second
//! the same share four times as often is a different thing: who fell onto a slope stopped within a quarter of the way, a swing was over at once.
//!
//! The number in the game's code is read from a slot of ours instead, which each frame gets what makes sixty of the console's frames a second: a share kept is
//! raised to the power of the frame's length in sixtieths, and so on. At sixty frames a second every slot holds the game's own number.

use crate::native::patch::{own, rd, redirect, wr};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};

own! {
    spring: 0x6127e0, fn(f32, f32, f32, f32, f32, f32, f32, f32, *mut f32, f32, f32) -> f32, spring;
    dangle(also): 0x655bc0, fn(f32, f32, f32, u64, u64, u64, u64, u64, u64), dangle;
    chance(also): 0x834a50, fn(f32, f32, f32, u64) -> u8, chance;
    steps(also): 0xeddd20, fn(f32, u64, u64), steps;
    steps_too(also): 0xd35f10, fn(f32, u64, u64), steps_too;
}

/// Above 240 frames a second a frame itself is shorter than a step of the console's (`Down`), and in a storm cloth flutters twice as far for want of what the longer step takes out of it: so it loses
/// so much of its speed a second more for each step a second beyond the console's 240 (`f32` bits; `native shares cloth K`, 0: the game's way).
pub static CALMER: AtomicU32 = AtomicU32::new(0x3de1_47ae); // 0.11
static STEPS: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
extern "sysv64" fn steps(frame: f32, state: u64, cloth: u64) {
    if let Some(f) = own::steps() {
        f(frame, state, cloth);
    }
    STEPS[0].fetch_add(1, Relaxed);
    calmer(state);
}
extern "sysv64" fn steps_too(frame: f32, state: u64, cloth: u64) {
    if let Some(f) = own::steps_too() {
        f(frame, state, cloth);
    }
    STEPS[1].fetch_add(1, Relaxed);
    calmer(state);
}
fn calmer(state: u64) {
    // SAFETY: the solver's state just made: how many steps, one over that, a step's length, its share of the one before (what of a speed goes on).
    unsafe {
        let (step, k) = (rd::<f32>(state + 8), f32::from_bits(CALMER.load(Relaxed)));
        if step > 0.0 && step < 1.0 / 240.0 && ON.load(Relaxed) {
            wr(state + 0xc, rd::<f32>(state + 0xc) * (-k * (1.0 / step - 240.0) * step).exp());
        }
    }
}

/// What a number does once a frame.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Goes {
    /// So much of what there is stays.
    Keeps,
    /// So much of the way is gone.
    Takes,
    /// So much is added to something that keeps this share of itself.
    Pulls(f32),
    /// The half of gravity's way in a frame, where the speed is changed first: what falls gets ahead of its true way by half a step's speed for each second it
    /// falls, a jump is lower by as much. The rest of the console's step is added.
    Half,
    /// The game's own number: what uses it goes in the console's steps.
    Steps,
    /// The half by which a number of steps is rounded to the nearest whole one: rounded down instead (with a little for a frame that is a hair short).
    Down,
}
use Goes::*;
/// The code in the hanging that reads: how much of his front's direction stays and how much of the new one comes; what draws his legs into line with his body; how much of the way out
/// of a wall is taken.
const FRONT: [u32; 2] = [0x6578c6, 0x6578ce];
const LINE: u32 = 0x657390;
const OUT: u32 = 0x656b1f;

/// (The code from..to, the constant it reads, its value, what it does.)
const PLACES: &[(u32, u32, u64, f32, Goes)] = &[
    // Falling and jumping (0x646520): gravity; and what is left of the speed over 5 m/s where the way down touches something.
    (0x64683a, 0x646842, 0x126e504, 0.5, Half),
    (0x647341, 0x647349, 0x126e52c, 0.9, Keeps),
    // Hanging from a grip (0x655bc0, `dangle`): the way his front turns; and two that act once a call whatever its length, which frames between two steps leave out.
    (FRONT[0], 0x6578ce, 0x126ebc0, 0.8, Keeps),
    (FRONT[1], 0x6578d6, 0x126ebc4, 0.2, Takes),
    (LINE, 0x657398, 0x126ebb0, -0.5, Steps),
    (OUT, 0x656b27, 0x126eba0, 0.5, Steps),
    // The scabbard on Wander's hip, a pendulum of its own (0x748d70): what it keeps of its speed, and the pull to where it belongs. (Where it touched something it has
    // no speed and goes by the pull alone, a thirtieth of a second's way each frame: that comes right with the pull.)
    (0x7494cc, 0x7494d4, 0x127fa10, 0.85, Keeps),
    (0x7494d4, 0x7494dc, 0x127f9b0, 0.85, Keeps),
    (0x749456, 0x74945e, 0x127f9ac, 1.96, Pulls(0.85)),
    // An arrow in water (0x83e220).
    (0x83e39d, 0x83e3a5, 0x128e6b0, 0.3, Keeps),
    // Agro waiting beside Wander (state 1 of his mind, 0x766c70): each frame a number is drawn, and under these he steps to one side, to the other, or does something small (a movement
    // every three seconds on the console, one every 0.7 at 250 frames a second).
    (0x769d10, 0x769d18, 0x12817c4, 0.002, Takes),
    (0x76a10a, 0x76a112, 0x12817c8, 0.004, Takes),
    (0x76a4c7, 0x76a4cf, 0x12817cc, 0.006, Takes),
    // Cloth (the solver's two copies, 0xd35f10 and 0xeddd20): a frame is taken in so many steps, its length times the cloth's own frequency (250 for all of the game's) rounded to the nearest whole
    // number, at least one. On the console those steps take 4.17 ms at 30 and at 60 frames a second alike. At 90, 100, 144, 160 and 165 they took 3.0 to 3.7, and in a storm that is another thing:
    // Wander's cape fluttered twice as far (2026-12-27, `capes.py`; calm at 110, 120, 170, 200 and 240). Rounded down they take 4 to 8 ms at any of these, and at 30 and 60 what they did.
    (0xd35f40, 0xd35f48, 0x13010a4, 0.5, Down),
    (0xeddd50, 0xeddd58, 0x13235f4, 0.5, Down),
];

/// Our slots: the address of each, the game's own number and what it does, the code that reads it.
static SLOTS: Mutex<Vec<(u64, [f32; 4], Goes, u32)>> = Mutex::new(Vec::new());
/// `native shares 0|1`, `SOTC_SHARES=0`: the game's way, a share a frame.
static ON: AtomicBool = AtomicBool::new(true);
/// The frame's length in the console's (1/60 s), as `f32` bits.
static FRAMES: AtomicU32 = AtomicU32::new(0x3f80_0000);
/// How often the spring and the hanging were called (`native shares tell`).
static CALLS: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
/// Of the hanging since the last look: its time, how far his body and his legs swung in it (their speeds, 0xdf0 and 0xe20 of the character, over time), the fastest.
static SWUNG: Mutex<[f32; 4]> = Mutex::new([0.0; 4]);
/// Each frame of it: the frame's number and length, his body's place seen from the grip (0xde0 less where the grip is, 0x5f5b70 of 0xc0), his legs' from his body (0xe00), how
/// fast body and legs are, whether he was pushed in it (1 or -1: to which side).
static HANGS: Mutex<Vec<[f32; 11]>> = Mutex::new(Vec::new());
/// `native shares push 0|1`: while he hangs, the same push to body and legs every so often (a test: how it dies away at each rate). The time since the last.
pub static PUSH: AtomicBool = AtomicBool::new(false);
const PUSHED_EVERY: f32 = 0.9;

pub fn install(p: &mut crate::patch::Patcher) {
    if std::env::var("SOTC_SHARES").is_ok_and(|v| v == "0") {
        ON.store(false, Relaxed);
    }
    let mut n = 0;
    for &(lo, hi, at, value, goes) in PLACES {
        let Some(b) = p.image.get(at as usize..at as usize + 16) else { continue };
        let own: [f32; 4] = std::array::from_fn(|i| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()));
        if own[0] != value {
            crate::warn!("shares: +{at:#x} holds {}, not {value}; left as it is", own[0]);
            continue;
        }
        let Some(slot) = p.alloc_data(&own.map(|v| v.to_le_bytes()).concat()) else { return crate::warn!("shares: no room for more") };
        if redirect(p, lo, hi, at, slot - p.base) != 1 {
            crate::warn!("shares: +{lo:#x} doesn't read +{at:#x}; left as it is");
            continue;
        }
        SLOTS.lock().push((slot, own, goes, lo));
        n += 1;
    }
    crate::native::patch::install(p, &table());
    crate::info!("shares: {n} of {} numbers a frame made numbers a time", PLACES.len());
}

pub fn switch(on: bool) {
    ON.store(on, Relaxed);
    crate::info!("shares: {}", if on { "by time" } else { "a frame, as the game has them" });
}

/// Into the log: what each slot holds now, and how often what is ours was called since the last time.
pub fn tell() {
    let l: Vec<String> = SLOTS.lock().iter().map(|(slot, own, goes, _)| format!("{goes:?} {} now {:.4}", own[0], unsafe { rd::<f32>(*slot) })).collect();
    let [spring, dangle] = [0, 1].map(|i| CALLS[i].swap(0, Relaxed));
    let [time, body, legs, most] = std::mem::take(&mut *SWUNG.lock());
    let hangs = std::mem::take(&mut *HANGS.lock());
    if let Some(d) = crate::run_dir().filter(|_| !hangs.is_empty()) {
        static N: AtomicU32 = AtomicU32::new(0);
        let text: String = hangs.iter().map(|r| r.map(|v| format!("{v:.5}")).join(" ") + "\n").collect();
        let _ = std::fs::write(d.join(format!("hangs_{}.txt", N.fetch_add(1, Relaxed))), text);
    }
    crate::info!("shares: cloth's frames taken in steps: {} and {}", STEPS[0].swap(0, Relaxed), STEPS[1].swap(0, Relaxed));
    crate::info!(
        "shares: a frame is {:.3} of the console's; the spring called {spring} times, hanging {dangle} ({time:.2} s: his body at {:.3} m/s, his legs at {:.3} in the mean, {most:.2} at most); {}",
        f32::from_bits(FRAMES.load(Relaxed)), body / time.max(1e-3), legs / time.max(1e-3), l.join(", ")
    );
}

/// `v`, which a frame of the console's does, for one `k` times as long.
fn of(v: f32, goes: Goes, k: f32) -> f32 {
    match goes {
        Keeps => v.max(0.0).powf(k),
        Takes => 1.0 - (1.0 - v).max(0.0).powf(k),
        Pulls(keeps) => v * (1.0 - keeps.powf(k)) / (1.0 - keeps),
        // (v x step^2 in the game; the way the console's step would have gone further: step x (the console's step - step).)
        Half => v * (2.0 / k.max(0.02) - 1.0),
        Steps => v,
        Down => if ON.load(Relaxed) { 0.02 } else { v },
    }
}

/// A frame of the game's begins; its step in seconds.
pub fn begun(step: f32) {
    let k = if ON.load(Relaxed) && step > 0.0 { (step * 60.0).clamp(0.01, 6.0) } else { 1.0 };
    FRAMES.store(k.to_bits(), Relaxed);
    for (slot, own, goes, _) in SLOTS.lock().iter() {
        // SAFETY: our own slots; the game reads them in the update that follows.
        unsafe { wr(*slot, own.map(|v| if v == 0.0 { v } else { of(v, *goes, k) })) };
    }
    arrows(k);
}

/// The arrows in the air (0x83e220 moves them): the first; the next at +0xd8, its body +0x90, how it goes +0x30 (up: +0x34), how long it has flown +0x40, what it does +0xa0 (0: it flies),
/// whether it falls yet +0xa4.
const ARROWS: u64 = 0x3294ce0;
/// Those that fall and were helped already: which, and how long it had flown then.
static FALLS: Mutex<Vec<(u64, f32)>> = Mutex::new(Vec::new());

/// An arrow flies straight until its strength is spent, then it falls, by 14.7 m/s2. Its place is moved on before its speed is changed, so in the console's sixtieths it falls by half a frame's
/// speed less than it should, all the way; in shorter frames by less of that: 9 cm lower for each second at 240. It gets what is missing once, as it begins to fall.
fn arrows(k: f32) {
    let base = crate::native::patch::base();
    if base == 0 {
        return;
    }
    let mut falls = FALLS.lock();
    let mut still = Vec::new();
    // SAFETY: the game's list of arrows, at the beginning of a frame of its own, before it is gone through; followed only inside the game's memory.
    unsafe {
        let mut a = rd::<u64>(base + ARROWS);
        for _ in 0..16 {
            if a == 0 || !crate::mem::is_guest(a, 0xe0) {
                break;
            }
            let flown = rd::<f32>(a + 0x40);
            if rd::<u16>(a + 0xa0) == 0 && rd::<u16>(a + 0xa4) == 1 && rd::<u16>(a + 0xa6) == 0 {
                // (The same one goes on with a longer flight: one that has flown less is another in its place.)
                match falls.iter().find(|f| f.0 == a && f.1 <= flown) {
                    Some(f) => still.push(*f),
                    None => {
                        if k < 1.0 {
                            wr(a + 0x34, rd::<f32>(a + 0x34) + 14.7 * 0.5 * (1.0 - k) / 60.0);
                        }
                        still.push((a, flown));
                    }
                }
            }
            a = rd(a + 0xd8);
        }
    }
    *falls = still;
}

/// A colossus's conditions may ask for chance (0x834a50: whether the number drawn for it in this frame, 0x82c080, is `least` or more), and they are asked in every frame: the sixth, peeping over
/// its walls, strikes with a chance of a twentieth (0x22ae840, its name says "random"), after a third of a second at sixty frames a second, at once at 250. For a frame of another length the
/// chance that it doesn't goes by the length.
extern "sysv64" fn chance(least: f32, b: f32, c: f32, who: u64) -> u8 {
    own::chance().map_or(0, |f| f(at_least(least, f32::from_bits(FRAMES.load(Relaxed))), b, c, who))
}
fn at_least(least: f32, k: f32) -> f32 {
    if (0.0..1.0).contains(&least) && least > 0.0 { least.powf(k) } else { least }
}

/// The remake's spring (0x6127e0; the length of a rope Wander hangs from, his hips over uneven ground): once a frame its speed gets thirty times the way that is
/// missing (more one way than the other) and keeps `keeps` of it. For a frame of another length it keeps the power, and gets what makes the two of them come to
/// the same speed for the same way.
#[allow(clippy::too_many_arguments)]
extern "sysv64" fn spring(to: f32, is: f32, middle: f32, most: f32, floor: f32, down: f32, up: f32, keeps: f32, speed: *mut f32, step: f32, inverse: f32) -> f32 {
    CALLS[0].fetch_add(1, Relaxed);
    let k = f32::from_bits(FRAMES.load(Relaxed));
    let (keep, pull) = by_rate(keeps, k);
    let missing = to - is;
    let pull = missing * 30.0 * ((1.0 - floor) * if missing < 0.0 { down } else { up } + floor) * pull;
    // SAFETY: the game's place for the spring's speed.
    let mut v = (pull + unsafe { *speed }) * keep;
    let mut x = v * step + is;
    let off = x - middle;
    if off.abs() > most {
        x = most * if off < 0.0 { -1.0 } else { 1.0 } + middle;
        v = (x - is) * inverse * keep;
    }
    // SAFETY: as above.
    unsafe { *speed = v };
    x
}
/// What a spring keeps of its speed in a frame of `k` of the console's, and how much of its pull that frame gives.
fn by_rate(keeps: f32, k: f32) -> (f32, f32) {
    if !(keeps > 0.0 && keeps < 0.999) || k == 1.0 {
        return (keeps, if keeps >= 0.999 { k } else { 1.0 });
    }
    let keep = keeps.powf(k);
    (keep, keeps * (1.0 - keep) / (keep * (1.0 - keeps)))
}

/// Hanging, as the game's last step left it.
struct Hang {
    this: u64,
    /// Where his body and his legs are, in the world, at the last step's own time.
    at: [[f32; 3]; 2],
    /// The two seen from the grip, at the step before and at the last.
    seen: [[[f32; 3]; 2]; 2],
    /// What the character was left with: another place in it was put there by the game, and all begins anew.
    left: [[f32; 3]; 2],
    /// Where the grip was in the last frame, and how much of a step has gone by since the last one.
    grip: [f32; 3],
    gone: f32,
}
static HANG: Mutex<Option<Hang>> = Mutex::new(None);
/// Where the character has his body and his legs.
const AT: [u64; 2] = [0xde0, 0xe00];

/// Hanging from a grip (0x655bc0), body and legs each on a rope of its own: speeds that keep a share a frame, a pull that draws the legs into line so strongly that a step hardly
/// resolves it, a wall that draws and brakes at once. No scaling of single numbers gives the swing of sixty frames a second at another rate (tried until 2026-12-24: at 250 he swung
/// twice as fast). So the game's own function takes sixty steps a second with its own numbers, each with the grip where it was when the step was due, and every frame shows the way
/// from one step to the next, seen from the grip, which moves with what he hangs on. At sixty frames a second and fewer it is the game's way.
extern "sysv64" fn dangle(share: f32, step: f32, inverse: f32, who: u64, b: u64, c: u64, d: u64, e: u64, g: u64) {
    let Some(f) = own::dangle() else { return };
    CALLS[1].fetch_add(1, Relaxed);
    let k = f32::from_bits(FRAMES.load(Relaxed));
    // SAFETY: the game's character, found as the function itself finds it; places in it as the function uses them (ENGINE.md, "What hangs, swings and touches").
    unsafe {
        let find: extern "sysv64" fn(u64) -> u64 = std::mem::transmute(crate::native::patch::base() + 0x611510);
        let place: extern "sysv64" fn(*mut [f32; 4], u64) = std::mem::transmute(crate::native::patch::base() + 0x5f5b70);
        let this = find(who);
        let holds = || rd::<u8>(this + 0x140) != 0;
        let mut grip = [0.0f32; 4];
        if holds() {
            place(&mut grip, this + 0xc0);
        }
        let grip = [grip[0], grip[1], grip[2]];
        record(this, step, grip);
        let mut hang = HANG.lock();
        if k > 0.98 || !holds() {
            *hang = None;
            return f(share, step, inverse, who, b, c, d, e, g);
        }
        let there: [[f32; 3]; 2] = AT.map(|o| rd(this + o));
        let far = |a: [f32; 3], b: [f32; 3]| (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt();
        let mut h = hang.take().filter(|h| h.this == this && h.left == there && far(h.grip, grip) < 2.0).unwrap_or_else(|| {
            // (He begins with his legs where his body is: the first step at once, which has them hang.)
            let seen = there.map(|p| less(p, grip));
            Hang { this, at: there, seen: [seen; 2], left: there, grip, gone: 1.0 }
        });
        h.gone += k;
        // (What the function works out from one frame to the next: his middle and its speed, his own speed.)
        let frames: [(u64, [u8; 16]); 3] = [0xe10, 0xe30, 0x30].map(|o| (o, rd(this + o)));
        if h.gone >= 1.0 {
            h.gone = (h.gone - 1.0).min(0.999);
            // The grip when this step was due: so much of this frame's way back.
            let due = between(grip, h.grip, (h.gone / k).min(1.0));
            let since = less(grip, due);
            for (o, p) in AT.iter().zip(h.at) {
                wr(this + o, plus(p, since));
            }
            let front = FRONT.map(slot);
            let kept = front.map(|s| if s != 0 { rd::<f32>(s) } else { 0.0 });
            for (s, v) in front.iter().zip([1.0f32, 0.0]).filter(|x| *x.0 != 0) {
                wr(*s, v);
            }
            FRAMES.store(1.0f32.to_bits(), Relaxed);
            f(0.0, step / k, inverse * k, who, b, c, d, e, g);
            FRAMES.store(k.to_bits(), Relaxed);
            for (s, v) in front.iter().zip(kept).filter(|x| *x.0 != 0) {
                wr(*s, v);
            }
            if !holds() {
                // (He lets go, or was thrown off.)
                return;
            }
            h.at = AT.map(|o| less(rd(this + o), since));
            h.seen = [h.seen[1], h.at.map(|p| less(p, due))];
            for (o, v) in frames {
                wr(this + o, v);
            }
        }
        // This frame's picture: the function once more, for no time, with what would move him left out; then the last step's speeds, wall and girth again.
        let state: ([[u8; 16]; 2], [u8; 0x69]) = ([rd(this + 0xdf0), rd(this + 0xe20)], rd(this + 0xe50));
        for i in 0..2 {
            wr(this + AT[i], plus(between(h.seen[0][i], h.seen[1][i], h.gone), grip));
        }
        wr(this + 0xe98, 0.0f32);
        let still = [LINE, OUT].map(slot);
        let kept = still.map(|s| if s != 0 { rd::<f32>(s) } else { 0.0 });
        still.iter().filter(|s| **s != 0).for_each(|s| wr(*s, 0.0f32));
        f(share, 0.0, inverse, who, b, c, d, e, g);
        for (s, v) in still.iter().zip(kept).filter(|x| *x.0 != 0) {
            wr(*s, v);
        }
        if !holds() {
            return;
        }
        (wr(this + 0xdf0, state.0[0]), wr(this + 0xe20, state.0[1]), wr(this + 0xe50, state.1));
        h.left = AT.map(|o| rd(this + o));
        h.grip = grip;
        *hang = Some(h);
    }
}
fn less(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|i| a[i] - b[i])
}
fn plus(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|i| a[i] + b[i])
}
fn between(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * t)
}
/// The slot that the code at `lo` reads (0: it isn't changed).
fn slot(lo: u32) -> u64 {
    SLOTS.lock().iter().find(|s| s.3 == lo).map_or(0, |s| s.0)
}

/// For `native shares tell` and `native shares push`: how he hangs at the beginning of a frame; the push.
unsafe fn record(this: u64, step: f32, grip: [f32; 3]) {
    // SAFETY: the caller's.
    unsafe {
        let fast = |at: u64| rd::<[f32; 3]>(this + at).iter().map(|v| v * v).sum::<f32>().sqrt();
        let (body, legs) = (fast(0xdf0), fast(0xe20));
        let mut s = SWUNG.lock();
        if body.is_finite() && legs.is_finite() {
            *s = [s[0] + step, s[1] + body * step, s[2] + legs * step, s[3].max(body).max(legs)];
        }
        let (b, l) = (rd::<[f32; 3]>(this + AT[0]), rd::<[f32; 3]>(this + AT[1]));
        static SINCE: Mutex<(f32, f32)> = Mutex::new((0.0, 1.0));
        let mut pushed = 0.0;
        if PUSH.load(Relaxed) {
            let mut since = SINCE.lock();
            since.0 += step;
            if since.0 >= PUSHED_EVERY {
                // (To one side and the other in turns.)
                *since = (0.0, -since.1);
                for at in [0xdf0, 0xe20] {
                    let v: [f32; 3] = rd(this + at);
                    wr(this + at, [v[0] + 2.5 * since.1, v[1], v[2] + 1.5 * since.1]);
                }
                pushed = since.1;
            }
        }
        let mut h = HANGS.lock();
        if h.len() < 100_000 {
            let (b, l) = (less(b, grip), less(l, b));
            h.push([crate::native::hung::FRAME.load(Relaxed) as f32, step, b[0], b[1], b[2], l[0], l[1], l[2], body, legs, pushed]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// So many frames of any length do together what the console's did.
    #[test]
    fn shares() {
        for hz in [30.0f32, 60.0, 90.0, 144.0, 240.0, 600.0] {
            let k = 60.0 / hz;
            let n = (hz / 30.0) as i32 * 10;
            let many = |goes, v: f32| (0..n).fold(1.0f32, |x, _| match goes { Keeps => x * of(v, Keeps, k), _ => x * (1.0 - of(v, Takes, k)) });
            let one = |keep: f32| keep.powf(n as f32 * k);
            assert!((many(Keeps, 0.9) - one(0.9)).abs() < 1e-3, "{hz}");
            assert!((many(Takes, 0.2) - one(0.8)).abs() < 1e-3, "{hz}");
        }
    }

    /// A jump goes as high, and is down again as soon, at any rate as at the console's.
    #[test]
    fn jump() {
        let jump = |hz: f32| {
            let (step, k) = (1.0 / hz, 60.0 / hz);
            let (mut v, mut y, mut high, mut t) = (5.0f32, 0.0f32, 0.0f32, 0.0f32);
            while y >= 0.0 {
                v += -14.7 * step;
                y += v * step + -14.7 * of(0.5, Half, k) * step * step;
                high = high.max(y);
                t += step;
            }
            (high, t)
        };
        let (high, long) = jump(60.0);
        for hz in [30.0, 120.0, 240.0, 1000.0] {
            let (h, l) = jump(hz);
            assert!((h - high).abs() < 0.015 && (l - long).abs() < 0.03, "{hz}: {h} for {l} s, not {high} for {long}");
        }
    }

    /// What happens with a chance of a twentieth in a sixtieth of a second has happened as likely after a second at any rate.
    #[test]
    fn chances() {
        let not = |hz: f32| at_least(0.95, 60.0 / hz).powf(hz);
        for hz in [30.0, 90.0, 250.0, 700.0] {
            assert!((not(hz) - not(60.0)).abs() < 1e-3, "{hz}: {}", not(hz));
        }
        assert_eq!((at_least(0.0, 0.25), at_least(1.0, 0.25), at_least(-1.0, 0.25)), (0.0, 1.0, -1.0));
        // (Agro's: a chance of 0.6 % a frame, a third in a second.)
        let none = |hz: f32| (1.0 - of(0.006, Takes, 60.0 / hz)).powf(hz);
        for hz in [30.0, 90.0, 250.0, 700.0] {
            assert!((none(hz) - none(60.0)).abs() < 2e-3, "{hz}: {}", none(hz));
        }
    }

    /// An arrow that falls is as low at any rate as at the console's.
    #[test]
    fn arrow() {
        let low = |hz: f32, helped: bool| {
            let (step, k) = (1.0 / hz, 60.0 / hz);
            let (mut v, mut y) = (0.0f32, 0.0f32);
            for i in 0..(hz * 2.0) as i32 {
                y += v * step;
                v += -14.7 * step;
                if i == 0 && helped {
                    v += 14.7 * 0.5 * (1.0 - k) / 60.0;
                }
            }
            y
        };
        let at60 = low(60.0, false);
        for hz in [90.0, 144.0, 240.0, 500.0] {
            assert!((low(hz, true) - at60).abs() < 0.03, "{hz}: {}, not {at60}", low(hz, true));
        }
        assert!((low(240.0, false) - at60).abs() > 0.15);
    }

    /// The scabbard as the script swings it, on a hip that goes to and fro: as far, and as far behind it, at any rate as at the console's.
    #[test]
    fn scabbard() {
        let run = |hz: f32, mended: bool| {
            let k = if mended { 60.0 / hz } else { 1.0 };
            let (keep, pull) = (of(0.85, Keeps, k), of(1.96, Pulls(0.85), k));
            let (mut tip, mut v) = (0.0f32, 0.0f32);
            // (How far off its hip the tip is at the most, and how far it swings, over the last second.)
            let (mut off, mut far) = (0.0f32, 0.0f32);
            for i in 0..(hz * 4.0) as i32 {
                let t = i as f32 / hz;
                let hip = 0.1 * (t * 12.0).sin();
                v = v * keep + pull * (hip - tip);
                let before = tip;
                tip += v / hz;
                v = (tip - before) * hz;
                if t > 3.0 {
                    (off, far) = (off.max((hip - tip).abs()), far.max(tip.abs()));
                }
            }
            (off, far)
        };
        let (off, far) = run(60.0, false);
        for hz in [120.0, 240.0, 960.0] {
            let (o, f) = run(hz, true);
            assert!((o / off - 1.0).abs() < 0.12 && (f / far - 1.0).abs() < 0.12, "{hz}: {o} and {f}, not {off} and {far}");
        }
        let (o, f) = run(240.0, false);
        assert!((o / off - 1.0).abs() > 0.2 || (f / far - 1.0).abs() > 0.2, "the game's own at 240: {o} and {f}, {off} and {far} at 60");
    }

    /// The rope's spring swings as fast and as long at any rate.
    #[test]
    fn springs() {
        let run = |hz: f32| {
            FRAMES.store((60.0 / hz).to_bits(), Relaxed);
            let (mut x, mut v) = (1.0f32, 0.0f32);
            (0..(hz * 0.2) as i32).map(|_| { x = spring(0.0, x, 0.0, 9.0, 0.0, 1.0, 1.0, 0.8, &mut v, 1.0 / hz, hz); x }).collect::<Vec<_>>()
        };
        // (How far it swings through, when, and how far back: the fast one has the start of the console's first step still before it, half a step.)
        let ends = |l: &[f32], hz: f32| {
            let low = (0..l.len()).min_by(|a, b| l[*a].total_cmp(&l[*b])).unwrap();
            let high = (low..l.len()).max_by(|a, b| l[*a].total_cmp(&l[*b])).unwrap();
            [l[low], low as f32 / hz * 10.0, l[high], high as f32 / hz * 10.0]
        };
        let (a, b) = (ends(&run(60.0), 60.0), ends(&run(960.0), 960.0));
        FRAMES.store(1.0f32.to_bits(), Relaxed);
        assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 0.32), "{a:?} {b:?}");
    }
}
