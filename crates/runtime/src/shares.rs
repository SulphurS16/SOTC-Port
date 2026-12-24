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
}

/// What a number does once a frame.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Goes {
    /// So much of what there is stays.
    Keeps,
    /// So much of the way is gone.
    Takes,
    /// So much is added.
    Adds,
    /// So much is added to something that keeps this share of itself.
    Pulls(f32),
    /// So much of the way is gone, and what was gone counts as speed from then on: a spring. Its pull is this by the square of a frame's length.
    Springs,
    /// The half of gravity's way in a frame, where the speed is changed first: what falls gets ahead of its true way by half a step's speed for each second it
    /// falls, a jump is lower by as much. The rest of the console's step is added.
    Half,
}
use Goes::*;

/// (The code from..to, the constant it reads, its value, what it does.)
const PLACES: &[(u32, u32, u64, f32, Goes)] = &[
    // Falling and jumping (0x646520): gravity; and what is left of the speed over 5 m/s where the way down touches something.
    (0x64683a, 0x646842, 0x126e504, 0.5, Half),
    (0x647341, 0x647349, 0x126e52c, 0.9, Keeps),
    // Hanging from a grip (0x655bc0): the body's speed (`dangle` has more to say about it), the legs' (less where they touch), what the legs give the body and what draws them
    // into line, the way back out of a wall (which doesn't count as speed), the way the front turns.
    (0x656431, 0x656439, 0x126ebe0, 0.95, Keeps),
    (0x656439, 0x656441, 0x126eb94, 0.95, Keeps),
    (0x6574ce, 0x6574d6, 0x126ebb4, 0.9, Keeps),
    (0x6574d8, 0x6574e0, 0x126eb94, 0.95, Keeps),
    (0x65757c, 0x657584, 0x126ebb8, 0.03, Adds),
    (0x6575c0, 0x6575c8, 0x126ebb8, 0.03, Adds),
    (0x657390, 0x657398, 0x126ebb0, -0.5, Springs),
    (0x656b1f, 0x656b27, 0x126eba0, 0.5, Takes),
    (0x6578c6, 0x6578ce, 0x126ebc0, 0.8, Keeps),
    (0x6578ce, 0x6578d6, 0x126ebc4, 0.2, Takes),
    // The scabbard on Wander's hip, a pendulum of its own (0x748d70): what it keeps of its speed, and the pull to where it belongs. (Where it touched something it has
    // no speed and goes by the pull alone, a thirtieth of a second's way each frame: that comes right with the pull.)
    (0x7494cc, 0x7494d4, 0x127fa10, 0.85, Keeps),
    (0x7494d4, 0x7494dc, 0x127f9b0, 0.85, Keeps),
    (0x749456, 0x74945e, 0x127f9ac, 1.96, Pulls(0.85)),
    // An arrow in water (0x83e220).
    (0x83e39d, 0x83e3a5, 0x128e6b0, 0.3, Keeps),
];

/// Our slots: the address of each, the game's own number and what it does, the code that reads it.
static SLOTS: Mutex<Vec<(u64, [f32; 4], Goes, u32)>> = Mutex::new(Vec::new());
/// The places in `PLACES` that keep the speed of a hanging body.
const BODY: [u32; 2] = [0x656431, 0x656439];
/// `native shares 0|1`, `SOTC_SHARES=0`: the game's way, a share a frame.
static ON: AtomicBool = AtomicBool::new(true);
/// The frame's length in the console's (1/60 s), as `f32` bits.
static FRAMES: AtomicU32 = AtomicU32::new(0x3f80_0000);
/// How often the spring and the hanging were called (`native shares tell`).
static CALLS: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
/// Of the hanging since the last look: its time, how far his body and his legs swung in it (their speeds, 0xdf0 and 0xe20 of the character, over time), the fastest.
static SWUNG: Mutex<[f32; 4]> = Mutex::new([0.0; 4]);
/// Each frame of it: the frame's number and length, his body's place seen from the grip (0xde0 less where the grip is, 0x5f5b70 of 0xc0), his legs' from his body (0xe00), how
/// fast body and legs are, whether he was pushed in it.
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
        Adds => v * k,
        Pulls(keeps) => v * (1.0 - keeps.powf(k)) / (1.0 - keeps),
        // (Longer frames than the console's: no more than twice the way in twice the time, or it would swing up.)
        Springs => v * k * k.min(1.0),
        // (v x step^2 in the game; the way the console's step would have gone further: step x (the console's step - step).)
        Half => v * (2.0 / k.max(0.02) - 1.0),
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

/// Hanging from a grip, what can't be told by a number in the code: something in the way of his body keeps so much of its way a frame (the row of numbers that belongs to
/// the way he moves, +0x18). And touching a wall his body goes a share (+0xe98 of the character, worked out at the end of the frame before) of the way to where the wall
/// has it, the rest of its own way being left: a spring and a brake in one number. The spring's part goes by the square of a frame's length; the brake it would then lack is
/// put on what the body keeps of its speed.
extern "sysv64" fn dangle(a: f32, step: f32, inverse: f32, who: u64, b: u64, c: u64, d: u64, e: u64, g: u64) {
    let Some(f) = own::dangle() else { return };
    CALLS[1].fetch_add(1, Relaxed);
    let k = f32::from_bits(FRAMES.load(Relaxed));
    // SAFETY: the game's character and its row of numbers, found as the function itself finds them (0x655c04 to 0x655c80); put back after it.
    unsafe {
        let find: extern "sysv64" fn(u64) -> u64 = std::mem::transmute(crate::native::patch::base() + 0x611510);
        let this = find(who);
        let fast = |at: u64| rd::<[f32; 3]>(this + at).iter().map(|v| v * v).sum::<f32>().sqrt();
        {
            let (body, legs) = (fast(0xdf0), fast(0xe20));
            let mut s = SWUNG.lock();
            if body.is_finite() && legs.is_finite() {
                *s = [s[0] + step, s[1] + body * step, s[2] + legs * step, s[3].max(body).max(legs)];
            }
            let place: extern "sysv64" fn(*mut [f32; 4], u64) = std::mem::transmute(crate::native::patch::base() + 0x5f5b70);
            let mut grip = [0.0f32; 4];
            place(&mut grip, this + 0xc0);
            let (b, l) = (rd::<[f32; 3]>(this + 0xde0), rd::<[f32; 3]>(this + 0xe00));
            static SINCE: Mutex<(f32, f32)> = Mutex::new((0.0, 1.0));
            let pushed = PUSH.load(Relaxed) && {
                let mut since = SINCE.lock();
                since.0 += step;
                let now = since.0 >= PUSHED_EVERY;
                if now {
                    // (To one side and the other in turns.)
                    *since = (0.0, -since.1);
                    for at in [0xdf0, 0xe20] {
                        let v: [f32; 3] = rd(this + at);
                        wr(this + at, [v[0] + 2.5 * since.1, v[1], v[2] + 1.5 * since.1]);
                    }
                }
                now
            };
            let mut h = HANGS.lock();
            if h.len() < 100_000 {
                h.push([crate::native::hung::FRAME.load(Relaxed) as f32, step, b[0] - grip[0], b[1] - grip[1], b[2] - grip[2], l[0] - b[0], l[1] - b[1], l[2] - b[2], body, legs, pushed as u8 as f32]);
            }
        }
        let row = if k == 1.0 { 0 } else { row(this, 0x28, 0x30, 0x5d0) };
        if row == 0 {
            return f(a, step, inverse, who, b, c, d, e, g);
        }
        let blocked: f32 = rd(row + 0x18);
        wr(row + 0x18, of(blocked, Keeps, k));
        let wall: f32 = rd(this + 0xe98);
        let mut kept = None;
        if wall > 0.0 && wall < 1.0 {
            let spring = of(wall, Springs, k).min(of(wall, Takes, k));
            wr(this + 0xe98, spring);
            // (The two slots that hold what the body keeps, for this call.)
            let brake = of(1.0 - wall, Keeps, k) / (1.0 - spring);
            let l: Vec<(u64, [f32; 4])> = SLOTS.lock().iter().filter(|s| s.3 == BODY[0] || s.3 == BODY[1]).map(|s| (s.0, rd(s.0))).collect();
            l.iter().for_each(|(slot, v)| wr(*slot, v.map(|v| v * brake)));
            kept = Some(l);
        }
        f(a, step, inverse, who, b, c, d, e, g);
        wr(row + 0x18, blocked);
        for (slot, v) in kept.into_iter().flatten() {
            wr(slot, v);
        }
    }
}
/// The row of numbers of a character's way of moving: named by its descriptor (a table and a number in 12 bits), or the character's own.
unsafe fn row(this: u64, table: u64, number: u64, other: u64) -> u64 {
    // SAFETY: the caller's.
    unsafe {
        let way: u64 = rd(this + 0x260);
        let l: u64 = rd(way + table);
        let t: u64 = if l != 0 { rd(l) } else { 0 };
        if t != 0 && t != rd::<u64>(crate::native::patch::base() + 0x1606d58) && rd::<u64>(t + 0x28) != 0 {
            let n = (rd::<u32>(way + number) >> 0x12 & 0xfff) as i64;
            let size: i32 = rd(rd::<u64>(t + 0x10) + 0x18);
            let row = (rd::<u64>(t + 0x20) as i64 + n * size as i64) as u64;
            if row != 0 {
                return row;
            }
        }
        rd(this + other)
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

    /// Something drawn to a place by a share of the way a frame, its speed taken from its places, with a brake: swings alike at any rate.
    #[test]
    fn drawn() {
        let run = |hz: f32| {
            let k = 60.0 / hz;
            let (wall, keep) = (0.02f32, of(0.95, Keeps, k));
            let spring = of(wall, Springs, k).min(of(wall, Takes, k));
            let keep = keep * of(1.0 - wall, Keeps, k) / (1.0 - spring);
            let (mut x, mut way) = (1.0f32, 0.0f32);
            (0..(hz * 0.5) as i32).map(|_| { way = way * keep; way = -x * spring + way * (1.0 - spring); x += way; x }).step_by((hz / 60.0) as usize).collect::<Vec<_>>()
        };
        // (How far it swings through, and after how many sixtieths of a second.)
        let low = |hz: f32| run(hz).into_iter().enumerate().fold((0, 1.0f32), |l, (i, x)| if x < l.1 { (i, x) } else { l });
        let (at, deep) = low(60.0);
        for hz in [120.0, 240.0, 960.0] {
            let (i, d) = low(hz);
            assert!((d - deep).abs() < 0.02 && (i as i32 - at as i32).abs() <= 2, "{hz}: {d} after {i}, not {deep} after {at}");
        }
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
