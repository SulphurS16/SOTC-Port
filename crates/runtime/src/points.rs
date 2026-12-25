//! For tests: a colossus's points as the game has them, what is done of them, and the bow's next arrow sent to one of them.
//!
//! Its collision shapes carry marks. The sword's light goes through them each frame (0x77c480, a call for each shape: 0x780000) and takes those that are vital (bits 55 and 56, by
//! number) or weak (bits 32 to 36: 0x1b to 0x1f, five of them at most); bit 57 is for the harder game's own. A weak one that is done for now is left out: 0x6cd230 says so by the
//! colossus's own conditions (a sac burst, a foot broken). What takes arrows and what the sword is in the colossus's data (`EBossPointWeaponType`).
//!
//! `points` tells them, `points aim N` sends the next arrow there (N counts through that list): the bow is drawn and let go by the player's button as ever, only where it is aimed
//! at (+0x1C of what the bow knows) is put in as it goes off (0x714fb0). `points aim off` takes that back.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Goes through every shape of a thing: (whose, a call for each: (shape, with), with).
const SHAPES: u64 = 0x595f40;
/// Where the marks of a shape are; where the shape is (four numbers, x the other way round than on the console).
const MARKS: u64 = 0x599f10;
const PLACE: u64 = 0x59a5b0;
/// Whose shapes the sword's light goes through: the colossus's.
const COLOSSUS: u64 = 0x325dff8;
/// Whether a weak point (0 to 4) is done for now, or there is none.
const DONE: u64 = 0x6cd230;
/// The colossus and the player, from what the table at [0x15fe570] holds.
const ENTITY: u64 = 0x6da450;
const TABLE: u64 = 0x15fe570;
/// What the bow knows of an entity.
const BOW: u64 = 0x746d50;
/// Where the game finds how fast a plain arrow flies (km an hour, at +4).
const SPEED: u64 = 0x233eb60;
/// A step of play on the game's own thread; where an arrow goes off.
const STEP: u64 = 0x79ec10;
const GOES_OFF: u64 = 0x714fb0;

const VITAL: u64 = 0x0180_0000_0000_0000;
const HARDER: u64 = 0x0200_0000_0000_0000;

#[derive(Clone, Copy)]
struct Point {
    marks: u64,
    at: [f32; 3],
}
impl Point {
    fn weak(&self) -> Option<u32> {
        let k = (self.marks >> 32) as u32 & 0x1f;
        (self.marks & VITAL == 0 && k >= 0x1b).then(|| k - 0x1b)
    }
}

fn base() -> u64 {
    crate::loader::main_module().map_or(0, |m| m.base)
}

/// One shape: kept where it is a point.
extern "sysv64" fn one(shape: u64, with: *mut Vec<Point>) {
    let b = base();
    // SAFETY: the game's functions for a shape, on its own thread, with the shape it hands out; the list is ours.
    unsafe {
        let marks: extern "sysv64" fn(u64) -> *const u64 = std::mem::transmute(b + MARKS);
        let place: extern "sysv64" fn(*mut [f32; 4], u64) = std::mem::transmute(b + PLACE);
        let mut p = Point { marks: *marks(shape), at: [0.0; 3] };
        if p.marks & VITAL != 0 || p.weak().is_some() {
            let mut at = [0f32; 4];
            place(&mut at, shape);
            p.at = [at[0], at[1], at[2]];
            (*with).push(p);
        }
    }
}

/// All points now, each once (a point may be of several shapes: their middle), weak ones first. On the game's thread only.
fn all() -> Vec<(Point, bool)> {
    let (b, mut l) = (base(), Vec::<Point>::new());
    // SAFETY: as the sword's light asks.
    unsafe {
        let shapes: extern "sysv64" fn(u64, u64, *mut Vec<Point>) = std::mem::transmute(b + SHAPES);
        shapes(b + COLOSSUS, one as *const () as u64, &mut l);
    }
    let mut by: std::collections::BTreeMap<(bool, u64), (Point, f32)> = Default::default();
    for p in l {
        let k = if p.weak().is_some() { (p.marks >> 32) & 0x1f } else { p.marks & (VITAL | HARDER) };
        let e = by.entry((p.weak().is_none(), k)).or_insert((Point { at: [0.0; 3], ..p }, 0.0));
        (0..3).for_each(|i| e.0.at[i] += p.at[i]);
        e.1 += 1.0;
    }
    // SAFETY: a question about the colossus's state.
    let done: extern "sysv64" fn(u32) -> u8 = unsafe { std::mem::transmute(b + DONE) };
    by.into_values().map(|(p, n)| (Point { at: p.at.map(|v| v / n), ..p }, p.weak().is_some_and(|k| done(k) & 1 != 0))).collect()
}

/// Where the points were when they were last told, and when (ms).
static LAST: parking_lot::Mutex<(Vec<Point>, f64)> = parking_lot::Mutex::new((Vec::new(), 0.0));

extern "sysv64" fn tell() -> u64 {
    let l = all();
    *LAST.lock() = (l.iter().map(|x| x.0).collect(), crate::log::elapsed_ms());
    crate::info!("points: {} of them", l.len());
    for (i, (p, done)) in l.iter().enumerate() {
        let what = p.weak().map_or(format!("vital {}", p.marks >> 55 & 3), |k| format!("weak {k}{}", if *done { ", done" } else { "" }));
        let harder = if p.marks & HARDER != 0 { ", in the harder game" } else { "" };
        crate::info!("points: {i}: {what}{harder}, console {:.2} {:.2} {:.2} (marks {:#018x})", -p.at[0], p.at[1], p.at[2], p.marks);
    }
    l.len() as u64
}

/// The point the next arrow is for.
static AIMED: AtomicU32 = AtomicU32::new(0);

extern "sysv64" fn aim() -> u64 {
    let b = base();
    let Some((p, _)) = all().get(AIMED.load(Relaxed) as usize).copied() else {
        crate::warn!("points: no such point, the arrow goes where it was aimed at");
        return 0;
    };
    // SAFETY: the game's own objects, as the function that begins now finds them.
    unsafe {
        let entity: extern "sysv64" fn(u64) -> u64 = std::mem::transmute(b + ENTITY);
        let bow: extern "sysv64" fn(u64) -> u64 = std::mem::transmute(b + BOW);
        let wander = entity(*((b + TABLE) as *const u64) + 0x228);
        let bow = if wander == 0 { 0 } else { bow(wander) };
        if bow == 0 {
            crate::warn!("points: no bow");
            return 0;
        }
        let (to, from) = ((bow + 0x1c) as *mut [f32; 3], (bow + 0x440) as *const [f32; 3]);
        let (was, from) = (*to, *from);
        // (As a hunter does: ahead of what moves, by how it went since it was last told. The arrow flies straight and evenly.)
        let speed = *((*((b + SPEED) as *const u64) + 4) as *const f32) / 3.6;
        let last = LAST.lock();
        let since = ((crate::log::elapsed_ms() - last.1) / 1000.0) as f32;
        let v = last.0.iter().find(|q| q.marks == p.marks).filter(|_| (0.02..3.0).contains(&since)).map_or([0.0; 3], |q| [0, 1, 2].map(|i| (p.at[i] - q.at[i]) / since));
        let far = |at: [f32; 3]| (0..3).map(|i| (at[i] - from[i]).powi(2)).sum::<f32>().sqrt();
        let mut at = p.at;
        for _ in 0..3 {
            let t = far(at) / speed.max(1.0);
            at = [0, 1, 2].map(|i| p.at[i] + v[i] * t);
        }
        *to = at;
        crate::info!(
            "points: the arrow goes from console {:.2} {:.2} {:.2} to {:.2} {:.2} {:.2}, {:.1} m at {speed:.0} m a second, {:.1} m ahead (it was aimed at {:.2} {:.2} {:.2})",
            -from[0], from[1], from[2], -at[0], at[1], at[2], far(at), (0..3).map(|i| (at[i] - p.at[i]).powi(2)).sum::<f32>().sqrt(), -was[0], was[1], was[2]
        );
    }
    1
}

/// `points`, `points aim N`.
pub fn command(p: &[&str]) -> Result<(), String> {
    let b = base();
    if b == 0 {
        return Err("no game".into());
    }
    match p {
        [] => crate::exception::request_call(b + STEP, tell as *const () as u64, &[], b),
        ["aim", "off"] => {
            crate::exception::give_up_call();
            Ok(())
        }
        ["aim", n] => {
            AIMED.store(n.parse().map_err(|_| "points aim N")?, Relaxed);
            crate::exception::request_call(b + GOES_OFF, aim as *const () as u64, &[], b)
        }
        _ => Err("points, points aim N, points aim off".into()),
    }
}
