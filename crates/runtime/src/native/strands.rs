//! What the original game's own cloth code moves (`cp3shadow/cloth/*.cls`: Agro's reins, the tassels at Wander's belt, the seventh colossus's fins and whiskers, Mono's hair, the men's in the
//! cutscenes), as on a PS4 at thirty frames a second whatever the frame rate (`ENGINE.md`, "What hangs, swings and touches").
//!
//! A strand is a row of points, each with a speed. A step (0x6923c0, then what keeps the points apart and out of bodies) moves each point by its speed, pulls it
//! towards the way it is drawn, puts it back to its distance from its neighbour and out of whatever it is in, and then takes as its new speed all the way it
//! went by the step's length. It was made for thirty steps a second and says so ("step times 30", "step times 27"): how much a speed dies away, how the wind
//! shakes it and how stiff it is are so much a step, not so much a second, and a push out of a body, which is as long as the body reaches in, however short the
//! step, becomes a speed of push by step. The more frames, the more often the reins lose their speed to the air: at a gallop they were blown back over Agro's neck (the owner's film of 2026-12-29).
//!
//! So these steps are as long as a PS4's, thirty a second, and each frame shows the strand on its way from the last step's place to this one's:
//! seen from the bone it hangs on, which goes on every frame, and with its other end where it is held now. (Sixty until 2026-12-29, and none for strands with a thing on them, the reins among them:
//! they were taken for chains of things that nobody meets.)

use super::hung::{self, Shift};
use super::patch::{base, own, rd, wr};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

own! {
    solve(also): 0x692060, fn(f32, f32, u64, u64, u32, u64, u64) -> u64, solve;
    solve_reins(also): 0x6931d0, fn(f32, f32, u64, u64, u32, u64, u64) -> u64, solve_reins;
}
type Solver = extern "sysv64" fn(f32, f32, u64, u64, u32, u64, u64) -> u64;

/// Steps a second; 0: one each frame, as long as the frame, as the game does it (`native strands N`). Thirty, for which it was made and which a PS4 gives it.
pub static RATE: AtomicU32 = AtomicU32::new(30);
/// Frames of the game begun so far.
pub static FRAME: AtomicU64 = AtomicU64::new(0);

// Of a piece of cloth: what it is made of, its strands, where its other end is held, whether it is, how many points hang behind that, which of its two sets of
// places is the newest.
const DEF: u64 = 0;
const STRANDS: u64 = 0x18;
const HELD_AT: u64 = 0x50;
const HELD: u64 = 0x88;
const BEHIND: u64 = 0x89;
const TURN: u64 = 0x90;
// Of a strand (0x30 bytes): its two sets of places, its speeds, the newest places, those before.
const STRAND: u64 = 0x30;
const NEWEST: u64 = 0x20;
const BEFORE: u64 = 0x28;
/// Where the engine's bones are, of the thing it belongs to: 4x4 matrices, a row for each axis.
const BONES: u64 = 0x1A0;
/// Offsets with their uppermost bit set count from here.
const FAR: u64 = 0x2f3b8c0;
/// Where something is held (0x5f5b70: the place, what holds it).
const PLACE: u64 = 0x5f5b70;
/// What keeps the points of the original's reins together: of all cloth that isn't a chain of things, only they have an end that is held. For any other that part of its memory was never
/// written, and what lies there by chance is no holder (run 20261224-233849: a crash on the way from the fifth colossus to the sixth).
const REINS: u64 = 0x6f6d80;

type P = [f32; 4];
type Bone = [[f32; 4]; 4];

#[derive(Default)]
struct Strand {
    /// Its places after the last step, for the next one; and after the last three, the oldest first, seen from the bone it hangs on.
    is: Vec<P>,
    seen_from: [Vec<P>; 3],
    /// What the last frame showed, and the bone in it.
    shown: Vec<P>,
    seen: Option<Bone>,
}
#[derive(Default)]
struct Cloth {
    def: u64,
    frame: u64,
    /// Time that wasn't stepped yet.
    owed: f32,
    strands: Vec<Strand>,
    told: Told,
}
static CLOTHS: Mutex<Option<HashMap<u64, Cloth>>> = Mutex::new(None);

/// What a piece of cloth did since this was last asked (`native strands tell`), seen from the bone it hangs on.
#[derive(Default, Clone)]
struct Told {
    calls: u32,
    time: f32,
    way: f64,
    most: f32,
    /// Points by how fast they went, in steps of 0.5 m/s.
    speeds: Vec<u32>,
    last: Vec<P>,
    /// Of the reins, frame by frame: how far their middle is above the line from the bit to where they are held (metres; below it: they hang).
    middle: Vec<f32>,
}
/// `native strands points N`: every point of the reins in the next N frames, into `reins.txt`: the frame, its length, which of them, then the points in the world.
pub static POINTS: AtomicU64 = AtomicU64::new(0);

/// The places of a bone turned round: from the world to the bone.
fn back(m: &Bone) -> Bone {
    let a = |r: usize, c: usize| m[r][c];
    let det = a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1)) - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0)) + a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
    let d = if det.abs() > 1e-12 { 1.0 / det } else { 0.0 };
    let mut i = [[0.0f32; 4]; 4];
    for r in 0..3 {
        for c in 0..3 {
            let (r1, r2, c1, c2) = ((c + 1) % 3, (c + 2) % 3, (r + 1) % 3, (r + 2) % 3);
            i[r][c] = (a(r1, c1) * a(r2, c2) - a(r1, c2) * a(r2, c1)) * d;
        }
    }
    for c in 0..3 {
        i[3][c] = -(a(3, 0) * i[0][c] + a(3, 1) * i[1][c] + a(3, 2) * i[2][c]);
    }
    i[3][3] = 1.0;
    i
}
fn by(m: &Bone, p: &P) -> P {
    std::array::from_fn(|c| if c == 3 { p[3] } else { p[0] * m[0][c] + p[1] * m[1][c] + p[2] * m[2][c] + m[3][c] })
}
/// On its way from the last step but one to the last (`hung::curve`).
fn between(before: &P, was: &P, is: &P, t: f32) -> P {
    let [x, y, z] = hung::curve([before[0], before[1], before[2]], [was[0], was[1], was[2]], [is[0], is[1], is[2]], t);
    [x, y, z, is[3]]
}

/// A bone as `hung` has them, and back.
fn flat(b: &Bone) -> [f32; 12] {
    std::array::from_fn(|i| b[i / 3][i % 3])
}
fn square(b: &[f32; 12]) -> Bone {
    std::array::from_fn(|r| std::array::from_fn(|c| if c < 3 { b[r * 3 + c] } else if r == 3 { 1.0 } else { 0.0 }))
}
fn moved(by: &Shift, p: &P) -> P {
    let [x, y, z] = by.point([p[0], p[1], p[2]]);
    [x, y, z, p[3]]
}

/// A piece of cloth as it lies in the game's memory.
#[derive(Clone, Copy)]
struct There {
    cloth: u64,
    thing: u64,
    strands: usize,
    points: usize,
    def: u64,
    first: u64,
    reins: bool,
    /// Things hang on it that get their places and turns from its points (Wander's tassels).
    things: bool,
}
impl There {
    /// None: of a size this isn't for.
    unsafe fn of(cloth: u64, thing: u64, bodies: u64) -> Option<There> {
        // SAFETY: the caller's: what the game's own function is handed.
        unsafe {
            let def: u64 = rd(cloth + DEF);
            let (kind, strands, points): (i16, u32, u32) = (rd(def), rd(def + 4), rd(def + 8));
            let first = rd(cloth + STRANDS);
            let reins = bodies == base() + REINS;
            ((1..=256).contains(&strands) && (2..=128).contains(&points) && first != 0).then_some(There { cloth, thing, strands: strands as usize, points: points as usize, def, first, reins, things: kind == 1 && !reins })
        }
    }
    unsafe fn read(&self, s: usize, at: u64) -> Vec<P> {
        // SAFETY: as `of`: each strand has two rows of so many places.
        unsafe {
            let p: u64 = rd(self.first + s as u64 * STRAND + at);
            (0..self.points as u64).map(|i| rd(p + i * 16)).collect()
        }
    }
    unsafe fn write(&self, s: usize, at: u64, l: &[P]) {
        // SAFETY: as `read`.
        unsafe {
            let p: u64 = rd(self.first + s as u64 * STRAND + at);
            l.iter().enumerate().for_each(|(i, x)| wr(p + i as u64 * 16, *x));
        }
    }
    /// The bone a strand hangs on: the first of those its first point goes with.
    unsafe fn bone(&self, s: usize) -> Bone {
        // SAFETY: as the game's step reads them (0x6923c0).
        unsafe {
            let far: u64 = rd(base() + FAR);
            let at = |o: u32| (o & 0x7FFF_FFFF) as u64 + if o >> 31 != 0 { far } else { 0 };
            // (Offsets count from the start of the game's memory for such data, not from the cloth's.)
            let strand = at(rd(self.def + 0x28)) + s as u64 * 0x24;
            let weights = at(rd(strand + 0x10));
            let bone: i32 = rd(weights);
            rd(rd::<u64>(self.thing + BONES) + bone as i64 as u64 * 0x40)
        }
    }
    /// The things that hang on it, each between two of its points, put where those are now: as the game's own function ends (0x692216 on), which does it for a step's places only.
    unsafe fn put_things(&self) {
        // SAFETY: the game's own functions as it calls them there: the first and the next of a list, its end; what is known of a thing (its place at +0x150, its turn at +0x160); a turn that takes one
        // direction to another; the thing's matrices from both.
        unsafe {
            let b = base();
            let first: extern "sysv64" fn(u64, u64) -> u64 = std::mem::transmute(b + 0x578810);
            let next: extern "sysv64" fn(u64, u64) -> u64 = std::mem::transmute(b + 0x578970);
            let done: extern "sysv64" fn(u64, u64) = std::mem::transmute(b + 0x578a00);
            let known: extern "sysv64" fn(u64) -> u64 = std::mem::transmute(b + 0x660fc0);
            let turned: extern "sysv64" fn(u64, *const P, u64) = std::mem::transmute(b + 0x582940);
            let placed: extern "sysv64" fn(f32, u64) = std::mem::transmute(b + 0x660b80);
            let l = self.read(0, NEWEST);
            let (mut at, mut last) = (first(self.cloth + 0x10, 0), 0);
            for w in l.windows(2) {
                if at == 0 {
                    break;
                }
                last = rd(at);
                let k = known(last);
                let d: [f32; 3] = std::array::from_fn(|i| w[0][i] - w[1][i]);
                let long = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                if long > 1e-6 {
                    turned(rd(k + 0x160), &[d[0] / long, d[1] / long, d[2] / long, w[0][3]], b + 0x1606190);
                }
                wr(rd::<u64>(k + 0x150), w[0]);
                placed(0.0, k);
                at = next(at, 0);
            }
            if last != 0 {
                done(last, 0);
            }
        }
    }
    /// The other set of places becomes the newest, as each of the game's steps begins.
    unsafe fn turn(&self) {
        // SAFETY: as the game's own function does it (0x692060).
        unsafe {
            let t: u8 = rd(self.cloth + TURN);
            wr(self.cloth + TURN, (t & 1) ^ 1);
            for s in 0..self.strands as u64 {
                let r = self.first + s * STRAND;
                let (a, b): (u64, u64) = (rd(r), rd(r + 8));
                let (new, old) = if t & 1 == 0 { (b, a) } else { (a, b) };
                wr(r + NEWEST, new);
                wr(r + BEFORE, old);
            }
        }
    }
}

extern "sysv64" fn solve(step: f32, a_second: f32, cloth: u64, thing: u64, air: u32, bodies: u64, with: u64) -> u64 {
    let Some(f) = own::solve() else { return 0 };
    paced(f, step, a_second, cloth, thing, air, bodies, with)
}
extern "sysv64" fn solve_reins(step: f32, a_second: f32, cloth: u64, thing: u64, air: u32, bodies: u64, with: u64) -> u64 {
    let Some(f) = own::solve_reins() else { return 0 };
    paced(f, step, a_second, cloth, thing, air, bodies, with)
}

/// Says once of each sort of cloth what it is, and whether it goes by steps of ours. (Agro's reins went by the game's for five days, and nothing said so.)
fn met(cloth: u64, bodies: u64, ours: bool) {
    static MET: Mutex<Vec<(i16, u32, u32, u64)>> = Mutex::new(Vec::new());
    // SAFETY: the caller's: the game's cloth, and what it is made of.
    let sort = unsafe {
        let def: u64 = rd(cloth + DEF);
        (rd::<i16>(def), rd::<u32>(def + 4), rd::<u32>(def + 8), if bodies == 0 { 0 } else { bodies.wrapping_sub(base()) })
    };
    let mut l = MET.lock();
    if !l.contains(&sort) {
        l.push(sort);
        crate::info!("native: strands: {} of {} points, kind {}, kept out of what they touch by +{:x}: {}", sort.1, sort.2, sort.0, sort.3, if ours { "in steps of ours" } else { "left to the game" });
    }
}

#[allow(clippy::too_many_arguments)]
fn paced(f: Solver, step: f32, a_second: f32, cloth: u64, thing: u64, air: u32, bodies: u64, with: u64) -> u64 {
    let own = |step: f32, a_second: f32| f(step, a_second, cloth, thing, air, bodies, with);
    if !(step > 0.0) || step > 1.0 {
        return own(step, a_second);
    }
    // SAFETY: the game's cloth and the thing it belongs to, as it hands them to its own function.
    let seen = unsafe { There::of(cloth, thing, bodies) };
    met(cloth, bodies, seen.is_some());
    let Some(there) = seen else { return own(step, a_second) };
    let mut c = CLOTHS.lock().get_or_insert_with(HashMap::new).remove(&cloth).unwrap_or_default();
    let frame = FRAME.load(Relaxed);
    if c.def != there.def || c.strands.len() != there.strands || c.strands.iter().any(|s| s.is.len() != there.points && !s.is.is_empty()) || frame > c.frame + 30 {
        c = Cloth { def: there.def, strands: (0..there.strands).map(|_| Strand::default()).collect(), told: std::mem::take(&mut c.told), ..Default::default() };
    }
    let rate = RATE.load(Relaxed);
    let whole = 1.0 / rate.max(1) as f32;
    // SAFETY: as above.
    let r = unsafe { if rate == 0 { c.strands.iter_mut().for_each(|s| s.is.clear()); own(step, a_second) } else { c.go(&there, step, whole, c_frame(frame, c.frame), &own) } };
    c.frame = frame;
    if TELL.load(Relaxed) {
        // SAFETY: as above.
        unsafe { c.told.note(&there, step) };
    }
    let mut g = CLOTHS.lock();
    let g = g.get_or_insert_with(HashMap::new);
    g.insert(cloth, c);
    // (Those of an area that was left.)
    if g.len() > 200 {
        g.retain(|_, c| c.frame + 600 > frame);
    }
    r
}
/// Whether this is another call in the same frame: something was put somewhere, and its cloth is let settle.
fn c_frame(now: u64, last: u64) -> bool {
    now == last
}

impl Cloth {
    /// One frame of a strand that goes by whole steps.
    unsafe fn go(&mut self, t: &There, step: f32, whole: f32, settling: bool, own: &dyn Fn(f32, f32) -> u64) -> u64 {
        // SAFETY: the caller's.
        unsafe {
            // (Called again in the same frame: something was put somewhere, and what hangs on it is let settle, by the game's own steps.)
            if settling {
                let r = own(step, 1.0 / step);
                for (i, s) in self.strands.iter_mut().enumerate() {
                    let (now, bone) = (t.read(i, NEWEST), t.bone(i));
                    let to = back(&bone);
                    let l: Vec<P> = now.iter().map(|p| by(&to, p)).collect();
                    s.seen_from = [l.clone(), l.clone(), l];
                    (s.shown, s.is, s.seen) = (now.clone(), now, Some(bone));
                }
                self.owed = 0.0;
                return r;
            }
            let first = self.strands.iter().any(|s| s.is.is_empty());
            self.owed = if first { whole } else { self.owed + step };
            let mut steps = 0;
            while self.owed >= whole * 0.9999 {
                // (A step's own time lies between the last frame and this one, but the game has the bones where they are now: so the strand is moved by as much as
                // its bone has gone since that time, and back after the step. As `hung` does it, and why it is said there.)
                let ago = ((self.owed - whole) / step).clamp(0.0, 1.0);
                let off: Vec<Option<(Bone, Shift)>> = self.strands.iter().enumerate().map(|(i, s)| {
                    let now = t.bone(i);
                    let last = s.seen.filter(|l| !first && ago > 0.001 && (0..3).all(|c| (l[3][c] - now[3][c]).abs() < 2.5))?;
                    let at = hung::between(&flat(&now), &flat(&last), ago);
                    Some((square(&at), Shift::new(&at, &flat(&now), true)))
                }).collect();
                if !first || steps > 0 {
                    // (The solver goes on from its own last step, not from what was shown.)
                    for ((i, s), off) in self.strands.iter().enumerate().zip(&off) {
                        let l: Vec<P> = s.is.iter().map(|p| off.as_ref().map_or(*p, |o| moved(&o.1, p))).collect();
                        t.write(i, NEWEST, &l);
                    }
                }
                own(whole, 1.0 / whole);
                for ((i, s), off) in self.strands.iter_mut().enumerate().zip(&off) {
                    let mut now = t.read(i, NEWEST);
                    let mut bone = t.bone(i);
                    if let Some((at, o)) = off {
                        let home = o.back();
                        now.iter_mut().for_each(|p| *p = moved(&home, p));
                        bone = *at;
                    }
                    let to = back(&bone);
                    let l: Vec<P> = now.iter().map(|p| by(&to, p)).collect();
                    if s.is.is_empty() {
                        s.seen_from = [l.clone(), l.clone(), l.clone()];
                    }
                    s.seen_from.rotate_left(1);
                    s.seen_from[2] = l;
                    s.is = now;
                }
                self.owed -= whole;
                steps += 1;
                if steps == 3 {
                    self.owed = self.owed.min(whole * 0.5);
                }
            }
            if steps == 0 {
                t.turn();
            }
            let part = (self.owed / whole).clamp(0.0, 1.0);
            let held = t.reins && rd::<u8>(t.cloth + HELD) != 0;
            let end = if held { t.points.checked_sub(1 + rd::<u8>(t.cloth + BEHIND) as usize) } else { None };
            for (i, s) in self.strands.iter_mut().enumerate() {
                let bone = t.bone(i);
                let [before, was, is] = &s.seen_from;
                let mut l: Vec<P> = before.iter().zip(was).zip(is).map(|((o, a), b)| by(&bone, &between(o, a, b, part))).collect();
                if let Some(e) = end.filter(|e| *e > 0) {
                    // (Its other end is held somewhere that goes on as well: the strand is drawn along, more the nearer to it.)
                    let place: extern "sysv64" fn(*mut P, u64) = std::mem::transmute(base() + PLACE);
                    let mut now = [0.0f32; 4];
                    place(&mut now, t.cloth + HELD_AT);
                    let off: [f32; 3] = std::array::from_fn(|k| now[k] - l[e][k]);
                    if off.iter().all(|x| x.is_finite() && x.abs() < 2.0) {
                        for (n, p) in l.iter_mut().enumerate() {
                            let share = (n as f32 / e as f32).min(1.0);
                            (0..3).for_each(|k| p[k] += off[k] * share);
                        }
                    }
                }
                if steps > 0 && s.shown.len() == l.len() {
                    t.write(i, BEFORE, &s.shown);
                }
                t.write(i, NEWEST, &l);
                (s.shown, s.seen) = (l, Some(bone));
            }
            if t.things {
                t.put_things();
            }
            1
        }
    }
}

pub static TELL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
impl Told {
    unsafe fn note(&mut self, t: &There, step: f32) {
        // SAFETY: the caller's.
        unsafe {
            let l: Vec<P> = (0..t.strands).flat_map(|s| {
                let b = back(&t.bone(s));
                t.read(s, NEWEST).into_iter().map(move |p| by(&b, &p))
            }).collect();
            if t.reins {
                let p = t.read(0, NEWEST);
                let e = t.points.saturating_sub(1 + rd::<u8>(t.cloth + BEHIND) as usize).max(1);
                self.middle.push(p[e / 2][1] - (p[0][1] + p[e][1]) * 0.5);
                if FRAME.load(Relaxed) < POINTS.load(Relaxed) {
                    use std::io::Write;
                    static OUT: Mutex<Option<std::fs::File>> = Mutex::new(None);
                    let mut g = OUT.lock();
                    if g.is_none() {
                        *g = crate::run_dir().and_then(|d| std::fs::File::create(d.join("reins.txt")).ok());
                    }
                    if let Some(f) = g.as_mut() {
                        let _ = writeln!(f, "{} {step:.5} {:x} {}{}", FRAME.load(Relaxed), t.cloth, e, p.iter().map(|q| format!(" {:.4} {:.4} {:.4}", q[0], q[1], q[2])).collect::<String>());
                    }
                }
            }
            if self.last.len() == l.len() {
                self.speeds.resize(61, 0);
                for (a, b) in l.iter().zip(&self.last) {
                    let way = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt();
                    let v = way / step;
                    self.way += way as f64;
                    self.most = self.most.max(v);
                    self.speeds[((v * 2.0) as usize).min(60)] += 1;
                }
                self.time += step;
                self.calls += 1;
            }
            self.last = l;
        }
    }
}
/// What each piece of cloth did since the last time, into the log.
pub fn tell(name: &str) {
    TELL.store(true, Relaxed);
    let mut g = CLOTHS.lock();
    let mut l: Vec<(String, Told)> = vec![];
    for c in g.get_or_insert_with(HashMap::new).values_mut().filter(|c| c.told.calls > 0) {
        // SAFETY: what a cloth is made of stays while there is one.
        let (s, n, v): (u32, u32, [f32; 7]) = unsafe { (rd(c.def + 4), rd(c.def + 8), rd(c.def + 0xC)) };
        let last = std::mem::take(&mut c.told.last);
        let k: i16 = unsafe { rd(c.def) };
        l.push((format!("{s:3} strands of {n:2} points of kind {k} (dies away {:.2}, stiff {:.2}, wind {:.2}, weight {:.2})", v[3], v[4], v[5], v[2]), std::mem::replace(&mut c.told, Told { last, ..Default::default() })));
    }
    drop(g);
    l.sort_by(|a, b| a.0.cmp(&b.0));
    for (what, mut t) in l {
        if !t.middle.is_empty() {
            t.middle.sort_by(f32::total_cmp);
            let (m, at) = (&t.middle, |share: f32| t.middle[((share * t.middle.len() as f32) as usize).min(t.middle.len() - 1)]);
            crate::info!("native: strands {name}: a rein's middle is {:.2} m above the line from the bit to where it is held in the middle of all frames, {:.2} and {:.2} in the lowest and highest twentieth; above it in {:.1} % of {} frames", at(0.5), at(0.05), at(0.95), 100.0 * m.iter().filter(|v| **v > 0.0).count() as f32 / m.len() as f32, m.len());
        }
        let all: u32 = t.speeds.iter().sum();
        let within = |share: f32| {
            let mut n = 0;
            t.speeds.iter().position(|x| { n += x; n as f32 >= all as f32 * share }).unwrap_or(60) as f32 * 0.5 + 0.5
        };
        crate::info!("native: strands {name}: {what}: {} frames in {:.1} s, points go {:.3} m/s in the mean, half under {:.1}, 95 % under {:.1}, 99.9 % under {:.1}, the fastest {:.1}", t.calls, t.time, t.way / t.time.max(1e-3) as f64 / (all.max(1) as f64 / t.calls.max(1) as f64), within(0.5), within(0.95), within(0.999), t.most);
    }
}
