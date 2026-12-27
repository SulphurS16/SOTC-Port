//! What hangs from bones and swings (the engine's "loose attachments": Agro's reins, mane and tail, straps, hair, pendants), at the console's pace whatever
//! the frame rate (`ENGINE.md`, "What hangs and swings").
//!
//! There are three kinds, each a step a frame. Two of them (`MultiChain` 0x374250, a net of points; `Complex` 0x39b460, a row of bodies with joints) don't ask
//! how long the frame was: each step is 1/60 s, the display's refresh. The third (`SingleChain` 0x36f180) goes by the frame's length, but what its points keep
//! of their speed is so much a step, a push out of a body becomes a speed of push by step, and the wind of a ride comes from how far the bone went in a frame.
//! All that is right at 60 frames a second, the console's fast mode. At 250 the first two ran more than four times too fast, and whatever touched something
//! whipped about (the owner's report of 2026-12-24: Agro's reins).
//!
//! Here each takes the console's sixty steps a second of the game's time, and every frame shows its bones on their way from the last step's place to this one's,
//! seen from the bone the chain hangs on (which the animation moves every frame). Bones held elsewhere as well are drawn to where that is now.
//!
//! They swing in the world, and a step falls between two frames: with the bone where this frame has it, four or five frames after the last step, each step of a
//! horse at a gallop would be a jerk of its own (at 14 m/s 6 cm more or less, by which the chains flew worse than before). So a step sees the bone where it was
//! at the step's own time, between the last frame's place and this one's. The bone itself is left alone: what hangs on it is moved by the difference for as long
//! as the step takes.

use super::patch::{base, own, rd, wr};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};

own! {
    single(also): 0x36f180, fn(f32, u64, u64), single;
    many(also): 0x374250, fn(f32, u64, u64), many;
    complex(also): 0x39b460, fn(f32, u64, u64), complex;
}
type Step = extern "sysv64" fn(f32, u64, u64);

/// Steps a second; 0: one each frame, as the game does it (`native hung N`, `SOTC_HUNG=N`).
pub static RATE: AtomicU32 = AtomicU32::new(60);
/// Frames of the game begun so far.
pub static FRAME: AtomicU64 = AtomicU64::new(0);

/// A bone of a pose: three axes, a row each, and its place, in the model's space.
type Bone = [f32; 12];

/// What follows a component by its handle (`manager`, the handle's place).
const FIND: u64 = 0xa68030;
/// Where a model has its pose: the address of a bone each, `size_of::<Bone>()` apart.
const POSE: u64 = 0xD8;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Single,
    Many,
    Complex,
}

/// One of them as it stands in the game's memory this frame.
struct There {
    pose: u64,
    /// The bone it hangs on, those it moves (a single chain turns the one it hangs on as well, to where it goes from there), and of the net's: which of them are
    /// held somewhere (they go with the animation), and how many a row has.
    root: i32,
    bones: Vec<i32>,
    held: Vec<bool>,
    row: usize,
    /// The bone it hangs on as the animation has it this frame, and where that is in the world.
    base: Bone,
    world: Bone,
}
impl There {
    unsafe fn of(kind: Kind, this: u64, manager: u64) -> Option<There> {
        // SAFETY: the game's component and manager, read as its own step reads them.
        unsafe {
            let list = |at: u64| -> (u64, u64) { (rd(this + at), rd(this + at + 8)) };
            let sound = |n: u64| (1..=512).contains(&n).then_some(n);
            let (model, root, bones, held, row): (u64, i32, Vec<i32>, Vec<bool>, usize) = match kind {
                Kind::Single => {
                    let (a, b) = list(0x108);
                    let n = sound(b.wrapping_sub(a) / 4)?;
                    let l: Vec<i32> = (0..n).map(|i| rd(a + i * 4)).collect();
                    (rd(this + 0x140), l[0], l, vec![], 0)
                }
                Kind::Many => {
                    let find: extern "sysv64" fn(u64, u64) -> u64 = std::mem::transmute(base() + FIND);
                    let (a, b) = list(0x108);
                    let n = sound(b.wrapping_sub(a) / 0xA8)?;
                    let columns: u64 = rd(this + 0x148);
                    let (c, d): (u64, u64) = (rd(columns + 8), rd(columns + 0x10));
                    let row = sound(d.wrapping_sub(c) / 4)? as usize;
                    let of = |i: u64| a + i * 0xA8;
                    let bones = (0..n).map(|i| if rd::<u8>(of(i) + 0x81) != 0 { -1 } else { rd(of(i) + 0x74) }).collect();
                    (find(manager, this + 0x160), rd(c), bones, (0..n).map(|i| rd::<u8>(of(i) + 0x80) != 0).collect(), row)
                }
                Kind::Complex => {
                    let (a, b) = list(0xE0);
                    let n = sound(b.wrapping_sub(a) / 0x144)?;
                    let (c, d) = list(0x140);
                    let first: u64 = if c < d { rd(c) } else { return None };
                    (rd(this + 0x1E8), rd(first + 4), (0..n).map(|i| rd(a + i * 0x144 + 4)).collect(), vec![], 0)
                }
            };
            if model == 0 || root < 0 {
                return None;
            }
            let pose: u64 = rd(model + POSE);
            if pose == 0 {
                return None;
            }
            // (Asked as its own step asks: a function of the thing it belongs to, or of the model's.)
            let of = if kind == Kind::Many { rd::<u64>(model + 0x18) + 0x2E8 } else { rd::<u64>(this + 0x18) + 0x328 };
            let whose = rd::<u64>(of).wrapping_add(rd(of + 0x10));
            let mut ask: u64 = rd(of + 8);
            if ask & 1 != 0 {
                ask = rd(rd::<u64>(whose) + ask - 1);
            }
            let ask: extern "sysv64" fn(u64) -> u64 = std::mem::transmute(ask);
            let model: Bone = rd(ask(whose));
            let mut t = There { pose, root, bones, held, row, base: IDLE, world: IDLE };
            t.base = t.bone(root);
            t.world = then(&t.base, &model);
            Some(t)
        }
    }
    unsafe fn bone(&self, i: i32) -> Bone {
        // SAFETY: a bone of the pose the game's own step would read.
        if i < 0 { IDLE } else { unsafe { rd(self.pose + i as u64 * size_of::<Bone>() as u64) } }
    }
    unsafe fn all(&self) -> Vec<Bone> {
        // SAFETY: as above.
        self.bones.iter().map(|&i| unsafe { self.bone(i) }).collect()
    }
    unsafe fn put(&self, l: &[Bone]) {
        for (&i, b) in self.bones.iter().zip(l).filter(|x| *x.0 >= 0) {
            // SAFETY: as above; the game's own step writes them.
            unsafe { wr(self.pose + i as u64 * size_of::<Bone>() as u64, *b) };
        }
    }
}
const IDLE: Bone = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

/// `a` first, then `b`.
fn then(a: &Bone, b: &Bone) -> Bone {
    std::array::from_fn(|i| {
        let (r, c) = (i / 3, i % 3);
        a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c] + if r == 3 { b[9 + c] } else { 0.0 }
    })
}
fn back(m: &Bone) -> Bone {
    let a = |r: usize, c: usize| m[(r % 3) * 3 + c % 3];
    let minor = |r: usize, c: usize| a(r + 1, c + 1) * a(r + 2, c + 2) - a(r + 1, c + 2) * a(r + 2, c + 1);
    let det = a(0, 0) * minor(0, 0) + a(0, 1) * minor(0, 1) + a(0, 2) * minor(0, 2);
    let d = if det.abs() > 1e-12 { 1.0 / det } else { 0.0 };
    let mut o = IDLE;
    for r in 0..3 {
        for c in 0..3 {
            o[r * 3 + c] = minor(c, r) * d;
        }
    }
    for c in 0..3 {
        o[9 + c] = -(m[9] * o[c] + m[10] * o[3 + c] + m[11] * o[6 + c]);
    }
    o
}
/// A bone on its way from one place to another: its axes stay at right angles and as long as they are.
pub(super) fn between(a: &Bone, b: &Bone, t: f32) -> Bone {
    let mut o: Bone = std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t);
    let long = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let row = |m: &Bone, r: usize| [m[r * 3], m[r * 3 + 1], m[r * 3 + 2]];
    let want: [f32; 3] = std::array::from_fn(|r| long(row(a, r)) + (long(row(b, r)) - long(row(a, r))) * t);
    let (x, y) = (row(&o, 0), row(&o, 1));
    let lx = long(x);
    let turned = |b: &Bone| { let mut k = *b; (k[9], k[10], k[11]) = (o[9], o[10], o[11]); k };
    if lx < want[0] * 0.5 {
        return turned(b); // (Turned round more than a third: there is no way between worth showing.)
    }
    let x = x.map(|v| v / lx);
    let d = x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    let y: [f32; 3] = std::array::from_fn(|i| y[i] - x[i] * d);
    let ly = long(y);
    if ly < want[1] * 0.5 {
        return turned(b);
    }
    let y = y.map(|v| v / ly);
    let mut z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
    if z[0] * b[6] + z[1] * b[7] + z[2] * b[8] < 0.0 {
        z = z.map(|v| -v);
    }
    for i in 0..3 {
        (o[i], o[3 + i], o[6 + i]) = (x[i] * want[0], y[i] * want[1], z[i] * want[2]);
    }
    o
}

/// From where a bone was to where it is: about the bone itself (a turn about the world's middle, hundreds of metres off, would lose the millimetres).
#[derive(Clone, Copy)]
pub(super) struct Shift {
    from: [f32; 3],
    turn: [f32; 9],
    to: [f32; 3],
}
impl Shift {
    pub(super) fn new(was: &Bone, is: &Bone, turning: bool) -> Shift {
        let place = |b: &Bone| [b[9], b[10], b[11]];
        let still = |b: &Bone| { let mut k = *b; (k[9], k[10], k[11]) = (0.0, 0.0, 0.0); k };
        let turn = if turning { then(&back(&still(was)), &still(is)) } else { IDLE };
        Shift { from: place(was), turn: std::array::from_fn(|i| turn[i]), to: place(is) }
    }
    pub(super) fn back(&self) -> Shift {
        let t = self.turn;
        Shift { from: self.to, turn: [t[0], t[3], t[6], t[1], t[4], t[7], t[2], t[5], t[8]], to: self.from }
    }
    pub(super) fn point(&self, p: [f32; 3]) -> [f32; 3] {
        let d: [f32; 3] = std::array::from_fn(|k| p[k] - self.from[k]);
        std::array::from_fn(|k| d[0] * self.turn[k] + d[1] * self.turn[3 + k] + d[2] * self.turn[6 + k] + self.to[k])
    }
    fn bone(&self, b: &Bone) -> Bone {
        let p = self.point([b[9], b[10], b[11]]);
        std::array::from_fn(|i| if i >= 9 { p[i - 9] } else { (0..3).map(|k| b[i / 3 * 3 + k] * self.turn[k * 3 + i % 3]).sum() })
    }
}
/// Moves what a step works on in the world: the points as they are and as they were, and where it last saw its bone.
unsafe fn shift(kind: Kind, this: u64, by: &Shift) {
    // SAFETY: the game's component, whose own step reads and writes the same.
    unsafe {
        // (The list, how long each of it is, the places in each of points; where the bone was seen last.)
        let (list, each, points, seen): (u64, u64, &[u64], u64) = match kind {
            Kind::Single => (0x128, 0x84, &[0x60, 0x6C], 0xC8),
            Kind::Many => (0x108, 0xA8, &[0x30, 0x3C], 0xD0),
            Kind::Complex => (0xE0, 0x144, &[0x14], 0),
        };
        let (a, b): (u64, u64) = (rd(this + list), rd(this + list + 8));
        for i in 0..(b.wrapping_sub(a) / each).min(512) {
            for at in points {
                wr(a + i * each + at, by.point(rd(a + i * each + at)));
            }
        }
        if seen != 0 {
            wr(this + seen, by.bone(&rd(this + seen)));
        }
    }
}
/// A bone that is further off than this from one frame to the next was put there.
const PUT: f32 = 2.5;

/// One of them between its steps.
#[derive(Default)]
struct Hung {
    frame: u64,
    bones: Vec<i32>,
    root: i32,
    /// Its bones after the step before the last and after the last, seen from the one it hangs on.
    was: Vec<Bone>,
    is: Vec<Bone>,
    /// Time of the game's that wasn't stepped yet.
    owed: f32,
    /// Where the bone it hangs on was in the world last frame.
    world: Option<Bone>,
    told: Told,
}
static ALL: Mutex<Option<HashMap<u64, Hung>>> = Mutex::new(None);

extern "sysv64" fn single(step: f32, this: u64, manager: u64) {
    if let Some(f) = own::single() {
        paced(Kind::Single, f, step, this, manager);
    }
}
extern "sysv64" fn many(step: f32, this: u64, manager: u64) {
    if let Some(f) = own::many() {
        paced(Kind::Many, f, step, this, manager);
    }
}
extern "sysv64" fn complex(step: f32, this: u64, manager: u64) {
    if let Some(f) = own::complex() {
        paced(Kind::Complex, f, step, this, manager);
    }
}

fn paced(kind: Kind, f: Step, step: f32, this: u64, manager: u64) {
    let rate = RATE.load(Relaxed);
    let telling = TELL.load(Relaxed);
    if rate == 0 && !telling {
        return f(step, this, manager);
    }
    // SAFETY: the game's component, as it hands it to its own step.
    let Some(t) = (unsafe { There::of(kind, this, manager) }) else { return f(step, this, manager) };
    let mut h = ALL.lock().get_or_insert_with(HashMap::new).remove(&this).unwrap_or_default();
    let frame = FRAME.load(Relaxed);
    // (Another one in the same place, or one that wasn't there for a while.)
    if h.bones != t.bones || h.root != t.root || frame > h.frame + 8 {
        h = Hung { bones: t.bones.clone(), root: t.root, told: Told { kind: Some(kind), ..Default::default() }, ..Default::default() };
    }
    h.frame = frame;
    // SAFETY: as above.
    unsafe {
        if rate == 0 {
            f(step, this, manager);
            h.is.clear();
        } else {
            h.go(kind, &t, f, step, 1.0 / rate as f32, this, manager);
        }
        if telling {
            h.told.note(&t, step);
        }
    }
    let mut g = ALL.lock();
    let g = g.get_or_insert_with(HashMap::new);
    g.insert(this, h);
    // (Those of an area that was left.)
    if g.len() > 200 {
        g.retain(|_, h| h.frame + 600 > frame);
    }
}

/// Steps a frame may take at most: below that rate it goes slower, as the game itself does.
const MOST: u32 = 4;

impl Hung {
    #[allow(clippy::too_many_arguments)]
    unsafe fn go(&mut self, kind: Kind, t: &There, f: Step, step: f32, whole: f32, this: u64, manager: u64) {
        // SAFETY: the caller's.
        unsafe {
            let first = self.is.is_empty();
            let root = t.base;
            let drawn = t.all();
            let step = step.clamp(0.0, whole * MOST as f32);
            // (Where the bone was last frame, if it came from there.)
            let from = self.world.replace(t.world).filter(|w| !first && step > 0.0 && (0..3).all(|c| (w[9 + c] - t.world[9 + c]).abs() < PUT));
            self.owed = if first { whole } else { self.owed + step };
            let mut k = 0;
            while self.owed >= whole * 0.999 && k < MOST {
                if k > 0 {
                    // (Each step begins with the bones as they are drawn, not as the last one left them.)
                    t.put(&drawn);
                }
                // (So long before this frame the step's own time was.)
                let ago = ((self.owed - whole) / step.max(1e-6)).clamp(0.0, 1.0);
                // (Bodies turn and go by speeds of their own: they are moved, not turned; it is a matter of milliseconds.)
                let off = from.filter(|_| ago > 0.001).map(|w| Shift::new(&between(&t.world, &w, ago), &t.world, kind != Kind::Complex));
                if let Some(o) = &off {
                    shift(kind, this, o);
                }
                f(whole, this, manager);
                if let Some(o) = &off {
                    shift(kind, this, &o.back());
                }
                let after = t.all();
                if k == 0 && after == drawn {
                    // (It is switched off, or has no weight: the bones stay as they are drawn.)
                    self.is.clear();
                    self.owed = 0.0;
                    return;
                }
                let to_root = back(&root);
                let is: Vec<Bone> = after.iter().map(|b| then(b, &to_root)).collect();
                self.was = if first && k == 0 { is.clone() } else { std::mem::replace(&mut self.is, vec![]) };
                self.is = is;
                self.owed -= whole;
                k += 1;
            }
            self.owed = self.owed.clamp(0.0, whole);
            let part = self.owed / whole;
            let mut l: Vec<Bone> = self.was.iter().zip(&self.is).map(|(a, b)| then(&between(a, b, part), &root)).collect();
            if t.row > 0 && t.held.iter().any(|x| *x) {
                drawn_along(&mut l, &drawn, &t.held, &t.bones, t.row);
            }
            t.put(&l);
        }
    }
}

/// Bones that are held go with what holds them, which the animation has moved on since the last step: they are put there, and those between two of them in a row
/// are drawn along, more the nearer they are.
fn drawn_along(l: &mut [Bone], drawn: &[Bone], held: &[bool], bones: &[i32], row: usize) {
    for r in 0..l.len() / row.max(1) {
        let of = |i: usize| r * row + i;
        let off: Vec<Option<[f32; 3]>> = (0..row).map(|i| (held[of(i)] && bones[of(i)] >= 0).then(|| std::array::from_fn(|c| drawn[of(i)][9 + c] - l[of(i)][9 + c]))).collect();
        for i in 0..row {
            let before = (0..=i).rev().find_map(|k| off[k].map(|o| (i - k, o)));
            let behind = (i..row).find_map(|k| off[k].map(|o| (k - i, o)));
            let o = match (before, behind) {
                (Some((a, x)), Some((b, y))) if a + b > 0 => std::array::from_fn(|c| (x[c] * b as f32 + y[c] * a as f32) / (a + b) as f32),
                (Some((_, x)), _) | (_, Some((_, x))) => x,
                _ => continue,
            };
            if o.iter().all(|v| v.is_finite() && v.abs() < 1.0) {
                (0..3).for_each(|c| l[of(i)][9 + c] += o[c]);
            }
        }
    }
}

// --- Looking at them ------------------------------------------------------------------------------------------------------------

pub static TELL: AtomicBool = AtomicBool::new(false);
/// How its bones went since this was last asked (`native hung tell NAME`), seen from the one it hangs on.
#[derive(Default)]
struct Told {
    kind: Option<Kind>,
    frames: u32,
    time: f32,
    speeds: Vec<u32>,
    most: f32,
    way: f64,
    last: Vec<[f32; 3]>,
    /// How many of its bones in how many frames were above the one it hangs on (by 5 cm and more), and how many there were: what hangs is below it, what flies about isn't.
    over: [u64; 2],
    /// The last frames in short, written out where a bone goes faster than `WILD` metres a second (what came before it is what matters).
    lately: std::collections::VecDeque<String>,
    quiet: u32,
}
const WILD: f32 = 15.0;
impl Told {
    unsafe fn note(&mut self, t: &There, step: f32) {
        // SAFETY: the caller's.
        let l: Vec<[f32; 3]> = unsafe {
            let from = back(&t.base);
            t.all().iter().map(|b| then(b, &from)).map(|b| [b[9], b[10], b[11]]).collect()
        };
        // SAFETY: as above.
        unsafe {
            let model = then(&back(&t.base), &t.world);
            for (b, _) in t.all().iter().zip(&t.bones).filter(|x| *x.1 >= 0) {
                self.over[0] += (then(b, &model)[10] > t.world[10] + 0.05) as u64;
                self.over[1] += 1;
            }
        }
        if self.last.len() == l.len() && step > 0.0 {
            self.speeds.resize(121, 0);
            let mut fast = (0, 0.0f32);
            for (n, ((a, b), _)) in l.iter().zip(&self.last).zip(&t.bones).enumerate().filter(|x| *x.1.1 >= 0) {
                let way = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt();
                let v = way / step;
                if v > fast.1 {
                    fast = (n, v);
                }
                self.most = self.most.max(v);
                self.way += way as f64;
                self.speeds[((v * 5.0) as usize).min(120)] += 1;
            }
            let held: String = t.held.iter().map(|h| if *h { '1' } else { '0' }).collect();
            let p = l[fast.0];
            self.lately.push_back(format!("{} {:.2} ms, bone {} of {} at {:.1} m/s, {:.2} {:.2} {:.2} from it; it hangs at {:.3} {:.3} {:.3}; held {held}", FRAME.load(Relaxed), step * 1e3, fast.0, l.len(), fast.1, p[0], p[1], p[2], t.world[9], t.world[10], t.world[11]));
            if self.lately.len() > 14 {
                self.lately.pop_front();
            }
            self.quiet = self.quiet.saturating_sub(1);
            if fast.1 > WILD && self.quiet == 0 && t.row > 0 {
                self.quiet = 400;
                crate::info!("native: hung: wild: {}", self.lately.iter().cloned().collect::<Vec<_>>().join(" | "));
            }
            self.frames += 1;
            self.time += step;
        }
        self.last = l;
    }
}
/// What each did since the last time, into the log.
pub fn tell(name: &str) {
    TELL.store(true, Relaxed);
    let mut g = ALL.lock();
    let now = FRAME.load(Relaxed);
    let mut l: Vec<String> = vec![];
    for (this, h) in g.get_or_insert_with(HashMap::new).iter_mut().filter(|h| h.1.told.frames > 0 && h.1.frame + 60 > now) {
        let last = std::mem::take(&mut h.told.last);
        let kind = h.told.kind;
        let t = std::mem::replace(&mut h.told, Told { kind, last, ..Default::default() });
        let all: u32 = t.speeds.iter().sum();
        let within = |share: f32| {
            let mut n = 0;
            t.speeds.iter().position(|x| { n += x; n as f32 >= all as f32 * share }).unwrap_or(120) as f32 * 0.2 + 0.2
        };
        let bones = h.bones.iter().filter(|b| **b >= 0).count();
        l.push(format!("{:?} {this:x} of {bones} bones on {}: {} frames in {:.1} s, a bone goes {:.3} m/s in the mean, half under {:.1}, 95 % under {:.1}, 99.9 % under {:.1}, the fastest {:.1}; above it {:.1} %", t.kind.unwrap_or(Kind::Single), h.root, t.frames, t.time, t.way / t.time.max(1e-3) as f64 / bones.max(1) as f64, within(0.5), within(0.95), within(0.999), t.most, 100.0 * t.over[0] as f64 / t.over[1].max(1) as f64));
    }
    drop(g);
    l.sort();
    for x in l {
        crate::info!("native: hung {name}: {x}");
    }
}

/// `SOTC_HUNG=N`.
pub fn begin() {
    if let Some(n) = std::env::var("SOTC_HUNG").ok().and_then(|v| v.trim().parse().ok()) {
        RATE.store(n, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(a: f32, at: [f32; 3]) -> Bone {
        let (s, c) = a.sin_cos();
        [c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0, at[0], at[1], at[2]]
    }
    fn near(a: &Bone, b: &Bone) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
    }

    /// Seen from another bone and back it is the same; half way between two turns is half the turn.
    #[test]
    fn turns() {
        let (a, r) = (turn(0.4, [1.0, 2.0, 3.0]), turn(-1.1, [0.5, -0.25, 4.0]));
        assert!(near(&then(&then(&a, &back(&r)), &r), &a));
        assert!(near(&between(&turn(0.2, [0.0; 3]), &turn(0.6, [2.0, 0.0, 0.0]), 0.5), &turn(0.4, [1.0, 0.0, 0.0])));
        // Turned right round: the newer one, in the place between.
        assert!(near(&between(&turn(0.0, [0.0; 3]), &turn(std::f32::consts::PI, [1.0, 0.0, 0.0]), 0.5), &turn(std::f32::consts::PI, [0.5, 0.0, 0.0])));
    }

    /// What goes with a bone from where it was to where it is, and back.
    #[test]
    fn shifts() {
        let (a, b) = (turn(0.3, [300.0, -5.0, 200.0]), turn(0.35, [300.2, -5.0, 200.1]));
        let s = Shift::new(&a, &b, true);
        let near3 = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 2e-4);
        // A point half a metre along the bone's first axis stays there.
        let at = |m: &Bone| [m[9] + 0.5 * m[0], m[10] + 0.5 * m[1], m[11] + 0.5 * m[2]];
        assert!(near3(s.point(at(&a)), at(&b)) && near3(s.back().point(at(&b)), at(&a)));
        assert!(s.bone(&a).iter().zip(&b).all(|(x, y)| (x - y).abs() < 2e-4));
    }

    /// Held at both ends: the ends are where they are held, the middle goes half of each.
    #[test]
    fn held() {
        let mut l: Vec<Bone> = (0..5).map(|i| turn(0.0, [i as f32, 0.0, 0.0])).collect();
        let drawn: Vec<Bone> = (0..5).map(|i| turn(0.0, [i as f32, if i == 0 { 0.2 } else { 0.4 }, 0.0])).collect();
        drawn_along(&mut l, &drawn, &[true, false, false, false, true], &[1, 2, 3, 4, 5], 5);
        let y: Vec<f32> = l.iter().map(|b| b[10]).collect();
        assert!(y.iter().zip([0.2, 0.25, 0.3, 0.35, 0.4]).all(|(a, b)| (a - b).abs() < 1e-5), "{y:?}");
    }
}
