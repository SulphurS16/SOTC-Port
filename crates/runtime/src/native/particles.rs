//! Particles in the pictures between two frames (docs/native/ENGINE.md, "Particles").
//!
//! A program of its own moves each emitter's particles, a lane for each: it reads one from the emitter's list as the frame before left it (48 bytes or more, the
//! place first; three such lists take turns), moves it, writes a record of it for the draws (all emitters' into one array: 100 bytes a sprite) and then the particle into
//! this frame's list. Of the game's 1,441 such programs 1,408 are built exactly so and draw sprites; 29 draw small models, whose records hold the place before too.
//!
//! While pictures come between, the sprites' programs run in an edition that notes with each particle where it is drawn, and with each record how far that is
//! from where the same particle was drawn a frame before (`gnm::shaders::Variant::moves`), whatever turned its own place into one in the world: an emitter that moves, an
//! offset. Before a picture is drawn the records go on by a part of that way (`programs/particles.comp`), and back behind the last.

use super::core;
use gnm::gpu::{Access, Buffer, Commands, Pipeline};
use gnm::programs::Program;
use gnm::tape::Step;
use parking_lot::Mutex;
use gnm::shaders::{self, Moves};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};

/// How the game's programs are built that move particles drawn as sprites.
const SPRITES: Moves = Moves { tables: [0x10, 0x20], before: 0x50, record: 0xC0, after: 0x100, models: 0xD0 };
/// Bytes of a small model's record: where it is and where it was, three rows of four numbers each, and 32 more.
const MODEL: u32 = 128;
/// Bytes of a sprite's record. (Of a particle: 48 at least, more where its emitter keeps more of each.)
const RECORD: u32 = 100;
/// Notes for so many particles a frame, and for so many records (the engine's array has room for as many).
const THINGS: u32 = 1 << 18;
const RECORDS: u32 = 1 << 17;
/// The word that says that a step takes notes (`gnm::moves::Words`, number 8).
const MARK: u32 = 0x7061_7274;
/// Metres a second beyond which a particle was put somewhere else (rain that comes in again on the other side).
const FASTEST: f32 = 150.0;

struct Notes {
    /// Of the particles, two frames' in turn; of the records.
    things: Buffer,
    records: Buffer,
    /// The turn of the last frame that moved particles; its number and the one before's; how many notes of it are given out.
    turn: u32,
    frame: u32,
    before: u32,
    next: u32,
    /// Where each list's notes begin, by its address: of this frame and of the one before.
    now: HashMap<u64, u32>,
    last: HashMap<u64, u32>,
}
static NOTES: Mutex<Option<Notes>> = Mutex::new(None);
/// Steps that take notes; those that had no list before; those without room.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub fn begin() {
    gnm::moves::HOW.set((SPRITES, words)).ok();
}
/// Pictures come between from now on, or no longer.
pub fn set(on: bool) {
    gnm::moves::ON.store(on, Release);
}

/// A V#: the address, bytes of an element, how many.
fn sharp(core: &gnm::Core, at: u64) -> Option<(u64, u32, u32)> {
    let w = |k: u64| core.space.read(at + 4 * k);
    let (a, b) = (w(0)?, w(1)?);
    Some((a as u64 | (b as u64 & 0xFFF) << 32, b >> 16 & 0x3FFF, w(2)?))
}
fn table(core: &gnm::Core, user: &[u32], at: u32) -> Option<u64> {
    let a = user[0] as u64 | (user[1] as u64 & 0xFFFF) << 32;
    Some(core.space.read(a + at as u64)? as u64 | (core.space.read(a + at as u64 + 4)? as u64 & 0xFFFF) << 32)
}

/// Where the notes of a dispatch lie (`gnm::moves::Words`).
fn words(core: &gnm::Core, user: &[u32; 16], at: u32) -> Option<[u32; 12]> {
    let t = table(core, user, at)?;
    let (before, after, records) = (sharp(core, t + SPRITES.before as u64)?, sharp(core, t + SPRITES.after as u64)?, sharp(core, t + SPRITES.record as u64)?);
    if before.1 < 12 || after.1 != before.1 || records.1 != RECORD || records.2 > RECORDS {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| crate::warn!("native: between: particles whose lists aren't as expected stand still in pictures between: {before:x?} {after:x?} {records:x?}"));
        return None;
    }
    let mut g = NOTES.lock();
    if g.is_none() {
        let made = core.g.buffer(16 * 2 * THINGS as u64).and_then(|t| Ok((t, core.g.buffer(16 * RECORDS as u64)?)));
        match made {
            Ok((things, records)) => *g = Some(Notes { things, records, turn: 0, frame: 1, before: 0, next: 0, now: HashMap::new(), last: HashMap::new() }),
            Err(e) => {
                crate::warn!("native: between: no memory for the particles' notes ({e}): they stand still in pictures between");
                set(false);
                return None;
            }
        }
    }
    let n = g.as_mut().unwrap();
    let turn = core.turn.load(Relaxed);
    if n.turn != turn {
        (n.turn, n.before, n.next) = (turn, n.frame, 0);
        n.frame = n.frame.wrapping_add(1).max(1);
        n.last = std::mem::take(&mut n.now);
    }
    if n.next + after.2 > THINGS {
        COUNTS[2].fetch_add(1, Relaxed);
        return None;
    }
    let first = n.next + (n.frame & 1) * THINGS;
    n.next += after.2;
    n.now.insert(after.0, first);
    let from = n.last.get(&before.0).copied();
    COUNTS[from.is_none() as usize].fetch_add(1, Relaxed);
    let two = |a: u64| [a as u32, (a >> 32) as u32];
    let ([t0, t1], [r0, r1], [a0, a1]) = (two(n.things.address), two(n.records.address), two(records.0));
    Some([from.unwrap_or(u32::MAX), first, n.frame, n.before, t0, t1, r0, r1, MARK, a0, a1, records.2])
}

/// A frame's particles, as its steps say: the sprites' records and the notes of that frame.
#[derive(Clone, Copy, Debug)]
pub struct Moved {
    records: u64,
    count: u32,
    frame: u32,
}

/// The records of the small models a step moves: their address, how many there may be.
pub fn models(s: &Step) -> Option<(u64, u32)> {
    let shaders::Movers::Models(at) = s.program?.moves(&SPRITES)? else { return None };
    let (a, stride, n) = sharp(core(), table(core(), &s.words, at)? + SPRITES.models as u64)?;
    (stride == MODEL && n <= 1 << 20).then_some((a, n))
}

/// Whether a step took notes, and of what.
pub fn of(s: &Step) -> Option<Moved> {
    let w = &s.words[shaders::MOVES_WORDS as usize..];
    (s.count == 16 && w[8] == MARK).then(|| Moved { records: w[9] as u64 | (w[10] as u64) << 32, count: w[11], frame: w[2] })
}

static ONWARD: Mutex<Option<Pipeline>> = Mutex::new(None);
/// (`native particles stand|go`, to compare.)
pub static STAND: AtomicBool = AtomicBool::new(false);

/// The records of what moves a part `part` of its way further than its frame has it, being `done` already; `step`: that frame's step in seconds. (Between walls.)
pub fn shift(c: &mut Commands, m: &Option<Moved>, l: &[(u64, u32)], done: f32, part: f32, step: f32) {
    if STAND.load(Relaxed) && done == 0.0 {
        return;
    }
    let mut p = ONWARD.lock();
    if p.is_none() {
        let words: Vec<u32> = include_bytes!("programs/particles.spv").chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        match core().g.module(&words).and_then(|m| core().g.compute(&m, 0)) {
            Ok(x) => *p = Some(x),
            Err(e) => return crate::warn!("native: between: particles: {e}"),
        }
    }
    let Some(p) = p.as_ref() else { return };
    let two = |a: u64| [a as u32, (a >> 32) as u32];
    let far = (FASTEST * step).max(0.5);
    for &(a, n) in l {
        if let Some((b, at)) = core().space.find(a).filter(|(b, at)| at + MODEL as u64 * n as u64 <= b.size) {
            let [r0, r1] = two(b.address + at);
            c.compute(p, &[r0, r1, 0, 0, n, MODEL / 4, 0, done.to_bits(), part.to_bits(), far.to_bits(), 1], n.div_ceil(256), 1, 1);
        }
    }
    let Some(m) = m else { return };
    let Some((b, at)) = core().space.find(m.records) else { return };
    let Some(notes) = NOTES.lock().as_ref().map(|n| n.records.address) else { return };
    let ([r0, r1], [n0, n1]) = (two(b.address + at), two(notes));
    let asked = done == 0.0 && WAYS.load(Relaxed) > 0;
    if asked {
        ask(c, m, step, part, false);
    }
    c.compute(p, &[r0, r1, n0, n1, m.count, RECORD / 4, m.frame, done.to_bits(), part.to_bits(), far.to_bits(), 0], m.count.div_ceil(256), 1, 1);
    if asked {
        ask(c, m, step, part, true);
        WAYS.fetch_sub(1, Relaxed);
    }
}

/// (`native particles ways`) Two frames in a row with pictures behind them, looked at: how many sprites know their way, how far they went, whether the first picture
/// had them where it should, and how far off a picture half way to the next frame is, with their ways and without.
static WAYS: AtomicU32 = AtomicU32::new(0);
struct Asked {
    /// The notes; the records as the frame has them, and as the picture had them.
    notes: Buffer,
    records: [Buffer; 2],
    moved: Moved,
    step: f32,
    part: f32,
    submission: u64,
}
static READ: Mutex<Vec<Asked>> = Mutex::new(Vec::new());
pub fn ways() {
    READ.lock().clear();
    WAYS.store(2, Relaxed);
}
/// Before the records go on, and after.
fn ask(c: &mut Commands, m: &Moved, step: f32, part: f32, after: bool) {
    let g = core().g;
    let Some((b, at)) = core().space.find(m.records) else { return };
    let bytes = RECORD as u64 * m.count as u64;
    c.buffers(Access::Compute, Access::CopyFrom);
    c.barriers();
    if after {
        if let Some(a) = READ.lock().last().filter(|a| a.submission == 0) {
            c.copy_buffer(b, at, &a.records[1], 0, bytes);
        }
    } else if let (Ok(n), Ok(x), Ok(y)) = (g.readback_buffer(16 * RECORDS as u64), g.readback_buffer(bytes), g.readback_buffer(bytes)) {
        if let Some(notes) = NOTES.lock().as_ref() {
            c.copy_buffer(&notes.records, 0, &n, 0, n.size);
        }
        c.copy_buffer(b, at, &x, 0, bytes);
        READ.lock().push(Asked { notes: n, records: [x, y], moved: *m, step, part, submission: 0 });
    }
    c.buffers(Access::CopyTo, Access::Compute);
    c.barriers();
}
/// The submission those were copied in.
pub fn handed(n: u64) {
    let mut l = READ.lock();
    if let Some(a) = l.last_mut().filter(|a| a.submission == 0) {
        a.submission = n;
    }
    if l.len() == 2 && WAYS.load(Relaxed) == 0 {
        let l = std::mem::take(&mut *l);
        std::thread::spawn(move || told(l));
    }
}
fn told(l: Vec<Asked>) {
    core().g.wait(l[1].submission);
    type V = [f32; 3];
    let long = |a: V| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    // Of each record with a note of its frame: where it is, its way, where the picture had it.
    let of = |a: &Asked| -> Vec<(V, V, V)> {
        // SAFETY: mapped, as large, written by the card before.
        let (n, x, y) = unsafe {
            let words = |b: &Buffer, n: usize| std::slice::from_raw_parts(b.ptr() as *const f32, n);
            let k = (RECORD / 4 * a.moved.count) as usize;
            (std::slice::from_raw_parts(a.notes.ptr() as *const [f32; 4], RECORDS as usize), words(&a.records[0], k), words(&a.records[1], k))
        };
        let v = |s: &[f32], i: usize| -> V { std::array::from_fn(|k| s[i * RECORD as usize / 4 + k]) };
        (0..a.moved.count as usize).filter(|&i| n[i][3].to_bits() == a.moved.frame).map(|i| (v(x, i), [n[i][0], n[i][1], n[i][2]], v(y, i))).collect()
    };
    let (a, b) = (of(&l[0]), of(&l[1]));
    let q = |mut v: Vec<f32>| -> String {
        v.sort_by(f32::total_cmp);
        [50, 90, 99].map(|p| v.get((v.len() * p / 100).min(v.len().saturating_sub(1))).map_or("-".into(), |x| format!("{x:.4}"))).join(" ")
    };
    let far = (FASTEST * l[0].step).max(0.5);
    let wrong = a.iter().filter(|(p, w, r)| long(*w) < far && long(std::array::from_fn(|k| r[k] - p[k] - l[0].part * w[k])) > 1e-3 + 1e-6 * long(*p)).count();
    crate::info!("native: particles: {} sprites know their way; in {:.1} ms they went {} m (50, 90, 99 %); the picture had {wrong} of them elsewhere than it should, {} of the way on", a.len(), l[0].step * 1e3, q(a.iter().map(|x| long(x.1)).collect()), l[0].part);
    // Each of the second frame's, found again in the first by where it came from.
    let cell = |p: V| -> [i32; 3] { p.map(|x| (x * 50.0).floor() as i32) };
    let mut at: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    for (i, x) in a.iter().enumerate() {
        at.entry(cell(x.0)).or_default().push(i);
    }
    let (mut with, mut without) = (Vec::new(), Vec::new());
    for (p, w, _) in &b {
        let was: V = std::array::from_fn(|k| p[k] - w[k]);
        let c = cell(was);
        let near = (0..27).filter_map(|n| at.get(&[c[0] + n % 3 - 1, c[1] + n / 3 % 3 - 1, c[2] + n / 9 - 1])).flatten();
        let Some(i) = near.copied().min_by(|&i, &j| long(std::array::from_fn(|k| a[i].0[k] - was[k])).total_cmp(&long(std::array::from_fn(|k| a[j].0[k] - was[k])))) else { continue };
        if long(std::array::from_fn(|k| a[i].0[k] - was[k])) > 2e-3 {
            continue;
        }
        let half: V = std::array::from_fn(|k| (was[k] + p[k]) / 2.0);
        let share = 0.5 * l[1].step / l[0].step.max(1e-4);
        with.push(long(std::array::from_fn(|k| was[k] + share * a[i].1[k] - half[k])));
        without.push(long(std::array::from_fn(|k| was[k] - half[k])));
    }
    crate::info!("native: particles: {} found again in the next frame ({:.1} ms): half way there a picture has them {} m off their place with their ways, {} standing still", with.len(), l[1].step * 1e3, q(with), q(without));
}

/// In words, for the log's line of figures; counted anew after.
pub fn status() -> String {
    let c = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    let all = gnm::moves::COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    format!("; {} particle steps ({} not ready to take notes, {} without any), {} know the frame before{}", all[0], all[1], all[2], c[0], if c[2] > 0 { format!(", {} without room", c[2]) } else { String::new() })
}

static TELL: AtomicU32 = AtomicU32::new(0);
/// `native particles tell`: the buffers of the next dispatches that look like a program that moves particles.
pub fn tell(n: u32) {
    TELL.store(n, Relaxed);
}
pub fn look(c: &gnm::Context, p: &'static Program, user: &[u32; 16]) {
    if TELL.load(Relaxed) == 0 {
        return;
    }
    for at in SPRITES.tables {
        let Some(t) = table(c.core(), user, at).filter(|t| *t > 1 << 32) else { continue };
        if sharp(c.core(), t + SPRITES.record as u64).is_none_or(|v| v.1 != RECORD) {
            continue;
        }
        if TELL.fetch_update(Relaxed, Relaxed, |x| x.checked_sub(1)).is_err() {
            return;
        }
        let l: Vec<String> = (2..19).map(|k| k * 0x10u64).map(|o| sharp(c.core(), t + o).map_or("-".into(), |(b, s, n)| format!("+{o:x}: {b:x} {s}x{n}"))).collect();
        crate::info!("native: particles: {} table +{at:x} at {t:x}: {}", p.name, l.join(", "));
        return;
    }
}
