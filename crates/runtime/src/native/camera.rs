//! How the game's camera moves, where it goes by the picture instead of by time. On the console all pictures are equally long, 33 ms or 17, and
//! none of this shows. Here they are short, and seldom two alike. (Found by the check of a ride's pictures, `watching`, on 2026-12-23: the grass was
//! smeared away in single pictures, what the owner had seen in a ride on 2026-12-21. docs/native/ENGINE.md, "What goes by the frame".)
//!
//! **Shakes** (0x58fa00 adds up to ten at once: the sway at a gallop, a colossus's steps, blows). Each is a motion whose keys lie 1/30 s apart, read
//! with straight lines between them, that begins with its first key as it is, and begins again from there when its last is reached. A first key
//! that isn't nothing, or a last one that isn't the first once more, comes over one picture like any other step. The gallop's sway (44 keys, its
//! last nothing at all, its first 0.16 degrees off) hopped once every 1.47 s, five points at 2560x1440, and since the blur of what moves is as
//! long as the camera is fast, that one picture was smeared as a whole. Here such a step takes 1/30 s at any rate: what is left of it goes evenly
//! over the first key's time; and when a shake ends, what it was at goes to nothing over as long.
//!
//! **Dragging** (0x7acfd0). The view turns after who it follows as a trailer does, by how far the place it looks at went in this frame; and that way
//! is smoothed over some frames first. So the turn was as large in a frame of 5 ms as in one of 12: in every turn on horseback one picture was
//! smeared and the next sharp. Here what is kept of it is a speed: before each frame it is brought to that frame's length. And what is too little
//! to count, 3 mm a frame, is as much in a second as on the console: at 240 pictures a second the view didn't turn after a slow walk at all.
//!
//! **What is too small to count** (57 places in the camera's arithmetic): an angle that changes by less than 0.0001 in a frame stays as it is. That is
//! 0.17 degrees a second at 30 pictures and 1.4 at 240, where every movement that eases out would end with a jerk. Here it shrinks with the frame.
//!
//! **The blur of what moves** (0xb5b10, 0xb50c0) is as long as the camera is fast from the picture before to this one. There are movements the game
//! makes at a stroke: a rock pushes the camera, its eye is 30 cm further in the next picture. On the console that takes a frame of 33 ms; in one of 6
//! the camera is five times as fast, and that single picture was smeared as a whole, five times as far. So a picture's blur is no longer than the
//! camera's way over the last 1/30 s makes it (`seen`). And while the mouse turns the view it is no shorter either: a mouse that tells its way 125
//! times a second says nothing in every second frame of 250, and those were sharp between blurred ones (`Lack`; `hops`). What the mouse turns is blurred
//! for the time a picture is shown, not for the console's sixtieth of a second, and never far (`hops::told_of_the_mouse`): a hand turns the view ten times
//! as fast as a thumb on a stick, and the whole picture was smeared as far as the engine's blur goes (the owner, 2026-12-26).
//!
//! **How far it stands off** (0x7c24a0) is the player's to say, too (`camera_distance`): the ways it follows in (on foot, riding, climbing, ...) are records of
//! the game's data, a name first, the distance at +0x1A8, which all that needs it reads through that one function, before rocks push the eye nearer.
//!
//! **Whether it goes back behind who it follows** (0x7a95c0, `auto_center_camera`, 2026-12-31). What Wander does says in two bits whether the view turns after him (across, up and down), and where he rides what
//! the horse does says it. The camera asks once a frame, after the player's own turning and the seconds it waits for more of it (`shadow_CameraAutoRotDelayTime`), and before that for the
//! button that turns it back. Off, the answer is no, and nothing drags the view after him either: it moves along with him as the player left it. The button, a colossus looked at, aiming and the game's own shots
//! have ways of their own.
//! While it follows (mode 1) there is another that doesn't ask: two pulls (0x7a8e80) that bring the view back to where the way it follows in wants it, one across and one up and down. The second is always on, also while he stands: a view
//! turned down by 20 degrees was level again after three seconds (issue 11, until 2027-01-01 with the setting off, too). Off, their ramps go down instead of up, but not while he holds the sword up (`RAISED`). Two more keep the camera out of the ground and out of walls: they stay.

use super::patch::{own, rd, redirect, wr};
use super::view::Rows;
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

own! {
    frame(also): 0x79ec10, fn(f32), frame;
    shakes(also): 0x58fa00, fn(u64, u64, u64, u64) -> u64, shakes;
    shake(also): 0x58e2f0, fn(u64, u64, u64, u64, u64, u64, u64) -> u64, shake;
    drag(also): 0x7acfd0, fn(f32, u64, u64, u64) -> u64, drag;
    blur(also): 0xb5b10, fn(u64, u64, u64), blur;
    blur_too(also): 0xb50c0, fn(u64, u64, u64), blur_too;
    distance: 0x7c24a0, fn(u64) -> f32, distance;
    turns(also): 0x7a95c0, fn(u64) -> u32, turns;
    eases(also): 0x7a8e80, fn(f32, f32, f32, f32, f32, f32, f32, f32, f32, u64, u32, u64) -> f32, eases;
}

// --- Whether it goes back behind who it follows --------------------------------------------------------------------------------------

/// `auto_center_camera`.
static CENTERS: AtomicBool = AtomicBool::new(true);
pub fn set_centers(on: bool) {
    CENTERS.store(on, Relaxed);
}
/// He holds the sword up into the sun, and the sticks aim its light: the view goes where he turns, by the very same pulls and dragging. So they stay whatever the setting says: off, neither stick moved anything (issue 13, 0.1.4).
/// Told by what he does, two bits of the word the camera reads (+0x410: 0x0040140347f2d128 and its like on foot, 0x00401c0343d0d128 on Agro; the second goes out as he lets the sword down).
static RAISED: AtomicBool = AtomicBool::new(false);
const RAISES: u64 = 1 << 42 | 1 << 30;
fn centers() -> bool {
    CENTERS.load(Relaxed) || RAISED.load(Relaxed)
}
extern "sysv64" fn turns(follows: u64) -> u32 {
    // SAFETY: the engine's own object at the entry of its function, which reads the same word.
    let does: u64 = unsafe { rd(follows + 0x410) };
    RAISED.store(does & RAISES == RAISES, Relaxed);
    // (`native camera pulls`: what he does, in the bits the camera goes by, whenever it changes.)
    if PULLS.load(Relaxed) > 0 {
        static WAS: AtomicU64 = AtomicU64::new(0);
        if WAS.swap(does, Relaxed) != does {
            crate::info!("camera: class {does:#018x}, turns {}, drags {}, the game's answer {}", does >> 0x27 & 3, does >> 0x21 & 15, own::turns().map_or(0, |f| f(follows)));
        }
    }
    if centers() { own::turns().map_or(0, |f| f(follows)) } else { 0 }
}

/// `native camera pulls`: what moves the view by itself, and by how much, goes into the log for so many calls.
pub static PULLS: AtomicU32 = AtomicU32::new(0);

/// The two that bring it back behind who it follows, across and up and down, in the camera (which lies at +0x16B0 of the whole).
const CENTERING: [u64; 2] = [0x31D8 - 0x16B0, 0x3210 - 0x16B0];

/// One of the camera's pulls on an angle: from where it is towards where it wants it, within so much either way, as fast as its ramp has come (`on`: the ramp goes up, else down again).
#[allow(clippy::too_many_arguments)]
extern "sysv64" fn eases(is: f32, wants: f32, a: f32, b: f32, c: f32, d: f32, e: f32, f: f32, step: f32, pull: u64, on: u32, camera: u64) -> f32 {
    let centers = centers() || !CENTERING.contains(&pull.wrapping_sub(camera));
    let on = if centers { on } else { on & !0xFF };
    let r = own::eases().map_or(is, |g| g(is, wants, a, b, c, d, e, f, step, pull, on, camera));
    // (Nor does it run out: the view stays as it was left from the moment it is switched off.)
    let r = if centers { r } else { is };
    if PULLS.load(Relaxed) > 0 && ((r - is).abs() > 1e-6 || on & 0xFF != 0) {
        PULLS.fetch_sub(1, Relaxed);
        crate::info!("camera: pull {:#x} (camera+{:#x}) on {} is {:.3} wants {:.3} now {:.3}", pull, pull.wrapping_sub(camera), on & 0xFF, is.to_degrees(), wants.to_degrees(), r.to_degrees());
    }
    r
}

// --- How far it stands off ---------------------------------------------------------------------------------------------------------

/// The player's choice, of 1.
static FAR: AtomicU32 = AtomicU32::new(0x3F80_0000);
pub fn set_distance(percent: u32) {
    let r = sotc_config::settings::CAMERA_DISTANCE;
    FAR.store((percent.clamp(*r.start(), *r.end()) as f32 / 100.0).to_bits(), Relaxed);
}
/// The distance of the way the camera follows in.
extern "sysv64" fn distance(part: u64) -> f32 {
    static KNOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    // SAFETY: the engine's own object at the entry of its function, which reads the same two words.
    let (way, own) = unsafe {
        let way: u64 = rd(part);
        (way, rd::<f32>(way + 0x1A8))
    };
    let mut k = KNOWN.lock();
    if k.len() < 100 && !k.contains(&way) {
        k.push(way);
        // SAFETY: a record of the game's data: its name's address first.
        let name = unsafe { crate::hle::cstr(rd::<u64>(way) as *const u8) };
        crate::info!("camera: it follows in the way '{name}', {own:.2} m off");
    }
    own * f32::from_bits(FAR.load(Relaxed))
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
type Adds = [[f32; 3]; ADDED.len()];

/// The engine's ten places for shakes, and how large each is.
const PLACES: u64 = 0x2fd8c70;
const PLACE: u64 = 0x138;
/// What the camera takes from its shakes frame by frame: which stood in each place, and what it came to; those that ended, with what is left of the
/// time they go in (of 1).
#[derive(Default)]
struct Shakes {
    adding: bool,
    places: [Option<(u64, u64, Adds)>; 10],
    seen: [bool; 10],
    gone: Vec<(Adds, f32)>,
}
static SHAKES: Mutex<Option<Shakes>> = Mutex::new(None);
/// The step of the frame the camera is at (`frame`).
static STEP: AtomicU32 = AtomicU32::new(0);

/// Adds up the frame's shakes into `out`; whether there are any.
extern "sysv64" fn shakes(out: u64, eye: u64, target: u64, looked: u64) -> u64 {
    let Some(game) = own::shakes() else { return 0 };
    {
        let mut s = SHAKES.lock();
        let s = s.get_or_insert_default();
        (s.adding, s.seen) = (true, [false; 10]);
    }
    let any = game(out, eye, target, looked);
    let mut s = SHAKES.lock();
    let s = s.get_or_insert_default();
    s.adding = false;
    for (k, seen) in s.seen.into_iter().enumerate() {
        if let (false, Some(p)) = (seen, s.places[k]) {
            s.gone.push((p.2, 1.0));
            s.places[k] = None;
        }
    }
    if !MENDED.load(Relaxed) {
        s.gone.clear();
    }
    let part = f32::from_bits(STEP.load(Relaxed)) * 30.0;
    s.gone.iter_mut().for_each(|g| g.1 -= part);
    s.gone.retain(|g| g.1 > 0.0);
    for (adds, left) in &s.gone {
        for (k, a) in ADDED.iter().zip(adds) {
            // SAFETY: what the engine's function has just filled.
            unsafe {
                let v: [f32; 3] = rd(out + 4 * *k as u64);
                wr(out + 4 * *k as u64, [0, 1, 2].map(|i| v[i] + a[i] * left));
            }
        }
    }
    any | !s.gone.is_empty() as u64
}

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
        // (What it came to, for the frame it is no more; another in its place: the one before has ended.)
        let k = at.wrapping_sub(super::patch::base() + PLACES) / PLACE;
        if let (Some(s), true, true) = (SHAKES.lock().as_mut(), r & 0xFF != 0, k < 10) {
            if s.adding {
                let (k, motion) = (k as usize, rd::<u64>(at + MOTION));
                if let Some(p) = s.places[k].filter(|p| (p.0, p.1) != (what, motion)) {
                    s.gone.push((p.2, 1.0));
                }
                s.places[k] = Some((what, motion, ADDED.map(|k| rd(out + 4 * k as u64))));
                s.seen[k] = true;
            }
        }
        r
    }
}

// --- The blur of what moves -------------------------------------------------------------------------------------------------------

/// `native smear 0|1`: a picture's blur as long as this one frame makes it, or as the last 1/30 s does.
pub static EVEN: AtomicBool = AtomicBool::new(true);
/// The longest the console's frames are.
const CONSOLE: f32 = 1.0 / 30.0;
/// How far off what the camera looks at is, about: a metre it goes sideways there is worth this part of a radian.
const OFF: f32 = 0.2;
/// The camera of the frame before; how it went from frame to frame, how long each took, and whether the mouse turned it, the last first.
struct Path {
    last: Option<Rows>,
    ways: VecDeque<([f32; 6], f32, bool)>,
}
static PATH: Mutex<Path> = Mutex::new(Path { last: None, ways: VecDeque::new() });
/// The share of the blur this frame's pictures get (`seen`).
static SHARE: AtomicU32 = AtomicU32::new(0x3F80_0000);

impl Path {
    /// The camera of a new frame, so long after the one before: how fast it was over the last 1/30 s against how fast in this frame, 1 at most; that share of its way in this frame, which
    /// is what the engine blurs by; and the way it went in so long a frame on average.
    /// `hand`: how far the mouse turned the view lately (radians), where it did; `off`: how far the camera stands from whom it follows.
    fn on(&mut self, now: &Rows, step: f32, hand: Option<f32>, off: f32) -> (f32, [f32; 6], [f32; 6]) {
        const NONE: (f32, [f32; 6], [f32; 6]) = (1.0, [0.0; 6], [0.0; 6]);
        let Some(was) = self.last.replace(*now) else { return NONE };
        if !(step > 1e-4) {
            return NONE;
        }
        // (How it turned about its own three ways, and where it went.)
        let turned = |a: usize, b: usize| (0..3).map(|r| was[r][a] * now[r][b] - was[r][b] * now[r][a]).sum::<f32>() * 0.5;
        let way = [turned(1, 2), turned(2, 0), turned(0, 1), (now[0][3] - was[0][3]) * OFF, (now[1][3] - was[1][3]) * OFF, (now[2][3] - was[2][3]) * OFF];
        let part = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        // (Further than the hand can have moved it: a cut in a scene, while somebody plays with the mouse, is one all the same.)
        let leapt = match hand {
            None => part(&way) > 0.6,
            Some(h) => part(&way[..3]) > (1.6 * h + 0.1).max(0.6) || part(&way[3..]) > 1.6 * h * off * OFF + 0.6,
        };
        self.ways.push_front((way, step, leapt));
        let (mut sum, mut time, mut n) = ([0f32; 6], 0f32, 0);
        // (How fast it was on average, what lies in the middle of that time counting most: how many of a mouse's reports fall into it makes no difference then.)
        let (mut mean, mut counted) = ([0f32; 6], 0f32);
        let up_to = |t: f32| if t < 0.5 { 2.0 * t * t } else { 1.0 - 2.0 * (1.0 - t) * (1.0 - t) };
        for (w, s, _) in &self.ways {
            let part = ((CONSOLE - time) / s).min(1.0);
            sum.iter_mut().zip(w).for_each(|(a, b)| *a += b * part);
            let counts = up_to(((time + s * part) / CONSOLE).min(1.0)) - up_to(time / CONSOLE);
            mean.iter_mut().zip(w).for_each(|(a, b)| *a += b / s * counts);
            counted += counts;
            (time, n) = (time + s * part, n + 1);
            if time >= CONSOLE * 0.9999 {
                break;
            }
        }
        self.ways.truncate(n);
        let long = |v: &[f32; 6]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let fast = long(&way) / step;
        let share = if fast > 1e-5 { (long(&sum) / time / fast).clamp(0.0, 1.0) } else { 1.0 };
        // (A cut among them, or somebody put elsewhere: no way at all. But a quick hand turns the view by as much in a long frame, 35 degrees and more, and those smeared all over the picture.)
        if self.ways.iter().any(|w| w.2) {
            return (share, [0.0; 6], [0.0; 6]);
        }
        (share, way.map(|w| w * share), mean.map(|m| m / counted.max(1e-3) * step))
    }
}

/// How far the eye goes (in the world) because the view turns about whom it follows, `off` metres ahead of it: a turn about its own right, up and ahead, by the camera's rows.
fn orbit(now: &Rows, turn: [f32; 3], off: f32) -> [f32; 3] {
    // (The place it turns about stays where it is: looking further to the right, the eye goes to the left.)
    std::array::from_fn(|r| off * (turn[1] * now[r][0] - turn[0] * now[r][1]))
}

/// How far it turned (radians about its own right, up and ahead, as what is seen goes) and went (metres along them).
pub type Way = ([f32; 3], [f32; 3]);
/// The camera's way in a frame while the mouse turns the view, for what the frame's blur lacks of it, or has too much.
#[derive(Clone, Copy, Default)]
pub struct Lack {
    /// As the engine blurs by it; as it was on average; of that what the mouse did (how far it turned, and went by that about whom it follows).
    pub has: Way,
    pub all: Way,
    pub mouse: Way,
    /// How far the hand turned it lately (radians).
    pub hand: f32,
    /// The projection's first two scales.
    pub sees: [f32; 2],
}
static LACK: Mutex<Option<Lack>> = Mutex::new(None);
pub fn lack() -> Option<Lack> {
    *LACK.lock()
}
/// How far behind whom it follows the camera stands (metres, `f32` bits; `crate::mouse::follow` knows).
pub static BEHIND: AtomicU32 = AtomicU32::new(0x4080_0000);
/// The mouse has turned the view since the last frame.
pub static BY_MOUSE: AtomicBool = AtomicBool::new(false);

/// The frame's camera is known, the scene's step it came after, and its lens.
pub fn seen(now: &Rows, step: f32, sees: [f32; 2]) {
    /// How long ago the mouse last turned it, and how many frames.
    static SINCE: Mutex<(f32, u32)> = Mutex::new((1.0, 99));
    *STANDS.lock() = *now;
    // (The game's update says so for a frame that this one may still draw behind: with long frames it came one too early or too late, and a frame the hand had turned had the engine's whole smear, among
    // sharp ones. So it holds for two frames, whatever they take.)
    let by_mouse = {
        let mut s = SINCE.lock();
        *s = if BY_MOUSE.swap(false, Relaxed) || crate::mouse::turns() { (0.0, 0) } else { ((s.0 + step).min(1.0), (s.1 + 1).min(99)) };
        s.0 < CONSOLE || s.1 <= 2
    };
    let hand = by_mouse.then(|| crate::mouse::turned((step as f64 * 3000.0).clamp(150.0, 600.0)));
    let (share, has, went) = PATH.lock().on(now, step, hand, f32::from_bits(BEHIND.load(Relaxed)));
    let some = by_mouse && EVEN.load(Relaxed) && has.iter().chain(&went).all(|x| x.is_finite()) && has.iter().chain(&went).any(|x| x.abs() > 1e-5);
    *LACK.lock() = some.then(|| {
        let own = |v: [f32; 3]| -> [f32; 3] { std::array::from_fn(|c| (0..3).map(|r| now[r][c] * v[r]).sum::<f32>()) };
        let way = |v: &[f32; 6]| ([0, 1, 2].map(|k| -v[k]), own([3, 4, 5].map(|k| v[k] / OFF)));
        let about = orbit(now, [went[0], went[1], went[2]], f32::from_bits(BEHIND.load(Relaxed)));
        Lack { has: way(&has), all: way(&went), mouse: (way(&went).0, own(about)), hand: hand.unwrap_or(0.0), sees }
    });
    SHARE.store(if EVEN.load(Relaxed) && share.is_finite() { share } else { 1.0 }.to_bits(), Relaxed);
}

/// Where it stands.
static STANDS: Mutex<Rows> = Mutex::new([[0.0; 4]; 3]);
pub fn place() -> [f32; 3] {
    STANDS.lock().map(|r| r[3])
}
/// A place so far ahead of it, and so far above.
pub fn ahead(far: f32, up: f32) -> [f32; 3] {
    let s = *STANDS.lock();
    std::array::from_fn(|k| s[k][3] + s[k][2] * far + if k == 1 { up } else { 0.0 })
}

/// The share of its blur the newest frame gets.
pub fn share() -> f32 {
    f32::from_bits(SHARE.load(Relaxed))
}

/// `PrepareMotionBlur`: how long the blur is, is the settings' share (their +0x398 and +0x39C: the shortest, the longest) over the scene's step.
fn with_share(context: u64, make: impl FnOnce()) {
    let share = f32::from_bits(SHARE.load(Relaxed));
    // SAFETY: the engine's settings of the frame, of which only this function reads these two; how long the blur is between them (+0x394), and the scene's step.
    unsafe {
        let set: u64 = rd(context + 0x48);
        let kept: [f32; 2] = rd(set + 0x398);
        super::hops::told(rd(rd::<u64>(context + 0x10) + 0xd48), (kept[0] + (kept[1] - kept[0]) * rd::<f32>(set + 0x394)) * 0.5, share.min(1.0));
        if share >= 0.999 {
            return make();
        }
        wr(set + 0x398, kept.map(|x| x * share));
        make();
        wr(set + 0x398, kept);
    }
}
extern "sysv64" fn blur(a: u64, context: u64, lists: u64) {
    if let Some(game) = own::blur() {
        with_share(context, || game(a, context, lists));
    }
}
extern "sysv64" fn blur_too(a: u64, context: u64, lists: u64) {
    if let Some(game) = own::blur_too() {
        with_share(context, || game(a, context, lists));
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
    set_distance(crate::config::settings().camera_distance);
    set_centers(crate::config::settings().auto_center_camera);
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
    STEP.store(if step.is_finite() { step.max(0.0) } else { 0.0 }.to_bits(), Relaxed);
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
    // (`auto_center_camera` off: nothing drags it, it moves along as it stands.)
    if !centers() {
        return 0;
    }
    own::drag().map_or(0, |f| f(step, at, view, camera))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera turned by so much about what is up, so far to the right.
    fn at(turn: f32, right: f32) -> Rows {
        let (s, c) = turn.sin_cos();
        [[c, 0.0, s, right], [0.0, 1.0, 0.0, 0.0], [-s, 0.0, c, 0.0]]
    }

    #[test]
    fn a_mouse_that_reports_less_often_than_there_are_frames_blurs_them_alike() {
        // (125 times a second, at 250 and at 375 frames.)
        for (step, every) in [(0.004, 2), (1.0 / 375.0, 3)] {
            let mut p = Path { last: None, ways: VecDeque::new() };
            let mut turn = 0.0;
            for k in 0..80 {
                turn += if k % every == 0 { 0.007 * every as f32 } else { 0.0 };
                let (share, has, went) = p.on(&at(turn, 0.0), step, Some(0.1), 4.0);
                if k >= 20 {
                    assert!((has[1] - share * p.ways[0].0[1]).abs() < 1e-6);
                    assert!((went[1].abs() / 0.007 - 1.0).abs() < 0.03, "{} in frame {k} of {every}", went[1]);
                }
            }
        }
    }

    #[test]
    fn whom_the_view_turns_about_stands_still() {
        // (Four metres ahead of the eye, wherever that looks.)
        let place = |turn: f32| {
            let mut c = at(turn, 0.0);
            (0..3).for_each(|r| c[r][3] = -4.0 * c[r][2]);
            c
        };
        let mut p = Path { last: None, ways: VecDeque::new() };
        let mut last = Default::default();
        for k in 0..40 {
            last = p.on(&place(k as f32 * 0.01), 0.004, Some(0.1), 4.0);
        }
        let (now, went) = (place(0.39), last.2);
        let o = orbit(&now, [went[0], went[1], went[2]], 4.0);
        for k in 0..3 {
            assert!((o[k] - went[3 + k] / OFF).abs() < 2e-3, "{o:?} {went:?}");
        }
    }

    #[test]
    fn somebody_put_elsewhere_blurs_nothing() {
        let mut p = Path { last: None, ways: VecDeque::new() };
        p.on(&at(0.0, 0.0), 0.004, None, 4.0);
        p.on(&at(0.0, 40.0), 0.004, None, 4.0);
        assert_eq!(p.on(&at(0.0, 40.0), 0.004, None, 4.0).1, [0.0; 6]);
    }

    #[test]
    fn a_flick_of_the_mouse_is_no_cut() {
        // (45 degrees in a frame of 88 ms, four metres and fifteen behind whom it follows; and the same where the hand only turned by a few: a cut in a scene, while somebody plays with the mouse.)
        for (hand, off, known) in [(Some(0.78), 4.0, true), (Some(0.78), 15.0, true), (Some(0.1), 4.0, false), (None, 4.0, false)] {
            let mut p = Path { last: None, ways: VecDeque::new() };
            p.on(&at(0.0, 0.0), 0.088, hand, off);
            let mut then = at(0.78, 0.0);
            (0..3).for_each(|r| then[r][3] = -off * (then[r][2] - if r == 2 { 1.0 } else { 0.0 }));
            assert_eq!(p.on(&then, 0.088, hand, off).2[1].abs() > 0.6, known, "{hand:?} {off}");
        }
    }
}
