//! Mouse look: the camera turn the input layer computes from raw mouse
//! motion (`input::mouse_motion`: WM_INPUT counts, no pointer acceleration,
//! sensitivity and inversion from the bindings in `input.txt`), added to
//! yaw and pitch where the game turns its camera by the stick, outside the
//! stick's dead zone, acceleration and inertia; the game's limits apply.
//!
//! The game has an integrator for that (0x7cf490: yaw +0x4C, pitch +0x58,
//! radians). The camera's runs in its manual modes (0x7bc690), the bow's
//! while Wander aims (0x7071f0); never both in one step.
//!
//! While he aims, the game's camera follows where the bow points: late,
//! smoothed, and only once it is 3 degrees off. Right for a stick, not for a
//! mouse, where the picture has to go with the hand: what the mouse turned
//! the aim by, `follow` turns the view by in the same step, and the game's
//! own rule goes on with what was between the two before.
//!
//! A click in the window captures the mouse (cursor hidden and kept in the
//! window); F1 or leaving the window releases it (`window`).
//! `SOTC_MOUSE_CAMERA=0`: no camera patch (the input layer then moves the
//! right stick). The `mouse <dx> <dy>` control command adds counts as if the
//! mouse had moved, `mouse tell` says what each integrator did with them.

use crate::native::patch::{own, rd, wr};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};

/// The integrator's yaw and pitch (radians), offsets in it.
const YAW: u64 = 0x4C;
const PITCH: u64 = 0x58;
type Step = extern "sysv64" fn(f32, f32, f32, f32, f32, f32, f32, f32, u64, u64, u64, u64);
own! {
    integrator(also): 0x7cf490, fn(f32, f32, f32, f32, f32, f32, f32, f32, u64, u64, u64, u64), integrate;
    goal(also): 0x7a04a0, fn(f32, u64, u64, u64, u64), follow;
}

/// Radians per unit of a turn (micro-radians: 0.04 degrees, one count at
/// sensitivity 1, are 698 units).
const UNIT: f32 = 1e-6;

/// The pad's right stick is deflected for the mouse only (`pad`): the integrators don't see it.
static STAND_IN: AtomicBool = AtomicBool::new(false);
/// What each integrator does goes into the log for a while (steps left).
static TELL: AtomicI32 = AtomicI32::new(0);
pub fn tell(steps: i32) {
    TELL.store(steps, Ordering::Relaxed);
}

/// Motion waits for a camera that takes it: the game's is in its manual mode a step or two after the stand-in's stick moved. What is older than this (ms), and than so many of
/// the camera's steps (which are long where the PC is slow), nobody takes any more: what was made in a cutscene doesn't swing the view when play goes on.
const NEAR: f64 = 130.0;
const STEPS: u64 = 6;
/// A camera without a step for so long (ms) isn't there, and no motion waits longer.
const GONE: f64 = 1000.0;
/// So long (ms, and so many of the camera's steps) after the mouse's last motion the stand-in's stick stays where it was: a hand that turns the view rests between two counts as a
/// thumb on the stick doesn't. (Let go in between, the camera went back to looking at the colossus each time while its focus was held, and shook: 7 changes of mode in one push.)
const HOLD: f64 = 200.0;
const HOLD_STEPS: u64 = 3;

/// The mouse's motion no camera has taken yet.
struct Given {
    all: [i64; 2],
    /// Each piece: when (ms), at which of the camera's steps, whether there was a camera, and how much had been given before it.
    pieces: std::collections::VecDeque<(f64, u64, bool, [i64; 2])>,
    /// The camera's steps so far, and when the last was.
    steps: (u64, f64),
    /// The last motion: which way (as `waits`), when, at which of the camera's steps.
    last: ([i64; 2], f64, u64),
}
static GIVEN: parking_lot::Mutex<Given> = parking_lot::Mutex::new(Given { all: [0; 2], pieces: std::collections::VecDeque::new(), steps: (0, -1e9), last: ([0; 2], -1e9, 0) });

impl Given {
    fn give(&mut self, d: [i32; 2], now: f64) {
        self.pieces.push_back((now, self.steps.0, now - self.steps.1 < GONE, self.all));
        self.all = [0, 1].map(|i| self.all[i] + d[i] as i64);
        self.last = (d.map(|v| v as i64), now, self.steps.0);
    }
    /// Which way the stand-in's stick goes: with what waits, and on for a moment after the last motion.
    fn stick(&mut self, now: f64) -> [i64; 2] {
        let w = self.waits(now);
        let (way, when, step) = self.last;
        let resting = now - when > GONE || (now - when > HOLD && self.steps.0 - step > HOLD_STEPS);
        if w != [0; 2] { w } else if resting { [0; 2] } else { way }
    }
    fn step(&mut self, now: f64) {
        self.steps = (self.steps.0 + 1, now);
    }
    /// What waits (yaw right positive, pitch up positive); what is too old is dropped.
    fn waits(&mut self, now: f64) -> [i64; 2] {
        while self.pieces.front().is_some_and(|p| now - p.0 > NEAR && (!p.2 || self.steps.0 - p.1 > STEPS || now - p.0 > GONE)) {
            self.pieces.pop_front();
        }
        self.pieces.front().map_or([0; 2], |p| [0, 1].map(|i| self.all[i] - p.3[i]))
    }
    fn take(&mut self, now: f64) -> [i64; 2] {
        let t = self.waits(now);
        self.pieces.clear();
        t
    }
}

/// What the mouse turned the bow's aim by (radians) and the view hasn't gone along with yet, and since when.
static OWED: parking_lot::Mutex<([f32; 2], f64)> = parking_lot::Mutex::new(([0.0; 2], 0.0));
/// The camera's own integrator (the bow's is another).
static CAMERA: AtomicU64 = AtomicU64::new(0);

/// `v`, but not beyond `most` nor the other way.
fn within(v: f32, most: f32) -> f32 {
    v.clamp(most.min(0.0), most.max(0.0))
}
/// The turn from `a` to `b`, the short way round.
fn between(a: f32, b: f32) -> f32 {
    let d = (b - a).rem_euclid(std::f32::consts::TAU);
    if d > std::f32::consts::PI { d - std::f32::consts::TAU } else { d }
}

/// In place of what finds the camera's goal each step (yaw and pitch it wants at +0x30 and +0x34 of `state`, smoothed ones at +0x1C and +0x2C, given out at +0x40 and +0x44).
/// It runs before the camera moves: where the mouse turned the aim, the view goes with it first.
extern "sysv64" fn follow(dt: f32, state: u64, cam: u64, main: u64, input: u64) {
    /// The camera's yaw, pitch and distance; where it is, looks to and turns round.
    const HAS: [u64; 6] = [0xCC, 0xD0, 0xD4, 0x9C, 0xBC, 0xAC];
    CAMERA.store(main + 0x3600, Ordering::Relaxed);
    // SAFETY: the game's own camera: how far it stands off.
    let off: f32 = unsafe { rd(cam + 0xD4) };
    if (0.1..100.0).contains(&off) {
        crate::native::camera::BEHIND.store(off.to_bits(), Ordering::Relaxed);
    }
    GIVEN.lock().step(crate::log::elapsed_ms());
    // SAFETY: the game's own camera, handed to its own function; the two others are the game's as well (a direction from angles, a place from pivot, direction and distance).
    unsafe {
        let before = rd::<[f32; 2]>(state + 0x30);
        if let Some(own) = own::goal() {
            own(dt, state, cam, main, input);
        }
        let mode: i32 = rd(main + 0x16A8);
        let want = rd::<[f32; 2]>(state + 0x30);
        let mut owed = OWED.lock();
        let go = [within(between(before[0], want[0]), owed.0[0]), within(want[1] - before[1], owed.0[1])];
        // (1 to 3: the modes that go after the goal. In the others the camera looks at a colossus or is turned by hand.)
        if matches!(mode, 1..=3) && go != [0.0; 2] {
            owed.0 = [0, 1].map(|i| owed.0[i] - go[i]);
            for (i, at) in [[0x1C, 0x40], [0x2C, 0x44]].into_iter().enumerate() {
                at.into_iter().for_each(|a| wr(state + a, want[i]));
            }
            let (yaw, pitch) = (rd::<f32>(cam + HAS[0]) + go[0], rd::<f32>(cam + HAS[1]) + go[1]);
            let yaw = between(0.0, yaw);
            wr(cam + HAS[0], yaw);
            wr(cam + HAS[1], pitch);
            let base = crate::native::patch::base();
            let direction: extern "sysv64" fn(f32, f32, u64) = std::mem::transmute(base + 0x6bdee0);
            let place: extern "sysv64" fn(f32, u64, u64, u64) = std::mem::transmute(base + 0x7a7b10);
            direction(yaw, pitch, cam + HAS[4]);
            place(rd(cam + HAS[2]), cam + HAS[3], cam + HAS[4], cam + HAS[5]);
        }
        if crate::log::elapsed_ms() - owed.1 > GONE {
            owed.0 = [0.0; 2];
        }
        if TELL.load(Ordering::Relaxed) > 0 {
            let now = rd::<[f32; 2]>(cam + HAS[0]);
            let out = rd::<[f32; 2]>(state + 0x40);
            let d = |v: [f32; 2]| format!("{:.3} {:.3}", v[0].to_degrees(), v[1].to_degrees());
            crate::info!("mouse: camera in mode {mode} at {}, wants {}, smoothed {}; went with the mouse by {}, owes {}", d(now), d(want), d(out), d(go), d(owed.0));
        }
    }
}

/// In place of the game's integrator: the mouse's turn added to its yaw and pitch, then its own step, without the stick where that only stands in for the mouse.
extern "sysv64" fn integrate(x: f32, y: f32, a: f32, b: f32, c: f32, d: f32, e: f32, f: f32, who: u64, s: u64, t: u64, u: u64) {
    let turn = GIVEN.lock().take(crate::log::elapsed_ms());
    let (x, y) = if STAND_IN.load(Ordering::Acquire) { (0.0, 0.0) } else { (x, y) };
    // SAFETY: the integrator the game hands to its own function.
    let was = unsafe { [rd::<f32>(who + YAW), rd::<f32>(who + PITCH)] };
    unsafe {
        // (The game keeps its yaws within half a turn either way, and its camera tips over where one isn't: run 20261225-000521, the view at 188 degrees as he raised the sword.)
        if turn[0] != 0 {
            wr(who + YAW, between(0.0, was[0] + turn[0] as f32 * UNIT));
        }
        if turn[1] != 0 {
            wr(who + PITCH, was[1] + turn[1] as f32 * UNIT);
        }
    }
    if let Some(own) = own::integrator() {
        (own as Step)(x, y, a, b, c, d, e, f, who, s, t, u);
    }
    if turn != [0; 2] {
        took(turn.map(|v| v as f32 * UNIT).iter().map(|v| v * v).sum::<f32>().sqrt());
        crate::native::camera::BY_MOUSE.store(true, Ordering::Relaxed);
    }
    if turn != [0; 2] && who != CAMERA.load(Ordering::Relaxed) {
        // SAFETY: as above.
        let is = unsafe { [rd::<f32>(who + YAW), rd::<f32>(who + PITCH)] };
        let mut owed = OWED.lock();
        // (Up to the bow's limits.)
        for (i, went) in [between(was[0], is[0]), is[1] - was[1]].into_iter().enumerate() {
            owed.0[i] += within(went, turn[i] as f32 * UNIT);
        }
        owed.1 = crate::log::elapsed_ms();
    }
    if TELL.load(Ordering::Relaxed) > 0 {
        TELL.fetch_sub(1, Ordering::Relaxed);
        // SAFETY: as above, and the camera's direction as the game keeps it.
        let (yaw, pitch, look) = unsafe { (rd::<f32>(who + YAW), rd::<f32>(who + PITCH), rd::<[f32; 3]>(crate::native::patch::base() + 0x325E1D4)) };
        crate::info!(
            "mouse: integrator {who:#x} turned by {:.3} {:.3} degrees, stick {x:.2} {y:.2}: now {:.3} {:.3}; the view looks {:.3} degrees round",
            (turn[0] as f32 * UNIT).to_degrees(),
            (turn[1] as f32 * UNIT).to_degrees(),
            yaw.to_degrees(),
            pitch.to_degrees(),
            look[0].atan2(look[2]).to_degrees()
        );
    }
}

/// The title turns its camera by the stick only in its manual camera modes,
/// which it enters while the right stick is deflected: while the mouse turns
/// the view, and a moment longer (and the stick is centred), the pad reports
/// the right stick half deflected in the turn's direction, and the camera
/// patch drops that stand-in deflection from the yaw/pitch integration
/// (`STAND_IN`).
pub fn pad(rx: &mut u8, ry: &mut u8) {
    let [dx, dy] = GIVEN.lock().stick(crate::log::elapsed_ms());
    let centred = |v: u8| v.abs_diff(0x80) < 0x20;
    if (dx == 0 && dy == 0) || !centred(*rx) || !centred(*ry) || !crate::title_patches::mouse_camera_installed() {
        STAND_IN.store(false, Ordering::Release);
        return;
    }
    let deflect = |d: i64| match d.signum() {
        1 => 0xC0,
        -1 => 0x40,
        _ => 0x80,
    };
    // (Mostly vertical motion still deflects the stick sideways a little:
    // either axis alone would do, both keep the direction.)
    // (The game turns the sticks round in a mirrored world, after this.)
    *rx = deflect(if mirrored() { -dx } else { dx });
    *ry = deflect(dy);
    STAND_IN.store(true, Ordering::Release);
}

/// Whether the camera patch is wanted (`SOTC_MOUSE_CAMERA`, default on).
pub fn camera_patch_enabled() -> bool {
    std::env::var("SOTC_MOUSE_CAMERA").map(|v| v.trim() != "0").unwrap_or(true)
}

/// Whether the world is shown mirrored (New Game+'s Mirrored World). The game turns the finished picture round and both sticks with it (0xa2c076), as it reads the pad; the mouse, which
/// goes past the pad, has to be turned here.
pub fn mirrored() -> bool {
    const MIRROR_WORLD: u64 = 0x2DFD1D0;
    let b = crate::title_patches::eboot();
    // SAFETY: the game's own setting: its value lies where +0x60 of it leads (0 until the game has made it).
    b != 0 && unsafe {
        let p = rd::<u64>(b + MIRROR_WORLD + 0x60);
        p > 0x10000 && rd::<u8>(p) != 0
    }
}

/// The hand moves just now, and a camera went with it. (In a scene the player's camera goes on behind the scene's own, and takes nothing.)
pub fn turns() -> bool {
    let now = crate::log::elapsed_ms();
    let last = GIVEN.lock().last.1;
    now - last < 80.0 && turned(300.0) > 0.0
}

/// What a camera took of the mouse lately: when (ms), and how far it turned (radians).
static TOOK: parking_lot::Mutex<std::collections::VecDeque<(f64, f32)>> = parking_lot::Mutex::new(std::collections::VecDeque::new());
pub fn took(by: f32) {
    let (now, mut t) = (crate::log::elapsed_ms(), TOOK.lock());
    while t.front().is_some_and(|p| now - p.0 > GONE) {
        t.pop_front();
    }
    t.push_back((now, by));
}
/// How far the mouse turned the view in the last so many milliseconds (radians, there and back both counted).
pub fn turned(ms: f64) -> f32 {
    let now = crate::log::elapsed_ms();
    TOOK.lock().iter().filter(|p| now - p.0 < ms).map(|p| p.1).sum()
}

/// Adds a turn (radians; yaw right positive, pitch up positive, as the picture is seen) for the
/// cameras' next steps.
pub fn add_turn(yaw: f32, pitch: f32) {
    let yaw = if mirrored() { -yaw } else { yaw };
    let d = [yaw, pitch].map(|v| (v / UNIT).round() as i32);
    if d != [0; 2] {
        GIVEN.lock().give(d, crate::log::elapsed_ms());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new() -> Given {
        Given { all: [0; 2], pieces: Default::default(), steps: (0, -1e9), last: ([0; 2], -1e9, 0) }
    }

    #[test]
    fn all_of_the_motion_is_taken_once() {
        // The camera steps every ten milliseconds; from 100 on the bow turns in its place.
        let mut g = new();
        let mut sum = [0i64; 2];
        for i in 0..40 {
            let now = i as f64 * 10.0;
            g.step(now);
            g.give([30, -7], now + 7.0);
            let t = g.take(now + 9.0);
            sum = [0, 1].map(|k| sum[k] + t[k]);
        }
        assert_eq!(sum, [30 * 40, -7 * 40]);
        assert_eq!(g.take(500.0), [0; 2]);
    }

    #[test]
    fn it_waits_for_a_slow_camera() {
        // Steps of half a second (a PC with too much to do): the manual mode comes one step after the motion.
        let mut g = new();
        g.step(0.0);
        g.give([200, 5], 40.0);
        assert_eq!(g.waits(300.0), [200, 5]);
        g.step(560.0);
        assert_eq!(g.take(561.0), [200, 5]);
    }

    #[test]
    fn what_nobody_took_is_forgotten() {
        // A cutscene with the camera going on in a mode that takes none: ten seconds of motion, only the last moment counts.
        let mut g = new();
        for i in 0..1000 {
            let now = i as f64 * 10.0;
            g.step(now);
            g.give([10, 0], now);
        }
        assert_eq!(g.take(9_995.0), [130, 0]);
        // One without the game's camera.
        for i in 0..1000 {
            g.give([10, 0], 20_000.0 + i as f64 * 10.0);
        }
        assert_eq!(g.take(29_995.0), [130, 0]);
        // The pause menu: the camera stands still, the pointer moves about.
        g.step(29_999.0);
        for i in 0..300 {
            g.give([10, 0], 30_000.0 + i as f64 * 10.0);
        }
        g.step(32_995.0);
        assert_eq!(g.take(32_995.0), [130, 0]);
        // And once it has come to rest, nothing waits: the stand-in's stick is let go.
        g.give([10, 0], 40_000.0);
        assert_eq!(g.waits(40_500.0), [0; 2]);
    }

    #[test]
    fn the_stand_in_holds_between_two_counts() {
        // A slow hand: a count every 90 ms, taken at once.
        let mut g = new();
        for i in 0..100 {
            let now = i as f64 * 10.0;
            g.step(now);
            if i % 9 == 0 {
                g.give([5, -1], now);
            }
            assert_eq!(g.stick(now), [5, -1]);
            g.take(now + 1.0);
        }
        // And it is let go once the hand rests.
        for i in 100..140 {
            g.step(i as f64 * 10.0);
        }
        assert_eq!(g.stick(1_400.0), [0; 2]);
    }

    #[test]
    fn a_turn_goes_the_short_way() {
        assert!((between(3.1, -3.1) - 0.0832).abs() < 1e-3);
        assert!((between(-3.1, 3.1) + 0.0832).abs() < 1e-3);
        assert_eq!(within(0.5, 0.2), 0.2);
        assert_eq!(within(-0.5, 0.2), 0.0);
        assert_eq!(within(-0.5, -0.2), -0.2);
    }
}
