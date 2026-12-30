//! Pictures between the engine's own frames (docs/native/PLAN.md, "Above 60 frames"; ENGINE.md, "Pictures between two frames").
//!
//! The card is done with a frame long before the engine has made the next one. In that time what depends on where the camera stands is
//! drawn again (`gnm::tape::Again`: the frame's own recordings, over data told anew), for moments on the way to the next frame. Where the
//! camera goes on to is known by then: the render job works that out first thing (`look`), so a picture's camera lies exactly between two
//! real ones, nothing about it is guessed, and no frame of the engine's comes later for it.
//!
//! What goes on with the game's time isn't done again: culling, the particles' simulation, probes, exposure. (The sun's and the lamps' shadow
//! maps are drawn again, with what moves in them.)
//!
//! What moves by itself goes on as it went from the frame before to this one: things by the record each frame brings to the card with both
//! of their places (`view::onward`), bodies skinned on the card and cloth by both sets of corners the engine keeps (`programs/onward.comp`);
//! fur is grown again from the moved skin, plants sway by the moved time; particles by the way each just went (`particles`); the water's waves lie between
//! this frame's and the next one's, which are known by then (`waves`).
//!
//! **A picture follows the frame before it**: what that frame says of where the camera, things and corners were before is, for a picture
//! behind it, where they are in it, and the images that carry the past from frame to frame (the smoothed picture, the occlusion, the fog's
//! volume, the focus) hold its results. Of most there are two that take turns: this frame's is copied over the other, which the next frame
//! writes over anyway, and back after the last picture.
//!
//! (After another port, `render::between`, the same studio's engine; and another port's before it: docs/PROVENANCE.md.)

use super::particles;
use super::patch::{own, rd};
use super::showing;
use super::view::{self, Rows};
use super::core;
use gnm::gpu::{Access, Buffer, Commands, Image, Pipeline, Region, Submission};
use gnm::tape::{Again, Begun, Frame, KEEP, Kept, Step, Tape, What};
use gnm::textures::Texture;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

/// How many pictures between two frames: 0 none, up to `MOST` that many, `AUTO` as many as there is room for.
static MODE: AtomicU32 = AtomicU32::new(0);
pub const MOST: u32 = 3;
pub const AUTO: u32 = 9;
/// Further than this from one frame to the next (metres, degrees), the camera was put somewhere else: nothing lies between. (Metres: at least; with long frames as
/// far as `FAST.0` metres a second lead.)
const FAR: (f32, f32) = (1.5, 20.0);
/// Metres a second beyond which the camera, a body's corner, a thing was put somewhere else: the flying colossi's wings go faster than 15, arrows than 60. (Until
/// 2026-12-24 a body's limit was 75 cm a frame, whatever the rate: at 20 frames a second the thirteenth colossus's wings stood still in every picture between.)
const FAST: (f32, f32, f32) = (45.0, 90.0, 150.0);
/// How fast a thing or a body went, in metres a second, not counting where it was put somewhere else instead of going there; and in how many frames running it was
/// put. Somebody is set in his place for a scene, say (2026-12-24: the pictures between carried him on by as much again, into the air). The engine does that in two
/// steps: in one frame his bones are somewhere else in his model, in the next the model is there and the bones are back; so the speed stays what it was before.
/// What lives, falls or flies gains a few metres a second from one frame to the next. An arrow let go gains more: it stays on the string for two frames' pictures,
/// then that is its speed.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Pace {
    speed: f32,
    put: u32,
}
impl Pace {
    /// After a frame in which it went this fast.
    fn then(self, speed: f32) -> Pace {
        if self.put < 2 && !(speed <= 12.0 + 1.5 * self.speed) { Pace { speed: self.speed, put: self.put + 1 } } else { Pace { speed, put: 0 } }
    }
}

pub fn set(n: u32) {
    let n = if n == AUTO { n } else { n.min(MOST) };
    if MODE.swap(n, Relaxed) != n {
        gnm::tape::WATCHED.get_or_init(|| &PARTICLES);
        KEEP.store(n > 0, Release);
        particles::set(n > 0);
        crate::info!("native: between: {} pictures between two frames from now on", if n == AUTO { "as many as there is room for".into() } else { n.to_string() });
        // (The window needs more images, or fewer.)
        crate::window::resized("more or fewer pictures in between");
    }
}
pub fn on() -> bool {
    MODE.load(Relaxed) > 0
}
/// Images the window needs beyond the usual.
pub fn images() -> u32 {
    match MODE.load(Relaxed) {
        0 => 0,
        n => n.min(MOST) + 1,
    }
}

/// Pictures shown from one of the engine's frames to the next, that one among them: the pace of the engine's frames is theirs, so that the
/// pictures between have moments of their own (`frame::pace`). 1: none.
static SHARE: AtomicU32 = AtomicU32::new(1);
pub fn share() -> u32 {
    if on() { SHARE.load(Relaxed) } else { 1 }
}

/// Maps of the water's waves the pictures between go by.
static MAPS: AtomicU32 = AtomicU32::new(0);
/// Frames looked at; pictures made; frames without any, by why (nothing known of them, the camera put elsewhere, no image of the window's to
/// spare, trouble); microseconds to make a frame's; things and bodies moved on, bodies that stay.
static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
/// Things and bodies put somewhere else (`put`), which stay in that frame's pictures.
static HELD: AtomicU64 = AtomicU64::new(0);
/// (`native between tell`) Cloth and things of so many frames more into the log.
static TELL: AtomicU32 = AtomicU32::new(0);
/// (`native between jumps`) Every body of a frame in which one was put somewhere else.
pub static JUMPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn tell() {
    TELL.store(5, Relaxed);
}
/// In words, for the log's line of figures; counted anew after.
pub fn status() -> Option<String> {
    let c = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    (c[0] > 0).then(|| {
        let made = (c[0] - c[2] - c[3] - c[4] - c[5]).max(1);
        format!(
            "between: {} pictures behind {} frames ({} without: not known {}, a cut {}, no image of the window's {}, trouble {}), {} us to make a frame's; {} things and {} bodies moved on in each, {} bodies stay, {} put somewhere else in all{}; the card takes {:.1} ms for a frame, {:.1} for a picture between; {}",
            c[1], c[0], c[2] + c[3] + c[4] + c[5], c[2], c[3], c[4], c[5], c[6] / made, c[7] / made, c[8] / made, c[9] / made, HELD.swap(0, Relaxed), format!("{}{}", particles::status(), match MAPS.load(Relaxed) { 0 => String::new(), n => format!("; {n} maps of waves") }), showing::work().0, showing::work().1, showing::status()
        )
    })
}

// --- What comes again ---------------------------------------------------------------------------------------------------------

/// Compute programs whose work comes again, by the hash of their code; read off a frame's steps (run 20261223-122944), named as the game's
/// own files name them. Not among them: what is simulated or culled, the exposure, the depth pyramid of the culling (`depthmips` 3fd1caeb).
const PROGRAMS: &[u64] = &[
    // sunshadowresolve: the shadow maps looked up for every point
    0xdb2f277ff052fddc, 0x06f56138dd432807,
    // depthsharedprep, depthmips, pertiledepthrange: the depth's smaller versions
    0xe0f1e1a8488c2e99, 0x05923b4a2304f7ba, 0xb641f955aef5ed29, 0x4938e59b0c75b6b9, 0x2632fc11797e5ef1, 0x1fe472ee4b7f0843, 0x1b545db65e4b75a0, 0x71f1e459524fae72,
    // hbao, ssao, ambientshadows: the ambient occlusion
    0xefbabb8af9e712ca, 0x77410abfaf3ef283, 0x862e7701976fe602, 0x898d704b792dd24c, 0x61d694162f3bf48d, 0x6e6eb1dcbf5d6b28, 0xd546271386319919,
    // cluster: which lights reach which part of the view
    CLUSTERS,
    // fogscatterclear, fogmediacull, fogmedia, fogscatter, fograymarch: the fog in front of the camera
    0x69411544c4444cbf, 0xc3d475a5b343a15e, 0xda46e7307291604c, 0x21f33adbe3c4833d, 0xe087507ff4d8fba0, 0xd95ce03d0ea26913, 0xff6c4ac25204e28e, 0x1db4c850a6f5cc97, 0x3aaadbd8889f9e87,
    // iblfullscreen: reflections
    0xa7a60c56f3db147b, 0xf92e80265c1b75d6,
    // motionblursetup, motionblurtilemax
    0xeb69118c16b99177, 0x434c68bbce55b0ae, 0x7f218c6606f730c6, 0xa432c91cc3c26c1e, 0x0677190cec678509,
    // temporalaa (or an upscaler in its place), bloom, depthoffield
    super::taa::PROGRAM, 0x38acaea5e354b67e, 0xd4c03a4b7f63e6a4, 0xa8b9567f54120188, 0xac6edd5da1d51921, 0x2fabd4578345ebd8, 0x4c77611cc40eef55, 0xa4b7b861484e1804, 0xf18687f32565e612, 0xdfb663d4dcb4c4c1, 0x6764a60fb5975ebc,
    BROUGHT_DOWN,
    // furcull, furhelpers, furplacement: strands grown from the skin where it is now
    0xdc2ab50c58498aec, 0xc7d68c532ac94e17, 0x704f8c89457f6011, 0x7d49f87c73a1949a, 0xc3f04b0d107de894, 0x25b2dcc62fa0b891, 0x3ca573cc5e972bf7, 0xa021999056358a5d, 0xa88a90d78dbc369c, 0xaf1c214255bf38ec, 0xe8d462720b0fb950,
    UPDATE,
];
/// Steps that count in a buffer and write as far as they have counted: which lights are where, and the fur's culling (two editions). The
/// engine sets those counters back once a frame, and so must a picture. Which buffer that is stands in the step's own table: named by which
/// of its registers, how far into it.
const COUNTING: [(u64, u64, u64); 3] = [(CLUSTERS, 8, 0xA0), (0xdc2ab50c58498aec, 0x10, 0x100), (0xc7d68c532ac94e17, 0x10, 0x100)];
const CLUSTERS: u64 = 0x16891a4b84d3127b;
/// Where such a step counts.
fn counter(s: &Step) -> Option<u64> {
    let (_, r, at) = *COUNTING.iter().find(|c| c.0 == code(s))?;
    let table = words(address(&s.words) + r, 2);
    let v = words(address(table.get(..2)?) + at, 2);
    Some(address(v.get(..2)?))
}
/// `utility/cs_downsampletexture`: the picture brought down for what looks through water, and the water's own pictures, which are squares.
const BROUGHT_DOWN: u64 = 0xcd2d1f827ad7edf1;
/// The engine's "update buffer": of its many uses the views' blocks come again (0xB00 bytes: eleven groups), and what sets counters back.
const UPDATE: u64 = 0xb09ba8b57722fd75;

/// Targets of passes that come again, as their names begin.
const TARGETS: &[&str] = &[
    "kRTT_MainDepth", "kRTT_Albedo_AmbientOcclusion", "kRTT_LightingDiffuse", "kRTT_MainColor", "kRTT_ParticleColor_HalfRes", "kRTT_FogParticle", "kRTT_DOF", "kRTT_PostColorHalfRes_", "kRTT_PostProcessFinal", "DisplayBuffer",
    "a view of kRTT_FogParticle",
    // The sun's shadow maps and the lamps': what moves goes on in them too (at a gallop the horse's shadow would lag by up to 7 cm, 26 points
    // of 1440, in every second picture).
    "kRTT_CascadedShadow", "a view of kRTT_CascadedShadow", "kRTT_SpotShadow", "a view of kRTT_SpotShadow",
    // The mist's own particles, in the fog in front of the camera.
    "kRTT_FogMediaParticle", "a view of kRTT_FogMediaParticle",
    // Where the picture is bent at the end (under water), the final effects go into the smoothing's past first (`Carried::taken`).
    "kRTT_TemporalAA_Color_Out",
];

fn of_the_picture(name: &str) -> bool {
    TARGETS.iter().any(|t| name.starts_with(t))
}

/// Which of a frame's work depends on where the camera stands.
struct Which;
static WHICH: Which = Which;

impl Again for Which {
    fn pass(&self, b: &Begun) -> bool {
        b.keep.iter().any(|t| of_the_picture(&t.name))
    }
    fn texture(&self, t: &Texture) -> bool {
        of_the_picture(&t.name)
    }
    fn program(&self, code: u64) -> bool {
        PROGRAMS.contains(&code)
    }
    fn step(&self, steps: &[Step], k: usize) -> bool {
        let s = &steps[k];
        match (s.program.map(|p| p.code), s.what) {
            (Some(UPDATE), What::Groups(g)) if g[0] == 11 => s.words[2] == view::WORDS as u32,
            // (Counters set back for a step behind it that names them.)
            (Some(UPDATE), What::Groups([1, 1, 1])) => s.words[6] <= 4 && steps[k + 1..].iter().any(|n| counter(n) == Some(address(&s.words[4..]))),
            (Some(UPDATE), _) => false,
            (Some(BROUGHT_DOWN), What::Groups(g)) => g[0] != g[1],
            _ => true,
        }
    }
    // (An upscaler in the smoothing's place.)
    fn anew(&self, code: u64) -> bool {
        code == super::taa::PROGRAM || super::rays::RESOLVES.contains(&code) || super::rays::AMBIENT.contains(&code)
    }
}

/// Whether every step that counts has its counters set back among what comes again; without that no picture is made.
fn counts_well(lists: &[Tape]) -> bool {
    lists.iter().all(|l| {
        l.steps.iter().enumerate().filter(|(_, s)| COUNTING.iter().any(|c| c.0 == code(s))).all(|(k, s)| counter(s).is_some_and(|a| (0..k).any(|j| code(&l.steps[j]) == UPDATE && address(&l.steps[j].words[4..]) == a && WHICH.step(&l.steps, j))))
    })
}

/// A bone, from the pose the model was made in to its place in the model: three rows of four.
fn bone(a: u64) -> Rows {
    let m = floats(&words(a, 12));
    if m.len() == 12 { std::array::from_fn(|r| std::array::from_fn(|c| m[4 * r + c])) } else { [[0.0; 4]; 3] }
}

/// A model that turned by more than this in a frame (radians) may have taken the turn over from its bones: at the end of a turn on the spot, or of Wander's quick one, the engine turns the model
/// at once and the bones back, by 20 to 180 degrees, and nothing is to be seen of that. Carried on, the corners went as far again as they had come back, and the model, which turned too fast to
/// say about what, didn't: Agro lay across the picture between, half as big again. (Found by the release's own tour, 2026-12-27.)
const SWAPS: f64 = 0.2;
/// (`native between swaps`: as if there were none, for comparing.) How many there were.
pub static SWAPPED: (std::sync::atomic::AtomicBool, AtomicU64) = (std::sync::atomic::AtomicBool::new(true), AtomicU64::new(0));

/// Whether a model's own way in a frame (`across`: from places in the model as it was to those in it as it is) is what its bones went the other way: how far those that jumped are from where
/// they were in the world, in metres. At least two of the four have jumped and are nearly there again. (Some are helpers of the engine's that stand still, or run ahead of a turn.)
fn handed_over(across: &Rows, was: &[Rows; 4], now: &[Rows; 4]) -> Option<f32> {
    let on = |p: [f32; 3]| -> [f32; 3] { std::array::from_fn(|r| across[r][0] * p[0] + across[r][1] * p[1] + across[r][2] * p[2] + across[r][3]) };
    // (Two points of each: a metre above the ground of the pose, and that a metre ahead, which a turn about the upright moves.)
    let at = |b: &Rows, ahead: f32| -> [f32; 3] { std::array::from_fn(|r| b[r][1] + ahead * b[r][2] + b[r][3]) };
    let apart = |a: [f32; 3], b: [f32; 3]| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt();
    let l: Vec<f32> = was.iter().zip(now).filter_map(|(a, b)| {
        let (own, left) = [0.0, 1.0].iter().map(|&z| (apart(at(a, z), at(b, z)), apart(on(at(a, z)), at(b, z)))).fold((0.0f32, 0.0f32), |m, x| (m.0.max(x.0), m.1.max(x.1)));
        (own > 0.15 && left < 0.4 * own).then_some(left)
    }).collect();
    (l.len() > 1).then(|| l.into_iter().fold(0.0, f32::max))
}

/// An empty frame, for the frame builder: one whose recordings are kept if pictures are to come behind it.
pub fn begin() -> Frame {
    if KEEP.load(Relaxed) { Frame::keeping(&WHICH) } else { Frame::default() }
}

// --- What is known of a frame before its lists come ----------------------------------------------------------------------------

/// Cloth: where the corners are the processor has just put anew, where they were a frame before, how many.
type Cloth = (u64, u64, u32);
static CLOTHS: Mutex<Vec<Cloth>> = Mutex::new(Vec::new());
/// Bodies skinned on the card have two sets of corners that take turns from frame to frame: each by the other's address.
static PAIRS: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);

/// What the engine says of a frame first thing.
pub struct Known {
    camera: Rows,
    /// The projection's first two scales, across and up.
    sees: [f32; 2],
    /// The game's time, and since the frame before.
    time: f32,
    step: f32,
    /// How long the frame's blur is for how far things went in it: its share (`camera::seen`) over its time.
    blur: f32,
    /// What the mouse did of the camera's way in it.
    lack: Option<super::camera::Lack>,
    cloths: Vec<Cloth>,
}

own! {
    look(also): 0xbbb00, fn(u64, u64, u64), look;
    planes(also): 0x152950, fn(u64, u64, u64), planes;
    skinned(also): 0x192f20, fn(u64), skinned;
    cloth(also): 0x368a70, fn(u64, u64, u64), cloth;
}
/// The render job has made the frame's view (its projection, where it was before, and now the anti-aliasing's shift): the first thing that
/// is known of a frame, before any of its lists. The view: +0x0C the projection, +0x94 to the right, up, back and where it stands (three
/// numbers each, in the world). The scene (the context's +0x10): +0xD68 the time, +0xD50 the step.
extern "sysv64" fn look(a: u64, context: u64, projection: u64) {
    if let Some(f) = own::look() {
        f(a, context, projection);
    }
    {
        // SAFETY: the engine's view and scene, as its own code has just filled them.
        let (v, scene): ([f32; 12], u64) = unsafe { (rd(projection - VIEW_PROJECTION + 0x94), rd(context + 0x10)) };
        let (time, steps): (f64, [f32; 2]) = unsafe { (rd(scene + 0xD68), [rd(scene + 0xD48), rd(scene + 0xD50)]) };
        let camera: Rows = std::array::from_fn(|r| [v[r], v[3 + r], -v[6 + r], v[9 + r]]);
        // SAFETY: as above.
        super::camera::seen(&camera, steps[0], unsafe { [rd(projection), rd(projection + 20)] });
        super::drapes::AT.store(time.to_bits(), Relaxed);
        if super::watching::on() {
            super::frame::seen(super::watching::Newest { camera, time, steps });
        }
    }
    if !on() {
        return;
    }
    // SAFETY: the engine's view and scene, as its own code has just filled them.
    let k = unsafe {
        let v: [f32; 12] = rd(projection - VIEW_PROJECTION + 0x94);
        let scene: u64 = rd(context + 0x10);
        Known {
            camera: std::array::from_fn(|r| [v[r], v[3 + r], -v[6 + r], v[9 + r]]),
            sees: [rd(projection), rd(projection + 20)],
            time: rd::<f64>(scene + 0xD68) as f32,
            step: rd(scene + 0xD50),
            blur: super::camera::share() / rd::<f32>(scene + 0xD48),
            lack: super::camera::lack(),
            cloths: std::mem::take(&mut *CLOTHS.lock()),
        }
    };
    // (The camera of the frame before, and how far it had turned by then.)
    static LAST: Mutex<(Option<Rows>, f32)> = Mutex::new((None, 0.0));
    {
        let mut l = LAST.lock();
        let (far, turned) = l.0.replace(k.camera).map_or((0.0, 0.0), |l| view::apart(&l, &k.camera));
        let before = std::mem::replace(&mut l.1, turned);
        // (After a cut nobody knows yet how the new shot moves: two degrees are a pan of sixty a second. With none, what the picture behind its first frame turns to was missing along the edge.)
        WIDER.store(if elsewhere(far, turned, before, k.step, k.hand()) { 2f32.to_radians() } else { wider(far, turned, k.hand()) }.to_bits(), Relaxed);
    }
    VIEW.store(projection - VIEW_PROJECTION, Relaxed);
    super::frame::known(Box::new(k));
}

impl Known {
    /// How far the hand turned the view lately (degrees), and how far from the eye that is about which it goes (metres).
    fn hand(&self) -> (f32, f32) {
        self.lack.map_or((0.0, 0.0), |l| (l.hand.to_degrees(), f32::from_bits(super::camera::BEHIND.load(Relaxed))))
    }
}
/// How far the eye went because the hand turned the view about whom it follows.
fn round(turned: f32, (hand, about): (f32, f32)) -> f32 {
    if hand > 0.0 { 2.0 * about * (turned.min(1.6 * hand + 5.0).min(180.0) / 2.0).to_radians().sin() } else { 0.0 }
}
/// Whether the camera was put somewhere else from one frame to the next instead of going there: `far` metres off, `turned` by so many degrees, after `before` in the frame before that.
///
/// A flick of the mouse turns as far as a cut where frames are long, 600 degrees a second at 30 a second: but it comes out of a turn, a cut out of nothing (after another port), or the hand
/// did it, which is known. And the eye goes about whom it follows with it: at 700 degrees a second and five metres faster than anything else here. (Until 2026-12-27 that was a cut, and in the fastest part of
/// a flick pictures came at half their rate.)
fn elsewhere(far: f32, turned: f32, before: f32, step: f32, hand: (f32, f32)) -> bool {
    let by_hand = if hand.0 > 0.0 { 1.6 * hand.0 + 5.0 } else { 0.0 };
    far > FAR.0.max(FAST.0 * step) + 1.3 * round(turned, hand) || turned > FAR.1.max(2.5 * before.min(45.0)).max(by_hand)
}

/// The main view of the frame the engine is making (`look`), and how much wider it is to be culled for the pictures between that frame and the
/// next: radians to every side.
static VIEW: AtomicU64 = AtomicU64::new(0);
static WIDER: AtomicU32 = AtomicU32::new(0);
/// Where in a view its projection lies, and the way from the world to it (four times three numbers).
const VIEW_PROJECTION: u64 = 0x0C;
const VIEW_WAY: u64 = 0xC4;

/// The engine leaves out what a frame's own camera doesn't see, before the next one is known. So the camera is taken to go on as it went,
/// somewhat faster; with that much more to every side nothing is missing along the edge it turns to. (Something two metres away goes by
/// at the side as fast as the way says.)
fn wider(far: f32, turned: f32, hand: (f32, f32)) -> f32 {
    // (Pictures between go three quarters of the way at most. What the eye goes about whom it follows is in the turn already.)
    let aside = (far - round(turned, hand)).clamp(0.0, FAR.0);
    ((0.3 + (1.25 * turned).min(6.0 + 0.75 * turned)).to_radians() + (aside / 2.0).atan()).min(0.75)
}
/// A projection that sees `more` radians further to every side.
fn opened(p: &mut [f32; 16], more: f32) {
    for r in 0..2 {
        let half = (1.0 / p[5 * r].max(1e-3)).atan();
        let k = 1.0 / ((half + more).min(1.5).tan() * p[5 * r]);
        (0..4).for_each(|c| p[4 * c + r] *= k);
    }
}
/// The planes a view is culled with, from its way and its projection: the main view's from a wider one.
extern "sysv64" fn planes(list: u64, way: u64, projection: u64) {
    let Some(f) = own::planes() else { return };
    let v = VIEW.load(Relaxed);
    if v == 0 || share() == 1 {
        return f(list, way, projection);
    }
    // SAFETY: the engine's own objects at the entry of its function. (They may be copies of the view's.)
    unsafe {
        let same = |a: u64, b: u64, n: u64| a == b || (0..n).all(|k| rd::<u32>(a + 4 * k) == rd::<u32>(b + 4 * k));
        if !same(way, v + VIEW_WAY, 12) || !same(projection, v + VIEW_PROJECTION, 16) {
            return f(list, way, projection);
        }
        let mut p: [f32; 16] = rd(projection);
        opened(&mut p, f32::from_bits(WIDER.load(Relaxed)));
        f(list, way, p.as_ptr() as u64);
    }
}
/// A skinned model's streams are made: two of corners (+0xE8, +0x110, each beginning with its description).
extern "sysv64" fn skinned(model: u64) {
    if let Some(f) = own::skinned() {
        f(model);
    }
    // SAFETY: the engine's model, as its own code has just filled it.
    let [a, b] = [0xE8, 0x110].map(|at| address(&unsafe { rd::<[u32; 2]>(model + at) }));
    let mut p = PAIRS.lock();
    let p = p.get_or_insert_default();
    // (Those of models long gone go now and then.)
    if p.len() > 1 << 16 {
        p.clear();
    }
    p.insert(a, b);
    p.insert(b, a);
}
/// A model whose corners the processor makes takes this frame's (`0x3deca0`: cloth): +0xF0 fifteen streams, 1 the places, 10 the places
/// before; +0x168 how many corners, +0x16C how many indices.
extern "sysv64" fn cloth(model: u64, b: u64, c: u64) {
    if super::rays::on() {
        // SAFETY: as below.
        super::rays::moves(unsafe { rd::<u64>(model + 0xF8) });
    }
    let telling = super::drapes::ON.load(Relaxed);
    if on() || telling {
        // SAFETY: the engine's model, before its own code hands the streams on.
        let (n, now, before) = unsafe { (rd::<[u32; 2]>(model + 0x168), rd::<u64>(model + 0xF8), rd::<u64>(model + 0x140)) };
        if n[1] != 0 && now != 0 && before != 0 && now != before && n[0] < 1 << 20 {
            if telling {
                super::drapes::went(model, now, before, n[0]);
            }
            let mut l = CLOTHS.lock();
            // (Nobody takes them while nothing is drawn.)
            if on() && l.len() < 1024 {
                l.push((now, before, n[0]));
            }
        }
    }
    if let Some(f) = own::cloth() {
        f(model, b, c);
    }
}

// --- What a picture is told anew ------------------------------------------------------------------------------------------------

/// What a picture finds instead of the frame's own data, for another camera and another time.
struct Told {
    size: (u32, u32),
    /// The frame's camera, and the picture's.
    from: Rows,
    to: Rows,
    /// The picture's time (None: the frame's), and how much longer the blur of what moved is told than the frame's.
    time: Option<f32>,
    blur: f32,
    /// What goes where, in the card's copy of the frame's memory: nobody else needs that once the frame is drawn, and all who read it find
    /// it. (The processor's stays as the game left it, for the next picture.)
    told: Vec<(u64, Vec<u32>)>,
}

/// Steps whose second table holds something of the camera (their first registers point at a table of three pointers: the view's block,
/// theirs, the samplers).
const FOG_ROWS: [u64; 5] = [0x21f33adbe3c4833d, 0xe087507ff4d8fba0, 0xff6c4ac25204e28e, 0x1db4c850a6f5cc97, 0xd95ce03d0ea26913];
/// Makes tiles of what moved: how long its blur is stands first in its table (`motionblursetup`).
const BLUR: u64 = 0x434c68bbce55b0ae;
/// Vertex programs that draw particles (`particle-translucent`): the first pointer of the table their registers name leads to one of the pass's
/// own, which begins with the way from the world to the picture, by columns.
const PARTICLES: [u64; 3] = [0xba5f8c62a1ca29ec, 0x954ec4727c0015b6, 0xadf6618cafd77653];
const FOG_VOLUMES: u64 = 0xda46e7307291604c;
const REFLECTIONS: [u64; 2] = [0xa7a60c56f3db147b, 0xf92e80265c1b75d6];
const AMBIENT_SHADOWS: [u64; 2] = [0x6e6eb1dcbf5d6b28, 0xd546271386319919];

fn words(a: u64, n: usize) -> Vec<u32> {
    (0..n as u64).map_while(|i| core().space.read(a + 4 * i)).collect()
}
fn floats(w: &[u32]) -> Vec<f32> {
    w.iter().map(|x| f32::from_bits(*x)).collect()
}
/// The address a buffer's description, or a pointer, holds.
fn address(w: &[u32]) -> u64 {
    w[0] as u64 | ((w[1] & 0xFFF) as u64) << 32
}

impl Told {
    fn new(size: (u32, u32), from: Rows, to: Rows) -> Told {
        Told { size, from, to, time: None, blur: 1.0, told: vec![] }
    }
    fn tell(&mut self, a: u64, w: &[f32]) {
        if !self.told.iter().any(|t| t.0 == a) {
            self.told.push((a, w.iter().map(|x| x.to_bits()).collect()));
        }
    }

    /// Works out what the frame's steps are to find instead.
    fn gather(&mut self, lists: &[Tape]) {
        for (_, user) in lists.iter().flat_map(|l| &l.watched) {
            let t = words(address(user), 2);
            if t.len() == 2 {
                self.particles(address(&t));
            }
        }
        for s in lists.iter().flat_map(|l| &l.steps) {
            let Some(p) = s.program.map(|p| p.code) else { continue };
            if p == UPDATE {
                if s.words[2] == view::WORDS as u32 {
                    self.view(address(&s.words));
                }
                continue;
            }
            let rows = FOG_ROWS.contains(&p);
            if !(rows || p == BLUR || p == FOG_VOLUMES || REFLECTIONS.contains(&p) || AMBIENT_SHADOWS.contains(&p)) {
                continue;
            }
            let own = words(address(&s.words) + 8, 2);
            if own.len() < 2 {
                continue;
            }
            let own = own[0] as u64 | (own[1] as u64) << 32;
            if rows {
                // Three rows from the world to the view, at its beginning.
                let mut r = floats(&words(own, 12));
                if r.len() == 12 {
                    view::anew(&mut r, &self.from, &self.to);
                    self.tell(own, &r);
                }
            } else if p == BLUR {
                // How long the blur of what moved is, for how far it went since the picture before (across, down).
                let l: Vec<f32> = floats(&words(own, 2)).iter().map(|x| x * self.blur).collect();
                if l.len() == 2 {
                    self.tell(own, &l);
                }
            } else if p == FOG_VOLUMES {
                // 160 bytes each: from its own space to the view first. How many stands at +0xB0; the buffer's description only says how many
                // there could be, and what lies behind the last one is something else. (Taken for volumes, the fog's own tables were turned
                // along with them, and the card was led astray: 2026-12-23.)
                let (v, n) = (words(own + 0xF0, 4), words(own + 0xB0, 1));
                if v.len() == 4 && n.len() == 1 {
                    self.each(address(&v), 0, 160, n[0].min(v[2]) as usize, |b, p| view::into_view(&mut b[..12], &p.from, &p.to));
                }
            } else if REFLECTIONS.contains(&p) {
                // How many; from +0x20 on 224 bytes each: from the view into its own space at +0x50.
                let n = words(own, 1).first().copied().unwrap_or(0) as usize;
                self.each(own + 0x20, 0x50, 224, n.min(64), |b, p| view::from_view(&mut b[..12], &p.from, &p.to));
            } else {
                // How many; from +0x50 on 112 bytes each: twice from the view into its own space.
                let n = words(own, 1).first().copied().unwrap_or(0) as usize;
                self.each(own + 0x50, 0, 112, n.min(128), |b, p| view::from_view(&mut b[..24], &p.from, &p.to));
            }
        }
    }
    /// A particles' pass's way from the world to the picture, if that is the camera's: a point's place across, up and down and its distance are
    /// told by planes through where the camera stands.
    fn particles(&mut self, a: u64) {
        let m = floats(&words(a, 16));
        if m.len() < 16 {
            return;
        }
        let mut r: [f32; 16] = std::array::from_fn(|i| m[i % 4 * 4 + i / 4]);
        let stands = |r: &[f32]| {
            let at: f32 = (0..3).map(|c| r[c] * self.from[c][3]).sum::<f32>() + r[3];
            at.abs() < 1e-3 * (1.0 + (0..3).map(|c| (r[c] * self.from[c][3]).abs()).sum::<f32>())
        };
        if [0, 1, 3].iter().all(|k| stands(&r[4 * k..4 * k + 4])) {
            view::anew(&mut r, &self.from, &self.to);
            let m: [f32; 16] = std::array::from_fn(|i| r[i % 4 * 4 + i / 4]);
            self.tell(a, &m);
        }
    }
    /// Records of so many bytes: what begins `at` bytes into each, up to its end, made anew.
    fn each(&mut self, first: u64, at: u64, bytes: u64, n: usize, f: impl Fn(&mut [f32], &Told)) {
        for k in 0..n as u64 {
            let a = first + k * bytes + at;
            let mut b = floats(&words(a, ((bytes - at) / 4) as usize));
            if b.len() < 24 || b[..12].iter().any(|x| !x.is_finite() || x.abs() > 1e7) {
                continue;
            }
            let n = if bytes == 112 { 24 } else { 12 };
            f(&mut b, self);
            self.tell(a, &b[..n]);
        }
    }
    /// The view's block at an address, if it is the camera's, and the lights it names.
    fn view(&mut self, a: u64) {
        let w = words(a, view::WORDS);
        let mut b = floats(&w);
        if view::camera(&b, self.size).is_none() {
            return;
        }
        view::turn(&mut b, &self.to, &self.from);
        if let Some(now) = self.time {
            let before = view::time(&b);
            view::at_time(&mut b, now, before);
        }
        // (Whole numbers among them, descriptions: put back by their bits.)
        self.tell(a, &b);
        let lights = address(&w[view::LIGHTS / 4..]);
        for kind in 0..6 {
            let at = view::LIGHTS_FROM / 4 + 2 * kind;
            for k in w[at] as u64..(w[at + 1] as u64).min(256) {
                let l = lights + k * view::LIGHT;
                let mut b = floats(&words(l, (view::LIGHT / 4) as usize));
                if b.len() < (view::LIGHT / 4) as usize {
                    break;
                }
                for (first, n) in view::light(&mut b, kind, &self.from, &self.to) {
                    self.tell(l + 4 * first as u64, &b[first..first + n]);
                }
            }
        }
    }

    /// Written over the frame's.
    fn write(&self, c: &mut Commands) {
        for (a, w) in &self.told {
            if let Some((b, at)) = core().space.find(*a) {
                c.write_buffer(b, at, w);
            }
        }
    }
}

/// The camera of a frame, from its lists: the first view's block copied that is a camera's.
fn camera(lists: &[Tape], size: (u32, u32)) -> Option<Rows> {
    let mut blocks = lists.iter().flat_map(|l| &l.steps).filter(|s| s.program.is_some_and(|p| p.code == UPDATE) && s.words[2] == view::WORDS as u32);
    blocks.find_map(|s| view::camera(&floats(&words(address(&s.words), view::WORDS)), size))
}


// --- What moves by itself --------------------------------------------------------------------------------------------------------

/// The water's other programs than the one that moves its waves on (`cs_update` 23426e5b): one of them moves an area along with Wander.
const RELOCATES: [u64; 3] = [0xca1e183b85c24dd2, 0xdd898cd0a9647cce, 0xac32e252cf2df07d];

/// The engine's step that skins a body (`cs_skinning`): the table its last registers point at names what it writes at +0x20.
const SKINS: u64 = 0x4333aa8ac0be2cbd;

/// A thing that moved: its record on the card (where it is and where it was, three rows each), and whether it goes on: what the record has
/// as before is where the frame before had it.
struct Thing {
    record: u64,
    old: Vec<f32>,
    goes_on: bool,
}
impl Thing {
    /// The record for a picture a part `f` of its last way further: there, and where this frame has it.
    fn on(&self, f: f32, near: [f32; 3], most: f32) -> Vec<u32> {
        let place = |v: &[f32]| -> Rows { std::array::from_fn(|r| std::array::from_fn(|c| v[4 * r + c])) };
        let now = &self.old[..12];
        let there = self.goes_on.then(|| view::onward(&place(now), &place(&self.old[12..]), f, near, most)).flatten();
        let mut v = there.map_or_else(|| now.to_vec(), |m| m.as_flattened().to_vec());
        v.extend_from_slice(now);
        v.iter().map(|x| x.to_bits()).collect()
    }
}
/// A body: where its corners are and were (the card's addresses), where those are kept meanwhile (a place in our memory), how many
/// numbers; whether it goes on (it was put anew in the frame before too).
struct Body {
    now: u64,
    before: u64,
    aside: u64,
    count: u32,
    goes_on: bool,
    way: Way,
}

/// How a body's corners go on.
#[derive(Clone, Copy)]
enum Way {
    /// Each straight on from where it was.
    Straight,
    /// It turns as a whole within its model: where one of its bones is and was. What turns with that goes round with it, not straight on: a man who turns by fifteen degrees in a frame would be a
    /// twenty-fifth broader in a picture two thirds on, at thirty frames a second an eighth, and his cape sank into his back.
    Round(Rows, Rows),
}
/// The bone that says how a body turns as a whole: of the first four the one with the third smallest turn, if that is large enough to be seen and small enough to be one (radians). (Two of
/// Wander's are helpers of the engine's that stand still.)
fn round_with(was: &[Rows; 4], now: &[Rows; 4]) -> Option<Way> {
    let mut l: Vec<(f64, usize)> = (0..4).filter_map(|k| Some((view::turned(&now[k], &was[k]).unwrap_or(0.0), k))).collect();
    l.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (turn, k) = l[2];
    (0.05..0.8).contains(&turn).then(|| Way::Round(now[k], was[k]))
}

/// Where a body was in a frame, by four of its bones or corners, and how fast it went as a whole: as the slowest of them.
struct Was {
    at: [[f32; 3]; 4],
    pace: Pace,
    /// Those bones.
    bones: Option<[Rows; 4]>,
}

/// What of a frame moves.
#[derive(Default)]
struct Moved {
    things: Vec<Thing>,
    bodies: Vec<Body>,
    /// Sprites whose programs noted how far they went.
    particles: Option<particles::Moved>,
    /// Records of small models.
    models: Vec<(u64, u32)>,
    /// Corners skinned into a set nobody knows the other of, and how many.
    alone: Vec<(u64, u32)>,
    /// An area of water with waves of its own was moved on at the frame's end (`WaterRelocate`): its maps lie elsewhere than the frame's.
    relocated: bool,
}

// --- The frame builder's side ----------------------------------------------------------------------------------------------------

/// A frame that waits for the next one's camera: its lists, what of it comes again, its picture (and that one's number in the table of
/// images), what is known of it, how many pictures, the submission that drew it.
struct Plan {
    lists: Vec<Tape>,
    kept: Vec<Kept>,
    picture: Arc<Image>,
    entry: u32,
    known: Box<Known>,
    moved: Moved,
    n: usize,
    of: u64,
    /// Which of the engine's frames it is (`latency::begun`).
    number: u64,
}

/// An image the next frame looks back to, and where it is meanwhile: the one that takes turns with it, or one of ours.
struct Carried {
    image: Arc<Image>,
    past: Result<Arc<Image>, String>,
    /// The one that takes turns with it is drawn over later in the frame, and so in every picture: each needs the past in it again.
    taken: Option<Arc<Image>>,
}

#[derive(Default)]
pub struct Between {
    /// What is known of the frame being told.
    now: Option<Box<Known>>,
    plan: Option<Plan>,
    /// In the frame before: where each moving thing's record had it and how fast it went, and the bodies by where their corners were put then.
    things: HashMap<u64, (Vec<f32>, Pace)>,
    corners: HashMap<u64, Was>,
    /// Textures by their numbers, once looked for.
    seen: HashMap<u32, Arc<Texture>>,
    aside: HashMap<String, Image>,
    kept_corners: Option<Buffer>,
    onward: Option<Pipeline>,
    waves: super::waves::Waves,
    room: super::room::Room,
    leaves: super::room::Leaves,
    /// How far the camera turned from the frame before to the last one (degrees).
    turned: f32,
}

/// Steps that leave something the next frame reads: which of their images they write it into, and which has the frame before's.
const HANDS_ON: [(u64, u32, u32); 4] = [
    // temporalaa, ssao's second blur, fogscatter; the focus (one image)
    (super::taa::PROGRAM, 10, 6),
    (0x61d694162f3bf48d, 6, 4),
    (0xff6c4ac25204e28e, 2, 4),
    (0xf18687f32565e612, 8, 7),
];

fn code(s: &Step) -> u64 {
    s.program.map_or(0, |p| p.code)
}
/// All that came before is seen by all that comes after.
fn wall(c: &mut Commands) {
    c.buffers(Access::All, Access::All);
    c.barriers();
}

impl Between {
    /// The next frame's camera is known: the pictures up to there. The last submission of the frame they follow, if one waited.
    pub fn known(&mut self, k: Box<Known>) -> Option<u64> {
        let r = self.plan.take().map(|p| {
            let t = std::time::Instant::now();
            let n = self.make(&p, &k).unwrap_or_else(|e| {
                static SAID: AtomicU32 = AtomicU32::new(0);
                if SAID.fetch_add(1, Relaxed) < 8 {
                    crate::warn!("native: between: no pictures: {e}");
                }
                COUNTS[5].fetch_add(1, Relaxed);
                0
            });
            COUNTS[6].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
            let of = p.of;
            core().give_back(p.lists);
            of.max(n)
        });
        self.now = Some(k);
        r
    }
    /// Work in front of a frame's own, for the pictures behind it.
    pub fn before(&mut self) -> Option<Submission> {
        if !on() || !KEEP.load(Relaxed) {
            return None;
        }
        let s = self.waves.keep();
        MAPS.store(self.waves.count() as u32, Relaxed);
        s
    }
    /// The next frame is there, and nobody said where its camera is: no pictures.
    pub fn too_late(&mut self) -> Option<u64> {
        self.plan.take().map(|p| {
            COUNTS[2].fetch_add(1, Relaxed);
            core().give_back(p.lists);
            p.of
        })
    }

    /// A frame has been handed over: its lists, what of it comes again, its picture (and that one's number in the table), the submission.
    /// True: it waits for the next one's camera (`known`).
    pub fn frame(&mut self, lists: Vec<Tape>, kept: Option<Vec<Kept>>, picture: Option<(&Arc<Image>, u32)>, of: u64, number: u64) -> bool {
        if let (Some(k), Some(i), true) = (&kept, picture, CHECK.load(Relaxed) > 0) {
            CHECK.fetch_sub(1, AcqRel);
            if let Err(e) = check(&lists, k, i.0) {
                crate::error!("native: again: {e}");
            }
            KEEP.store(on(), Release);
        }
        let known = self.now.take();
        if on() {
            COUNTS[0].fetch_add(1, Relaxed);
            let well = kept.is_none() || counts_well(&lists);
            if !well {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| crate::warn!("native: between: a step counts in a buffer nobody sets back in its list: no pictures"));
            }
            // (No more than the display shows, though nothing holds them there without a limit.)
            let limit = super::frame::limit().unwrap_or(f64::MAX).min(super::frame::display().unwrap_or(f64::MAX));
            let room = self.room.frame(showing::work(), super::frame::waited(), limit, MOST as usize);
            // (None while a menu is open: what moves there is drawn anew by the engine alone, pictures between only repeated it, and the menus had half the rate or a third of it. Seen in the map
            // as it opens, by the check of a run's pictures.)
            // (Nor while a place is loaded: the engine's own frames are more than the limit allows then.)
            let n = match MODE.load(Relaxed) {
                _ if crate::title_patches::in_menu() == Some(true) || super::hold::loading() => 0,
                AUTO => room,
                n => self.leaves.frame(showing::work(), (n as usize).min(super::room::allowed(super::frame::held(), MOST as usize))),
            };
            // (Those that will really be made: on a loading screen, behind a frame whose camera nobody told there are none, and the next frame needn't leave room for any. Until 2026-12-26
            // it did, and those came at half the display's rate or a third with nothing between. After another port.)
            SHARE.store(if n > 0 && kept.is_some() && picture.is_some() && known.is_some() && well { n as u32 + 1 } else { 1 }, Relaxed);
            // (Without any there is nothing to keep of the next frames either.)
            KEEP.store(n > 0, Release);
            if n == 0 {
                core().give_back(lists);
                return false;
            }
            if let (Some(kept), Some((picture, entry)), Some(known), true) = (kept, picture, known, well) {
                let moved = self.moved(&lists, &known);
                self.plan = Some(Plan { lists, kept, picture: picture.clone(), entry, known, moved, n, of, number });
                return true;
            }
            COUNTS[2].fetch_add(1, Relaxed);
        }
        core().give_back(lists);
        false
    }

    /// What of a frame moves, from what its lists bring to the card.
    fn moved(&mut self, lists: &[Tape], known: &Known) -> Moved {
        let cloths = &known.cloths;
        let mut m = Moved::default();
        let (mut things, mut corners) = (HashMap::new(), HashMap::new());
        let mut aside = 0u64;
        let step = known.step.max(1e-3);
        let near: [f32; 3] = std::array::from_fn(|r| known.camera[r][3]);
        let rows = |v: &[f32]| -> Rows { std::array::from_fn(|r| std::array::from_fn(|c| v[4 * r + c])) };
        let told = JUMPS.load(Relaxed);
        let (mut tale, held) = (vec![], HELD.load(Relaxed));
        // The bodies' bones as they were and are.
        let mut turns: Vec<([Rows; 4], [Rows; 4])> = vec![];
        let mut body = |now: u64, before: u64, n: u32, places: [[f32; 3]; 4], bones: Option<[Rows; 4]>, was: &HashMap<u64, Was>| {
            let at = |a: u64| core().space.find(a).filter(|(b, at)| at + 12 * n as u64 <= b.size).map(|(b, at)| b.address + at);
            // (One skinned twice in a frame is there once.)
            if corners.contains_key(&now) {
                return;
            }
            let w = was.get(&before);
            let speed = w.map_or(0.0, |w| w.at.iter().zip(&places).map(|(a, b)| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt()).fold(f32::MAX, f32::min) / step);
            let pace = w.map_or(Pace::default(), |w| w.pace.then(speed));
            if told {
                tale.push(format!("body {now:#x}, {n} corners, went at {speed:.1} m/s, before at {:?}, now {pace:?}: {places:?} from {:?}", w.map(|w| w.pace), w.map(|w| w.at)));
            }
            if let (Some(a), Some(b)) = (at(now), at(before)) {
                let goes_on = w.is_some() && pace.put == 0;
                HELD.fetch_add((w.is_some() && !goes_on) as u64, Relaxed);
                m.bodies.push(Body { now: a, before: b, aside, count: 3 * n, goes_on, way: Way::Straight });
                turns.push(w.and_then(|w| w.bones.zip(bones)).unwrap_or(([[[0.0; 4]; 3]; 4], [[[0.0; 4]; 3]; 4])));
                aside += (12 * n as u64).next_multiple_of(16);
            }
            corners.insert(now, Was { at: places, pace, bones });
        };
        let pairs = PAIRS.lock();
        for l in lists {
            // Each moving thing brings two pieces of 32 words, one right after the other: its places, and a table that names where those go.
            let mut before: Option<(u64, u64)> = None;
            for s in &l.steps {
                if m.particles.is_none() {
                    m.particles = particles::of(s);
                }
                if let Some(x) = particles::models(s).filter(|x| !m.models.contains(x)) {
                    m.models.push(x);
                }
                m.relocated |= RELOCATES.contains(&code(s));
                match code(s) {
                    UPDATE if s.words[2] == 32 && s.words[6] == 32 => {
                        let (from, to) = (address(&s.words), address(&s.words[4..]));
                        if let Some((f, t)) = before.take() {
                            let named = words(from + 16, 2);
                            if named.len() == 2 && address(&named) == t {
                                let old = floats(&words(f, 24));
                                if old.len() == 24 {
                                    let was = self.things.get(&t).filter(|w| w.0[..] == old[12..]);
                                    let pace = was.map_or(Pace::default(), |w| w.1.then(view::gone(&rows(&old), &rows(&old[12..]), near) / step));
                                    if old[..12] != old[12..] {
                                        let goes_on = was.is_some() && pace.put == 0;
                                        HELD.fetch_add((was.is_some() && !goes_on) as u64, Relaxed);
                                        m.things.push(Thing { record: t, goes_on, old: old.clone() });
                                    }
                                    things.insert(t, (old[..12].to_vec(), pace));
                                }
                                continue;
                            }
                        }
                        before = Some((from, to));
                    }
                    SKINS => {
                        let v = words(address(&s.words[12..]) + 0x20, 4);
                        if v.len() == 4 && v[1] >> 16 & 0x3FFF == 12 && v[2] < 1 << 22 {
                            let now = address(&v);
                            // (Its bones: 48 bytes each behind the first 16, from the pose the model was made in to where they are: here for a point a metre up.)
                            let bones = words(address(&s.words[12..]) + 0x50, 2);
                            let bones: Option<[Rows; 4]> = (bones.len() == 2).then(|| std::array::from_fn(|k| bone(address(&bones) + 16 + 48 * k as u64)));
                            let places = bones.map_or([[0.0; 3]; 4], |b| b.map(|b| b.map(|r| r[1] + r[3])));
                            match pairs.as_ref().and_then(|p| p.get(&now)) {
                                Some(&b) => body(now, b, v[2], places, bones, &self.corners),
                                None => m.alone.push((now, v[2])),
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for &(now, before, n) in cloths {
            let corner = |k: u32| floats(&words(now + 12 * k as u64, 3)).try_into().unwrap_or([0.0; 3]);
            body(now, before, n, [0, n / 3, 2 * (n / 3), n.saturating_sub(1)].map(corner), None, &self.corners);
        }
        // Where a model has taken a turn over from its bones both stay as the frame has them. (Carried on by what is left of it in the world he turned too far now and then: the engine goes over to
        // another motion in the same frame.)
        let turned: Vec<(usize, Rows)> = m.things.iter().enumerate().filter_map(|(k, x)| {
            let (now, before) = (rows(&x.old), rows(&x.old[12..]));
            (view::turned(&now, &before)? > SWAPS).then(|| Some((k, view::across(&now, &before)?)))?
        }).collect();
        for (i, (was, now)) in turns.into_iter().enumerate().filter(|_| SWAPPED.0.load(Relaxed)) {
            m.bodies[i].way = round_with(&was, &now).unwrap_or(Way::Straight);
            let mut took = None;
            for (k, across) in &turned {
                let Some(left) = handed_over(across, &was, &now) else { continue };
                (m.things[*k].goes_on, m.bodies[i].goes_on) = (false, false);
                took = Some(left);
            }
            if let Some(left) = took {
                let n = SWAPPED.1.fetch_add(1, Relaxed);
                if n < 20 || told {
                    crate::info!("native: between: a model took a turn over from its body of {} corners, which went {left:.2} m in the world", m.bodies[i].count / 3);
                }
            }
        }
        if HELD.load(Relaxed) != held {
            for t in tale {
                crate::info!("native: between: {t}");
            }
        }
        if TELL.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_ok() {
            for &(now, before, n) in cloths {
                let at = |a: u64, k: u32| floats(&words(a + 12 * k as u64, 3));
                crate::info!("native: between: cloth {now:#x} before {before:#x} (was there: {}) {n} corners: {:?} from {:?}, the middle one {:?} from {:?}", self.corners.contains_key(&before), at(now, 0), at(before, 0), at(now, n / 2), at(before, n / 2));
            }
            for (a, n) in &m.alone {
                crate::info!("native: between: {n} corners skinned at {a:#x}: no other set known");
            }
            for b in &m.bodies {
                crate::info!("native: between: body {:#x} before {:#x}, {} corners, goes on {}", b.now, b.before, b.count / 3, b.goes_on);
            }
            for t in m.things.iter().take(40) {
                crate::info!("native: between: thing {:#x} goes on {}: {:?}", t.record, t.goes_on, [3, 7, 11, 15, 19, 23].map(|i| t.old[i]));
            }
        }
        (self.things, self.corners) = (things, corners);
        m
    }

    /// The pictures between a frame and the next: made, and handed to the card. The last one's submission (0: none).
    fn make(&mut self, p: &Plan, next: &Known) -> Result<u64, String> {
        let g = core().g;
        let size = crate::window::render_size();
        let from = camera(&p.lists, size).ok_or("no camera in the frame's lists")?;
        let (far, turned) = view::apart(&p.known.camera, &next.camera);
        let wider = (0..2).map(|k| next.sees[k] / p.known.sees[k]).fold((1.0f32, 1.0f32), |a, x| (a.0.min(x), a.1.max(x)));
        // (The free camera and photo mode draw from another place than the engine's own view: where that goes isn't known in time.)
        let own = view::apart(&from, &p.known.camera);
        let before = std::mem::replace(&mut self.turned, turned);
        if elsewhere(far, turned, before, next.step, next.hand()) || wider.0 < 0.8 || wider.1 > 1.25 || own.0 > 0.05 || own.1 > 0.2 {
            COUNTS[3].fetch_add(1, Relaxed);
            SHARE.store(1, Relaxed);
            return Ok(0);
        }
        self.ready(p)?;
        let carried = self.carried(p)?;
        let images = showing::take(p.n);
        let n = images.len();
        if n == 0 {
            COUNTS[4].fetch_add(1, Relaxed);
            return Ok(0);
        }
        let mut last = 0;
        // (How far the particles have gone on.)
        let mut gone = 0.0;
        for (k, image) in images.into_iter().enumerate() {
            let f = (k + 1) as f32 / (n + 1) as f32;
            let mut t = Told::new(size, from, view::between(&from, &next.camera, f));
            t.time = Some(p.known.time + f * (next.time - p.known.time));
            if super::watching::on() {
                *super::watching::BETWEEN.lock() = Some((t.to, (p.known.time + f * (next.time - p.known.time)) as f64));
            }
            // (The engine's blur is as long as what moves is fast: its way in the frame over the frame's time. A picture's way is a part of that to the next
            // frame, in that part of that one's time: told by the time of the frame before, pictures came out several times too blurred, or sharp, wherever two
            // frames differed in length.)
            let other = next.blur / p.known.blur;
            t.blur = if other.is_finite() { other.clamp(0.05, 20.0) } else { 1.0 } / f;
            t.gather(&p.lists);
            // (How much further what moves goes: as far as it went in the frame's own time.)
            let on = (f * next.step / p.known.step.max(1e-4)).clamp(0.0, 1.0);
            let mut c = g.commands()?;
            wall(&mut c);
            self.hand_on(&mut c, &carried, if k == 0 { 0 } else { 1 });
            super::hops::for_a_picture(&mut c, Some((next.lack, next.step)));
            t.write(&mut c);
            for t in &p.moved.things {
                if let Some((b, at)) = core().space.find(t.record) {
                    c.write_buffer(b, at, &t.on(on, std::array::from_fn(|r| from[r][3]), (FAST.2 * p.known.step).max(1.5)));
                }
            }
            wall(&mut c);
            if p.moved.particles.is_some() || !p.moved.models.is_empty() {
                particles::shift(&mut c, &p.moved.particles, &p.moved.models, gone, on, p.known.step);
                gone = if particles::STAND.load(Relaxed) { gone } else { on };
                wall(&mut c);
            }
            self.waves.mix(&mut c, if p.moved.relocated { 0.0 } else { f }, k == 0)?;
            wall(&mut c);
            self.bodies(&mut c, &p.moved.bodies, on, if k == 0 { 1 } else { 0 }, p.known.step);
            let mut l = vec![c.finish()];
            if let Some(m) = MARKS.lock().as_mut() {
                m.names = p.kept.iter().map(|k| if let Kept::Commands(_, n) = k { n.clone() } else { "made anew".into() }).collect();
            }
            again(&p.kept, k as u32 + 1, &mut l)?;
            let film = super::film::take(&p.picture, &mut l, f);
            if k + 1 == n {
                l.push(self.after(p, &carried, gone)?);
            }
            // (The moment it shows: so far from the frame's to the next one's.)
            let moment = super::latency::shows(p.number).zip(super::latency::shows(p.number + 1)).map(|(a, b)| a + b.saturating_duration_since(a).mul_f32(f));
            last = showing::more(image, &p.picture, p.entry, l, f, moment)?;
            particles::handed(last);
            if let Some(f) = film {
                f(last);
            }
            COUNTS[1].fetch_add(1, Relaxed);
        }
        gnm::generated::again(last);
        for (i, n) in [(7, p.moved.things.iter().filter(|t| t.goes_on).count()), (8, p.moved.bodies.iter().filter(|b| b.goes_on).count()), (9, p.moved.bodies.iter().filter(|b| !b.goes_on).count() + p.moved.alone.len())] {
            COUNTS[i].fetch_add(n as u64, Relaxed);
        }
        Ok(last)
    }

    /// After the last picture everything the next frame may look at is as the frame left it.
    fn after(&self, p: &Plan, carried: &[Carried], gone: f32) -> Result<Submission, String> {
        let mut c = core().g.commands()?;
        wall(&mut c);
        self.hand_on(&mut c, carried, 2);
        super::hops::for_a_picture(&mut c, None);
        self.waves.back(&mut c);
        if gone > 0.0 {
            particles::shift(&mut c, &p.moved.particles, &p.moved.models, gone, 0.0, p.known.step);
        }
        for t in &p.moved.things {
            if let Some((b, at)) = core().space.find(t.record) {
                c.write_buffer(b, at, &t.old.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            }
        }
        // (The view's block, which the next frame's first steps may still read: the frame's last.)
        let last = p.lists.iter().rev().flat_map(|l| l.steps.iter().rev()).find(|s| code(s) == UPDATE && s.words[2] == view::WORDS as u32);
        if let Some(s) = last {
            let w = words(address(&s.words), view::WORDS);
            if let Some((b, at)) = core().space.find(address(&s.words[4..])).filter(|_| w.len() == view::WORDS) {
                c.write_buffer(b, at, &w);
            }
        }
        wall(&mut c);
        self.bodies(&mut c, &p.moved.bodies, 0.0, 2, p.known.step);
        Ok(c.finish())
    }

    /// Room for the bodies' corners, and the program that moves them on.
    fn ready(&mut self, p: &Plan) -> Result<(), String> {
        let g = core().g;
        let bytes = p.moved.bodies.last().map_or(0, |b| b.aside + 4 * b.count as u64);
        if self.kept_corners.as_ref().is_none_or(|b| b.size < bytes) && bytes > 0 {
            self.kept_corners = Some(g.buffer((bytes * 5 / 4).next_multiple_of(1 << 20))?);
        }
        if self.onward.is_none() {
            let words: Vec<u32> = include_bytes!("programs/onward.spv").chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            self.onward = Some(g.compute(&g.module(&words)?, 0)?);
        }
        Ok(())
    }
    /// Bodies' corners a part `f` of their last way further; `what`: 1 for the first picture, 0 for another, 2 back to how they were.
    fn bodies(&self, c: &mut Commands, l: &[Body], f: f32, what: u32, step: f32) {
        let (Some(p), Some(aside)) = (&self.onward, &self.kept_corners) else { return };
        let far = (FAST.1 * step).max(0.75);
        for b in l {
            let a = |x: u64| [x as u32, (x >> 32) as u32];
            let ([n, m], [o, q], [r, s]) = (a(b.now), a(b.before), a(aside.address + b.aside));
            let f = if b.goes_on { f } else { 0.0 };
            const STAYS: Rows = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
            let round = |now: &Rows, was: &Rows| Some((view::motion(now, was)?, view::motion(&view::onward(now, was, f, [0.0; 3], 1e6)?, now)?));
            let (what, first, second) = match b.way {
                Way::Straight => (what, STAYS, STAYS),
                Way::Round(now, was) => round(&now, &was).map_or((what, STAYS, STAYS), |(to, on)| (what | 4, to, on)),
            };
            let parts = |x: f32| (x.clamp(0.0, 1.0) * 65535.0).round() as u32;
            let mut w = vec![n, m, o, q, r, s, b.count | what << 28, parts(f) | parts(far / 16.0) << 16];
            w.extend(first.iter().chain(&second).flatten().map(|x| x.to_bits()));
            c.compute(p, &w, (b.count / 3).div_ceil(256), 1, 1);
        }
        if !l.is_empty() {
            wall(c);
        }
    }

    /// The images the next frame looks back to, each with the one that keeps it meanwhile.
    fn carried(&mut self, p: &Plan) -> Result<Vec<Carried>, String> {
        let mut out: Vec<Carried> = vec![];
        for s in p.lists.iter().flat_map(|l| &l.steps) {
            let Some(&(_, to, from)) = HANDS_ON.iter().find(|h| h.0 == code(s)) else { continue };
            let images = gnm::kinds::images(core(), s.program.unwrap(), &s.words[..s.count as usize]);
            let number = |r: u32, written: bool| images.iter().find(|i| i.0 == r && i.1 == written).map(|i| i.2);
            let (Some(a), Some(b)) = (number(to, true), number(from, false)) else { continue };
            let (Some(a), Some(b)) = (self.texture(a), self.texture(b)) else { continue };
            if out.iter().any(|o| Arc::ptr_eq(&o.image, &a.image)) {
                continue;
            }
            let one = Arc::ptr_eq(&a.image, &b.image) || a.image.desc != b.image.desc;
            let taken = !one && p.lists.iter().any(|l| l.draws_to(&b.image));
            let past = if one || taken {
                if self.aside.get(&a.name).is_none_or(|i| i.desc != a.image.desc) {
                    self.aside.insert(a.name.clone(), core().g.image(&a.image.desc)?);
                }
                Err(a.name.clone())
            } else {
                Ok(b.image.clone())
            };
            out.push(Carried { image: a.image.clone(), past, taken: taken.then(|| b.image.clone()) });
        }
        Ok(out)
    }
    fn texture(&mut self, number: u32) -> Option<Arc<Texture>> {
        if let Some(t) = self.seen.get(&number).filter(|t| core().textures.whose(number) == Arc::as_ptr(&t.image) as u64) {
            return Some(t.clone());
        }
        let t = core().textures.shown_by(number)?;
        self.seen.insert(number, t.clone());
        Some(t)
    }
    /// They go there (`what` 0), are fetched for another picture where there is only one of them, or the other was drawn over (1), or go back (2). Between
    /// walls.
    fn hand_on(&self, c: &mut Commands, l: &[Carried], what: u32) {
        for x in l {
            let (other, ours) = match &x.past {
                Ok(i) => (&**i, false),
                Err(n) => (&self.aside[n], true),
            };
            if what == 1 && !ours {
                continue;
            }
            if what == 0 && ours {
                c.image(other, Access::Nothing, Access::CopyTo);
                c.barriers();
            }
            let d = &other.desc;
            let r = Region { mip: 0, layer: 0, layers: d.layers, offset: [0; 3], size: [d.width, d.height, d.depth] };
            match (what, &x.taken) {
                (0, Some(t)) => {
                    c.copy_image(&x.image, &r, other, &r);
                    c.copy_image(&x.image, &r, t, &r);
                }
                (1, Some(t)) => c.copy_image(other, &r, t, &r),
                (0, None) => c.copy_image(&x.image, &r, other, &r),
                _ => c.copy_image(other, &r, &x.image, &r),
            }
        }
    }
}

/// All that comes again, behind what a picture is told: each piece after all before it (in the frame itself others lay between them).
fn again(kept: &[Kept], picture: u32, l: &mut Vec<Submission>) -> Result<(), String> {
    static WALL: Mutex<Option<Submission>> = Mutex::new(None);
    const NOT: &str = "a recording can't be submitted again";
    let mut w = WALL.lock();
    if w.as_ref().is_none_or(|w| w.broken()) {
        let mut c = core().g.commands_again()?;
        wall(&mut c);
        *w = Some(c.finish().bare());
    }
    let w = w.as_ref().unwrap();
    let marks = MARKS.lock();
    for (i, k) in kept.iter().enumerate() {
        l.push(w.again().ok_or(NOT)?);
        if let Some(m) = marks.as_ref() {
            l.push(m.mark(i as u32)?);
            l.push(w.again().ok_or(NOT)?);
        }
        l.push(match k {
            Kept::Commands(s, _) => s.again().ok_or(NOT)?,
            Kept::Anew(f) => {
                let mut c = core().g.commands()?;
                crate::upscale::for_picture(picture, || f(&mut c));
                c.finish()
            }
        });
    }
    l.push(w.again().ok_or(NOT)?);
    Ok(())
}

// --- Tests -------------------------------------------------------------------------------------------------------------------------

/// (`native between marks`) Before each piece of a picture the card writes down which one it is, to know where it stopped.
struct Marks {
    at: Buffer,
    /// What the pieces of the last pictures were.
    names: Vec<String>,
}
static MARKS: Mutex<Option<Marks>> = Mutex::new(None);
impl Marks {
    fn mark(&self, i: u32) -> Result<Submission, String> {
        let mut c = core().g.commands()?;
        c.write_buffer(&self.at, 0, &[i]);
        // (How far the lights' lists and the fog's have come: their counters.)
        for (k, a) in [0x30_0020_8b40u64, 0x30_018d_57c0].into_iter().enumerate() {
            if let Some((b, at)) = core().space.find(a) {
                c.copy_buffer(b, at, &self.at, 64 + 8 * i as u64 + 4 * k as u64, 4);
            }
        }
        c.buffers(Access::CopyTo, Access::All);
        c.barriers();
        Ok(c.finish())
    }
}
pub fn mark() {
    match core().g.readback_buffer(4096) {
        Ok(at) => {
            gnm::tape::NAMES.store(true, Release);
            *MARKS.lock() = Some(Marks { at, names: vec![] });
        }
        Err(e) => crate::warn!("native: between: no marks: {e}"),
    }
}
/// The card stopped: at which piece of a picture, as far as that was marked.
pub fn stopped() {
    if let Some(m) = MARKS.lock().as_ref() {
        // SAFETY: the buffer is mapped; the card writes whole words.
        let i = unsafe { (m.at.ptr() as *const u32).read_volatile() } as usize;
        crate::error!("native: between: the card began piece {i} of {}: {}", m.names.len(), m.names.get(i).map_or("?", |n| n.as_str()));
        for (k, n) in m.names.iter().enumerate() {
            // SAFETY: as above.
            let c = unsafe { (m.at.ptr() as *const [u32; 2]).add(8 + k).read_volatile() };
            crate::info!("native: between: before piece {k} counted {c:?}: {}", &n[..n.len().min(400)]);
        }
    }
}

/// So many frames more are drawn a second time and compared (`native again`), and how the camera is moved for it: degrees to the right and
/// up, metres to the right, up and ahead.
static CHECK: AtomicU32 = AtomicU32::new(0);
static MOVED: Mutex<[f32; 5]> = Mutex::new([0.0; 5]);

/// `again check`: the next frame's camera-dependent part once more, unchanged, over the finished frame: `again_a.png` as the frame left the
/// picture, `again_b.png` after. They are to be the same. `again turn RIGHT UP [X Y Z]`: from a camera turned by so many degrees and moved
/// by so many metres.
pub fn control(line: &str) {
    let mut w = line.split_whitespace();
    let what = w.next();
    let n: Vec<f32> = w.filter_map(|x| x.parse().ok()).collect();
    if !matches!(what, Some("check" | "turn")) {
        return crate::warn!("native: again check | again turn RIGHT UP [X Y Z]");
    }
    *MOVED.lock() = std::array::from_fn(|i| n.get(i).copied().unwrap_or(0.0));
    gnm::tape::WATCHED.get_or_init(|| &PARTICLES);
    CHECK.store(1, Release);
    KEEP.store(true, Release);
}

fn check(lists: &[Tape], kept: &[Kept], picture: &Arc<Image>) -> Result<(), String> {
    let g = core().g;
    let taken = |name: &str| -> Result<(), String> {
        let (s, b) = super::frame::capture(picture)?;
        let n = g.submit(vec![s], &[], None).map_err(|e| e.to_string())?;
        super::frame::save(b, picture.desc.width, picture.desc.height, n, crate::run_dir().map(|d| d.join(format!("again_{name}.png"))).into_iter().collect());
        Ok(())
    };
    taken("a")?;
    let t = std::time::Instant::now();
    let size = crate::window::render_size();
    let from = camera(lists, size).ok_or("no camera in the frame's lists")?;
    let m = *MOVED.lock();
    let mut p = Told::new(size, from, view::moved(&from, [m[2], m[3], m[4]], m[0], m[1]));
    // (Unchanged: nothing is told anew, not even where the camera was before.)
    if m != [0.0; 5] {
        p.gather(lists);
    }
    let mut c = g.commands()?;
    wall(&mut c);
    p.write(&mut c);
    let mut l = vec![c.finish()];
    again(kept, 1, &mut l)?;
    let (made, pieces) = (t.elapsed(), l.len());
    let n = g.submit(l, &[], None)?;
    taken("b")?;
    crate::info!("native: again: a frame's camera-dependent part once more, from {from:?} to {:?}, made in {:.2} ms and handed over in {:.2}, {} pieces of data told anew, {pieces} recordings (submission {n})", p.to, made.as_secs_f64() * 1e3, (t.elapsed() - made).as_secs_f64() * 1e3, p.told.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Pace, elsewhere, opened, round, wider};

    #[test]
    fn put_somewhere_else() {
        // The rider set two metres aside: his bones first, then the model with the bones back; then he stands, and walks.
        let p = Pace::default().then(0.4).then(204.0);
        assert_eq!(p, Pace { speed: 0.4, put: 1 });
        let p = p.then(250.0);
        assert_eq!(p.put, 2);
        assert_eq!((p.then(0.0).put, p.then(4.0)), (0, Pace { speed: 4.0, put: 0 }));
        // An arrow: two frames, then it flies; a wing that beats, and a horse.
        let a = Pace::default().then(60.0).then(60.0).then(60.0);
        assert_eq!((a, a.then(61.0).put), (Pace { speed: 60.0, put: 0 }, 0));
        assert!([0.0, 9.0, 20.0, 40.0, 70.0, 75.0, 30.0, 3.0].windows(2).all(|w| Pace { speed: w[0], put: 0 }.then(w[1]).put == 0));
        // (Nothing known of how far: it stays.)
        assert_eq!(Pace::default().then(f32::NAN).put, 1);
    }

    #[test]
    fn a_turn_that_changes_hands() {
        use super::{Rows, handed_over, view};
        // A place turned about the upright by so many degrees.
        let turned = |d: f32, at: [f32; 3]| -> Rows {
            let (s, c) = d.to_radians().sin_cos();
            [[c, 0.0, s, at[0]], [0.0, 1.0, 0.0, at[1]], [-s, 0.0, c, at[2]]]
        };
        let bones = |d: f32, on: f32| -> [Rows; 4] {
            let (s, c) = d.to_radians().sin_cos();
            [[0.0, 0.0], [0.2, 0.1], [-0.2, 0.1], [0.0, 0.5]].map(|x| (x[0], x[1] + on)).map(|(x, z)| turned(d, [c * x + s * z, 0.4, c * z - s * x]))
        };
        let model = |from: Rows, to: Rows| view::across(&to, &from).unwrap();
        // Agro has turned by ninety degrees on the spot: his bones go back, the model takes it over, and he walked on by three centimetres meanwhile.
        let (was, now) = (bones(90.0, 0.0), bones(0.0, 0.03));
        let took = model(turned(20.0, [3.0, 0.5, -7.0]), turned(110.0, [3.0, 0.5, -7.0]));
        assert!(handed_over(&took, &was, &now).is_some_and(|l| l < 0.1), "{:?}", handed_over(&took, &was, &now));
        // Wander's: the first of his bones is a helper that stands still.
        let (mut was, mut now) = (bones(180.0, 0.0), bones(0.0, 0.02));
        (was[0], now[0]) = (turned(0.0, [0.0; 3]), turned(0.0, [0.0; 3]));
        let took = model(turned(-30.0, [3.0, 0.5, -7.0]), turned(150.0, [3.0, 0.5, -7.0]));
        assert!(handed_over(&took, &was, &now).is_some_and(|l| l < 0.1));
        // Another thing that turned at the same time, by as much the other way or by less; and a body that turns by itself.
        for other in [model(turned(150.0, [9.0, 0.0, 2.0]), turned(60.0, [9.0, 0.0, 2.0])), model(turned(10.0, [9.0, 0.0, 2.0]), turned(40.0, [9.5, 0.0, 2.0]))] {
            assert_eq!(handed_over(&other, &bones(90.0, 0.0), &bones(0.0, 0.0)), None);
        }
        assert_eq!(handed_over(&model(turned(40.0, [1.0; 3]), turned(55.0, [1.0; 3])), &bones(0.0, 0.0), &bones(15.0, 0.0)), None);
    }

    #[test]
    fn who_turns_goes_round() {
        use super::{Rows, Way, round_with, view};
        let turned = |d: f32, at: [f32; 3]| -> Rows {
            let (s, c) = d.to_radians().sin_cos();
            [[c, 0.0, s, at[0]], [0.0, 1.0, 0.0, at[1]], [-s, 0.0, c, at[2]]]
        };
        // Wander turns by fifteen degrees a frame, a step of eight centimetres on each: two of his bones are helpers that stand still.
        let bones = |d: f32, on: f32| -> [Rows; 4] { [turned(0.0, [0.0; 3]), turned(d, [0.0, 0.9, on]), turned(1.1 * d, [0.0, 1.1, on]), turned(0.0, [0.1, 0.0, 0.0])] };
        let (was, now, next) = (bones(0.0, 0.0), bones(15.0, 0.08), bones(30.0, 0.16));
        let Some(Way::Round(n, w)) = round_with(&was, &now) else { panic!("he turns") };
        // Corners that hang on the second bone, by the program's own reckoning (`onward.comp`): the hand, the back, the chest.
        let on = |m: &Rows, p: [f32; 3]| -> [f32; 3] { std::array::from_fn(|r| m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3]) };
        let apart = |a: [f32; 3], b: [f32; 3]| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt();
        for corner in [[0.8, 0.3, 0.1], [0.0, 0.4, -0.15], [0.05, 0.4, 0.2]] {
            let (b, c) = (on(&was[1], corner), on(&now[1], corner));
            let f = 2.0 / 3.0;
            let true_place = on(&view::onward(&now[1], &was[1], f, [0.0; 3], 1e6).unwrap(), corner);
            let (to, part) = (view::motion(&n, &w).unwrap(), view::motion(&view::onward(&n, &w, f, [0.0; 3], 1e6).unwrap(), &n).unwrap());
            let sub = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { std::array::from_fn(|k| a[k] - b[k]) };
            let len = |a: [f32; 3]| a.iter().map(|x| x * x).sum::<f32>();
            let (own, left) = (sub(c, b), sub(c, on(&to, b)));
            let share = len(own) / (len(own) + len(left) + 1e-12);
            let (straight, round): ([f32; 3], [f32; 3]) = (std::array::from_fn(|k| c[k] + f * own[k]), { let g = on(&part, c); std::array::from_fn(|k| g[k] + f * left[k]) });
            let there: [f32; 3] = std::array::from_fn(|k| straight[k] + share * (round[k] - straight[k]));
            assert!(apart(there, true_place) < 0.25 * apart(straight, true_place), "{corner:?}: {} against {} straight on", apart(there, true_place), apart(straight, true_place));
            assert!(apart(on(&next[1], corner), true_place) < 0.1);
        }
        // Who stands goes nowhere, and so does what stands while the rest turns.
        assert!(round_with(&was, &was).is_none() && round_with(&bones(0.0, 0.0), &bones(1.0, 0.05)).is_none());
    }

    #[test]
    fn a_view_with_wider_edges() {
        // 70 degrees across, 43 up and down; two more to every side.
        let (x, y) = (35f32.to_radians(), 21.5f32.to_radians());
        let mut p = [1.0 / x.tan(), 0.0, 0.0, 0.0, 0.0, 1.0 / y.tan(), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.1, 0.0];
        opened(&mut p, 2f32.to_radians());
        assert!(((1.0 / p[0]).atan().to_degrees() - 37.0).abs() < 1e-3 && ((1.0 / p[5]).atan().to_degrees() - 23.5).abs() < 1e-3);
        assert_eq!((p[11], p[14]), (1.0, 0.1));
        // A camera that stands: a third of a degree. A flick of the hand: more than half of its way in a frame, whatever the eye goes with it; never more than 43.
        let hand = (22.0, 5.0);
        assert!((wider(0.0, 0.0, (0.0, 0.0)).to_degrees() - 0.3).abs() < 1e-4 && wider(0.05, 3.0, (0.0, 0.0)).to_degrees() > 4.0);
        assert!((14.0..25.0).contains(&wider(round(22.0, hand), 22.0, hand).to_degrees()) && wider(9.0, 90.0, hand) <= 0.75);
    }

    #[test]
    fn a_turn_of_the_hand_and_a_cut() {
        const NOBODY: (f32, f32) = (0.0, 0.0);
        // At 30 frames a second, about somebody five metres off: 22 degrees in a frame and 1.9 metres; and at once from rest.
        let hand = (24.0, 5.0);
        let far = round(22.0, hand);
        assert!((1.8..2.0).contains(&far));
        assert!(!elsewhere(far, 22.0, 18.0, 0.033, hand) && !elsewhere(far, 22.0, 0.5, 0.033, hand) && elsewhere(far, 22.0, 18.0, 0.033, NOBODY));
        // A cut of a scene, while the hand moves a little or not at all; a small one.
        for h in [(4.0, 5.0), NOBODY] {
            assert!(elsewhere(6.0, 50.0, 1.0, 0.033, h) && elsewhere(3.0, 10.0, 1.0, 0.033, h) && elsewhere(5.0, 0.0, 0.0, 0.004, h));
        }
        // Riding, and an arrow's flight with the camera behind it.
        assert!(!elsewhere(0.6, 2.0, 2.0, 0.033, NOBODY) && !elsewhere(1.4, 0.0, 0.0, 0.033, NOBODY));
    }
}
