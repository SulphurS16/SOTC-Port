//! The blur of what hops in a single frame (docs/native/ENGINE.md, "The blur of what hops").
//!
//! The engine blurs each place by its way since the frame before, over the frame's time: as long as it is fast in that one frame. Not all that moves goes evenly. At each of a colossus's footfalls
//! the trees begin to shake, a point off where they stood; one motion of its own takes over from another; a rock pushes the camera. On the console such a hop of a few points takes a sixtieth of a
//! second or a thirtieth and is blurred over as many. At 250 frames a second it takes four thousandths: the same points, blurred over eight times as far, in one picture between sharp ones (found by
//! the check of the pictures in the first colossus's opening scene, 2026-12-26: branches smeared in single pictures).
//!
//! So behind the blur's first program (`motionblursetup`, which says for every place how far and where to) a step of the port's own remembers how fast each place was, evened over a sixtieth of a
//! second, and lets none be blurred as if it were more than twice that, or than the console would have it. What moves on is as fast in the next frame and has its whole blur after three or four.
//!
//! And before that it gives each place what this frame lacks of the camera's way over the last thirtieth of a second while the mouse turns the view (`camera::Lack`): a mouse tells its way so
//! often a second, and in frames that get nothing of it the picture stood sharp between blurred ones (22 % less or more detail from one to the next at 250 frames a second and a mouse of 125;
//! found by another port, 2026-12-25).

use super::own::Own;
use super::{core, rays};
use gnm::context::Context;
use gnm::gpu::{Access, Format, IDENTITY, Image, ImageDesc, ImageKind, Slots, View, ViewDesc, ViewKind, usage};
use gnm::programs::Program;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

/// `motionblursetup`, by its code's hash.
const SETUP: u64 = 0x434c_68bb_ce55_b0ae;
static HOPS: Own = Own::new("hops", include_bytes!("programs/hops.spv"));
/// The console's shortest frame.
const CONSOLE: f32 = 1.0 / 60.0;
/// `native hops 0|1`.
pub static ON: AtomicBool = AtomicBool::new(true);
/// The farthest the turning by mouse blurs, in thousandths of the picture's width (`native smear mouse N`; 1000: as the engine would have it).
pub static MOUSE: AtomicU32 = AtomicU32::new(5);

/// The share of its blur that what the mouse did of the camera's way gets. The engine's is half a sixtieth of a second's way and more at any rate, up to 64 points: right for a thumb on a
/// stick, whose picture lasts as long. Here it is half the time a picture is shown, and never far. `turns`: how far it turned in the frame, about its right and up; `long`: how many times that
/// way the engine's blur is; `spans`: the time that stands for; `lens`: points a unit across makes; `width`: of the picture blurred, in points.
fn told_of_the_mouse(turns: [f32; 2], long: f32, spans: f32, shown: f32, lens: f32, width: f32) -> f32 {
    let most = MOUSE.load(Relaxed);
    if most >= 1000 {
        return 1.0;
    }
    let by_time = (0.5 * shown / spans.max(1e-4)).min(1.0);
    let points = turns[0].hypot(turns[1]) * long * lens * by_time;
    by_time * (most as f32 * 1e-3 * width / points.max(1e-3)).min(1.0)
}
/// The frame's step, the time its blur spans, and the share of it the frame's own way gets (`f32` bits).
static TOLD: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];

/// How fast each place was, evened: as the last frame left it, and as this one does, in turns.
struct Speeds {
    size: (u32, u32),
    images: [Image; 2],
    _views: Vec<View>,
    slots: Slots,
    turn: usize,
    /// The last frame left one.
    kept: bool,
}
static SPEEDS: Mutex<Option<Speeds>> = Mutex::new(None);

impl Speeds {
    fn new(size: (u32, u32)) -> Result<Speeds, String> {
        let g = core().g;
        let desc = ImageDesc { kind: ImageKind::D2, format: Format(54), width: size.0, height: size.1, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::SAMPLED | usage::STORAGE, cube: false };
        let images = [g.image(&desc)?, g.image(&desc)?];
        let slots = g.slots(2)?;
        let mut views = vec![];
        for (k, i) in images.iter().enumerate() {
            for (written, usage) in [(false, usage::SAMPLED), (true, usage::STORAGE)] {
                let v = g.view(i, &ViewDesc { kind: ViewKind::D2, format: desc.format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: IDENTITY, usage })?;
                g.put(&[(slots.first + k as u32, &v, written)]);
                views.push(v);
            }
        }
        Ok(Speeds { size, images, _views: views, slots, turn: 0, kept: false })
    }
}

/// What the program knows of the camera's way while the mouse turns the view (`hops.comp`, `Turns`): whether a picture between is being made, the frame's own numbers, that picture's.
static TURNS: std::sync::OnceLock<Option<gnm::gpu::Buffer>> = std::sync::OnceLock::new();
const EACH: usize = 14;
fn turns() -> Option<&'static gnm::gpu::Buffer> {
    TURNS.get_or_init(|| core().g.buffer(4 + 2 * 4 * EACH as u64).map_err(|e| crate::warn!("native: the mouse's blur has no memory: {e}")).ok()).as_ref()
}
/// The time a blur spans and the size of the picture it was told for last.
static LAST: Mutex<Option<(f32, (u32, u32))>> = Mutex::new(None);

/// The camera's way, as long as a blur makes it: how many points a unit across and up is, one unit off; six numbers as the engine has it in a frame so long, and six as it is to be. Zeros: the mouse
/// doesn't turn it.
fn ways(lack: Option<super::camera::Lack>, whole: f32, step: f32, size: (u32, u32)) -> [f32; EACH] {
    lack.filter(|_| step > 1e-5).map_or([0f32; EACH], |l| {
        let long = whole / step;
        let [x, y] = [0.5 * size.0 as f32 * l.sees[0], 0.5 * size.1 as f32 * l.sees[1]];
        let less = 1.0 - told_of_the_mouse([l.mouse.0[0], l.mouse.0[1]], long, whole, step / super::between::share() as f32, x, size.0 as f32);
        let [a, b, c] = l.has.0.map(|v| v * long);
        let [d, e, f] = l.has.1.map(|v| v * long);
        let [g, h, i] = [0, 1, 2].map(|k| (l.all.0[k] - l.mouse.0[k] * less) * long);
        let [j, k, m] = [0, 1, 2].map(|k| (l.all.1[k] - l.mouse.1[k] * less) * long);
        [x, y, a, b, c, d, e, f, g, h, i, j, k, m]
    })
}

/// A picture between two frames is about to be made: it is blurred by the camera's way to the next one, `lack` and `step` that one's. None: the last one is made, frames go by their own again. (Until
/// 2026-12-26 it went by the way before its frame: where the hand began to move or stopped, one picture was smeared all over between two sharp ones. Seen by the check of a tour's pictures.)
pub fn for_a_picture(c: &mut gnm::gpu::Commands, next: Option<(Option<super::camera::Lack>, f32)>) {
    let (Some(t), Some((whole, size))) = (turns(), *LAST.lock()) else { return };
    c.buffers(Access::Compute, Access::CopyTo);
    c.barriers();
    match next {
        Some((lack, step)) => {
            c.write_buffer(t, 4 + 4 * EACH as u64, &ways(lack, whole, step, size).map(f32::to_bits));
            c.write_buffer(t, 0, &[1]);
        }
        None => c.write_buffer(t, 0, &[0]),
    }
    c.buffers(Access::CopyTo, Access::Compute);
    c.barriers();
}

/// The blur of a frame is about to be told: how long the frame took, what time its blur spans, and the share of that it gets.
pub fn told(step: f32, spans: f32, share: f32) {
    [step, spans, share].iter().zip(&TOLD).for_each(|(v, t)| t.store(v.to_bits(), Relaxed));
}

/// A dispatch of the game's was told (`gnm::context::AFTER`).
pub fn behind(c: &mut Context, p: &'static Program) {
    if p.code != SETUP {
        return;
    }
    let [step, whole, share] = [0, 1, 2].map(|i| f32::from_bits(TOLD[i].load(Relaxed)));
    let spans = whole * share;
    let mut l = SPEEDS.lock();
    // (Hardly shorter than the console's: no hop to mend, and what is known is old when it's wanted again.)
    let hops = ON.load(Relaxed) && step <= CONSOLE * 0.8;
    let lack = super::camera::lack();
    // (Pictures between need it to be there whether the mouse moves in this frame or not.)
    if !(step > 1e-5) || !hops && lack.is_none() && !super::between::on() {
        if let Some(s) = l.as_mut() {
            s.kept = false;
        }
        return;
    }
    let (Some(way), Some(depth), Some(program)) = (rays::named("kRTT_MotionBlur_Vel"), rays::named("kRTT_MotionBlur_MagDepth"), HOPS.pipeline()) else { return };
    let size = (way.t.width, way.t.height);
    if l.as_ref().is_none_or(|s| s.size != size) {
        *l = Speeds::new(size).map_err(|e| crate::warn!("native: how fast things were can't be kept: {e}")).ok();
    }
    let Some(s) = l.as_mut() else { return };
    let (was, now) = (s.turn, s.turn ^ 1);
    let fresh = !std::mem::replace(&mut s.kept, hops);
    s.turn = now;
    let first = s.slots.first;
    let part = step / CONSOLE;
    let w = [way.slots.first, depth.slots.first, first + was as u32, first + now as u32, size.0, size.1, part.to_bits(), (1.0 - (-part).exp()).to_bits(), (step / spans.max(1e-4)).min(4.0).to_bits(), if hops { fresh as u32 } else { 2 }];
    let Some(turns) = turns() else { return };
    let ways = ways(lack, whole, step, size).map(f32::to_bits);
    // (What lies in new memory nobody knows.)
    let new = LAST.lock().replace((whole, size)).is_none();
    let w: Vec<u32> = w.into_iter().chain([turns.address as u32, (turns.address >> 32) as u32]).collect();
    drop(l);
    c.along(p.code, move |c| {
        // (These commands come again for the pictures behind the frame, which are told theirs beside: `for_a_picture`.)
        c.buffers(Access::Compute, Access::CopyTo);
        c.barriers();
        if new {
            c.write_buffer(turns, 0, &[0]);
        }
        c.write_buffer(turns, 4, &ways);
        c.buffers(Access::CopyTo, Access::Compute);
        c.barriers();
        if fresh {
            // (Nothing is in them, or something old: they only have to be there.)
            if let Some(s) = SPEEDS.lock().as_ref().filter(|s| s.slots.first == first) {
                s.images.iter().for_each(|i| c.image(i, Access::Nothing, Access::Compute));
                c.barriers();
            }
        }
        c.compute(program, &w, w[4].div_ceil(8), w[5].div_ceil(8), 1);
    });
}
