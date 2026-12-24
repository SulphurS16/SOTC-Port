//! The rays, and what becomes of them.

use crate::{Built, Uploads, program, two};
use gpu::{Access, Commands, Format, Gpu, IDENTITY, Image, ImageDesc, ImageKind, Pipeline, Query, View, ViewDesc, ViewKind, usage};

/// Bytes of what says how a picture is seen (`Camera` in `shaders/common.glsl`), which a program of the caller's writes on the device.
pub const CAMERA: u64 = 160;

/// What is wanted of a frame.
#[derive(Clone, Copy, Debug)]
pub struct Want {
    pub size: (u32, u32),
    /// The address of its `Camera`, written by the time the rays go.
    pub camera: u64,
    /// Places in the table, to be read by programs now: the depth, and the picture's normals (whole numbers, `normal_at` in `shaders/common.glsl`).
    pub depth: u32,
    pub normals: u32,
    /// The depth where nothing is.
    pub none: f32,
    /// At every pixel (1), or at every second one across and down (2).
    pub every: u32,
    /// Occlusion: the rays of a point, and how far they go.
    pub rays: u32,
    pub reach: f32,
    /// Shadows of the light the camera names: the sine of half its width, and how far off things cast them.
    pub width: f32,
    pub far: f32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Shadows,
    /// (Asks for the picture's normals.)
    Occlusion,
}
/// Where a result goes: an image programs can write now (its place in the table), and its size.
#[derive(Clone, Copy, Debug)]
pub struct To {
    pub image: u32,
    pub size: (u32, u32),
    /// The occlusion to this power, to be as strong as the engine's own.
    pub power: f32,
}

/// Milliseconds of the device, of frames some time ago: the triangles made ready, the rays and filters of the shadows, those of the occlusion.
#[derive(Clone, Copy, Debug, Default)]
pub struct Times {
    pub trees: f32,
    pub shadows: [f32; 2],
    pub occlusion: [f32; 2],
}

struct Picture {
    _image: Image,
    _view: View,
    slots: gpu::Slots,
}
impl Picture {
    fn at(&self) -> u32 {
        self.slots.first
    }
}

/// Values at every pixel or every second one, put together over frames.
struct Channel {
    every: u32,
    now: Picture,
    past: [Picture; 2],
    far: [Picture; 2],
    work: Picture,
    done: Picture,
    /// Whether `past` holds the last frame's.
    holds: bool,
    /// The numbers of the frame it was last worked out for.
    frame: u64,
}

pub struct Light {
    gpu: &'static Gpu,
    ao: Pipeline,
    /// For development: whether the triangles lie where the picture shows them, in place of the occlusion.
    check: Option<Pipeline>,
    pub checks: bool,
    shadow: Pipeline,
    gather: Pipeline,
    blur: Pipeline,
    put: Pipeline,
    uploads: Uploads,
    occlusion: Option<Channel>,
    shadows: Option<Channel>,
    size: (u32, u32),
    number: u32,
    /// The last results are a picture's between two frames.
    between: bool,
    /// Pairs of the device's times under way, and what lies between them (`Times`, in order).
    asked: std::collections::VecDeque<(usize, u32, u32)>,
    pub times: Times,
}

impl Drop for Light {
    fn drop(&mut self) {
        self.asked.iter().for_each(|q| [q.1, q.2].iter().for_each(|q| self.gpu.forget(Query::Time, *q)));
    }
}

impl Light {
    pub fn new(gpu: &'static Gpu) -> Result<Light, String> {
        Ok(Light {
            gpu,
            ao: program(gpu, include_bytes!("../shaders/ao.comp.spv"))?,
            check: None,
            checks: false,
            shadow: program(gpu, include_bytes!("../shaders/shadow.comp.spv"))?,
            gather: program(gpu, include_bytes!("../shaders/gather.comp.spv"))?,
            blur: program(gpu, include_bytes!("../shaders/blur.comp.spv"))?,
            put: program(gpu, include_bytes!("../shaders/put.comp.spv"))?,
            uploads: Uploads::new(gpu),
            occlusion: None,
            shadows: None,
            size: (0, 0),
            number: 0,
            between: false,
            asked: Default::default(),
            times: Times::default(),
        })
    }

    fn picture(&self, c: &mut Commands, format: u8, every: u32) -> Result<Picture, String> {
        let (w, h) = (self.size.0.div_ceil(every), self.size.1.div_ceil(every));
        let image = self.gpu.image(&ImageDesc { kind: ImageKind::D2, format: Format(format), width: w, height: h, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::STORAGE, cube: false })?;
        let view = self.gpu.view(&image, &ViewDesc { kind: ViewKind::D2, format: Format(format), mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: IDENTITY, usage: usage::STORAGE })?;
        let slots = self.gpu.slots(1)?;
        self.gpu.put(&[(slots.first, &view, true)]);
        c.image(&image, Access::Nothing, Access::Storage);
        Ok(Picture { _image: image, _view: view, slots })
    }
    fn channel(&self, c: &mut Commands, every: u32) -> Result<Channel, String> {
        const RG16: u8 = 34;
        const R32: u8 = 41;
        let mut p = |f| self.picture(c, f, every);
        Ok(Channel { every, now: p(RG16)?, past: [p(RG16)?, p(RG16)?], far: [p(R32)?, p(R32)?], work: p(RG16)?, done: p(RG16)?, holds: false, frame: 0 })
    }

    /// A new frame: reads the times that have come.
    pub fn begin(&mut self) {
        self.uploads.turn();
        self.number = self.number.wrapping_add(1);
        while let Some((what, a, b)) = self.asked.front().copied() {
            let Some(end) = self.gpu.answer(Query::Time, b) else { break };
            self.asked.pop_front();
            let start = self.gpu.answer(Query::Time, a).unwrap_or(end);
            let ms = (end.saturating_sub(start) as f64 * self.gpu.caps.timestamps_ns / 1e6) as f32;
            let t = &mut self.times;
            let x = match what {
                0 => &mut t.trees,
                1 | 2 => &mut t.shadows[what - 1],
                _ => &mut t.occlusion[(what - 3) & 1],
            };
            *x = if *x == 0.0 { ms } else { *x + (ms - *x) * 0.05 };
        }
    }
    /// What `f` records takes the device so long (`Times`, by its place there).
    pub fn timed<T>(&mut self, c: &mut Commands, what: usize, f: impl FnOnce(&mut Light, &mut Commands) -> T) -> T {
        let Some(a) = self.gpu.query(Query::Time) else { return f(self, c) };
        c.note_time(a);
        let r = f(self, c);
        match self.gpu.query(Query::Time) {
            Some(b) => {
                c.note_time(b);
                self.asked.push_back((what, a, b));
            }
            // (Asked and never told: taken again once the device is past it.)
            None => self.gpu.forget(Query::Time, a),
        }
        r
    }

    /// Sends the rays and works out one kind. The result waits for `put`. `between`: for a picture between the last frame and the next, what the frame found is seen
    /// from there (its `Camera` leads back to the frame), rays are sent only where it showed something else, and what is held for the next frame stays the frame's.
    pub fn trace(&mut self, c: &mut Commands, scene: &Built, kind: Kind, w: &Want, between: bool) -> Result<(), String> {
        self.between = between;
        if self.size != w.size {
            if between {
                return Err("the frame had another size".into());
            }
            self.size = w.size;
            (self.occlusion, self.shadows) = (None, None);
        }
        let mut h = if kind == Kind::Shadows { self.shadows.take() } else { self.occlusion.take() }.filter(|h| h.every == w.every);
        if h.is_none() {
            h = Some(self.channel(c, w.every)?);
        }
        let mut h = h.unwrap();
        if between && !h.holds {
            return Err("the frame held nothing for it".into());
        }
        let b = f32::to_bits;
        let (camera, tree) = (two(w.camera), two(scene.tree));
        h.frame = self.uploads.words(&[
            camera[0], camera[1], tree[0], tree[1], w.size.0, w.size.1, w.depth, w.normals, b(w.none), self.number & 0xFFFF, w.rays, b(w.reach), b(w.width), b(w.far), between as u32, 0,
        ])?;
        let frame = two(h.frame);
        let (x, y) = (w.size.0.div_ceil(h.every).div_ceil(8), w.size.1.div_ceil(h.every).div_ceil(8));
        c.buffers(Access::Work, Access::Storage);
        c.barriers();
        let first = if kind == Kind::Shadows { 1 } else { 3 };
        if self.checks && self.check.is_none() {
            self.check = Some(program(self.gpu, include_bytes!("../shaders/check.comp.spv"))?);
        }
        self.timed(c, first, |l, c| {
            if kind == Kind::Shadows {
                c.compute(&l.shadow, &[frame[0], frame[1], h.now.at(), h.far[0].at()], x, y, 1);
            } else {
                c.compute(l.check.as_ref().filter(|_| l.checks).unwrap_or(&l.ao), &[frame[0], frame[1], h.now.at(), h.every, h.far[0].at()], x, y, 1);
            }
            c.buffers(Access::Storage, Access::Storage);
            c.barriers();
        });
        self.timed(c, first + 1, |l, c| {
            let (shadows, most) = if kind == Kind::Shadows { (1, 12) } else { (0, 32) };
            c.compute(&l.gather, &[frame[0], frame[1], h.now.at(), h.past[0].at(), h.past[1].at(), h.far[0].at(), h.far[1].at(), h.every, most, !h.holds as u32], x, y, 1);
            for (across, down) in [(1u32, 0u32), (0, 1)] {
                c.buffers(Access::Storage, Access::Storage);
                c.barriers();
                let (from, beside, to) = if across == 1 { (&h.past[1], &h.now, &h.work) } else { (&h.work, &h.work, &h.done) };
                c.compute(&l.blur, &[frame[0], frame[1], from.at(), h.past[1].at(), beside.at(), to.at(), h.far[1].at(), h.every, across, down, shadows], x, y, 1);
            }
            c.buffers(Access::Storage, Access::Storage);
            c.barriers();
        });
        if !between {
            h.past.swap(0, 1);
            h.far.swap(0, 1);
            h.holds = true;
        }
        if kind == Kind::Shadows { self.shadows = Some(h) } else { self.occlusion = Some(h) }
        Ok(())
    }

    /// Nothing was done for a frame: what is held is out of date.
    pub fn skip(&mut self) {
        self.occlusion.iter_mut().chain(&mut self.shadows).for_each(|h| h.holds = false);
    }

    /// The occlusion into an image's fourth channel, or the shadows into its first, where they are darker than what is there.
    pub fn put(&mut self, c: &mut Commands, kind: Kind, to: &To) {
        let shadows = kind == Kind::Shadows;
        let Some(h) = (if shadows { &self.shadows } else { &self.occlusion }) else { return };
        let f = two(h.frame);
        // (Swapped after a frame: what `far[0]` holds then is this frame's.)
        let far = &h.far[self.between as usize];
        let from = if self.checks && !shadows { &h.now } else { &h.done };
        c.compute(&self.put, &[f[0], f[1], from.at(), h.now.at(), far.at(), h.every, to.size.0, to.size.1, to.image, shadows as u32, self.checks as u32, to.power.to_bits()], to.size.0.div_ceil(8), to.size.1.div_ceil(8), 1);
        c.buffers(Access::Storage, Access::Work);
        c.barriers();
    }
}
