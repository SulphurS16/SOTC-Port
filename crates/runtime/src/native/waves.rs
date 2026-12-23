//! The water's waves in the pictures between two frames (docs/native/ENGINE.md, "The water's surface").
//!
//! The game moves the waves on at a frame's end: a frame is drawn with those of the frame before, and when it is done the maps hold what the next one will be
//! drawn with. So nothing about a picture between is guessed: the maps a frame is drawn with are put aside before its first command, a picture gets a mix of
//! those and the new ones, as far as it is on its way, and behind the last the new ones are put back.

use super::core;
use gnm::gpu::{Access, Commands, Gpu, IDENTITY, Image, ImageDesc, Pipeline, Region, Slots, Submission, View, ViewDesc, ViewKind, usage};
use gnm::textures::Texture;
use std::sync::Arc;

/// The maps, as the engine names them: the waves, and their foam.
const NAMES: [&str; 2] = ["WaterSim_VisState", "WaterSim_VisState2"];
/// (`native waves off|on`, to compare: with it off the pictures between show the next frame's waves.)
pub static OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// New ones are looked for once in so many frames.
const LOOK: u64 = 60;

/// A level of a map, in an image of ours.
struct Level {
    image: Image,
    _view: View,
    slot: Slots,
    size: (u32, u32),
}
impl Level {
    fn new(g: &'static Gpu, like: &ImageDesc, mip: u32) -> Result<Level, String> {
        let size = ((like.width >> mip).max(1), (like.height >> mip).max(1));
        let d = ImageDesc { width: size.0, height: size.1, mips: 1, usage: usage::SAMPLED, ..*like };
        let image = g.image(&d)?;
        let view = g.view(&image, &ViewDesc { kind: ViewKind::D2, format: d.format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: IDENTITY, usage: usage::SAMPLED })?;
        let slot = g.slots(1)?;
        g.put(&[(slot.first, &view, false)]);
        Ok(Level { image, _view: view, slot, size })
    }
}
struct Map {
    texture: Arc<Texture>,
    /// As the frame was drawn with; as the next will be.
    now: Vec<Level>,
    next: Vec<Level>,
    /// Whether each of the two was filled before.
    filled: [bool; 2],
}

#[derive(Default)]
pub struct Waves {
    maps: Vec<Map>,
    frames: u64,
    program: Option<Pipeline>,
}

fn copy(c: &mut Commands, from: &Image, a: u32, to: &Image, b: u32, size: (u32, u32)) {
    let r = |mip| Region { mip, layer: 0, layers: 1, offset: [0; 3], size: [size.0, size.1, 1] };
    c.copy_image(from, &r(a), to, &r(b));
}

impl Waves {
    /// Looks for the maps now and then, and whether those known are still there.
    fn look(&mut self) {
        let there = |t: &Texture| core().textures.whose(t.slots.first) == Arc::as_ptr(&t.image) as u64;
        self.maps.retain(|m| there(&m.texture));
        self.frames += 1;
        if self.frames % LOOK != 1 {
            return;
        }
        let g = core().g;
        core().textures.each(|_, t| {
            let d = t.image.desc;
            if !NAMES.contains(&t.name.as_str()) || d.usage & usage::STORAGE == 0 || d.layers != 1 || self.maps.iter().any(|m| Arc::ptr_eq(&m.texture, t)) || self.maps.len() >= 32 {
                return;
            }
            let levels = || (0..d.mips).map(|m| Level::new(g, &d, m)).collect::<Result<Vec<_>, _>>();
            match (levels(), levels()) {
                (Ok(now), Ok(next)) => self.maps.push(Map { texture: t.clone(), now, next, filled: [false; 2] }),
                (Err(e), _) | (_, Err(e)) => crate::warn!("native: between: {}: {e}", t.name),
            }
        });
    }

    /// Before a frame's first command: what it is drawn with put aside.
    pub fn keep(&mut self) -> Option<Submission> {
        self.look();
        if self.maps.is_empty() {
            return None;
        }
        let mut c = core().g.commands().ok()?;
        c.buffers(Access::Work, Access::CopyFrom);
        self.aside(&mut c, false);
        c.buffers(Access::CopyTo, Access::All);
        Some(c.finish())
    }
    fn aside(&mut self, c: &mut Commands, next: bool) {
        for m in &mut self.maps {
            let from = if std::mem::replace(&mut m.filled[next as usize], true) { Access::Work } else { Access::Nothing };
            for l in if next { &m.next } else { &m.now } {
                c.image(&l.image, from, Access::CopyTo);
            }
        }
        c.barriers();
        for m in &self.maps {
            for (k, l) in (if next { &m.next } else { &m.now }).iter().enumerate() {
                copy(c, &m.texture.image, k as u32, &l.image, 0, l.size);
            }
        }
    }

    /// For a picture a part `part` of the way to the next frame (the frame's `first` picture, or another). Between walls.
    pub fn mix(&mut self, c: &mut Commands, part: f32, first: bool) -> Result<(), String> {
        if self.maps.is_empty() {
            return Ok(());
        }
        let part = if OFF.load(std::sync::atomic::Ordering::Relaxed) { 1.0 } else { part };
        if self.program.is_none() {
            let words: Vec<u32> = include_bytes!("programs/waves.spv").chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            self.program = Some(core().g.compute(&core().g.module(&words)?, 0)?);
        }
        if first {
            self.aside(c, true);
            c.buffers(Access::CopyTo, Access::Compute);
            c.barriers();
        }
        let p = self.program.as_ref().unwrap();
        for m in &self.maps {
            for (k, (a, b)) in m.now.iter().zip(&m.next).enumerate() {
                c.compute(p, &[a.slot.first, b.slot.first, m.texture.slots.first + k as u32, part.to_bits(), a.size.0, a.size.1], a.size.0.div_ceil(8), a.size.1.div_ceil(8), 1);
            }
        }
        Ok(())
    }

    /// Behind the last picture: what the next frame is drawn with. Between walls.
    pub fn back(&self, c: &mut Commands) {
        for m in &self.maps {
            for (k, l) in m.next.iter().enumerate() {
                copy(c, &l.image, 0, &m.texture.image, k as u32, l.size);
            }
        }
    }

    pub fn count(&self) -> usize {
        self.maps.len()
    }
}
