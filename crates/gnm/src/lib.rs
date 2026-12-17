//! Sony's graphics calls (Gnm) answered natively: the console's descriptions read, the game's memory seen by the card,
//! textures and programs made from what the game loads, its lists recorded as commands of ours.
//!
//! Nothing here knows a game: where its calls come from and what its own objects look like is the port's part.

pub mod arena;
pub mod context;
pub mod frames;
pub mod programs;
pub mod sharp;
pub mod space;
pub mod textures;
pub mod tiling;
pub mod trail;
pub mod watch;

pub use context::{Context, Counts, Slot};
pub use gpu;
pub use shaders;

use gpu::{Gpu, Semaphore, Submission};

/// What every list shares.
pub struct Core {
    pub g: &'static Gpu,
    pub space: space::Space,
    pub textures: textures::Textures,
    pub arena: arena::Arena,
    frames: std::sync::OnceLock<frames::Frames>,
    before: std::sync::OnceLock<fn()>,
    pub programs: &'static programs::Programs,
}

impl Core {
    /// `kept`: windows (4 GiB of addresses each) the game's own memory will take.
    pub fn new(g: &'static Gpu, kept: std::ops::RangeInclusive<usize>) -> Result<&'static Core, String> {
        trail::start(g);
        Ok(Box::leak(Box::new(Core {
            g,
            space: space::Space::new(g, kept)?,
            textures: textures::Textures::new(g),
            arena: arena::Arena::new(g),
            frames: Default::default(),
            before: Default::default(),
            programs: programs::Programs::new(g),
        })))
    }

    /// Memory for what each frame tells the card, `size` bytes a frame.
    pub fn start_frames(&self, size: u64) {
        self.frames.get_or_init(|| frames::Frames::new(self.g, &self.space, size));
    }
    #[inline]
    pub fn frames(&self) -> Option<&frames::Frames> {
        self.frames.get()
    }
    /// What to do before lists are handed over: the game's side brings the card's copies of its memory up to date.
    pub fn before(&self, f: fn()) {
        self.before.set(f).ok();
    }

    /// What has to be on the card before the next lists: buffers' data, textures made ready, pixels.
    fn work(&self) -> Option<Submission> {
        if let Some(f) = self.before.get() {
            f();
        }
        if !self.arena.is_waiting() && !self.textures.is_waiting() {
            return None;
        }
        let mut c = match self.g.commands() {
            Ok(c) => c,
            Err(e) => {
                gpu::say(2, &format!("recording uploads: {e}"));
                return None;
            }
        };
        self.arena.work(&self.space, &mut c);
        self.textures.work(&mut c);
        Some(c.finish())
    }

    /// A frame has ended: what was given back long enough ago goes.
    pub fn frame(&self) {
        self.textures.frame();
        self.arena.frame();
        self.g.collect();
    }

    /// Submits lists, in front of them the work that waits. Returns the submission's number (0: it failed).
    pub fn submit(&self, mut l: Vec<Submission>, wait: &[Semaphore], signal: Option<Semaphore>) -> u64 {
        if let Some(w) = self.work() {
            l.insert(0, w);
        }
        if l.is_empty() && wait.is_empty() && signal.is_none() {
            return 0;
        }
        self.g.submit(l, wait, signal).unwrap_or_else(|e| {
            gpu::say(2, &e);
            0
        })
    }
}
