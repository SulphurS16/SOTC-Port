//! Sony's graphics calls (Gnm) answered natively: the console's descriptions read, the game's memory seen by the card,
//! textures and programs made from what the game loads, its lists recorded as commands of ours.
//!
//! Nothing here knows a game: where its calls come from and what its own objects look like is the port's part.

pub mod context;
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
    pub programs: &'static programs::Programs,
}

impl Core {
    pub fn new(g: &'static Gpu) -> Result<&'static Core, String> {
        trail::start(g);
        Ok(Box::leak(Box::new(Core { g, space: space::Space::new(g)?, textures: textures::Textures::new(g), programs: programs::Programs::new(g) })))
    }

    /// Submits lists, in front of them the textures' work that waits. Returns the submission's number (0: it failed).
    pub fn submit(&self, mut l: Vec<Submission>, wait: &[Semaphore], signal: Option<Semaphore>) -> u64 {
        if let Some(w) = self.textures.work() {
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
