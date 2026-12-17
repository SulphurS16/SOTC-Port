//! Sony's graphics calls (Gnm) answered natively: the console's descriptions read, the game's memory seen by the card,
//! textures and programs made from what the game loads, its lists recorded as commands of ours.
//!
//! Nothing here knows a game: where its calls come from and what its own objects look like is the port's part.

pub mod arena;
pub mod context;
pub mod crew;
pub mod frames;
pub mod programs;
pub mod sharp;
pub mod space;
pub mod tape;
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
    /// Threads that make commands of the lists.
    crew: crew::Crew,
    /// Lists that have been played, for their memory.
    tapes: parking_lot::Mutex<Vec<tape::Tape>>,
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
            // (The game's own threads keep five busy; a few are enough.)
            crew: crew::Crew::new(std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(6).clamp(1, 7)),
            tapes: Default::default(),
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
    /// What waits to be on the card before the next lists, taken now: buffers' data, textures made ready, pixels.
    pub fn uploads(&self) -> Uploads {
        Uploads { buffers: self.arena.take_work(), textures: self.textures.take_work() }
    }

    /// Commands of a whole frame: its uploads, then its lists in their order.
    pub fn build(&self, u: Uploads, lists: Vec<tape::Tape>) -> Vec<Submission> {
        let mut out = vec![];
        if !u.buffers.is_empty() || !u.textures.is_empty() {
            match self.g.commands() {
                Ok(mut c) => {
                    self.arena.work(&self.space, &mut c, &u.buffers);
                    self.textures.work(&mut c, u.textures);
                    out.push(c.finish());
                }
                Err(e) => gpu::say(2, &format!("recording uploads: {e}")),
            }
        }
        out.extend(tape::build(self.g, &self.crew, &lists));
        let mut t = self.tapes.lock();
        for mut l in lists {
            l.clear();
            t.push(l);
        }
        out
    }
    /// An empty list.
    pub(crate) fn tape(&self) -> tape::Tape {
        self.tapes.lock().pop().unwrap_or_default()
    }

    /// A frame has ended: what was given back long enough ago goes.
    pub fn frame(&self) {
        self.textures.frame();
        self.arena.frame();
        self.g.collect();
    }

    /// Submits commands. Returns the submission's number (0: it failed).
    pub fn submit(&self, l: Vec<Submission>, wait: &[Semaphore], signal: Option<Semaphore>) -> u64 {
        if l.is_empty() && wait.is_empty() && signal.is_none() {
            return 0;
        }
        self.g.submit(l, wait, signal).unwrap_or_else(|e| {
            gpu::say(2, &e);
            0
        })
    }
}

/// Data on its way to the card (`Core::uploads`).
pub struct Uploads {
    buffers: Vec<arena::Work>,
    textures: textures::Waiting,
}
