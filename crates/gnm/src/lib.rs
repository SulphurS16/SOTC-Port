//! Sony's graphics calls (Gnm) answered natively: the console's descriptions read, the game's memory seen by the card,
//! textures and programs made from what the game loads, its lists recorded as commands of ours.
//!
//! Nothing here knows a game: where its calls come from and what its own objects look like is the port's part.

pub mod arena;
pub mod context;
pub mod crew;
pub mod frames;
pub mod generated;
pub mod order;
pub mod programs;
pub mod sharp;
pub mod space;
pub mod tape;
pub mod textures;
pub mod tiling;
pub mod trail;
pub mod translations;
pub mod watch;

pub use context::{Context, Counts, Slot};
pub use gpu;
pub use shaders;

use gpu::{Gpu, Semaphore};

/// What every list shares.
pub struct Core {
    pub g: &'static Gpu,
    pub space: space::Space,
    pub textures: textures::Textures,
    pub arena: arena::Arena,
    frames: std::sync::OnceLock<frames::Frames>,
    /// Threads that make commands of the lists.
    crew: crew::Crew,
    /// What the game's copy programs put where, for the order of compute work.
    pub copies: parking_lot::Mutex<order::Copies>,
    scratch: parking_lot::Mutex<order::Scratch>,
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
            copies: Default::default(),
            scratch: Default::default(),
            tapes: Default::default(),
            programs: programs::Programs::new(g),
        })))
    }

    /// Memory for what each frame tells the card: bytes a frame for small pieces and for large ones. `avoid` keeps the system
    /// from choosing addresses of a window of 4 GiB, by its number, until this is done.
    pub fn start_frames(&self, small: u64, large: u64, avoid: &dyn Fn(u64)) {
        self.frames.get_or_init(|| {
            // (`SOTC_CARD_RING=0`: those pieces among the large ones, as before 2026-12-23.)
            let card = self.arena.take(&self.space, frames::CARD * 2).filter(|_| std::env::var("SOTC_CARD_RING").map_or(true, |v| v != "0"));
            frames::Frames::new(self.g, &self.space, small, large, avoid, card)
        });
    }
    #[inline]
    pub fn frames(&self) -> Option<&frames::Frames> {
        self.frames.get()
    }
    /// What waits to be on the card before the next lists, taken now: buffers' data, textures made ready, pixels.
    pub fn uploads(&self) -> Uploads {
        Uploads { frame: self.frames().map(|f| f.copies()).unwrap_or_default(), buffers: self.arena.take_work(), textures: self.textures.take_work() }
    }

    /// Commands of a whole frame: its uploads, then its lists in their order (`last`: the one that came with the flip); in pieces for
    /// the card's queues, the last of them the first queue's.
    pub fn build(&self, u: Uploads, f: tape::Frame, last: Option<tape::Tape>) -> Vec<tape::Piece> {
        let mut out = vec![];
        if !u.frame.is_empty() || !u.buffers.is_empty() || !u.textures.is_empty() {
            match self.g.commands() {
                Ok(mut c) => {
                    if let Some(f) = self.frames() {
                        c.buffers(gpu::Access::All, gpu::Access::CopyTo);
                        c.barriers();
                        f.copy(&mut c, &u.frame);
                        c.buffers(gpu::Access::CopyTo, gpu::Access::Work);
                    }
                    self.arena.work(&self.space, &mut c, &u.buffers);
                    self.textures.work(&mut c, u.textures);
                    // (Draws' arguments may be among what was copied; named once, behind all of it: `Access::Arguments`.)
                    c.buffers(gpu::Access::CopyTo, gpu::Access::Work);
                    c.buffers(gpu::Access::CopyTo, gpu::Access::Arguments);
                    out.push(c.finish());
                }
                Err(e) => gpu::say(2, &format!("recording uploads: {e}")),
            }
        }
        let (mut l, lists) = f.finish(self, last);
        // (The first piece is always the first queue's: jobs beside it begin after the frame's first cut at the earliest.)
        l[0].commands.splice(0..0, out);
        let mut t = self.tapes.lock();
        for mut x in lists {
            x.clear();
            t.push(x);
        }
        l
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
    pub fn submit(&self, l: Vec<tape::Piece>, wait: &[Semaphore], signal: Option<Semaphore>) -> u64 {
        if l.iter().all(|p| p.commands.is_empty()) && wait.is_empty() && signal.is_none() {
            return 0;
        }
        self.g.submit_pieces(l.into_iter().map(|p| (p.queue, p.commands, p.after)).collect(), wait, signal).unwrap_or_else(|e| {
            gpu::say(2, &e);
            0
        })
    }
}

/// Data on its way to the card (`Core::uploads`).
pub struct Uploads {
    /// Places in the memory for what changes each frame (in its large part?, place, bytes).
    frame: Vec<(bool, u64, u64)>,
    buffers: Vec<arena::Work>,
    textures: textures::Waiting,
}
