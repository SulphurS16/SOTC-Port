//! Which levels of textures the programs would like (`shaders::Options::wishes`): a word for each entry of the card's table of images, the lowest of what a few of each frame's
//! pixels wrote there. Every few frames the list goes where the processor can read it, and begins anew.
//!
//! The console's card counts such things by itself, and the game loads its textures by it. (Until 2026-12-24 every texture passed for wanted whole: more than fits in large
//! places, so that textures went and came without end, 150 MB a second read again and again standing still.)

use crate::space::Space;
use gpu::{Access, Buffer, Commands, Gpu};
use parking_lot::Mutex;

/// So many frames between two looks: by then nearly every square of 16 points has had its turn.
pub const EVERY: u64 = 4;
/// What a word has that nobody wrote.
const NOTHING: u32 = u32::MAX;
/// Where the wishes begin: which meshes are read stands before them (`still`).
const HEAT: u64 = shaders::HEAT_BYTES as u64;

pub struct Wishes {
    list: Buffer,
    /// Programs say which buffers they read (`shaders::Options::heat`).
    heat: bool,
    back: [Buffer; 3],
    entries: u32,
    /// Nobody writes (to see what it costs): the last answers stay.
    pub paused: std::sync::atomic::AtomicBool,
    state: Mutex<State>,
}
#[derive(Default)]
struct State {
    frame: u64,
    /// The last look's number (the card writes it behind the list, when that is there), each list's, and the last one read.
    number: u32,
    of: [u32; 3],
    read: u32,
    /// The last look's list of what was read that was taken (`heat`).
    felt: u32,
}

/// Whether programs write their wishes down: every desktop card can. (`SOTC_WISHES=0`: they don't.)
pub fn asked(g: &Gpu) -> bool {
    g.caps.stores && !std::env::var("SOTC_WISHES").is_ok_and(|v| v == "0")
}

impl Wishes {
    /// None: nobody writes any (`asked`), or no memory.
    pub fn new(g: &'static Gpu, heat: bool) -> Option<Wishes> {
        if !asked(g) {
            return None;
        }
        let n = HEAT + g.table_size() as u64 * 4;
        let back = || g.readback_buffer(n + 16).ok();
        Some(Wishes { list: g.buffer(n).ok()?, heat, back: [back()?, back()?, back()?], entries: g.table_size(), paused: Default::default(), state: Mutex::default() })
    }

    pub(crate) fn address(&self) -> u64 {
        self.list.address + HEAT
    }

    /// Between two frames' lists: other pixels' turn, and now and then what was written goes to the processor.
    pub(crate) fn turn(&self, space: &Space, c: &mut Commands) {
        let mut s = self.state.lock();
        if self.paused.load(std::sync::atomic::Ordering::Relaxed) {
            space.set_wishes(self.address(), u32::MAX);
            return;
        }
        s.frame += 1;
        // (A number that has nothing in common with 64: all have their turn once in 64 frames, far ones after each other.)
        space.set_wishes(self.address(), (s.frame * 37 % 64) as u32);
        if s.frame % EVERY != 1 {
            return;
        }
        let n = HEAT + self.entries as u64 * 4;
        c.buffers(Access::All, Access::CopyFrom);
        c.buffers(Access::All, Access::CopyTo);
        c.barriers();
        // (The first time there is nothing in it yet.)
        if s.frame > 1 {
            s.number += 1;
            let k = s.number as usize % 3;
            s.of[k] = s.number;
            c.copy_buffer(&self.list, 0, &self.back[k], 0, n);
            c.buffers(Access::CopyFrom, Access::CopyTo);
            c.buffers(Access::CopyTo, Access::CopyTo);
            // (`newest` takes the list as soon as it finds the number: the processor is named too, or it might find the number first.)
            c.buffers(Access::CopyTo, Access::Host);
            c.barriers();
            c.write_buffer(&self.back[k], n, &[s.number]);
        }
        c.fill_buffer(&self.list, 0, n, NOTHING);
        c.buffers(Access::CopyTo, Access::All);
        c.barriers();
    }

    /// The newest list there is, once: for each entry the level it would like, counted from its own (`None`: nobody asked).
    pub fn newest(&self) -> Option<Lowest<'_>> {
        let mut s = self.state.lock();
        let k = self.after(&s, s.read)?;
        s.read = s.of[k];
        // SAFETY: the list is there (the number behind it), and stays until two more were made.
        Some(Lowest(unsafe { std::slice::from_raw_parts((self.back[k].ptr() as *const u32).add(HEAT as usize / 4), self.entries as usize) }))
    }
    /// The newest list there is of which meshes were read, once: a word for each one's number, zero where a program read it since the look before.
    pub fn heat(&self) -> Option<&[u32]> {
        let mut s = self.state.lock();
        let k = self.after(&s, s.felt).filter(|_| self.heat)?;
        s.felt = s.of[k];
        // SAFETY: as in `newest`.
        Some(unsafe { std::slice::from_raw_parts(self.back[k].ptr() as *const u32, shaders::HEAT_WORDS as usize) })
    }
    /// The newest look that is there, if it came after number `read`.
    fn after(&self, s: &State, read: u32) -> Option<usize> {
        let n = HEAT as usize / 4 + self.entries as usize;
        (0..3)
            .filter(|&k| {
                // SAFETY: mapped; the card writes this word whole, behind the list.
                let at = unsafe { (self.back[k].ptr() as *const u32).add(n).read_volatile() };
                s.of[k] > read && at == s.of[k]
            })
            .max_by_key(|&k| s.of[k])
    }
}

pub struct Lowest<'a>(&'a [u32]);
impl Lowest<'_> {
    /// The finest level wished for of a texture whose entries begin at `first`, one for each of its `levels`: counted from its largest, below zero where it could be larger still.
    pub fn of(&self, first: u32, levels: u32) -> Option<f32> {
        let l = self.0.get(first as usize..(first + levels) as usize)?;
        l.iter().enumerate().filter(|(_, w)| **w != NOTHING).map(|(k, w)| k as f32 + *w as f32 / shaders::WISH_STEPS - shaders::WISH_ABOVE).reduce(f32::min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowest_of_a_textures_entries() {
        let mut l = vec![NOTHING; 32];
        // Ten entries of a texture whose third level is its largest now: looked at at that and a level and a half further, and one that would like a larger one.
        l[4 + 2] = ((1.5 + shaders::WISH_ABOVE) * shaders::WISH_STEPS) as u32;
        assert_eq!(Lowest(&l).of(4, 10), Some(3.5));
        l[4 + 3] = ((-2.0 + shaders::WISH_ABOVE) * shaders::WISH_STEPS) as u32;
        assert_eq!(Lowest(&l).of(4, 10), Some(1.0));
        assert_eq!((Lowest(&l).of(14, 10), Lowest(&l).of(30, 10)), (None, None));
    }
}
