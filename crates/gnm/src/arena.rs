//! Video memory for the game's buffers: addresses of their own, which only the card can follow. Each stretch of 256 MiB has a
//! window of its own among the game's addresses (`space`), so programs find it as they find the rest.

use crate::space::Space;
use gpu::{Access, Buffer, Commands, Gpu};
use parking_lot::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

/// The first window, and how many there may be (the game's own addresses end far below).
const FIRST: u64 = 0x30;
const WINDOWS: u64 = 16;
pub const START: u64 = FIRST << 32;
pub const END: u64 = (FIRST + WINDOWS) << 32;
const STRETCH: u64 = 256 << 20;
/// Blocks begin at multiples of this: what programs want of constants, textures' descriptions and whole cache lines.
const ALIGN: u64 = 64;
/// Frames a block given back is kept for.
const KEPT: u64 = 4;
/// Staging memory is taken in pieces of this size.
const PIECE: u64 = 16 << 20;

#[derive(Default)]
struct Blocks {
    /// How many stretches there are.
    stretches: u64,
    /// Free room by address, and by size and address.
    holes: BTreeMap<u64, u64>,
    sizes: std::collections::BTreeSet<(u64, u64)>,
    taken: BTreeMap<u64, u64>,
    gone: VecDeque<(u64, u64)>,
    frame: u64,
    used: u64,
}

impl Blocks {
    fn hole(&mut self, at: u64, n: u64) {
        self.holes.insert(at, n);
        self.sizes.insert((n, at));
    }
    fn unhole(&mut self, at: u64) -> u64 {
        let n = self.holes.remove(&at).unwrap();
        self.sizes.remove(&(n, at));
        n
    }
    fn give(&mut self, at: u64) {
        let Some(n) = self.taken.remove(&at) else { return };
        self.used -= n;
        let (mut a, mut n) = (at, n);
        if let Some((&b, &m)) = self.holes.range(..a).next_back() {
            if b + m == a {
                self.unhole(b);
                (a, n) = (b, n + m);
            }
        }
        if self.holes.contains_key(&(a + n)) {
            n += self.unhole(a + n);
        }
        self.hole(a, n);
    }
}

enum Work {
    Copy { from: Arc<Buffer>, at: u64, to: u64, n: u64 },
    Zero { to: u64, n: u64 },
}

pub struct Arena {
    g: &'static Gpu,
    blocks: Mutex<Blocks>,
    /// The piece of staging memory in use and how far it is.
    staging: Mutex<Option<(Arc<Buffer>, u64)>>,
    waiting: Mutex<Vec<Work>>,
}

impl Arena {
    pub fn new(g: &'static Gpu) -> Arena {
        Arena { g, blocks: Mutex::default(), staging: Mutex::new(None), waiting: Mutex::default() }
    }

    pub fn has(&self, address: u64) -> bool {
        (START..END).contains(&address)
    }

    /// Room for `n` bytes; None: there is none (the caller keeps its buffer where it was).
    pub fn take(&self, space: &Space, n: u64) -> Option<u64> {
        let n = n.max(1).next_multiple_of(ALIGN);
        if n > STRETCH {
            return None;
        }
        let mut b = self.blocks.lock();
        let found = b.sizes.range((n, 0)..).next().map(|x| x.1);
        let at = match found {
            Some(a) => a,
            None => {
                if b.stretches == WINDOWS {
                    return None;
                }
                let base = START + (b.stretches << 32);
                match self.g.buffer(STRETCH) {
                    Ok(x) => space.add(base, x, crate::space::Twin::No),
                    Err(e) => {
                        gpu::say(1, &format!("no more video memory for the game's buffers: {e}"));
                        return None;
                    }
                }
                b.stretches += 1;
                b.hole(base, STRETCH);
                base
            }
        };
        let have = b.unhole(at);
        if have > n {
            b.hole(at + n, have - n);
        }
        b.taken.insert(at, n);
        b.used += n;
        Some(at)
    }

    /// The game gave a block back; lists of the last frames may still read it.
    pub fn give(&self, address: u64) {
        let mut b = self.blocks.lock();
        let f = b.frame;
        b.gone.push_back((f, address));
    }

    pub fn frame(&self) {
        let mut b = self.blocks.lock();
        b.frame += 1;
        while b.gone.front().is_some_and(|x| x.0 + KEPT <= b.frame) {
            let a = b.gone.pop_front().unwrap().1;
            b.give(a);
        }
    }

    /// Bytes in use, and taken from the card.
    pub fn used(&self) -> (u64, u64) {
        let b = self.blocks.lock();
        (b.used, b.stretches * STRETCH)
    }

    /// Fills a block with data, before the next lists.
    pub fn put(&self, address: u64, data: &[u8]) -> Result<(), String> {
        let n = data.len() as u64;
        if n == 0 {
            return Ok(());
        }
        let (b, at) = {
            let mut s = self.staging.lock();
            match &mut *s {
                Some((b, at)) if *at + n <= b.size => {
                    let r = (b.clone(), *at);
                    *at = (*at + n).next_multiple_of(16);
                    r
                }
                _ => {
                    let b = Arc::new(self.g.staging_buffer(n.max(PIECE))?);
                    *s = Some((b.clone(), n.next_multiple_of(16)));
                    (b, 0)
                }
            }
        };
        // SAFETY: this part of the mapped buffer is ours alone; it is copied from only once this is done.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), b.ptr().add(at as usize), n as usize) };
        self.waiting.lock().push(Work::Copy { from: b, at, to: address, n });
        Ok(())
    }
    pub fn zero(&self, address: u64, n: u64) {
        self.waiting.lock().push(Work::Zero { to: address, n: n.next_multiple_of(4) });
    }

    pub(crate) fn is_waiting(&self) -> bool {
        !self.waiting.lock().is_empty()
    }
    /// Records what waits.
    pub(crate) fn work(&self, space: &Space, c: &mut Commands) {
        let l = std::mem::take(&mut *self.waiting.lock());
        if l.is_empty() {
            return;
        }
        c.buffers(Access::All, Access::CopyTo);
        c.barriers();
        for w in &l {
            match w {
                Work::Copy { from, at, to, n } => {
                    if let Some((b, o)) = space.find(*to) {
                        c.copy_buffer(from, *at, b, o, *n);
                    }
                }
                Work::Zero { to, n } => {
                    if let Some((b, o)) = space.find(*to) {
                        c.fill_buffer(b, o, *n, 0);
                    }
                }
            }
        }
        c.buffers(Access::CopyTo, Access::All);
        // (The piece begun goes on being filled: what is copied now lies before what comes next.)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn holes_join_again() {
        let mut b = Blocks::default();
        b.hole(0, 1024);
        for (a, n) in [(0u64, 256u64), (256, 256), (512, 512)] {
            let h = b.unhole(a);
            if h > n {
                b.hole(a + n, h - n);
            }
            b.taken.insert(a, n);
            b.used += n;
        }
        assert!(b.holes.is_empty());
        for a in [256, 0, 512] {
            b.give(a);
        }
        assert_eq!((b.holes.get(&0), b.holes.len(), b.used), (Some(&1024), 1, 0));
    }
}
