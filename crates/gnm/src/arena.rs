//! Video memory for the game's buffers: addresses of their own, which only the card can follow. Each stretch of 256 MiB has a
//! window of its own among the game's addresses (`space`), so programs find it as they find the rest.

use crate::space::Space;
use crate::still::Still;
use gpu::{Access, Buffer, Commands, Gpu, Parts};
use parking_lot::{Mutex, RwLock, RwLockReadGuard};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

/// The first window, and how many there may be (the game's own addresses end far below).
const FIRST: u64 = 0x30;
const WINDOWS: u64 = 16;
pub const START: u64 = FIRST << 32;
pub const END: u64 = (FIRST + WINDOWS) << 32;
/// The last of them hold indices alone, so that draws of many meshes can share one index buffer.
const INDICES: u64 = 4;
const STRETCH: u64 = 256 << 20;
/// Blocks begin at multiples of this: what programs want of constants, textures' descriptions and whole cache lines.
const ALIGN: u64 = 64;
/// Frames a block given back is kept for.
const KEPT: u64 = 4;
/// Staging memory is taken in pieces of this size.
const PIECE: u64 = 16 << 20;
/// Blocks that never change and aren't larger may be tables, which the processor has to read too.
const TABLE: usize = 4 << 10;
/// Such blocks' words, by address.
pub type Kept = BTreeMap<u64, Box<[u32]>>;

#[derive(Default)]
pub(crate) struct Blocks {
    /// The first window, how many there may be, how many stretches there are.
    first: u64,
    windows: u64,
    stretches: u64,
    /// Free room by address, and by size and address.
    holes: BTreeMap<u64, u64>,
    sizes: std::collections::BTreeSet<(u64, u64)>,
    taken: BTreeMap<u64, u64>,
    gone: VecDeque<(u64, u64)>,
    frame: u64,
    used: u64,
    /// For each stretch what sees to its memory, where only what is taken has any.
    parts: Vec<Option<Arc<Parts>>>,
}

impl Blocks {
    /// Room for `n` bytes where there is any.
    pub(crate) fn take(&mut self, n: u64) -> Option<u64> {
        let at = self.sizes.range((n, 0)..).next()?.1;
        let have = self.unhole(at);
        if have > n {
            self.hole(at + n, have - n);
        }
        self.taken.insert(at, n);
        self.used += n;
        Some(at)
    }
    pub(crate) fn hole(&mut self, at: u64, n: u64) {
        self.holes.insert(at, n);
        self.sizes.insert((n, at));
    }
    fn unhole(&mut self, at: u64) -> u64 {
        let n = self.holes.remove(&at).unwrap();
        self.sizes.remove(&(n, at));
        n
    }
    pub(crate) fn give(&mut self, at: u64) {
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

/// Data for a block, on its way.
pub(crate) enum Work {
    Copy { from: Arc<Buffer>, at: u64, to: u64, n: u64 },
    Zero { to: u64, n: u64 },
}

pub struct Arena {
    g: &'static Gpu,
    /// Only what is taken has memory behind it (`Gpu::spread`): for cards with little.
    spread: bool,
    /// For everything, for indices.
    blocks: [Mutex<Blocks>; 2],
    /// The piece of staging memory in use and how far it is.
    staging: Mutex<Option<(Arc<Buffer>, u64)>>,
    waiting: Mutex<Vec<Work>>,
    kept: RwLock<Kept>,
    /// Meshes, on cards with little memory: they lie there or in the PC's.
    pub still: Option<Still>,
}

/// Shows the card a stretch of memory at `base`: whole, or (`spread`, where the device can) with memory only behind what is asked for later.
pub fn stretch(g: &'static Gpu, space: &Space, base: u64, bytes: u64, twin: crate::space::Twin, spread: bool) -> Result<Option<Arc<Parts>>, String> {
    if spread {
        match g.spread(bytes) {
            Ok(b) => {
                space.add(base, b, twin);
                return Ok(space.find(base).map(|(b, _)| g.parts(b)));
            }
            Err(e) => gpu::say(1, &format!("memory for the game's buffers comes in whole stretches: {e}")),
        }
    }
    space.add(base, g.buffer(bytes)?, twin);
    Ok(None)
}

impl Arena {
    pub fn new(g: &'static Gpu, spread: bool, still: Option<Still>) -> Arena {
        // (Two windows before those of the indices are the meshes'.)
        let general = if still.is_some() { (crate::still::START >> 32) - FIRST } else { WINDOWS - INDICES };
        Arena {
            g,
            spread,
            blocks: [(FIRST, general), (FIRST + WINDOWS - INDICES, INDICES)].map(|(first, windows)| Mutex::new(Blocks { first, windows, ..Default::default() })),
            staging: Mutex::new(None),
            waiting: Mutex::default(),
            kept: RwLock::default(),
            still,
        }
    }
    /// Those of an address's window, if it is a mesh's.
    fn mesh(&self, address: u64) -> Option<&Still> {
        self.still.as_ref().filter(|s| s.has(address))
    }

    /// Whether only what is taken has memory behind it.
    pub fn spread(&self) -> bool {
        self.spread
    }

    pub fn has(&self, address: u64) -> bool {
        (START..END).contains(&address)
    }

    /// Room for `n` bytes; None: there is none (the caller keeps its buffer where it was).
    pub fn take(&self, space: &Space, n: u64) -> Option<u64> {
        self.take_from(0, space, n)
    }
    /// The same for a mesh's data that never changes, but for indices.
    pub fn take_still(&self, space: &Space, n: u64) -> Option<u64> {
        self.still.as_ref().and_then(|s| s.take(n)).or_else(|| self.take(space, n))
    }
    /// The same for indices.
    pub fn take_indices(&self, space: &Space, n: u64) -> Option<u64> {
        self.take_from(1, space, n).or_else(|| self.take_from(0, space, n))
    }
    fn take_from(&self, part: usize, space: &Space, n: u64) -> Option<u64> {
        let n = n.max(1).next_multiple_of(ALIGN);
        if n > STRETCH {
            return None;
        }
        let mut b = self.blocks[part].lock();
        let found = b.sizes.range((n, 0)..).next().map(|x| x.1);
        let at = match found {
            Some(a) => a,
            None => {
                if b.stretches == b.windows {
                    return None;
                }
                let base = (b.first + b.stretches) << 32;
                match stretch(self.g, space, base, STRETCH, crate::space::Twin::No, self.spread) {
                    Ok(p) => b.parts.push(p),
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
        let parts = b.parts[((at >> 32) - b.first) as usize].clone();
        drop(b);
        if let Some(p) = parts {
            let o = at as u32 as u64;
            if let Err(e) = p.back(o, o + n) {
                gpu::say(1, &format!("no more video memory for the game's buffers: {e}"));
                self.blocks[part].lock().give(at);
                return None;
            }
        }
        Some(at)
    }

    /// The game gave a block back; lists of the last frames may still read it.
    pub fn give(&self, address: u64) {
        if let Some(s) = self.mesh(address) {
            return s.give(address);
        }
        let mut b = self.blocks[(address >> 32 >= FIRST + WINDOWS - INDICES) as usize].lock();
        let f = b.frame;
        b.gone.push_back((f, address));
    }

    pub fn frame(&self) {
        if let Some(s) = &self.still {
            let gone = s.frame();
            if !gone.is_empty() {
                let mut k = self.kept.write();
                gone.iter().for_each(|a| drop(k.remove(a)));
            }
        }
        for b in &self.blocks {
            let mut b = b.lock();
            b.frame += 1;
            while b.gone.front().is_some_and(|x| x.0 + KEPT <= b.frame) {
                let a = b.gone.pop_front().unwrap().1;
                if let (Some(n), Some(Some(p))) = (b.taken.get(&a), b.parts.get(((a >> 32) - b.first) as usize)) {
                    let o = a as u32 as u64;
                    p.let_go(o, o + n);
                }
                b.give(a);
                self.kept.write().remove(&a);
            }
        }
    }

    /// Bytes in use, and taken from the card.
    pub fn used(&self) -> (u64, u64) {
        self.blocks.iter().map(|b| b.lock()).fold((0, 0), |s, b| (s.0 + b.used, s.1 + b.parts.iter().map(|p| p.as_ref().map_or(STRETCH, |p| p.held())).sum::<u64>()))
    }

    /// How many blocks there are, and the memory they would need if only pieces of so many bytes that hold some of one had any.
    pub fn in_pieces(&self, grain: u64) -> (usize, u64) {
        let (mut n, mut pieces) = (0, std::collections::HashSet::new());
        for b in &self.blocks {
            let b = b.lock();
            n += b.taken.len();
            b.taken.iter().for_each(|(a, l)| pieces.extend(a / grain..(a + l).div_ceil(grain)));
        }
        (n, pieces.len() as u64 * grain)
    }

    /// Fills a block with data that never changes, before the next lists.
    pub fn put_for_good(&self, address: u64, data: &[u8]) -> Result<(), String> {
        if data.len() <= TABLE {
            let words = data.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
            self.kept.write().insert(address, words);
        }
        self.put(address, data)
    }
    /// Small blocks that never change, to be read.
    pub fn kept(&self) -> RwLockReadGuard<'_, Kept> {
        self.kept.read()
    }
    pub fn try_kept(&self) -> Option<RwLockReadGuard<'_, Kept>> {
        self.kept.try_read()
    }
    /// Where the block ends in which an address lies.
    pub fn end(&self, address: u64) -> Option<u64> {
        if !self.has(address) {
            return None;
        }
        if let Some(s) = self.mesh(address) {
            return s.end(address);
        }
        let b = self.blocks[(address >> 32 >= FIRST + WINDOWS - INDICES) as usize].lock();
        b.taken.range(..=address).next_back().map(|(a, n)| a + n).filter(|e| *e > address)
    }

    /// Fills a block with data, before the next lists.
    pub fn put(&self, address: u64, data: &[u8]) -> Result<(), String> {
        if data.is_empty() { Ok(()) } else { self.lay(address, data).map(|_| ()) }
    }
    /// The same; returns where the data lies until the card fetches it, so that it can be mended there (`memory::sync`).
    pub fn lay(&self, address: u64, data: &[u8]) -> Result<(Arc<Buffer>, u64), String> {
        let n = data.len() as u64;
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
        self.waiting.lock().push(Work::Copy { from: b.clone(), at, to: address, n });
        Ok((b, at))
    }
    pub fn zero(&self, address: u64, n: u64) {
        self.waiting.lock().push(Work::Zero { to: address, n: n.next_multiple_of(4) });
    }

    pub(crate) fn take_work(&self) -> Vec<Work> {
        std::mem::take(&mut *self.waiting.lock())
    }
    /// Records it.
    pub(crate) fn work(&self, space: &Space, c: &mut Commands, l: &[Work]) {
        if l.is_empty() && !self.still.as_ref().is_some_and(|s| s.waits()) {
            return;
        }
        c.buffers(Access::All, Access::CopyTo);
        c.barriers();
        if let Some(s) = &self.still {
            s.tell(c);
        }
        // (Zeros first: what is laid over them comes behind.)
        for w in l {
            if let Work::Zero { to, n } = w
                && let Some((b, o)) = space.find(*to)
            {
                c.fill_buffer(b, o, *n, 0);
            }
        }
        if l.iter().any(|w| matches!(w, Work::Zero { .. })) {
            c.buffers(Access::CopyTo, Access::CopyTo);
            c.barriers();
        }
        for w in l {
            match w {
                Work::Copy { from, at, to, n } if self.mesh(*to).is_some() => {
                    if let Some((b, o, _)) = self.mesh(*to).and_then(|s| s.find(*to)) {
                        c.copy_buffer(from, *at, &b, o, *n);
                    }
                }
                Work::Copy { from, at, to, n } => {
                    if let Some((b, o)) = space.find(*to) {
                        c.copy_buffer(from, *at, b, o, *n);
                    }
                }
                Work::Zero { .. } => {}
            }
        }
        c.buffers(Access::CopyTo, Access::Work);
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
