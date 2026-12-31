//! A large buffer with memory behind only those of its pieces that hold something. A game's buffers come and go while it loads the land around the player, each laid where there is room; in
//! plain buffers the holes between them stay taken from the card (700 to 930 MiB on average over the land of Shadow of the Colossus, 2026-12-25). What programs read where nothing lies is
//! zeros, what they write there is lost. (After another port, its `gpu/vk/spread.rs`; here pieces are larger and rest before they go, and a queue of its own binds them.)
//!
//! **Zeros behind what is empty** (`Zeros`). Drivers promise that reads where no memory lies give zeros, and NVIDIA's keep it. On AMD's RX 9070 the card was lost with the first program that
//! read there (0.1.0's first reports, 2026-12-30; the program is mended, `gcn::Inst::src`), and Another port, which has no such buffers, runs on the same PCs. So on other makers' cards one
//! small piece of memory full of zeros stands behind every part that has nothing else, which asks nothing of them but plain reads.

use super::memory::{Class, Kind};
use super::{Buffer, Gpu, Memory, err};
use crate::gpu_log;
use ash::vk;
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// What gets memory and loses it as one.
pub const PIECE: u64 = 256 << 10;
/// How large the piece of zeros is: with 4 GiB of nothing it stands in 260 places.
const ZEROS: u64 = 16 << 20;
/// Memory full of zeros, and which kind it is.
pub(crate) struct Zeros {
    memory: vk::DeviceMemory,
    ty: u32,
}
/// It behind [from, to) of a buffer, in as many pieces as that takes.
fn zeros(z: &Zeros, from: u64, to: u64) -> impl Iterator<Item = vk::SparseMemoryBind> {
    let m = z.memory;
    (from..to).step_by(ZEROS as usize).map(move |at| vk::SparseMemoryBind::default().resource_offset(at).size((to - at).min(ZEROS)).memory(m))
}
/// Memory is asked of the device in slabs of so many bytes and goes back when all of one is free. (Of 64 pieces, 225 MiB of 1,920 lay free in them 14 s after leaving a place, 2026-12-25.)
const SLAB: u64 = PIECE * PLACES as u64;
const PLACES: u32 = 16;
/// A slab with all its places free.
const ALL: u32 = ((1u64 << PLACES) - 1) as u32;
/// With a piece that needs memory, so many behind it that have none get some too: blocks are laid one behind the other, and each asking takes the device as long as a large one.
const AHEAD: usize = 16;
/// How long a piece nobody uses keeps its memory; where the card is nearly full.
const REST: [Duration; 2] = [Duration::from_secs(5), Duration::from_millis(500)];

/// Which piece of memory: the slab, the place in it.
type Place = (u32, u32);
#[derive(Clone, Copy, Default)]
struct Piece {
    users: u32,
    memory: Option<Place>,
    /// Nobody has used it since then.
    idle: Option<Instant>,
}
/// Which piece of memory stands behind which piece of the buffer: plain numbers.
#[derive(Default)]
struct Pieces {
    of: Vec<Piece>,
    /// For each slab a bit for every free place; None: there is no such slab.
    slabs: Vec<Option<u32>>,
}

impl Pieces {
    /// A free place in the fullest slab, so that the others empty; in a new one when all are full (true).
    fn place(&mut self) -> (Place, bool) {
        let best = self.slabs.iter().enumerate().filter_map(|(i, s)| s.filter(|f| *f != 0).map(|f| (f.count_ones(), i))).min();
        let (i, new) = match best {
            Some((_, i)) => (i, false),
            None => {
                let i = self.slabs.iter().position(|s| s.is_none()).unwrap_or_else(|| {
                    self.slabs.push(None);
                    self.slabs.len() - 1
                });
                self.slabs[i] = Some(ALL);
                (i, true)
            }
        };
        let f = self.slabs[i].as_mut().unwrap();
        let p = f.trailing_zeros();
        *f &= *f - 1;
        ((i as u32, p), new)
    }
    /// One more user for pieces [from, to): which get memory now, and the slabs to be made for it.
    fn take(&mut self, from: usize, to: usize, now: Instant) -> (Vec<(usize, Place)>, Vec<u32>) {
        let (mut got, mut new) = (vec![], vec![]);
        let missing = self.of[from..to].iter().any(|p| p.memory.is_none());
        let end = if missing { (to + AHEAD).min(self.of.len()) } else { to };
        for i in from..end {
            if self.of[i].memory.is_none() {
                let (at, made) = self.place();
                if made {
                    new.push(at.0);
                }
                self.of[i].memory = Some(at);
                got.push((i, at));
            }
            if i < to {
                self.of[i].users += 1;
                self.of[i].idle = None;
            } else if self.of[i].users == 0 {
                self.of[i].idle = Some(now);
            }
        }
        (got, new)
    }
    /// One user fewer.
    fn give(&mut self, from: usize, to: usize, now: Instant) {
        for p in &mut self.of[from..to] {
            p.users = p.users.saturating_sub(1);
            if p.users == 0 {
                p.idle = Some(now);
            }
        }
    }
    /// Pieces nobody has used for so long, no longer with memory. Its places are free once `freed` is told.
    fn idle(&mut self, rest: Duration, now: Instant) -> Vec<(usize, Place)> {
        let mut l = vec![];
        for (i, p) in self.of.iter_mut().enumerate() {
            if p.users == 0 && p.idle.is_some_and(|t| now.saturating_duration_since(t) >= rest) {
                p.idle = None;
                l.extend(p.memory.take().map(|m| (i, m)));
            }
        }
        l
    }
    /// The slabs that are empty now.
    fn freed(&mut self, l: &[(usize, Place)]) -> Vec<u32> {
        let mut empty = vec![];
        for &(_, (s, p)) in l {
            let Some(f) = self.slabs[s as usize].as_mut() else { continue };
            *f |= 1 << p;
            if *f == ALL {
                self.slabs[s as usize] = None;
                empty.push(s);
            }
        }
        empty
    }
}
/// Pieces one behind the other whose memory is as well: the first, how many, the first one's memory.
fn runs(l: &[(usize, Option<Place>)]) -> Vec<(usize, u32, Option<Place>)> {
    let mut o: Vec<(usize, u32, Option<Place>)> = vec![];
    for &(i, m) in l {
        match o.last_mut() {
            Some(r) if r.0 + r.1 as usize == i && r.2.map(|(s, p)| (s, p + r.1)) == m => r.1 += 1,
            _ => o.push((i, 1, m)),
        }
    }
    o
}

/// Asked of the device: how often, how long in all and the longest, in microseconds.
pub static BOUND: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Sees to the memory behind a buffer made by `Gpu::spread`.
pub struct Parts {
    buffer: &'static Buffer,
    bits: u32,
    all: Mutex<(Pieces, Vec<Option<Memory>>)>,
    /// Stretches with a user fewer, for the cleaner to count off.
    left: Mutex<Vec<(u64, u64)>>,
}

impl Gpu {
    /// The piece of zeros, made when it is first asked for. None: nothing stands behind empty parts (NVIDIA's cards, or the device can't show the same memory in several places).
    fn zeros(&'static self) -> Option<&'static Zeros> {
        let make = || {
            let info = self.buffer_info().size(ZEROS).usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
            // SAFETY: plain object creation; the memory is filled before anybody knows of it.
            unsafe {
                let raw = err("a buffer of zeros", self.dev.create_buffer(&info, None))?;
                let ty = self.memory.first_type(Kind::Device, self.dev.get_buffer_memory_requirements(raw).memory_type_bits).ok_or("no kind of memory fits")?;
                let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                let memory = err("memory of zeros", self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(ZEROS).memory_type_index(ty).push_next(&mut flags), None))?;
                err("memory of zeros", self.dev.bind_buffer_memory(raw, memory, 0))?;
                let b = self.made(raw, Memory::NONE, ZEROS, "zeros");
                let mut c = self.commands()?;
                c.fill_buffer(&b, 0, ZEROS, 0);
                let n = self.submit(vec![c.finish()], &[], None)?;
                if !self.wait(n) {
                    return Err("the device doesn't answer".to_string());
                }
                Ok(Zeros { memory, ty })
            }
        };
        self.zeros.get_or_init(|| self.aliased.then(make)?.map_err(|e: String| gpu_log!(1, "nothing stands behind empty parts: {e}")).ok()).as_ref()
    }
    /// What a buffer with empty parts is made with.
    pub(super) fn empty_parts(&'static self) -> vk::BufferCreateFlags {
        let f = vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY;
        if self.zeros().is_some() { f | vk::BufferCreateFlags::SPARSE_ALIASED } else { f }
    }
    /// Zeros behind all of a buffer just made.
    pub(super) fn zeros_behind(&'static self, raw: vk::Buffer) {
        let Some(z) = self.zeros() else { return };
        // SAFETY: our buffer.
        let r = unsafe { self.dev.get_buffer_memory_requirements(raw) };
        if r.memory_type_bits >> z.ty & 1 == 0 || !ZEROS.is_multiple_of(r.alignment.max(1)) {
            gpu_log!(1, "nothing stands behind empty parts: they take memory {:#b} in pieces of {}, the zeros are of kind {}", r.memory_type_bits, r.alignment, z.ty);
            return;
        }
        let t = Instant::now();
        let binds: Vec<_> = zeros(z, 0, r.size).collect();
        match self.behind(raw, &binds) {
            Ok(()) => gpu_log!(0, "zeros behind {} MiB with nothing else, in {} places ({:.1} ms)", r.size >> 20, binds.len(), t.elapsed().as_secs_f64() * 1e3),
            Err(e) => gpu_log!(1, "nothing stands behind empty parts: {e}"),
        }
    }
    /// Memory for parts of a buffer; waits until it is there. (Nothing uses the parts that lose theirs: the caller's word.)
    fn behind(&'static self, raw: vk::Buffer, binds: &[vk::SparseMemoryBind]) -> Result<(), String> {
        let buffers = [vk::SparseBufferMemoryBindInfo::default().buffer(raw).binds(binds)];
        let info = [vk::BindSparseInfo::default().buffer_binds(&buffers)];
        // SAFETY: our buffer and memory; who asked waits here until it is there.
        let r = unsafe {
            let fence = err("fence", self.dev.create_fence(&Default::default(), None))?;
            let sent = match &self.binder {
                Some(q) => self.dev.queue_bind_sparse(*q.lock(), &info, fence),
                None => self.with_queue(|q| self.dev.queue_bind_sparse(q, &info, fence)),
            };
            let r = sent.and_then(|_| self.dev.wait_for_fences(&[fence], true, 10_000_000_000));
            self.dev.destroy_fence(fence, None);
            r
        };
        err("memory behind a buffer", r)
    }

    /// Whether buffers may have nothing behind parts of them.
    pub fn spreads(&self) -> bool {
        self.sparse
    }
    /// A buffer of `size` bytes with nothing behind it yet: `parts` sees to its memory. Err: the device can't do that.
    #[track_caller]
    pub fn spread(&'static self, size: u64) -> Result<Buffer, String> {
        use vk::BufferUsageFlags as U;
        if !self.sparse {
            return Err("the device can't leave parts of a buffer empty".into());
        }
        let usage = U::TRANSFER_DST | U::TRANSFER_SRC | U::SHADER_DEVICE_ADDRESS | U::STORAGE_BUFFER | U::INDEX_BUFFER | U::UNIFORM_BUFFER | U::INDIRECT_BUFFER | self.for_trees();
        let info = self.buffer_info().size(size).usage(usage).flags(self.empty_parts());
        // SAFETY: plain object creation.
        let raw = err("a buffer with empty parts", unsafe { self.dev.create_buffer(&info, None) })?;
        // SAFETY: just made.
        let r = unsafe { self.dev.get_buffer_memory_requirements(raw) };
        if !PIECE.is_multiple_of(r.alignment.max(1)) || !size.is_multiple_of(PIECE) {
            // SAFETY: nobody knows of it yet.
            unsafe { self.dev.destroy_buffer(raw, None) };
            return Err(format!("parts of such a buffer are {} bytes", r.alignment));
        }
        self.zeros_behind(raw);
        Ok(self.made(raw, Memory::NONE, size, "a buffer with empty parts"))
    }
    /// What sees to the memory of a buffer from `spread`.
    pub fn parts(&'static self, buffer: &'static Buffer) -> Arc<Parts> {
        // SAFETY: our buffer.
        let bits = unsafe { self.dev.get_buffer_memory_requirements(buffer.raw) }.memory_type_bits;
        let pieces = Pieces { of: vec![Piece::default(); (buffer.size / PIECE) as usize], slabs: vec![] };
        let p = Arc::new(Parts { buffer, bits, all: Mutex::new((pieces, vec![])), left: Mutex::default() });
        self.spreads.lock().push(p.clone());
        p
    }
}

impl Parts {
    fn pieces(&self, (from, to): (u64, u64)) -> (usize, usize) {
        ((from / PIECE) as usize, to.min(self.buffer.size).div_ceil(PIECE) as usize)
    }
    /// Bytes of memory behind it now.
    pub fn held(&self) -> u64 {
        self.all.lock().1.iter().flatten().count() as u64 * SLAB
    }

    /// There is memory behind [from, to) of the buffer from now on, once more for each time it is asked; waits until it is there. Returns the stretches that had none: anything may stand
    /// there. Err: there is no more memory, and nothing has changed.
    pub fn back(&self, from: u64, to: u64) -> Result<Vec<(u64, u64)>, String> {
        let g = self.buffer.gpu;
        let (a, b) = self.pieces((from, to));
        let mut all = self.all.lock();
        let (pieces, slabs) = &mut *all;
        let now = Instant::now();
        let (got, made) = pieces.take(a, b, now);
        if got.is_empty() {
            return Ok(vec![]);
        }
        let mut done = Ok(());
        for s in made {
            let req = vk::MemoryRequirements { size: SLAB, alignment: PIECE, memory_type_bits: self.bits };
            slabs.resize(slabs.len().max(s as usize + 1), None);
            match g.memory.alloc(&g.dev, req, Kind::Device, Class::Behind, false) {
                Ok(m) => slabs[s as usize] = Some(m),
                Err(e) => done = Err(e),
            }
        }
        let l: Vec<(usize, Option<Place>)> = got.iter().map(|x| (x.0, Some(x.1))).collect();
        if let Err(e) = done.and_then(|()| self.bind(&l, slabs)) {
            pieces.give(a, b, now);
            got.iter().for_each(|x| pieces.of[x.0].memory = None);
            self.free(&got, pieces, slabs);
            return Err(e);
        }
        Ok(runs(&got.iter().map(|x| (x.0, None)).collect::<Vec<_>>()).iter().map(|r| (r.0 as u64 * PIECE, (r.0 as u64 + r.1 as u64) * PIECE)).collect())
    }
    /// One user fewer for a stretch, which the device is done with. The memory goes when nobody has used it for a while.
    pub fn let_go(&self, from: u64, to: u64) {
        self.left.lock().push((from, to));
    }

    /// (The cleaner's.) Counts off what was let go, and takes the memory from behind pieces nobody has used for a while.
    pub(super) fn tidy(&self, tight: bool) {
        let left = std::mem::take(&mut *self.left.lock());
        let mut all = self.all.lock();
        let (pieces, slabs) = &mut *all;
        let now = Instant::now();
        for r in left {
            let (a, b) = self.pieces(r);
            pieces.give(a, b, now);
        }
        let gone = pieces.idle(REST[tight as usize], now);
        if gone.is_empty() {
            return;
        }
        if let Err(e) = self.bind(&gone.iter().map(|x| (x.0, None)).collect::<Vec<_>>(), slabs) {
            gpu_log!(1, "{} KiB of the card's memory can't be given back: {e}", (gone.len() as u64 * PIECE) >> 10);
            return;
        }
        self.free(&gone, pieces, slabs);
    }
    fn free(&self, gone: &[(usize, Place)], pieces: &mut Pieces, slabs: &mut [Option<Memory>]) {
        for s in pieces.freed(gone) {
            if let Some(m) = slabs.get_mut(s as usize).and_then(|m| m.take()) {
                self.buffer.gpu.memory.free(&self.buffer.gpu.dev, m);
            }
        }
    }
    fn bind(&self, l: &[(usize, Option<Place>)], slabs: &[Option<Memory>]) -> Result<(), String> {
        let g = self.buffer.gpu;
        let mut binds = vec![];
        for (at, n, m) in runs(l) {
            let (from, bytes) = (at as u64 * PIECE, n as u64 * PIECE);
            let b = vk::SparseMemoryBind::default().resource_offset(from).size(bytes);
            match (m.and_then(|(s, p)| Some((slabs.get(s as usize)?.as_ref()?, p))), g.zeros()) {
                (Some((s, p)), _) => binds.push(b.memory(s.raw).memory_offset(s.offset + p as u64 * PIECE)),
                (None, Some(z)) if self.bits >> z.ty & 1 != 0 => binds.extend(zeros(z, from, from + bytes)),
                (None, _) => binds.push(b),
            }
        }
        let t = Instant::now();
        let r = g.behind(self.buffer.raw, &binds);
        let us = t.elapsed().as_micros() as u64;
        BOUND[0].fetch_add(1, Relaxed);
        BOUND[1].fetch_add(us, Relaxed);
        BOUND[2].fetch_max(us, Relaxed);
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_come_and_go() {
        let now = Instant::now();
        let later = now + Duration::from_secs(9);
        let mut p = Pieces { of: vec![Piece::default(); 200], slabs: vec![] };
        // Ten pieces and sixteen ahead of them.
        let (got, new) = p.take(10, 20, now);
        assert_eq!((got.len(), got[0], new), (26, (10, (0, 0)), vec![0, 1]));
        // What has memory already needs nothing, and nothing is taken ahead for it.
        assert!(p.take(15, 36, now).0.is_empty());
        // Beyond the slab's end: a second one.
        let (got, new) = p.take(36, 90, now);
        assert_eq!((got.len(), new), (70, vec![2, 3, 4, 5]));
        // Used twice: it stays when one goes.
        p.give(10, 20, now);
        assert_eq!(p.idle(Duration::from_secs(5), later).iter().map(|x| x.0).collect::<Vec<_>>(), [vec![10, 11, 12, 13, 14], (90..106).collect()].concat());
        assert!(p.idle(Duration::from_secs(5), later).is_empty());
        // Not before its time.
        p.give(15, 36, later);
        assert!(p.idle(Duration::from_secs(5), later).is_empty());
        let gone = p.idle(Duration::from_secs(5), later + Duration::from_secs(5));
        assert_eq!(gone.len(), 21);
        // Given back more often than taken: nothing happens.
        p.give(150, 160, now);
        assert!(p.idle(Duration::ZERO, now).is_empty());
    }

    /// Taken and given back in turn: every piece in use has a memory of its own, slabs go when nothing is left in them.
    #[test]
    fn pieces_at_random() {
        let mut p = Pieces { of: vec![Piece::default(); 1024], slabs: vec![] };
        let (mut r, mut there) = (1u64, Vec::<(usize, usize)>::new());
        let mut next = move |n: u64| {
            r = r.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            ((r >> 33) % n) as usize
        };
        let mut now = Instant::now();
        for turn in 0..4000 {
            now += Duration::from_millis(100);
            if there.len() > 30 || next(5) < 2 && !there.is_empty() {
                let (a, b) = there.swap_remove(next(there.len() as u64));
                p.give(a, b, now);
            } else {
                let a = next(1000);
                let b = (a + 1 + next(40)).min(1024);
                p.take(a, b, now);
                there.push((a, b));
            }
            if turn % 7 == 0 {
                let gone = p.idle(Duration::from_secs(1), now);
                p.freed(&gone);
            }
            let mut seen = std::collections::HashSet::new();
            for (i, x) in p.of.iter().enumerate() {
                assert_eq!(x.users as usize, there.iter().filter(|t| t.0 <= i && i < t.1).count());
                assert!(x.users == 0 || x.memory.is_some());
                if let Some(m) = x.memory {
                    assert!(seen.insert(m) && p.slabs[m.0 as usize].unwrap() >> m.1 & 1 == 0);
                }
            }
            let free: u32 = p.slabs.iter().flatten().map(|f| f.count_ones()).sum();
            assert_eq!(free as usize + seen.len(), p.slabs.iter().flatten().count() * PLACES as usize);
        }
        there.iter().for_each(|t| p.give(t.0, t.1, now));
        let gone = p.idle(Duration::ZERO, now);
        p.freed(&gone);
        assert_eq!(p.slabs.iter().flatten().count(), 0);
    }

    #[test]
    fn pieces_in_a_row() {
        assert_eq!(runs(&[(3, Some((0, 1))), (4, Some((0, 2))), (5, Some((1, 3))), (7, Some((1, 4)))]), [(3, 2, Some((0, 1))), (5, 1, Some((1, 3))), (7, 1, Some((1, 4)))]);
        assert_eq!(runs(&[(3, None), (4, None), (6, None)]), [(3, 2, None), (6, 1, None)]);
    }
}
