//! Image memory in blocks (`tune image_blocks`): images take ranges of
//! `BLOCK`-sized device allocations instead of an allocation each. Drivers
//! cap the allocations alive at once - AMD's on Windows at 4,096 - and First
//! Antenna kept ~1,800 images then, ~2,150 allocations in all. Images over
//! `DEDICATED` keep an allocation of their own, as does any image when no
//! new block can be had (then `Ctx::alloc` and its fallback to system memory
//! apply). Every image is optimal-tiled and nothing else lives in the
//! blocks, so neighbours need no buffer-image granularity. A range is freed
//! once the GPU is done with its image (the renderer's retirement); a block
//! with no range in use is released, one spare kept per memory type, and
//! spares go under VRAM pressure (`trim`).

use super::vk::Ctx;
use ash::vk;
use parking_lot::Mutex;
use std::collections::BTreeMap;

/// Block size.
const BLOCK: u64 = 64 << 20;
/// Images larger than this get an allocation of their own.
const DEDICATED: u64 = 16 << 20;
/// `ImageMem::block` of an allocation of its own.
const OWN: u32 = u32::MAX;

/// An image's memory: a range of a block, or an allocation of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageMem {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub size: u64,
    block: u32,
}

impl ImageMem {
    /// The block the image's memory is a range of (None: an allocation of
    /// its own).
    pub fn block(&self) -> Option<u32> {
        (self.block != OWN).then_some(self.block)
    }
}

/// Bytes in use of each block (by id), for the renderer's report.
pub fn block_use() -> Vec<(u32, u64)> {
    BLOCKS.lock().as_ref().map_or(Vec::new(), |b| b.blocks.iter().map(|(&id, blk)| (id, blk.used)).collect())
}

/// Block size (reports).
pub const BLOCK_BYTES: u64 = BLOCK;

impl Default for ImageMem {
    fn default() -> Self {
        ImageMem { memory: vk::DeviceMemory::null(), offset: 0, size: 0, block: OWN }
    }
}

/// Free ranges of a block (offset -> length), neighbours merged.
#[derive(Default)]
struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    /// Whether some free range holds `size` bytes at a multiple of `align`.
    fn fits(&self, size: u64, align: u64) -> bool {
        let align = align.max(1);
        self.0.iter().any(|(&off, &len)| off.next_multiple_of(align) + size <= off + len)
    }

    /// The first free range that holds `size` bytes at a multiple of `align`.
    fn take(&mut self, size: u64, align: u64) -> Option<u64> {
        let align = align.max(1);
        let (off, len, at) = self.0.iter().find_map(|(&off, &len)| {
            let at = off.next_multiple_of(align);
            (at + size <= off + len).then_some((off, len, at))
        })?;
        self.0.remove(&off);
        if at > off {
            self.0.insert(off, at - off);
        }
        if at + size < off + len {
            self.0.insert(at + size, off + len - at - size);
        }
        Some(at)
    }

    fn give(&mut self, off: u64, size: u64) {
        let (mut lo, mut hi) = (off, off + size);
        if let Some((&p, &plen)) = self.0.range(..off).next_back() {
            if p + plen == off {
                lo = p;
                self.0.remove(&p);
            }
        }
        if let Some(&nlen) = self.0.get(&hi) {
            self.0.remove(&hi);
            hi += nlen;
        }
        self.0.insert(lo, hi - lo);
    }
}

struct Block {
    memory: vk::DeviceMemory,
    ty: u32,
    /// For images the GPU writes (`alloc`'s `target`).
    target: bool,
    free: Ranges,
    /// Ranges in use and their bytes.
    ranges: u32,
    used: u64,
    /// Being emptied (`drain`): new images go elsewhere until it is.
    draining: bool,
}

#[derive(Default)]
struct Blocks {
    blocks: BTreeMap<u32, Block>,
    next: u32,
    /// Images in allocations of their own (`OWN`), and why: too large, no
    /// block to be had, the driver's wish.
    own: [u64; 3],
}

static BLOCKS: Mutex<Option<Blocks>> = Mutex::new(None);

/// The bytes free for textures in the blocks (ranges of at least 256 KiB; not
/// blocks being emptied or those of images the GPU writes).
pub fn free_bytes() -> u64 {
    let g = BLOCKS.lock();
    let Some(b) = g.as_ref() else { return 0 };
    b.blocks.values().filter(|blk| !blk.target && !blk.draining).map(|blk| blk.free.0.values().filter(|&&len| len >= 256 << 10).sum::<u64>()).sum()
}

/// Whether images take ranges of blocks (`tune image_blocks`).
pub fn on() -> bool {
    crate::tune::get(crate::tune::IMAGE_BLOCKS) != 0
}

/// Memory for `image` with requirements `req`, device-local where it can be;
/// `dedicated`: the driver prefers or requires an allocation of its own for
/// it (VkMemoryDedicatedRequirements - render targets and depth buffers on
/// some drivers, for their compression). `target`: the GPU writes the image
/// -- with `tune image_classes` such images share blocks only with each
/// other: they stay for good (render targets are not evicted), and a few
/// of them kept most of the textures' blocks (96 targets held 21 blocks
/// under a quarter used, run 20261027-174812).
pub fn alloc(c: &Ctx, image: vk::Image, req: vk::MemoryRequirements, dedicated: bool, target: bool) -> Result<ImageMem, String> {
    let target = target && crate::tune::get(crate::tune::IMAGE_CLASSES) != 0;
    // (An allocation of its own; `why`: 0 too large, 1 no block.)
    let own = |why: Option<usize>| -> Result<ImageMem, String> {
        if let Some(why) = why {
            BLOCKS.lock().get_or_insert_with(Default::default).own[why] += 1;
        }
        let memory = c.alloc(req, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        Ok(ImageMem { memory, offset: 0, size: req.size, block: OWN })
    };
    if !on() {
        return own(None);
    }
    if dedicated {
        BLOCKS.lock().get_or_insert_with(Default::default).own[2] += 1;
        let memory = c.alloc_dedicated(req, image)?;
        return Ok(ImageMem { memory, offset: 0, size: req.size, block: OWN });
    }
    if req.size > DEDICATED || req.alignment > BLOCK {
        return own(Some(0));
    }
    let Some(ty) = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL) else { return own(Some(1)) };
    {
        let mut g = BLOCKS.lock();
        let b = g.get_or_insert_with(Default::default);
        // (The fullest block that holds it - `tune alloc_fullest`: emptier
        // blocks drain and are released - else the first.)
        let fullest = crate::tune::get(crate::tune::ALLOC_FULLEST) != 0;
        let usable = |blk: &Block| blk.ty == ty && blk.target == target && !blk.draining && blk.free.fits(req.size, req.alignment);
        let pick = if fullest {
            b.blocks.iter().filter(|(_, blk)| usable(blk)).max_by_key(|&(&id, blk)| (blk.used, std::cmp::Reverse(id))).map(|(&id, _)| id)
        } else {
            b.blocks.iter().find(|(_, blk)| usable(blk)).map(|(&id, _)| id)
        };
        if let Some(id) = pick {
            let blk = b.blocks.get_mut(&id).expect("picked block");
            if let Some(offset) = blk.free.take(req.size, req.alignment) {
                blk.ranges += 1;
                blk.used += req.size;
                return Ok(ImageMem { memory: blk.memory, offset, size: req.size, block: id });
            }
        }
        let tl = super::timeline::mark();
        let made = c.alloc_type(BLOCK, ty);
        super::timeline::end_long("images", tl, 200, || format!("new image block ({} blocks)", b.blocks.len()));
        if let Some(memory) = made {
            let id = b.next;
            b.next += 1;
            let mut free = Ranges::default();
            free.give(0, BLOCK);
            let offset = free.take(req.size, req.alignment).expect("a new block holds the image");
            b.blocks.insert(id, Block { memory, ty, target, free, ranges: 1, used: req.size, draining: false });
            return Ok(ImageMem { memory, offset, size: req.size, block: id });
        }
    }
    own(Some(1))
}

/// Releases an image's memory (the GPU no longer uses the image).
pub fn free(c: &Ctx, m: ImageMem) {
    if m.block == OWN {
        if m.memory != vk::DeviceMemory::null() {
            c.free(m.memory);
        }
        return;
    }
    let mut g = BLOCKS.lock();
    let Some(b) = g.as_mut() else { return };
    let Some(blk) = b.blocks.get_mut(&m.block) else { return };
    blk.free.give(m.offset, m.size);
    blk.ranges -= 1;
    blk.used -= m.size;
    if blk.ranges == 0 {
        blk.draining = false;
        // (One empty block per memory type and class stays for the next
        // images.)
        let (ty, target) = (blk.ty, blk.target);
        let spare = b.blocks.iter().any(|(&id, o)| id != m.block && o.ty == ty && o.target == target && o.ranges == 0);
        if spare {
            if let Some(blk) = b.blocks.remove(&m.block) {
                c.free(blk.memory);
            }
        }
    }
}

/// Blocks `ids` are being emptied (the renderer evicted their images): no
/// new image goes there, so they are released once the GPU is done with the
/// old ones.
pub fn drain(ids: &[u32]) {
    let mut g = BLOCKS.lock();
    let Some(b) = g.as_mut() else { return };
    for id in ids {
        if let Some(blk) = b.blocks.get_mut(id) {
            blk.draining = blk.ranges != 0;
        }
    }
}

/// Whether images of `sizes` (bytes, alignment) -- block `id`'s -- would all
/// find room in fuller blocks of its memory type and class (the fullest
/// first, largest image first): emptying it then needs no new block. Without
/// this, textures in use evicted with a drained block came back into a new
/// or near-empty block, drained again the next pass (the same three 2048x2048
/// textures every ~2 s at Gaius, run 20261031-100011).
pub fn fits_elsewhere(id: u32, sizes: &[(u64, u64)]) -> bool {
    let g = BLOCKS.lock();
    let Some(b) = g.as_ref() else { return false };
    let Some(me) = b.blocks.get(&id) else { return false };
    let others: Vec<(u64, Ranges)> = b
        .blocks
        .iter()
        .filter(|&(&o, blk)| o != id && blk.ty == me.ty && blk.target == me.target && !blk.draining && blk.used > me.used)
        .map(|(_, blk)| (blk.used, Ranges(blk.free.0.clone())))
        .collect();
    pack(others, sizes)
}

/// Whether images of `sizes` all find room in `others` (blocks' use and free
/// ranges), the fullest block first, the largest image first.
fn pack(mut others: Vec<(u64, Ranges)>, sizes: &[(u64, u64)]) -> bool {
    others.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut sizes = sizes.to_vec();
    sizes.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    sizes.iter().all(|&(size, align)| others.iter_mut().any(|(used, free)| free.take(size, align).inspect(|_| *used += size).is_some()))
}

/// Whether block `id` is being emptied (`drain`).
pub fn draining(id: u32) -> bool {
    BLOCKS.lock().as_ref().and_then(|b| b.blocks.get(&id)).is_some_and(|blk| blk.draining)
}

/// Releases the empty blocks (VRAM pressure); returns the bytes freed.
pub fn trim(c: &Ctx) -> u64 {
    let mut g = BLOCKS.lock();
    let Some(b) = g.as_mut() else { return 0 };
    let empty: Vec<u32> = b.blocks.iter().filter(|(_, blk)| blk.ranges == 0).map(|(&id, _)| id).collect();
    for id in &empty {
        if let Some(blk) = b.blocks.remove(id) {
            c.free(blk.memory);
        }
    }
    empty.len() as u64 * BLOCK
}

/// Report text: blocks, the images in them and their bytes, images with an
/// allocation of their own.
pub fn report() -> String {
    let g = BLOCKS.lock();
    let Some(b) = g.as_ref() else { return "image blocks: none".into() };
    let ranges: u64 = b.blocks.values().map(|blk| blk.ranges as u64).sum();
    let used: u64 = b.blocks.values().map(|blk| blk.used).sum();
    let empty = b.blocks.values().filter(|blk| blk.ranges == 0).count();
    // (Blocks by the share in use, quarters; their largest free range and
    // free ranges in all: what a new image of up to `DEDICATED` finds.)
    let mut quarters = [0usize; 4];
    for blk in b.blocks.values() {
        quarters[((blk.used * 4 / BLOCK) as usize).min(3)] += 1;
    }
    let largest = b.blocks.values().map(|blk| blk.free.0.values().copied().max().unwrap_or(0)).max().unwrap_or(0);
    let holes: usize = b.blocks.values().map(|blk| blk.free.0.len()).sum();
    let targets = b.blocks.values().filter(|blk| blk.target).count();
    format!(
        "image blocks: {} of {} MiB ({} for images the GPU writes; {} empty; by use <25% {}, <50% {}, <75% {}, more {}; {} free ranges, the largest {} MiB), {} images in them ({} MiB); images with an allocation of their own since the start: {} large, {} without a block, {} the driver asked for",
        b.blocks.len(),
        BLOCK >> 20,
        targets,
        empty,
        quarters[0],
        quarters[1],
        quarters[2],
        quarters[3],
        holes,
        largest >> 20,
        ranges,
        used >> 20,
        b.own[0],
        b.own[1],
        b.own[2]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_take_align_and_merge() {
        let mut r = Ranges::default();
        r.give(0, 1 << 20);
        let a = r.take(1000, 256).unwrap();
        assert_eq!(a, 0);
        let b = r.take(4096, 4096).unwrap();
        assert_eq!(b, 4096);
        // The gap before `b` (1000..4096) holds a small range.
        let c = r.take(512, 256).unwrap();
        assert_eq!(c, 1024);
        r.give(a, 1000);
        r.give(c, 512);
        r.give(b, 4096);
        // All merged back into one range.
        assert_eq!(r.0.len(), 1);
        assert_eq!(r.0.get(&0), Some(&(1 << 20)));
        assert!(r.take(1 << 20, 1).is_some());
        assert!(r.take(1, 1).is_none());
    }

    #[test]
    fn ranges_first_fit_reuses_freed_space() {
        let mut r = Ranges::default();
        r.give(0, 64 << 10);
        let xs: Vec<u64> = (0..8).map(|_| r.take(8 << 10, 8 << 10).unwrap()).collect();
        assert_eq!(xs, (0..8).map(|i| i * (8 << 10)).collect::<Vec<_>>());
        assert!(r.take(1, 1).is_none());
        r.give(xs[3], 8 << 10);
        r.give(xs[4], 8 << 10);
        assert!(r.fits(16 << 10, 8 << 10) && !r.fits(24 << 10, 8 << 10));
        assert_eq!(r.take(16 << 10, 8 << 10), Some(xs[3]));
        assert!(!r.fits(1, 1));
    }

    #[test]
    fn images_pack_into_fuller_blocks() {
        const M: u64 = 1 << 20;
        let block = |used: u64, free: &[(u64, u64)]| {
            let mut r = Ranges::default();
            for &(off, len) in free {
                r.give(off * M, len * M);
            }
            (used * M, r)
        };
        // (16 MiB free in the fuller block, two 4 MiB holes in the other.)
        let others = || vec![block(40, &[(0, 4), (8, 4)]), block(48, &[(48, 16)])];
        assert!(pack(others(), &[(4 * M, 64 << 10), (8 * M, 64 << 10), (4 * M, 64 << 10), (4 * M, 64 << 10)]));
        assert!(pack(others(), &[(16 * M, 64 << 10), (4 * M, 64 << 10), (4 * M, 64 << 10)]));
        assert!(!pack(others(), &[(16 * M, 64 << 10), (4 * M, 64 << 10), (4 * M, 64 << 10), (1, 1)]));
        assert!(!pack(others(), &[(20 * M, 64 << 10)]));
        assert!(pack(Vec::new(), &[]));
        assert!(!pack(Vec::new(), &[(1, 1)]));
    }

    #[test]
    fn ranges_fits_agrees_with_take() {
        // (`alloc` picks a block by `fits`, then takes from it.)
        let mut r = Ranges::default();
        r.give(1000, 3000);
        r.give(10_000, 4096);
        for (size, align) in [(1, 1), (3000, 1), (3001, 1), (2048, 1024), (4096, 4096), (4097, 1), (2000, 4096)] {
            let fits = r.fits(size, align);
            let mut copy = Ranges(r.0.clone());
            assert_eq!(fits, copy.take(size, align).is_some(), "{size} {align}");
        }
    }
}
