//! The game's addresses as the card sees them: windows of 4 GiB, each served by one buffer. Programs look the window up in
//! the globals (see `shaders`), the recording asks here.

use gpu::{Buffer, Gpu};
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering::*};

/// A stretch of the game's addresses and the buffer that holds it.
pub struct Region {
    pub base: u64,
    pub buffer: Buffer,
    pub twin: Twin,
}

/// What the processor has at a region's addresses.
#[derive(Clone, Copy)]
pub enum Twin {
    /// Nothing.
    No,
    /// The same memory.
    Shared,
    /// What its bytes were copied from.
    Same,
    /// The same, where this says so; elsewhere no memory.
    Where(fn(u64) -> bool),
}

pub struct Space {
    globals: Buffer,
    /// Where probes in programs count (`shaders::Variant::probes`).
    pub probes: Buffer,
    windows: [AtomicPtr<Region>; shaders::WINDOWS as usize],
    /// Windows the game's own addresses will need.
    kept: std::ops::RangeInclusive<usize>,
    /// Memory of the card's that the game keeps a copy of in the processor's: where it begins, where the copy does, how many bytes
    /// (`mirror`).
    mirror: [AtomicU64; 3],
    _nothing: Option<Buffer>,
}

impl Space {
    /// `kept`: windows that addresses chosen by the system must not lie in.
    pub fn new(g: &'static Gpu, kept: std::ops::RangeInclusive<usize>) -> Result<Space, String> {
        let globals = g.upload_buffer(gpu::GLOBALS_BYTES)?;
        g.set_globals(&globals);
        let zeros = g.upload_buffer(256)?;
        // SAFETY: both are ours, mapped and not yet in use.
        unsafe { std::ptr::write_bytes(zeros.ptr(), 0, 256) };
        // Windows without memory: 4 GiB of nothing, and some more for what begins near their end.
        let nothing = g.nothing((4 << 30) + (64 << 20));
        let probes = g.readback_buffer(64 << 10)?;
        let s = Space { globals, probes, windows: [const { AtomicPtr::new(std::ptr::null_mut()) }; shaders::WINDOWS as usize], kept, mirror: Default::default(), _nothing: nothing };
        // (`GNM_NULL=<address>`, hexadecimal, a test: windows without memory lead there, each 64 GiB further on, where the card finds nothing: the first program that reads from one loses the card, and
        // the driver says where.)
        let nowhere = std::env::var("GNM_NULL").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
        for w in 0..shaders::WINDOWS {
            match &s._nothing {
                _ if nowhere.is_some() => s.row(w, nowhere.unwrap_or(0) + ((w as u64) << 36), nowhere.unwrap_or(0) + ((w as u64) << 36) + (4 << 30)),
                Some(b) => s.row(w, b.address, b.address + b.size),
                None => s.row(w, zeros.address, zeros.address + 256),
            }
        }
        s.row(shaders::ROW_ZEROS, zeros.address, zeros.address + 256);
        s.word(shaders::ROW_IMAGES, 0, g.table_size() - 1);
        s.word(shaders::ROW_IMAGES, 1, 0f32.to_bits());
        s.word(shaders::ROW_IMAGES, 2, s.probes.address as u32);
        s.word(shaders::ROW_IMAGES, 3, (s.probes.address >> 32) as u32);
        std::mem::forget(zeros);
        Ok(s)
    }

    fn word(&self, row: u32, i: u32, v: u32) {
        // SAFETY: within the globals; programs under way see the old or the new word.
        unsafe { (self.globals.ptr() as *mut u32).add((row * 4 + i) as usize).write_volatile(v) };
    }
    /// A window: where it begins for the card, and where what it shows ends.
    fn row(&self, row: u32, address: u64, end: u64) {
        let end = end - 64;
        for (i, v) in [address as u32, (address >> 32) as u32, end as u32, (end >> 32) as u32].into_iter().enumerate() {
            self.word(row, i as u32, v);
        }
    }

    /// For the programs of a frame's last steps (`shaders::ROW_LAST`): how large the picture is drawn, as a share of the screen's size,
    /// the number of the large picture, and the two numbers it stands in for.
    pub fn set_last(&self, share: [f32; 2], large: u32, instead_of: [u32; 2]) {
        for (i, v) in [share[0].to_bits(), share[1].to_bits(), large, 0, instead_of[0], instead_of[1]].into_iter().enumerate() {
            self.word(shaders::ROW_LAST + i as u32 / 4, i as u32 % 4, v);
        }
    }

    /// Where programs write down which levels of textures they would like, and which pixels do it now (`wishes`).
    pub fn set_wishes(&self, address: u64, turn: u32) {
        for (i, v) in [address as u32, (address >> 32) as u32, turn].into_iter().enumerate() {
            self.word(shaders::ROW_WISHES, i as u32, v);
        }
    }

    /// Where the table of the pages that may lie anywhere is (`still`).
    pub fn set_pages(&self, address: u64) {
        self.word(shaders::ROW_PAGES, 0, address as u32);
        self.word(shaders::ROW_PAGES, 1, (address >> 32) as u32);
    }

    /// What to add to the level of detail of textures (below zero: sharper, for pictures that are scaled up).
    pub fn set_lod_bias(&self, b: f32) {
        self.word(shaders::ROW_IMAGES, 1, b.to_bits());
    }

    /// Whether no region has a window that [base, base + size) needs, nor will have one. (The first window stays empty for
    /// good: what has no address reads from there.)
    pub fn free(&self, base: u64, size: u64) -> bool {
        let w = |a: u64| (a >> 32) as usize % shaders::WINDOWS as usize;
        let kept = w(crate::arena::START)..=w(crate::arena::END - 1);
        (base >> 32..=(base + size - 1) >> 32).map(|h| w(h << 32)).all(|w| w != 0 && !kept.contains(&w) && !self.kept.contains(&w) && self.windows[w].load(Acquire).is_null())
    }

    /// Lets the card see [base, base + size of the buffer). No other region may share a window of 4 GiB with it.
    pub fn add(&self, base: u64, buffer: Buffer, twin: Twin) {
        let end = base + buffer.size;
        let r = Box::leak(Box::new(Region { base, buffer, twin }));
        for w in base >> 32..=(end - 1) >> 32 {
            // (Where the window would begin: programs add the address's lower half.)
            let start = (r.buffer.address + (w << 32)).wrapping_sub(base);
            self.row((w as u32) % shaders::WINDOWS, start, r.buffer.address + r.buffer.size);
            self.windows[w as usize % shaders::WINDOWS as usize].store(r, Release);
        }
    }

    /// The windows that have memory, a bit for each.
    pub fn there(&self) -> u64 {
        self.windows.iter().enumerate().filter(|(_, w)| !w.load(Acquire).is_null()).fold(0, |a, (i, _)| a | 1 << i)
    }

    /// The game keeps what stands from `card` on (in its card's kind of memory, filled by a program of the card's) at `own` as well:
    /// words there are read from its copy.
    pub fn mirror(&self, card: u64, own: u64, bytes: u64) {
        self.mirror[0].store(card, Relaxed);
        self.mirror[1].store(own, Relaxed);
        self.mirror[2].store(bytes, Release);
    }
    fn mirrored(&self, address: u64) -> Option<u64> {
        let n = self.mirror[2].load(Acquire);
        let at = address.wrapping_sub(self.mirror[0].load(Relaxed));
        (at < n).then(|| self.mirror[1].load(Relaxed) + at)
    }

    /// A word as the card will see it, where the processor can read it too.
    pub fn read(&self, address: u64) -> Option<u32> {
        let p = self.windows[(address >> 32) as usize % shaders::WINDOWS as usize].load(Acquire);
        // SAFETY: regions live as long as the program.
        let r = unsafe { p.as_ref() }?;
        let there = match r.twin {
            Twin::No => false,
            Twin::Same | Twin::Shared => true,
            Twin::Where(f) => match self.mirrored(address) {
                Some(a) => return self.read(a),
                None => f(address),
            },
        };
        // SAFETY: memory of this process, by what the region says.
        (there && address & 3 == 0 && address.wrapping_sub(r.base) < r.buffer.size).then(|| unsafe { std::ptr::read_volatile(address as *const u32) })
    }

    /// Whether the processor sees what the card writes at an address.
    pub fn shared(&self, address: u64) -> bool {
        let p = self.windows[(address >> 32) as usize % shaders::WINDOWS as usize].load(Acquire);
        // SAFETY: regions live as long as the program.
        unsafe { p.as_ref() }.is_some_and(|r| matches!(r.twin, Twin::Shared))
    }

    /// Whether what the processor reads at an address is what the card finds there. Not so in the card's kind of the game's memory:
    /// where the card wrote, the processor's has something else, mostly zeros.
    pub fn sure(&self, address: u64) -> bool {
        let p = self.windows[(address >> 32) as usize % shaders::WINDOWS as usize].load(Acquire);
        // SAFETY: regions live as long as the program.
        unsafe { p.as_ref() }.is_some_and(|r| matches!(r.twin, Twin::Shared | Twin::Same) || self.mirrored(address).is_some())
    }

    /// Whether an address lies in memory the card has a copy of, page by page, of what the processor wrote (the card's kind of the game's): what the
    /// card writes there itself is gone as soon as the processor writes anything in the same page.
    pub fn patchy(&self, address: u64) -> bool {
        let p = self.windows[(address >> 32) as usize % shaders::WINDOWS as usize].load(Acquire);
        // SAFETY: regions live as long as the program.
        unsafe { p.as_ref() }.is_some_and(|r| matches!(r.twin, Twin::Where(_)) && address.wrapping_sub(r.base) < r.buffer.size && self.mirrored(address).is_none())
    }

    /// The buffer that holds an address, and where in it.
    #[inline]
    pub fn find(&self, address: u64) -> Option<(&'static Buffer, u64)> {
        let p = self.windows[(address >> 32) as usize % shaders::WINDOWS as usize].load(Acquire);
        // SAFETY: regions live as long as the program.
        let r = unsafe { p.as_ref() }?;
        let at = address.wrapping_sub(r.base);
        (at < r.buffer.size).then_some((&r.buffer, at))
    }
}
