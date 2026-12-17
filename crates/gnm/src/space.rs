//! The game's addresses as the card sees them: windows of 4 GiB, each served by one buffer. Programs look the window up in
//! the globals (see `shaders`), the recording asks here.

use gpu::{Buffer, Gpu};
use std::sync::atomic::{AtomicPtr, Ordering::*};

/// A stretch of the game's addresses and the buffer that holds it.
pub struct Region {
    pub base: u64,
    pub buffer: Buffer,
}

pub struct Space {
    globals: Buffer,
    /// Where probes in programs count (`shaders::Variant::probes`).
    pub probes: Buffer,
    windows: [AtomicPtr<Region>; shaders::WINDOWS as usize],
    _nothing: Option<Buffer>,
}

impl Space {
    pub fn new(g: &'static Gpu) -> Result<Space, String> {
        let globals = g.upload_buffer(gpu::GLOBALS_BYTES)?;
        g.set_globals(&globals);
        let zeros = g.upload_buffer(256)?;
        // SAFETY: both are ours, mapped and not yet in use.
        unsafe { std::ptr::write_bytes(zeros.ptr(), 0, 256) };
        // Windows without memory: 4 GiB of nothing, and some more for what begins near their end.
        let nothing = g.nothing((4 << 30) + (64 << 20));
        let probes = g.readback_buffer(64 << 10)?;
        let s = Space { globals, probes, windows: [const { AtomicPtr::new(std::ptr::null_mut()) }; shaders::WINDOWS as usize], _nothing: nothing };
        for w in 0..shaders::WINDOWS {
            match &s._nothing {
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

    /// What to add to the level of detail of textures (below zero: sharper, for pictures that are scaled up).
    pub fn set_lod_bias(&self, b: f32) {
        self.word(shaders::ROW_IMAGES, 1, b.to_bits());
    }

    /// Lets the card see [base, base + size of the buffer). No other region may share a window of 4 GiB with it.
    pub fn add(&self, base: u64, buffer: Buffer) {
        let end = base + buffer.size;
        let r = Box::leak(Box::new(Region { base, buffer }));
        for w in base >> 32..=(end - 1) >> 32 {
            // (Where the window would begin: programs add the address's lower half.)
            let start = (r.buffer.address + (w << 32)).wrapping_sub(base);
            self.row((w as u32) % shaders::WINDOWS, start, r.buffer.address + r.buffer.size);
            self.windows[w as usize % shaders::WINDOWS as usize].store(r, Release);
        }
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
