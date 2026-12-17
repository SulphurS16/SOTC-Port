//! Memory for what the processor tells the card anew each frame: constants, tables, moving vertices. It is written once, in
//! order, and never read back, so it lies in video memory the processor writes directly where there is some (a few dozen MiB
//! are enough; every card lends that much), else where the card fetches it from. The game uses the addresses as they are: to
//! programs they are a window like any other (`space`).

use crate::space::Space;
use gpu::Gpu;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::*};

/// Frames whose memory lives at a time: the one being written and the one the card draws.
const FRAMES: u64 = 2;
/// What a thread takes at once.
const CHUNK: u64 = 64 << 10;

pub struct Frames {
    /// The first address, for processor and card alike; 0: there is no such memory.
    base: u64,
    size: u64,
    /// Counts up; the frame's part is this modulo `FRAMES`.
    epoch: AtomicU64,
    at: AtomicU64,
    most: AtomicU64,
    /// Bytes that didn't fit (the caller took them elsewhere).
    over: AtomicU64,
}

thread_local! {
    /// The thread's own piece: the epoch, where it goes on, where it ends.
    static PIECE: Cell<(u64, u64, u64)> = const { Cell::new((u64::MAX, 0, 0)) };
}

impl Frames {
    /// `size`: bytes for one frame.
    pub fn new(g: &'static Gpu, space: &Space, size: u64) -> Frames {
        let mut tries = vec![];
        let mut base = 0;
        for _ in 0..16 {
            match g.upload_buffer(size * FRAMES) {
                Ok(b) => {
                    let a = b.ptr() as u64;
                    // (Descriptions of buffers hold 44 bits of an address, and no two buffers may share a window.)
                    if a + b.size < 1 << 44 && space.free(a, b.size) {
                        base = a;
                        space.add(a, b, crate::space::Twin::Same);
                        break;
                    }
                    tries.push(b);
                }
                Err(e) => {
                    gpu::say(1, &format!("no memory for what changes each frame: {e}"));
                    break;
                }
            }
        }
        if base != 0 {
            gpu::say(0, &format!("{} x {} MiB for what changes each frame, at {base:#x}", FRAMES, size >> 20));
        }
        Frames { base, size, epoch: AtomicU64::new(0), at: AtomicU64::new(0), most: AtomicU64::new(0), over: AtomicU64::new(0) }
    }

    /// Memory of this frame; None: there is none left.
    #[inline]
    pub fn take(&self, bytes: u64, alignment: u64) -> Option<u64> {
        let epoch = self.epoch.load(Relaxed);
        let (e, at, end) = PIECE.get();
        let alignment = alignment.max(16);
        let a = at.next_multiple_of(alignment);
        if e == epoch && a + bytes <= end {
            PIECE.set((e, a + bytes, end));
            return Some(a);
        }
        self.more(epoch, bytes, alignment)
    }
    #[cold]
    fn more(&self, epoch: u64, bytes: u64, alignment: u64) -> Option<u64> {
        if self.base == 0 {
            return None;
        }
        let large = bytes > CHUNK / 2;
        let n = if large { bytes + alignment } else { CHUNK };
        let at = self.at.fetch_add(n.next_multiple_of(256), Relaxed);
        if at + n > self.size {
            self.over.fetch_add(bytes, Relaxed);
            return None;
        }
        let first = self.base + epoch % FRAMES * self.size + at;
        let a = first.next_multiple_of(alignment);
        if !large {
            PIECE.set((epoch, a + bytes, first + n));
        }
        Some(a)
    }

    /// The frame is told: the memory of the one before the last is free again.
    pub fn next(&self) {
        self.most.fetch_max(self.at.swap(0, Relaxed), Relaxed);
        self.epoch.fetch_add(1, Release);
    }
    /// The most a frame took since this was last asked, and what didn't fit.
    pub fn used(&self) -> (u64, u64) {
        (self.most.swap(0, Relaxed), self.over.swap(0, Relaxed))
    }
    pub fn has(&self, address: u64) -> bool {
        address.wrapping_sub(self.base) < self.size * FRAMES && self.base != 0
    }
}
