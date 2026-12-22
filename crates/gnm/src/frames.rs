//! Memory for what the processor tells the card anew each frame: constants, tables, moving vertices.
//!
//! - Small pieces, which are nearly all of them but only a megabyte or two, lie in ordinary memory, and what a frame has
//!   written goes to a twin in video memory in front of the frame's lists (`copies`): the processor may read it again (the
//!   frame builder follows the programs' tables), the card finds it close by.
//! - Large pieces are never read back; they lie in video memory the processor writes directly, where there is some (a few dozen
//!   MiB are enough; every card lends that much), else where the card fetches them from.
//!
//! The game uses the addresses as they are: to programs each kind is a window like any other (`space`).

use crate::space::{Space, Twin};
use gpu::{Buffer, Commands, Gpu};
use parking_lot::Mutex;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::*};

/// Frames whose memory lives at a time: the one being written and the one the card draws.
const FRAMES: u64 = 2;
/// What a thread takes at once.
const CHUNK: u64 = 16 << 10;
/// Larger pieces than this count as large.
const LARGE: u64 = 64 << 10;

/// One kind of memory, the same size for each frame.
struct Part {
    /// The first address, for processor and card alike; 0: there is no such memory.
    base: u64,
    size: u64,
    at: AtomicU64,
    most: AtomicU64,
}

impl Part {
    fn take(&self, epoch: u64, n: u64) -> Option<u64> {
        if self.base == 0 {
            return None;
        }
        let at = self.at.fetch_add(n.next_multiple_of(256), Relaxed);
        (at + n <= self.size).then(|| self.base + epoch % FRAMES * self.size + at)
    }
}

pub struct Frames {
    /// Counts up; the frame's part is this modulo `FRAMES`.
    epoch: AtomicU64,
    /// Counts up as well whenever threads must begin new pieces.
    turn: AtomicU64,
    small: Part,
    large: Part,
    /// The small pieces' memory and its twin on the card.
    from: Option<Buffer>,
    to: Option<&'static Buffer>,
    /// How much of the small memory has its copies asked for: of this frame's part, of the part before and how long that was.
    copied: Mutex<(u64, u64, u64)>,
    /// Bytes that didn't fit (the caller took them elsewhere).
    over: AtomicU64,
    /// This frame's large pieces the processor writes, and those the card writes (`take_written`): count and bytes, the most of each
    /// since `used` was last asked (what a copy of the large memory into video memory would have to move).
    pieces: Mutex<([u64; 4], [u64; 4])>,
}

thread_local! {
    /// The thread's own piece: the turn it was taken in, where it goes on, where it ends.
    static PIECE: Cell<(u64, u64, u64)> = const { Cell::new((u64::MAX, 0, 0)) };
}

/// A buffer the processor can write, at an address whose windows nobody else needs. `avoid` keeps the system from choosing
/// addresses of a window (by its number) any longer.
fn mapped(space: &Space, avoid: &dyn Fn(u64), quiet: bool, make: impl Fn() -> Result<Buffer, String>) -> Option<Buffer> {
    let mut tries = vec![];
    for _ in 0..16 {
        match make() {
            Ok(b) => {
                let a = b.ptr() as u64;
                // (Descriptions of buffers hold 44 bits of an address.)
                if a + b.size < 1 << 44 && space.free(a, b.size) {
                    return Some(b);
                }
                (a >> 32..=(a + b.size - 1) >> 32).for_each(avoid);
                tries.push(b);
            }
            Err(e) => {
                if !quiet {
                    gpu::say(1, &format!("no memory for what changes each frame: {e}"));
                }
                break;
            }
        }
    }
    None
}

impl Frames {
    /// `small`, `large`: bytes of each kind for one frame.
    pub fn new(g: &'static Gpu, space: &Space, small: u64, large: u64, avoid: &dyn Fn(u64)) -> Frames {
        let part = |base, size| Part { base, size, at: AtomicU64::new(0), most: AtomicU64::new(0) };
        let mut f = Frames { epoch: AtomicU64::new(0), turn: AtomicU64::new(0), small: part(0, small), large: part(0, large), from: None, to: None, copied: Mutex::default(), over: AtomicU64::new(0), pieces: Mutex::default() };
        // (Video memory the processor writes directly is small without resizable BAR (214 MiB here), and the driver and other programs
        // take some of it: 96 MiB was refused at the start on 2026-12-22, and the large pieces went where the card fetches them over the
        // bus, about 5 GB/s: the 4 MB of the static world's instance data took the card 0.77 ms of each frame at the plain. So the most
        // of it there is, in steps, before memory over the bus.)
        let mut direct = true;
        let mut steps: Vec<u64> = [large, 32 << 20, 24 << 20, 16 << 20].into_iter().filter(|&n| n <= large).collect();
        steps.dedup();
        let mut made = steps.iter().find_map(|&n| mapped(space, avoid, true, || g.direct_buffer(n * FRAMES)).map(|b| (b, n)));
        if made.is_none() {
            direct = false;
            made = mapped(space, avoid, false, || g.upload_buffer(large * FRAMES)).map(|b| (b, large));
        }
        if let Some((b, n)) = made {
            f.large.base = b.ptr() as u64;
            f.large.size = n;
            space.add(f.large.base, b, Twin::No);
        }
        if let (Some(b), Ok(twin)) = (mapped(space, avoid, false, || g.readback_buffer(small * FRAMES)), g.buffer(small * FRAMES)) {
            f.small.base = b.ptr() as u64;
            space.add(f.small.base, twin, Twin::Same);
            f.to = space.find(f.small.base).map(|x| x.0);
            f.from = Some(b);
        }
        gpu::say(0, &format!("{FRAMES} x {} + {} MiB for what changes each frame, at {:#x} and {:#x} (the large pieces {})", small >> 20, f.large.size >> 20, f.small.base, f.large.base, if direct { "in video memory written directly" } else { "where the card fetches them over the bus" }));
        f
    }

    /// Memory of this frame; None: there is none left.
    #[inline]
    pub fn take(&self, bytes: u64, alignment: u64) -> Option<u64> {
        let turn = self.turn.load(Acquire);
        let (t, at, end) = PIECE.get();
        let alignment = alignment.max(16);
        let a = at.next_multiple_of(alignment);
        if t == turn && a + bytes <= end {
            PIECE.set((t, a + bytes, end));
            return Some(a);
        }
        self.more(turn, bytes, alignment)
    }
    /// Memory of this frame the card will write: never among the small pieces, where a program may be taken to read it.
    pub fn take_written(&self, bytes: u64, alignment: u64) -> Option<u64> {
        let alignment = alignment.max(16);
        {
            let mut p = self.pieces.lock();
            p.0[2] += 1;
            p.0[3] += bytes;
        }
        self.large.take(self.epoch.load(Relaxed), bytes + alignment).map(|a| a.next_multiple_of(alignment)).or_else(|| self.take(bytes, alignment))
    }
    #[cold]
    fn more(&self, turn: u64, bytes: u64, alignment: u64) -> Option<u64> {
        let epoch = self.epoch.load(Relaxed);
        let one = bytes + alignment;
        let a = if bytes > LARGE {
            {
                let mut p = self.pieces.lock();
                p.0[0] += 1;
                p.0[1] += bytes;
            }
            self.large.take(epoch, one)
        } else if one > CHUNK / 2 {
            self.small.take(epoch, one)
        } else {
            self.small.take(epoch, CHUNK).inspect(|first| PIECE.set((turn, first.next_multiple_of(alignment) + bytes, first + CHUNK)))
        };
        // (A full kind borrows from the other.)
        let a = a.or_else(|| if bytes > LARGE { self.small.take(epoch, one) } else { self.large.take(epoch, one) });
        if a.is_none() {
            self.over.fetch_add(bytes, Relaxed);
        }
        a.map(|a| a.next_multiple_of(alignment))
    }

    /// Where a piece taken from here ends at the latest, by an address in it.
    pub fn end(&self, address: u64) -> Option<u64> {
        let within = |p: &Part| p.base != 0 && (p.base..p.base + p.size * FRAMES).contains(&address);
        if within(&self.small) {
            Some(address + LARGE)
        } else {
            within(&self.large).then(|| self.large.base + self.large.size * FRAMES)
        }
    }

    /// What has to be copied so that the card sees all that was written up to now: places in the small memory that haven't been
    /// asked for yet. (Of the frame before that is what its threads took after its lists were whole. Never anything twice: the
    /// card writes there too, and the next frame may read that.)
    pub fn copies(&self) -> Vec<(u64, u64)> {
        let mut c = self.copied.lock();
        self.turn.fetch_add(1, AcqRel);
        let epoch = self.epoch.load(Relaxed);
        let at = self.small.at.load(Relaxed).min(self.small.size);
        let l = [(epoch, c.0, at), (epoch + FRAMES - 1, c.1, c.2)];
        (c.0, c.1) = (at, c.2);
        l.into_iter().filter(|x| x.2 > x.1).map(|(e, from, to)| (e % FRAMES * self.small.size + from, to - from)).collect()
    }
    pub(crate) fn copy(&self, c: &mut Commands, l: &[(u64, u64)]) {
        if let (Some(from), Some(to)) = (&self.from, self.to) {
            l.iter().for_each(|&(at, n)| c.copy_buffer(from, at, to, at, n));
        }
    }

    /// The frame is told: the memory of the one before the last is free again.
    pub fn next(&self) {
        let mut c = self.copied.lock();
        *c = (0, c.0, self.small.at.load(Relaxed).min(self.small.size));
        for p in [&self.small, &self.large] {
            p.most.fetch_max(p.at.swap(0, Relaxed), Relaxed);
        }
        {
            let mut p = self.pieces.lock();
            let now = std::mem::take(&mut p.0);
            for i in 0..4 {
                p.1[i] = p.1[i].max(now[i]);
            }
        }
        self.epoch.fetch_add(1, Release);
        self.turn.fetch_add(1, AcqRel);
    }
    /// The most a frame took of both kinds since this was last asked, and what didn't fit.
    pub fn used(&self) -> ([u64; 2], u64) {
        ([self.small.most.swap(0, Relaxed), self.large.most.swap(0, Relaxed)], self.over.swap(0, Relaxed))
    }
    /// The most large pieces a frame took since this was last asked: those the processor writes (count, bytes), those the card writes.
    pub fn pieces(&self) -> [u64; 4] {
        std::mem::take(&mut self.pieces.lock().1)
    }
}
