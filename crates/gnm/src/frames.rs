//! Memory for what the processor tells the card anew each frame: constants, tables, moving vertices.
//!
//! - Small pieces, which are nearly all of them but only a megabyte or two, lie in ordinary memory, and what a frame has
//!   written goes to a twin in video memory in front of the frame's lists (`copies`): the processor may read it again (the
//!   frame builder follows the programs' tables), the card finds it close by.
//! - Large pieces are never read back; they lie in video memory the processor writes directly, where there is some (a few dozen
//!   MiB are enough; every card lends that much), else where the card fetches them from.
//! - Where the driver maps its memory at addresses the game's descriptions of buffers can't name (under Wine on Linux), both lie in
//!   memory of the process's own, at an address of our choice, which the card is shown (`own`).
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
    /// The large memory in the processor's memory with a twin in video memory (`SOTC_FRAME_TWIN=1`, where none is written directly):
    /// what the processor wrote is copied at the flip, in front of the frame's lists, as for the small pieces; `large_copied` as
    /// `copied`. Pieces the card writes (`take_written`) are copied too: the processor sets them up first while the frame is told
    /// (the static world's counters are zeroed then, on the game's workers), and each place is copied once, before the card writes
    /// there. (Kept out of the copy, the counters were never zeroed for the card and it hung.)
    large_twin: Option<(Buffer, &'static Buffer)>,
    large_copied: Mutex<(u64, u64, u64)>,
    /// Pieces only the card writes and reads (`take_card`), in video memory of the arena's whatever becomes of the large part: in
    /// memory over the bus each of the decals' indirect draws fetched its arguments across it and the static world's counters were
    /// counted up there (2026-12-23).
    card: Part,
}

/// Bytes a frame for pieces only the card writes (at the plain 70 KiB).
pub const CARD: u64 = 1 << 20;

thread_local! {
    /// The thread's own piece: the turn it was taken in, where it goes on, where it ends.
    static PIECE: Cell<(u64, u64, u64)> = const { Cell::new((u64::MAX, 0, 0)) };
}

/// Descriptions of buffers hold 44 bits of an address.
const MOST: u64 = 1 << 44;

/// What the system does for this: no longer choose addresses of a window of 4 GiB, by its number; memory for good at an address of ours, so many bytes.
pub struct System<'a> {
    pub avoid: &'a dyn Fn(u64),
    pub place: &'a dyn Fn(u64, u64) -> Option<*mut u8>,
}

/// A buffer the processor can write, at an address whose windows nobody else needs. Err: there is none; with the address where the driver puts its memory, if descriptions of buffers can't name that.
fn mapped(space: &Space, avoid: &dyn Fn(u64), quiet: bool, make: impl Fn() -> Result<Buffer, String>) -> Result<Buffer, Option<u64>> {
    // (`SOTC_HIGH=1`, a test: as if the driver put it there.)
    let high = std::env::var("SOTC_HIGH").is_ok_and(|v| v == "1");
    let mut tries = vec![];
    for _ in 0..16 {
        match make() {
            Ok(b) => {
                let a = b.ptr() as u64;
                // (A driver that does so once does so always.)
                if a + b.size >= MOST || high {
                    return Err(Some(a));
                }
                if space.free(a, b.size) {
                    return Ok(b);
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
    Err(None)
}

/// Memory of the process's own, shown to the card, at an address whose windows nobody else needs.
fn own(g: &'static Gpu, space: &Space, place: &dyn Fn(u64, u64) -> Option<*mut u8>, size: u64) -> Option<Buffer> {
    if g.caps.import == 0 {
        return None;
    }
    let size = size.next_multiple_of(g.caps.import.max(64 << 10));
    // (Most windows are the game's or begin with something else: every address descriptions can name is tried until one is free.)
    (1..MOST >> 32).map(|w| w << 32).filter(|a| space.free(*a, size)).find_map(|a| {
        let p = place(a, size)?;
        // SAFETY: the system's for good (`System::place`), and nothing has been written there.
        unsafe { g.import(p, size) }.map_err(|e| gpu::say(2, &format!("memory for what changes each frame, of our own: {e}"))).ok()
    })
}

impl Frames {
    /// `small`, `large`: bytes of each kind for one frame.
    /// `card`: the arena's video memory for `CARD` bytes a frame of pieces only the card touches.
    pub fn new(g: &'static Gpu, space: &Space, small: u64, large: u64, system: &System, card: Option<u64>) -> Frames {
        let avoid = system.avoid;
        let part = |base, size| Part { base, size, at: AtomicU64::new(0), most: AtomicU64::new(0) };
        let mut f = Frames {
            epoch: AtomicU64::new(0),
            turn: AtomicU64::new(0),
            small: part(0, small),
            large: part(0, large),
            from: None,
            to: None,
            copied: Mutex::default(),
            over: AtomicU64::new(0),
            pieces: Mutex::default(),
            large_twin: None,
            large_copied: Mutex::default(),
            card: part(card.unwrap_or(0), CARD),
        };
        // (Video memory the processor writes directly is small without resizable BAR (214 MiB here), and the driver and other programs
        // take some of it: 96 MiB was refused at the start on 2026-12-22, and the large pieces went where the card fetches them over the
        // bus, about 5 GB/s: the 4 MB of the static world's instance data took the card 0.77 ms of each frame at the plain. So the most
        // of it there is, in steps, before memory over the bus.)
        let mut direct = true;
        let mut steps: Vec<u64> = [large, 32 << 20, 24 << 20, 16 << 20].into_iter().filter(|&n| n <= large).collect();
        steps.dedup();
        // (`GPU_WITHOUT=direct`: none, as on a device without it.)
        let (mut made, mut high) = (None, None);
        for &n in steps.iter().filter(|_| g.caps.direct_memory != 0) {
            match mapped(space, avoid, true, || g.direct_buffer(n * FRAMES)) {
                Ok(b) => made = Some((b, n)),
                Err(h) => high = h,
            }
            if made.is_some() || high.is_some() {
                break;
            }
        }
        let twin = std::env::var("SOTC_FRAME_TWIN").is_ok_and(|v| v == "1");
        if made.is_none() {
            direct = false;
            if twin {
                if let (Ok(b), Ok(t)) = (mapped(space, avoid, false, || g.staging_buffer(large * FRAMES)), g.buffer(large * FRAMES)) {
                    f.large.base = b.ptr() as u64;
                    space.add(f.large.base, t, Twin::Same);
                    let to = space.find(f.large.base).map(|x| x.0);
                    f.large_twin = to.map(|to| (b, to));
                }
            } else {
                let b = if high.is_some() { None } else { mapped(space, avoid, false, || g.upload_buffer(large * FRAMES)).map_err(|h| high = h).ok() };
                made = b.or_else(|| own(g, space, system.place, large * FRAMES)).map(|b| (b, large));
            }
        }
        if let Some((b, n)) = made {
            f.large.base = b.ptr() as u64;
            f.large.size = n;
            space.add(f.large.base, b, Twin::No);
        }
        let b = if high.is_some() { None } else { mapped(space, avoid, false, || g.readback_buffer(small * FRAMES)).map_err(|h| high = h).ok() };
        let b = b.or_else(|| own(g, space, system.place, small * FRAMES));
        if let Some(a) = high {
            gpu::say(1, &format!("the driver puts its memory at {a:#x}, beyond what the game's descriptions of buffers can name: memory of the port's own stands in"));
        }
        if let (Some(b), Ok(twin)) = (b, g.buffer(small * FRAMES)) {
            f.small.base = b.ptr() as u64;
            space.add(f.small.base, twin, Twin::Same);
            f.to = space.find(f.small.base).map(|x| x.0);
            f.from = Some(b);
        }
        let where_ = if direct { "in video memory written directly" } else if f.large_twin.is_some() { "copied into video memory in front of each frame's lists" } else { "where the card fetches them over the bus" };
        let there = f.small.base != 0 && f.large.base != 0;
        gpu::say(if there { 0 } else { 2 }, &format!("{FRAMES} x {} + {} MiB for what changes each frame, at {:#x} and {:#x} (the large pieces {where_})", small >> 20, f.large.size >> 20, f.small.base, f.large.base));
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
    /// Memory of this frame only the card writes and reads, in video memory (the processor must not touch it: what it needs set
    /// first, the arena sets on the card, `Arena::zero`); else as `take_written`.
    pub fn take_card(&self, bytes: u64, alignment: u64) -> Option<u64> {
        let alignment = alignment.max(16);
        self.card.take(self.epoch.load(Relaxed), bytes + alignment).map(|a| a.next_multiple_of(alignment)).or_else(|| self.take_written(bytes, alignment))
    }
    /// Whether `address` is among the pieces only the card touches.
    pub fn is_card(&self, address: u64) -> bool {
        self.card.base != 0 && address >= self.card.base && address < self.card.base + FRAMES * self.card.size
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
            self.take_large(epoch, one)
        } else if one > CHUNK / 2 {
            self.small.take(epoch, one)
        } else {
            self.small.take(epoch, CHUNK).inspect(|first| PIECE.set((turn, first.next_multiple_of(alignment) + bytes, first + CHUNK)))
        };
        // (A full kind borrows from the other.)
        let a = a.or_else(|| if bytes > LARGE { self.small.take(epoch, one) } else { self.take_large(epoch, one) });
        if a.is_none() {
            self.over.fetch_add(bytes, Relaxed);
        }
        a.map(|a| a.next_multiple_of(alignment))
    }

    fn take_large(&self, epoch: u64, n: u64) -> Option<u64> {
        self.large.take(epoch, n)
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
    pub fn copies(&self) -> Vec<(bool, u64, u64)> {
        let mut c = self.copied.lock();
        self.turn.fetch_add(1, AcqRel);
        let epoch = self.epoch.load(Relaxed);
        let at = self.small.at.load(Relaxed).min(self.small.size);
        let l = [(epoch, c.0, at), (epoch + FRAMES - 1, c.1, c.2)];
        (c.0, c.1) = (at, c.2);
        let mut out: Vec<(bool, u64, u64)> = l.into_iter().filter(|x| x.2 > x.1).map(|(e, from, to)| (false, e % FRAMES * self.small.size + from, to - from)).collect();
        if self.large_twin.is_some() {
            let mut c = self.large_copied.lock();
            let at = self.large.at.load(Relaxed).min(self.large.size);
            let l = [(epoch, c.0, at), (epoch + FRAMES - 1, c.1, c.2)];
            (c.0, c.1) = (at, c.2);
            out.extend(l.into_iter().filter(|x| x.2 > x.1).map(|(e, from, to)| (true, e % FRAMES * self.large.size + from, to - from)));
        }
        out
    }
    pub(crate) fn copy(&self, c: &mut Commands, l: &[(bool, u64, u64)]) {
        for &(large, at, n) in l {
            if large {
                if let Some((from, to)) = &self.large_twin {
                    c.copy_buffer(from, at, to, at, n);
                }
            } else if let (Some(from), Some(to)) = (&self.from, self.to) {
                c.copy_buffer(from, at, to, at, n);
            }
        }
    }

    /// The frame is told: the memory of the one before the last is free again.
    pub fn next(&self) {
        let mut c = self.copied.lock();
        *c = (0, c.0, self.small.at.load(Relaxed).min(self.small.size));
        if self.large_twin.is_some() {
            let mut l = self.large_copied.lock();
            *l = (0, l.0, self.large.at.load(Relaxed).min(self.large.size));
        }

        for p in [&self.small, &self.large, &self.card] {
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
