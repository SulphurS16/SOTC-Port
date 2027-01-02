//! The game's meshes on cards with little memory: what programs read of them lies on the card, all else in the PC's memory where the card hasn't room for it beside enough textures.
//!
//! Standing at the plain the card reads 260 of the 1,810 MiB of buffers the game has there, and 665 in a whole turn of the camera (2026-12-26). So a mesh's data, which never changes, keeps
//! the address the game knows it by, in windows where nothing else lies (`START`), and may lie anywhere: programs look its place up in a table with a row for every page of 32 KiB
//! (`shaders::Options::heat`, `emit::memory::sharp`; the port's own by `Still::find`). The row also has the block's number, which a few vertices and lanes of each frame write down as read
//! (`wishes`). By that blocks come and go: copied beside the drawing, then their rows are told anew between two frames. **Nothing is ever missing**: what lies in the PC's memory is read
//! from there, only slower.
//!
//! (That small cards need only what is read is another port's find, its `render::heat`. How is this port's own: there every address goes through such a table anyway. Memory
//! bound anew behind the same addresses would have needed no table at all, but NVIDIA's driver binds nothing but the card's own there.)

use crate::arena::Blocks;
use gpu::{Access, Buffer, Commands, Gpu, Queue};
use parking_lot::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Where such blocks have their addresses (two windows of 4 GiB, `shaders::STILL`), and how large a page is.
pub const START: u64 = (shaders::STILL as u64) << 33;
pub const END: u64 = START + (2 << 32);
const PAGE: u64 = 1 << shaders::PAGE_SHIFT;
/// Blocks have numbers from 1 on; so many at most.
const MOST: usize = shaders::HEAT_WORDS as usize;
/// Memory is taken in pieces of so many bytes, the card's and the PC's; blocks from a quarter of that on have one of their own.
const CHUNK: [u64; 2] = [8 << 20, 16 << 20];
/// Frames a place is kept for after its block has gone from it.
const KEPT: u64 = 4;
/// A block nobody has read for so long may leave the card when room is needed; and for so long the room of what was read isn't given to textures: a player who looks around sees it again.
const COLD: Duration = Duration::from_secs(4);
const COLD_FOR_TEXTURES: Duration = Duration::from_secs(20);
/// How often it is thought over what comes and goes, and how much at once.
const EVERY: Duration = Duration::from_millis(100);
const ONCE: u64 = 48 << 20;

/// How far the card is filled, of so many bytes the system grants: from here on what nobody reads leaves it, and textures go no further either (`native::pool`).
///
/// Both have to go by the same number, and what is read has to come beyond it (`LAST`). Until 0.1.5 textures went to 97 % less 100 MB and nothing came above 94 %, which is the same on the 4 GB this was tuned for.
/// On a player's RTX 2070 Super the textures stood 113 MiB above it once they had filled the card: 1.3 GB of meshes had left it in two seconds, none ever came back, up to 170 MiB of each frame were read over the bus, 25 ms
/// instead of 10 (issue 22, 2027-01-02).
pub fn most(granted: u64) -> u64 {
    (granted / 100 * 94).min((granted / 100 * 97).saturating_sub(100 << 20))
}
/// What is read comes to the card up to so many hundredths of what is granted. (From 97 on textures go to the PC's memory themselves, `gpu::Memory`.)
const LAST: u64 = 96;

/// Where there is room for all of them (`Still::roomy`) so much stays free when they come back unasked, and so much comes at once.
const FREE: u64 = 192 << 20;
const UNASKED: u64 = CHUNK[0];

/// Pieces of memory for what moves, made by a thread nobody waits for: those that are there, with their side and since when, and those asked for. (The driver takes 12 ms for 16 MiB of the PC's memory on that player's
/// PC. Made where they were needed, on the thread that builds the frames, they held up thirty frames in two seconds.)
#[derive(Default)]
struct Made {
    there: Vec<(usize, Buffer, Instant)>,
    asked: Vec<(usize, u64)>,
    /// When there was none to be had last, and how often that was.
    none: Option<Instant>,
    times: u32,
}
/// So long nobody is asked again then.
const NONE: Duration = Duration::from_secs(3);
/// So long one waits for somebody who needs it.
const UNUSED: Duration = Duration::from_secs(5);
/// How soon it is looked again after pieces were asked for.
const SOON: Duration = Duration::from_millis(15);

/// Where data lies: on the card (0) or in the PC's memory (1), in which piece, where in it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Place {
    side: usize,
    chunk: u32,
    at: u64,
}

/// A piece of memory with room for blocks.
struct Chunk {
    buffer: Arc<Buffer>,
    room: Room,
}
/// The free stretches of a piece.
#[derive(Default)]
struct Room {
    size: u64,
    free: u64,
    /// By where they begin.
    holes: BTreeMap<u64, u64>,
}
impl Room {
    fn new(size: u64) -> Room {
        Room { size, free: size, holes: BTreeMap::from([(0, size)]) }
    }
    /// The smallest hole that takes `n` bytes.
    fn fits(&self, n: u64) -> Option<u64> {
        self.holes.iter().filter(|h| *h.1 >= n).min_by_key(|h| *h.1).map(|h| *h.0)
    }
    fn take(&mut self, at: u64, n: u64) {
        let have = self.holes.remove(&at).unwrap();
        if have > n {
            self.holes.insert(at + n, have - n);
        }
        self.free -= n;
    }
    fn give(&mut self, at: u64, n: u64) {
        self.free += n;
        let (mut a, mut n) = (at, n);
        if let Some((&b, &m)) = self.holes.range(..a).next_back().filter(|h| h.0 + h.1 == a) {
            self.holes.remove(&b);
            (a, n) = (b, n + m);
        }
        if let Some(m) = self.holes.remove(&(a + n)) {
            n += m;
        }
        self.holes.insert(a, n);
    }
}

/// The card's or the PC's part.
#[derive(Default)]
struct Side {
    chunks: Vec<Option<Chunk>>,
}
impl Side {
    /// Room for a block, in the fullest piece that has it, so that the others empty; None: a new piece is needed.
    fn place(&mut self, n: u64, not: &[u32]) -> Option<(u32, u64)> {
        let l = self.chunks.iter().enumerate().filter_map(|(i, c)| c.as_ref().map(|c| (i as u32, c))).filter(|(i, c)| !not.contains(i) && c.room.free >= n);
        let (_, i, at) = l.filter_map(|(i, c)| c.room.fits(n).map(|at| (c.room.free, i, at))).min()?;
        self.chunks[i as usize].as_mut().unwrap().room.take(at, n);
        Some((i, at))
    }
    fn add(&mut self, c: Chunk) -> u32 {
        let i = self.chunks.iter().position(|c| c.is_none()).unwrap_or_else(|| {
            self.chunks.push(None);
            self.chunks.len() - 1
        });
        self.chunks[i] = Some(c);
        i as u32
    }
    fn give(&mut self, chunk: u32, at: u64, n: u64) {
        let Some(c) = self.chunks[chunk as usize].as_mut() else { return };
        c.room.give(at, n);
        if c.room.free == c.room.size {
            self.chunks[chunk as usize] = None;
        }
    }
    /// Pieces that lie half empty or more, to be cleared: what is in them, `most` bytes at most, goes to the others, which have room for twice as much. (Of blocks of all ages, as they
    /// come and go, the longest used one keeps a piece: after half a minute's ride 386 MiB were taken for 113, 2026-12-26.) None while little lies empty.
    fn clear(&self, most: u64) -> Vec<u32> {
        let l: Vec<(u64, u64)> = self.chunks.iter().map(|c| c.as_ref().map_or((0, 0), |c| (c.room.size - c.room.free, c.room.size))).collect();
        cleared(&l, most).into_iter().map(|i| i as u32).collect()
    }
    /// Bytes in use, and taken.
    fn used(&self) -> (u64, u64) {
        self.chunks.iter().flatten().fold((0, 0), |s, c| (s.0 + c.room.size - c.room.free, s.1 + c.room.size))
    }
}

/// `Side::clear` by what of each piece is used and how large it is.
fn cleared(pieces: &[(u64, u64)], most: u64) -> Vec<u64> {
    let (used, taken) = pieces.iter().fold((0, 0), |s, p| (s.0 + p.0, s.1 + p.1));
    if taken - used <= (used / 4).max(4 * CHUNK[0]) {
        return vec![];
    }
    let mut l: Vec<(u64, u64)> = pieces.iter().enumerate().filter(|(_, p)| p.1 == CHUNK[0] && p.0 <= p.1 / 2).map(|(i, p)| (p.0, i as u64)).collect();
    l.sort_unstable();
    let (mut moved, mut free, mut out) = (0, taken - used, vec![]);
    for (n, i) in l {
        free -= CHUNK[0] - n;
        if moved + n > most || free < 2 * (moved + n) {
            break;
        }
        moved += n;
        out.push(i);
    }
    out
}

struct Block {
    address: u64,
    bytes: u64,
    place: Place,
    /// The frame it came in: its data goes to the card with that one or the next.
    laid: u64,
    /// On its way to another place.
    moving: bool,
    /// The game gave it back.
    gone: bool,
    /// When a program was last seen reading it.
    read: Option<Instant>,
}

struct Move {
    number: u16,
    to: Place,
}

#[derive(Default)]
struct All {
    frame: u64,
    addresses: Blocks,
    /// By their number (the first is nobody's), and numbers free again.
    blocks: Vec<Option<Block>>,
    free: Vec<u16>,
    /// By where they begin.
    by: BTreeMap<u64, u16>,
    sides: [Side; 2],
    /// Pages whose rows are to be told: a block's number, or none.
    tell: Vec<u16>,
    /// Blocks given back, and places left, with the frame that was.
    gone: VecDeque<(u64, u16)>,
    left: VecDeque<(u64, Place, u64)>,
    /// Copies under way: the submission that makes them.
    coming: Vec<(u64, Vec<Move>)>,
    at: Option<Instant>,
    said: Said,
}
/// Counted for the log: blocks and bytes that came to the card and left it, and how often there was no room for what is read.
#[derive(Default, Clone, Copy)]
struct Said {
    came: [u64; 2],
    left: [u64; 2],
    full: u64,
}

/// Bytes of meshes: on the card and read by nobody for a while, which go when something else wants the room; in the PC's memory and read lately; in the PC's memory in all.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Wants {
    pub cold: u64,
    pub near: u64,
    pub away: u64,
}

pub struct Still {
    g: &'static Gpu,
    /// For each page the address its data has for the card, and in the upper 16 bits the block's number.
    table: Buffer,
    all: Mutex<All>,
    made: Arc<Mutex<Made>>,
    /// Textures have enough beside all meshes: these belong on the card, read or not.
    roomy: std::sync::atomic::AtomicBool,
}

/// So much is taken of a piece for `n` bytes.
fn size(n: u64) -> u64 {
    n.max(1).next_multiple_of(256)
}

impl Still {
    /// None: there is no memory for the table.
    pub fn new(g: &'static Gpu) -> Option<Still> {
        let table = g.buffer(shaders::PAGES as u64 * 8).ok()?;
        let mut a = All { blocks: vec![None], ..Default::default() };
        a.addresses.hole(START, END - START);
        Some(Still { g, table, all: Mutex::new(a), made: Default::default(), roomy: Default::default() })
    }
    pub(crate) fn table(&self) -> u64 {
        self.table.address
    }
    /// Whether textures have enough beside all meshes.
    pub fn roomy(&self, yes: bool) {
        self.roomy.store(yes, std::sync::atomic::Ordering::Relaxed);
    }
    pub fn has(&self, address: u64) -> bool {
        (START..END).contains(&address)
    }

    /// Room in a side for a block; `not`: in other pieces than those, and `new`: in a new one if need be.
    fn place(&self, a: &mut All, side: usize, bytes: u64, not: &[u32], new: bool) -> Option<Place> {
        let n = size(bytes);
        let alone = n > CHUNK[side] / 4;
        if !alone && let Some((chunk, at)) = a.sides[side].place(n, not) {
            return Some(Place { side, chunk, at });
        }
        if !new {
            return None;
        }
        let whole = if alone { n.next_multiple_of(64 << 10) } else { CHUNK[side] };
        let b = if side == 0 { self.g.buffer(whole) } else { self.g.far_buffer(whole) };
        let buffer = match b {
            Ok(b) => Arc::new(b),
            Err(e) => {
                gpu::say(1, &format!("no memory for the game's meshes: {e}"));
                return None;
            }
        };
        let mut room = Room::new(whole);
        room.take(0, n);
        let chunk = a.sides[side].add(Chunk { buffer, room });
        Some(Place { side, chunk, at: 0 })
    }

    /// Room for a block that moves while frames are built: where there is some, or in a piece that was made for it. Err: how large a one it needs.
    fn place_moved(&self, a: &mut All, side: usize, bytes: u64, not: &[u32]) -> Result<Place, u64> {
        if let Some(p) = self.place(a, side, bytes, not, false) {
            return Ok(p);
        }
        let n = size(bytes);
        let whole = if n > CHUNK[side] / 4 { n.next_multiple_of(64 << 10) } else { CHUNK[side] };
        let mut l = self.made.lock();
        let i = l.there.iter().position(|x| x.0 == side && x.1.size == whole).ok_or(whole)?;
        let buffer = Arc::new(l.there.swap_remove(i).1);
        let mut room = Room::new(whole);
        room.take(0, n);
        let chunk = a.sides[side].add(Chunk { buffer, room });
        Ok(Place { side, chunk, at: 0 })
    }
    /// Has pieces made, as many as `wanted` names beyond those that are there or on their way. False: none are to come.
    fn make(&self, mut wanted: Vec<(usize, u64)>) -> bool {
        let mut l = self.made.lock();
        if wanted.is_empty() || l.none.is_some_and(|t| t.elapsed() < NONE) {
            return false;
        }
        for h in l.there.iter().map(|x| (x.0, x.1.size)).chain(l.asked.iter().copied()) {
            if let Some(i) = wanted.iter().position(|w| *w == h) {
                wanted.swap_remove(i);
            }
        }
        if wanted.is_empty() {
            return true;
        }
        l.asked.extend(&wanted);
        let (g, made, all) = (self.g, self.made.clone(), wanted.clone());
        let work = move || {
            for (side, whole) in wanted {
                let b = if side == 0 { g.buffer(whole) } else { g.far_buffer(whole) };
                let mut l = made.lock();
                l.asked.iter().position(|x| *x == (side, whole)).map(|i| l.asked.swap_remove(i));
                match b {
                    Ok(b) => l.there.push((side, b, Instant::now())),
                    Err(e) => {
                        (l.none, l.times) = (Some(Instant::now()), l.times + 1);
                        if l.times <= 5 {
                            gpu::say(1, &format!("no memory for the game's meshes: {e}"));
                        }
                    }
                }
            }
        };
        let made = std::thread::Builder::new().name("meshes' memory".into()).spawn(work).is_ok();
        if !made {
            l.asked.retain(|x| !all.contains(x));
        }
        made
    }

    /// An address for a block of `n` bytes that never changes; None: there is no room.
    pub(crate) fn take(&self, n: u64) -> Option<u64> {
        // (While a place loads all of its meshes come at once. Those that find the card filled go to the PC's memory, and what is read of them follows. Where there is room for all it is filled only near its end: with the
        // smaller cards' 70 % every mesh met on a ride was first read over the bus on cards of 8 GB, while a gigabyte of theirs lay empty.)
        let roomy = self.roomy.load(std::sync::atomic::Ordering::Relaxed);
        let full = self.g.video_memory().is_some_and(|[granted, used]| if roomy { used + n + FREE > most(granted) } else { used > granted / 100 * 70 });
        let mut a = self.all.lock();
        let number = match a.free.pop() {
            Some(n) => n,
            None if a.blocks.len() < MOST => {
                a.blocks.push(None);
                (a.blocks.len() - 1) as u16
            }
            None => return None,
        };
        let place = match self.place(&mut a, full as usize, n, &[], true) {
            Some(p) => p,
            None => {
                let Some(p) = self.place(&mut a, !full as usize, n, &[], true) else {
                    a.free.push(number);
                    return None;
                };
                p
            }
        };
        let Some(address) = a.addresses.take(n.max(1).next_multiple_of(PAGE)) else {
            a.sides[place.side].give(place.chunk, place.at, size(n));
            a.free.push(number);
            return None;
        };
        let laid = a.frame;
        a.blocks[number as usize] = Some(Block { address, bytes: n, place, laid, moving: false, gone: false, read: None });
        a.by.insert(address, number);
        a.tell.push(number);
        Some(address)
    }
    /// The game gave a block back; lists of the last frames may still read it.
    pub(crate) fn give(&self, address: u64) {
        let mut a = self.all.lock();
        let Some(&n) = a.by.get(&address) else { return };
        let frame = a.frame;
        if let Some(b) = a.blocks[n as usize].as_mut().filter(|b| !b.gone) {
            b.gone = true;
            a.gone.push_back((frame, n));
        }
    }

    /// Where an address lies now, and how many bytes of its block follow.
    pub fn find(&self, address: u64) -> Option<(Arc<Buffer>, u64, u64)> {
        let a = self.all.lock();
        let (&from, &n) = a.by.range(..=address).next_back()?;
        let b = a.blocks[n as usize].as_ref()?;
        let at = address - from;
        let c = a.sides[b.place.side].chunks[b.place.chunk as usize].as_ref()?;
        (at < b.bytes).then(|| (c.buffer.clone(), b.place.at + at, b.bytes - at))
    }
    /// Where the block ends in which an address lies.
    pub(crate) fn end(&self, address: u64) -> Option<u64> {
        self.find(address).map(|x| address + x.2)
    }

    /// Whether rows of the table wait to be told.
    pub(crate) fn waits(&self) -> bool {
        !self.all.lock().tell.is_empty()
    }
    /// Tells them, among the copies before a frame's lists.
    pub(crate) fn tell(&self, c: &mut Commands) {
        let mut a = self.all.lock();
        let l = std::mem::take(&mut a.tell);
        for n in l {
            let Some(b) = a.blocks[n as usize].as_ref() else { continue };
            let Some(k) = a.sides[b.place.side].chunks[b.place.chunk as usize].as_ref() else { continue };
            let at = k.buffer.address + b.place.at;
            let rows: Vec<u32> = (0..b.bytes.max(1).div_ceil(PAGE)).flat_map(|i| [(at + i * PAGE) as u32, ((at + i * PAGE) >> 32) as u32 | (n as u32) << 16]).collect();
            for (i, r) in rows.chunks(16384).enumerate() {
                c.write_buffer(&self.table, ((b.address - START) / PAGE + i as u64 * 8192) * 8, r);
            }
        }
    }

    /// A frame has gone to the card. Returns the addresses of blocks that are gone for good.
    pub(crate) fn frame(&self) -> Vec<u64> {
        let mut a = self.all.lock();
        let a = &mut *a;
        a.frame += 1;
        let frame = a.frame;
        // Copies that are there: from the next lists on their blocks are read in their new places.
        let done = self.g.finished();
        let (over, on): (Vec<_>, Vec<_>) = std::mem::take(&mut a.coming).into_iter().partition(|x| x.0 <= done);
        a.coming = on;
        for m in over.into_iter().flat_map(|x| x.1) {
            let Some(b) = a.blocks[m.number as usize].as_mut() else { continue };
            b.moving = false;
            let (old, n) = (std::mem::replace(&mut b.place, m.to), size(b.bytes));
            a.left.push_back((frame, old, n));
            a.tell.push(m.number);
        }
        while a.left.front().is_some_and(|x| x.0 + KEPT <= frame) {
            let (_, p, n) = a.left.pop_front().unwrap();
            a.sides[p.side].give(p.chunk, p.at, n);
        }
        let mut gone = vec![];
        // (One on its way waits for the copy's end.)
        while let Some(&(f, n)) = a.gone.front().filter(|x| x.0 + KEPT <= frame) {
            if a.blocks[n as usize].as_ref().is_some_and(|b| b.moving) {
                break;
            }
            a.gone.pop_front();
            let _ = f;
            let Some(b) = a.blocks[n as usize].take() else { continue };
            a.sides[b.place.side].give(b.place.chunk, b.place.at, size(b.bytes));
            a.by.remove(&b.address);
            a.addresses.give(b.address);
            a.free.push(n);
            gone.push(b.address);
        }
        gone
    }

    /// `read`: for each block's number zero where a program read it since the last time (`Wishes::heat`).
    pub fn feel(&self, read: &[u32]) {
        let now = Instant::now();
        let mut a = self.all.lock();
        for (n, w) in read.iter().enumerate() {
            if *w == 0 && let Some(Some(b)) = a.blocks.get_mut(n) {
                b.read = Some(now);
            }
        }
    }

    /// Now and then: what is read comes to the card, what nobody reads leaves it when room is short. `wanted`: so many bytes something else would like (textures).
    pub fn sort(&self, wanted: u64) {
        let now = Instant::now();
        let mut guard = self.all.lock();
        let a = &mut *guard;
        if a.at.is_some_and(|t| now - t < EVERY) || !a.coming.is_empty() {
            return;
        }
        a.at = Some(now);
        self.made.lock().there.retain(|x| now - x.2 < UNUSED);
        let Some([granted, used]) = self.g.video_memory() else { return };
        let most = most(granted);
        let frame = a.frame;
        let still = |b: &Block| !b.moving && !b.gone && b.laid + 3 <= frame;
        // What is read and lies in the PC's memory: small ones first, which are the most for their bytes.
        let mut near: Vec<(u64, u16)> = vec![];
        let mut cold: Vec<(Option<Instant>, u16, u64)> = vec![];
        for (n, b) in a.blocks.iter().enumerate() {
            let Some(b) = b.as_ref().filter(|b| still(b)) else { continue };
            let since = b.read.map(|t| now - t);
            if b.place.side == 1 && since.is_some_and(|s| s < Duration::from_millis(700)) {
                near.push((size(b.bytes), n as u16));
            } else if b.place.side == 0 && since.is_none_or(|s| s > COLD) {
                cold.push((b.read, n as u16, size(b.bytes)));
            }
        }
        near.sort_unstable();
        let need: u64 = near.iter().map(|x| x.0).sum();
        let mut out = vec![];
        let mut over = (used + need.min(ONCE) + wanted).saturating_sub(most);
        if over > 0 {
            // (Never read first, then what was read longest ago.)
            cold.sort_unstable_by_key(|x| x.0);
            let mut sum = 0;
            for (_, n, b) in cold {
                if over == 0 || sum >= ONCE {
                    break;
                }
                out.push(n);
                sum += b;
                over = over.saturating_sub(b);
            }
        }
        let mut room = (granted / 100 * LAST).saturating_sub(used).min(ONCE);
        let mut come = vec![];
        for (b, n) in near {
            if b > room {
                a.said.full += 1;
                break;
            }
            room -= b;
            come.push(n);
        }
        // Those that had to go come back where there is room for all, a few at a time and only while nobody waits for any.
        if come.is_empty() && out.is_empty() && self.roomy.load(std::sync::atomic::Ordering::Relaxed) {
            let mut room = most.saturating_sub(used + FREE).min(UNASKED);
            for (n, b) in a.blocks.iter().enumerate() {
                let Some(b) = b.as_ref().filter(|b| still(b) && b.place.side == 1 && size(b.bytes) <= room) else { continue };
                room -= size(b.bytes);
                come.push(n as u16);
            }
        }
        // Pieces of the card's memory that lie nearly empty are cleared.
        let bytes = |a: &All, l: &[u16]| l.iter().map(|n| size(a.blocks[*n as usize].as_ref().unwrap().bytes)).sum::<u64>();
        let clear = a.sides[0].clear(ONCE.saturating_sub(bytes(a, &out) + bytes(a, &come)));
        let within: Vec<u16> = if clear.is_empty() {
            vec![]
        } else {
            let there = |b: &Block| still(b) && b.place.side == 0 && clear.contains(&b.place.chunk);
            a.blocks.iter().enumerate().filter_map(|(n, b)| b.as_ref().filter(|b| there(b)).map(|_| n as u16)).filter(|n| !out.contains(n)).collect()
        };
        if out.is_empty() && come.is_empty() && within.is_empty() {
            return;
        }
        // Where each goes, as far as there are places; the others when there are some.
        let (mut moves, mut copies, mut lack, mut small) = (vec![], vec![], vec![], [0; 2]);
        for (l, side, moved) in [(out, 1, true), (come, 0, true), (within, 0, false)] {
            for n in l {
                let (bytes, from) = {
                    let b = a.blocks[n as usize].as_ref().unwrap();
                    (b.bytes, b.place)
                };
                let not: &[u32] = if side == 0 { &clear } else { &[] };
                let to = match if moved { self.place_moved(a, side, bytes, not) } else { self.place(a, side, bytes, not, false).ok_or(0) } {
                    Ok(to) => to,
                    Err(0) => break,
                    Err(whole) => {
                        if whole == CHUNK[side] { small[side] += size(bytes) } else { lack.push((side, whole)) }
                        continue;
                    }
                };
                let at = |p: Place| a.sides[p.side].chunks[p.chunk as usize].as_ref().map(|k| (k.buffer.clone(), p.at));
                let (Some(f), Some(t)) = (at(from), at(to)) else { break };
                copies.push((f, t, size(bytes)));
                a.blocks[n as usize].as_mut().unwrap().moving = true;
                moves.push(Move { number: n, to });
                if from.side != side {
                    let s = if side == 0 { &mut a.said.came } else { &mut a.said.left };
                    (s[0], s[1]) = (s[0] + 1, s[1] + bytes);
                }
            }
        }
        (0..2).for_each(|s| lack.extend((0..small[s].div_ceil(CHUNK[s])).map(|_| (s, CHUNK[s]))));
        if self.make(lack) {
            a.at = now.checked_sub(EVERY - SOON);
        }
        if moves.is_empty() {
            return;
        }
        let sent = self.g.commands_on(Queue::Copies).and_then(|mut c| {
            c.buffers(Access::All, Access::CopyFrom);
            c.barriers();
            for ((f, o), (t, q), n) in &copies {
                c.copy_buffer(f, *o, t, *q, (*n).min(f.size - o).min(t.size - q));
            }
            c.buffers(Access::CopyTo, Access::All);
            c.barriers();
            // (Behind all that was sent so far: what filled these blocks is part of it.)
            let after = self.g.next_submission() - 1;
            self.g.submit_on(Queue::Copies, vec![c.finish()], after, &[], None)
        });
        match sent {
            Ok(n) => a.coming.push((n, moves)),
            Err(e) => {
                gpu::say(1, &format!("meshes stay where they are: {e}"));
                for m in moves {
                    let b = a.blocks[m.number as usize].as_mut().unwrap();
                    b.moving = false;
                    let n = size(b.bytes);
                    a.sides[m.to.side].give(m.to.chunk, m.to.at, n);
                }
            }
        }
    }

    /// What the room for everything else depends on.
    pub fn wants(&self) -> Wants {
        let now = Instant::now();
        let a = self.all.lock();
        a.blocks.iter().flatten().filter(|b| !b.gone).fold(Wants::default(), |mut s, b| {
            let (n, lately) = (size(b.bytes), b.read.is_some_and(|t| now - t < COLD_FOR_TEXTURES));
            if b.place.side == 1 {
                s.away += n;
                s.near += if lately { n } else { 0 };
            } else if !lately {
                s.cold += n;
            }
            s
        })
    }
    /// Bytes of blocks, and taken for them: on the card, in the PC's memory.
    pub fn used(&self) -> [(u64, u64); 2] {
        let a = self.all.lock();
        [a.sides[0].used(), a.sides[1].used()]
    }
    /// For the log.
    pub fn status(&self) -> String {
        let a = self.all.lock();
        let [(card, taken), (pc, away)] = [a.sides[0].used(), a.sides[1].used()].map(|x| (x.0 >> 20, x.1 >> 20));
        let now = Instant::now();
        let read: u64 = a.blocks.iter().flatten().filter(|b| b.read.is_some_and(|t| now - t < COLD)).map(|b| b.bytes).sum();
        let missing: u64 = a.blocks.iter().flatten().filter(|b| b.place.side == 1 && b.read.is_some_and(|t| now - t < COLD)).map(|b| b.bytes).sum();
        let s = a.said;
        format!(
            "{} meshes' buffers: {card} MiB on the card ({taken} taken), {pc} in the PC's memory ({away} taken); {} MiB read in the last seconds, {} of them over the bus; since the start {} came to the card with {} MiB, {} left it with {}, {} times there was no room",
            a.by.len(),
            read >> 20,
            missing >> 20,
            s.came[0],
            s.came[1] >> 20,
            s.left[0],
            s.left[1] >> 20,
            s.full
        )
    }
    /// Whether a block was read in the last seconds (`native heat`).
    pub fn warm(&self, address: u64) -> bool {
        let a = self.all.lock();
        a.by.get(&address).and_then(|n| a.blocks[*n as usize].as_ref()).is_some_and(|b| b.read.is_some_and(|t| t.elapsed() < COLD))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn room_joins_again() {
        let mut r = Room::new(4096);
        r.take(0, 1024);
        r.take(1024, 1024);
        r.take(2048, 2048);
        assert_eq!((r.free, r.fits(1)), (0, None));
        r.give(1024, 1024);
        assert_eq!((r.fits(1024), r.fits(1025)), (Some(1024), None));
        r.give(0, 1024);
        r.give(2048, 2048);
        assert_eq!((r.free, r.holes.len(), r.fits(4096)), (4096, 1, Some(0)));
        // The smallest hole that fits.
        r.take(0, 256);
        r.take(256, 512);
        r.take(768, 1024);
        r.give(256, 512);
        assert_eq!((r.fits(512), r.fits(600)), (Some(256), Some(1792)));
    }

    /// Which pieces are cleared: the emptiest, as many as the others have room for, and none while little lies empty.
    #[test]
    fn half_empty_pieces_are_cleared() {
        let few = |l: &[u64]| {
            let mut n = l.to_vec();
            n.sort_unstable();
            n
        };
        // (The free bytes alone count here: what a piece's holes are is `Room`'s.)
        let side = |used: &[u64]| -> Vec<(u64, u64)> { used.iter().map(|u| (*u << 20, CHUNK[0])).collect() };
        assert_eq!(few(&cleared(&side(&[8, 8, 8, 8, 1, 7]), 48 << 20)), [0; 0]);
        assert_eq!(few(&cleared(&side(&[1, 2, 1, 7, 2, 1, 6, 1]), 48 << 20)), [0, 2, 5, 7]);
        assert_eq!(few(&cleared(&side(&[1, 2, 1, 7, 2, 1, 6, 1]), 2 << 20)), [0, 2]);
    }

    /// Addresses in the windows the programs know by their number.
    #[test]
    fn windows_are_the_programs() {
        assert_eq!((START >> 33) as u32, shaders::STILL);
        assert_eq!((END - START) / PAGE, shaders::PAGES as u64);
        assert!(START >= crate::arena::START && END <= crate::arena::END);
    }
}
