//! The order of a frame's compute work. The game has the card wait after nearly every step, as if each needed the one before;
//! most have nothing to do with each other. What a step touches is known from its program and its registers
//! (`shaders::Reach`), so steps are put on levels: those of one level run at the same time, and the card waits only between
//! levels.
//!
//! A step never moves past a pass, steps the game itself doesn't separate by a wait aren't separated here either, and a label
//! comes after all that came before it: whoever waits for it takes all of that for done.
//!
//! Registers lead to tables in memory, which have to be read here too: those each frame is told lie where the processor can
//! read them, small ones that never change are kept beside the card's (`arena`), and where the game has the card copy a table
//! first, the copy is followed (`Copies`).

use crate::Core;
use crate::arena::Kept;
use crate::crew::Crew;
use crate::space::Space;
use crate::tape::{Step, Tape, What};
use parking_lot::Mutex;
use shaders::{ANY, How, Touch};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Compute work with nothing else in between: each step by its list, its number there, how many waits of the game's lie before
/// it, and its number in the frame (as the game recorded them, whichever of the card's queues each goes to).
#[derive(Default)]
pub struct Run {
    pub steps: Vec<(u32, u32, u32, u32)>,
    /// The same in their new order, with the level of each.
    pub placed: Vec<(u32, u32, u32)>,
    /// The next list begins with draws that read arguments.
    pub read_after: bool,
}

/// Steps and levels of the last frame, and steps of which not everything they write is known.
pub static COUNTS: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];
/// Microseconds spent on the frames since this was last asked: following copies, looking at steps, putting them on levels; and
/// how many frames that was.
pub static SPENT: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];

/// Lists kept from frame to frame: making them anew on several threads at once costs more than filling them.
#[derive(Default)]
pub struct Scratch {
    all: Vec<(u32, u32, u32)>,
    pieces: Vec<Mutex<Looked>>,
    firsts: Vec<usize>,
}

/// The same for each thread that puts steps on levels.
#[derive(Default)]
struct Levels {
    cuts: Vec<u64>,
    images: Vec<u64>,
    last: Vec<Last>,
    found: Vec<(u32, u32, How)>,
    ends: Vec<usize>,
    epochs: Vec<u32>,
}
thread_local! {
    static LEVELS: std::cell::RefCell<Levels> = std::cell::RefCell::default();
}

/// What some steps touch, one after another.
#[derive(Default)]
struct Looked {
    touches: Vec<Touch>,
    /// For each step where its touches end, and what it is.
    ends: Vec<(u32, Kind)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// All it touches is known.
    Known,
    /// It may write more.
    Unknown,
    /// It says that all before it is done.
    Label,
}

/// Steps one thread looks at in one go.
const PIECE: usize = 48;

// --- Copies ---------------------------------------------------------------------------------------------------------------------

/// Larger copies hold no tables.
const COPY: u64 = 8 << 10;

/// What the game's copy programs put where, as far as the processor can read what they copy.
#[derive(Default)]
pub struct Copies {
    /// The programs, by the hash of their code.
    programs: Vec<u64>,
    /// The last of each place in earlier frames.
    before: BTreeMap<u64, Vec<u32>>,
    /// Those of this frame, by place; for each the steps that did it and from where.
    now: BTreeMap<u64, (u64, Vec<(u32, u64)>)>,
}

impl Copies {
    /// Programs that do nothing but copy a buffer to the beginning of another.
    pub fn follow(&mut self, programs: &[u64]) {
        self.programs.extend_from_slice(programs);
    }
    fn is_one(&self, s: &Step) -> bool {
        s.program.is_some_and(|p| self.programs.contains(&p.code))
    }
    /// A word as a step (by its number in the frame) finds it.
    fn read(&self, address: u64, step: u32, space: &Space) -> Option<u32> {
        if let Some((to, (n, l))) = self.now.range(..=address).next_back() {
            if address - to < *n {
                if let Some(c) = l.iter().filter(|c| c.0 < step).max_by_key(|c| c.0) {
                    return space.read(c.1 + (address - to));
                }
            }
        }
        self.word(address)
    }
    /// A word where copies of earlier frames went.
    pub(crate) fn word(&self, address: u64) -> Option<u32> {
        let (to, l) = self.before.range(..=address).next_back()?;
        l.get((address - to) as usize / 4).copied()
    }
    /// The frame is ordered: what its copies left stays known.
    fn over(&mut self, space: &Space) {
        for (to, (n, l)) in std::mem::take(&mut self.now) {
            let from = l.iter().max_by_key(|c| c.0).map_or(0, |c| c.1);
            let words = self.before.entry(to).or_default();
            words.clear();
            words.extend((0..n / 4).map(|i| space.read(from + i * 4).unwrap_or(0)));
        }
    }
}

// --- What steps touch -------------------------------------------------------------------------------------------------------------

/// Reads tables for steps; remembers the last kept one.
struct Reader<'a> {
    core: &'a Core,
    kept: &'a Kept,
    copies: &'a Copies,
    last: Cell<(u64, &'a [u32])>,
}

impl<'a> Reader<'a> {
    fn read(&self, address: u64, step: u32) -> Option<u32> {
        let own = self.core.space.read(address);
        // (Zeros in the card's kind of memory: what the card copied there the processor doesn't see.)
        if own.is_some_and(|w| w != 0 || self.core.space.sure(address)) {
            return own;
        }
        self.elsewhere(address, step).or(own)
    }
    fn elsewhere(&self, address: u64, step: u32) -> Option<u32> {
        let (at, l) = self.last.get();
        if address >= at && address - at < l.len() as u64 * 4 {
            return l.get((address - at) as usize / 4).copied();
        }
        if let Some((at, l)) = self.kept.range(..=address).next_back() {
            if address - at < l.len() as u64 * 4 {
                self.last.set((*at, l));
                return l.get((address - at) as usize / 4).copied();
            }
        }
        self.copies.read(address, step, &self.core.space)
    }

    /// What a step touches, added to `out`.
    fn look(&self, tape: &Tape, s: &Step, step: u32, out: &mut Vec<Touch>) -> Kind {
        let first = out.len();
        let all = match s.program {
            Some(p) => self.core.programs.shader(p).is_some_and(|x| x.reach.look(&s.words[..s.count as usize], &|a| self.read(a, step), out)),
            None => true,
        };
        // (A buffer without an end goes as far as the block it begins in.)
        for t in &mut out[first..] {
            if let Touch::Memory { from, to, .. } = t {
                if *to - *from > 1 << 28 && *to != u64::MAX {
                    if let Some(end) = self.core.arena.end(*from).or_else(|| self.core.frames()?.end(*from)) {
                        *to = end.min(*to);
                    }
                }
            }
        }
        out.extend_from_slice(&tape.touches[s.own.0 as usize..s.own.1 as usize]);
        for t in &out[first..] {
            if let Touch::Memory { from, to, how } = *t {
                if how != How::Read && to != u64::MAX && self.core.space.patchy(from) {
                    crate::watch::astray(s.program.map_or(0, |p| p.code), from, to);
                }
            }
        }
        if let What::Indirect { address, .. } = s.what {
            out.push(Touch::Memory { from: address, to: address + 12, how: How::Read });
        }
        match s.what {
            What::Write { shared: true, .. } => Kind::Label,
            _ if all => Kind::Known,
            _ => Kind::Unknown,
        }
    }
}

/// Puts the steps of each run in order. Returns how many steps there were, their levels, and how many may write more than is known.
pub fn order(core: &Core, crew: &Crew, lists: &[Tape], runs: &mut [Run]) -> [u32; 4] {
    let t = std::time::Instant::now();
    let spent = |i: usize, t: &mut std::time::Instant| {
        SPENT[i].fetch_add(t.elapsed().as_micros() as u32, Relaxed);
        *t = std::time::Instant::now();
    };
    let mut t = t;
    let mut scratch = core.scratch.lock();
    let Scratch { all, pieces, firsts } = &mut *scratch;
    all.clear();
    all.extend(runs.iter().flat_map(|r| r.steps.iter().map(|s| (s.0, s.1, s.3))));
    let all = &*all;
    let kept = core.arena.kept();
    let mut copies = core.copies.lock();
    // The copies first: others may find their tables there.
    for &(t, s, number) in all.iter() {
        let (tape, mut l) = (&lists[t as usize], vec![]);
        let s = &tape.steps[s as usize];
        if copies.is_one(s) {
            Reader { core, kept: &kept, copies: &copies, last: Cell::new((0, &[])) }.look(tape, s, number, &mut l);
            // (A table with the places, the source, the target.)
            let to = l.iter().find_map(|t| if let Touch::Memory { from, to, how: How::Written } = *t { Some((from, to - from)) } else { None });
            if let Some((to, n)) = to.filter(|x| x.1 <= COPY) {
                let from = l.iter().find_map(|t| if let Touch::Memory { from, to, how: How::Read } = *t { (to - from >= n && core.space.read(from).is_some()).then_some(from) } else { None });
                let x = copies.now.entry(to).or_default();
                match from {
                    Some(from) if x.0 == n || x.0 == 0 => {
                        x.0 = n;
                        x.1.push((number, from));
                    }
                    // (From where nobody can look: no longer known.)
                    _ => {
                        copies.now.remove(&to);
                        copies.before.remove(&to);
                    }
                }
            }
        }
    }
    spent(0, &mut t);
    // What each touches, on all threads.
    let n = all.len().div_ceil(PIECE);
    if pieces.len() < n {
        pieces.resize_with(n, Default::default);
    }
    let pieces = &pieces[..n];
    crew.run(n, &|i| {
        let mut g = pieces[i].lock();
        let l = &mut *g;
        l.touches.clear();
        l.ends.clear();
        let reader = Reader { core, kept: &kept, copies: &copies, last: Cell::new((0, &[])) };
        for k in i * PIECE..((i + 1) * PIECE).min(all.len()) {
            let tape = &lists[all[k].0 as usize];
            let kind = reader.look(tape, &tape.steps[all[k].1 as usize], all[k].2, &mut l.touches);
            l.ends.push((l.touches.len() as u32, kind));
        }
    });
    // SAFETY: nobody writes them any more while these live.
    let pieces: Vec<&Looked> = pieces.iter().map(|p| unsafe { &*p.data_ptr() }).collect();
    let touches = |i: usize| {
        let (l, k) = (pieces[i / PIECE], i % PIECE);
        let from = if k == 0 { 0 } else { l.ends[k - 1].0 };
        (&l.touches[from as usize..l.ends[k].0 as usize], l.ends[k].1)
    };
    drop((copies, kept));
    spent(1, &mut t);
    // Where each run begins among them.
    firsts.clear();
    firsts.push(0);
    for r in runs.iter() {
        firsts.push(firsts[firsts.len() - 1] + r.steps.len());
    }
    let firsts = &*firsts;
    let runs: Vec<Mutex<&mut Run>> = runs.iter_mut().map(Mutex::new).collect();
    let counts = [const { AtomicU32::new(0) }; 2];
    crew.run(runs.len(), &|i| {
        let mut r = runs[i].lock();
        let levels = LEVELS.with_borrow_mut(|x| {
            x.epochs.clear();
            x.epochs.extend(r.steps.iter().map(|s| s.2));
            let epochs = std::mem::take(&mut x.epochs);
            let mut l = levels(core, x, &epochs, &|k| touches(firsts[i] + k));
            x.epochs = epochs;
            let alone = alone();
            let every = alone.first() == Some(&u64::MAX) || APART.load(Relaxed) == 2;
            let big = APART.load(Relaxed) == 1;
            if !alone.is_empty() || big || every {
                // Programs whose groups have more than 64 lanes and use group memory each on a level of their own, after the rest
                // of theirs (`APART`); and as a trial the programs named in `SOTC_ALONE`.
                let key = |k: usize| {
                    let s = &r.steps[k];
                    let p = lists[s.0 as usize].steps[s.1 as usize].program;
                    let code = p.map(|p| p.code);
                    let apart = big && p.is_some_and(|p| p.source.threads().iter().product::<u32>() > 64 && p.source.rsrc2() >> 15 & 0x1FF != 0);
                    let named = if every { code.map_or(0, |c| c as usize) } else { code.and_then(|c| alone.iter().position(|a| *a == c)).map_or(0, |p| p + 1) };
                    (l[k], if apart { (1 << 32) + code.map_or(0, |c| c as u32 as usize) } else { named })
                };
                let keys: Vec<(u32, usize)> = (0..l.len()).map(key).collect();
                let mut all = keys.clone();
                all.sort_unstable();
                all.dedup();
                for (k, x) in keys.iter().enumerate() {
                    l[k] = all.binary_search(x).unwrap() as u32 + 1;
                }
            }
            l
        });
        let mut l: Vec<(u32, usize, usize)> = r.steps.iter().enumerate().map(|(k, s)| (levels[k], lists[s.0 as usize].steps[s.1 as usize].place(), k)).collect();
        // (Steps of one program together: each change of program costs.)
        l.sort_unstable();
        counts[0].fetch_add(l.last().map_or(0, |x| x.0), Relaxed);
        counts[1].fetch_add((0..l.len()).filter(|k| touches(firsts[i] + k).1 == Kind::Unknown).count() as u32, Relaxed);
        r.placed = l.iter().map(|x| (r.steps[x.2].0, r.steps[x.2].1, x.0)).collect();
        if let Some(w) = &*WHY.lock() {
            why(core, lists, &r, &levels, &|k| touches(firsts[i] + k), &mut w.lock());
        }
    });
    spent(2, &mut t);
    [all.len() as u32, all.len() as u32, counts[0].load(Relaxed), counts[1].load(Relaxed)]
}

/// Programs whose groups have more than 64 lanes and use group memory don't share a level with others (2026-12-23): at the plain at
/// 1440p the exposure's sum over rows (512 lanes, 2 KiB) beside the depth of field's amount (64 lanes, in wave mode) took 0.41 ms
/// together, 0.016 and 0.095 apart, and the two others of that level ran as fast with either as alone (run 20261223-042612, -042800).
/// 0: no; 1: those (the default); 2: every program apart (a trial).
pub static APART: AtomicU32 = AtomicU32::new(1);

/// (`SOTC_ALONE=HASH,...`, a trial for timing) programs whose steps get levels of their own.
fn alone() -> &'static [u64] {
    static A: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    // (`all`: every program on a level of its own.)
    A.get_or_init(|| std::env::var("SOTC_ALONE").map(|v| if v == "all" { vec![u64::MAX] } else { v.split(',').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).collect() }).unwrap_or_default())
}

/// A frame's compute work is all in order: what its copies left stays known; its figures.
pub fn frame_over(core: &Core, counts: [u32; 4]) {
    core.copies.lock().over(&core.space);
    SPENT[3].fetch_add(1, Relaxed);
    COUNTS[0].store(counts[1], Relaxed);
    COUNTS[1].store(counts[2], Relaxed);
    COUNTS[2].store(counts[3], Relaxed);
}

/// Where the reasons go for what waits for what, while they are asked for.
pub static WHY: Mutex<Option<Mutex<Vec<String>>>> = Mutex::new(None);

/// From a run's last level back: one step of each level, and what made it wait for one of the level before.
fn why<'a>(core: &Core, lists: &[Tape], r: &Run, levels: &[u32], touches: &dyn Fn(usize) -> (&'a [Touch], Kind), out: &mut Vec<String>) {
    let step = |k: usize| &lists[r.steps[k].0 as usize].steps[r.steps[k].1 as usize];
    let show = |t: &Touch| match *t {
        Touch::Memory { to: u64::MAX, .. } => "any memory".to_string(),
        Touch::Memory { from, to, how } => format!("{how:?} {from:#x}+{:#x}", to - from),
        Touch::Image { number: ANY, .. } => "any image".to_string(),
        Touch::Image { number, how } => format!("{how:?} {}", core.textures.called(number)),
    };
    let top = levels.iter().copied().max().unwrap_or(0);
    let mut text = format!("{} steps on {top} levels\n", levels.len());
    let mut at = levels.iter().position(|l| *l == top);
    while let Some(k) = at {
        let (t, kind) = touches(k);
        let mut reason = String::new();
        at = None;
        for j in (0..k).rev().filter(|j| levels[*j] + 1 == levels[k] && r.steps[*j].2 < r.steps[k].2) {
            let (u, other) = touches(j);
            let hit = t.iter().flat_map(|a| u.iter().map(move |b| (a, b))).find(|x| match *x {
                (Touch::Memory { from: a, to: b, how: h }, Touch::Memory { from: c, to: d, how: i }) => a < d && c < b && meet(*h, *i),
                (Touch::Image { number: a, how: h }, Touch::Image { number: b, how: i }) => meet(*h, *i) && (*a == ANY || *b == ANY || core.textures.whose(*a) == core.textures.whose(*b)),
                _ => false,
            });
            reason = match hit {
                Some((a, b)) => format!("{} after {}", show(a), show(b)),
                None if kind == Kind::Label => "a label".into(),
                None if kind == Kind::Unknown => "it may write anything".into(),
                None if other == Kind::Unknown => "after one that may write anything".into(),
                None => continue,
            };
            at = Some(j);
            break;
        }
        text += &format!("  {:4} {}   <- {reason}\n", levels[k], step(k).title());
    }
    out.push(text);
}

// --- Levels -----------------------------------------------------------------------------------------------------------------------

/// The last level a place was touched on, in each way.
#[derive(Clone, Copy, Default)]
struct Last([u32; 4]);

/// Whether two touches of one place need an order.
fn meet(a: How, b: How) -> bool {
    a != b || a == How::Written
}
const HOWS: [How; 4] = [How::Read, How::Added, How::Appended, How::Written];

/// The level of each step, from 1 on. `epochs`: how many of the game's waits lie before each; `touches`: what each touches, and
/// what it is.
fn levels<'a>(core: &Core, x: &mut Levels, epochs: &[u32], touches: &dyn Fn(usize) -> (&'a [Touch], Kind)) -> Vec<u32> {
    let n = epochs.len();
    if n == 1 {
        return vec![1];
    }
    // Only what is written can make a step wait: memory cut at the ends of all that is written, and the images written.
    let Levels { cuts, images, last, found, ends, .. } = x;
    cuts.clear();
    images.clear();
    for k in 0..n {
        for t in touches(k).0 {
            match *t {
                Touch::Memory { from, to, how } if how != How::Read => cuts.extend([from, to]),
                Touch::Image { number, how } if how != How::Read => images.push(core.textures.whose(number)),
                _ => {}
            }
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    images.sort_unstable();
    images.dedup();
    let parts = cuts.len().saturating_sub(1);
    // The places a touch falls on: parts of the memory, then the images.
    let places = |t: &Touch| match *t {
        Touch::Memory { from, to, .. } => {
            let a = cuts.partition_point(|c| *c <= from).saturating_sub(1);
            a..cuts.partition_point(|c| *c < to).min(parts).max(a)
        }
        Touch::Image { number: ANY, .. } => parts..parts + images.len(),
        Touch::Image { number, .. } => match images.binary_search(&core.textures.whose(number)) {
            Ok(i) => parts + i..parts + i + 1,
            Err(_) => 0..0,
        },
    };
    last.clear();
    last.resize(parts + images.len(), Last::default());
    let mut out = vec![0u32; n];
    let (mut floor, mut top) = (0, 0);
    let mut i = 0;
    while i < n {
        // All steps up to the game's next wait see what came before them, not each other.
        let end = i + epochs[i..].iter().position(|e| *e != epochs[i]).unwrap_or(n - i);
        found.clear();
        ends.clear();
        let before = top;
        for k in i..end {
            let (l, kind) = touches(k);
            let mut after = if kind == Kind::Known { floor } else { before };
            for t in l {
                let (Touch::Memory { how, .. } | Touch::Image { how, .. }) = *t;
                let p = places(t);
                if p.is_empty() {
                    continue;
                }
                for x in &last[p.clone()] {
                    after = HOWS.iter().zip(x.0).filter(|h| meet(*h.0, how)).fold(after, |a, h| a.max(h.1));
                }
                found.push((p.start as u32, p.end as u32, how));
            }
            ends.push(found.len());
            out[k] = after + 1;
            top = top.max(after + 1);
        }
        let mut from = 0;
        for (k, &to) in (i..end).zip(ends.iter()) {
            for &(a, b, how) in &found[from..to] {
                for x in &mut last[a as usize..b as usize] {
                    let x = &mut x.0[how as usize];
                    *x = out[k].max(*x);
                }
            }
            from = to;
            if touches(k).1 == Kind::Unknown {
                floor = floor.max(out[k]);
            }
        }
        i = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::Copies;

    #[test]
    fn words_are_found_where_copies_went() {
        let mut c = Copies::default();
        c.before.insert(0x30_0000_0040, vec![7, 8, 9]);
        c.before.insert(0x30_0000_1000, vec![1]);
        assert_eq!([0x3C, 0x40, 0x48, 0x4C, 0x1000, 0x1004].map(|a| c.word(0x30_0000_0000 + a)), [None, Some(7), Some(9), None, Some(1), None]);
    }
}
