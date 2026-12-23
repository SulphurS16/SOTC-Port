//! Buckets of draws the card makes its commands for itself (`Caps::generated`, `VK_EXT_device_generated_commands`).
//!
//! The static world draws each pass as a few hundred buckets, nearly every one with a pipeline of its own, and at most places
//! nine in ten of them draw nothing in that view: changing between their pipelines was much of the card's time (`STATUS.md`,
//! fifth turn). Here a program of the caller's, after the culling, writes each pass's lists: one entry for each bucket that
//! has something to draw, in the order the buckets came, for each group of buckets alike in everything but their programs
//! (`Prepared::group`). The card then makes the commands of each list itself: a group's pipelines are one set, its state is set
//! once (`Context::draw_generated`).

use crate::programs::{Planned, Programs};
use gpu::{Buffer, GeneratedSet, Gpu, Pipeline};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Whether buckets are drawn so where the device can (the control command `native generated on|off`, to compare).
pub static ON: AtomicBool = AtomicBool::new(true);

pub fn on(g: &Gpu) -> bool {
    g.caps.generated && ON.load(Relaxed)
}

/// Whether the card's lists are drawn (`GNM_GENERATED=lists`: they are made, but the buckets drawn one by one, to tell
/// faults of the making from faults of the drawing).
pub fn drawn() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("GNM_GENERATED").is_ok_and(|v| v == "lists"))
}

/// A pass whose lists are copied where the processor can read them, after the next frame (`native generated show`).
pub static SHOW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Words of an entry as the card reads it (`gpu::GENERATED_ENTRY` bytes), and of a template the processor writes: the entry
/// with the most draws it may have in its last word, then the address of its bucket's counter.
pub const ENTRY_WORDS: usize = gpu::GENERATED_ENTRY as usize / 4;
pub const TEMPLATE_WORDS: usize = ENTRY_WORDS + 2;

/// How many pipelines one set holds at most.
const MOST: u32 = 4096;

/// Pipelines alike but for their programs, in the order draws first named them; the card's set of them once it is made.
pub struct Set {
    pixel: bool,
    made: OnceLock<Option<GeneratedSet>>,
    inner: Mutex<Inner>,
}
struct Inner {
    list: Vec<&'static Planned>,
    places: HashMap<usize, u32>,
    /// Places the card's set has its pipeline in.
    written: usize,
}

static SETS: Mutex<Option<HashMap<u64, &'static Set>>> = Mutex::new(None);

/// The set of pipelines alike in `group` (`Prepared::group`); `pixel`: they have a pixel program. (Never freed: some hundred in
/// the whole game.)
pub fn set(group: u64, pixel: bool) -> &'static Set {
    let mut s = SETS.lock();
    s.get_or_insert_with(HashMap::new)
        .entry(group)
        .or_insert_with(|| Box::leak(Box::new(Set { pixel, made: OnceLock::new(), inner: Mutex::new(Inner { list: vec![], places: HashMap::new(), written: 0 }) })))
}

impl Set {
    /// A pipeline's place in the set, given it the first time; None: the set is full.
    pub fn place(&self, p: &'static Planned) -> Option<u32> {
        let mut i = self.inner.lock();
        let k = p as *const Planned as usize;
        if let Some(&n) = i.places.get(&k) {
            return Some(n);
        }
        let n = i.list.len() as u32;
        if n >= MOST {
            return None;
        }
        i.list.push(p);
        i.places.insert(k, n);
        Some(n)
    }

    /// While commands are made: the card's set with a pipeline in every place below `upto`, and its first pipeline (bound
    /// before its lists are drawn). None: not to be had (a pipeline can't be made, or the card refused the set).
    pub fn ready(&'static self, g: &'static Gpu, programs: &Programs, upto: u32) -> Option<(&'static GeneratedSet, &'static Pipeline)> {
        // (Under the lock: the set is changed by one thread at a time, as the interface asks.)
        let mut i = self.inner.lock();
        let first: &'static Planned = *i.list.first()?;
        let p0 = first.get(programs)?;
        let set = self
            .made
            .get_or_init(|| {
                g.generated_set(p0, self.pixel, MOST).map_err(|e| gpu::say(1, &format!("a set of pipelines for commands the card makes: {e}"))).ok()
            })
            .as_ref()?;
        // (The first pipeline is in place 0 from the set's making.)
        if i.written == 0 {
            gpu::say(0, &format!("a set of pipelines for commands the card makes ({} pipelines so far, pixel programs: {})", i.list.len(), self.pixel));
        }
        i.written = i.written.max(1);
        while i.written < (upto as usize).min(i.list.len()) {
            let p = i.list[i.written].get(programs)?;
            set.write(i.written as u32, p);
            i.written += 1;
        }
        Some((set, p0))
    }
}

/// The card's work memory for making commands, a part for each of the last frames: what one frame takes is free again once the
/// card has finished the frame that took it `PARTS` frames before.
const PARTS: usize = 3;
struct Work {
    buffer: Buffer,
    part: u64,
    /// Which part this frame takes from, how much of it is taken, and the submission that last took each.
    now: usize,
    used: u64,
    taken: [u64; PARTS],
    waited: bool,
}
static WORK: Mutex<Option<Work>> = Mutex::new(None);

/// `bytes` of work memory aligned to `align` for this frame, of the kinds `types`: (address, size). None: there is none.
pub fn work(g: &'static Gpu, bytes: u64, align: u64, types: u32) -> Option<(u64, u64)> {
    let mut w = WORK.lock();
    let align = align.max(1);
    loop {
        if let Some(x) = w.as_mut() {
            if !x.waited {
                // (The frame that last took this part was submitted `PARTS` frames ago: nearly always finished.)
                g.wait(x.taken[x.now]);
                x.waited = true;
            }
            let base = x.buffer.address + x.now as u64 * x.part;
            let at = (base + x.used).next_multiple_of(align) - base;
            if at + bytes <= x.part {
                x.used = at + bytes;
                return Some((base + at, bytes));
            }
        }
        // (Too small for a frame: made larger. What frames took of the old buffer stays until the card is done with them.)
        let part = w.as_ref().map_or(4 << 20, |x| x.part * 2).max((bytes + align).next_power_of_two());
        if part > 256 << 20 {
            return None;
        }
        let b = g.preprocess_buffer(part * PARTS as u64, types).map_err(|e| gpu::say(1, &format!("work memory for commands the card makes: {e}"))).ok()?;
        gpu::say(0, &format!("work memory for commands the card makes: {} MiB", (part * PARTS as u64) >> 20));
        let now = w.as_ref().map_or(0, |x| x.now);
        *w = Some(Work { buffer: b, part, now, used: 0, taken: [0; PARTS], waited: true });
    }
}

/// The frame submitted last had parts of itself submitted again, up to `submission`: with the same work memory.
pub fn again(submission: u64) {
    if let Some(w) = WORK.lock().as_mut() {
        let k = (w.now + PARTS - 1) % PARTS;
        w.taken[k] = w.taken[k].max(submission);
    }
}

/// The frame whose commands were made is submitted as `submission`: the next takes the next part.
pub fn submitted(submission: u64) {
    if let Some(w) = WORK.lock().as_mut() {
        w.taken[w.now] = submission;
        w.now = (w.now + 1) % PARTS;
        w.used = 0;
        w.waited = false;
    }
}
