//! A trail of marks behind every dispatch and pass, to find out what the card was doing when it stopped answering
//! (`SOTC_NATIVE_TRAIL=1`; a frame takes four times as long, for looking for faults only). It comes by itself in the start after one that lost the card in its first minutes, and for as long only
//! (`native::lost_before`): on cards nobody here has, the player's next log then says at which program it was.

use gpu::{Access, Buffer, Commands, Gpu};
use parking_lot::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::*};

const MARKS: u32 = 1 << 18;

pub struct Trail {
    buffer: Buffer,
    next: AtomicU32,
    /// What was submitted, in order: each step's mark and name.
    steps: Mutex<std::collections::VecDeque<(u32, String)>>,
}

static TRAIL: OnceLock<Option<Trail>> = OnceLock::new();

/// A list of everything one frame did, without marks: lists begun while `TRACING` write down their steps.
pub static TRACING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static TRACE: Mutex<Vec<Step>> = Mutex::new(Vec::new());

/// What a list did, and where the arguments lie if the card made them.
pub struct Step {
    pub what: String,
    pub arguments: Option<(u64, u32)>,
}
#[inline]
pub fn tracing() -> bool {
    TRACING.load(Relaxed)
}
/// The parts of a frame are told by name for something else (`follow`).
pub static PARTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn traced(l: Vec<Step>) {
    TRACE.lock().extend(l);
}
/// Only the steps of the last `n` frames stay (each frame's end is a step that begins with `===`).
pub fn keep_last(n: usize) {
    let mut t = TRACE.lock();
    let ends: Vec<usize> = t.iter().enumerate().filter(|(_, s)| s.what.starts_with("===")).map(|x| x.0).collect();
    if ends.len() > n {
        t.drain(..=ends[ends.len() - n - 1]);
    }
}
/// The steps so far, with the arguments as they stand in the game's memory now.
pub fn take_trace(space: &crate::space::Space) -> Vec<String> {
    let l = std::mem::take(&mut *TRACE.lock());
    l.into_iter()
        .map(|s| match s.arguments {
            Some((a, n)) => match (0..n as u64).map(|i| space.read(a + i * 4)).collect::<Option<Vec<_>>>() {
                Some(w) => format!("{} arguments at {a:#x} {w:?}", s.what),
                None => format!("{} arguments at {a:#x}, where only the card can look", s.what),
            },
            None => s.what,
        })
        .collect()
}

/// Times by the card's own clock, one entry where a part of a list ended: lists begun while `TIMING` take them.
pub static TIMING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static TIMES: Mutex<Vec<Vec<(u32, String)>>> = Mutex::new(Vec::new());
#[inline]
pub fn timing() -> bool {
    TIMING.load(Relaxed)
}
pub fn timed(list: Vec<(u32, String)>) {
    TIMES.lock().push(list);
}
/// What each part took in all and how often it came, longest first (nanoseconds); the card must have done them.
pub fn take_times(g: &Gpu) -> Vec<(f64, u32, String)> {
    let mut sums = std::collections::HashMap::<String, (f64, u32)>::new();
    for l in std::mem::take(&mut *TIMES.lock()) {
        let mut before = None;
        for (q, name) in l {
            let Some(t) = g.answer(gpu::Query::Time, q) else {
                g.forget(gpu::Query::Time, q);
                continue;
            };
            if let Some(b) = before {
                let s = sums.entry(name).or_default();
                s.0 += t.saturating_sub(b) as f64 * g.caps.timestamps_ns as f64;
                s.1 += 1;
            }
            before = Some(t);
        }
    }
    let mut l: Vec<_> = sums.into_iter().map(|(k, v)| (v.0, v.1, k)).collect();
    l.sort_by(|a, b| b.0.total_cmp(&a.0));
    l
}

/// Times of one frame as it really ran, whatever order its work was put in: entry by entry where a pass or a level ended.
/// Frames built while this isn't zero take them, and count it down.
pub static WHOLE: AtomicU32 = AtomicU32::new(0);
static FRAMES: Mutex<Vec<Vec<(u32, String, bool)>>> = Mutex::new(Vec::new());
/// Only the frame's beginning and end are taken (they hold nothing up).
pub static COARSE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Those of one list of commands; None: not wanted now.
#[derive(Default)]
pub struct Times(Option<Vec<(u32, String)>>, bool, bool);
/// `beside`: they are of the queue beside the first.
pub(crate) fn times(beside: bool) -> Times {
    Times((WHOLE.load(Relaxed) > 0).then(Vec::new), COARSE.load(Relaxed), beside)
}
impl Times {
    pub(crate) fn wanted(&self) -> bool {
        self.0.is_some()
    }
    /// Where the frame begins or ends.
    pub(crate) fn edge(&mut self, c: &mut Commands, what: impl FnOnce() -> String) {
        let coarse = std::mem::replace(&mut self.1, false);
        self.note(c, what);
        self.1 = coarse;
    }
    #[inline]
    pub(crate) fn note(&mut self, c: &mut Commands, what: impl FnOnce() -> String) {
        if let (Some(l), false) = (&mut self.0, self.1) {
            if let Some(q) = c.gpu().query(gpu::Query::Time) {
                c.note_time(q);
                l.push((q, what()));
            }
        }
    }
}
/// A frame's lists are made.
pub(crate) fn keep(l: Vec<Times>) {
    let l: Vec<_> = l.into_iter().filter_map(|t| Some((t.0?, t.2))).flat_map(|(l, b)| l.into_iter().map(move |(q, n)| (q, n, b))).collect();
    if !l.is_empty() {
        FRAMES.lock().push(l);
        WHOLE.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).ok();
    }
}
/// The frames whose times were taken: what each part took (nanoseconds), what it was, whether the queue beside the first did it,
/// and when it was over (nanoseconds from the frame's beginning). The card must have done them.
pub fn take_whole(g: &Gpu) -> Vec<Vec<(f64, String, bool, f64)>> {
    let mut out = vec![];
    for l in std::mem::take(&mut *FRAMES.lock()) {
        // (Each queue's parts follow each other.)
        let (mut before, mut f, mut begin) = ([None; 2], vec![], None);
        for (q, name, beside) in l {
            let Some(t) = g.answer(gpu::Query::Time, q) else {
                g.forget(gpu::Query::Time, q);
                continue;
            };
            let ns = |a: u64, b: u64| (b as f64 - a as f64) * g.caps.timestamps_ns as f64;
            // (A batch begins where its first mark is, not where the one before it ended.)
            let took = if name == BEGINS { 0.0 } else { before[beside as usize].map_or(0.0, |b| ns(b, t).max(0.0)) };
            if !beside && begin.is_none() {
                begin = Some(t);
            }
            f.push((took, name, beside, t));
            before[beside as usize] = Some(t);
        }
        let begin = begin.unwrap_or(0);
        out.push(f.into_iter().map(|(a, n, b, t)| (a, n, b, (t as f64 - begin as f64) * g.caps.timestamps_ns as f64)).collect());
    }
    out
}
/// Where the first queue's work of a frame begins, and each batch of the queue beside it.
pub(crate) const BEGINS: &str = "what came before";
/// Whether the names of a frame's parts are wanted.
#[inline]
pub fn naming() -> bool {
    PARTS.load(Relaxed) || tracing() || timing() || WHOLE.load(Relaxed) > 0 || on().is_some()
}

/// It is wanted (before `start`); it isn't any more.
pub static WANTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static ENOUGH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn enough() {
    ENOUGH.store(true, Relaxed);
}

pub fn start(g: &'static Gpu) {
    let on = WANTED.load(Relaxed) || std::env::var("SOTC_NATIVE_TRAIL").is_ok_and(|v| v == "1");
    TRAIL.set(on.then(|| g.readback_buffer(MARKS as u64 * 4).ok()).flatten().map(|buffer| Trail { buffer, next: AtomicU32::new(1), steps: Default::default() })).ok();
}

#[inline]
pub fn on() -> Option<&'static Trail> {
    TRAIL.get().and_then(|t| t.as_ref()).filter(|_| !ENOUGH.load(Relaxed))
}

impl Trail {
    /// The number of a new mark, and its name kept.
    pub fn number(&self, name: String, list: &mut Vec<(u32, String)>) -> u32 {
        let n = self.next.fetch_add(1, Relaxed);
        list.push((n, name));
        n
    }
    /// A mark after what was just recorded (outside a pass).
    pub fn mark(&self, c: &mut Commands, n: u32) {
        c.buffers(Access::All, Access::CopyTo);
        c.barriers();
        c.write_buffer(&self.buffer, (n % MARKS) as u64 * 4, &[n]);
        c.buffers(Access::CopyTo, Access::All);
        c.barriers();
    }
    pub fn submitted(&self, list: Vec<(u32, String)>) {
        let mut s = self.steps.lock();
        s.extend(list);
        let too_many = s.len().saturating_sub(MARKS as usize / 2);
        s.drain(..too_many);
    }
    /// The last steps the card finished and the first ones it didn't.
    pub fn report(&self) -> Vec<String> {
        let s = self.steps.lock();
        // SAFETY: the buffer is mapped and as long as that; the card writes whole words.
        let done = |n: u32| unsafe { (self.buffer.ptr() as *const u32).add((n % MARKS) as usize).read_volatile() } == n;
        let first = s.iter().position(|x| !done(x.0)).unwrap_or(s.len());
        s.iter().enumerate().skip(first.saturating_sub(6)).take(12).map(|(i, x)| format!("{} {}", if i < first { "done   " } else { "not yet" }, x.1)).collect()
    }
}
