//! A trail of marks behind every dispatch and pass, to find out what the card was doing when it stopped answering
//! (`SOTC_NATIVE_TRAIL=1`; slow, for looking for faults only).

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
pub fn traced(l: Vec<Step>) {
    TRACE.lock().extend(l);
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

pub fn start(g: &'static Gpu) {
    let on = std::env::var("SOTC_NATIVE_TRAIL").is_ok_and(|v| v == "1");
    TRAIL.set(on.then(|| g.readback_buffer(MARKS as u64 * 4).ok()).flatten().map(|buffer| Trail { buffer, next: AtomicU32::new(1), steps: Default::default() })).ok();
}

#[inline]
pub fn on() -> Option<&'static Trail> {
    TRAIL.get().and_then(|t| t.as_ref())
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
