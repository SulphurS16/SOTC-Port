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
            Some((a, n)) if space.find(a).is_some() => {
                // SAFETY: memory of the game that the card is shown.
                let w: Vec<u32> = (0..n as u64).map(|i| unsafe { std::ptr::read_volatile((a + i * 4) as *const u32) }).collect();
                format!("{} arguments at {a:#x} {w:?}", s.what)
            }
            Some((a, _)) => format!("{} arguments at {a:#x}, not shown to the card", s.what),
            None => s.what,
        })
        .collect()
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
    /// A mark after what was just recorded (outside a pass).
    pub fn mark(&self, c: &mut Commands, name: String, list: &mut Vec<(u32, String)>) {
        let n = self.next.fetch_add(1, Relaxed);
        c.buffers(Access::All, Access::CopyTo);
        c.barriers();
        c.write_buffer(&self.buffer, (n % MARKS) as u64 * 4, &[n]);
        c.buffers(Access::CopyTo, Access::All);
        c.barriers();
        list.push((n, name));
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
