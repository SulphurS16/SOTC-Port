//! What a chosen program is given the next time it runs: its user registers and the memory they lead to (`native watch HASH`).

use crate::Core;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::*};

static LEFT: AtomicU32 = AtomicU32::new(0);
static WANTED: Mutex<(String, u32, Option<u32>)> = Mutex::new((String::new(), 0, None));

/// Watches the next runs of programs whose name has `name` in it; `words`: how much of each table to show; `only`: the run to
/// show, counted from the first.
pub fn ask(name: &str, runs: u32, words: u32) {
    *WANTED.lock() = (name.to_string(), words, None);
    LEFT.store(runs, Release);
}

#[inline]
pub fn on() -> bool {
    LEFT.load(Relaxed) > 0
}

fn line(a: u64, at: u32, w: &[u32]) -> String {
    let f = |v: u32| {
        let x = f32::from_bits(v);
        if v == 0 { "0".into() } else if x.is_finite() && (1e-6..1e9).contains(&x.abs()) { format!("{x}") } else { format!("{v:#x}") }
    };
    format!("  {a:#x}+{at:#05x}: {}", w.iter().map(|v| f(*v)).collect::<Vec<_>>().join("  "))
}

/// Says what a program is given, if it is watched.
pub fn say(core: &Core, what: &str, name: &str, user: &[u32]) {
    let (wanted, words, _) = &*WANTED.lock();
    if !name.contains(wanted.as_str()) {
        return;
    }
    LEFT.fetch_sub(1, AcqRel);
    gpu::say(0, &format!("watch: {what} {name}: registers {user:x?}"));
    let mut seen = vec![];
    // Pointers in the registers, then those in what they lead to.
    let mut next: Vec<(u64, u32)> = user.chunks(2).filter(|c| c.len() == 2).map(|c| (c[0] as u64 | (c[1] as u64) << 32, 0)).collect();
    while let Some((a, depth)) = next.pop() {
        if a & 3 != 0 || a < 1 << 32 || seen.contains(&a) || core.space.find(a).is_none() || core.space.find(a + *words as u64 * 4).is_none() {
            continue;
        }
        seen.push(a);
        let n = if depth == 0 { 32 } else { *words };
        // SAFETY: memory of the game that the card is shown, so it is there.
        let w: Vec<u32> = (0..n as u64).map(|i| unsafe { std::ptr::read_unaligned((a + i * 4) as *const u32) }).collect();
        gpu::say(0, &format!("watch: at {a:#x} ({depth} steps away)"));
        for (i, c) in w.chunks(8).enumerate() {
            if c.iter().any(|v| *v != 0) {
                gpu::say(0, &line(a, i as u32 * 32, c));
            }
        }
        if depth == 0 {
            next.extend(w.chunks(2).map(|c| (c[0] as u64 | (c[1] as u64) << 32, depth + 1)));
        }
    }
}
