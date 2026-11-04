//! Recent events by guest address, for following how a range of guest memory
//! came to hold what it holds (SOTC_ADDRLOG=1; control `addrlog <addr> <hex
//! bytes>` logs those overlapping it): file reads, mapping changes, the VRAM
//! mirror's invalidations and copy-ins.

use std::collections::VecDeque;

const KEEP: usize = 1 << 19;

struct Event {
    what: &'static str,
    lo: u64,
    hi: u64,
    flip: u64,
    extra: u64,
}

static EVENTS: parking_lot::Mutex<VecDeque<Event>> = parking_lot::Mutex::new(VecDeque::new());

/// SOTC_ADDRLOG=<hex address>: on, for events above that address (0: off,
/// 1: all).
fn floor() -> Option<u64> {
    static ON: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_ADDRLOG").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).filter(|&v| v != 0))
}

pub fn enabled() -> bool {
    floor().is_some()
}

pub fn note(what: &'static str, lo: u64, hi: u64, extra: u64) {
    if !floor().is_some_and(|f| hi > f) {
        return;
    }
    let flip = crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
    let mut g = EVENTS.lock();
    if g.len() >= KEEP {
        g.pop_front();
    }
    g.push_back(Event { what, lo, hi, flip, extra });
}

/// Logs the events overlapping [lo, hi), the last `max` of them.
pub fn report(lo: u64, hi: u64, max: usize) {
    let g = EVENTS.lock();
    let hits: Vec<&Event> = g.iter().filter(|e| e.lo < hi && lo < e.hi).collect();
    crate::info!("addrlog {lo:#x}-{hi:#x}: {} events of {} kept", hits.len(), g.len());
    for e in hits.iter().skip(hits.len().saturating_sub(max)) {
        crate::info!("addrlog: flip {} {} {:#x}-{:#x} ({:#x})", e.flip, e.what, e.lo, e.hi, e.extra);
    }
}
