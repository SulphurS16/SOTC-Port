//! The game's loading screen held while compute programs it loaded aren't made yet.
//!
//! At a start whose driver cache doesn't know the port's programs (a player's very first, or after a driver or port update) the
//! world stood still 30 s and more right after it showed: a frame waits for each compute pipeline its dispatches need, and one of
//! the game's workers made them one after another (`STATUS.md`, ninth turn). The game's flow waits for its area loader in loops
//! that yield a frame at a time while the loading screen is drawn (`st_gameflow` 0x7dfb70 at the start, 0x7e78a0 and 0x7def80,
//! the place changes 0x7860a0, the event demos' ops 0x708a60 and 0x7092a0; `ENGINE.md`, "The game's flow and its loading
//! screens"): each asks 0x4c47f0, which reads the loader's "loaded" byte (+0xa6 of the loader at `*(DAT_02ef8c08 + 0x58)`), and
//! every one of them only waits on it. Here, once a load is under way (the byte was seen 0 since the last "loaded", or the game
//! has just started), the answer stays "not yet" while the helpers haven't made the compute programs the place will want, unless
//! none more is made for `SOTC_HOLD_CAP` seconds: the game's own loading screen and its indicator go on instead of a frozen world. Which those are: the
//! ones earlier runs dispatched (`native-computes.txt`, after a driver or port update), or at a very first start, with no such list,
//! every compute program loaded (4,080 at the start, 52 s on this PC, 2026-12-22). With the programs in the caches that is a moment.
//!
//! Since 2026-12-23 the port carries a list of what its test runs met everywhere (`programs.list`), so that a very first start knows
//! them too. Where this driver hasn't compiled for this translator yet (`native-prepared.txt`), the first loading screen waits for
//! the compute programs and the draws' pipelines of that list, all of them: after it nothing known is compiled in play. How far it
//! is stands in the picture (`progress`).

use super::patch::{own, rd};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Instant;

own! {
    area_loaded: 0x4c47f0, fn(u64) -> u8, area_loaded;
}

/// A load is under way: the area loader was seen not loaded since the last answer "loaded" (at first, the start's own load).
static LOADING: AtomicBool = AtomicBool::new(true);

/// Since when it is, and for how many frames.
static SINCE: parking_lot::Mutex<Option<(Instant, u32)>> = parking_lot::Mutex::new(None);

/// When the game last asked for a place that wasn't there yet.
static ASKED: parking_lot::Mutex<Option<Instant>> = parking_lot::Mutex::new(None);
/// The game waits for a place at this moment. It takes its loading in steps, one a frame: a limit of 30 made starts some seconds longer (HISTORY.md, seventeenth turn, item 26), so
/// the limit waits as long as this says yes. (Not while the port holds the loading screen for its programs: more frames help nobody then. The finding is another port's, c9f1581.)
pub fn loading() -> bool {
    LOADING.load(Relaxed) && ASKED.lock().is_some_and(|t| t.elapsed().as_millis() < 100)
}

/// The hold under way: since when, what was left to make when it began, and how much was left when it last got less, and when.
struct Held {
    since: Instant,
    first: gnm::programs::Left,
    least: (usize, Instant),
}
static HELD: parking_lot::Mutex<Option<Held>> = parking_lot::Mutex::new(None);

/// The game's 0x4c47f0 (`mov al, [rdi+0xa6]; ret`), asked by its flow once a frame while it waits for a place to be loaded.
extern "sysv64" fn area_loaded(loader: u64) -> u8 {
    // SAFETY: the game passes its area loader, as to its own function.
    let v: u8 = unsafe { rd(loader + 0xa6) };
    let mut g = SINCE.lock();
    if v == 0 {
        LOADING.store(true, Relaxed);
        let l = g.get_or_insert((Instant::now(), 0));
        l.1 += 1;
        *ASKED.lock() = Some(Instant::now());
        return 0;
    }
    if LOADING.load(Relaxed) {
        if holds() {
            return 0;
        }
        LOADING.store(false, Relaxed);
        if let Some((since, frames)) = g.take() {
            crate::info!("native: a place was loaded in {:.2} s, {frames} frames", since.elapsed().as_secs_f32());
        }
    }
    v
}

/// What a hold waits for (`SOTC_HOLD_LOADING`): 1, the compute programs earlier runs dispatched, or every compute program where there
/// is no such list; 2, every compute program; 3, every program, the parts of draws' pipelines too.
fn left(mode: i64, l: &gnm::programs::Left) -> usize {
    match mode {
        1 if l.listed > 0 => l.kept + if gnm::gpu::CACHE_READ.load(Relaxed) == 0 { l.pipelines } else { 0 },
        1 | 2 => l.kept + l.computes,
        _ => l.kept + l.computes + l.others,
    }
}

/// How much of what the loading screen waits for is made, in percent, once it has waited two seconds.
pub fn progress() -> Option<u32> {
    let h = HELD.lock();
    let held = h.as_ref().filter(|h| h.since.elapsed().as_secs() >= 2)?;
    let mode = crate::tune::get(crate::tune::HOLD_LOADING);
    let now = left(mode, &super::CORE.get()?.programs.computes_left());
    // (More may have been loaded since: never backwards.)
    let all = left(mode, &held.first).max(now).max(1);
    Some(((all - now) * 100 / all) as u32)
}

/// Whether the loading screen stays a frame longer; told when a hold begins and ends.
fn holds() -> bool {
    let mode = crate::tune::get(crate::tune::HOLD_LOADING);
    let Some(c) = super::CORE.get() else { return false };
    if mode <= 0 {
        return false;
    }
    let l = c.programs.computes_left();
    let n = left(mode, &l);
    let mut h = HELD.lock();
    match h.as_mut() {
        None => {
            if n == 0 {
                return false;
            }
            // (The helpers at an ordinary priority meanwhile: below the game's threads they got little time on a busy processor.)
            c.programs.hurry(true);
            crate::info!(
                "native: the loading screen held for {n} programs: {} compute programs earlier runs dispatched (of {} listed), {} known pipelines, {} other compute programs, {} other programs in line",
                l.kept,
                l.listed,
                l.pipelines,
                l.computes,
                l.others
            );
            *h = Some(Held { since: Instant::now(), first: l, least: (n, Instant::now()) });
            true
        }
        Some(held) => {
            let s = held.since.elapsed().as_secs_f32();
            let cap = crate::tune::get(crate::tune::HOLD_CAP).max(0) as f32;
            // (As long as it goes on: a small processor takes longer than any limit somebody made up on a large one.)
            if n < held.least.0 {
                held.least = (n, Instant::now());
            }
            if n > 0 && held.least.1.elapsed().as_secs_f32() < cap {
                return true;
            }
            c.programs.hurry(false);
            if n == 0 && gnm::gpu::CACHE_READ.swap(1, Relaxed) == 0 {
                super::prepared(false);
            }
            let why = if n > 0 { format!("nothing more came for {cap:.0} s ({n} still to make)") } else { "all made".into() };
            crate::info!(
                "native: the loading screen let go after {s:.1} s, {why}; left: {} compute programs earlier runs dispatched, {} other compute programs ({} made meanwhile), {} other programs in line",
                l.kept,
                l.computes,
                (held.first.kept + held.first.computes).saturating_sub(l.kept + l.computes),
                l.others
            );
            *h = None;
            false
        }
    }
}
