//! Frames of play that took much longer than those around them, each with what was waited for in it: for the log, so that one says what held the picture up, a player's as well as a test's.
//!
//! Not while the game waits for a place behind its loading screen: nobody sees anything of that.
//!
//! (After another port, its `crates/iss/src/hitches.rs`, 2026-12-26.)

use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Longer than this (milliseconds), and so many times as long as the middle of the last ones.
const LONG: f32 = 18.0;
const TIMES: f32 = 2.2;
/// So many are told one by one.
const MOST: u32 = 200;

/// Things the game loaded and what that took its threads, since the start (`loading::count`): how many, microseconds.
pub static LOADED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// What was waited for by now: finished programs (microseconds, how many), the limit, the display and the card, loading (as above).
type Waited = [u64; 5];
struct Seen {
    before: Waited,
    lengths: VecDeque<f32>,
    told: u32,
    /// Since the log's last line: how many, the milliseconds they took more than the others.
    since: (u32, f32),
}
static SEEN: Mutex<Seen> = Mutex::new(Seen { before: [0; 5], lengths: VecDeque::new(), told: 0, since: (0, 0.0) });

/// The middle of the last frames' lengths.
fn middle(l: &VecDeque<f32>) -> f32 {
    let mut l: Vec<f32> = l.iter().copied().collect();
    l.sort_by(f32::total_cmp);
    l.get(l.len() / 2).copied().unwrap_or(0.0)
}
/// Whether a frame is one that is seen as a stop of the picture, after those before it.
fn long(ms: f32, before: &VecDeque<f32>) -> bool {
    before.len() >= 12 && ms > LONG && ms > TIMES * middle(before)
}

/// A frame of the engine's is over; how long it was.
pub fn frame(ms: f32) {
    let p = &super::core().programs.waited;
    let now = [p.1.load(Relaxed), p.0.load(Relaxed) as u64, super::frame::waited(), LOADED[1].load(Relaxed), LOADED[0].load(Relaxed)];
    let mut s = SEEN.lock();
    let s = &mut *s;
    let before = std::mem::replace(&mut s.before, now);
    if super::hold::loading() {
        s.lengths.clear();
        return;
    }
    let (usual, l) = (middle(&s.lengths), long(ms, &s.lengths));
    s.lengths.push_back(ms);
    if s.lengths.len() > 24 {
        s.lengths.pop_front();
    }
    if !l {
        return;
    }
    s.since = (s.since.0 + 1, s.since.1 + ms - usual);
    s.told += 1;
    if s.told <= MOST {
        let d: [u64; 5] = std::array::from_fn(|i| now[i].saturating_sub(before[i]));
        let of = |us: u64| us as f64 / 1e3;
        crate::info!(
            "a frame of {ms:.0} ms among frames of {usual:.1}: waited {:.1} ms for {} shader programs (all threads together) and {:.1} ms for the card, the display or a limit; {} things loaded in {:.1} ms (all threads together)",
            of(d[0]),
            d[1],
            of(d[2]),
            d[4],
            of(d[3])
        );
    }
}

/// For the log, since this was last asked.
pub fn told() -> Option<(u32, f32)> {
    let t = std::mem::take(&mut SEEN.lock().since);
    (t.0 > 0).then_some(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_frames_far_above_the_others_are_told() {
        let l: VecDeque<f32> = [6.0f32, 7.0, 6.5].into_iter().cycle().take(24).collect();
        assert!(!long(12.0, &l) && !long(17.0, &l) && long(40.0, &l));
        // On a slow PC every frame is long: only what stands out from them counts.
        let l: VecDeque<f32> = std::iter::repeat_n(33.0, 24).collect();
        assert!(!long(60.0, &l) && long(80.0, &l));
        // Right after a loading screen there is nothing to compare with yet.
        assert!(!long(200.0, &VecDeque::from(vec![5.0; 5])));
    }
}
