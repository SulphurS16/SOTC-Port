//! When a picture is shown while pictures come between the engine's frames: as long after the moment it shows as nearly all of the last ones needed.
//!
//! What a picture shows belongs to one moment: a frame's is where the game began it (`latency::begun`), one between two frames has its part of the way to the next. It is ready some milliseconds
//! later, now more, now fewer. Until 2026-12-26 a frame was shown as soon as it was ready and those between by when the card was done with it, so all of them came as unevenly as the card's work, though
//! what they show goes on evenly. Now each is held until the same time after its moment. One that needs longer is late by itself and leaves the others where they are. Where the display's own step
//! paces them, with V-Sync and as many pictures as it takes, they go out at once in their order (`Rate`): nothing is more even than that.
//!
//! (From another port, its `crates/iss/src/graphics/moments.rs` and `screen.rs`, 2026-12-26, there after their other ports.)

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// What the last pictures needed, in microseconds.
pub(super) struct Moments {
    needed: [u32; LAST],
    n: usize,
    after: f64,
}
const LAST: usize = 64;
/// So many of them may have needed longer.
const LATE: usize = 2;

impl Moments {
    pub const fn new() -> Moments {
        Moments { needed: [0; LAST], n: 0, after: 0.0 }
    }
    /// How long after its moment to show a picture that was ready after `needed`, where one comes every `step`.
    pub fn turn(&mut self, needed: Duration, step: Duration) -> Duration {
        let (us, step) = (needed.as_secs_f64() * 1e6, step.as_secs_f64() * 1e6);
        // (Something was loaded: no measure for the next ones.)
        if us > (step * 6.0).max(60_000.0) || step > 100_000.0 {
            return needed;
        }
        self.needed[self.n % LAST] = us as u32;
        self.n += 1;
        let n = self.n.min(LAST);
        let mut l = self.needed;
        l[..n].sort_unstable();
        let most = l[(n - 1).saturating_sub(LATE)] as f64;
        // (It moves slowly, or would be uneven itself.)
        self.after = if self.n <= LATE { most } else { self.after + (most - self.after).clamp(step * -0.003, step * 0.03) };
        // (No picture waits longer than one step.)
        Duration::from_secs_f64(self.after.clamp(us, us + step) / 1e6)
    }
}

/// How many pictures a second went out lately, and whether that is as many as the display takes.
#[derive(Default)]
pub(super) struct Rate {
    last: VecDeque<Instant>,
    fills: bool,
}
impl Rate {
    pub const fn new() -> Rate {
        Rate { last: VecDeque::new(), fills: false }
    }
    pub fn picture(&mut self, now: Instant) {
        // (Something was loaded: counted anew.)
        if self.last.back().is_some_and(|b| now.saturating_duration_since(*b) > Duration::from_millis(100)) {
            self.last.clear();
        }
        self.last.push_back(now);
        if self.last.len() > 48 {
            self.last.pop_front();
        }
    }
    pub fn fills(&mut self, step: Duration) -> bool {
        if let (Some(a), Some(b), n @ 16..) = (self.last.front(), self.last.back(), self.last.len()) {
            let each = b.saturating_duration_since(*a) / (n as u32 - 1);
            // (What it was stays where it wouldn't come.)
            self.fills = each < step.mul_f32(if self.fills { 1.08 } else { 1.03 });
        }
        self.fills
    }
}

/// How evenly pictures came: how far each step from one to the next was from the step of what they show.
#[derive(Default)]
pub(super) struct Evenly {
    last: Option<(Instant, Instant)>,
    /// How many, the sum of that in microseconds, how many were off by more than `SEEN`.
    count: [u64; 3],
}
const SEEN: Duration = Duration::from_micros(2500);
impl Evenly {
    pub const fn new() -> Evenly {
        Evenly { last: None, count: [0; 3] }
    }
    /// A picture of this moment was shown at that one.
    pub fn picture(&mut self, moment: Instant, at: Instant) {
        if let Some((m, a)) = self.last.replace((moment, at)) {
            let (shows, comes) = (moment.saturating_duration_since(m), at.saturating_duration_since(a));
            // (Something was loaded, or the game stood still.)
            if shows < Duration::from_millis(100) && comes < Duration::from_millis(100) {
                let off = shows.abs_diff(comes);
                self.count[0] += 1;
                self.count[1] += off.as_micros() as u64;
                self.count[2] += (off > SEEN) as u64;
            }
        }
    }
    /// For the log, since this was last asked: how many, how far off in the mean (ms), how many by more than 2.5 ms.
    pub fn told(&mut self) -> Option<(u64, f64, u64)> {
        let [n, sum, seen] = std::mem::take(&mut self.count);
        (n > 0).then(|| (n, sum as f64 / n as f64 / 1e3, seen))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const STEP: Duration = Duration::from_micros(16_667);

    #[test]
    fn pictures_that_need_uneven_times_are_shown_evenly() {
        let mut m = Moments::new();
        let l: Vec<f64> = (0..600u64).map(|i| m.turn(Duration::from_micros(4_000 + i * 7919 % 3_000), STEP).as_secs_f64() * 1e3).collect();
        let last = &l[200..];
        let uneven = last.windows(2).filter(|w| (w[1] - w[0]).abs() > 0.15).count();
        assert!(uneven < 40, "{uneven} of {} steps", last.len());
        assert!(last.iter().all(|x| (4.0..7.3).contains(x)));
    }
    #[test]
    fn pictures_between_and_frames_have_one_time() {
        // Frames are ready after 16 ms, those between them after 11 (spaced 6): both are shown after 16.
        let mut m = Moments::new();
        let step = Duration::from_micros(6_060);
        let l: Vec<f64> = (0..200).map(|i| m.turn(Duration::from_micros(if i % 2 == 0 { 16_000 } else { 11_000 }), step).as_secs_f64() * 1e3).collect();
        assert!(l[100..].iter().all(|x| (x - 16.0).abs() < 0.05), "{:?}", &l[190..]);
    }
    #[test]
    fn a_late_one_stays_alone() {
        let mut m = Moments::new();
        (0..100).for_each(|_| drop(m.turn(Duration::from_millis(5), STEP)));
        assert_eq!(m.turn(Duration::from_millis(12), STEP), Duration::from_millis(12));
        assert!(m.turn(Duration::from_millis(5), STEP) < Duration::from_micros(5_700));
        // (Something was loaded.)
        assert_eq!(m.turn(Duration::from_millis(300), STEP), Duration::from_millis(300));
        assert!(m.turn(Duration::from_millis(5), STEP) < Duration::from_micros(5_700));
    }
    #[test]
    fn a_full_display_is_known() {
        let (step, mut now, mut r) = (Duration::from_micros(6058), Instant::now(), Rate::new());
        let mut run = |r: &mut Rate, each: f32, n: u32| {
            (0..n).for_each(|_| {
                now += step.mul_f32(each);
                r.picture(now)
            })
        };
        run(&mut r, 1.0, 60);
        assert!(r.fills(step));
        run(&mut r, 1.06, 60);
        assert!(r.fills(step));
        run(&mut r, 1.5, 60);
        assert!(!r.fills(step));
        run(&mut r, 1.06, 60);
        assert!(!r.fills(step));
    }
    #[test]
    fn unevenness_is_told() {
        let (mut e, t) = (Evenly::new(), Instant::now());
        let ms = |x: f64| t + Duration::from_secs_f64(x / 1e3);
        (0..100).for_each(|i| e.picture(ms(6.0 * i as f64), ms(6.0 * i as f64 + 9.0)));
        assert!(e.told().is_some_and(|t| t.1 < 0.01));
        // Two close together, then none.
        (0..100).for_each(|i| e.picture(ms(1000.0 + 6.0 * i as f64), ms(1009.0 + 12.0 * (i / 2) as f64 + (i % 2) as f64)));
        assert!(e.told().is_some_and(|t| t.2 >= 98));
    }
}
