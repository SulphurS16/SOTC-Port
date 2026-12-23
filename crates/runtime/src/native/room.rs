//! How many pictures between two of the engine's frames there is room for (`between`), and how far apart the engine's frames are to be so that
//! those have moments of their own on the display. (The rule is other ports', `render::between`.)

use std::time::{Duration, Instant};

/// How long the last frames took, and how many pictures there is room for.
#[derive(Default)]
pub struct Room {
    /// So many now, and since when another number would have been right.
    number: usize,
    other: Option<Instant>,
    /// Milliseconds the engine takes for a frame where the card doesn't hold it up.
    own: f64,
    last: Option<Instant>,
    /// From one frame to the next, and what of it the engine was held back (so that its pictures have moments of their own), smoothed.
    each: f64,
    held: f64,
    frames: u32,
}

/// Frames looked at before a number is given.
const FIRST: u32 = 24;

impl Room {
    /// A frame is over: how many pictures behind it. `work`: the milliseconds the card takes for a frame and for a picture between (0: none
    /// was made lately), `held`: the milliseconds this frame was held back for its pace, `limit`: pictures a second at most.
    pub fn frame(&mut self, work: (f64, f64), held: f64, limit: f64, most: usize) -> usize {
        let now = Instant::now();
        let gap = self.last.replace(now).map_or(0.0, |l| (now - l).as_secs_f64() * 1e3);
        // (Something was loaded, or it stood still: counted anew.)
        if gap == 0.0 || gap > 100.0 {
            (self.frames, self.each, self.held) = (0, 0.0, 0.0);
            return self.number;
        }
        self.frames += 1;
        self.each = if self.each == 0.0 { gap } else { self.each * 0.95 + gap * 0.05 };
        self.held = self.held * 0.95 + held.min(gap) * 0.05;
        // (Where none was made lately: two thirds of what the frame takes.)
        let work = (work.0, if work.1 > 0.0 { work.1 } else { work.0 * 0.66 });
        self.own = own_time(self.own, work.0 + self.number as f64 * work.1, self.each, self.held);
        if self.frames < FIRST || work.0 == 0.0 {
            return self.number;
        }
        let right = room(self.number, self.own, work, limit, most);
        // (Soon fewer, more only after a while: the number is to stay the same while the player looks about.)
        if right == self.number {
            self.other = None;
        } else if self.other.get_or_insert(now).elapsed().as_millis() >= if right > self.number { 500 } else { 150 } {
            (self.number, self.other) = (right, None);
        }
        self.number
    }
    pub fn told(&self) -> (usize, f64) {
        (self.number, self.own)
    }
}

/// What the engine takes for a frame by itself, from what was held for it so far: a frame came every `each` milliseconds, `held` of them it was
/// kept waiting for its pace, with the card at work for `busy` of them. Told only while the card has room to spare: near its limit it is what
/// holds the frames up, and the pictures between with it.
fn own_time(own: f64, busy: f64, each: f64, held: f64) -> f64 {
    let now = each - held;
    if own == 0.0 {
        now
    } else if busy < 0.7 * each {
        own * 0.9 + now * 0.1
    } else {
        own.min(now)
    }
}

/// How many pictures to put in between. The engine takes `own` milliseconds for a frame by itself, the card `work` for it and for each one
/// between, and no more than `limit` a second are shown. One more is right
/// - where nearly a third more pictures are shown with it,
/// - and where neither the card's work for it nor the limit's share hold the engine's own frames up much (an eighth longer at most), or they
///   still come sixty times a second, as on the console.
///
/// What there is `now` stays where it wouldn't come: the number is not to change all the time.
fn room(now: usize, own: f64, work: (f64, f64), limit: f64, most: usize) -> usize {
    let own = own.max(work.0);
    // The engine's own frame with so many between: by the card's work, and held for the limit; what is shown then.
    let with = |n: usize| own.max(work.0 + n as f64 * work.1).max((n + 1) as f64 * 1e3 / limit);
    let shown = |n: usize| (n + 1) as f64 / with(n);
    let right = |n: usize| {
        let (more, longer, least) = if n > now { (1.3, 1.12, 16.9) } else { (1.12, 1.3, 17.6) };
        with(n) <= (own * longer).max(least) && shown(n) >= shown(n - 1) * more
    };
    (1..=most).take_while(|n| right(*n)).last().unwrap_or(0)
}

/// The least time from one of the engine's frames to the next with `n` pictures behind each: so long that the display can show them all.
pub fn least_apart(n: usize, display: Option<f64>) -> Duration {
    match (n, display) {
        (1.., Some(hz)) => Duration::from_secs_f64((n + 1) as f64 / hz),
        _ => Duration::ZERO,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_between_dont_make_room_for_more() {
        // Beside other ports: the engine takes 34 ms by itself, the card 16.4 for a frame and 16.3 for a picture between.
        let (mut own, mut n) = (0.0, 0);
        for _ in 0..200 {
            let busy = 16.4 + n as f64 * 16.3;
            own = own_time(own, busy, 34f64.max(busy * 1.15), 0.0);
            n = room(n, own, (16.4, 16.3), 165.0, 3);
        }
        assert!(n == 1 && (own - 34.0).abs() < 1.0, "{n} {own}");
        // An engine that gets slower by itself is seen to.
        (0..60).for_each(|_| own = own_time(own, 30.0, 60.0, 0.0));
        assert!((own - 60.0).abs() < 1.0);
        // One that is held back for two pictures behind each of its frames on a 165 Hz display, and could do without by now, is let go.
        let mut n = 2;
        for _ in 0..100 {
            own = own_time(own, 6.0 + n as f64 * 3.0, 18.2, 18.2 - 9.6);
            n = room(n, own, (6.0, 3.0), 165.0, 3);
        }
        assert!(n == 1 && (own - 9.6).abs() < 0.1, "{n} {own}");
    }

    #[test]
    fn only_what_there_is_room_for() {
        let none = f64::MAX;
        let room = |now, own, work, limit| room(now, own, work, limit, 3);
        // 11 ms of the engine, 6.7 of the card, some 4 more for a picture; the same beside another port.
        assert_eq!((room(0, 11.0, (6.7, 4.0), none), room(0, 12.2, (9.0, 6.1), none)), (1, 1));
        // The card is what holds the engine up: none. A quick card: never more than three.
        assert_eq!((room(1, 11.0, (13.0, 8.0), none), room(0, 16.0, (1.0, 1.0), none)), (0, 3));
        // Under a limit: 60 is the engine's own; 120, 144 and 165 are two for each of its frames; an engine that fills the limit by itself
        // has none.
        assert_eq!([60.0, 120.0, 144.0, 165.0].map(|l| room(0, 11.0, (4.0, 3.0), l)), [0, 1, 1, 1]);
        assert_eq!((room(0, 8.0, (4.0, 3.0), 120.0), room(0, 16.7, (4.0, 3.0), 165.0)), (0, 2));
        // This game at the plain on a 4090, 2560x1440: 4 ms of either, on a 165 Hz display: it fills that by itself.
        assert_eq!(room(0, 4.1, (4.0, 2.6), 165.0), 0);
        // What is there stays where it wouldn't come.
        assert_eq!([0, 1].map(|now| room(now, 15.0, (9.0, 8.2), none)), [0, 1]);
        assert_eq!(least_apart(1, Some(165.0)), Duration::from_secs_f64(2.0 / 165.0));
    }
}
