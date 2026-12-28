//! How many pictures between two of the engine's frames there is room for (`between`), and how far apart the engine's frames are to be so that
//! those have moments of their own on the display. (The rule is other ports', `render::between`.)

use std::time::{Duration, Instant};

/// How long the last frames took, and how many pictures there is room for.
#[derive(Default)]
pub struct Room {
    /// So many now, and since when another number would have been right.
    number: usize,
    other: Option<Instant>,
    more: More,
    /// Milliseconds the engine takes for a frame where nothing holds it up.
    own: f64,
    /// When the last frame was over, and how long the engine had waited in all by then (microseconds).
    last: Option<(Instant, u64)>,
    /// From one frame to the next, and what of it the engine waited (for the limit, the display or the card), smoothed.
    each: f64,
    held: f64,
    frames: u32,
}

/// Frames looked at before a number is given.
const FIRST: u32 = 24;

/// How long more pictures have to be right before there are more. Where that didn't hold (beside other programs what the card takes for the same work goes up and down, and there was one between two
/// frames for a third of a second, then none for half a second, over and over, every change a jolt) it is twice as long each time, up to eight seconds, until a number has held for ten.
/// (From another port, 2026-12-27.)
#[derive(Default)]
struct More {
    waits: Duration,
    since: Option<Instant>,
}
impl More {
    fn after(&self) -> Duration {
        self.waits.max(Duration::from_millis(500))
    }
    fn changes(&mut self, up: bool, now: Instant) {
        if up {
            self.since = Some(now);
        } else if self.since.take().is_some_and(|t| now - t < Duration::from_secs(10)) {
            self.waits = (self.after() * 2).min(Duration::from_secs(8));
        }
    }
    fn holds(&mut self, now: Instant) {
        if self.since.is_some_and(|t| now - t >= Duration::from_secs(10)) {
            *self = More::default();
        }
    }
}

impl Room {
    /// A frame is over: how many pictures behind it. `work`: the milliseconds the card takes for a frame and for a picture between (0: none
    /// was made lately), `waited`: the microseconds the engine has waited for something since the start (`frame::waited`), `limit`: pictures a second at most.
    pub fn frame(&mut self, work: (f64, f64), waited: u64, limit: f64, most: usize) -> usize {
        let now = Instant::now();
        let (gap, held) = self.last.replace((now, waited)).map_or((0.0, 0.0), |l| ((now - l.0).as_secs_f64() * 1e3, waited.saturating_sub(l.1) as f64 / 1e3));
        // (Something was loaded, or it stood still: counted anew.)
        if gap == 0.0 || gap > 100.0 {
            (self.frames, self.each, self.held) = (0, 0.0, 0.0);
            return self.number;
        }
        self.frames += 1;
        self.each = if self.each == 0.0 { gap } else { self.each * 0.95 + gap * 0.05 };
        self.held = self.held * 0.95 + held.min(gap) * 0.05;
        let work = (work.0, whole(work, 1) - work.0);
        // (What the engine needs is what it didn't wait for anything. Until 2026-12-26 only the wait for its pace was known, not the one for the display: with V-Sync and one between, a frame lasts two of the
        // display's steps and seemed to need them, so that one stayed for good where the engine makes as many frames as the display takes by itself. After other ports.)
        self.own = (self.each - self.held).max(0.5);
        if self.frames < FIRST || work.0 == 0.0 {
            return self.number;
        }
        let right = room(self.number, self.own, work, limit, most);
        // (Soon fewer, more only after a while: the number is to stay the same while the player looks about.)
        self.more.holds(now);
        if right == self.number {
            self.other = None;
        } else if self.other.get_or_insert(now).elapsed() >= if right > self.number { self.more.after() } else { Duration::from_millis(150) } {
            self.more.changes(right > self.number, now);
            (self.number, self.other) = (right, None);
        }
        self.number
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

/// The milliseconds the card takes for a frame with `n` pictures behind it. `work`: for a frame, and for a picture between (0: none was made lately, taken for two thirds of a frame's).
pub fn whole(work: (f64, f64), n: usize) -> f64 {
    work.0 + n as f64 * if work.1 > 0.0 { work.1 } else { work.0 * 0.66 }
}

/// How many a number of the player's own choice may bring. What holds the frames, a limit or the display with V-Sync (`held`, pictures a second), holds all pictures together, and the game is to keep
/// thirty frames a second of its own under it: with four times as many at 60 it had fifteen, and moved and answered like that. (The owner, 2026-12-28; the rule is their another port's.)
pub fn allowed(held: Option<f64>, most: usize) -> usize {
    held.map_or(most, |l| ((l / 29.5) as usize).saturating_sub(1).min(most))
}

/// The same by what the card can do: a number of the player's own choice, `most` at most, brings as many as leave the game thirty frames a second of its own on this card. (On one that takes 17 ms for a
/// frame and as long for each between, 4x left it fifteen.)
#[derive(Default)]
pub struct Leaves {
    number: Option<usize>,
    other: Option<Instant>,
    more: More,
}
impl Leaves {
    /// A frame is over: how many behind it. `work` as in `whole`.
    pub fn frame(&mut self, work: (f64, f64), most: usize) -> usize {
        let is = self.number.unwrap_or(most).min(most);
        if work.0 == 0.0 {
            return is;
        }
        let (right, now) = (leaves(is, work, most), Instant::now());
        self.more.holds(now);
        let is = if right == is {
            self.other = None;
            is
        } else if self.other.get_or_insert(now).elapsed() >= if right > is { self.more.after() } else { Duration::from_millis(250) } {
            self.more.changes(right > is, now);
            self.other = None;
            right
        } else {
            is
        };
        self.number = Some(is);
        is
    }
}
/// With `is` of them now. (More only where they surely leave the game its thirty. What one between costs isn't known while none is made: taken for as much as a frame.)
fn leaves(is: usize, work: (f64, f64), most: usize) -> usize {
    if is > 0 && whole(work, is) > 34.0 {
        return (1..is).rev().find(|n| whole(work, *n) <= 34.0).unwrap_or(0);
    }
    let one = if is > 0 && work.1 > 0.0 { work.1 } else { work.1.max(work.0) };
    (is + 1..=most).take_while(|n| whole((work.0, one), *n) <= 30.0).last().unwrap_or(is)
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

    /// An engine that works `own` milliseconds on a frame, beside the card's `work` for it and for one between, under V-Sync on a display of `rate`: how many are put between after a while, begun
    /// with `n`, and how often that changed.
    fn settles(mut n: usize, own: f64, work: (f64, f64), rate: f64) -> (usize, usize) {
        let mut changes = 0;
        for _ in 0..100 {
            let each = own.max(work.0 + n as f64 * work.1).max((n + 1) as f64 * 1e3 / rate);
            // (All of the rest it waits.)
            let right = room(n, (each - (each - own)).max(0.5), work, rate, 3);
            changes += (right != n) as usize;
            n = right;
        }
        (n, changes)
    }

    #[test]
    fn a_number_that_does_not_hold_is_tried_less_often() {
        let (mut m, from) = (More::default(), Instant::now());
        let at = |s: f64| from + Duration::from_secs_f64(s);
        let mut t = 0.0;
        for wait in [0.5, 1.0, 2.0, 4.0, 8.0, 8.0] {
            assert_eq!(m.after().as_secs_f64(), wait);
            t += wait;
            m.changes(true, at(t));
            t += 0.3;
            m.changes(false, at(t));
        }
        // (It holds: then as at first.)
        m.changes(true, at(t));
        m.holds(at(t + 9.0));
        assert_eq!(m.after().as_secs_f64(), 8.0);
        m.holds(at(t + 10.0));
        m.changes(false, at(t + 20.0));
        assert_eq!(m.after().as_secs_f64(), 0.5);
    }

    #[test]
    fn an_engine_that_is_fast_enough_gets_none() {
        // (83 frames a second and as many between them, where the engine makes 165: seen in another port on 2026-12-26.)
        assert_eq!(settles(1, 4.5, (3.6, 3.0), 165.0), (0, 1));
        assert_eq!(settles(2, 2.0, (1.5, 1.2), 165.0), (0, 1));
        assert_eq!(settles(1, 5.0, (3.0, 2.5), 60.0), (0, 1));
        // One that makes 80 by itself keeps one and stays with it.
        assert_eq!(settles(1, 12.4, (4.0, 3.5), 165.0), (1, 0));
        // Beside other ports: 34 ms of the engine, 16.4 of the card for a frame and 16.3 for one between.
        assert_eq!(settles(0, 34.0, (16.4, 16.3), 165.0).0, 1);
    }

    #[test]
    fn thirty_of_its_own_under_any_limit() {
        let l = |held: f64| allowed(Some(held), 3);
        assert_eq!([30.0, 50.0, 59.94, 60.0, 90.0, 120.0, 144.0, 165.0, 1000.0].map(l), [0, 0, 1, 1, 2, 3, 3, 3, 3]);
        assert!([60.0, 90.0, 100.0, 120.0, 165.0].iter().all(|h| h / (l(*h) + 1) as f64 >= 29.9));
        assert_eq!(allowed(None, 3), 3);
    }

    #[test]
    fn thirty_of_its_own_on_any_card() {
        assert_eq!([(5.0, 4.0), (8.0, 8.0), (16.7, 16.0), (16.7, 8.0), (25.0, 24.0), (40.0, 30.0)].map(|w| leaves(3, w, 3)), [3, 3, 1, 2, 0, 0]);
        // Whatever the card takes, the number comes to rest, and the game has thirty with it or nothing is between.
        for own in (2..80).map(|x| x as f64) {
            for share in [0.5, 0.66, 0.8, 1.0, 1.2] {
                let mut n = 3;
                let mut last = vec![];
                for _ in 0..20 {
                    n = leaves(n, (own, if n > 0 { own * share } else { 0.0 }), 3);
                    last.push(n);
                }
                assert!(last[10..].iter().all(|x| *x == n), "{own} ms, {share}: {last:?}");
                assert!(n == 0 || whole((own, own * share), n) <= 34.0, "{own} ms, {share}: {n}");
            }
        }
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
