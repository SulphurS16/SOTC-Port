//! What was let go, until nothing names it any more.
//!
//! A recording names buffers and images by bare handles, and it may be sent long after it was made: it waits for others before it, and those for programs that are
//! made for the first time. So what is dropped rests until every recording begun before that was sent, or thrown away, and the device is done with them. (Until
//! 2026-12-23 it rested for so many submissions more, `REST`. Where a new scene's textures came in, each a submission of its own, 48 of them went by in a moment: the
//! numbers a waiting recording was to copy were somebody else's by then, and a picture came out with fog in wild colours.)

use parking_lot::Mutex;
use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Acquire};
use std::time::{Duration, Instant};

/// A recording that isn't sent for this long holds nothing back any more.
const LOST: Duration = Duration::from_secs(30);

pub struct Rest<G>(Mutex<Inner<G>>);

struct Inner<G> {
    /// Recordings begun, counted; those neither sent nor thrown away; the oldest of them, and since when it is.
    begun: u64,
    unsent: BTreeSet<u64>,
    oldest: Option<(u64, Instant)>,
    /// Dropped while some of the first so many recordings weren't sent; the submission it stays for at least.
    waits: VecDeque<(u64, u64, G)>,
    /// All of those are sent: it goes once the device is done with that submission.
    goes: VecDeque<(u64, G)>,
}

/// What `due` found.
pub struct Due<G> {
    pub over: Vec<G>,
    /// A recording that is waited for no longer.
    pub lost: Option<u64>,
}

impl<G> Rest<G> {
    pub fn new() -> Rest<G> {
        Rest(Mutex::new(Inner { begun: 0, unsent: BTreeSet::new(), oldest: None, waits: VecDeque::new(), goes: VecDeque::new() }))
    }

    /// A recording is begun: its number.
    pub fn begin(&self) -> u64 {
        let mut i = self.0.lock();
        i.begun += 1;
        let n = i.begun;
        i.unsent.insert(n);
        n
    }

    /// It was sent (its submission is counted by now), or thrown away.
    pub fn end(&self, n: u64) {
        self.0.lock().unsent.remove(&n);
    }

    /// How many were begun so far; whether the first `n` were all sent, or thrown away.
    pub fn begun(&self) -> u64 {
        self.0.lock().begun
    }
    pub fn sent(&self, n: u64) -> bool {
        self.0.lock().unsent.first().is_none_or(|&x| x > n)
    }

    /// `g` is let go, and stays until submission `least` is over at least.
    pub fn put(&self, g: G, least: u64) {
        let mut i = self.0.lock();
        let begun = i.begun;
        i.waits.push_back((begun, least, g));
    }

    /// What nothing names any more, the device being done with submission `finished` and all before it, of `submitted` in all.
    pub fn due(&self, submitted: &AtomicU64, finished: u64, now: Instant) -> Due<G> {
        let mut guard = self.0.lock();
        let i = &mut *guard;
        let mut lost = None;
        let mut first = i.unsent.first().copied();
        match (first, i.oldest) {
            (Some(n), Some((o, since))) if n == o => {
                if !i.waits.is_empty() && now.duration_since(since) > LOST {
                    i.unsent.remove(&n);
                    lost = Some(n);
                    first = i.unsent.first().copied();
                    i.oldest = first.map(|n| (n, now));
                }
            }
            (n, _) => i.oldest = n.map(|n| (n, now)),
        }
        // (Read behind `unsent`: what isn't there any more has its number by now.)
        let sent = submitted.load(Acquire);
        while i.waits.front().is_some_and(|w| first.is_none_or(|n| w.0 < n)) {
            let (_, least, g) = i.waits.pop_front().unwrap();
            i.goes.push_back((least.max(sent), g));
        }
        let mut over = Vec::new();
        while i.goes.front().is_some_and(|x| x.0 <= finished) {
            over.push(i.goes.pop_front().unwrap().1);
        }
        Due { over, lost }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recording_not_sent_holds_what_it_names() {
        let (r, sent, t) = (Rest::new(), AtomicU64::new(10), Instant::now());
        let a = r.begin();
        r.put("named by a", 12);
        // Many submissions later it still isn't sent.
        sent.store(500, std::sync::atomic::Ordering::Release);
        let d = r.due(&sent, 500, t);
        assert!(d.over.is_empty() && d.lost.is_none());
        // Sent as 501: over with that, not before.
        sent.store(501, std::sync::atomic::Ordering::Release);
        r.end(a);
        assert!(r.due(&sent, 500, t).over.is_empty());
        assert_eq!(r.due(&sent, 501, t).over, vec!["named by a"]);
    }

    #[test]
    fn what_no_recording_names_goes_after_its_rest() {
        let (r, sent, t) = (Rest::new(), AtomicU64::new(5), Instant::now());
        r.put(1, 8);
        r.put(2, 9);
        // (A recording begun behind can't name them.)
        let _b = r.begin();
        assert_eq!(r.due(&sent, 7, t).over, Vec::<i32>::new());
        assert_eq!(r.due(&sent, 8, t).over, vec![1]);
        assert_eq!(r.due(&sent, 20, t).over, vec![2]);
    }

    #[test]
    fn a_recording_never_sent_is_given_up() {
        let (r, sent, t) = (Rest::new(), AtomicU64::new(5), Instant::now());
        let a = r.begin();
        r.put('x', 6);
        assert!(r.due(&sent, 100, t).lost.is_none());
        assert!(r.due(&sent, 100, t + Duration::from_secs(20)).over.is_empty());
        let d = r.due(&sent, 100, t + Duration::from_secs(31));
        assert_eq!((d.lost, d.over), (Some(a), vec!['x']));
    }
}
