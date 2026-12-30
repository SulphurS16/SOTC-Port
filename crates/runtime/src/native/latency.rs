//! Frames begun just in time (Low Latency): what the player does reaches the screen sooner where the graphics card is what holds the game up.
//! (From another port, its `crates/runtime/src/native/latency.rs`, 5995939; fitted to this engine: a frame begins behind its wait at the end of
//! the one before, 0x90ea0, `frame::wait_frame`, which has the card done with the frame two before in any case.)
//!
//! Where the card is slower than the game, the game makes frames faster than the card draws them and they wait in line: the controls of
//! each are read two or three of the card's frames before it is drawn. With the setting on, a frame begins as late as still keeps the card
//! busy:
//! - **The port's own** (On, for every card): where the card holds the game up (works on the game's own frames 85 % of the time or more),
//!   a frame begins once the card has finished the one two before it, and later still by as much as the last frames' work waited for the card when it got there, read by the card's own clock
//!   (`gpu::Gpu::when`, `Run`); each such measure is set against the wait its own frame had. Where the card's clock can't be read,
//!   frames begin at once.
//! - **NVIDIA's Reflex**, a choice where the driver has it (`VK_NV_low_latency2`): the driver says when to begin a frame, and is told each
//!   frame's steps (also when it doesn't choose, for NVIDIA's tools). On this PC it waited as long as the port's own but lost a tenth of the
//!   frames and showed one in ten twice as long (2026-12-21, in that port, with its card made slower).
//! - **AMD's Anti-Lag 2**, a choice where the driver has it (`VK_AMD_anti_lag`): AMD's driver holds a frame back in the same way (`gpu::Gpu::anti_lag`). Never run on a card of AMD's.
//! - With V-Sync, the port's own also begins a frame so long before its turn on the screen as its work and the display's step need (`Shown`): from one and a quarter of the display's
//!   refreshes to six, by quarters. It is found by trying: frames that come late get the next ones more time, and after a while without any there is a little less again. Told from the frames
//!   before that are on the screen. Only one thread asks the driver when a present is shown, and tells the others: the driver
//!   answers "not yet" to a second one until the next present is shown, which had every frame begin a refresh late, 30 a second instead of 60 (2026-12-23).
//!   (Until 2026-12-27 it was two refreshes or three, whichever screen it was: too much at 60 a second, too little for a window the desktop composes or where land came in.)
//! - And while the display paces the frames in that way none is held back to be shown evenly (`tied`, `moments`): each then waited for the other. A few late frames had
//!   the next ones held, held ones had the next begin later, and the game went at half the display's rate for five to eight seconds wherever land came in (2026-12-27).
//!
//! Measured either way, frame by frame: from its beginning, when the game reads the controls, to the card being done with it: control command `latency`.

use super::core;
use gnm::gpu::{self, Commands, Gpu, Latency, Mark, Query, Sleep, Submission};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

/// The setting: 0 off, 1 on (the port's own), 2 NVIDIA's Reflex, 3 Reflex with the card's clock kept up, 4 AMD's Anti-Lag 2 (these as on where the card doesn't have them).
static MODE: AtomicU8 = AtomicU8::new(1);
/// The player's choice (settings.txt `low_latency`, the PC page's row), from the next frame on.
pub fn set_mode(m: sotc_config::settings::LowLatency) {
    use sotc_config::settings::LowLatency::*;
    MODE.store(match m { Off => 0, On => 1, Reflex => 2, Boost => 3, AntiLag => 4 }, Relaxed);
}
/// For comparisons: 0 as the setting says, 1 the port's own (even where there is Reflex), 2 Reflex, 3 off (`latency` command,
/// `SOTC_LATENCY=own|reflex|off`).
static FORCE: AtomicU8 = AtomicU8::new(0);

/// How frames begin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    Off,
    Own,
    Reflex,
    AntiLag,
}

impl Way {
    const ALL: [Way; 4] = [Way::Off, Way::Own, Way::Reflex, Way::AntiLag];

    pub fn name(self) -> &'static str {
        match self {
            Way::Off => "off",
            Way::Own => "the port's own",
            Way::Reflex => "Reflex",
            Way::AntiLag => "Anti-Lag 2",
        }
    }
}

/// Frames are measured without the setting too (somebody asked: `latency`).
static MEASURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn measuring() -> bool {
    MEASURE.load(Relaxed) || crate::overlay::on()
}

/// The window's swapchain for these calls, once there is one.
static WINDOW: Mutex<Option<Latency>> = Mutex::new(None);

pub(super) fn window(l: Latency) {
    *WINDOW.lock() = Some(l);
}
fn with_window(f: impl FnOnce(&Latency)) {
    if let Some(l) = WINDOW.lock().as_ref() {
        f(l);
    }
}

fn forced() -> u8 {
    static ENV: OnceLock<()> = OnceLock::new();
    ENV.get_or_init(|| {
        let f = match std::env::var("SOTC_LATENCY").as_deref() {
            Ok("own") => 1,
            Ok("reflex") => 2,
            Ok("off") => 3,
            _ => 0,
        };
        FORCE.store(f, Relaxed);
    });
    FORCE.load(Relaxed)
}

/// The device has Reflex.
pub fn has_reflex() -> bool {
    super::card().is_some_and(|g| g.caps.reflex)
}

/// The device has Anti-Lag 2.
pub fn has_anti_lag() -> bool {
    super::card().is_some_and(|g| g.caps.anti_lag)
}

/// How frames begin now.
pub fn way() -> Way {
    let reflex = has_reflex() && WINDOW.lock().is_some();
    match (forced(), MODE.load(Relaxed)) {
        (1, _) => Way::Own,
        (2, _) if reflex => Way::Reflex,
        (2, _) => Way::Own,
        (3, _) => Way::Off,
        (4, _) if has_anti_lag() => Way::AntiLag,
        (_, 0) => Way::Off,
        (_, 2 | 3) if reflex => Way::Reflex,
        (_, 4) if has_anti_lag() => Way::AntiLag,
        _ => Way::Own,
    }
}

/// A frame's present number: the game's own number of it. (Pictures between two frames carry none, nor does a frame presented a second
/// time: Reflex counts the work and the steps of each frame by it, and a number out of turn would lump frames together.)
fn id_of(frame: u64) -> u64 {
    frame
}

/// The last frames shown, by number % 16: the frame, its present number, the submission that ends it.
static SHOWN: Mutex<[(u64, u64, u64); 16]> = Mutex::new([(0, 0, 0); 16]);
/// The last present number given.
static LAST_ID: AtomicU64 = AtomicU64::new(0);

/// `latency frames`: what happens to the next frames, step by step, for the log.
static STEPS: Mutex<Vec<(u64, &'static str, Instant)>> = Mutex::new(Vec::new());
static STEPS_LEFT: AtomicU64 = AtomicU64::new(0);
fn step(frame: u64, what: &'static str) {
    if STEPS_LEFT.load(Relaxed) == 0 {
        return;
    }
    STEPS.lock().push((frame, what, Instant::now()));
    if STEPS_LEFT.fetch_sub(1, Relaxed) == 1 {
        let mut l = std::mem::take(&mut *STEPS.lock());
        l.sort_by_key(|s| s.2);
        let first = l[0].2;
        let lines: Vec<String> = l.iter().map(|s| format!("{:.2} {} {}", (s.2 - first).as_secs_f64() * 1e3, s.0, s.1)).collect();
        crate::info!("latency frames (ms, frame, step): {}", lines.join("; "));
    }
}

// --- The render thread's side ------------------------------------------------------------------------------------------

/// Reflex is told of each frame's steps only while it is chosen: else telling would only cost time on the game's threads.
fn telling() -> bool {
    way() == Way::Reflex
}

/// A run of recordings on the card: what frame it was for, when it was handed over, when the card began and ended it by its own clock (`gpu::Gpu::when`); whether
/// it was a picture between two frames.
#[derive(Clone, Copy, Debug)]
struct Run {
    tag: u64,
    handed: Instant,
    begun: u64,
    ended: u64,
    again: bool,
}
/// Runs the card hasn't said the times of yet: the frame, when it was handed over, the two questions, whether it is a picture between.
static OPEN: Mutex<VecDeque<(u64, Instant, u32, u32, bool)>> = Mutex::new(VecDeque::new());

/// Recordings to go in front of a run and behind it, which note the card's clock; nothing where nobody would look at it.
pub(super) struct Timed {
    pub questions: [u32; 2],
    pub before: Submission,
    pub after: Submission,
}
pub(super) fn timed() -> Option<Timed> {
    let g = core().g;
    if !g.caps.clocks || (way() == Way::Off && !measuring()) {
        return None;
    }
    let (Some(x), Some(y)) = (g.query(Query::Time), g.query(Query::Time)) else { return None };
    let note = |at: u32| -> Option<Submission> {
        let mut c: Commands = g.commands().ok()?;
        c.note_time(at);
        Some(c.finish().apart())
    };
    Some(Timed { questions: [x, y], before: note(x)?, after: note(y)? })
}
/// That run was handed over just now, for frame `frame` (`again`: a picture between two).
pub(super) fn handed(frame: u64, q: Option<[u32; 2]>, again: bool) {
    let Some(q) = q else { return };
    let mut l = OPEN.lock();
    l.push_back((frame, Instant::now(), q[0], q[1], again));
    if l.len() > 256 {
        l.pop_front();
    }
}
fn run_times(g: &'static Gpu) -> Vec<Run> {
    let (mut out, mut l) = (Vec::new(), OPEN.lock());
    while let Some(&(tag, handed, x, y, again)) = l.front() {
        let Some(ended) = g.answer(Query::Time, y) else { break };
        l.pop_front();
        let begun = g.answer(Query::Time, x).unwrap_or(ended);
        out.push(Run { tag, handed, begun, ended, again });
    }
    out
}

/// The frame builder begins to hand over the recordings of `frame`.
pub(super) fn submitting(frame: u64) {
    let g = core().g;
    if g.caps.reflex {
        let tell = telling();
        g.set_frame(if tell { id_of(frame) } else { 0 });
        if tell {
            with_window(|w| w.mark(id_of(frame), Mark::SubmitBegin));
        }
    }
}

/// `frame` is about to be presented, its last submission `n`: its present number, 0 for none (presented before).
pub(super) fn presenting(frame: u64, n: u64) -> u64 {
    step(frame, "present");
    let want = id_of(frame);
    let id = if LAST_ID.fetch_max(want, AcqRel) < want { want } else { 0 };
    SHOWN.lock()[frame as usize % 16] = (frame, id, n);
    if id != 0 {
        if telling() {
            with_window(|w| w.mark(id, Mark::SubmitEnd));
        }
        watch_shown(frame, id);
    }
    id
}

/// The frame builder has handed over a frame: what the card has said since is taken in here, off the game's main thread, which holds the
/// game up most of the time.
pub(super) fn settle() {
    let start = Instant::now();
    let own = way() == Way::Own;
    let mut o = OWN.lock();
    o.settle(own);
    let busy = o.busy();
    drop(o);
    note_settled(start.elapsed(), busy);
}

/// What a frame needs by itself, without what it waits for (ms): the game's part, the frame builder's, the card's; the last so many of each.
struct Needs([([f32; 32], usize); 3]);
static NEEDS: Mutex<Needs> = Mutex::new(Needs([([0.0; 32], 0); 3]));
/// A frame's part took so long: 0 the game's, 1 the frame builder's, 2 the card's.
pub(super) fn needed(part: usize, took: f32) {
    let mut n = NEEDS.lock();
    let (l, k) = &mut n.0[part];
    l[*k % 32] = took;
    *k += 1;
}
impl Needs {
    /// All of it: of each part what nine of ten of the last frames needed at most.
    fn all(&self) -> f32 {
        self.0
            .iter()
            .map(|(l, k)| {
                let n = (*k).min(32);
                let mut l = *l;
                l[..n].sort_unstable_by(f32::total_cmp);
                if n == 0 { 0.0 } else { l[(n * 9 / 10).min(n - 1)] }
            })
            .sum()
    }
}

/// What is known of the frames on the screen, from the one thread that asks the driver, and how long before its turn there a frame begins.
struct Shown {
    /// The newest present number seen as shown (or given up).
    id: u64,
    /// How far apart they are to come, and when the next one is due.
    step: Duration,
    due: Option<Instant>,
    /// So many quarters of that before its turn a frame begins (`LEAST` to `MOST`).
    lead: u32,
    /// The frames since that is so, and which of the last ones missed their turn (the newest the lowest bit).
    frames: u32,
    late: u128,
    /// Since when it is so; how many seconds until less is tried again; when it was last tried, and what a frame needed then.
    since: Option<Instant>,
    hold: u32,
    tried: Option<(Instant, f32)>,
    /// What a frame needed by itself where a lead was too short (`Needs`, ms; 0: it never was), by the lead.
    short: [f32; (MOST + 1) as usize],
}
/// Less than two steps needs nothing of the frame just before, which may not even be on its way to the screen yet.
const LEAST: u32 = 5;
const FIRST: u32 = 8;
const MOST: u32 = 24;
/// So many late ones among the last 128 are too many. Among the last 24 they come one after the other: then it is far too short.
const LATE: u32 = 3;
const BURST: u32 = 24;
static SEEN: (Mutex<Shown>, parking_lot::Condvar) = (Mutex::new(Shown::new()), parking_lot::Condvar::new());

/// The least lead there is now: with pictures between, those before a frame need its camera.
fn least() -> u32 {
    if super::between::share() > 1 { FIRST } else { LEAST }
}

impl Shown {
    const fn new() -> Shown {
        Shown { id: 0, step: Duration::ZERO, due: None, lead: FIRST, frames: 0, late: 0, since: None, hold: 1, tried: None, short: [0.0; (MOST + 1) as usize] }
    }
    fn change(&mut self, lead: u32, now: Instant) {
        (self.lead, self.since, self.frames, self.late) = (lead, Some(now), 0, 0);
    }
    /// A frame came onto the screen, where one is to come every `step`; `needs`: what one needs by itself lately (ms); `least`: no shorter lead than that.
    fn frame(&mut self, now: Instant, step: Duration, needs: f32, least: u32) {
        let since = *self.since.get_or_insert(now);
        if self.step != step || self.lead < least {
            (self.step, self.due) = (step, None);
            self.change(self.lead.max(least), now);
        }
        let Some(due) = self.due else {
            self.due = Some(now + step);
            return;
        };
        // How far from its turn, in steps. Who waits for it wakes a millisecond or three late now and then: that is no frame that missed its turn, the next one is there on time again.
        let off = (now.saturating_duration_since(due).as_secs_f64() - due.saturating_duration_since(now).as_secs_f64()) / step.as_secs_f64().max(1e-6);
        // (Something was loaded, or nothing holds them back.)
        if !(-0.7..7.0).contains(&off) {
            self.due = Some(now + step);
            if off > 0.0 {
                (self.frames, self.late) = (0, 0);
                return;
            }
        } else {
            // (The steps it missed are over; the rest is mostly the waker's, and a little of it the display's own.)
            let missed = if off > 0.7 { off.round().max(1.0) } else { 0.0 };
            self.due = Some(due + step.mul_f64(1.0 + missed + 0.1 * (off - missed).max(-0.7)).max(Duration::ZERO));
        }
        self.frames += 1;
        self.late = self.late << 1 | (off > 0.7) as u128;
        let late = self.late.count_ones();
        if late >= LATE && self.lead < MOST {
            // Frames that begin sooner may come in time. (What is too short for this one is too short for less as well.)
            for x in &mut self.short[..=self.lead as usize] {
                *x = if *x > 0.0 { x.min(needs) } else { needs };
            }
            // (A longer while until less is tried again where it didn't do just now; once for each try, however many steps this goes up. Not where a frame needs more all at once: land came in.)
            let lately = |t: Instant| now.duration_since(t) < Duration::from_secs(10);
            self.hold = if self.tried.take().is_some_and(|(t, n)| lately(t) && needs <= 1.25 * n) {
                (self.hold * 2).min(120)
            } else if lately(since) {
                self.hold
            } else {
                1
            };
            let burst = (self.late & ((1 << BURST) - 1)).count_ones() >= LATE;
            self.change((self.lead + if burst { 4 } else { 1 }).min(MOST), now);
        } else if self.lead > least && self.frames >= 64 && late <= 1 {
            // Less again after a while, far out a whole step at once: when a frame needs clearly less than where that was too short, or after four times as long whatever it needs (it may have been
            // something else).
            let to = (self.lead - if self.lead > 12 { 4 } else { 1 }).max(least);
            let short = self.short[to as usize];
            let hold = match short == 0.0 || needs < 0.9 * short {
                true if self.lead > 12 => 1,
                true => self.hold,
                false => self.hold * 4,
            };
            if now.duration_since(since) >= Duration::from_secs(hold as u64) {
                // (The one that did, and all beyond it, are long enough for what a frame needs now.)
                self.short[self.lead as usize..].fill(0.0);
                self.tried = Some((now, needs));
                self.change(to, now);
            }
        }
    }
}

/// Whether the display paces the frames by when each begins: then a picture goes out as soon as it is there. (With so long a lead nothing waits for the display any more.)
pub(super) fn tied() -> bool {
    paced() && super::between::share() == 1 && SEEN.0.lock().lead < MOST - 4
}

/// In words: how long before its turn on the screen a frame begins, and how many of the last ones missed theirs.
pub(super) fn lead() -> String {
    if !waits_for_display() || way() != Way::Own {
        return String::new();
    }
    let g = SEEN.0.lock();
    format!("; begun {:.2} steps before their turn, {} of the last {} missed it", g.lead as f32 / 4.0, g.late.count_ones(), g.frames.min(128))
}

/// Waits until the present with this number is on the screen, or so long.
fn wait_seen(id: u64, within: Duration) -> bool {
    let until = Instant::now() + within;
    let mut g = SEEN.0.lock();
    while g.id < id {
        if SEEN.1.wait_until(&mut g, until).timed_out() {
            return g.id >= id;
        }
    }
    true
}

/// Whether the display's own step paces the frames: under V-Sync, with a limit no lower than its rate (`pace`). Then the limit has nothing to wait for: two clocks
/// that nearly agree would show a frame twice, or drop one, whenever one gets past the other.
pub(super) fn paced() -> bool {
    waits_for_display() && way() == Way::Own && core().g.caps.present_wait && super::frame::limit().is_none_or(|f| super::frame::display().is_none_or(|hz| f + 0.5 >= hz))
}
/// Pictures wait for the display's refresh.
pub(super) fn waits_for_display() -> bool {
    matches!(crate::config::vsync(), crate::config::VSync::On)
}

/// With V-Sync: when each frame reaches the screen, by waiting for its present on a thread of its own (from its beginning to then:
/// `note_screen`).
fn watch_shown(frame: u64, id: u64) {
    if !waits_for_display() || !core().g.caps.present_wait {
        return;
    }
    static TO: OnceLock<std::sync::mpsc::Sender<(u64, u64)>> = OnceLock::new();
    let to = TO.get_or_init(|| {
        let (to, from) = std::sync::mpsc::channel::<(u64, u64)>();
        let _ = std::thread::Builder::new().name("shown".into()).spawn(move || {
            crate::log::set_thread_name("shown");
            crate::cores::away();
            while let Ok((frame, id)) = from.recv() {
                let w = WINDOW.lock().clone();
                let Some(w) = w else { continue };
                let there = w.wait_shown(id, Duration::from_millis(200));
                step(frame, if there { "shown" } else { "never shown" });
                {
                    // (One that is never shown isn't waited for any more either: the window changed.)
                    let mut g = SEEN.0.lock();
                    g.id = g.id.max(id);
                    if there {
                        // (With pictures between, and under a limit lower than the display's rate, they come so much farther apart.)
                        let rate = super::frame::display().unwrap_or(60.0).max(30.0);
                        let rate = super::frame::limit().map_or(rate, |l| l.min(rate)).max(1.0);
                        let (before, needs) = (g.lead, NEEDS.lock().all());
                        g.frame(Instant::now(), Duration::from_secs_f64(super::between::share() as f64 / rate), needs, least());
                        if g.lead != before && measuring() {
                            crate::info!("native: low latency: a frame begins {:.2} steps before its turn on the screen, not {:.2} (it needs {needs:.1} ms by itself)", g.lead as f32 / 4.0, before as f32 / 4.0);
                        }
                    }
                    SEEN.1.notify_all();
                }
                if there {
                    let begun = BEGUN.lock()[frame as usize % 64];
                    if let (Some(b), true) = (begun.1, begun.0 == frame) {
                        note_screen(b.elapsed());
                    }
                }
            }
        });
        to
    });
    let _ = to.send((frame, id));
}

/// The first frame AMD's driver held back since Anti-Lag 2 was chosen: from it on it is told when they are presented.
static LAG_FROM: AtomicU64 = AtomicU64::new(u64::MAX);

/// Around presenting a picture with number `id`: Reflex and Anti-Lag are told of a frame's own.
pub(super) fn around_present(id: u64, before: bool) {
    if before && id != 0 && id >= LAG_FROM.load(Relaxed) {
        core().g.anti_lag(Some((gpu::LagStep::Present, id)));
    }
    if id != 0 && telling() {
        with_window(|w| w.mark(id, if before { Mark::PresentBegin } else { Mark::PresentEnd }));
    }
}

// --- The main thread's side --------------------------------------------------------------------------------------------

/// The main thread has come to the end of `frame` and hands it over.
pub(super) fn ended(frame: u64) {
    if let Some(t) = begun(frame) {
        needed(0, t.elapsed().as_secs_f32() * 1e3);
    }
    if telling() {
        with_window(|w| w.mark(id_of(frame), Mark::Ended));
    }
}

/// How long a run of recordings may wait for the card when it gets there: what the card's next work is ready ahead by (µs).
const AHEAD_US: f64 = 500.0;
/// The card is taken as idle before a run when it had nothing for so long (µs): less is work that isn't timed.
const IDLE_US: f64 = 200.0;
/// The card holds the game up while it works on the game's own frames this much of the time at least: then their work waits in line for
/// it. (Waits in line with gaps between are for something else: the window's next image, which the desktop gives back once a refresh.)
const BUSY: f64 = 0.85;
const MOST_SLEEP_US: f64 = 100_000.0;

/// The port's own way: what it has learned of the card.
struct Own {
    /// How long a frame waits before it begins, beyond the card being done with the frame two before (µs). 0 while the card isn't
    /// what holds the game up: then a frame doesn't wait for the one two before either.
    sleep: f64,
    /// How long a run waits after it is handed over when the card has nothing else (µs): the driver's own part.
    floor: f64,
    /// The runs answered lately, ordered by when the card began them.
    runs: VecDeque<Run>,
    /// The newest frame whose first run has been looked at.
    first: u64,
    /// For the frames not yet measured: the end of their last run so far, and how long the card worked on them (its clock).
    ends: VecDeque<(u64, u64, u64)>,
    /// When the last frame began.
    last_begin: Option<Instant>,
}
static OWN: Mutex<Own> = Mutex::new(Own { sleep: 0.0, floor: 50.0, runs: VecDeque::new(), first: 0, ends: VecDeque::new(), last_begin: None });

/// The last frames by number % 64: the frame, when it began, how long it waited for that (µs), how it began, the port's own sleep in that
/// (µs).
static BEGUN: Mutex<[(u64, Option<Instant>, f32, Way, f32); 64]> = Mutex::new([(0, None, 0.0, Way::Off, 0.0); 64]);

/// When that frame began, if it is one of the last.
pub(super) fn begun(frame: u64) -> Option<Instant> {
    let b = BEGUN.lock()[frame as usize % 64];
    b.1.filter(|_| b.0 == frame)
}

/// Which moment a frame shows (`bytime::behind`): known once its step is.
static SHOWS: Mutex<[(u64, Option<Instant>); 64]> = Mutex::new([(0, None); 64]);
/// `frame` begins `behind` seconds after the moment it shows.
pub(super) fn evened(frame: u64, behind: f32) {
    let m = begun(frame).and_then(|t| if behind >= 0.0 { t.checked_sub(Duration::from_secs_f32(behind)) } else { Some(t + Duration::from_secs_f32(-behind)) });
    SHOWS.lock()[frame as usize % 64] = (frame, m);
}
/// The moment that frame shows, if it is one of the last.
pub(super) fn shows(frame: u64) -> Option<Instant> {
    let s = SHOWS.lock()[frame as usize % 64];
    s.1.filter(|_| s.0 == frame)
}

/// What was told to Reflex last.
static TOLD: Mutex<Option<Sleep>> = Mutex::new(None);

/// The main thread is about to begin `frame` (behind the limit's wait and the engine's own for the card): waits as long as the setting has it.
pub(super) fn begin(frame: u64) {
    let way = way();
    if has_reflex() {
        let want = Sleep { on: way == Way::Reflex, boost: way == Way::Reflex && MODE.load(Relaxed) == 3, interval_us: 0 };
        let mut t = TOLD.lock();
        if *t != Some(want) {
            with_window(|w| w.set_sleep(want));
            *t = Some(want);
            crate::info!("native: low latency: {}{}", way.name(), if want.boost { ", the card's clock kept up" } else { "" });
        }
    }
    if has_anti_lag() {
        let on = way == Way::AntiLag;
        if (LAG_FROM.load(Relaxed) != u64::MAX) != on {
            LAG_FROM.store(if on { id_of(frame) } else { u64::MAX }, Relaxed);
            crate::info!("native: low latency: {}", way.name());
            if !on {
                core().g.anti_lag(None);
            }
        }
    }
    // (While programs are made before the game goes on, or a place is loaded, nobody plays, and the loading goes on with every frame.)
    let loading = super::hold::progress().is_some() || super::hold::loading();
    let mut used = 0.0;
    let start = Instant::now();
    step(frame, "the limit's wait is over");
    let mut o = OWN.lock();
    let long_ago = o.last_begin.is_none_or(|t| t.elapsed() > Duration::from_millis(250));
    if loading || long_ago || way != Way::Own {
        o.sleep = 0.0;
    }
    match way {
        _ if loading => {}
        Way::Reflex => {
            drop(o);
            // (Should the driver not answer, as when nothing is presented, the next frames don't wait for it.)
            static MISSED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let w = WINDOW.lock().clone();
            if let Some(w) = w {
                if MISSED.load(Relaxed) > 0 {
                    MISSED.fetch_sub(1, Relaxed);
                } else if !w.sleep(Duration::from_millis(100)) {
                    MISSED.store(30, Relaxed);
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| crate::warn!("native: low latency: Reflex didn't say when to begin a frame within 100 ms"));
                }
            }
            o = OWN.lock();
        }
        Way::AntiLag => {
            drop(o);
            core().g.anti_lag(Some((gpu::LagStep::Input, id_of(frame))));
            o = OWN.lock();
        }
        Way::Own => {
            let sleep = o.sleep;
            used = sleep;
            drop(o);
            let before = SHOWN.lock()[(frame.wrapping_sub(2)) as usize % 16];
            if before.0 == frame.wrapping_sub(2) && before.2 != 0 && before.1 != 0 {
                // Where the card holds the game up: once it has finished the frame two before. (Else this would only cost frames: the
                // game's main thread, its render thread and the card each have a frame of their own.)
                if sleep > 0.0 {
                    core().g.wait(before.2);
                }
                // With V-Sync: so long before its turn on the screen (`Shown`), by when the one so many frames before got there.
                if waits_for_display() && core().g.caps.present_wait {
                    let lead = SEEN.0.lock().lead.max(least());
                    let back = lead.div_ceil(4) as u64;
                    let one = SHOWN.lock()[(frame.wrapping_sub(back)) as usize % 16];
                    if one.0 == frame.wrapping_sub(back) && one.1 != 0 {
                        let there = wait_seen(one.1, Duration::from_millis(50));
                        step(one.0, if there { "seen by a later one" } else { "not seen by a later one" });
                        // (Where a later one is there already it is behind its time.)
                        let from = {
                            let g = SEEN.0.lock();
                            g.due.filter(|_| there && g.id == one.1).and_then(|t| (t + g.step * (back as u32 * 4 - lead) / 4).checked_sub(g.step))
                        };
                        if let Some(t) = from.filter(|t| *t > Instant::now()) {
                            super::frame::wait_until(t);
                        }
                    }
                }
            }
            if sleep >= 50.0 {
                super::frame::wait_until(Instant::now() + Duration::from_secs_f64(sleep / 1e6));
            }
            o = OWN.lock();
        }
        Way::Off => {}
    }
    let now = Instant::now();
    step(frame, "begins");
    o.last_begin = Some(now);
    drop(o);
    BEGUN.lock()[frame as usize % 64] = (frame, Some(now), (now - start).as_secs_f32() * 1e6, way, used as f32);
    if way == Way::Reflex {
        with_window(|w| {
            w.mark(id_of(frame), Mark::Begin);
            w.mark(id_of(frame), Mark::Input);
        });
    }
}

impl Own {
    /// How much of the time of the last runs the card worked on the game's own frames: pictures between two frames and gaps count as idle.
    fn busy(&self) -> Option<f64> {
        let (first, last) = (self.runs.front()?, self.runs.back()?);
        let span = last.ended.saturating_sub(first.begun);
        let work: u64 = self.runs.iter().filter(|r| !r.again).map(|r| r.ended.saturating_sub(r.begun)).sum();
        (span > 0 && self.runs.len() >= 16).then(|| work as f64 / span as f64)
    }

    /// Takes in what the card has said since the last frame: how long the frames' work waited for it (learned from only when `learn`),
    /// and when each frame was done.
    fn settle(&mut self, learn: bool) {
        let g = core().g;
        let mut new = run_times(g);
        if new.is_empty() {
            return;
        }
        new.sort_by_key(|r| r.begun);
        let ns = g.caps.timestamps_ns;
        for r in new {
            // What the card did last before this run began.
            let before = self.runs.iter().filter(|x| x.ended <= r.begun.saturating_add(1)).max_by_key(|x| x.ended).copied();
            if !r.again && r.tag > self.first {
                // The first run of a frame: what the card was doing when its work got there.
                self.first = r.tag;
                let gap = before.map(|b| r.begun.saturating_sub(b.ended) as f64 * ns / 1e3);
                let waited = g.when(r.begun).map(|b| b.saturating_duration_since(r.handed).as_secs_f64() * 1e6);
                // (Each measure is set against the sleep its own frame had: they come two or three frames late, and adding them up
                // would overshoot.)
                let had = BEGUN.lock()[r.tag as usize % 64];
                let had = if had.0 == r.tag { had.4 as f64 } else { self.sleep };
                // (Only while the card holds the game up does a frame wait for it at all.)
                let held = self.busy().is_some_and(|b| b >= BUSY);
                if learn && !held {
                    self.sleep = 0.0;
                }
                let learn = learn && held;
                let line = match (gap, waited) {
                    (Some(g), w) if g > IDLE_US => {
                        // It had nothing to do: the frame could have begun so much earlier.
                        if let Some(w) = w {
                            self.floor = self.floor * 0.9 + w.min(2000.0) * 0.1;
                        }
                        if learn {
                            self.sleep = self.sleep.min((had - (g - AHEAD_US)).max(0.0));
                        }
                        Some(0.0)
                    }
                    // Busy with pictures between two frames: those fill only what the card has left over, so it isn't what holds the game up.
                    _ if before.is_some_and(|b| b.again) => {
                        if learn {
                            self.sleep = self.sleep.min((had * 0.5 - AHEAD_US).max(0.0));
                        }
                        Some(0.0)
                    }
                    (_, Some(w)) => {
                        // Busy with frames of the game's own until then: the work waited in line so long.
                        let line = (w - self.floor).max(0.0);
                        if learn {
                            self.sleep = (had + 0.7 * (line - AHEAD_US)).clamp(0.0, MOST_SLEEP_US);
                        }
                        Some(line)
                    }
                    _ => None,
                };
                if let Some(l) = line {
                    note_wait(l);
                }
            }
            if !r.again {
                let busy = r.ended.saturating_sub(r.begun);
                match self.ends.iter_mut().find(|e| e.0 == r.tag) {
                    Some(e) => (e.1, e.2) = (e.1.max(r.ended), e.2 + busy),
                    None => self.ends.push_back((r.tag, r.ended, busy)),
                }
            }
            self.runs.push_back(r);
            while self.runs.len() > 64 {
                self.runs.pop_front();
            }
        }
        // The frames before the newest one begun on the card are complete: from their beginning to the card being done with them.
        while self.ends.front().is_some_and(|e| e.0 < self.first) {
            let (frame, end, busy) = self.ends.pop_front().unwrap();
            let begun = BEGUN.lock()[frame as usize % 64];
            needed(2, (busy as f64 * ns / 1e6) as f32);
            if let (Some(b), Some(e), true) = (begun.1, g.when(end), begun.0 == frame) {
                super::frame::card_time(frame, e, (busy as f64 * ns / 1e6) as f32);
                note_latency(e.saturating_duration_since(b), begun.2 as f64, begun.3, (busy as f64 * ns / 1e6) as f32);
            }
        }
        while self.ends.len() > 32 {
            self.ends.pop_front();
        }
    }
}

// --- Measured --------------------------------------------------------------------------------------------------------

struct Measured {
    /// Each frame measured lately: when, from its beginning to the card done (ms), how long its work waited for the card (ms), how long
    /// it waited to begin (ms), how long the card worked on it (ms).
    recent: VecDeque<(Instant, f32, f32, f32, f32)>,
    wait: f32,
    /// The longest time taking in the card's answers took (ms).
    settled: f32,
    /// How much of the time lately the card worked on the game's own frames.
    busy: f32,
    phase: Phase,
}
#[derive(Default)]
struct Phase {
    name: String,
    latency: Vec<f32>,
    waits: Vec<f32>,
    slept: f64,
    /// Frames begun each way: off, the port's own, Reflex.
    ways: [u32; Way::ALL.len()],
    /// With V-Sync: from a frame's beginning to its being on the screen (ms).
    screen: Vec<f32>,
}
static MEASURED: Mutex<Option<Measured>> = Mutex::new(None);

fn measured<T>(f: impl FnOnce(&mut Measured) -> T) -> T {
    let mut g = MEASURED.lock();
    f(g.get_or_insert_with(|| Measured { recent: VecDeque::new(), wait: 0.0, settled: 0.0, busy: 0.0, phase: Phase { name: "start".into(), ..Default::default() } }))
}

fn note_wait(us: f64) {
    measured(|m| {
        m.wait = (us / 1e3) as f32;
        m.phase.waits.push(m.wait);
    });
}

fn note_settled(d: Duration, busy: Option<f64>) {
    measured(|m| {
        m.settled = m.settled.max(d.as_secs_f32() * 1e3);
        if let Some(b) = busy {
            m.busy = b as f32;
        }
    });
}

fn note_screen(d: Duration) {
    let ms = d.as_secs_f32() * 1e3;
    if ms < 1000.0 {
        measured(|m| {
            m.phase.screen.push(ms);
        });
    }
}

fn note_latency(d: Duration, slept_us: f64, way: Way, card_ms: f32) {
    let ms = d.as_secs_f32() * 1e3;
    // (Something was loaded in between.)
    if ms > 1000.0 {
        return;
    }
    let now = Instant::now();
    measured(|m| {
        m.recent.push_back((now, ms, m.wait, (slept_us / 1e3) as f32, card_ms));
        while m.recent.front().is_some_and(|r| now.duration_since(r.0) > Duration::from_secs(10)) {
            m.recent.pop_front();
        }
        // (Whoever asks begins a stretch; without anybody asking it doesn't grow for ever.)
        if m.phase.latency.len() > 1 << 18 {
            m.phase = Phase { name: "later".into(), ..Default::default() };
        }
        m.phase.latency.push(ms);
        m.phase.slept += slept_us / 1e3;
        m.phase.ways[way as usize] += 1;
    });
}

/// From a frame's beginning to the card being done with it, over the last second (ms); None while nothing is measured.
pub fn recent() -> Option<f32> {
    let now = Instant::now();
    measured(|m| {
        let (n, s) = m.recent.iter().filter(|r| now.duration_since(r.0) <= Duration::from_secs(1)).fold((0, 0.0), |(n, s), r| (n + 1, s + r.1));
        (n > 0).then(|| s / n as f32)
    })
}

fn summary(p: &Phase) -> String {
    if p.latency.is_empty() {
        return format!("latency [{}]: no frames measured", p.name);
    }
    let mut l = p.latency.clone();
    l.sort_by(f32::total_cmp);
    let q = |f: f64| l[((l.len() as f64 - 1.0) * f).round() as usize];
    let mean = l.iter().sum::<f32>() / l.len() as f32;
    let waits = if p.waits.is_empty() { 0.0 } else { p.waits.iter().sum::<f32>() / p.waits.len() as f32 };
    let reflex = if has_reflex() {
        let t = WINDOW.lock().as_ref().map(|w| w.timings()).unwrap_or_default();
        let mut r: Vec<f32> = t.iter().filter(|t| t.simulation.0 != 0 && t.device.1 > t.simulation.0).map(|t| (t.device.1 - t.simulation.0) as f32 / 1e3).collect();
        r.sort_by(f32::total_cmp);
        if r.is_empty() { String::new() } else { format!("; the driver's own count of the last {}: mean {:.1} p50 {:.1}", r.len(), r.iter().sum::<f32>() / r.len() as f32, r[r.len() / 2]) }
    } else {
        String::new()
    };
    let ways: Vec<String> = Way::ALL.iter().filter(|w| p.ways[**w as usize] > 0).map(|w| format!("{} {}", w.name(), p.ways[*w as usize])).collect();
    let screen = if p.screen.is_empty() {
        String::new()
    } else {
        let mut s = p.screen.clone();
        s.sort_by(f32::total_cmp);
        format!("; to the screen ms mean {:.2} p50 {:.2} p95 {:.2}", s.iter().sum::<f32>() / s.len() as f32, s[s.len() / 2], s[(s.len() * 95 / 100).min(s.len() - 1)])
    };
    format!(
        "latency [{}]: {} frames ({}), from the beginning to the card done ms mean {mean:.2} p50 {:.2} p95 {:.2} p99 {:.2} max {:.1}; waited for the card {waits:.2} ms, waited to begin {:.2} ms a frame{screen}{reflex}",
        p.name,
        l.len(),
        ways.join(", "),
        q(0.5),
        q(0.95),
        q(0.99),
        l[l.len() - 1],
        p.slept / l.len() as f64
    )
}

/// Ends the current stretch (its summary in the log) and begins `name`.
pub fn mark(name: &str) {
    measured(|m| {
        if !m.phase.latency.is_empty() {
            crate::info!("{}", summary(&m.phase));
        }
        m.phase = Phase { name: name.into(), ..Default::default() };
    });
}

/// Control command `latency [own|reflex|off|auto]`: how frames begin whatever the setting, for comparisons in one run (auto: as the setting
/// says); `latency frames`: the next frames step by step in the log; `latency mark NAME`: the summary since the last mark, and a new one begun; without a word,
/// what it is.
pub fn command(args: &[&str]) -> String {
    match args.first().copied() {
        Some("own") => FORCE.store(1, Relaxed),
        Some("reflex") => FORCE.store(2, Relaxed),
        Some("off") => FORCE.store(3, Relaxed),
        Some("antilag") => FORCE.store(4, Relaxed),
        Some("auto") => FORCE.store(0, Relaxed),
        Some("frames") => STEPS_LEFT.store(160, Relaxed),
        Some("mark") => mark(args.get(1).unwrap_or(&"next")),
        Some(w) => return format!("latency: unknown {w}"),
        None => {}
    }
    MEASURE.store(true, Relaxed);
    forced();
    format!("latency: {}; {}", way().name(), recent().map_or("nothing measured yet".into(), |ms| format!("{ms:.1} ms from a frame's beginning to the card done")))
}

// --- For tests ---------------------------------------------------------------------------------------------------------

/// To try the setting on a card slower than this one: `SOTC_SLOW_CARD=<ms>` has the card work about so much longer on each frame, by
/// filling a buffer again and again (how often follows what the card took the last times). A recording to go behind the frame's own.
pub(super) fn slow_card() -> Option<Submission> {
    static MS: OnceLock<f64> = OnceLock::new();
    let ms = *MS.get_or_init(|| std::env::var("SOTC_SLOW_CARD").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0.0));
    if ms <= 0.0 {
        return None;
    }
    struct Burn {
        buffer: gpu::Buffer,
        fills: u32,
        open: VecDeque<(u32, u32, u32)>,
    }
    static BURN: Mutex<Option<Burn>> = Mutex::new(None);
    const SIZE: u64 = 64 << 20;
    let card = core().g;
    let mut g = BURN.lock();
    if g.is_none() {
        match card.buffer(SIZE) {
            Ok(buffer) => *g = Some(Burn { buffer, fills: 8, open: VecDeque::new() }),
            Err(e) => {
                crate::warn!("SOTC_SLOW_CARD: {e}");
                return None;
            }
        }
        crate::info!("native: the card is made slower by about {ms} ms a frame (SOTC_SLOW_CARD)");
    }
    let b = g.as_mut().unwrap();
    while let Some(&(x, y, k)) = b.open.front() {
        let Some(t1) = card.answer(Query::Time, y) else { break };
        let t0 = card.answer(Query::Time, x).unwrap_or(t1);
        b.open.pop_front();
        let took = (t1.saturating_sub(t0) as f64 * card.caps.timestamps_ns / 1e6).max(0.01);
        b.fills = ((k as f64 * ms / took).round() as u32).clamp(1, 20_000);
    }
    let (Some(x), Some(y)) = (card.query(Query::Time), card.query(Query::Time)) else { return None };
    let mut c = card.commands().ok()?;
    c.note_time(x);
    for i in 0..b.fills {
        c.fill_buffer(&b.buffer, 0, SIZE, i);
    }
    c.note_time(y);
    b.open.push_back((x, y, b.fills));
    Some(c.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_begins_as_late_as_none_comes_late() {
        let (step, mut now) = (Duration::from_micros(6_060), Instant::now());
        let mut s = Shown::new();
        // (`each`: how many of the display's steps after the one before a frame came, by its number and the lead it had.)
        // (Whoever tells of it wakes up to 3 ms late.)
        let mut run = |s: &mut Shown, n: u32, needs: f32, least: u32, each: &dyn Fn(u32, u32) -> u32| {
            let mut late = 0;
            for i in 0..n {
                let k = each(i, s.lead);
                late += (k > 1) as u32;
                now += step * k;
                s.frame(now + Duration::from_micros([0, 300, 1200, 0, 3000, 100, 0][i as usize % 7]), step, needs, least);
            }
            late
        };
        // Nothing ever comes late: down to the least within a few seconds.
        run(&mut s, 200, 3.0, LEAST, &|_, _| 1);
        assert_eq!(s.lead, 7);
        run(&mut s, 500, 3.0, LEAST, &|_, _| 1);
        assert_eq!((s.lead, s.hold), (LEAST, 1));
        // Pictures between want more of it at once.
        run(&mut s, 2, 3.0, FIRST, &|_, _| 1);
        assert_eq!(s.lead, FIRST);
        // Two steps and a quarter do, less has one in twenty come late: it stays there, and tries less and less often.
        let some = |i: u32, lead: u32| if lead < 9 && i % 20 == 0 { 2 } else { 1 };
        run(&mut s, 2_000, 9.0, LEAST, &some);
        assert_eq!(s.lead, 9);
        let late = run(&mut s, 100_000, 9.0, LEAST, &some);
        assert!(late < 40, "{late}");
        assert_eq!((s.lead, s.hold), (9, 120));
        // Land comes in, one after the other late: whole steps more within a few frames, and back as soon as a frame needs less by itself.
        run(&mut s, 7, 14.0, LEAST, &|_, lead| if lead < 17 { 2 } else { 1 });
        assert_eq!(s.lead, 17);
        run(&mut s, 700, 14.0, LEAST, &|_, lead| if lead < 17 { 2 } else { 1 });
        assert_eq!(s.lead, 17);
        run(&mut s, 1_000, 9.0, LEAST, &some);
        assert!(s.lead <= 11, "{}", s.lead);
        // The same just after less was tried: not much longer until it is back.
        while s.lead != 8 {
            run(&mut s, 1, 9.0, LEAST, &some);
        }
        let hold = s.hold;
        run(&mut s, 14, 14.0, LEAST, &|_, lead| if lead < 20 { 2 } else { 1 });
        assert_eq!((s.lead, s.hold), (20, hold));
        run(&mut s, 600, 9.0, LEAST, &some);
        assert!(s.lead <= 12, "{}", s.lead);
        // A loading screen between two frames is no late one, and a PC that can't keep up isn't held at all.
        s = Shown::new();
        run(&mut s, 58, 5.0, LEAST, &|i, _| if i % 5 == 0 { 400 } else { 1 });
        assert_eq!((s.late.count_ones(), s.lead), (0, FIRST));
        run(&mut s, 30, 9.0, LEAST, &|_, _| 2);
        assert_eq!(s.lead, MOST);
    }

    #[test]
    fn what_a_frame_needs() {
        let mut n = Needs([([0.0; 32], 0); 3]);
        assert_eq!(n.all(), 0.0);
        for i in 0..100 {
            n.0[0].0[i % 32] = if i % 32 == 3 { 50.0 } else { 2.0 };
            n.0[0].1 = i + 1;
        }
        n.0[2] = ([4.0; 32], 3);
        assert_eq!(n.all(), 6.0);
    }
}
