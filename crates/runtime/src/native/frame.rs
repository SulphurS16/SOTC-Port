//! A frame's end: lists handed to the card in order, the pace kept, screenshots taken. (Showing the pictures: `showing`.)

use super::timeline::mark;
use super::patch::{base, rd};
use super::{calls, core, textures};
use gnm::Uploads;
use gnm::tape::Tape;
use gnm::gpu::{Access, Buffer, Image, Region, Submission};
use parking_lot::{Condvar, Mutex};
use std::sync::mpsc::Sender;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

/// What the lists of the frame under way did.
static COUNTS: Mutex<gnm::Counts> = Mutex::new(gnm::Counts { draws: 0, dispatches: 0, passes: 0, barriers: 0, pipelines: 0, lost: 0, watched: 0 });
/// Frames the game has ended, frames handed to the card, the submissions of the latest of those; and who waits for one.
static ENDED: AtomicU64 = AtomicU64::new(0);
static DONE: Mutex<(u64, [u64; 8])> = Mutex::new((0, [0; 8]));
static MORE: Condvar = Condvar::new();

fn whole(ctx: u64) -> Option<Tape> {
    let c = calls::take(ctx)?;
    let l = c.finish();
    {
        let mut n = COUNTS.lock();
        let k = c.counts;
        (n.draws, n.dispatches, n.passes, n.barriers, n.lost) = (n.draws + k.draws, n.dispatches + k.dispatches, n.passes + k.passes, n.barriers + k.barriers, n.lost + k.lost);
        n.watched += k.watched;
        super::water::add(&k);
    }
    calls::give_back(c);
    Some(l)
}

/// One of the game's lists is whole: its commands are made at once, on the frame builder's thread. (Nothing on the processor waits
/// for what it does before the frame is over, so the frame goes to the card in one piece.)
pub fn submit(ctx: u64) {
    if let Some(l) = whole(ctx) {
        send(Message::List(l));
    }
}

/// What the frame builder is told.
enum Message {
    List(Tape),
    Flip(Whole),
    /// The last frame waits no longer for the next one's camera (`settled`).
    Alone,
    /// What is known of the frame whose lists come next (`between::look`).
    Known(Box<super::between::Known>),
    /// Its view for the check of the pictures, which is told them in the order of the frames too. (Taken as it was newest when a picture was done, one in ten had the next frame's, and the frame
    /// after that none of its own: a hand's turn looked as if it stood still for a picture and jumped, 2026-12-27.)
    Seen(super::watching::Newest),
}

/// A frame's end as the game's threads leave it.
struct Whole {
    /// Which of the frames the game has ended it is (`ENDED`).
    number: u64,
    last: Option<Tape>,
    uploads: Uploads,
    picture: Option<Arc<Image>>,
    /// The picture's entry in the table of images (u32::MAX: none).
    entry: u32,
    buffer: i32,
    arg: i64,
}

/// The frame builder: a thread of its own that makes the commands of each list as it comes, and at the flip those of the last
/// ones, hands the frame over and shows it. The game goes on meanwhile.
fn send(m: Message) {
    static TO: OnceLock<Mutex<Sender<Message>>> = OnceLock::new();
    let to = TO.get_or_init(|| {
        let (to, from) = std::sync::mpsc::channel::<Message>();
        std::thread::Builder::new()
            .name("frame builder".into())
            .stack_size(16 << 20)
            .spawn(move || {
                crate::log::set_thread_name("frame builder");
                // (The frame's critical path: above other programs.)
                #[cfg(windows)]
                crate::thread::raise_priority();
                let mut frame = super::between::begin();
                let mut between = super::between::Between::default();
                for m in from {
                    super::deaf();
                    match m {
                        Message::List(l) => frame.add(core(), l),
                        Message::Flip(w) => show(w, std::mem::replace(&mut frame, super::between::begin()), &mut between),
                        Message::Alone => {
                            if let Some(n) = between.too_late() {
                                done(n);
                            }
                        }
                        Message::Seen(s) => super::watching::newest(s),
                        Message::Known(k) => {
                            if let Some(n) = between.known(k) {
                                done(n);
                            }
                        }
                    }
                }
            })
            .ok();
        Mutex::new(to)
    });
    if to.lock().send(m).is_err() {
        crate::error!("native: nobody builds the frames any more");
    }
}

/// The frame's last list.
pub fn flip(ctx: u64, buffer: i32, arg: i64) {
    let last = whole(ctx);
    super::water::frame();
    crate::prompts::tend(&core().textures);
    super::memory::sync();
    super::memory::pieces_frame();
    let shown = textures::display(buffer);
    gnm::watch::again(core());
    mark("the last list is ready", 0);
    crate::bytime::frame();
    // (With pictures between the frames each has its time on the display: held back before it is handed over, so that the next one's camera is known by
    // the time they are due. Without, a frame goes to the card as soon as it is whole, and the wait is the next one's: `wait_frame`.)
    if super::between::on() {
        pace();
    }
    let number = ENDED.fetch_add(1, Relaxed) + 1;
    super::latency::ended(number);
    let w = Whole { number, last, uploads: core().uploads(), picture: shown.as_ref().map(|t| t.image.clone()), entry: shown.as_ref().map_or(u32::MAX, |t| t.slots.first + t.t.first_mip), buffer, arg };
    send(Message::Flip(w));
}

/// What the game's next frame but one needs to know (`wait_frame`): the last submission that reads this one's memory.
fn done(n: u64) {
    let mut d = DONE.lock();
    d.0 += 1;
    let k = d.0 as usize & 7;
    d.1[k] = n;
    MORE.notify_all();
}

/// `between::look`.
pub fn known(k: Box<super::between::Known>) {
    send(Message::Known(k));
}
pub fn seen(s: super::watching::Newest) {
    send(Message::Seen(s));
}

fn show(w: Whole, f: gnm::tape::Frame, between: &mut super::between::Between) {
    let begun = Instant::now();
    // (The frame before still waited for this one's camera: nothing comes between.)
    if let Some(n) = between.too_late() {
        done(n);
    }
    let frame = crate::picture::FRAMES.load(Relaxed) + 1;
    let Whole { number, last, uploads, picture, entry, buffer, arg } = w;
    let (mut l, lists, kept) = core().build_keeping(uploads, f, last);
    if let Some(s) = between.before() {
        l[0].commands.insert(0, s);
    }
    let timed = super::latency::timed().map(|t| {
        l[0].commands.insert(0, t.before);
        (t.questions, t.after)
    });
    mark("commands made", l.len() as u64);
    // (What is added goes behind the frame's work: its last piece is the first queue's.)
    let end = &mut l.last_mut().unwrap().commands;
    let shots = shots(frame);
    let mut taken = None;
    if let (Some(i), false) = (&picture, shots.is_empty()) {
        taken = capture(i).map_err(|e| crate::error!("native: a screenshot: {e}")).ok().map(|(s, b)| {
            end.push(s);
            b
        });
    }
    let film = picture.as_ref().and_then(|i| super::film::take(i, end, 0.0));
    let looks = super::look::take(end);
    end.extend(super::latency::slow_card());
    let questions = timed.map(|(q, after)| {
        end.push(after);
        q
    });
    super::latency::submitting(number);
    let t = Instant::now();
    let n = match &picture {
        Some(i) => super::showing::put(i, entry, l, number, questions),
        _ => {
            let n = core().submit(l, &[], None);
            super::latency::handed(number, questions, false);
            n
        }
    };
    // (The card's work memory for the commands it made itself this frame is free again once it has finished this submission.)
    gnm::generated::submitted(n);
    let shown = t.elapsed();
    super::latency::needed(1, begun.elapsed().as_secs_f32() * 1e3 - super::showing::WAITED.swap(0, Relaxed) as f32 / 1e3);
    mark("handed over", n);
    // (What of the frame comes again for pictures between it and the next: they wait for that one's camera, and are the last to read this
    // one's memory.)
    if !between.frame(lists, kept, picture.as_ref().map(|i| (i, entry)), n, number) {
        done(n);
    }
    if let (Some(b), Some(i)) = (taken, &picture) {
        save(b, i.desc.width, i.desc.height, n, shots);
    }
    if let Some(f) = film {
        f(n);
    }
    super::look::save(looks, n);
    super::look::trace(n);
    super::look::times(n);
    super::look::whole(n);
    super::look::order();
    super::buffers::check(frame);
    core().frame();
    // (The parameters of all materials, their pictures' descriptions among them: 4 MiB the game fills in its own memory and has the
    // card copy to its block each frame, 0x117160. Whoever looks at a table there reads the game's: `MaterialParamHeap`.)
    static MATERIALS: std::sync::Once = std::sync::Once::new();
    if !MATERIALS.is_completed() {
        // SAFETY: two pointers the game sets once.
        let (own, card) = unsafe { (rd::<u64>(base() + 0x2ed2108), rd::<u64>(base() + 0x2ed2110)) };
        if own != 0 && card != 0 {
            MATERIALS.call_once(|| core().space.mirror(card, own, 4 << 20));
        }
    }
    crate::picture::FRAMES.store(frame, Relaxed);
    crate::hle::libs::videoout::flipped(buffer, arg);
    super::latency::settle();
    count(shown);
}

/// Waits until the card has done all frames handed over so far (at most two seconds: false). Nothing comes between the last one and the next.
pub fn settled() -> bool {
    send(Message::Alone);
    let until = Instant::now() + Duration::from_secs(2);
    let n = {
        let (frame, mut d) = (ENDED.load(Relaxed), DONE.lock());
        while d.0 < frame && Instant::now() < until {
            MORE.wait_for(&mut d, Duration::from_millis(100));
        }
        d.1[frame as usize & 7]
    };
    while n != 0 && !core().g.wait(n) {
        if core().g.finished() == u64::MAX || Instant::now() > until {
            return false;
        }
    }
    true
}

/// Waits, sleeping, until the card has finished the frame before the one just ended (the game's own wait spins): what that one
/// was told lies where the next one is told its things. The game would look for `want` in `label`; its first frame writes what
/// stands there from the start. Then the next frame begins: at its time under a limit, and as late as the card allows (`latency`).
pub fn wait_frame(label: u64, want: u64) {
    let from = Instant::now();
    let ended = ENDED.load(Relaxed);
    let frame = ended.saturating_sub(1);
    if frame > 0 {
        let n = {
            let mut d = DONE.lock();
            while d.0 < frame {
                if MORE.wait_for(&mut d, Duration::from_secs(5)).timed_out() {
                    crate::warn!("native: waiting for frame {frame} to be handed to the card");
                }
            }
            d.1[frame as usize & 7]
        };
        while n != 0 && !core().g.wait(n) {
            if core().g.finished() == u64::MAX {
                break; // (The card is lost; nothing comes any more.)
            }
        }
    }
    // SAFETY: the game's label, as its own code reads it.
    let there = || unsafe { std::ptr::read_volatile(label as *const u64) } == want;
    let until = Instant::now() + Duration::from_millis(50);
    while !there() && Instant::now() < until {
        std::thread::sleep(Duration::from_micros(200));
    }
    if !there() {
        // (The card is through with that frame, and the mark isn't there: its recordings were left out, `Submission::missing`. The game would look for it for ever.)
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| crate::warn!("native: a frame's mark was missing: written by the port"));
        // SAFETY: as above; the card, which writes it otherwise, writes nothing more of that frame.
        unsafe { std::ptr::write_volatile(label as *mut u64, want) };
    }
    // (Another window in front, and the player wants the game to wait then.)
    crate::focus::wait_while_paused();
    super::prepare::rest();
    if !super::between::on() {
        pace();
    }
    super::latency::begin(ended + 1);
    WAITED.fetch_add(from.elapsed().as_micros() as u64, Relaxed);
    crate::bytime::begun();
    super::latency::evened(ended + 1, crate::bytime::behind());
    super::strands::FRAME.fetch_add(1, Relaxed);
    super::hung::FRAME.fetch_add(1, Relaxed);
}

// --- Pace -------------------------------------------------------------------------------------------------------------------

/// Holds the frame back to the limit in force: `SOTC_FPS` for tests, else the player's (`frame_limit`: none, the display's refresh rate,
/// or a number). The game runs in its unlocked mode under it and keeps its pace at any rate (`bytime`). A frame that comes late
/// starts the schedule anew rather than letting the next ones crowd in.
fn pace() {
    static NEXT: Mutex<Option<Instant>> = Mutex::new(None);
    // (With pictures between the engine's frames the limit is theirs together. Where V-Sync holds them each has its time on the display as well, whatever the limit; without it nothing but the limit
    // holds them. Until 2026-12-28 the display's rate always did: without any limit, too, all that was shown was held to it.)
    let share = super::between::share();
    let least = match (super::latency::waits_for_display(), share as usize - 1) {
        (true, n) => super::room::least_apart(n, display()).as_secs_f64(),
        (_, 0) => 0.0,
        // (The card gets its time for all of them. The engine went on with its next frame as soon as it could, frames stood in line, the window had no image left, and a number the player chose brought
        // none at all where the game alone was faster than the display.)
        (_, n) => super::room::whole(super::showing::work(), n) / 1e3,
    };
    // (Under V-Sync the display's step paces the frames: `latency::paced`.)
    let every = limit().filter(|_| share > 1 || !super::latency::paced()).map_or(0.0, |rate| share as f64 / rate).max(least);
    if every <= 0.0 || super::hold::loading() {
        *NEXT.lock() = None;
        return;
    }
    let every = Duration::from_secs_f64(every);
    let mut next = NEXT.lock();
    let now = Instant::now();
    match *next {
        Some(t) if t > now => {
            wait_until(t);
            // (Without pictures between it waits within `wait_frame`, which counts it.)
            if super::between::on() {
                WAITED.fetch_add((t - now).as_micros() as u64, Relaxed);
            }
            *next = Some(t + every);
        }
        Some(t) if now < t + every / 2 => *next = Some(t + every),
        _ => *next = Some(now + every),
    }
}

/// When frames are shown under a limit. What a frame shows is the moment the game began it, and it begins them on time; they are ready at uneven times after
/// that. So each is shown the same time after its beginning: as long as nearly all of the last ones needed. One that needs longer is late by itself and leaves
/// the others where they are. (From another port, its `native/pace.rs`.)
struct Even {
    /// What the last frames needed, in microseconds.
    needed: [u32; LAST],
    n: usize,
    after: f64,
}
const LAST: usize = 64;
/// So many of them may have needed longer.
const LATE: usize = 2;
static EVEN: Mutex<Even> = Mutex::new(Even { needed: [0; LAST], n: 0, after: 0.0 });

impl Even {
    /// How long after its beginning to show a frame that was ready after `needed`.
    fn turn(&mut self, needed: Duration, step: Duration) -> Duration {
        let (us, step) = (needed.as_secs_f64() * 1e6, step.as_secs_f64() * 1e6);
        // (Something was loaded: no measure for the next ones.)
        if us > step * 4.0 {
            return needed;
        }
        self.needed[self.n % LAST] = us as u32;
        self.n += 1;
        let n = self.n.min(LAST);
        let mut l = self.needed;
        l[..n].sort_unstable();
        let most = l[(n - 1).saturating_sub(LATE)] as f64;
        // (It moves slowly, or would be uneven itself.)
        self.after = if self.n <= LATE { most } else { self.after + (most - self.after).clamp(step * -0.002, step * 0.02) };
        // (No frame waits longer than half of one.)
        if self.after <= us || self.after > us + step / 2.0 { needed } else { Duration::from_secs_f64(self.after / 1e6) }
    }
}

/// Waits until it is time to show a frame begun then, which is ready now. (Where the display itself shows frames in step there is nothing to wait for.)
pub(super) fn turn(began: Option<Instant>) {
    let (Some(began), Some(rate)) = (began, limit()) else { return };
    if super::latency::paced() || super::hold::progress().is_some() || super::hold::loading() {
        return;
    }
    let after = EVEN.lock().turn(began.elapsed(), Duration::from_secs_f64(1.0 / rate));
    wait_until(began + after);
}

/// How long the engine has waited since the start, for the limit, the display and the card, in microseconds.
static WAITED: AtomicU64 = AtomicU64::new(0);
pub fn waited() -> u64 {
    WAITED.load(Relaxed)
}
/// The display's own rate.
pub fn display() -> Option<f64> {
    match crate::window::refresh_hz() {
        0 => None,
        // (59 Hz and the like are 59.94.)
        hz => Some(if matches!(hz, 59 | 119 | 143 | 239) { (hz + 1) as f64 * 1000.0 / 1001.0 } else { hz as f64 }),
    }
}

/// Pictures a second at most, by the limit in force; None: there is none.
pub fn limit() -> Option<f64> {
    let fps = crate::tune::get(crate::tune::FPS);
    if fps > 0 {
        Some(fps as f64)
    } else if crate::tune::get(crate::tune::FRAME_CAP) == 0 {
        // (`SOTC_FRAME_CAP=0`: test runs measuring without any limit.)
        None
    } else {
        match crate::config::frame_limit() {
            crate::config::FrameLimit::None => None,
            crate::config::FrameLimit::Fps(n) => Some(n as f64),
            crate::config::FrameLimit::Display => display(),
        }
    }
}

/// Pictures a second at most that anything holds them to, the engine's and those between them together: the limit, and the display's rate with V-Sync. None: nothing does.
pub fn held() -> Option<f64> {
    let display = display().filter(|_| super::latency::waits_for_display());
    match (limit(), display) {
        (Some(l), Some(d)) => Some(l.min(d)),
        (l, d) => l.or(d),
    }
}

/// Sleeps until shortly before `t` (the system's timer is coarse), then waits the rest out on the processor.
pub(super) fn wait_until(t: Instant) {
    let spin = Duration::from_micros(1500);
    let now = Instant::now();
    if t > now + spin {
        std::thread::sleep(t - now - spin);
    }
    while Instant::now() < t {
        std::hint::spin_loop();
    }
}

// --- Figures ----------------------------------------------------------------------------------------------------------------

struct Second {
    began: Instant,
    last: Instant,
    frames: Vec<f32>,
    shown: Duration,
    counts: gnm::Counts,
    waited: (usize, u64),
}

/// Every frame's length into `frames.txt` in the run's folder (`SOTC_FRAME_TIMES=1`): when it ended on the log's clock and how long
/// it took, both in ms, to find what single slow frames had in them (the log's lines at that time).
fn times(ms: f32) {
    use std::io::Write;
    static FILE: std::sync::OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> = std::sync::OnceLock::new();
    let f = FILE.get_or_init(|| {
        (std::env::var("SOTC_FRAME_TIMES").is_ok_and(|v| v == "1"))
            .then(|| crate::run_dir().and_then(|d| std::fs::File::create(d.join("frames.txt")).ok()))
            .flatten()
            .map(|f| Mutex::new(std::io::BufWriter::new(f)))
    });
    if let Some(f) = f {
        let mut w = f.lock();
        let _ = writeln!(w, "{:.3} {ms:.3}", crate::log::elapsed_ms());
        // (Written out now and then: a run stopped from outside keeps most of it.)
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Relaxed) % 1024 == 0 {
            let _ = w.flush();
        }
    }
}

/// What the card took for each frame, into `card.txt` beside `frames.txt`: the frame's number, when the card was done with it on the log's clock, and how long it
/// worked on it, both in ms. (Read some frames later, from the card's own clock.)
pub(super) fn card_time(frame: u64, done: Instant, ms: f32) {
    use std::io::Write;
    static FILE: std::sync::OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> = std::sync::OnceLock::new();
    let f = FILE.get_or_init(|| {
        (std::env::var("SOTC_FRAME_TIMES").is_ok_and(|v| v == "1"))
            .then(|| crate::run_dir().and_then(|d| std::fs::File::create(d.join("card.txt")).ok()))
            .flatten()
            .map(|f| Mutex::new(std::io::BufWriter::new(f)))
    });
    if let Some(f) = f {
        let at = crate::log::elapsed_ms() - done.elapsed().as_secs_f64() * 1e3;
        let mut w = f.lock();
        let _ = writeln!(w, "{frame} {at:.3} {ms:.3}");
        if frame % 1024 == 0 {
            let _ = w.flush();
        }
    }
}

/// Counts a frame; a line of figures every two seconds.
fn count(shown: Duration) {
    static S: Mutex<Option<Second>> = Mutex::new(None);
    let now = Instant::now();
    let c = std::mem::take(&mut *COUNTS.lock());
    let mut s = S.lock();
    let p = core().programs;
    let waited = (p.waited.0.load(Relaxed), p.waited.1.load(Relaxed));
    let s = s.get_or_insert_with(|| Second { began: now, last: now, frames: vec![], shown: Duration::ZERO, counts: c, waited });
    s.frames.push((now - s.last).as_secs_f32() * 1e3);
    times((now - s.last).as_secs_f32() * 1e3);
    super::hitches::frame((now - s.last).as_secs_f32() * 1e3);
    super::pool::tend((now - s.last).as_secs_f32() * 1e3);
    super::heat::tend();
    s.last = now;
    s.shown += shown;
    s.counts = c;
    if now - s.began < Duration::from_secs(2) {
        return;
    }
    if let Some(l) = super::between::status() {
        crate::info!("native: {l}");
    }
    if let Some(l) = crate::hle::libs::files::status() {
        crate::info!("files: {l}");
    }
    super::keep_translations();
    super::memory_for_programs();
    p.tick((crate::log::elapsed_ms() / 1e3) as u32);
    if let Some(l) = super::heat::status() {
        crate::info!("native: {l}");
    }
    if let Some(l) = super::wishes::status() {
        crate::info!("native: {l}");
    }
    if let Some(l) = super::loading::status() {
        crate::info!("loading: {l}");
    }
    let a = super::memory::again();
    if a[1] > 0 {
        crate::info!("native: {} pages the game wrote while they were copied, {} of them caught in the middle and mended", a[0], a[1]);
    }
    let mut f = std::mem::take(&mut s.frames);
    // (Hitches by name: frames of more than 25 ms, in order.)
    let long: Vec<String> = f.iter().filter(|x| **x > 25.0).map(|x| format!("{x:.0}")).collect();
    if !long.is_empty() {
        crate::info!("native: {} frames over 25 ms: {}", long.len(), long[..long.len().min(24)].join(" "));
    }
    if let Some((n, ms)) = super::hitches::told() {
        crate::info!("native: {n} frames much longer than those about them, {ms:.0} ms in all");
    }
    f.sort_by(f32::total_cmp);
    let at = |q: f32| f[((f.len() - 1) as f32 * q) as usize];
    let k = s.counts;
    let (used, held) = core().g.memory_used();
    let told = core().frames().map_or(([0; 2], 0), |f| f.used());
    if let Some(p) = core().frames().map(|f| f.pieces()) {
        crate::info!("native: large pieces told in a frame at most: {} the processor writes ({} KiB), {} the card writes ({} KiB)", p[0], p[1] >> 10, p[2], p[3] >> 10);
    }
    let steps = gnm::order::COUNTS.each_ref().map(|c| c.load(Relaxed));
    let spent = gnm::order::SPENT.each_ref().map(|c| c.swap(0, Relaxed));
    let built = gnm::tape::BUILT.each_ref().map(|c| c.swap(0, Relaxed));
    let per = |us: u32| us as f32 / 1000.0 / f.len().max(1) as f32;
    let waits = gnm::tape::WAITS.each_ref().map(|c| c.swap(0, Relaxed) / f.len().max(1) as u32);
    crate::info!(
        "native: {} frames in {:.1} s, ms median {:.2}, 95 % {:.2}, worst {:.2}; building after the flip {:.2}, in all {:.2} (order {:.2}: copies {:.2}, looks {:.2}, levels {:.2}; commands {:.2}); presenting {:.2}; last frame {} draws, {} dispatches, {} passes, {} waits (now {} levels of {} steps, {} of which may touch more than is known; the card's own {} a frame, {} of them for draws' arguments), {} lost; pipelines {} made ({} waited for, {} ms; {} joined, {} us each, {} without their parts ready; making them: modules {} ms, parts {} ms, {} variants translated in {} ms: {} for inputs, {} for targets, {} for counted draws), {} to translate; {} textures, {} of {} MiB of memory (on the card {}, where the system counts {}), {} of {} in the game's buffers; told {} + {} KiB a frame at most ({} KiB over), {} KiB copied; the game holds {:?} MiB, texture pixels given back {:?} (MiB, pages touched again); decals recorded of all {:?}",
        f.len(),
        (now - s.began).as_secs_f32(),
        at(0.5),
        at(0.95),
        at(1.0),
        per(built[2]),
        per(built[0] + built[1]),
        per(built[0]),
        per(spent[0]),
        per(spent[1]),
        per(spent[2]),
        per(built[1]),
        s.shown.as_secs_f32() * 1e3 / f.len() as f32,
        k.draws,
        k.dispatches,
        k.passes,
        k.barriers,
        steps[1],
        steps[0],
        steps[2],
        waits[0] + waits[1],
        waits[1],
        k.lost,
        p.made.load(Relaxed),
        waited.0 - s.waited.0,
        (waited.1 - s.waited.1) / 1000,
        p.joined.0.load(Relaxed),
        p.joined.1.load(Relaxed) / p.joined.0.load(Relaxed).max(1) as u64,
        p.parts_waited.load(Relaxed),
        p.spent[0].swap(0, Relaxed) / 1000,
        p.spent[1].swap(0, Relaxed) / 1000,
        p.spent[2].swap(0, Relaxed),
        p.spent[3].swap(0, Relaxed) / 1000,
        p.spent[4].swap(0, Relaxed),
        p.spent[5].swap(0, Relaxed),
        p.spent[6].swap(0, Relaxed),
        p.waiting(),
        core().textures.len(),
        used >> 20,
        held >> 20,
        core().g.video_memory_of().iter().step_by(2).sum::<u64>() >> 20,
        core().g.video_memory().map_or(0, |x| x[1] >> 20),
        core().arena.used().0 >> 20,
        core().arena.used().1 >> 20,
        told.0[0] >> 10,
        told.0[1] >> 10,
        told.1 >> 10,
        super::memory::copied() >> 10,
        super::memory::held(),
        super::memory::given(),
        super::decals::counts()
    );
    *s = Second { began: now, last: now, frames: vec![], shown: Duration::ZERO, counts: k, waited };
}

// --- Screenshots --------------------------------------------------------------------------------------------------------------

/// The files asked for of this frame.
fn shots(frame: u64) -> Vec<std::path::PathBuf> {
    use crate::hle::libs::videoout::{PLAYER_SHOT, SHOT_BURST, SHOT_REQUEST};
    let mut l = vec![];
    // (The player's screenshot key, `photo::screenshot`.)
    if PLAYER_SHOT.swap(false, Relaxed) {
        l.extend(crate::hle::libs::videoout::player_shot_path());
    }
    let Some(dir) = crate::run_dir() else { return l };
    if let Some(n) = SHOT_REQUEST.lock().take() {
        l.push(dir.join(format!("shot_{n}.png")));
    }
    let mut g = SHOT_BURST.lock();
    if let Some((name, left, every, skip, i)) = g.as_mut() {
        if *skip > 0 {
            *skip -= 1;
        } else {
            l.push(dir.join(format!("shot_{name}_{i:02}.png")));
            *i += 1;
            *left -= 1;
            *skip = every.saturating_sub(1);
            if *left == 0 {
                crate::info!("shots {name}: the last at flip {frame}");
                *g = None;
            }
        }
    }
    l
}

/// Records a copy of a picture the processor can read.
pub(super) fn capture(i: &Arc<Image>) -> Result<(Submission, Buffer), String> {
    let g = core().g;
    let (w, h) = (i.desc.width, i.desc.height);
    let b = g.readback_buffer((w * h * 4) as u64)?;
    let mut c = g.commands()?;
    // (An HDR picture as an ordinary screen would show it.)
    let plain = super::showing::converted(&mut c, i, super::showing::games_hdr(), super::showing::Out::Plain, 1);
    let i = plain.as_ref().unwrap_or(i);
    c.buffers(Access::All, Access::CopyFrom);
    c.barriers();
    c.copy_from_image(i, &Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [w, h, 1] }, &b, 0, false);
    c.buffers(Access::CopyTo, Access::All);
    Ok((c.finish(), b))
}

/// Writes a copied picture (ten bits a channel) to files, on a thread of its own.
pub(super) fn save(b: Buffer, w: u32, h: u32, submission: u64, files: Vec<std::path::PathBuf>) {
    static N: AtomicU64 = AtomicU64::new(0);
    let name = format!("screenshot {}", N.fetch_add(1, Relaxed));
    let r = std::thread::Builder::new().name(name).spawn(move || {
        if submission == 0 || !core().g.wait(submission) {
            return;
        }
        // SAFETY: the card is done with the buffer, which holds four bytes for each pixel.
        let s = unsafe { std::slice::from_raw_parts(b.ptr() as *const u32, (w * h) as usize) };
        let mut px = Vec::with_capacity(s.len() * 4);
        for v in s {
            px.extend([(v >> 2) as u8, (v >> 12) as u8, (v >> 22) as u8, 255]);
        }
        let png = crate::png::png(w, h, &px);
        for f in files {
            let tmp = f.with_extension("png.tmp");
            match std::fs::write(&tmp, &png).and_then(|_| std::fs::rename(&tmp, &f)) {
                Ok(()) => crate::info!("screenshot written: {}", f.display()),
                Err(e) => crate::warn!("screenshot {}: {e}", f.display()),
            }
        }
    });
    if let Err(e) = r {
        crate::warn!("screenshot: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames begun every 16.7 ms that need 6 to 9 ms are shown as evenly as they begin; one that needs longer is late alone.
    #[test]
    fn frames_are_shown_evenly_under_a_limit() {
        let step = Duration::from_micros(16_667);
        let mut e = Even { needed: [0; LAST], n: 0, after: 0.0 };
        let need = |i: u64| Duration::from_micros(6_000 + i * 1_237 % 3_000);
        let after: Vec<f64> = (0..400).map(|i| e.turn(need(i), step).as_secs_f64() * 1e3).collect();
        let last = &after[200..];
        let (lo, hi) = last.iter().fold((f64::MAX, 0f64), |(a, b), x| (a.min(*x), b.max(*x)));
        assert!(hi - lo < 0.3 && lo > 8.5 && hi < 9.2, "{lo} to {hi}");
        let long = Duration::from_millis(20);
        assert_eq!(e.turn(long, step), long);
        let next = e.turn(need(1), step).as_secs_f64() * 1e3;
        assert!(next < hi + 0.4, "{next}");
        // What was loaded is no measure.
        assert_eq!(e.turn(Duration::from_millis(900), step), Duration::from_millis(900));
    }
}
