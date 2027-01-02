//! The window: pictures put into its images and shown, the engine's frames as they come, those between them (`between`) at their moments.

use super::core;
use super::moments::{Evenly, Moments, Rate};
use gnm::gpu::{Access, Buffer, Commands, Image, Next, Present, Presented, Region, Submission, Surface, Swapchain};
use gnm::tape::Piece;
use parking_lot::{Condvar, Mutex, MutexGuard};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

struct Window {
    chain: Swapchain,
    /// Goes up whenever its images are made anew: an image taken before is gone then.
    made: u32,
    calm: Calm,
}

/// The moments in which nobody minds a frame of thirty milliseconds, for images made anew only because the driver could show others better (`Swapchain::hinted`): as the game starts, in a menu,
/// as it comes in front again. Once in each, however often the driver says so: on some PCs it never stops.
struct Calm {
    since: Instant,
    now: bool,
    left: u32,
}
impl Calm {
    fn new() -> Calm {
        Calm { since: Instant::now(), now: false, left: 0 }
    }
    /// Asked with every frame. True: the images may be made anew now.
    fn may(&mut self, hinted: bool, menu: bool, came: bool) -> bool {
        let early = self.since.elapsed() < Duration::from_secs(20);
        let now = early || menu || came;
        if now && !self.now {
            self.left = if early { 2 } else { 1 };
        }
        self.now = now;
        let may = now && hinted && self.left > 0;
        self.left -= may as u32;
        may
    }
}
static WINDOW: Mutex<Option<Window>> = Mutex::new(None);
/// A picture of the window's image asked for (`native window`).
pub(super) static WINDOW_SHOT: Mutex<Option<std::path::PathBuf>> = Mutex::new(None);

/// Shows frames in a window from now on.
pub fn show_in(surface: Surface, size: (u32, u32)) -> Result<(), String> {
    screen();
    let chain = core().g.swapchain(surface, size, sync(), crate::picture::hdr_wanted(), super::between::images())?;
    if let Some(linear) = chain.hdr {
        crate::info!("native: the display takes HDR ({})", if linear { "linear light" } else { "HDR10" });
    }
    super::latency::window(chain.latency());
    *WINDOW.lock() = Some(Window { chain, made: 0, calm: Calm::new() });
    Ok(())
}
/// Tells the driver whether it may take the whole screen for the window: in exclusive fullscreen only.
fn screen() {
    let own = crate::window::display_mode() == sotc_config::settings::DisplayMode::Fullscreen;
    core().g.screen.store(own, Relaxed);
}

/// The display is set to HDR, and the player wants that.
pub fn takes_hdr() -> bool {
    WINDOW.lock().as_ref().is_some_and(|w| w.chain.hdr.is_some())
}

/// How the window takes its pictures.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Out {
    Plain,
    /// HDR10: BT.2020's colours by the PQ curve.
    Hdr10,
    /// Light, 80 nits a unit.
    Linear,
}
/// Pictures of ten bits a channel, as the engine's display buffers and HDR10 windows are, and of four floats.
const TEN: gnm::gpu::Format = gnm::gpu::Format(24);
const FLOATS: gnm::gpu::Format = gnm::gpu::Format::RGBA16F;

/// The game's picture is HDR10 itself (its own switch on the Display page).
pub(super) fn games_hdr() -> bool {
    crate::hle::libs::videoout::GAMES_HDR.load(Relaxed)
}

/// `native hdr ten|linear|off`: the window's pictures go through that kind of HDR and back, to look at the way there without such a display.
pub(super) static THROUGH: Mutex<Option<Out>> = Mutex::new(None);

/// The power the game's own "Screen Brightness" puts every colour to on its way to the display (`hle::libs::videoout::GAMMA`); 1: none.
fn bend() -> f32 {
    let gamma = f32::from_bits(crate::hle::libs::videoout::GAMMA.load(Relaxed));
    if (gamma - 1.0).abs() < 0.004 { 1.0 } else { gamma }
}

/// The finished picture as whoever gets it takes it (`programs/hdr.comp`), in an image of ours; None: it is that already. `hdr`: it comes as HDR10; `who`: 0 the window,
/// 1 a screenshot, 2 and 3 the way through and back (`THROUGH`).
pub(super) fn converted(c: &mut Commands, picture: &Arc<Image>, hdr: bool, out: Out, who: usize) -> Option<Arc<Image>> {
    static PASS: [Mutex<Option<Option<Pass>>>; 4] = [const { Mutex::new(None) }; 4];
    let bend = if who == 3 { 1.0 } else { bend() };
    if bend == 1.0 && ((hdr, out) == (false, Out::Plain) || (hdr, out) == (true, Out::Hdr10)) {
        return None;
    }
    let mut p = PASS[who].lock();
    let p = p.get_or_insert_with(|| Pass::new("HDR", include_bytes!("programs/hdr.spv"))).as_mut()?;
    let (w, h) = (picture.desc.width, picture.desc.height);
    let (from, to) = (p.entry(picture)?, p.room(c, w, h, if out == Out::Linear { FLOATS } else { TEN })?);
    c.buffers(Access::All, Access::Storage);
    c.barriers();
    let white = crate::picture::hdr_white();
    c.compute(&p.pipeline, &[from, to.1, w, h, white.to_bits(), hdr as u32, match out { Out::Plain => 0, Out::Hdr10 => 1, Out::Linear => 2 }, bend.to_bits()], w.div_ceil(8), h.div_ceil(8), 1);
    c.buffers(Access::Storage, Access::CopyFrom);
    c.barriers();
    Some(to.0)
}

/// How pictures wait for the display, by the player's choice as it stands (`window::resized` after a change).
fn sync() -> Present {
    match crate::config::vsync() {
        crate::config::VSync::On => Present::Wait,
        crate::config::VSync::Fast => Present::Newest,
        crate::config::VSync::Off => Present::Immediate,
    }
}

/// One of the window's images to draw on.
pub struct Free {
    next: Presented,
    made: u32,
    /// The picture on it, by the watch's count.
    number: u64,
}

/// The window's images made anew if it changed; false: there is nothing to show on now.
fn fits(w: &mut Window) -> bool {
    use crate::window::{CLIENT_H, CLIENT_W};
    let size = (CLIENT_W.load(Relaxed), CLIENT_H.load(Relaxed));
    if w.chain.lost && size.0 > 0 && size.1 > 0 {
        // (Where none is to be had yet, the next frame asks again.)
        match crate::window::handles().ok_or_else(|| "no window".to_string()).and_then(|(i, h)| core().g.surface(i, h)) {
            Ok(s) => {
                crate::warn!("native: the driver has lost the window's surface: another one is made");
                w.chain.resurface(s);
            }
            Err(e) => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| crate::warn!("native: the driver has lost the window's surface, and there is no other: {e}"));
                return false;
            }
        }
    }
    let better = w.calm.may(w.chain.hinted, crate::title_patches::in_menu() == Some(true), crate::window::came_lately());
    let why = crate::window::to_make_anew().or((size != (w.chain.width, w.chain.height)).then_some("another size")).or(better.then_some("the driver could show others better"));
    if let Some(why) = why.filter(|_| size.0 > 0 && size.1 > 0) {
        crate::info!("native: the window's images are made anew: {why}");
        w.made += 1;
        screen();
        if let Err(e) = w.chain.resize(size, sync(), crate::picture::hdr_wanted(), super::between::images()) {
            crate::error!("native: the window's images: {e}");
        }
    }
    size.0 > 0 && size.1 > 0
}

/// `native window poorly` and `native window lose`: from now on the driver is taken to say of every picture that it could be shown better (again: no longer), or once to have lost the window.
pub fn pretends(lose: bool) {
    if let Some(w) = WINDOW.lock().as_mut() {
        if lose { w.chain.lost = true } else { w.chain.pretends ^= true }
        crate::info!("native: window: {}", if lose { "lost" } else if w.chain.pretends { "every picture could be shown better" } else { "as the driver says" });
    }
}

/// How long the window took to give an image once it had named it, into the log (`native window waits`).
pub fn waits() {
    let Some([n, all, most]) = WINDOW.lock().as_mut().map(|w| std::mem::take(&mut w.chain.gave)) else { return };
    crate::info!("native: the window gave {n} images, {:.3} ms after it named them in the mean, {:.3} at most", all as f64 / n.max(1) as f64 / 1e6, most as f64 / 1e6);
}

/// Images for up to `n` pictures between frames, as many as the window can spare right now.
pub fn take(n: usize) -> Vec<Free> {
    let mut g = WINDOW.lock();
    let Some(w) = g.as_mut() else { return vec![] };
    let mut l = vec![];
    while l.len() < n {
        match w.chain.acquire(0) {
            Ok(Next::Image(next)) => l.push(Free { next, made: w.made, number: 0 }),
            _ => break,
        }
    }
    l
}

/// How long the last frame waited for an image of the window's (µs).
pub static WAITED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `native stand MS`, a test: the next picture comes so much later, as if the driver had kept it.
pub static STAND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The engine's frame, its `number`-th: its work goes to the card, and its picture into the window. Returns the submission's number. `timed`: what notes
/// the card's times of it (`latency`).
pub fn put(picture: &Arc<Image>, entry: u32, mut l: Vec<Piece>, number: u64, timed: Option<[u32; 2]>) -> u64 {
    let stand = STAND.swap(0, Relaxed);
    if stand > 0 {
        std::thread::sleep(Duration::from_millis(stand));
    }
    let waits = Instant::now();
    // (While a place is loaded no frame waits for the window, and only as many are seen as the limit allows: `hold::due`.)
    let loads = super::hold::loading();
    let mut g = WINDOW.lock();
    let next = loop {
        if loads && !super::hold::due() {
            break None;
        }
        let Some(w) = g.as_mut() else { break None };
        if !fits(w) {
            break None;
        }
        // (While pictures wait for their moments another thread shows them: it needs the window too.)
        // (Looked at once: a picture shown between the question and a second look had "none is free yet" taken for a window that changed, and its images made anew.)
        let waits = TIMES.waiting();
        match w.chain.acquire(if waits || loads { 0 } else { 1_000_000_000 }) {
            Ok(Next::Image(n)) => break Some(Free { next: n, made: w.made, number: 0 }),
            Ok(Next::NoneFree) if loads => break None,
            Ok(Next::NoneFree) if waits => MutexGuard::unlocked(&mut g, || std::thread::sleep(Duration::from_micros(200))),
            Ok(Next::NoneFree) => {
                if w.chain.another_way() {
                    crate::warn!("native: the window never gave an image: from now on the card waits for them");
                }
                crate::window::resized("none became free");
                break None;
            }
            Ok(_) => {
                crate::window::resized("the driver gives none for it any more");
                break None;
            }
            Err(e) => {
                crate::error!("native: {e}");
                break None;
            }
        }
    };
    // (For an image of the window's: no work of the frame's, `latency::needed`.)
    WAITED.store(waits.elapsed().as_micros() as u64, Relaxed);
    let (Some(mut f), Some(w)) = (next, g.as_mut()) else {
        drop(g);
        let n = core().submit(l, &[], None);
        super::latency::handed(number, timed, false);
        return n;
    };
    if loads {
        super::hold::seen();
    }
    let mut shot = None;
    let mut window = None;
    let drawn = into(&w.chain, f.next.index, picture, entry, false, &mut shot);
    f.number = super::watching::newest_number();
    match drawn {
        // (A piece of its own, timed by itself.)
        Ok(s) => {
            let commands = match super::latency::timed() {
                Some(t) => {
                    window = Some(t.questions);
                    vec![t.before, s, t.after]
                }
                None => vec![s],
            };
            l.push(Piece { queue: gnm::gpu::Queue::Main, commands, after: None });
        }
        Err(e) => crate::error!("native: {e}"),
    }
    let n = core().submit(l, f.next.wait.as_slice(), Some(f.next.signal));
    f.next.wait.into_iter().for_each(|s| w.chain.waits(s, n));
    super::latency::handed(number, timed, false);
    super::latency::handed(number, window, false);
    f.next.id = super::latency::presenting(number, n);
    super::watching::handed(n);
    if let Some(s) = shot {
        s.save(n);
    }
    if super::between::on() || TIMES.waiting() {
        drop(g);
        TIMES.coming(Coming { free: f, submission: n, part: None, moment: super::latency::shows(number), handed: Instant::now() });
    } else {
        MutexGuard::unlocked(&mut g, || super::frame::turn(super::latency::shows(number)));
        if let Some(w) = g.as_mut() {
            show(w, f);
        }
    }
    n
}

/// A picture a part `part` of the way from the engine's last frame to its next one: its work, its picture for that moment. Returns the
/// submission's number.
pub fn more(mut f: Free, picture: &Arc<Image>, entry: u32, mut l: Vec<Submission>, part: f32, moment: Option<Instant>) -> Result<u64, String> {
    let mut g = WINDOW.lock();
    let Some(w) = g.as_mut().filter(|w| w.made == f.made) else { return core().g.submit(l, &[], None) };
    let mut shot = None;
    let s = into(&w.chain, f.next.index, picture, entry, true, &mut shot)?;
    f.number = super::watching::newest_number();
    let main = gnm::gpu::Queue::Main;
    let timed = super::latency::timed().map(|t| {
        l.insert(0, t.before);
        l.push(t.after);
        t.questions
    });
    let n = core().g.submit_pieces(vec![(main, l, None), (main, vec![s], None)], f.next.wait.as_slice(), Some(f.next.signal));
    f.next.wait.into_iter().for_each(|s| w.chain.waits(s, *n.as_ref().unwrap_or(&0)));
    super::latency::handed(0, timed, true);
    super::watching::handed(*n.as_ref().unwrap_or(&0));
    let n = n?;
    if let Some(s) = shot {
        s.save(n);
    }
    drop(g);
    TIMES.coming(Coming { free: f, submission: n, part: Some(part), moment, handed: Instant::now() });
    Ok(n)
}

/// An image goes to the display.
fn show(w: &mut Window, f: Free) {
    if w.made != f.made {
        return;
    }
    let id = f.next.id;
    super::latency::around_present(id, true);
    if super::watching::on() {
        super::watching::shown(f.number);
    }
    match w.chain.present(f.next) {
        Ok(true) => crate::overlay::shown(),
        Ok(false) => crate::window::resized("the driver takes none for it any more"),
        Err(e) => crate::error!("native: {e}"),
    }
    super::latency::around_present(id, false);
}

/// A copy of the window's image on its way to a file.
struct Shot {
    b: Buffer,
    size: (u32, u32),
    format: gnm::gpu::Format,
    file: std::path::PathBuf,
}
/// Bytes of a point of the window's image.
fn bytes_of(f: gnm::gpu::Format) -> u32 {
    if f == FLOATS { 8 } else { 4 }
}
/// Points of an HDR window's image as an ordinary display would show them, the port's white as its white, and how bright the brightest is, in nits. (The way back from `programs/hdr.comp`.)
fn ordinary(d: &[u8], f: gnm::gpu::Format, white: f32) -> (Vec<u8>, f32) {
    let pq = |v: u32| {
        let e = (v as f32 / 1023.0).powf(1.0 / 78.84375);
        10000.0 * ((e - 0.835_937_5).max(0.0) / (18.851_562 - 18.6875 * e)).powf(1.0 / 0.159_301_76)
    };
    let table: Vec<f32> = (0..1024).map(pq).collect();
    let half = |h: u16| {
        let (s, e, m) = (h >> 15, (h >> 10 & 31) as i32, (h & 1023) as f32);
        (if s != 0 { -1.0 } else { 1.0 }) * if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
    };
    let mut most = 0f32;
    let px = d
        .chunks_exact(bytes_of(f) as usize)
        .flat_map(|p| {
            let nits = if f == FLOATS {
                [0, 2, 4].map(|i| half(u16::from_le_bytes([p[i], p[i + 1]])) * 80.0)
            } else {
                let w = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                let [r, g, b] = [w, w >> 10, w >> 20].map(|v| table[(v & 1023) as usize]);
                [1.660_491 * r - 0.587_641 * g - 0.072_85 * b, -0.124_55 * r + 1.1329 * g - 0.008_349 * b, -0.018_151 * r - 0.100_579 * g + 1.118_73 * b]
            };
            most = nits.iter().fold(most, |m, n| m.max(*n));
            let [r, g, b] = nits.map(|n| ((n / white).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8);
            [r, g, b, 255]
        })
        .collect();
    (px, most)
}
impl Shot {
    fn save(self, n: u64) {
        std::thread::spawn(move || {
            if n == 0 || !core().g.wait(n) {
                return;
            }
            let (w, h) = self.size;
            // SAFETY: the card is done with the buffer, made for so many bytes a point.
            let s = unsafe { std::slice::from_raw_parts(self.b.ptr(), (w * h * bytes_of(self.format)) as usize) };
            let (px, how) = if self.format == TEN || self.format == FLOATS {
                let white = crate::picture::hdr_white();
                let (px, most) = ordinary(s, self.format, white);
                (px, format!(" (HDR, {}: its brightest point {most:.0} nits, the port's white {white:.0}; as an ordinary display would show it)", if self.format == TEN { "HDR10" } else { "linear light" }))
            } else {
                let bgra = self.format == gnm::gpu::Format::BGRA8;
                (s.chunks(4).flat_map(|p| if bgra { [p[2], p[1], p[0], 255] } else { [p[0], p[1], p[2], 255] }).collect(), String::new())
            };
            match std::fs::write(&self.file, crate::png::png(w, h, &px)) {
                Ok(()) => crate::info!("window picture written: {}{how}", self.file.display()),
                Err(e) => crate::warn!("window picture {}: {e}", self.file.display()),
            }
        });
    }
}

/// Commands that put a picture into one of the window's images; `between`: it isn't one of the engine's.
fn into(chain: &Swapchain, index: usize, picture: &Arc<Image>, entry: u32, between: bool, shot: &mut Option<Shot>) -> Result<Submission, String> {
    let to = &chain.images[index];
    let mut c = core().g.commands()?;
    let (pw, ph) = (picture.desc.width, picture.desc.height);
    // As large as it fits, in the middle, black around it; or over all of it (the player's choice).
    let r = crate::picture::place(pw, ph, chain.width, chain.height);
    let (x, y, dw, dh) = (r.0 as u32, r.1 as u32, (r.2 - r.0).max(1) as u32, (r.3 - r.1).max(1) as u32);
    c.buffers(Access::All, Access::CopyFrom);
    c.taken(to);
    c.barriers();
    if (dw, dh) != (chain.width, chain.height) {
        c.clear_color(to, 0, 1, [0.0, 0.0, 0.0, 1.0]);
        c.buffers(Access::CopyTo, Access::CopyTo);
        c.barriers();
    }
    let a = Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [pw, ph, 1] };
    let b = Region { mip: 0, layer: 0, layers: 1, offset: [x as i32, y as i32, 0], size: [dw, dh, 1] };
    // (Sharpening: the picture through the presenter's pass into an image of ours, which is shown instead.)
    let sharpened = sharpen(&mut c, picture, entry);
    let shown = sharpened.as_ref().unwrap_or(picture);
    // (What the port asks the player lies over it.)
    let asked = asked(&mut c, shown);
    let seen = asked.as_ref().unwrap_or(shown);
    let out = match chain.hdr {
        None => Out::Plain,
        Some(false) => Out::Hdr10,
        Some(true) => Out::Linear,
    };
    let through = *THROUGH.lock();
    let made = match through {
        // (Linear light isn't read back by the pass: what it makes is looked at as it is, `native window`'s numbers.)
        Some(o) if chain.hdr.is_none() && !games_hdr() => converted(&mut c, seen, false, o, 2).and_then(|i| if o == Out::Hdr10 { converted(&mut c, &i, true, Out::Plain, 3) } else { Some(i) }),
        _ => converted(&mut c, seen, games_hdr(), out, 0),
    };
    let last = made.as_ref().unwrap_or(seen);
    match scaled(&mut c, last, dw, dh) {
        Some(i) => c.blit(&i, &Region { size: [dw, dh, 1], ..a }, to, &b, false),
        None => c.blit(last, &a, to, &b, crate::config::filter() != crate::config::Filter::Sharp),
    }
    // (Test runs watch their own pictures: as they are, whatever the window's size.)
    if super::watching::on() {
        super::watching::take(&mut c, shown, between);
    }
    if crate::overlay::on() {
        overlay(&mut c, to, chain.height);
    }
    let told = Some(PREPARING.load(Relaxed)).filter(|p| *p <= 100).or_else(super::hold::progress).map(|p| (p, false));
    if let Some((p, fetched)) = told.or_else(|| crate::pcmenu::fetch::progress().map(|p| (p, true))) {
        preparing(&mut c, to, chain.height, p, fetched);
    }
    // (`native window NAME`: the window's image as shown, for tests.)
    let mut from = Access::CopyTo;
    if let Some(file) = WINDOW_SHOT.lock().take() {
        let size = (chain.width, chain.height);
        if let Ok(b) = core().g.readback_buffer((size.0 * size.1 * bytes_of(to.desc.format)) as u64) {
            c.image(to, Access::CopyTo, Access::CopyFrom);
            c.barriers();
            c.copy_from_image(to, &Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [size.0, size.1, 1] }, &b, 0, false);
            c.buffers(Access::CopyTo, Access::All);
            from = Access::CopyFrom;
            *shot = Some(Shot { b, size, format: to.desc.format, file });
        }
    }
    c.image(to, from, Access::Present);
    // (`apart`: a frame that couldn't be recorded leaves the picture before it to be shown.)
    Ok(c.finish().apart())
}

// --- Each at its moment ----------------------------------------------------------------------------------------------------------

/// A picture on its way to the window: the submission that makes it, and which part of the way from the engine's last frame to its next one
/// it belongs to (None: it is the engine's).
struct Coming {
    free: Free,
    submission: u64,
    part: Option<f32>,
    /// The moment it shows, where that is known (`moments`).
    moment: Option<Instant>,
    /// When it was handed to the card.
    handed: Instant,
}

struct Queue {
    coming: VecDeque<Coming>,
    /// One is being shown right now.
    busy: bool,
    /// When the card was done with the last of them, and the milliseconds it takes for one of the engine's frames and for one between.
    over: Option<Instant>,
    work: [f32; 2],
    /// Each at its moment: how long after it, how many go out a second, the last one's; how evenly they come.
    moments: Moments,
    rate: Rate,
    before: Option<Instant>,
    evenly: Evenly,
    /// When the last picture was shown, and the times from each to the next.
    last: Option<Instant>,
    gaps: Vec<f32>,
    /// Pictures shown at their moment, and those that were done too late for it.
    shown: [u32; 2],
}
struct Times(Mutex<Queue>, Condvar);
static TIMES: Times = Times(
    Mutex::new(Queue { coming: VecDeque::new(), busy: false, over: None, work: [0.0; 2], moments: Moments::new(), rate: Rate::new(), before: None, evenly: Evenly::new(), last: None, gaps: Vec::new(), shown: [0; 2] }),
    Condvar::new(),
);

impl Times {
    fn waiting(&self) -> bool {
        let q = self.0.lock();
        q.busy || !q.coming.is_empty()
    }
    fn coming(&self, c: Coming) {
        static THREAD: std::sync::Once = std::sync::Once::new();
        THREAD.call_once(|| {
            let _ = std::thread::Builder::new().name("showing".into()).spawn(|| {
                crate::log::set_thread_name("showing");
                #[cfg(windows)]
                crate::thread::raise_priority();
                loop {
                    TIMES.next();
                }
            });
        });
        self.0.lock().coming.push_back(c);
        self.1.notify_all();
    }
    /// The card is done with one (0 the engine's, 1 one between) handed over then: it began when it had it, and was done with the one before.
    fn over(&self, which: usize, handed: Instant) {
        let now = Instant::now();
        let mut q = self.0.lock();
        let began = q.over.replace(now).map_or(handed, |o| o.max(handed));
        let ms = (now.saturating_duration_since(began).as_secs_f32() * 1e3).min(100.0);
        q.work[which] = if q.work[which] == 0.0 { ms } else { q.work[which] * 0.95 + ms * 0.05 };
    }
    /// Shows the next one: the same time after its moment as the others (`moments`), or at once where the display's own step paces them.
    fn next(&self) {
        let (c, moment) = {
            let mut q = self.0.lock();
            q.busy = false;
            let c = loop {
                match q.coming.pop_front() {
                    Some(c) => break c,
                    None => self.1.wait(&mut q),
                }
            };
            q.busy = true;
            let step = super::frame::display().map_or(Duration::ZERO, |hz| Duration::from_secs_f64(1.0 / hz));
            let paced = sync() == Present::Wait && (q.rate.fills(step) || super::latency::tied());
            let moment = c.moment.filter(|_| !paced);
            (c, moment)
        };
        let (n, engines, handed) = (c.submission, c.part.is_none(), c.handed);
        let done = || {
            if !core().g.wait(n) && !engines {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(super::between::stopped);
            }
        };
        let mut late = false;
        if let Some(m) = moment {
            done();
            self.over(!engines as usize, handed);
            let needed = Instant::now().saturating_duration_since(m);
            let turn = {
                let mut q = self.0.lock();
                let step = q.before.map_or(Duration::ZERO, |b| m.saturating_duration_since(b));
                q.moments.turn(needed, step)
            };
            late = turn == needed;
            let t = m + turn;
            loop {
                let now = Instant::now();
                if now >= t {
                    break;
                }
                // (The system's timer is coarse: the last bit on the processor.)
                if t - now > Duration::from_micros(900) {
                    std::thread::sleep((t - now - Duration::from_micros(700)).min(Duration::from_millis(1)));
                } else {
                    std::thread::yield_now();
                }
            }
        }
        if let Some(w) = WINDOW.lock().as_mut() {
            show(w, c.free);
        }
        let shown = Instant::now();
        if moment.is_none() {
            done();
            self.over(!engines as usize, handed);
        }
        let mut q = self.0.lock();
        q.rate.picture(shown);
        q.before = c.moment;
        if let Some(m) = c.moment {
            q.evenly.picture(m, shown);
        }
        if !engines {
            q.shown[late as usize] += 1;
        }
        if let Some(l) = q.last.replace(shown) {
            if q.gaps.len() < 4096 {
                q.gaps.push((shown - l).as_secs_f32() * 1e3);
            }
        }
    }
}

/// The milliseconds the card takes for one of the engine's frames and for a picture between two (0: none yet).
pub fn work() -> (f64, f64) {
    let w = TIMES.0.lock().work;
    (w[0] as f64, w[1] as f64)
}

/// In words: how far apart the pictures came (counted anew after).
pub fn status() -> String {
    let mut q = TIMES.0.lock();
    let mut g = std::mem::take(&mut q.gaps);
    let s = std::mem::take(&mut q.shown);
    let evenly = q.evenly.told().map_or(String::new(), |(n, off, seen)| format!("; {off:.2} ms off what they show from one to the next, {seen} of {n} by more than 2.5"));
    if g.is_empty() {
        return String::new();
    }
    g.sort_by(f32::total_cmp);
    let middle = g[g.len() / 2];
    let off = g.iter().filter(|x| (*x - middle).abs() > 0.25 * middle).count();
    format!("{} pictures shown, {middle:.2} ms apart (middle), {} % of them a quarter off that, the longest {:.1}; {} at their moment, {} done later than that{evenly}{}", g.len(), 100 * off / g.len(), g[g.len() - 1], s[0], s[1], super::latency::lead())
}

// --- Over the picture --------------------------------------------------------------------------------------------------------------

/// The picture sharpened (settings.txt `sharpening`, the PC page's row) by AMD's contrast-adaptive sharpening (`programs/sharpen.comp`), into an image of ours with an entry of
/// the table; None when off or not possible.
fn sharpen(c: &mut Commands, picture: &Arc<Image>, entry: u32) -> Option<Arc<Image>> {
    static PASS: Mutex<Option<Option<Pass>>> = Mutex::new(None);
    let k = crate::picture::sharpness();
    if !(k > 0.0) || entry == u32::MAX {
        return None;
    }
    let mut p = PASS.lock();
    let p = p.get_or_insert_with(|| Pass::new("sharpening", include_bytes!("programs/sharpen.spv"))).as_mut()?;
    let (pw, ph) = (picture.desc.width, picture.desc.height);
    let (entry, to) = (p.entry(picture)?, p.room(c, pw, ph, if games_hdr() { FLOATS } else { gnm::gpu::Format::RGBA8 })?);
    c.buffers(Access::All, Access::Storage);
    c.barriers();
    c.compute(&p.pipeline, &[entry, to.1, pw, ph, k.to_bits()], pw.div_ceil(8), ph.div_ceil(8), 1);
    c.buffers(Access::Storage, Access::CopyFrom);
    c.barriers();
    Some(to.0)
}

/// The picture as large as it is shown (`programs/scale.comp`); None: it is that already, or the player has it otherwise.
fn scaled(c: &mut Commands, picture: &Arc<Image>, w: u32, h: u32) -> Option<Arc<Image>> {
    static PASS: Mutex<Option<Option<Pass>>> = Mutex::new(None);
    let (pw, ph) = (picture.desc.width, picture.desc.height);
    if (pw, ph) == (w, h) || crate::config::filter() != crate::config::Filter::Bicubic {
        return None;
    }
    let mut p = PASS.lock();
    let p = p.get_or_insert_with(|| Pass::new("scaling", include_bytes!("programs/scale.spv"))).as_mut()?;
    let (entry, to) = (p.entry(picture)?, p.room(c, w, h, match picture.desc.format { f if f == TEN || f == FLOATS => f, _ => gnm::gpu::Format::RGBA8 })?);
    c.buffers(Access::All, Access::Storage);
    c.barriers();
    c.compute(&p.pipeline, &[entry, to.1, pw, ph, w, h], w.div_ceil(8), h.div_ceil(8), 1);
    c.buffers(Access::Storage, Access::CopyFrom);
    c.barriers();
    Some(to.0)
}

/// A card over the picture for a while (`crate::ask::card`): a trophy's, or what the player should know.
struct Card {
    size: (u32, u32),
    px: Vec<u8>,
    from: Instant,
    until: Instant,
    turn: u32,
}
static CARD: Mutex<Option<Card>> = Mutex::new(None);

/// Shows a card at the top, in the middle, for so long: it comes and goes within a third of a second. (Colours times how much they cover.)
pub fn card(size: (u32, u32), px: Vec<u8>, long: Duration) {
    static TURN: AtomicU32 = AtomicU32::new(1);
    *CARD.lock() = Some(Card { size, px, from: Instant::now(), until: Instant::now() + long, turn: TURN.fetch_add(1, Relaxed) });
}

/// Pixels of the processor's, four bytes each, as an image the passes read.
struct Laid {
    image: Arc<Image>,
    _view: gnm::gpu::View,
    entry: gnm::gpu::Slots,
    turn: u32,
    /// (The last change's: it may still be read.)
    buffer: Buffer,
}

/// Its entry, with what `px` holds since `turn` changed.
fn lay(c: &mut Commands, kept: &mut Option<Laid>, (w, h): (u32, u32), turn: u32, px: &[u8]) -> Option<u32> {
    use gnm::gpu::{ImageDesc, ImageKind, ViewDesc, ViewKind, usage};
    let g = core().g;
    if kept.as_ref().is_none_or(|k| (k.image.desc.width, k.image.desc.height) != (w, h)) {
        let made = (|| -> Result<Laid, String> {
            let image = Arc::new(g.image(&ImageDesc { kind: ImageKind::D2, format: gnm::gpu::Format::RGBA8, width: w, height: h, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::SAMPLED, cube: false })?);
            let view = g.view(&image, &ViewDesc { kind: ViewKind::D2, format: gnm::gpu::Format::RGBA8, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: gnm::gpu::IDENTITY, usage: usage::SAMPLED })?;
            let entry = g.slots(1)?;
            g.put(&[(entry.first, &view, false)]);
            Ok(Laid { image, _view: view, entry, turn: !turn, buffer: g.staging_buffer(4)? })
        })();
        match made {
            Ok(l) => {
                if let Some(old) = kept.replace(l) {
                    later(old);
                }
            }
            Err(e) => {
                crate::warn!("native: nothing over the picture: {e}");
                return None;
            }
        }
    }
    let l = kept.as_mut()?;
    if l.turn != turn {
        let b = g.staging_buffer(px.len() as u64).ok()?;
        // SAFETY: mapped, new, as large as the picture.
        unsafe { std::ptr::copy_nonoverlapping(px.as_ptr(), b.ptr(), px.len()) };
        c.buffers(Access::All, Access::CopyTo);
        c.image(&l.image, Access::Nothing, Access::CopyTo);
        c.barriers();
        c.copy_to_image(&b, 0, 0, 0, &l.image, &Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [w, h, 1] }, false);
        c.buffers(Access::CopyTo, Access::Storage);
        later(std::mem::replace(&mut l.buffer, b));
        l.turn = turn;
    }
    Some(l.entry.first)
}

/// The picture with what the port asks the player over it (`crate::ask`), and its cards, in an image of ours; None: there is nothing of that, or it isn't possible.
fn asked(c: &mut Commands, picture: &Arc<Image>) -> Option<Arc<Image>> {
    static PASS: Mutex<Option<Option<Pass>>> = Mutex::new(None);
    static LAID: Mutex<[Option<Laid>; 2]> = Mutex::new([None, None]);
    let (pw, ph) = (picture.desc.width, picture.desc.height);
    let asked = crate::ask::seen(pw, ph);
    let mut card = CARD.lock();
    let now = Instant::now();
    if card.as_ref().is_some_and(|k| now >= k.until) {
        *card = None;
    }
    if asked.is_none() && card.is_none() {
        return None;
    }
    let mut p = PASS.lock();
    let p = p.get_or_insert_with(|| Pass::new("questions in the picture", include_bytes!("programs/asked.spv"))).as_mut()?;
    let (entry, to) = (p.entry(picture)?, p.room(c, pw, ph, if games_hdr() { FLOATS } else { gnm::gpu::Format::RGBA8 })?);
    let mut laid = LAID.lock();
    let [words, cards] = &mut *laid;
    let (words, part) = match &asked {
        Some((s, part)) => (lay(c, words, (pw, ph), s.turn, &s.px)?, *part),
        None => (0, 0.0),
    };
    let (at, size, card, card_part) = match &*card {
        Some(k) => {
            let goes = |t: Duration| (t.as_secs_f32() / 0.3).min(1.0);
            let x = (pw as i32 - k.size.0 as i32) / 2;
            let edge = super::hud::EDGES.load(Relaxed).min(20) as f32 / 100.0;
            ((x, (ph as f32 * (0.037 + edge)) as i32), k.size, lay(c, cards, k.size, k.turn, &k.px)?, goes(now - k.from).min(goes(k.until - now)))
        }
        None => ((0, 0), (0, 0), 0, 0.0),
    };
    c.buffers(Access::All, Access::Storage);
    c.barriers();
    let white = if games_hdr() { crate::picture::hdr_white() } else { 0.0 };
    c.compute(
        &p.pipeline,
        &[entry, words, to.1, part.to_bits(), pw, ph, white.to_bits(), card, at.0 as u32, at.1 as u32, size.0, size.1, card_part.to_bits()],
        pw.div_ceil(8),
        ph.div_ceil(8),
        1,
    );
    c.buffers(Access::Storage, Access::CopyFrom);
    c.barriers();
    Some(to.0)
}

/// Let go when frames in flight are over for certain.
fn later<T: Send + 'static>(old: T) {
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(1));
        drop(old);
    });
}

/// A program over the finished picture that writes into an image of ours.
struct Pass {
    what: &'static str,
    pipeline: gnm::gpu::Pipeline,
    /// (Entries of the card's table are held as long as they are used: given back at once, as until 2026-12-24, they became a texture's of the game's that was loaded
    /// later, and the picture was written over that.)
    out: Option<(Arc<Image>, gnm::gpu::View, gnm::gpu::Slots)>,
    /// Plain views of the pictures (the game's entries show them through its swizzle; the blit takes them as they lie),
    /// with their entries: (the image, its view, the entry).
    seen: Vec<(Arc<Image>, gnm::gpu::View, gnm::gpu::Slots)>,
}
impl Pass {
    /// (`program`: one of `programs/*.spv`, as it lies in the file.)
    fn new(what: &'static str, program: &[u8]) -> Option<Pass> {
        let g = core().g;
        let words: Vec<u32> = program.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        match g.module(&words).and_then(|m| g.compute(&m, 0)) {
            Ok(pipeline) => Some(Pass { what, pipeline, out: None, seen: Vec::new() }),
            Err(e) => {
                crate::warn!("native: no {what}: {e}");
                None
            }
        }
    }
    /// The image it writes, so large, and its entry.
    fn room(&mut self, c: &mut Commands, pw: u32, ph: u32, format: gnm::gpu::Format) -> Option<(Arc<Image>, u32)> {
        let g = core().g;
        if self.out.as_ref().is_none_or(|o| (o.0.desc.width, o.0.desc.height, o.0.desc.format) != (pw, ph, format)) {
            use gnm::gpu::{ImageDesc, ImageKind, ViewDesc, ViewKind, usage};
            let d = ImageDesc { kind: ImageKind::D2, format, width: pw, height: ph, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::STORAGE | usage::SAMPLED, cube: false };
            let made = (|| -> Result<_, String> {
                let i = Arc::new(g.image(&d)?);
                let v = g.view(&i, &ViewDesc { kind: ViewKind::D2, format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: gnm::gpu::IDENTITY, usage: usage::STORAGE })?;
                let at = g.slots(1)?;
                g.put(&[(at.first, &v, true)]);
                Ok((i, v, at))
            })();
            match made {
                // (The old image may still be read by frames in flight: kept a little.)
                Ok(o) => {
                    c.image(&o.0, Access::Nothing, Access::Storage);
                    if let Some(old) = self.out.replace(o) {
                        later(old);
                    }
                }
                Err(e) => {
                    crate::warn!("native: no {}: {e}", self.what);
                    return None;
                }
            }
        }
        self.out.as_ref().map(|o| (o.0.clone(), o.2.first))
    }
    /// The picture's own entry, without the swizzle (the two pictures the engine hands over in turn, and one more).
    fn entry(&mut self, picture: &Arc<Image>) -> Option<u32> {
        if let Some(x) = self.seen.iter().find(|x| Arc::ptr_eq(&x.0, picture)) {
            return Some(x.2.first);
        }
        use gnm::gpu::{ViewDesc, ViewKind, usage};
        let g = core().g;
        let v = g.view(picture, &ViewDesc { kind: ViewKind::D2, format: picture.desc.format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: gnm::gpu::IDENTITY, usage: usage::SAMPLED });
        let v = match v {
            Ok(v) => v,
            Err(e) => {
                crate::warn!("native: no {}: {e}", self.what);
                return None;
            }
        };
        // (A fourth picture: the oldest one goes, a second after it was last asked for at the earliest.)
        if self.seen.len() >= 3 {
            later(self.seen.remove(0));
        }
        let at = g.slots(1).ok()?;
        g.put(&[(at.first, &v, false)]);
        let n = at.first;
        self.seen.push((picture.clone(), v, at));
        Some(n)
    }
}

/// The performance overlay (`crate::overlay`), new twice a second, in the top left corner of the window's image.
fn overlay(c: &mut Commands, to: &Image, height: u32) {
    static RING: Mutex<Option<Ring>> = Mutex::new(None);
    let (lines, new) = crate::overlay::lines();
    if !write(&RING, c, to, height, &lines, new, false) {
        crate::overlay::set(sotc_config::settings::Overlay::Off);
    }
}

/// (`native preparing PERCENT`: the first start's note as it looks then, for tests; anything else: none.)
pub static PREPARING: AtomicU32 = AtomicU32::new(u32::MAX);

/// How far a first start's preparation is (`hold::progress`), at the bottom of the loading screen; or how much of NVIDIA's file for DLSS is `fetched`.
fn preparing(c: &mut Commands, to: &Image, height: u32, percent: u32, fetched: bool) {
    static RING: Mutex<Option<Ring>> = Mutex::new(None);
    static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
    let is = percent as u64 | (fetched as u64) << 32;
    let new = LAST.swap(is, Relaxed) != is;
    // (In the game's letters; in the port's own small ones until the game has its font.)
    let bgra = to.desc.format == gnm::gpu::Format::BGRA8;
    let draw = || {
        use sotc_config::words::t;
        let what = if fetched { format!("Downloading DLSS, {percent} %") } else { format!("Preparing shaders, {percent} %") };
        match crate::ask::waiting(&t(&what), percent as f32 / 100.0, "", height as f32 / 1080.0) {
            Some(([w, h], mut px)) => {
                if bgra {
                    px.chunks_exact_mut(4).for_each(|p| p.swap(0, 2));
                }
                (w, h, px)
            }
            None => crate::overlay::draw(&[format!("{} {percent:>3}%", if fetched { "DOWNLOADING DLSS" } else { "PREPARING SHADERS" })], (height / 450).max(1), order(to.desc.format)),
        }
    };
    laid(&RING, c, to, height, 4 << 20, draw, new, true);
}

/// Where red, green, blue and what covers go in a point of four bytes.
fn order(f: gnm::gpu::Format) -> [usize; 4] {
    if f == gnm::gpu::Format::BGRA8 { [2, 1, 0, 3] } else { [0, 1, 2, 3] }
}

/// Buffers a few lines of text are drawn into in turn (frames still being drawn read the others).
struct Ring {
    bufs: Vec<Buffer>,
    k: usize,
    size: (u32, u32),
}

/// Pixels of four bytes, all shades of grey, as an HDR window's image takes them: as bright as the port's white is there.
fn in_format(px: Vec<u8>, f: gnm::gpu::Format) -> Vec<u8> {
    if f != TEN && f != FLOATS {
        return px;
    }
    let white = crate::picture::hdr_white();
    let half = |x: f32| -> u16 {
        // (Between 2^-14 and 65504: all there is here, and 0.)
        let b = x.to_bits();
        if x < 6.2e-5 { 0 } else { (((b >> 23) as i32 - 112) << 10) as u16 | (b >> 13 & 0x3FF) as u16 }
    };
    let table: Vec<u32> = (0..256)
        .map(|v| {
            let nits = (v as f32 / 255.0).powf(2.2) * white;
            if f == FLOATS {
                return half(nits / 80.0) as u32;
            }
            let l = (nits / 10000.0).powf(0.159_301_76);
            (((0.835_937_5 + 18.851_562 * l) / (1.0 + 18.6875 * l)).powf(78.84375) * 1023.0).round() as u32
        })
        .collect();
    px.chunks_exact(4)
        .flat_map(|p| {
            let [r, g, b] = [p[0], p[1], p[2]].map(|v| table[v as usize]);
            if f == TEN { (r | g << 10 | b << 20 | 3 << 30).to_le_bytes().to_vec() } else { [r, g, b, 0x3C00].iter().flat_map(|v| (*v as u16).to_le_bytes()).collect() }
        })
        .collect()
}

/// Lines of text over the window's image: in its top left corner, or `low`, in the middle near its bottom. False: no memory for it.
fn write(ring: &Mutex<Option<Ring>>, c: &mut Commands, to: &Image, height: u32, lines: &[String], new: bool, low: bool) -> bool {
    lines.is_empty() || laid(ring, c, to, height, 1 << 20, || crate::overlay::draw(lines, (height / 450).max(1), order(to.desc.format)), new, low)
}

/// The same for whatever `draw` makes (its width, height, points of four bytes) when there is something `new`, `most` bytes of it.
fn laid(ring: &Mutex<Option<Ring>>, c: &mut Commands, to: &Image, height: u32, most: u64, draw: impl FnOnce() -> (u32, u32, Vec<u8>), new: bool, low: bool) -> bool {
    let mut g = ring.lock();
    if g.is_none() {
        let bufs: Result<Vec<Buffer>, String> = (0..4).map(|_| core().g.upload_buffer(most)).collect();
        match bufs {
            Ok(bufs) => *g = Some(Ring { bufs, k: 0, size: (0, 0) }),
            Err(e) => {
                crate::warn!("native: text over the picture: {e}");
                return false;
            }
        }
    }
    let r = g.as_mut().unwrap();
    if new || r.size.0 == 0 {
        let (w, h, px) = draw();
        let px = in_format(px, to.desc.format);
        if px.len() as u64 > most || w > to.desc.width || h > to.desc.height {
            return true;
        }
        r.k = (r.k + 1) % r.bufs.len();
        // SAFETY: the buffer is mapped and `most` bytes long; frames that read it were handed over three renewals ago.
        unsafe { std::ptr::copy_nonoverlapping(px.as_ptr(), r.bufs[r.k].ptr(), px.len()) };
        r.size = (w, h);
    }
    let m = (height / 90).max(4) as i32;
    let at = if low { [((to.desc.width - r.size.0) / 2) as i32, (to.desc.height - r.size.1) as i32 - 4 * m, 0] } else { [m, m, 0] };
    c.image(to, Access::CopyTo, Access::CopyTo);
    c.barriers();
    let region = Region { mip: 0, layer: 0, layers: 1, offset: at, size: [r.size.0, r.size.1, 1] };
    c.copy_to_image(&r.bufs[r.k], 0, r.size.0, r.size.1, to, &region, false);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What goes out as HDR comes back as the same shades (`in_format` is how the port's own words go out), and is as bright as the port's white.
    #[test]
    fn better_pictures_wait_for_a_calm_moment() {
        use super::Calm;
        use std::time::{Duration, Instant};
        // As the game starts: twice at most, however often the driver says so.
        let mut c = Calm::new();
        assert!(!c.may(false, false, false));
        assert_eq!((0..100).filter(|_| c.may(true, false, false)).count(), 2);
        // In play never, though it says so of every picture; once as a menu opens, not again while it is open; once more with the next, or as the game comes in front again.
        c.since = Instant::now() - Duration::from_secs(60);
        assert_eq!((0..100).filter(|_| c.may(true, false, false)).count(), 0);
        assert_eq!((0..100).filter(|_| c.may(true, true, false)).count(), 1);
        assert_eq!((0..100).filter(|_| c.may(true, false, false)).count(), 0);
        assert_eq!((0..100).filter(|_| c.may(true, false, true)).count(), 1);
        // Said in the middle of a menu: then.
        assert!(!c.may(false, false, false) && !c.may(false, true, false) && c.may(true, true, false) && !c.may(true, true, false));
    }

    #[test]
    fn hdr_and_back() {
        let shades: Vec<u8> = (0..=255u8).flat_map(|v| [v, v, v, 255]).collect();
        // (Not this PC's own white, which may be anything.)
        crate::picture::set_hdr(None, Some(200));
        for f in [TEN, FLOATS] {
            let (px, most) = ordinary(&in_format(shades.clone(), f), f, crate::picture::hdr_white());
            let off = px.iter().zip(&shades).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
            assert!(off <= 2, "{f:?}: {off} shades off");
            assert!((most / crate::picture::hdr_white() - 1.0).abs() < 0.02, "{most} nits");
        }
    }
}
