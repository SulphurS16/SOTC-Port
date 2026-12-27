//! A test run's watch over its own pictures (the owner, 2026-12-23): every picture that reaches the window, the engine's and those between, is put
//! against those around it on the card (`watch`), and what flashes, flickers, changes its shade, stays behind, comes twice or pops is kept with
//! the place, the moment and the settings. Of all other pictures nothing is left.
//!
//! `SOTC_PICTURE_WATCH=1` (the harness sets it, tools/run/game.py), or `native pictures 1|0`; off otherwise: a player's game has none of it. It
//! takes about 1 ms of an RTX 4090 a picture at 2560x1440 and some 300 MB of its memory: off while speed is measured (`meas.py`).
//!
//! Into the run's folder under `watch`: `found.txt`, a line for each event and for each stretch of the same settings, and for the `MOST` strongest a
//! picture: before, itself and after, whole with the place framed, and close up. `tools/run/watch.py` says what a run found.
//!
//! (After another port, `render/watching.rs`, c02d557d; docs/PROVENANCE.md.)

use super::core;
use super::view::Rows;
use gnm::gpu::{Commands, Format, Image};
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc;
use watch::judge::{Event, Found, Judge, Kind, Seen};

static ON: AtomicBool = AtomicBool::new(false);

pub fn on() -> bool {
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        if std::env::var("SOTC_PICTURE_WATCH").is_ok_and(|v| v.trim() == "1") {
            ON.store(true, Relaxed);
        }
    });
    ON.load(Relaxed)
}
pub fn set(yes: bool) {
    on();
    ON.store(yes, Relaxed);
    crate::info!("native: watch: {}", if yes { "on" } else { "off" });
}

/// Events whose pictures are kept, the strongest.
const MOST: usize = 24;

/// Pictures of an event that are wanted: the one it was found in, and those it was put between.
struct Want {
    found: Found,
    file: PathBuf,
}
/// What is known of a picture: whether it lies between two of the engine's, when it was made (ms since the start), the step the game took for it
/// (ms) and where its camera stood.
#[derive(Clone, Copy)]
struct Made {
    number: u64,
    between: bool,
    /// When it was made, and when it went to the display.
    ms: f64,
    shown: f64,
    step: f32,
    seen: Newest,
    blur: f32,
}

/// What stays with the window.
struct Eye {
    watch: watch::Watch,
    last: u64,
    /// The card's words and pictures for files recorded with the picture being made now.
    looks: Vec<watch::Look>,
    copies: Vec<(Want, Vec<watch::Copy>)>,
    wants: Vec<Want>,
    made: VecDeque<Made>,
}
static EYE: Mutex<Option<Eye>> = Mutex::new(None);

/// What the render job knows of its newest frame (`between::look`): where the camera stands, the scene's time and its steps (s): the
/// game's, and the renderer's own.
#[derive(Clone, Copy, Default)]
pub struct Newest {
    pub camera: Rows,
    pub time: f64,
    pub steps: [f32; 2],
}
static NEWEST: Mutex<Newest> = Mutex::new(Newest { camera: [[0.0; 4]; 3], time: 0.0, steps: [0.0; 2] });
pub fn newest(s: Newest) {
    *NEWEST.lock() = s;
}
/// The number of the newest picture watched.
pub fn number() -> u64 {
    LAST.load(std::sync::atomic::Ordering::Relaxed)
}
static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The scene's time of the newest frame begun (0 while no pictures are watched).
pub fn time() -> f64 {
    NEWEST.lock().time
}
/// How much detail each picture has (255ths a point): its upper two thirds, its lowest one.
static DETAIL: Mutex<Vec<(u64, f32, f32)>> = Mutex::new(Vec::new());

enum Job {
    /// Pictures of another size from now on.
    Anew((u32, u32), (u32, u32)),
    /// To be read once this submission is done.
    Look(watch::Look, bool, u64),
    Files(Want, Vec<watch::Copy>, u64),
    End(mpsc::Sender<()>),
}
static TO: Mutex<Option<mpsc::Sender<Job>>> = Mutex::new(None);
/// Pictures taken, looked at, not to be watched; events, pictures of them written.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn send(j: Job) {
    let mut g = TO.lock();
    let to = g.get_or_insert_with(|| {
        let (to, from) = mpsc::channel();
        let _ = std::thread::Builder::new().name("picture watch".into()).spawn(move || judging(from));
        to
    });
    let _ = to.send(j);
}

/// The finished picture `image` (readable for copies now), `between` two of the engine's or not: into the watch's work, behind the drawing. Its
/// submission is told next (`handed`).
pub fn take(c: &mut Commands, image: &Image, between: bool) {
    let mut g = EYE.lock();
    let (size, format) = ((image.desc.width, image.desc.height), image.desc.format);
    let unwatched = |why: String| {
        if COUNTS[2].fetch_add(1, Relaxed).is_power_of_two() {
            crate::warn!("native: watch: pictures of {}x{} go unwatched: {why}", size.0, size.1);
        }
    };
    if g.as_ref().is_none_or(|e| !e.watch.fits(size, format, false)) {
        // (The old one's images may still be used by work under way.)
        if let Some(old) = g.take() {
            let n = core().g.next_submission();
            std::thread::spawn(move || {
                core().g.wait(n.saturating_sub(1));
                std::thread::sleep(std::time::Duration::from_secs(1));
                drop(old);
            });
        }
        match watch::Watch::new(c.gpu(), size, format, false) {
            Ok(w) => {
                crate::info!("native: watch: pictures of {}x{}, {} MiB of the card's memory", size.0, size.1, w.bytes() >> 20);
                send(Job::Anew(size, w.grid()));
                *g = Some(Eye { watch: w, last: 0, looks: Vec::new(), copies: Vec::new(), wants: Vec::new(), made: VecDeque::new() });
            }
            Err(e) => return unwatched(e),
        }
    }
    let e = g.as_mut().unwrap();
    e.last += 1;
    let number = e.last;
    // (Those wanted first: this picture takes the place of the oldest.)
    for w in std::mem::take(&mut e.wants) {
        let (m, s) = (w.found.number, w.found.span);
        let l: Vec<_> = [m.saturating_sub(s), m, m + s].iter().filter_map(|&n| e.watch.keep(c, n).ok().flatten()).collect();
        if l.len() == 3 {
            e.copies.push((w, l));
        }
    }
    LAST.store(number, std::sync::atomic::Ordering::Relaxed);
    let seen = match BETWEEN.lock().take().filter(|_| between) {
        Some((camera, time)) => Newest { camera, time, ..*NEWEST.lock() },
        None => *NEWEST.lock(),
    };
    e.made.push_back(Made { number, between, ms: crate::log::elapsed_ms(), shown: 0.0, step: crate::bytime::last_step() * 1e3, seen, blur: super::camera::share() });
    if e.made.len() > 1 << 16 {
        e.made.pop_front();
    }
    // (What moves by itself, by the engine's own picture of it, where the frame has made one.)
    static MOTION: Mutex<Option<std::sync::Arc<gnm::textures::Texture>>> = Mutex::new(None);
    let mut motion = MOTION.lock();
    if motion.as_ref().is_none_or(|t| core().textures.whose(t.slots.first) != std::sync::Arc::as_ptr(&t.image) as u64) {
        *motion = None;
        core().textures.each(|_, t| {
            if t.name == "kRTT_Motion" && motion.is_none() {
                *motion = Some(t.clone());
            }
        });
    }
    if motion.is_some() {
        c.buffers(gnm::gpu::Access::Work, gnm::gpu::Access::Compute);
        c.barriers();
    }
    match e.watch.take(c, image, number, motion.as_ref().map(|t| t.slots.first)) {
        Ok(l) => {
            COUNTS[0].fetch_add(1, Relaxed);
            e.looks.extend(l);
        }
        Err(e) => unwatched(e),
    }
}

impl Eye {
    /// What is known of a picture.
    fn made(&self, number: u64) -> Option<&Made> {
        let first = self.made.front()?.number;
        self.made.get(number.checked_sub(first)? as usize).filter(|m| m.number == number)
    }
}

/// The camera of the picture between two frames that is made next, and its moment by the scene's clock.
pub static BETWEEN: Mutex<Option<(super::view::Rows, f64)>> = Mutex::new(None);

/// The picture last taken: its number, to say when it was shown.
pub fn newest_number() -> u64 {
    LAST.load(Relaxed)
}
/// A picture goes to the display now.
pub fn shown(number: u64) {
    let now = crate::log::elapsed_ms();
    if let Some(e) = EYE.lock().as_mut() {
        if let Some(first) = e.made.front().map(|m| m.number) {
            if let Some(m) = number.checked_sub(first).and_then(|i| e.made.get_mut(i as usize)) {
                m.shown = now;
            }
        }
    }
}

/// The moment, the step and the camera of every picture watched so far, into `watch/cameras.txt` (`native pictures cameras`; `tools/run/even.py` reads
/// it): number, whether it lies between, ms since the start, the game's step in ms, where the camera stands, where it looks, the scene's
/// time in s, its two steps in ms, the share of its blur it got (`camera::seen`), how much detail its upper two thirds and its lowest third have, and when it went to the display.
pub fn cameras() {
    let g = EYE.lock();
    let (Some(e), Some(d)) = (g.as_ref(), crate::run_dir().map(|d| d.join("watch"))) else { return };
    let mut out = String::new();
    let detail: HashMap<u64, (f32, f32)> = DETAIL.lock().iter().map(|d| (d.0, (d.1, d.2))).collect();
    for m in &e.made {
        let (c, s) = (m.seen.camera, m.seen.steps);
        out += &format!("{} {} {:.3} {:.4} {:.5} {:.5} {:.5} {:.7} {:.7} {:.7} {:.6} {:.4} {:.4} {:.4} {:.3} {:.3} {:.3}\n", m.number, m.between as u8, m.ms, m.step, c[0][3], c[1][3], c[2][3], c[0][2], c[1][2], c[2][2], m.seen.time, s[0] * 1e3, s[1] * 1e3, m.blur, detail.get(&m.number).map_or(0.0, |d| d.0), detail.get(&m.number).map_or(0.0, |d| d.1), m.shown);
    }
    let _ = std::fs::create_dir_all(&d);
    match std::fs::write(d.join("cameras.txt"), out) {
        Ok(()) => crate::info!("native: watch: {} pictures' cameras written", e.made.len()),
        Err(e) => crate::warn!("native: watch: cameras.txt: {e}"),
    }
}

/// What `take` recorded went to the card with submission `n` (0: it didn't).
pub fn handed(n: u64) {
    let mut g = EYE.lock();
    let Some(e) = g.as_mut() else { return };
    for l in std::mem::take(&mut e.looks) {
        let between = e.made(l.number).is_some_and(|m| m.between);
        if n != 0 {
            send(Job::Look(l, between, n));
        }
    }
    for (w, l) in std::mem::take(&mut e.copies) {
        if n != 0 {
            send(Job::Files(w, l, n));
        }
    }
}

/// A picture `to` points wide: the mean of what each covers.
fn narrower(px: &[u8], w: u32, h: u32, to: u32) -> (Vec<u8>, u32, u32) {
    let th = ((h as u64 * to as u64 + w as u64 / 2) / w as u64).max(1) as u32;
    let mut out = Vec::with_capacity((to * th * 4) as usize);
    for y in 0..th as u64 {
        let (y0, y1) = ((y * h as u64 / th as u64) as usize, (((y + 1) * h as u64).div_ceil(th as u64) as usize).min(h as usize));
        for x in 0..to as u64 {
            let (x0, x1) = ((x * w as u64 / to as u64) as usize, (((x + 1) * w as u64).div_ceil(to as u64) as usize).min(w as usize));
            let mut sum = [0u32; 3];
            for r in y0..y1 {
                for p in px[(r * w as usize + x0) * 4..(r * w as usize + x1) * 4].chunks_exact(4) {
                    (0..3).for_each(|k| sum[k] += p[k] as u32);
                }
            }
            let n = ((y1 - y0) * (x1 - x0)).max(1) as u32;
            out.extend([(sum[0] / n) as u8, (sum[1] / n) as u8, (sum[2] / n) as u8, 255]);
        }
    }
    (out, to, th)
}

/// Before, itself, after: whole, 640 wide, with what was found framed; below, the place close up.
fn sheet(f: &Found, l: &[watch::Copy]) -> Option<(Vec<u8>, u32, u32)> {
    const W: u32 = 640;
    let (w, h) = l.first()?.size;
    let low = (h * W / w).max(1);
    // The part close up: as the picture is, or all that was found and some around it, in 16:9.
    let (cx, cy) = ((f.at[0] + f.at[2]) / 2, (f.at[1] + f.at[3]) / 2);
    let wide = W.max((f.at[2] - f.at[0]) * 5 / 4).max((f.at[3] - f.at[1]) * 5 / 4 * 16 / 9).min(w).min(h * 16 / 9);
    let high = (wide * 9 / 16).min(h);
    let (x, y) = (cx.saturating_sub(wide / 2).min(w - wide), cy.saturating_sub(high / 2).min(h - high));
    let near = W * 9 / 16;
    let (tw, th) = (3 * W, low + near);
    let mut out = vec![255u8; (tw * th * 4) as usize];
    for (k, c) in l.iter().enumerate() {
        // (Where each channel's upper eight bits begin: ten bits a channel, or eight.)
        let at = match c.format {
            Format(23) | Format(24) => [2, 12, 22],
            Format::BGRA8 => [16, 8, 0],
            Format::RGBA8 => [0, 8, 16],
            _ => return None,
        };
        // SAFETY: mapped, as large, the card done with it.
        let raw = unsafe { std::slice::from_raw_parts(c.buffer.ptr() as *const u32, (w * h) as usize) };
        let px: Vec<u8> = raw.iter().flat_map(|p| [(p >> at[0]) as u8, (p >> at[1]) as u8, (p >> at[2]) as u8, 255]).collect();
        let (whole, ww, wh) = narrower(&px, w, h, W);
        let cut: Vec<u8> = (y..y + high).flat_map(|r| px[((r * w + x) * 4) as usize..((r * w + x + wide) * 4) as usize].iter().copied()).collect();
        let (close, nw, nh) = if wide > W { narrower(&cut, wide, high, W) } else { (cut, wide, high) };
        let mut lay = |from: &[u8], fw: u32, fh: u32, top: u32, room: u32| {
            for r in 0..fh.min(room) {
                let to = (((top + r) * tw + k as u32 * W) * 4) as usize;
                out[to..to + (fw.min(W) * 4) as usize].copy_from_slice(&from[(r * fw * 4) as usize..((r * fw + fw.min(W)) * 4) as usize]);
            }
        };
        lay(&whole, ww, wh, 0, low);
        lay(&close, nw, nh, low, near);
        // The frame.
        let s = |v: u32, of: u32, to: u32| (v * to / of).min(to - 1);
        let (x0, y0, x1, y1) = (s(f.at[0], w, W), s(f.at[1], h, low), s(f.at[2], w, W), s(f.at[3], h, low));
        let mut dot = |x: u32, y: u32| {
            let i = ((y * tw + k as u32 * W + x) * 4) as usize;
            out[i..i + 4].copy_from_slice(&[255, 40, 40, 255]);
        };
        (x0..=x1).for_each(|x| (dot(x, y0), dot(x, y1)).1);
        (y0..=y1).for_each(|y| (dot(x0, y), dot(x1, y)).1);
    }
    Some((out, tw, th))
}

/// What makes the pictures now: what draws the world and at which size, the window, the pictures between.
fn settings() -> String {
    let size = EYE.lock().as_ref().map_or((0, 0), |e| e.watch.size());
    format!("{}, shown at {}x{}, {} between", super::taa::made_by(), size.0, size.1, super::between::share() - 1)
}

/// How much more than its least an event's strength is. (`SOTC_WATCH_FIRST=flash`: pictures of that kind are kept before all others.)
fn worth(f: &Found) -> f32 {
    static FIRST: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let first = FIRST.get_or_init(|| std::env::var("SOTC_WATCH_FIRST").ok()).as_deref() == Some(f.kind.name());
    f.by * if first { 1e6 } else { 1.0 } / match f.kind {
        Kind::Flash => 30.0,
        Kind::Shade => 60.0,
        Kind::Behind => 6.0,
        Kind::Uneven => 20.0,
        Kind::Back | Kind::Twice => 2.0,
        Kind::Pop => watch::judge::POP,
        // (Five cells of 920 that show a fifth of the picture before.)
        Kind::Double => 10.0,
        Kind::Flicker => 2.0,
        Kind::Unlike => 3.0,
    }
}
fn line(e: &Event, told: &str) -> String {
    let f = &e.worst;
    let how = if f.kind == Kind::Unlike {
        format!(", always {:.1} shades {} in pictures in between", f.often.abs(), if f.often > 0.0 { "brighter" } else { "darker" })
    } else if f.kind == Kind::Flicker {
        format!(", restless in {:.0} % of them", 100.0 * f.often)
    } else if f.span > 1 {
        ", against those four before and after".into()
    } else {
        String::new()
    };
    format!(
        "#{} {} of {:.0} ({:.1} times what counts) in {} of the pictures {} to {}, the worst {}, at {} {} to {} {}{how}; {told}",
        e.id, f.kind.name(), f.by, worth(f), e.times, e.first, e.last, f.number, e.at[0], e.at[1], e.at[2], e.at[3]
    )
}
/// When a picture was made and where, how long the steps to it and to the next were, and which of the three lie between two frames.
fn made(number: u64) -> String {
    let g = EYE.lock();
    let Some(e) = g.as_ref() else { return String::new() };
    let of = |n: u64| e.made(n);
    let Some(m) = of(number) else { return format!("picture {number}") };
    let step = |n: u64| of(n).map_or("?".into(), |m| format!("{:.1}{}", m.step, if m.between { " (between)" } else { "" }));
    let c = m.seen.camera;
    let place = format!(", camera at {:.1} {:.1} {:.1} looking {:.2} {:.2} {:.2}", c[0][3], c[1][3], c[2][3], c[0][2], c[1][2], c[2][2]);
    format!("{:.2} s{place}; steps of {} ms, before {}, after {}", m.ms / 1e3, step(number), step(number - 1), step(number + 1))
}
/// What a stretch of pictures under the same settings was like.
fn stretch(s: &Seen, set: &str) -> String {
    let (still, moving) = (s.still.max(1) as f64, s.moving.max(1) as f64);
    let between = if s.between > 0 { format!("; {} between while moving, on average {:.3} of the way", s.between, s.on_the_way / s.between as f64) } else { String::new() };
    // (How many of the parts that move show the picture before as well: of the engine's pictures, of those between.)
    let part = |k: usize| 100.0 * s.double[k] as f64 / s.parts[k].max(1) as f64;
    let double = if s.parts[0] + s.parts[1] > 0 { format!("; double {:.2} % of the {} parts that move in the engine's pictures, {:.2} % of {} in those between", part(1), s.parts[1], part(0), s.parts[0]) } else { String::new() };
    format!("{} pictures: {} standing (detail {:.2}, {:.3} from one to the next), {} moving (detail {:.2}){between}{double}; {set}", s.pictures, s.still, s.detail[0] / still, s.restless / still, s.moving, s.detail[1] / moving)
}

/// How much stronger something has to be to count while the camera goes so far between the picture before and the one after: things right before it fly past.
/// (From another port, whose limits are far lower: they would say nothing about a gallop, where the owner saw the grass disappear. A gallop at 60
/// pictures a second is 0.4 m, a quick turn of the mouse some degrees.)
fn ease(a: &Rows, b: &Rows) -> f32 {
    let metres = (0..3).map(|r| (a[r][3] - b[r][3]).powi(2)).sum::<f32>().sqrt();
    let degrees = (0..3).map(|r| a[r][2] * b[r][2]).sum::<f32>().clamp(-1.0, 1.0).acos().to_degrees();
    1.0 + ((metres - 0.5).max(0.0) / 0.5).powi(2) + ((degrees - 3.0).max(0.0) / 3.0).powi(2)
}

/// The thread that reads the card's words.
fn judging(from: mpsc::Receiver<Job>) {
    crate::log::set_thread_name("picture watch");
    crate::cores::away();
    let dir = crate::run_dir().map(|d| d.join("watch"));
    let mut file: Option<std::fs::File> = None;
    let mut say = |text: &str| {
        if let (None, Some(d)) = (&file, &dir) {
            let _ = std::fs::create_dir_all(d);
            file = std::fs::OpenOptions::new().create(true).append(true).open(d.join("found.txt")).ok();
        }
        if let Some(f) = &mut file {
            let _ = writeln!(f, "{text}");
        }
    };
    let mut judge: Option<Judge> = None;
    let mut told: HashMap<u32, String> = HashMap::new();
    // The files kept, by their events: how much each is worth.
    let mut kept: Vec<(u32, f32, PathBuf)> = Vec::new();
    // (Events are counted through the whole run, a window's change included.)
    let mut before = 0;
    let (mut set, mut looked) = (String::new(), 0u64);
    let end = |j: &mut Judge, number: u64, told: &mut HashMap<u32, String>, before: u32, say: &mut dyn FnMut(&str)| {
        for mut e in j.over(number) {
            let t = told.remove(&e.id).unwrap_or_default();
            e.id += before;
            say(&line(&e, &t));
        }
    };
    while let Ok(job) = from.recv() {
        match job {
            Job::Anew(_, grid) if grid.0 == 0 => {}
            Job::Anew(size, grid) => {
                if let Some(j) = &mut judge {
                    end(j, u64::MAX, &mut told, before, &mut say);
                    if j.seen.pictures > 0 {
                        say(&stretch(&j.seen, &set));
                    }
                    before += j.ids();
                }
                let mut j = Judge::new(size, grid);
                // (`SOTC_PICTURE_POP=15`: a closer look for what appears or vanishes; 45 by itself.)
                if let Some(x) = std::env::var("SOTC_PICTURE_POP").ok().and_then(|v| v.trim().parse().ok()) {
                    j.pop = x;
                }
                judge = Some(j);
                set = settings();
            }
            Job::Look(l, between, n) => {
                let Some(j) = &mut judge else { continue };
                if !core().g.wait(n) {
                    continue;
                }
                let (number, span) = (l.number, l.span);
                let cells = l.cells();
                if span == 1 {
                    // (What is said of detail is of the picture after it.)
                    let low = (l.grid.1 * 2 / 3 * l.grid.0) as usize;
                    let mean = |c: &[watch::judge::Cell]| c.iter().map(|c| c.detail as f32).sum::<f32>() / (c.len().max(1) * (watch::CELL * watch::CELL) as usize) as f32;
                    let mut d = DETAIL.lock();
                    if d.len() < 1 << 18 {
                        d.push((number + 1, mean(&cells[..low]), mean(&cells[low..])));
                    }
                }
                // (How far the camera goes from the picture before to the one after.)
                let ease = {
                    let g = EYE.lock();
                    let of = |n: u64| g.as_ref().and_then(|e| e.made(n)).map(|m| m.seen.camera);
                    match (of(number - span), of(number + span)) {
                        (Some(a), Some(b)) => ease(&a, &b),
                        _ => 1.0,
                    }
                };
                let found = j.look_at(number, span, &cells, between, ease);
                if let Some(e) = EYE.lock().as_mut() {
                    e.watch.read(l);
                }
                COUNTS[1].fetch_add(1, Relaxed);
                looked += 1;
                if looked % 64 == 0 {
                    let now = settings();
                    if now != set {
                        if j.seen.pictures > 0 {
                            say(&stretch(&j.seen, &set));
                        }
                        j.seen = Seen::default();
                        set = now;
                    }
                }
                for f in found {
                    let (e, keep) = j.put(f);
                    if e.times == 1 && !told.contains_key(&e.id) {
                        COUNTS[3].fetch_add(1, Relaxed);
                        told.insert(e.id, format!("{}; {}", made(f.number), set));
                        if COUNTS[3].load(Relaxed) <= 200 {
                            crate::info!("native: watch: #{} {} of {:.0} in picture {} at {:?}", before + e.id, f.kind.name(), f.by, f.number, f.at);
                            if f.kind.name() == "flash" {
                                super::look::found(f.number, f.by);
                            }
                        }
                    }
                    if !keep {
                        continue;
                    }
                    if e.times > 1 && let Some(t) = told.get_mut(&e.id) {
                        *t += &format!("; worse at {}", made(f.number));
                    }
                    let (id, w) = (before + e.id, worth(&f));
                    let Some(d) = &dir else { continue };
                    // (The first of an event, and in another file its worst: what it looks like as a rule may be another thing.)
                    let file = d.join(format!("{id:03}-{}{}.png", f.kind.name(), if e.times > 1 { "-worst" } else { "" }));
                    if let Some(k) = kept.iter_mut().find(|k| k.0 == id && k.2 == file) {
                        k.1 = w;
                    } else if kept.len() < MOST {
                        kept.push((id, w, file.clone()));
                    } else {
                        let i = (0..kept.len()).min_by(|&a, &b| kept[a].1.total_cmp(&kept[b].1)).unwrap();
                        if kept[i].1 >= w {
                            continue;
                        }
                        let _ = std::fs::remove_file(&kept[i].2);
                        kept[i] = (id, w, file.clone());
                    }
                    let _ = std::fs::create_dir_all(d);
                    if let Some(e) = EYE.lock().as_mut() {
                        e.wants.push(Want { found: f, file });
                    }
                }
                end(j, number, &mut told, before, &mut say);
            }
            Job::Files(w, l, n) => {
                if !core().g.wait(n) || !kept.iter().any(|k| k.2 == w.file) {
                    continue;
                }
                match sheet(&w.found, &l) {
                    Some((px, pw, ph)) => {
                        // (Off this thread: a picture takes some 50 ms to pack.)
                        std::thread::spawn(move || {
                            if let Err(e) = std::fs::write(&w.file, crate::png::png(pw, ph, &px)) {
                                crate::warn!("native: watch: {}: {e}", w.file.display());
                            }
                            COUNTS[4].fetch_add(1, Relaxed);
                        });
                    }
                    None => crate::warn!("native: watch: no picture of what was found in picture {}", w.found.number),
                }
            }
            Job::End(done) => {
                if let Some(j) = &mut judge {
                    end(j, u64::MAX, &mut told, before, &mut say);
                    if j.seen.pictures > 0 {
                        say(&stretch(&j.seen, &set));
                    }
                    j.seen = Seen::default();
                }
                // (Weaker than what came later, and written after it was let go.)
                if let Some(d) = &dir {
                    for f in std::fs::read_dir(d).into_iter().flatten().flatten().map(|f| f.path()) {
                        if f.extension().is_some_and(|e| e == "png") && !kept.iter().any(|k| k.2 == f) {
                            let _ = std::fs::remove_file(f);
                        }
                    }
                }
                let _ = done.send(());
            }
        }
    }
}

/// The run ends: what is still open is written.
pub fn finish() {
    if TO.lock().is_some() {
        let (done, wait) = mpsc::channel();
        send(Job::End(done));
        let _ = wait.recv_timeout(std::time::Duration::from_secs(5));
        let n = |k: usize| COUNTS[k].load(Relaxed);
        crate::info!("native: watch: {} pictures watched, {} unwatched, {} looks read; {} found, {} times pictures of them kept", n(0), n(2), n(1), n(3), n(4));
    }
}
