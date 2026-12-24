//! The window: pictures put into its images and shown, the engine's frames as they come, those between them (`between`) at their moments.

use super::core;
use gnm::gpu::{Access, Buffer, Commands, Image, Next, Present, Presented, Region, Submission, Surface, Swapchain};
use gnm::tape::Piece;
use parking_lot::{Condvar, Mutex, MutexGuard};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

struct Window {
    chain: Swapchain,
    /// Goes up whenever its images are made anew: an image taken before is gone then.
    made: u32,
}
static WINDOW: Mutex<Option<Window>> = Mutex::new(None);
/// A picture of the window's image asked for (`native window`).
pub(super) static WINDOW_SHOT: Mutex<Option<std::path::PathBuf>> = Mutex::new(None);

/// Shows frames in a window from now on.
pub fn show_in(surface: Surface, size: (u32, u32)) -> Result<(), String> {
    let chain = core().g.swapchain(surface, size, sync(), false, super::between::images())?;
    super::latency::window(chain.latency());
    *WINDOW.lock() = Some(Window { chain, made: 0 });
    Ok(())
}
/// How pictures wait for the display, by the player's choice as it stands (`RESIZED` after a change).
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
}

/// The window's images made anew if it changed; false: there is nothing to show on now.
fn fits(w: &mut Window) -> bool {
    use crate::gpu::vk::window::{CLIENT_H, CLIENT_W, RESIZED};
    let size = (CLIENT_W.load(Relaxed), CLIENT_H.load(Relaxed));
    let changed = RESIZED.swap(false, SeqCst) || size != (w.chain.width, w.chain.height);
    if changed && size.0 > 0 && size.1 > 0 {
        w.made += 1;
        if let Err(e) = w.chain.resize(size, sync(), false, super::between::images()) {
            crate::error!("native: the window's images: {e}");
        }
    }
    size.0 > 0 && size.1 > 0
}

/// Images for up to `n` pictures between frames, as many as the window can spare right now.
pub fn take(n: usize) -> Vec<Free> {
    let mut g = WINDOW.lock();
    let Some(w) = g.as_mut() else { return vec![] };
    let mut l = vec![];
    while l.len() < n {
        match w.chain.acquire(0) {
            Ok(Next::Image(next)) => l.push(Free { next, made: w.made }),
            _ => break,
        }
    }
    l
}

/// The engine's frame, its `number`-th: its work goes to the card, and its picture into the window. Returns the submission's number. `timed`: what notes
/// the card's times of it (`latency`).
pub fn put(picture: &Arc<Image>, entry: u32, mut l: Vec<Piece>, number: u64, timed: Option<[u32; 2]>) -> u64 {
    let mut g = WINDOW.lock();
    let next = loop {
        let Some(w) = g.as_mut() else { break None };
        if !fits(w) {
            break None;
        }
        // (While pictures wait for their moments another thread shows them: it needs the window too.)
        match w.chain.acquire(if TIMES.waiting() { 0 } else { 1_000_000_000 }) {
            Ok(Next::Image(n)) => break Some(Free { next: n, made: w.made }),
            Ok(Next::NoneFree) if TIMES.waiting() => MutexGuard::unlocked(&mut g, || std::thread::sleep(Duration::from_micros(200))),
            Ok(_) => {
                crate::gpu::vk::window::RESIZED.store(true, SeqCst);
                break None;
            }
            Err(e) => {
                crate::error!("native: {e}");
                break None;
            }
        }
    };
    let (Some(mut f), Some(w)) = (next, g.as_mut()) else {
        drop(g);
        let n = core().submit(l, &[], None);
        super::latency::handed(number, timed, false);
        return n;
    };
    let mut shot = None;
    let mut window = None;
    match into(&w.chain, f.next.index, picture, entry, false, &mut shot) {
        // (A piece of its own: only this waits until the window has let go of the image. Timed by itself, so that such a wait counts as one.)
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
    let n = core().submit(l, &[f.next.wait], Some(f.next.signal));
    super::latency::handed(number, timed, false);
    super::latency::handed(number, window, false);
    f.next.id = super::latency::presenting(number, n);
    super::watching::handed(n);
    if let Some(s) = shot {
        s.save(n);
    }
    if super::between::on() || TIMES.waiting() {
        drop(g);
        TIMES.coming(Coming { free: f, submission: n, part: None, handed: Instant::now() });
    } else {
        MutexGuard::unlocked(&mut g, || super::frame::turn(super::latency::begun(number)));
        if let Some(w) = g.as_mut() {
            show(w, f);
        }
    }
    n
}

/// A picture a part `part` of the way from the engine's last frame to its next one: its work, its picture for that moment. Returns the
/// submission's number.
pub fn more(f: Free, picture: &Arc<Image>, entry: u32, mut l: Vec<Submission>, part: f32) -> Result<u64, String> {
    let g = WINDOW.lock();
    let Some(w) = g.as_ref().filter(|w| w.made == f.made) else { return core().g.submit(l, &[], None) };
    let mut shot = None;
    let s = into(&w.chain, f.next.index, picture, entry, true, &mut shot)?;
    let main = gnm::gpu::Queue::Main;
    let timed = super::latency::timed().map(|t| {
        l.insert(0, t.before);
        l.push(t.after);
        t.questions
    });
    let n = core().g.submit_pieces(vec![(main, l, None), (main, vec![s], None)], &[f.next.wait], Some(f.next.signal));
    super::latency::handed(0, timed, true);
    super::watching::handed(*n.as_ref().unwrap_or(&0));
    let n = n?;
    if let Some(s) = shot {
        s.save(n);
    }
    drop(g);
    TIMES.coming(Coming { free: f, submission: n, part: Some(part), handed: Instant::now() });
    Ok(n)
}

/// An image goes to the display.
fn show(w: &mut Window, f: Free) {
    if w.made != f.made {
        return;
    }
    let id = f.next.id;
    super::latency::around_present(id, true);
    match w.chain.present(f.next) {
        Ok(true) => {}
        Ok(false) => crate::gpu::vk::window::RESIZED.store(true, SeqCst),
        Err(e) => crate::error!("native: {e}"),
    }
    super::latency::around_present(id, false);
}

/// A copy of the window's image on its way to a file.
struct Shot {
    b: Buffer,
    size: (u32, u32),
    bgra: bool,
    file: std::path::PathBuf,
}
impl Shot {
    fn save(self, n: u64) {
        std::thread::spawn(move || {
            if n == 0 || !core().g.wait(n) {
                return;
            }
            let (w, h) = self.size;
            // SAFETY: the card is done with the buffer: four bytes a pixel.
            let s = unsafe { std::slice::from_raw_parts(self.b.ptr(), (w * h * 4) as usize) };
            let px: Vec<u8> = s.chunks(4).flat_map(|p| if self.bgra { [p[2], p[1], p[0], 255] } else { [p[0], p[1], p[2], 255] }).collect();
            match std::fs::write(&self.file, crate::gpu::texdump::png(w, h, &px)) {
                Ok(()) => crate::info!("window picture written: {}", self.file.display()),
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
    // As large as it fits, in the middle; black around it.
    let k = (chain.width as f32 / pw as f32).min(chain.height as f32 / ph as f32);
    let (dw, dh) = (((pw as f32 * k).round() as u32).clamp(1, chain.width), ((ph as f32 * k).round() as u32).clamp(1, chain.height));
    let (x, y) = ((chain.width - dw) / 2, (chain.height - dh) / 2);
    c.buffers(Access::All, Access::CopyFrom);
    c.image(to, Access::Nothing, Access::CopyTo);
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
    c.blit(asked.as_ref().unwrap_or(shown), &a, to, &b, true);
    // (The mouse's pointer is told where the picture lies.)
    *crate::gpu::vk::present::LAST_DST.lock() = ((x as i32, y as i32, (x + dw) as i32, (y + dh) as i32), (chain.width, chain.height));
    // (Test runs watch their own pictures: as they are, whatever the window's size.)
    if super::watching::on() {
        super::watching::take(&mut c, shown, between);
    }
    if crate::overlay::on() {
        overlay(&mut c, to, chain.height);
    }
    if let Some(p) = super::hold::progress() {
        preparing(&mut c, to, chain.height, p);
    }
    // (`native window NAME`: the window's image as shown, for tests.)
    let mut from = Access::CopyTo;
    if let Some(file) = WINDOW_SHOT.lock().take() {
        let size = (chain.width, chain.height);
        if let Ok(b) = core().g.readback_buffer((size.0 * size.1 * 4) as u64) {
            c.image(to, Access::CopyTo, Access::CopyFrom);
            c.barriers();
            c.copy_from_image(to, &Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [size.0, size.1, 1] }, &b, 0, false);
            c.buffers(Access::CopyTo, Access::All);
            from = Access::CopyFrom;
            *shot = Some(Shot { b, size, bgra: to.desc.format == gnm::gpu::Format::BGRA8, file });
        }
    }
    c.image(to, from, Access::Present);
    Ok(c.finish())
}

// --- Each at its moment ----------------------------------------------------------------------------------------------------------

/// A picture on its way to the window: the submission that makes it, and which part of the way from the engine's last frame to its next one
/// it belongs to (None: it is the engine's).
struct Coming {
    free: Free,
    submission: u64,
    part: Option<f32>,
    /// When it was handed to the card.
    handed: Instant,
}

#[derive(Default)]
struct Queue {
    coming: VecDeque<Coming>,
    /// One is being shown right now.
    busy: bool,
    /// When the engine's last frame was done, and the time from one to the next.
    done: Option<Instant>,
    each: Duration,
    /// When the card was done with the last of them, and the milliseconds it takes for one of the engine's frames and for one between.
    over: Option<Instant>,
    work: [f32; 2],
    /// When the last picture was shown, and the times from each to the next.
    last: Option<Instant>,
    gaps: Vec<f32>,
    /// Pictures shown at their moment, and those that were done too late for it.
    shown: [u32; 2],
}
struct Times(Mutex<Queue>, Condvar);
static TIMES: Times = Times(
    Mutex::new(Queue { coming: VecDeque::new(), busy: false, done: None, each: Duration::ZERO, over: None, work: [0.0; 2], last: None, gaps: Vec::new(), shown: [0; 2] }),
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
    /// Shows the next one: the engine's as soon as it comes, one between at its moment, or when the engine's next is done.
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
            let moment = c.part.and_then(|p| Some(q.done? + q.each.mul_f32(p)));
            (c, moment)
        };
        let (n, engines, handed) = (c.submission, c.part.is_none(), c.handed);
        let mut late = false;
        if let Some(t) = moment {
            if !core().g.wait(n) {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(super::between::stopped);
            }
            late = Instant::now() > t + Duration::from_micros(500);
            self.over(1, handed);
            loop {
                let now = Instant::now();
                let next = self.0.lock().coming.iter().find(|c| c.part.is_none()).map(|c| c.submission);
                if now >= t || next.is_some_and(|n| core().g.finished() >= n) {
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
        if engines {
            // (It is seen once the card is done with it: the moments of those behind it count from there.)
            core().g.wait(n);
            self.over(0, handed);
        }
        let now = Instant::now();
        let mut q = self.0.lock();
        if engines {
            if let Some(d) = q.done.replace(now) {
                let gap = now - d;
                // (Something was loaded, or it stood still: counted anew.)
                q.each = if gap > Duration::from_millis(100) || q.each.is_zero() { gap.min(Duration::from_millis(50)) } else { (q.each * 7 + gap) / 8 };
            }
        } else {
            q.shown[late as usize] += 1;
            crate::overlay::between();
        }
        if let Some(l) = q.last.replace(now) {
            if q.gaps.len() < 4096 {
                q.gaps.push((now - l).as_secs_f32() * 1e3);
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
    if g.is_empty() {
        return String::new();
    }
    g.sort_by(f32::total_cmp);
    let middle = g[g.len() / 2];
    let off = g.iter().filter(|x| (*x - middle).abs() > 0.25 * middle).count();
    format!("{} pictures shown, {middle:.2} ms apart (middle), {} % of them a quarter off that, the longest {:.1}; {} at their moment, {} done later than that", g.len(), 100 * off / g.len(), g[g.len() - 1], s[0], s[1])
}

// --- Over the picture --------------------------------------------------------------------------------------------------------------

/// The picture sharpened (`gpu::vk::post::sharpness`, settings.txt `sharpening`, the PC page's row) by the old presenter's kernel
/// in its table mode (`gcn::translate::kernels::present_post_table_cs`: AMD's contrast-adaptive sharpening), into an image of
/// ours with an entry of the table; None when off or not possible.
fn sharpen(c: &mut Commands, picture: &Arc<Image>, entry: u32) -> Option<Arc<Image>> {
    static PASS: Mutex<Option<Option<Pass>>> = Mutex::new(None);
    let k = crate::gpu::vk::post::sharpness();
    if !(k > 0.0) || entry == u32::MAX {
        return None;
    }
    let mut p = PASS.lock();
    let p = p.get_or_insert_with(|| Pass::new("sharpening", &gcn::translate::kernels::present_post_table_cs())).as_mut()?;
    let (pw, ph) = (picture.desc.width, picture.desc.height);
    let (entry, to) = (p.entry(picture)?, p.room(c, pw, ph)?);
    c.buffers(Access::All, Access::Storage);
    c.barriers();
    let words = [pw, ph, k.to_bits(), 0, 0, 0, 0, 0f32.to_bits(), 0f32.to_bits(), entry, to.1, entry];
    c.compute(&p.pipeline, &words, pw.div_ceil(8), ph.div_ceil(8), 1);
    c.buffers(Access::Storage, Access::CopyFrom);
    c.barriers();
    Some(to.0)
}

/// The picture with what the port asks the player over it (`crate::ask`), in an image of ours; None: nothing is asked, or it isn't possible.
fn asked(c: &mut Commands, picture: &Arc<Image>) -> Option<Arc<Image>> {
    struct Words {
        image: Arc<Image>,
        _view: gnm::gpu::View,
        entry: gnm::gpu::Slots,
        turn: u32,
        buffer: Buffer,
    }
    static PASS: Mutex<Option<Option<Pass>>> = Mutex::new(None);
    static WORDS: Mutex<Option<Words>> = Mutex::new(None);
    let (pw, ph) = (picture.desc.width, picture.desc.height);
    let (seen, part) = crate::ask::seen(pw, ph)?;
    let mut p = PASS.lock();
    let p = p
        .get_or_insert_with(|| {
            let words: Vec<u32> = include_bytes!("programs/asked.spv").chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            Pass::new("questions in the picture", &words)
        })
        .as_mut()?;
    let (entry, to) = (p.entry(picture)?, p.room(c, pw, ph)?);
    let g = core().g;
    let mut words = WORDS.lock();
    if words.as_ref().is_none_or(|w| (w.image.desc.width, w.image.desc.height) != (pw, ph)) {
        use gnm::gpu::{ImageDesc, ImageKind, ViewDesc, ViewKind, usage};
        let made = (|| -> Result<Words, String> {
            let image = Arc::new(g.image(&ImageDesc { kind: ImageKind::D2, format: gnm::gpu::Format::RGBA8, width: pw, height: ph, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::SAMPLED, cube: false })?);
            let view = g.view(&image, &ViewDesc { kind: ViewKind::D2, format: gnm::gpu::Format::RGBA8, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: gnm::gpu::IDENTITY, usage: usage::SAMPLED })?;
            let entry = g.slots(1)?;
            g.put(&[(entry.first, &view, false)]);
            Ok(Words { image, _view: view, entry, turn: !seen.turn, buffer: g.staging_buffer((pw * ph * 4) as u64)? })
        })();
        match made {
            Ok(w) => {
                if let Some(old) = words.replace(w) {
                    later(old);
                }
            }
            Err(e) => {
                crate::warn!("native: no questions in the picture: {e}");
                return None;
            }
        }
    }
    let w = words.as_mut()?;
    if w.turn != seen.turn {
        // (A buffer of its own for every change: the last one may still be read.)
        let b = g.staging_buffer((pw * ph * 4) as u64).ok()?;
        // SAFETY: mapped, new, as large as the picture.
        unsafe { std::ptr::copy_nonoverlapping(seen.px.as_ptr(), b.ptr(), seen.px.len()) };
        c.buffers(Access::All, Access::CopyTo);
        c.image(&w.image, Access::Nothing, Access::CopyTo);
        c.barriers();
        c.copy_to_image(&b, 0, 0, 0, &w.image, &Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [pw, ph, 1] }, false);
        later(std::mem::replace(&mut w.buffer, b));
        w.turn = seen.turn;
    }
    c.buffers(Access::All, Access::Storage);
    c.buffers(Access::CopyTo, Access::Storage);
    c.barriers();
    c.compute(&p.pipeline, &[entry, w.entry.first, to.1, part.to_bits(), pw, ph], pw.div_ceil(8), ph.div_ceil(8), 1);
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
    fn new(what: &'static str, words: &[u32]) -> Option<Pass> {
        let g = core().g;
        match g.module(words).and_then(|m| g.compute(&m, 0)) {
            Ok(pipeline) => Some(Pass { what, pipeline, out: None, seen: Vec::new() }),
            Err(e) => {
                crate::warn!("native: no {what}: {e}");
                None
            }
        }
    }
    /// The image it writes, so large, and its entry.
    fn room(&mut self, c: &mut Commands, pw: u32, ph: u32) -> Option<(Arc<Image>, u32)> {
        let g = core().g;
        if self.out.as_ref().is_none_or(|o| (o.0.desc.width, o.0.desc.height) != (pw, ph)) {
            use gnm::gpu::{ImageDesc, ImageKind, ViewDesc, ViewKind, usage};
            let d = ImageDesc { kind: ImageKind::D2, format: gnm::gpu::Format::RGBA8, width: pw, height: ph, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::STORAGE | usage::SAMPLED, cube: false };
            let made = (|| -> Result<_, String> {
                let i = Arc::new(g.image(&d)?);
                let v = g.view(&i, &ViewDesc { kind: ViewKind::D2, format: gnm::gpu::Format::RGBA8, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: gnm::gpu::IDENTITY, usage: usage::STORAGE })?;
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
        crate::overlay::set(false);
    }
}

/// How far a first start's preparation is (`hold::progress`), at the bottom of the loading screen.
fn preparing(c: &mut Commands, to: &Image, height: u32, percent: u32) {
    static RING: Mutex<Option<Ring>> = Mutex::new(None);
    static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
    let new = LAST.swap(percent as u64, Relaxed) != percent as u64;
    write(&RING, c, to, height, &[format!("PREPARING FOR THE FIRST START  {percent:>3}%")], new, true);
}

/// Buffers a few lines of text are drawn into in turn (frames still being drawn read the others).
struct Ring {
    bufs: Vec<Buffer>,
    k: usize,
    size: (u32, u32),
}

/// Lines of text over the window's image: in its top left corner, or `low`, in the middle near its bottom. False: no memory for it.
fn write(ring: &Mutex<Option<Ring>>, c: &mut Commands, to: &Image, height: u32, lines: &[String], new: bool, low: bool) -> bool {
    const MOST: u64 = 1 << 20;
    let order = match to.desc.format {
        gnm::gpu::Format::BGRA8 => [2, 1, 0, 3],
        gnm::gpu::Format::RGBA8 => [0, 1, 2, 3],
        _ => return true,
    };
    let mut g = ring.lock();
    if lines.is_empty() {
        return true;
    }
    if g.is_none() {
        let bufs: Result<Vec<Buffer>, String> = (0..4).map(|_| core().g.upload_buffer(MOST)).collect();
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
        let (w, h, px) = crate::overlay::draw(lines, (height / 450).max(1), order);
        if px.len() as u64 > MOST || w > to.desc.width || h > to.desc.height {
            return true;
        }
        r.k = (r.k + 1) % r.bufs.len();
        // SAFETY: the buffer is mapped and MOST bytes long; frames that read it were handed over three renewals ago.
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

