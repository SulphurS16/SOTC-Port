//! A frame's end: lists handed to the card in order, the picture shown, the pace kept, screenshots taken.

use super::timeline::mark;
use super::patch::{base, rd};
use super::{calls, core, textures};
use gnm::Uploads;
use gnm::tape::Tape;
use gnm::gpu::{Access, Buffer, Image, Present, Region, Submission, Surface, Swapchain};
use parking_lot::{Condvar, Mutex};
use std::sync::mpsc::Sender;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

struct Window {
    chain: Swapchain,
    sync: Present,
}
static WINDOW: Mutex<Option<Window>> = Mutex::new(None);
/// A picture of the window's image asked for (`native window`), and one taken in the frame being handed over.
pub(super) static WINDOW_SHOT: Mutex<Option<std::path::PathBuf>> = Mutex::new(None);
static SHOT_TAKEN: Mutex<Option<(Buffer, u32, u32, bool, std::path::PathBuf)>> = Mutex::new(None);

/// Shows frames in a window from now on.
pub fn show_in(surface: Surface, size: (u32, u32), sync: Present) -> Result<(), String> {
    let chain = core().g.swapchain(surface, size, sync, false)?;
    *WINDOW.lock() = Some(Window { chain, sync });
    Ok(())
}

/// What the lists of the frame under way did.
static COUNTS: Mutex<gnm::Counts> = Mutex::new(gnm::Counts { draws: 0, dispatches: 0, passes: 0, barriers: 0, pipelines: 0, lost: 0 });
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
}

/// A frame's end as the game's threads leave it.
struct Whole {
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
                // (The frame's critical path: above other programs, as the old renderer's command processors.)
                #[cfg(windows)]
                crate::thread::raise_priority();
                let mut frame = super::between::begin();
                for m in from {
                    match m {
                        Message::List(l) => {
                            super::between::came(&l);
                            frame.add(core(), l)
                        }
                        Message::Flip(w) => show(w, std::mem::replace(&mut frame, super::between::begin())),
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
    super::memory::sync();
    let shown = textures::display(buffer);
    gnm::watch::again(core());
    let w = Whole { last, uploads: core().uploads(), picture: shown.as_ref().map(|t| t.image.clone()), entry: shown.as_ref().map_or(u32::MAX, |t| t.slots.first + t.t.first_mip), buffer, arg };
    mark("the last list is ready", 0);
    crate::bytime::frame();
    pace();
    ENDED.fetch_add(1, Relaxed);
    super::between::ended();
    send(Message::Flip(w));
}

fn show(w: Whole, f: gnm::tape::Frame) {
    let frame = crate::gpu::FRAMES.load(Relaxed) + 1;
    let Whole { last, uploads, picture, entry, buffer, arg } = w;
    let (mut l, lists, kept) = core().build_keeping(uploads, f, last);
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
    let film = picture.as_ref().and_then(|i| super::film::take(i, end));
    let looks = super::look::take(end);
    let t = Instant::now();
    let n = match (&picture, WINDOW.lock().as_mut()) {
        (Some(i), Some(w)) => present(w, i, entry, l),
        _ => core().submit(l, &[], None),
    };
    // (What of the frame comes again for pictures between it and the next.)
    super::between::frame(lists, kept, picture.as_ref());
    // (The card's work memory for the commands it made itself this frame is free again once it has finished this submission.)
    gnm::generated::submitted(n);
    let shown = t.elapsed();
    mark("handed over", n);
    {
        let mut d = DONE.lock();
        d.0 += 1;
        let k = d.0 as usize & 7;
        d.1[k] = n;
        MORE.notify_all();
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
    crate::gpu::FRAMES.store(frame, Relaxed);
    crate::hle::libs::videoout::native_flip(buffer, arg);
    count(shown);
}

/// Puts a picture into the window's next image, behind the lists.
fn present(w: &mut Window, picture: &Arc<Image>, entry: u32, mut l: Vec<gnm::tape::Piece>) -> u64 {
    use crate::gpu::vk::window::{CLIENT_H, CLIENT_W, RESIZED};
    let size = (CLIENT_W.load(Relaxed), CLIENT_H.load(Relaxed));
    let changed = RESIZED.swap(false, SeqCst) || size != (w.chain.width, w.chain.height);
    if changed && size.0 > 0 && size.1 > 0 {
        if let Err(e) = w.chain.resize(size, w.sync, false) {
            crate::error!("native: the window's images: {e}");
        }
    }
    let next = match w.chain.acquire() {
        Ok(Some(n)) if size.0 > 0 && size.1 > 0 => n,
        Ok(_) => {
            crate::gpu::vk::window::RESIZED.store(true, SeqCst);
            return core().submit(l, &[], None);
        }
        Err(e) => {
            crate::error!("native: {e}");
            return core().submit(l, &[], None);
        }
    };
    let to = &w.chain.images[next.index];
    match core().g.commands() {
        Ok(mut c) => {
            let (pw, ph) = (picture.desc.width, picture.desc.height);
            // As large as it fits, in the middle; black around it.
            let k = (w.chain.width as f32 / pw as f32).min(w.chain.height as f32 / ph as f32);
            let (dw, dh) = (((pw as f32 * k).round() as u32).clamp(1, w.chain.width), ((ph as f32 * k).round() as u32).clamp(1, w.chain.height));
            let (x, y) = ((w.chain.width - dw) / 2, (w.chain.height - dh) / 2);
            c.buffers(Access::All, Access::CopyFrom);
            c.image(to, Access::Nothing, Access::CopyTo);
            c.barriers();
            if (dw, dh) != (w.chain.width, w.chain.height) {
                c.clear_color(to, 0, 1, [0.0, 0.0, 0.0, 1.0]);
                c.buffers(Access::CopyTo, Access::CopyTo);
                c.barriers();
            }
            let a = Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [pw, ph, 1] };
            let b = Region { mip: 0, layer: 0, layers: 1, offset: [x as i32, y as i32, 0], size: [dw, dh, 1] };
            // (Sharpening: the picture through the presenter's pass into an image of ours, which is shown instead.)
            let sharpened = sharpen(&mut c, picture, entry);
            c.blit(sharpened.as_ref().unwrap_or(picture), &a, to, &b, true);
            if crate::overlay::on() {
                overlay(&mut c, to, w.chain.height);
            }
            if let Some(p) = super::hold::progress() {
                preparing(&mut c, to, w.chain.height, p);
            }
            // (`native window NAME`: the window's image as shown, for tests.)
            let mut from = Access::CopyTo;
            if let Some(f) = WINDOW_SHOT.lock().take() {
                let (ww, wh) = (w.chain.width, w.chain.height);
                if let Ok(b) = core().g.readback_buffer((ww * wh * 4) as u64) {
                    c.image(to, Access::CopyTo, Access::CopyFrom);
                    c.barriers();
                    c.copy_from_image(to, &Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [ww, wh, 1] }, &b, 0, false);
                    c.buffers(Access::CopyTo, Access::All);
                    from = Access::CopyFrom;
                    *SHOT_TAKEN.lock() = Some((b, ww, wh, to.desc.format == gnm::gpu::Format::BGRA8, f));
                }
            }
            c.image(to, from, Access::Present);
            l.last_mut().unwrap().commands.push(c.finish());
        }
        Err(e) => crate::error!("native: {e}"),
    }
    let n = core().submit(l, &[next.wait], Some(next.signal));
    if let Some((b, ww, wh, bgra, f)) = SHOT_TAKEN.lock().take() {
        std::thread::spawn(move || {
            if n == 0 || !core().g.wait(n) {
                return;
            }
            // SAFETY: the card is done with the buffer: four bytes a pixel.
            let s = unsafe { std::slice::from_raw_parts(b.ptr(), (ww * wh * 4) as usize) };
            let px: Vec<u8> = s.chunks(4).flat_map(|p| if bgra { [p[2], p[1], p[0], 255] } else { [p[0], p[1], p[2], 255] }).collect();
            match std::fs::write(&f, crate::gpu::texdump::png(ww, wh, &px)) {
                Ok(()) => crate::info!("window picture written: {}", f.display()),
                Err(e) => crate::warn!("window picture {}: {e}", f.display()),
            }
        });
    }
    match w.chain.present(next) {
        Ok(true) => {}
        Ok(false) => crate::gpu::vk::window::RESIZED.store(true, SeqCst),
        Err(e) => crate::error!("native: {e}"),
    }
    n
}

/// The picture sharpened (`gpu::vk::post::sharpness`, settings.txt `sharpening`, the PC page's row) by the old presenter's kernel
/// in its table mode (`gcn::translate::kernels::present_post_table_cs`: AMD's contrast-adaptive sharpening), into an image of
/// ours with an entry of the table; None when off or not possible.
fn sharpen(c: &mut gnm::gpu::Commands, picture: &Arc<Image>, entry: u32) -> Option<Arc<Image>> {
    struct Pass {
        pipeline: gnm::gpu::Pipeline,
        out: Option<(Arc<Image>, gnm::gpu::View, u32)>,
        /// Plain views of the pictures (the game's entries show them through its swizzle; the blit takes them as they lie),
        /// with their entries: (the image, its view, the entry).
        seen: Vec<(Arc<Image>, gnm::gpu::View, u32)>,
    }
    static PASS: Mutex<Option<Option<Pass>>> = Mutex::new(None);
    let k = crate::gpu::vk::post::sharpness();
    if !(k > 0.0) || entry == u32::MAX {
        return None;
    }
    let g = core().g;
    let mut p = PASS.lock();
    let p = p
        .get_or_insert_with(|| {
            let made = g.module(&gcn::translate::kernels::present_post_table_cs()).and_then(|m| g.compute(&m, 0));
            match made {
                Ok(pipeline) => Some(Pass { pipeline, out: None, seen: Vec::new() }),
                Err(e) => {
                    crate::warn!("native: no sharpening: {e}");
                    None
                }
            }
        })
        .as_mut()?;
    let (pw, ph) = (picture.desc.width, picture.desc.height);
    if p.out.as_ref().is_none_or(|o| (o.0.desc.width, o.0.desc.height) != (pw, ph)) {
        use gnm::gpu::{ImageDesc, ImageKind, ViewDesc, ViewKind, usage};
        let d = ImageDesc { kind: ImageKind::D2, format: gnm::gpu::Format::RGBA8, width: pw, height: ph, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::STORAGE | usage::SAMPLED, cube: false };
        let made = (|| -> Result<_, String> {
            let i = Arc::new(g.image(&d)?);
            let v = g.view(&i, &ViewDesc { kind: ViewKind::D2, format: gnm::gpu::Format::RGBA8, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: gnm::gpu::IDENTITY, usage: usage::STORAGE })?;
            let at = match &p.out {
                Some(o) => o.2,
                None => g.slots(1)?.first,
            };
            g.put(&[(at, &v, true)]);
            Ok((i, v, at))
        })();
        match made {
            // (The old image may still be read by frames in flight: kept a little.)
            Ok(o) => {
                if let Some(old) = p.out.replace(o) {
                    std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_secs(1));
                        drop(old);
                    });
                }
            }
            Err(e) => {
                crate::warn!("native: no sharpening: {e}");
                return None;
            }
        }
    }
    // The picture's own entry, without the swizzle (the two pictures the engine hands over in turn, and one more).
    let entry = match p.seen.iter().find(|x| Arc::ptr_eq(&x.0, picture)) {
        Some(x) => x.2,
        None => {
            use gnm::gpu::{ViewDesc, ViewKind, usage};
            let v = g.view(picture, &ViewDesc { kind: ViewKind::D2, format: picture.desc.format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: gnm::gpu::IDENTITY, usage: usage::SAMPLED });
            let v = match v {
                Ok(v) => v,
                Err(e) => {
                    crate::warn!("native: no sharpening: {e}");
                    return None;
                }
            };
            let at = if p.seen.len() < 3 {
                match g.slots(1) {
                    Ok(s) => s.first,
                    Err(_) => return None,
                }
            } else {
                // (A fourth picture: the oldest one's entry, a second after it was last asked for at the earliest.)
                let old = p.seen.remove(0);
                let at = old.2;
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_secs(1));
                    drop(old);
                });
                at
            };
            g.put(&[(at, &v, false)]);
            p.seen.push((picture.clone(), v, at));
            at
        }
    };
    let _ = entry;
    let (out, _, at) = p.out.as_ref()?;
    c.buffers(Access::All, Access::Storage);
    c.barriers();
    let words = [pw, ph, k.to_bits(), 0, 0, 0, 0, 0f32.to_bits(), 0f32.to_bits(), entry, *at, entry];
    c.compute(&p.pipeline, &words, pw.div_ceil(8), ph.div_ceil(8), 1);
    c.buffers(Access::Storage, Access::CopyFrom);
    c.barriers();
    Some(out.clone())
}

/// The performance overlay (`crate::overlay`), new twice a second, in the top left corner of the window's image.
fn overlay(c: &mut gnm::gpu::Commands, to: &Image, height: u32) {
    static RING: Mutex<Option<Ring>> = Mutex::new(None);
    let (lines, new) = crate::overlay::lines();
    if !write(&RING, c, to, height, &lines, new, false) {
        crate::overlay::set(false);
    }
}

/// How far a first start's preparation is (`hold::progress`), at the bottom of the loading screen.
fn preparing(c: &mut gnm::gpu::Commands, to: &Image, height: u32, percent: u32) {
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
fn write(ring: &Mutex<Option<Ring>>, c: &mut gnm::gpu::Commands, to: &Image, height: u32, lines: &[String], new: bool, low: bool) -> bool {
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

/// Waits, sleeping, until the card has finished the frame before the one just ended (the game's own wait spins): what that one
/// was told lies where the next one is told its things. The game would look for `want` in `label`; its first frame writes what
/// stands there from the start.
pub fn wait_frame(label: u64, want: u64) {
    let frame = ENDED.load(Relaxed).saturating_sub(1);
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
    let until = Instant::now() + Duration::from_secs(2);
    while unsafe { std::ptr::read_volatile(label as *const u64) } != want && Instant::now() < until {
        std::thread::sleep(Duration::from_micros(200));
    }
}

// --- Pace -------------------------------------------------------------------------------------------------------------------

/// Holds the frame back to the limit in force: `SOTC_FPS` for tests, else the player's (`frame_limit`: none, the display's refresh rate,
/// or a number). The game runs in its unlocked mode under it and keeps its pace at any rate (`bytime`). A frame that comes late
/// starts the schedule anew rather than letting the next ones crowd in.
fn pace() {
    static NEXT: Mutex<Option<Instant>> = Mutex::new(None);
    let fps = crate::tune::get(crate::tune::FPS);
    let rate = if fps > 0 {
        Some(fps as f64)
    } else if crate::tune::get(crate::tune::FRAME_CAP) == 0 {
        // (`SOTC_FRAME_CAP=0`: test runs measuring without any limit.)
        None
    } else {
        match crate::config::frame_limit() {
            crate::config::FrameLimit::None => None,
            crate::config::FrameLimit::Fps(n) => Some(n as f64),
            crate::config::FrameLimit::Display => match crate::gpu::vk::window::refresh_hz() {
                0 => None,
                // (59 Hz and the like are 59.94.)
                hz => Some(if matches!(hz, 59 | 119 | 143 | 239) { (hz + 1) as f64 * 1000.0 / 1001.0 } else { hz as f64 }),
            },
        }
    };
    let Some(rate) = rate else {
        *NEXT.lock() = None;
        return;
    };
    let every = Duration::from_secs_f64(1.0 / rate);
    let mut next = NEXT.lock();
    let now = Instant::now();
    match *next {
        Some(t) if t > now => {
            wait_until(t);
            *next = Some(t + every);
        }
        Some(t) if now < t + every / 2 => *next = Some(t + every),
        _ => *next = Some(now + every),
    }
}

/// Sleeps until shortly before `t` (the system's timer is coarse), then waits the rest out on the processor.
fn wait_until(t: Instant) {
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
    crate::overlay::frame((now - s.last).as_secs_f32() * 1e3);
    s.last = now;
    s.shown += shown;
    s.counts = c;
    if now - s.began < Duration::from_secs(2) {
        return;
    }
    let mut f = std::mem::take(&mut s.frames);
    // (Hitches by name: frames of more than 25 ms, in order.)
    let long: Vec<String> = f.iter().filter(|x| **x > 25.0).map(|x| format!("{x:.0}")).collect();
    if !long.is_empty() {
        crate::info!("native: {} frames over 25 ms: {}", long.len(), long[..long.len().min(24)].join(" "));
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
        "native: {} frames in {:.1} s, ms median {:.2}, 95 % {:.2}, worst {:.2}; building after the flip {:.2}, in all {:.2} (order {:.2}: copies {:.2}, looks {:.2}, levels {:.2}; commands {:.2}); presenting {:.2}; last frame {} draws, {} dispatches, {} passes, {} waits (now {} levels of {} steps, {} of which may touch more than is known; the card's own {} a frame, {} of them for draws' arguments), {} lost; pipelines {} made ({} waited for, {} ms; {} joined, {} us each, {} without their parts ready; making them: modules {} ms, parts {} ms, {} variants translated in {} ms: {} for inputs, {} for targets, {} for counted draws), {} to translate; {} textures, {} of {} MiB of the card's, {} of {} in the game's buffers; told {} + {} KiB a frame at most ({} KiB over), {} KiB copied; the game holds {:?} MiB, texture pixels given back {:?} (MiB, pages touched again); decals recorded of all {:?}",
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
pub(super) fn capture(i: &Image) -> Result<(Submission, Buffer), String> {
    let g = core().g;
    let (w, h) = (i.desc.width, i.desc.height);
    let b = g.readback_buffer((w * h * 4) as u64)?;
    let mut c = g.commands()?;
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
        let png = crate::gpu::texdump::png(w, h, &px);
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
