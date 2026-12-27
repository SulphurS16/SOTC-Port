//! The engine's textures, samplers and programs given their native halves as they are made, and its helpers that clear, copy
//! and prepare targets replaced whole: they work on the console's memory layout (docs/native/BACKEND.md).
//!
//! A texture's numbers travel inside its descriptions: the last word of the T# says where its entries in the card's table
//! begin, an unused word of each target description which of our textures it is.

use super::calls::{depth_of, of, target_of};
use super::core;
use super::patch::{base, own, rd, wr};
use gnm::gpu::Image;
use gnm::sharp;
use gnm::textures::Use;
use parking_lot::Mutex;
use std::cell::Cell;
use std::sync::{Arc, Weak};

// Fields of the engine's texture.
const USE: u64 = 0x62;
const PARTS: u64 = 0x80;
const PIXELS: u64 = 0xA0;
const PART: u64 = 0xC0;
const TEXTURE: u64 = 0xC4;
const COLOR: u64 = 0xE4;
const COLOR_PLAIN: u64 = 0x124;
const DEPTH: u64 = 0x164;
const WIDTH: u64 = 0x198;
const LAYERS: u64 = 0x1A4;

/// Where the game keeps the numbers of its two heaps for memory of the card's kind and of the processor's.
pub const CARD_HEAP: u64 = 0x2dd9f84;
pub const PROCESSOR_HEAP: u64 = 0x2dd9f80;
/// The place of a heap's number for pixels, which only the processor reads now.
fn heap_for_pixels(a: u64) -> u64 {
    if a == base() + CARD_HEAP { base() + PROCESSOR_HEAP } else { a }
}

/// Two numbers in one register, as the engine passes colours.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Two(f32, f32);
/// A sampler's four words in the two registers a function returns in.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Four(u64, u64);

own! {
    create(also): 0x97a50, fn(u32, u32, u32, u32, u32, u32, u32, u32, u64, u64) -> u64, create;
    from_file(also): 0x96680, fn(u64, u64, u64, u64) -> u64, from_file;
    view(also): 0x97520, fn(u64, u64) -> u64, view;
    alias(also): 0x96f70, fn(u64, u32, u32, u32, u32) -> u64, alias;
    plain(also): 0x96ce0, fn(u32) -> u64, plain;
    part(also): 0x98ae0, fn(u64, i32), part;
    destroy(also): 0x985d0, fn(u64), destroy;
    stream(also): 0x112b80, fn(u64, u64, u32) -> u64, stream;
    streamed(also): 0x112d30, fn(u64), streamed;
    copy_layer: 0x98800, fn(u64, u32, u64, u64), copy_layer;
    sampler(also): 0x8f630, fn(f32, u64, u32, u32, u32, u32, u32, u32, u32, u32) -> Four, sampler;
    programs(also): 0xb0ced0, fn(u64, u64), programs;

    clear_target: 0x92e80, fn(Two, Two, u64, u64), clear_target;
    clear_bound: 0x932a0, fn(Two, Two, f32, u64, u32, u32), clear_bound;
    color_done: 0x93840, fn(u64), done;
    color_readable: 0x93960, fn(u64, u64), readable;
    depth_readable: 0x93d70, fn(u64), done;
    depth_expanded: 0x93ef0, fn(u64), done;
    half_depth(also): 0xbb840, fn(u64, u64, u32), half_depth;
    depth_written: 0x94600, fn(u64, u64), depth_written;
}

/// Our number of one of the engine's textures (0: none).
pub fn id(texture: u64) -> u32 {
    if texture == 0 {
        return 0;
    }
    // SAFETY: an engine's texture, 0x1C0 bytes, numbered when it was made.
    unsafe { rd(texture + COLOR + 24) }
}

/// Gives a texture just made by the engine its native half: one of its own, or a look at its parent's. `mips`: the levels the
/// engine asked for, where its description names fewer (a target's names the one drawn to).
/// `larger`: the size its image is made in instead of the engine's (`larger`).
fn adopt(texture: u64, parent: Option<u32>, name: &str, use_: Option<Use>, beside: bool, mips: u32, larger: Option<[u32; 2]>) -> u32 {
    if texture == 0 {
        return 0;
    }
    // SAFETY: an engine's texture, whole: its maker has just returned.
    unsafe {
        let w: [u32; 8] = rd(texture + TEXTURE);
        let mut t = sharp::Texture::read(&w);
        // (The levels that compute programs fill later, the water's displacement for one, have views of their own.)
        t.last_mip = t.last_mip.max(mips.clamp(1, 16) - 1);
        let drawn_as = [t.width, t.height];
        if let Some([w, h]) = larger {
            (t.width, t.height, t.pitch) = (w, h, w);
        }
        let made = match parent {
            Some(p) => core().textures.view(name, p, t),
            None => {
                let layers = if t.kind == sharp::Kind::D3 { 1 } else { t.last_layer + 1 };
                let use_ = use_.unwrap_or(match rd::<u8>(texture + USE) {
                    2 => Use::Depth,
                    1 | 3 => Use::Color,
                    _ => Use::Written,
                });
                core().textures.make(name, t, layers, use_, beside)
            }
        };
        let id = made.unwrap_or_else(|e| {
            crate::error!("native: texture {name} ({}x{}, format {}/{}): {e}", t.width, t.height, t.data, t.number);
            0
        });
        if let Some(x) = larger.and_then(|_| core().textures.get(id)) {
            x.drawn_as.set(drawn_as).ok();
        }
        wr(texture + TEXTURE + 28, if id == 0 { super::NO_TEXTURE } else { core().textures.number_for(id) });
        wr(texture + COLOR + 24, id);
        wr(texture + COLOR_PLAIN + 24, id);
        wr(texture + DEPTH + 36, id);
        id
    }
}

#[allow(clippy::too_many_arguments)]
extern "sysv64" fn create(w: u32, h: u32, depth: u32, layers: u32, mips: u32, format: u32, use_: u32, samples: u32, name: u64, info: u64) -> u64 {
    let Some(f) = own::create() else { return 0 };
    // SAFETY: a C string of the game's, or none.
    let called = if name == 0 { "a texture".into() } else { unsafe { std::ffi::CStr::from_ptr(name as *const _) }.to_string_lossy() };
    let (w, h, part) = over(&called).map_or((w, h, None), |(s, part)| (s[0], s[1], part));
    // SAFETY: the caller's description, 0x40 bytes; its maker reads it and keeps nothing of it.
    let t = if info == 0 {
        f(w, h, depth, layers, mips, format, use_, samples, name, 0)
    } else {
        let mut i: [u64; 8] = unsafe { rd(info) };
        i[3] = heap_for_pixels(i[3]);
        f(w, h, depth, layers, mips, format, use_, samples, name, i.as_ptr() as u64)
    };
    // (The one depth target that compute programs write.)
    let n = adopt(t, None, &called, None, called.contains("MainDepth_HalfRes"), mips, larger(&called, w, h));
    set_part(n, part);
    t
}

/// The targets of what lies over the picture (menus, texts, signs, the HUD), at the size it is drawn for now (`title_patches::over`): their
/// size, and the part of it the game draws in where the picture has another shape than its canvas.
fn over(name: &str) -> Option<([u32; 2], Option<[u32; 4]>)> {
    if !name.starts_with("kRTT_UI_") {
        return None;
    }
    let o = crate::title_patches::over()?;
    if name.starts_with("kRTT_UI_Onscreen") {
        let part = (o.canvas != o.target).then_some([o.at.0, o.at.1, o.canvas.0, o.canvas.1]);
        return Some(([o.target.0, o.target.1], part));
    }
    // (Side pictures, half as wide as the canvas and a quarter as high.)
    Some(([o.canvas.0 / 2, o.canvas.1 / 4], None))
}
/// The finished picture, where everything before it is drawn smaller than the screen (upscaling): its image has the screen's size, while
/// the engine goes on taking it for as large as what it drew (`gnm::textures::Texture::drawn_as`). The engine's own scaling, as its
/// last step lays the HUD over the picture, finds it as large as the screen then.
fn larger(name: &str, w: u32, h: u32) -> Option<[u32; 2]> {
    let (ow, oh) = crate::window::output_size();
    (name.starts_with("kRTT_PostProcessFinal") && crate::upscale::upscaling() && (w, h) == crate::window::render_size() && ow > w && oh > h).then_some([ow, oh])
}
fn set_part(n: u32, part: Option<[u32; 4]>) {
    if let (Some(p), Some(t)) = (part, core().textures.get(n)) {
        t.part.set(p).ok();
    }
}
/// A target is drawn and will be read. What lies over the picture covers all of it where it covers the canvas.
extern "sysv64" fn readable(rc: u64, texture: u64) {
    if let Some(c) = of(rc) {
        c.barrier();
        if let Some(t) = core().textures.get(id(texture)).filter(|t| t.part.get().is_some()) {
            c.spread(&t);
        }
    }
}

extern "sysv64" fn from_file(stream: u64, size: u64, c: u64, heap: u64) -> u64 {
    let Some(f) = own::from_file() else { return 0 };
    let t = f(stream, size, c, heap_for_pixels(heap));
    if t != 0 {
        let clock = std::time::Instant::now();
        let id = adopt(t, None, "a file's texture", Some(Use::File), false, 1, None);
        super::loading::ours(0, clock);
        // SAFETY: the file's small levels lie in memory now; they are the ones its T# shows.
        unsafe {
            let w3: u32 = rd(t + TEXTURE + 12);
            let clock = std::time::Instant::now();
            // (By a thread of its own: the pixels stay where they are as long as the texture does, and it waits before it goes.)
            let pixels: u64 = rd(t + PIXELS);
            if id != 0 && pixels != 0 {
                core().textures.upload_later(id, pixels as *const u8, w3 >> 12 & 15..=w3 >> 16 & 15);
            }
            super::loading::ours(1, clock);
            // (One of the pad's button pictures? `prompts`)
            let s = sharp::Texture::read(&rd(t + TEXTURE));
            let pixels: u64 = rd(t + PIXELS);
            if (s.width, s.height, s.data) == (128, 128, 10) && w3 >> 12 & 15 == 0 && pixels != 0 {
                if let Some(x) = core().textures.get(id) {
                    crate::prompts::made(id, &x.image, pixels as *const u8);
                }
            }
        }
    }
    t
}

/// # Safety
/// Those levels lie in memory, as if the largest level began at `pixels`.
unsafe fn upload(id: u32, pixels: u64, first: u32, last: u32) -> (u64, u64) {
    if id != 0 && pixels != 0 {
        // SAFETY: the caller's word.
        match unsafe { core().textures.upload(id, pixels as *const u8, first..=last) } {
            Ok(lies) => return lies,
            Err(e) => crate::error!("native: pixels of texture {id}: {e}"),
        }
    }
    (0, 0)
}

extern "sysv64" fn view(parent: u64, desc: u64) -> u64 {
    let Some(f) = own::view() else { return 0 };
    let t = f(parent, desc);
    let name = core().textures.get(id(parent)).map_or_else(|| "a view".into(), |p| format!("a view of {}", p.name));
    adopt(t, Some(id(parent)), &name, None, false, 1, None);
    t
}

/// Aliases by what they alias and their size: a texture's number, and its image as long as it is there.
static ALIASES: Mutex<Vec<((u32, u32, u32), u32, Weak<Image>)>> = Mutex::new(Vec::new());

/// Another size over a texture's memory. Above 1920x1080 the engine keeps three sets of its targets that way, and draws into one
/// set's what it reads by another's where the two are of one size (the side picture its words are drawn into: without words on
/// screen, 2026-12-23): on the console that is the same memory laid out the same, so here it is one image.
extern "sysv64" fn alias(parent: u64, samples: u32, w: u32, h: u32, depth: u32) -> u64 {
    let Some(f) = own::alias() else { return 0 };
    let of = core().textures.get(id(parent));
    // SAFETY: the engine's textures.
    let whole = unsafe { rd::<[u32; 2]>(parent + WIDTH) };
    // (The targets of menus, texts and signs are 1920x1080 in the set drawn with, whatever the screen's size.)
    let lies_over = of.as_ref().is_some_and(|p| p.name.starts_with("kRTT_UI_"));
    let ([w, h], part) = of.as_ref().and_then(|p| over(&p.name)).unwrap_or(([w, h], None));
    // (The set for a display mode the port never takes, 1920x1080 where the picture is larger: 72 targets nobody draws into, 623 MiB
    // at 1440p. Where a set has none, the engine takes the first set's, 0x9fba0.)
    if whole != [w, h] && !lies_over && of.as_ref().is_some_and(|p| p.name.starts_with("kRTT_") || p.name.starts_with("Bloom")) {
        return 0;
    }
    let t = f(parent, samples, w, h, depth);
    let same = whole == [w, h];
    // (Named after what it aliases: the Pro path's targets are nearly all aliases. Looked up by their own names only where the
    // name is the whole name, `taa`.)
    let name = of.as_ref().map_or_else(|| "an alias".to_string(), |p| format!("{} (an alias)", p.name));
    let key = (id(parent), w, h);
    let mut l = ALIASES.lock();
    l.retain(|a| a.2.strong_count() > 0);
    let known = || l.iter().find(|a| a.0 == key && core().textures.get(a.1).is_some_and(|x| std::ptr::eq(Arc::as_ptr(&x.image), a.2.as_ptr()))).map(|a| a.1);
    let shared = if same { Some(id(parent)) } else { known() };
    let n = adopt(t, shared, &name, None, false, 1, larger(&name, w, h));
    if let (None, Some(x)) = (shared, core().textures.get(n)) {
        l.push((key, n, Arc::downgrade(&x.image)));
    }
    set_part(n, part);
    t
}

extern "sysv64" fn plain(which: u32) -> u64 {
    let Some(f) = own::plain() else { return 0 };
    let t = f(which);
    if t != 0 {
        // SAFETY: its maker filled its memory.
        unsafe { upload(id(t), rd(t + PIXELS), 0, 0) };
    }
    t
}

/// A streamed part has arrived in memory, or its memory is taken away.
extern "sysv64" fn part(texture: u64, part: i32) {
    // SAFETY: the engine's texture; parts are 0x50 bytes, their first level and how many levels in front.
    unsafe {
        let before: i32 = rd(texture + PART);
        if let Some(f) = own::part() {
            f(texture, part);
        }
        if part > before && rd::<i32>(texture + PART) == part {
            let p = rd::<u64>(texture + PARTS) + part as u64 * 0x50;
            let (first, n): (u16, u16) = (rd(p), rd(p + 2));
            let (t, pixels) = (id(texture), rd::<u64>(texture + PIXELS));
            if t != 0 && pixels != 0 {
                match core().textures.arrive(t, part, pixels as *const u8, first as u32..=(first + n.max(1) - 1) as u32) {
                    // (A part's pages are its own.)
                    Ok((a, b)) => super::memory::done_with(a, b),
                    Err(e) => crate::error!("native: a part of texture {t}: {e}"),
                }
            }
        } else if part < before {
            core().textures.leave(id(texture), part);
        }
    }
}

/// The engine's jobs that bring a part of a texture in (`TextureStreamingChunk::ProcessTextureDataInternal`), from when one is given to its workers until it is done.
///
/// Such a job has the texture's bare address, and the engine takes a texture apart without asking for it: on the console, at thirty frames a second, the job is over by then. With a whole land let go at
/// once, all workers busy with the next one's files and frames of 5 ms it wasn't once: the last tour of the first release ended there, on the way from the eleventh colossus to the seventh (2026-12-27).
/// So a job that still waits for its turn is called off with its texture, and one at work is waited for.
struct Job {
    chunk: u64,
    texture: u64,
    now: Now,
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Now {
    Waits,
    Works,
    Off,
}
static JOBS: (Mutex<Vec<Job>>, parking_lot::Condvar) = (Mutex::new(Vec::new()), parking_lot::Condvar::new());
/// How many were called off, and how many waited for; said in the log now and then.
static ENDED: [std::sync::atomic::AtomicU32; 2] = [const { std::sync::atomic::AtomicU32::new(0) }; 2];
fn ended(which: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let n = ENDED[which].fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        crate::info!("native: textures went before a part of them had come in: {} such jobs called off, {} waited for", ENDED[0].load(Relaxed), ENDED[1].load(Relaxed));
    }
}
/// (Tests, `SOTC_LATE_PARTS=MS[,old]`: every eighth such job begins so much later, as on a PC with all threads busy; `old`: and nobody asks for its texture, as before.)
fn late() -> (u64, bool) {
    static LATE: std::sync::OnceLock<(u64, bool)> = std::sync::OnceLock::new();
    *LATE.get_or_init(|| std::env::var("SOTC_LATE_PARTS").map_or((0, false), |v| (v.split(',').next().and_then(|n| n.parse().ok()).unwrap_or(0), v.ends_with("old"))))
}
/// A job's turn has come: whether its texture is still there.
fn begins(l: &mut Vec<Job>, chunk: u64) -> bool {
    match l.iter().position(|j| j.chunk == chunk) {
        Some(i) if l[i].now == Now::Off => {
            l.swap_remove(i);
            false
        }
        Some(i) => {
            l[i].now = Now::Works;
            true
        }
        None => true,
    }
}
/// A texture goes: what waits for its turn with it is called off. How many those are, and whether one is at work on it.
fn goes(l: &mut [Job], texture: u64) -> (u32, bool) {
    let (mut off, mut works) = (0, false);
    for j in l.iter_mut().filter(|j| j.texture == texture) {
        match j.now {
            Now::Waits => (j.now, off) = (Now::Off, off + 1),
            Now::Works => works = true,
            Now::Off => {}
        }
    }
    (off, works)
}

/// `TextureStreamingChunk::ProcessTextureData`: begins the job where the part's data is there and none was begun.
extern "sysv64" fn stream(chunk: u64, texture: u64, part: u32) -> u64 {
    let Some(f) = own::stream() else { return 1 };
    // SAFETY: the engine's part of a file: its data +0x60, its job's counter +0x70.
    if unsafe { rd::<u64>(chunk + 0x60) != 0 && rd::<u64>(chunk + 0x70) == 0 } {
        JOBS.0.lock().push(Job { chunk, texture, now: Now::Waits });
    }
    f(chunk, texture, part)
}
extern "sysv64" fn streamed(chunk: u64) {
    let Some(f) = own::streamed() else { return };
    let (ms, old) = late();
    if ms > 0 {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 8 == 0 {
            std::thread::sleep(std::time::Duration::from_millis(ms));
        }
    }
    if begins(&mut JOBS.0.lock(), chunk) || old {
        f(chunk);
        JOBS.0.lock().retain(|j| j.chunk != chunk);
        JOBS.1.notify_all();
    }
}

extern "sysv64" fn destroy(texture: u64) {
    {
        let mut l = JOBS.0.lock();
        let until = std::time::Instant::now() + std::time::Duration::from_millis(250);
        let (off, mut works) = goes(&mut l, texture);
        (0..off).for_each(|_| ended(0));
        if works && !late().1 {
            ended(1);
            while works {
                if JOBS.1.wait_until(&mut l, until).timed_out() {
                    crate::warn!("native: a texture goes while a part of it is still coming in");
                    break;
                }
                works = goes(&mut l, texture).1;
            }
        }
    }
    core().textures.drop(id(texture));
    if let Some(f) = own::destroy() {
        f(texture);
    }
}

/// All levels of a texture into a layer (or a cube's six) of another; with a context in its list's order, else at once.
extern "sysv64" fn copy_layer(to: u64, layer: u32, from: u64, rc: u64) {
    // SAFETY: the engine's textures.
    let layer = layer * if unsafe { rd::<u8>(to + 0x61) } == 1 { 6 } else { 1 };
    let (a, b) = (id(to), id(from));
    match (rc != 0).then(|| of(rc)).flatten() {
        Some(c) => {
            if let (Some(a), Some(b)) = (core().textures.get(a), core().textures.get(b)) {
                c.copy_into_layer(&a, layer, &b);
            }
        }
        None => core().textures.copy_into_layer(a, layer, b),
    }
}

#[allow(clippy::too_many_arguments)]
extern "sysv64" fn sampler(bias: f32, backend: u64, linear: u32, x: u32, y: u32, z: u32, anisotropy: u32, compare: u32, border: u32, threshold: u32) -> Four {
    let Some(f) = own::sampler() else { return Four(0, 0) };
    let s = f(bias, backend, linear, x, y, z, anisotropy, compare, border, threshold);
    let w = [s.0 as u32, (s.0 >> 32) as u32, s.1 as u32, (s.1 >> 32) as u32];
    match core().g.sampler(&sharp::sampler(&w)) {
        Ok(n) => Four(s.0, s.1 & !((gnm::shaders::SAMPLER_MASK as u64) << (32 + gnm::shaders::SAMPLER_SHIFT)) | (n as u64) << (32 + gnm::shaders::SAMPLER_SHIFT)),
        Err(e) => {
            crate::error!("native: a sampler: {e}");
            s
        }
    }
}

/// A file of programs: each is translated ahead, and found by its shader object from then on.
extern "sysv64" fn programs(object: u64, stream: u64) {
    let Some(f) = own::programs() else { return };
    f(object, stream);
    // SAFETY: the loader's object: its programs (0x20 bytes each, Sony's object at +8) and the file's bytes, whose length the
    // stream says.
    unsafe {
        let (file, bytes) = (rd::<u64>(object + 0x80), rd::<u64>(stream + 0x10));
        if file == 0 || bytes == 0 {
            return;
        }
        let clock = std::time::Instant::now();
        let l = super::loading::programs_ahead(file, bytes)
            .unwrap_or_else(|| core().programs.load(&super::loading::programs_file(file).unwrap_or_default(), std::slice::from_raw_parts(file as *const u8, bytes as usize)));
        super::loading::ours(2, clock);
        let (begin, end) = (rd::<u64>(object + 0x60), rd::<u64>(object + 0x68));
        for (i, s) in (begin..end).step_by(0x20).enumerate() {
            let sony = rd::<u64>(s + 8);
            if sony != 0 {
                wr(sony + 8, l.get(i).copied().flatten().map_or(0, |p| p as *const gnm::programs::Program as u64));
            }
        }
    }
}

// --- Targets ------------------------------------------------------------------------------------------------------------------

extern "sysv64" fn clear_target(a: Two, b: Two, rc: u64, rt: u64) {
    if let (Some(c), Some((t, mip, first, n, f))) = (of(rc), target_of(rt)) {
        c.clear_color(&t, mip, first, n, f, [a.0, a.1, b.0, b.1]);
    }
}

/// Clears what is bound; `what`: 1 colours, 2 depth, 4 stencil. (Depth is told the other way round than it is stored.)
extern "sysv64" fn clear_bound(a: Two, b: Two, depth: f32, rc: u64, what: u32, stencil: u32) {
    if let Some(c) = of(rc) {
        c.clear_bound((what & 1 != 0).then_some([a.0, a.1, b.0, b.1]), (what & 2 != 0).then_some(1.0 - depth), (what & 4 != 0).then_some(stencil as u8));
    }
}

extern "sysv64" fn done(rc: u64) {
    if let Some(c) = of(rc) {
        c.barrier();
    }
}

thread_local! {
    /// The half-size depth is being made by drawing, not by a compute program.
    static DRAWN: Cell<bool> = const { Cell::new(false) };
}
extern "sysv64" fn half_depth(a: u64, params: u64, kind: u32) {
    DRAWN.set(true);
    if let Some(f) = own::half_depth() {
        f(a, params, kind);
    }
    DRAWN.set(false);
}

/// Compute programs have written a depth target: they wrote beside it, now it becomes depth.
extern "sysv64" fn depth_written(rc: u64, texture: u64) {
    let Some(c) = of(rc) else { return };
    if DRAWN.get() {
        c.barrier();
    } else if let Some((t, ..)) = depth_of(texture + DEPTH) {
        c.settle_depth(&t);
    }
}

/// The colour texture a display buffer is.
pub fn display(index: i32) -> Option<std::sync::Arc<gnm::textures::Texture>> {
    // SAFETY: the engine's presenter: the two buffers it hands over in turn.
    unsafe {
        let presenter: u64 = rd(super::patch::base() + 0x2ed3670);
        if presenter == 0 {
            return None;
        }
        core().textures.get(id(rd(presenter + 8 + (index as u64 & 1) * 8)))
    }
}

#[allow(dead_code)]
const _: u64 = LAYERS;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_texture_that_goes_calls_its_jobs_off() {
        let mut l: Vec<Job> = [(1, 10), (2, 20), (3, 10)].map(|(chunk, texture)| Job { chunk, texture, now: Now::Waits }).into();
        assert!(begins(&mut l, 1));
        // One at work on it, one still waiting: that one is off, the first is to be waited for.
        assert_eq!(goes(&mut l, 10), (1, true));
        assert_eq!(goes(&mut l, 10), (0, true));
        assert!(!begins(&mut l, 3));
        l.retain(|j| j.chunk != 1);
        assert_eq!(goes(&mut l, 10), (0, false));
        // Another texture's isn't touched, and one nobody wrote down goes its way.
        assert!(begins(&mut l, 2) && begins(&mut l, 7));
        assert_eq!(l.len(), 1);
    }
}
