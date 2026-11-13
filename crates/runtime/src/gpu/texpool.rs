//! Sparse-resident texture images made and bound ahead (`tune
//! tex_sparse_ahead`, with `tune tex_sparse`). Made at a lookup, each such
//! texture was bound by a vkQueueBindSparse of its own -- ~0.3 ms on the
//! recorder thread at full clocks, and on the main queue each one waited for
//! the work before it (`sotc --sparse-probe`) -- and again for each level the
//! title mapped soon after (859 later binds beside 1,082 textures in the first
//! Shrine load, run 20261113-085703): walks' worst frames rose 20-35 ms. The
//! `GPU-texpool` thread keeps a few images of each shape lately asked for
//! (format, size, levels), every level from 1 on and the mip tail bound, made
//! in groups bound by one call on the bind queue (`vk::Ctx::bind_image_sparse`)
//! before they are handed out: a new texture takes one and needs no bind, and
//! only a level 0 the title maps later is bound at the lookup.

use super::resources::{self, Image, ImageKey};
use super::vk::ctx;
use ash::vk;
use parking_lot::{Condvar, Mutex};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Images made and bound per call.
const GROUP: usize = 8;
/// Images kept per shape.
const TARGET: usize = 8;
/// All pooled images' memory at most.
const MAX_BYTES: u64 = 192 << 20;
/// A shape is kept while asked for within this long.
const RECENT: Duration = Duration::from_secs(20);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Shape {
    format: i32,
    width: u32,
    height: u32,
    levels: u32,
}

impl Shape {
    fn of(k: &ImageKey) -> Shape {
        Shape { format: k.format.as_raw(), width: k.width, height: k.height, levels: k.levels }
    }
}

#[derive(Default)]
struct Pool {
    ready: HashMap<Shape, Vec<Image>>,
    /// Shapes asked for and when.
    wanted: HashMap<Shape, Instant>,
    /// The ready images' memory.
    bytes: u64,
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);
static CV: Condvar = Condvar::new();
static STARTED: std::sync::Once = std::sync::Once::new();
/// The renderer's VRAM pressure (`set_pressure`): no filling at 2 and above.
static PRESSURE: AtomicUsize = AtomicUsize::new(0);
/// SOTC_PERF (per second): images taken ready, lookups that found none
/// (made and bound at the lookup), images made ahead, their bind calls, the
/// time making and binding them (ns).
pub static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

pub fn on() -> bool {
    crate::tune::get(crate::tune::TEX_SPARSE_AHEAD) != 0 && ctx().bind_queue.is_some()
}

/// The renderer's VRAM pressure (0-3): the pool stops filling at 2.
pub fn set_pressure(p: usize) {
    if PRESSURE.swap(p, Ordering::Relaxed) >= 2 && p < 2 {
        CV.notify_one();
    }
}

/// A sparse-resident image of `key`'s shape made ahead, levels 1.. and the
/// mip tail bound; None: none ready (the caller makes one). Every call marks
/// the shape wanted and wakes the thread that fills the pool.
pub fn take(key: ImageKey) -> Option<Image> {
    let shape = Shape::of(&key);
    let r = {
        let mut g = POOL.lock();
        let p = g.get_or_insert_with(Pool::default);
        p.wanted.insert(shape, Instant::now());
        let r = p.ready.get_mut(&shape).and_then(|v| v.pop());
        if let Some(i) = &r {
            p.bytes = p.bytes.saturating_sub(i.bytes);
        }
        r
    };
    STARTED.call_once(|| {
        crate::thread::spawn_host("GPU-texpool", 1 << 20, Box::new(fill)).expect("GPU-texpool thread");
    });
    CV.notify_one();
    STATS[if r.is_some() { 0 } else { 1 }].fetch_add(1, Ordering::Relaxed);
    r.map(|mut i| {
        i.key = key;
        i.last_used = super::FRAMES.load(Ordering::Relaxed);
        i
    })
}

/// An image taken but not used (another renderer made that texture
/// meanwhile): back into the pool -- its bind may still be pending, so it
/// is not destroyed here.
pub fn give_back(img: Image) {
    let mut g = POOL.lock();
    let p = g.get_or_insert_with(Pool::default);
    p.bytes += img.bytes;
    p.ready.entry(Shape::of(&img.key)).or_default().push(img);
}

/// The next shape to fill: wanted lately, short of `TARGET`, room in the
/// budget, no pressure.
fn next_shape(p: &mut Pool) -> Option<Shape> {
    if PRESSURE.load(Ordering::Relaxed) >= 2 || p.bytes >= MAX_BYTES {
        return None;
    }
    let now = Instant::now();
    p.wanted.retain(|_, t| now.duration_since(*t) < RECENT);
    p.wanted.iter().filter(|(s, _)| p.ready.get(s).map_or(0, |v| v.len()) < TARGET).max_by_key(|(_, t)| **t).map(|(s, _)| *s)
}

fn fill() {
    crate::log::set_thread_name("GPU-texpool");
    let mut failed = 0u32;
    loop {
        let shape = {
            let mut g = POOL.lock();
            loop {
                let p = g.get_or_insert_with(Pool::default);
                if let Some(s) = next_shape(p) {
                    break s;
                }
                CV.wait_for(&mut g, Duration::from_millis(500));
            }
        };
        let t0 = Instant::now();
        let key = ImageKey { base: 0, width: shape.width, height: shape.height, layers: 1, levels: shape.levels, format: vk::Format::from_raw(shape.format), depth: false, ty3d: false };
        let mut made: Vec<Image> = Vec::with_capacity(GROUP);
        let mut binds = Vec::with_capacity(GROUP);
        let mut err = None;
        for _ in 0..GROUP {
            let mut img = match resources::create_sparse_image(key) {
                Ok(i) => i,
                Err(e) => {
                    err = Some(e);
                    break;
                }
            };
            match super::render::sparse_level_binds(&mut img, 1) {
                Ok(b) => {
                    binds.extend(b.map(|(b, _)| b));
                    made.push(img);
                }
                Err(e) => {
                    destroy(img);
                    err = Some(e);
                    break;
                }
            }
        }
        if !binds.is_empty() {
            if let Err(e) = ctx().bind_image_sparse(&binds) {
                // (Nothing bound: the images were never used.)
                for i in made.drain(..) {
                    destroy(i);
                }
                err = Some(e);
            } else {
                STATS[3].fetch_add(1, Ordering::Relaxed);
            }
        }
        STATS[2].fetch_add(made.len() as u64, Ordering::Relaxed);
        STATS[4].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if !made.is_empty() {
            let mut g = POOL.lock();
            let p = g.get_or_insert_with(Pool::default);
            p.bytes += made.iter().map(|i| i.bytes).sum::<u64>();
            p.ready.entry(shape).or_default().extend(made);
        }
        if let Some(e) = err {
            failed += 1;
            if failed <= 8 {
                crate::warn!("sparse textures ahead (`tune tex_sparse_ahead`): {e}");
            }
            // (Out of memory or the like: not again at once for that shape.)
            if let Some(p) = POOL.lock().as_mut() {
                p.wanted.remove(&shape);
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

/// An image never used by the GPU and never bound (or its bind failed):
/// destroyed with its memory.
fn destroy(mut img: Image) {
    let c = ctx();
    let mems = img.sparse_mems();
    unsafe {
        super::life::destroyed(super::life::IMAGE, vk::Handle::as_raw(img.image));
        c.device.destroy_image(img.image, None);
    }
    for m in mems {
        super::suballoc::free(c, m);
    }
}
