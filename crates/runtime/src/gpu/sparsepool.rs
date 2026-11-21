//! Sparse buffers for VRAM mirror windows made ahead (`tune sparse_ahead`,
//! default 1). Creating one (`Ctx::sparse_buffer`: the driver reserves its
//! GPU address range) took 1-2.5 ms on the recording thread that met a range
//! without a window -- 737 windows over three riding legs, 160 of them in
//! leg 1's first second, inside the worst frames' 40-74 ms worker chunks (run
//! 20261108-220622). The `GPU-sparse` thread keeps a few buffers of each
//! power-of-two size from 1 MiB up; a new window takes the smallest that
//! holds it. The address range past the window's end stays unbound, as the
//! rounding of windows to 1 MiB left before; a window's sparse bookkeeping
//! counts its own blocks only.

use super::vk::ctx;
use ash::vk;
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};

/// Size classes: 1 MiB << class.
const CLASSES: usize = 8;
/// Buffers kept per class (windows seen while riding: 63% under 2 MiB, 20%
/// 2-4 MiB, the rest up to 64 MiB; larger ones are made on the spot).
const TARGET: [usize; CLASSES] = [96, 64, 32, 16, 8, 4, 2, 1];

struct Pool {
    bufs: [Vec<(vk::Buffer, vk::MemoryRequirements)>; CLASSES],
    usage: vk::BufferUsageFlags,
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);
static CV: Condvar = Condvar::new();
static STARTED: std::sync::Once = std::sync::Once::new();
/// SOTC_PERF: buffers taken from the pool, windows that found none of their
/// size (made on the spot), buffers made ahead, their time (ns).
pub static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub fn on() -> bool {
    crate::tune::get(crate::tune::SPARSE_AHEAD) != 0
}

fn class(size: u64) -> Option<usize> {
    let mib = size.div_ceil(1 << 20).max(1);
    let c = mib.next_power_of_two().trailing_zeros() as usize;
    (c < CLASSES).then_some(c)
}

/// A sparse buffer of at least `size` bytes made for `usage`, with its
/// memory requirements; None: none ready (the caller makes one). The first
/// call starts the thread that keeps the pool filled for that usage.
pub fn take(size: u64, usage: vk::BufferUsageFlags) -> Option<(vk::Buffer, vk::MemoryRequirements)> {
    let c = class(size);
    let r = {
        let mut g = POOL.lock();
        let p = g.get_or_insert_with(|| Pool { bufs: Default::default(), usage });
        if p.usage != usage {
            return None;
        }
        c.and_then(|c| p.bufs[c].pop())
    };
    STARTED.call_once(|| {
        crate::thread::spawn_host("GPU-sparse", 1 << 20, Box::new(fill)).expect("GPU-sparse thread");
    });
    CV.notify_one();
    STATS[if r.is_some() { 0 } else { 1 }].fetch_add(1, Ordering::Relaxed);
    r
}

fn fill() {
    crate::log::set_thread_name("GPU-sparse");
    let mut failed = 0u32;
    loop {
        let (c, usage) = {
            let mut g = POOL.lock();
            loop {
                let p = g.as_ref().expect("pool made by take");
                if let Some(c) = (0..CLASSES).find(|&c| p.bufs[c].len() < TARGET[c]) {
                    break (c, p.usage);
                }
                CV.wait(&mut g);
            }
        };
        let t0 = std::time::Instant::now();
        match ctx().sparse_buffer((1u64 << 20) << c, usage) {
            Ok(b) => {
                POOL.lock().as_mut().expect("pool").bufs[c].push(b);
                STATS[2].fetch_add(1, Ordering::Relaxed);
                STATS[3].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            Err(e) => {
                failed += 1;
                if failed <= 4 {
                    crate::warn!("sparse buffers made ahead: {e}");
                }
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
        }
    }
}

/// Device-memory chunks for the sparse mirror windows' block pool made ahead
/// (`render::BlockPool`; `tune chunk_ahead`, the number kept ready, 0: none).
/// A pool with no free block allocated its next chunk (`tune
/// mirror_chunk_mib`, 4 MiB) on the recording thread that bound a block,
/// under the memory model's lock: 1-3 ms each on the desktop's driver, ~100
/// a riding leg, bursts of 21-31 within two seconds (run 20261121-223554:
/// 5-12 ms of chunks in one 283 ms frame on the graphics CP and a compute
/// queue). The `GPU-chunks` thread keeps that many chunks of the pool's size
/// and memory type ready; none are made at VRAM pressure 2 or more (the
/// ready ones are freed then), as the texture pool does.
struct Chunks {
    size: u64,
    align: u64,
    ty: u32,
    ready: Vec<(vk::DeviceMemory, u64)>,
}

static CHUNKS: Mutex<Option<Chunks>> = Mutex::new(None);
static CHUNK_CV: Condvar = Condvar::new();
static CHUNK_STARTED: std::sync::Once = std::sync::Once::new();
/// The renderer's VRAM pressure (`set_pressure`): no chunks made at 2 and above.
static CHUNK_PRESSURE: AtomicU64 = AtomicU64::new(0);
/// SOTC_PERF: chunks taken ready, pool growths that found none (allocated on
/// the spot), chunks made ahead, their time (ns).
pub static CHUNK_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn chunks_wanted() -> usize {
    crate::tune::get(crate::tune::CHUNK_AHEAD).clamp(0, 64) as usize
}

/// A ready chunk of `size` bytes (alignment `align`) in memory type `ty`, for
/// the block pool; None: none ready (the caller allocates one). The first call
/// starts the thread that keeps chunks of that size ready.
pub fn take_chunk(size: u64, align: u64, ty: u32) -> Option<vk::DeviceMemory> {
    if chunks_wanted() == 0 {
        return None;
    }
    let r = {
        let mut g = CHUNKS.lock();
        let c = g.get_or_insert_with(|| Chunks { size, align, ty, ready: Vec::new() });
        // (Another size or type -- `tune mirror_chunk_mib` changed: the thread
        // frees the old ones.)
        (c.size, c.align, c.ty) = (size, align, ty);
        c.ready.iter().rposition(|&(_, s)| s == size).map(|i| c.ready.swap_remove(i).0)
    };
    CHUNK_STARTED.call_once(|| {
        if let Err(e) = crate::thread::spawn_host("GPU-chunks", 1 << 20, Box::new(fill_chunks)) {
            crate::warn!("mirror chunks made ahead: no thread ({e})");
        }
    });
    CHUNK_CV.notify_one();
    CHUNK_STATS[if r.is_some() { 0 } else { 1 }].fetch_add(1, Ordering::Relaxed);
    r
}

/// The renderer's VRAM pressure (0-3): chunks are made below 2 only.
pub fn set_pressure(p: u64) {
    if CHUNK_PRESSURE.swap(p, Ordering::Relaxed) != p {
        CHUNK_CV.notify_one();
    }
}

fn fill_chunks() {
    crate::log::set_thread_name("GPU-chunks");
    let mut failed = 0u32;
    loop {
        // (What to free -- another size, more than wanted, pressure -- and
        // whether to make one.)
        let (free, make) = {
            let mut g = CHUNKS.lock();
            loop {
                let c = g.as_mut().expect("made by take_chunk");
                let tight = CHUNK_PRESSURE.load(Ordering::Relaxed) >= 2;
                let want = if tight { 0 } else { chunks_wanted() };
                let size = c.size;
                let mut free: Vec<vk::DeviceMemory> = Vec::new();
                c.ready.retain(|&(m, s)| {
                    let keep = s == size;
                    if !keep {
                        free.push(m);
                    }
                    keep
                });
                while c.ready.len() > want {
                    free.push(c.ready.pop().expect("more than wanted").0);
                }
                let make = (c.ready.len() < want).then_some((c.size, c.align, c.ty));
                if !free.is_empty() || make.is_some() {
                    break (free, make);
                }
                // (Pressure and the knob are looked at again now and then.)
                CHUNK_CV.wait_for(&mut g, std::time::Duration::from_secs(1));
            }
        };
        for m in free {
            unsafe { ctx().device.free_memory(m, None) };
        }
        let Some((size, align, ty)) = make else { continue };
        let t0 = std::time::Instant::now();
        let req = vk::MemoryRequirements { size, alignment: align, memory_type_bits: 1 << ty };
        match ctx().alloc(req, vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            Ok(m) => {
                CHUNKS.lock().as_mut().expect("chunks").ready.push((m, size));
                CHUNK_STATS[2].fetch_add(1, Ordering::Relaxed);
                CHUNK_STATS[3].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            Err(e) => {
                failed += 1;
                if failed <= 4 {
                    crate::warn!("mirror chunks made ahead: {e}");
                }
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
        }
    }
}
