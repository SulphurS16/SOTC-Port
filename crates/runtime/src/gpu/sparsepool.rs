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
