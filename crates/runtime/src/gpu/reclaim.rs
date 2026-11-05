//! Retired buffers destroyed off the graphics thread (`tune async_destroy`,
//! default 1). Destroying a mirror window's sparse buffer frees its GPU
//! address range: in the loads the driver took 200-370 ms for that on the
//! graphics thread at a flip (`NtGdiDdDDIFreeGpuVirtualAddress` 83-88% of two
//! such submissions, run 20261031-063959). The `GPU-free` thread destroys
//! them; the sparse blocks bound to a window go back to the pool only once
//! its buffer is gone (`take_blocks`): until then they still back it.

use super::vk::ctx;
use ash::vk;
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

struct Job {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    blocks: Vec<(vk::DeviceMemory, u64)>,
}

static QUEUE: Mutex<Vec<Job>> = Mutex::new(Vec::new());
static CV: Condvar = Condvar::new();
static STARTED: std::sync::Once = std::sync::Once::new();
/// Blocks of destroyed windows, for the pool (`take_blocks`).
static BACK: Mutex<Vec<(vk::DeviceMemory, u64)>> = Mutex::new(Vec::new());
static HAS_BACK: AtomicBool = AtomicBool::new(false);
/// Buffers destroyed, their time and the slowest (ns; SOTC_PERF).
pub static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub fn on() -> bool {
    crate::tune::get(crate::tune::ASYNC_DESTROY) != 0
}

/// Destroys `buf` (and frees `mem` unless null) on the `GPU-free` thread; the
/// GPU must be done with both. `blocks` (sparse memory bound to `buf`) come
/// back through `take_blocks` after.
pub fn destroy(buf: vk::Buffer, mem: vk::DeviceMemory, blocks: Vec<(vk::DeviceMemory, u64)>) {
    STARTED.call_once(|| {
        crate::thread::spawn_host("GPU-free", 1 << 20, Box::new(run)).expect("GPU-free thread");
    });
    QUEUE.lock().push(Job { buf, mem, blocks });
    CV.notify_one();
}

/// Sparse blocks whose buffers have been destroyed since the last call.
pub fn take_blocks(out: &mut Vec<(vk::DeviceMemory, u64)>) {
    if HAS_BACK.swap(false, Ordering::Acquire) {
        out.append(&mut BACK.lock());
    }
}

fn run() {
    crate::log::set_thread_name("GPU-free");
    loop {
        let jobs = {
            let mut q = QUEUE.lock();
            while q.is_empty() {
                CV.wait(&mut q);
            }
            std::mem::take(&mut *q)
        };
        for j in jobs {
            let t0 = std::time::Instant::now();
            super::life::destroyed(super::life::BUFFER, vk::Handle::as_raw(j.buf));
            unsafe { ctx().device.destroy_buffer(j.buf, None) };
            if j.mem != vk::DeviceMemory::null() {
                ctx().free(j.mem);
            }
            let ns = t0.elapsed().as_nanos() as u64;
            STATS[0].fetch_add(1, Ordering::Relaxed);
            STATS[1].fetch_add(ns, Ordering::Relaxed);
            STATS[2].fetch_max(ns, Ordering::Relaxed);
            if !j.blocks.is_empty() {
                BACK.lock().extend(j.blocks);
                HAS_BACK.store(true, Ordering::Release);
            }
        }
    }
}
