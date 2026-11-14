//! `SOTC_SPARSE_CHECK=1`: the ownership of the memory bound to sparse
//! buffers (the mirror windows), checked at every bind, unbind, buffer
//! destruction and memory free -- a block of memory bound at two places at
//! once, memory freed while still bound, an unbind of a range bound to
//! nothing are logged ("sparse check:"). Device losses of 2026-11-14 under
//! mirror-block churn stopped in different places each time (prologue
//! copies, a dispatch, a batch's first command): what such a corruption of
//! the bindings would look like. Off: one relaxed load per call.

use ash::vk;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// The granularity bindings are tracked at (the mirror windows' block).
const BLOCK: u64 = 64 << 10;

#[derive(Default)]
struct State {
    /// (memory, offset in it) -> (buffer, offset in it).
    owner: HashMap<(u64, u64), (u64, u64)>,
    /// (buffer, offset in it) -> (memory, offset in it).
    at: HashMap<(u64, u64), (u64, u64)>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static ON: AtomicU8 = AtomicU8::new(0);
/// Problems found (logged: the first 32).
pub static PROBLEMS: AtomicU64 = AtomicU64::new(0);

pub fn on() -> bool {
    match ON.load(Ordering::Relaxed) {
        0 => {
            let v = std::env::var("SOTC_SPARSE_CHECK").is_ok_and(|v| v != "0");
            ON.store(if v { 2 } else { 1 }, Ordering::Relaxed);
            if v {
                crate::warn!("sparse check: the memory bound to sparse buffers checked at every bind, unbind and free (SOTC_SPARSE_CHECK)");
            }
            v
        }
        v => v == 2,
    }
}

fn problem(msg: String) {
    if PROBLEMS.fetch_add(1, Ordering::Relaxed) < 32 {
        crate::error!("sparse check: {msg}");
    }
}

/// Binds handed to the queue (after the call succeeded).
pub fn binds(binds: &[(vk::Buffer, Vec<vk::SparseMemoryBind>)]) {
    if !on() {
        return;
    }
    let mut g = STATE.lock();
    let s = g.get_or_insert_with(State::default);
    for (buf, v) in binds {
        let buf = vk::Handle::as_raw(*buf);
        for b in v {
            let n = b.size.div_ceil(BLOCK);
            for i in 0..n {
                let ro = b.resource_offset + i * BLOCK;
                // (What was bound there goes either way.)
                let old = s.at.remove(&(buf, ro));
                if let Some(m) = old {
                    s.owner.remove(&m);
                }
                if b.memory == vk::DeviceMemory::null() {
                    if old.is_none() {
                        problem(format!("unbind of buffer {buf:#x}+{ro:#x}, bound to nothing"));
                    }
                    continue;
                }
                let m = (vk::Handle::as_raw(b.memory), b.memory_offset + i * BLOCK);
                if let Some(&(ob, oo)) = s.owner.get(&m) {
                    problem(format!("memory {:#x}+{:#x} bound to buffer {buf:#x}+{ro:#x} while bound to buffer {ob:#x}+{oo:#x}", m.0, m.1));
                }
                s.owner.insert(m, (buf, ro));
                s.at.insert((buf, ro), m);
            }
        }
    }
}

/// A buffer destroyed: its bindings go with it.
pub fn buffer_destroyed(buf: u64) {
    if !on() {
        return;
    }
    let mut g = STATE.lock();
    let Some(s) = g.as_mut() else { return };
    let gone: Vec<(u64, u64)> = s.at.keys().filter(|k| k.0 == buf).copied().collect();
    for k in gone {
        if let Some(m) = s.at.remove(&k) {
            s.owner.remove(&m);
        }
    }
}

/// Memory freed: none of it may be bound any more.
pub fn memory_freed(mem: u64) {
    if !on() {
        return;
    }
    let g = STATE.lock();
    let Some(s) = g.as_ref() else { return };
    let still: Vec<(u64, u64, u64)> = s.owner.iter().filter(|(k, _)| k.0 == mem).map(|(k, v)| (k.1, v.0, v.1)).take(4).collect();
    if !still.is_empty() {
        problem(format!("memory {mem:#x} freed while bound: {}", still.iter().map(|(o, b, ro)| format!("+{o:#x} to buffer {b:#x}+{ro:#x}")).collect::<Vec<_>>().join(", ")));
    }
}

/// Report text (the per-second line).
pub fn report() -> Option<String> {
    if !on() {
        return None;
    }
    let g = STATE.lock();
    let n = g.as_ref().map_or(0, |s| s.owner.len());
    Some(format!("sparse check: {} blocks bound, {} problems", n, PROBLEMS.load(Ordering::Relaxed)))
}
