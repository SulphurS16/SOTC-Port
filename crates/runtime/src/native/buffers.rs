//! The engine's buffers as they are made and given back (its `CBuffer`, docs/native/BACKEND.md part B).
//! With `SOTC_NATIVE_CHECK=1` the contents of those that never change are checked again and again, to find who writes where it
//! shouldn't.

use super::patch::{own, rd};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::OnceLock;

// The engine's flags of a buffer.
const READ_BACK: u32 = 1;
const PER_FRAME: u32 = 2;
const WRITTEN: u32 = 4;
const ARGUMENTS: u32 = 0x20;
const BORROWED: u32 = 0x800;

own! {
    create(also): 0x8be60, fn(u64, u32, u32, u32, u32, u64, u64), create;
    release(also): 0x8bdb0, fn(u64), release;
}

/// Every buffer made, by its address, for `native peek` (while checking).
static ALL: Mutex<BTreeMap<u64, String>> = Mutex::new(BTreeMap::new());
pub fn whose(a: u64) -> Option<String> {
    ALL.lock().range(..=a).next_back().map(|(b, s)| format!("{:#x} after the beginning of {b:#x}: {s}", a - b))
}

struct Known {
    bytes: u64,
    kind: u32,
    sum: u64,
    name: String,
}
static KNOWN: Mutex<BTreeMap<u64, Known>> = Mutex::new(BTreeMap::new());

fn checking() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_NATIVE_CHECK").is_ok_and(|v| v == "1"))
}

fn sum(a: u64, n: u64) -> u64 {
    // SAFETY: a buffer of the game's, alive.
    let w = unsafe { std::slice::from_raw_parts(a as *const u64, n as usize / 8) };
    w.iter().fold(0x1234_5678u64, |h, v| (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(27))
}

extern "sysv64" fn create(buffer: u64, kind: u32, stride: u32, count: u32, flags: u32, data: u64, name: u64) {
    if let Some(f) = own::create() {
        f(buffer, kind, stride, count, flags, data, name);
    }
    if checking() {
        // SAFETY: as below.
        let v: [u32; 4] = unsafe { rd(buffer) };
        let a = v[0] as u64 | ((v[1] & 0xFFF) as u64) << 32;
        ALL.lock().insert(a, format!("kind {kind} {stride} x {count} flags {flags:#x} data {data:#x} from {:x?}", super::patch::callers(8)));
    }
    if checking() && flags & (READ_BACK | PER_FRAME | WRITTEN | ARGUMENTS | BORROWED) == 0 && data != 0 {
        // SAFETY: the engine's buffer, just made: its V#'s address, its memory.
        let a: u64 = unsafe { rd(buffer + 0x10) };
        let bytes = stride as u64 * count as u64;
        if a != 0 && bytes >= 64 {
            let name = if name == 0 { String::new() } else { unsafe { std::ffi::CStr::from_ptr(name as *const _) }.to_string_lossy().into_owned() };
            KNOWN.lock().insert(a, Known { bytes, kind, sum: sum(a, bytes), name });
        }
    }
}

extern "sysv64" fn release(buffer: u64) {
    if checking() {
        // SAFETY: the engine's buffer.
        KNOWN.lock().remove(&unsafe { rd::<u64>(buffer + 0x10) });
    }
    if let Some(f) = own::release() {
        f(buffer);
    }
}

/// Looks through the buffers that never change; once a frame, where asked for.
pub fn check(frame: u64) {
    if !checking() {
        return;
    }
    let mut l = KNOWN.lock();
    let wrong: Vec<u64> = l.iter().filter(|(a, k)| sum(**a, k.bytes) != k.sum).map(|(a, _)| *a).collect();
    for a in &wrong {
        let k = l.remove(a).unwrap();
        // SAFETY: as above.
        let w = unsafe { std::slice::from_raw_parts(*a as *const u32, k.bytes as usize / 4) };
        let zeros = w.iter().filter(|v| **v == 0).count();
        crate::warn!("native: frame {frame}: buffer {a:#x}+{:#x} (kind {}, {}) has changed: {zeros} of {} words are zero, begins {:x?}", k.bytes, k.kind, k.name, w.len(), &w[..w.len().min(8)]);
    }
    if frame % 60 == 0 {
        crate::info!("native: {} static buffers, {} MiB checked", l.len(), l.values().map(|k| k.bytes).sum::<u64>() >> 20);
    }
}
