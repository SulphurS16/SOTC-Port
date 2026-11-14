//! Vulkan objects' lifetimes checked against recorded work
//! (`SOTC_LIFE_CHECK=1`; off, the hooks cost one relaxed load): every buffer,
//! image and image view the renderers record is noted per command buffer,
//! moved to its batch at submission and forgotten when the batch completes.
//! An object destroyed while a batch uses it, an object used after it was
//! destroyed, a copy past a buffer's end and a batch using a sparse buffer's
//! block not bound when it is submitted are logged at once, with the call
//! sites -- whether or not the GPU happens to touch it in that moment.
//!
//! A GPU access to freed memory does not fault visibly here: the engine stops
//! and the driver resets it seconds later (the losses of 2026-11-01, STATUS
//! gap 7). The Khronos validation layer would see the same, but it is not on
//! this machine and costs far more. This covers what the losses need and no
//! more: no synchronization, no layouts, no state.

use ash::vk::{self, Handle};
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap};
use std::panic::Location;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub const BUFFER: u8 = 0;
pub const VIEW: u8 = 1;
pub const IMAGE: u8 = 2;
const NAMES: [&str; 3] = ["buffer", "image view", "image"];

static ON: AtomicBool = AtomicBool::new(false);
/// Problems found, uses noted, objects destroyed (`summary`).
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

type Site = &'static Location<'static>;
type Uses = HashMap<(u8, u64), Site>;

#[derive(Default)]
struct State {
    /// Command buffers being recorded: what they use, and where it was recorded.
    open: HashMap<u64, Uses>,
    /// Batches in flight, by number.
    flight: BTreeMap<u64, Uses>,
    /// Objects destroyed, and where.
    dead: HashMap<(u8, u64), Site>,
    /// Buffers' sizes.
    sizes: HashMap<u64, u64>,
    /// What cached descriptor sets hold (bound in later batches than written).
    sets: HashMap<u64, Vec<(u8, u64)>>,
    /// Command buffers in flight: their batches.
    cbs: HashMap<u64, u64>,
    /// Sparse buffers: block size and blocks bound, as submitted so far.
    sparse: HashMap<u64, (u64, Vec<u64>)>,
    /// What the open command buffers use of sparse buffers.
    ranges: HashMap<u64, Vec<(u64, u64, u64, Site)>>,
    /// `SOTC_LIFE_CHECK=2`: the check's own test is still to come.
    test: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

pub fn init() {
    if std::env::var("SOTC_LIFE_CHECK").is_ok_and(|v| v != "0") {
        *STATE.lock() = Some(State { test: std::env::var("SOTC_LIFE_CHECK").is_ok_and(|v| v == "2"), ..State::default() });
        ON.store(true, Ordering::Release);
        crate::warn!("life: object lifetimes checked against recorded work (SOTC_LIFE_CHECK)");
    }
}

#[inline]
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

fn problem(text: String) {
    let n = COUNTS[0].fetch_add(1, Ordering::Relaxed);
    if n < 200 || n.is_power_of_two() {
        crate::error!("life: {text}");
    }
}

fn with(f: impl FnOnce(&mut State)) {
    if let Some(s) = STATE.lock().as_mut() {
        f(s);
    }
}

/// `kind` object `h` exists now (`size`: a buffer's bytes).
pub fn created(kind: u8, h: u64, size: u64) {
    if !on() {
        return;
    }
    with(|s| {
        s.dead.remove(&(kind, h));
        if kind == BUFFER {
            s.sizes.insert(h, size);
        }
    });
}

/// Sparse buffer `buf`, of `blocks` blocks of `block` bytes, none bound.
pub fn sparse_created(buf: vk::Buffer, block: u64, blocks: u64) {
    if !on() {
        return;
    }
    with(|s| {
        s.sparse.insert(buf.as_raw(), (block, vec![0; blocks.div_ceil(64) as usize + 1]));
    });
}

/// Binds going to the queue ahead of the next batch submitted.
pub fn sparse_bound(binds: &[(vk::Buffer, Vec<vk::SparseMemoryBind>)]) {
    if !on() {
        return;
    }
    with(|s| {
        for (buf, v) in binds {
            let Some((block, bits)) = s.sparse.get_mut(&buf.as_raw()) else { continue };
            for b in v {
                let (i0, i1) = (b.resource_offset / *block, (b.resource_offset + b.size).div_ceil(*block));
                for i in i0..i1 {
                    let (w, m) = ((i / 64) as usize, 1u64 << (i % 64));
                    if w < bits.len() {
                        if b.memory == vk::DeviceMemory::null() {
                            bits[w] &= !m;
                        } else {
                            bits[w] |= m;
                        }
                    }
                }
            }
        }
    });
}

fn check_ranges(s: &mut State, seq: u64, v: Vec<(u64, u64, u64, Site)>) {
    for (h, off, size, at) in v {
        let Some((block, bits)) = s.sparse.get(&h) else { continue };
        let (i0, i1) = (off / block, (off + size.max(1) - 1) / block);
        if let Some(i) = (i0..=i1).find(|&i| bits.get((i / 64) as usize).is_none_or(|w| w >> (i % 64) & 1 == 0)) {
            problem(format!("batch {seq} uses {off:#x}+{size:#x} of sparse buffer {h:#x}, recorded at {at}: block {i} is not bound"));
        }
    }
}

fn note(s: &mut State, cb: u64, kind: u8, h: u64, at: Site) {
    if let Some(d) = s.dead.get(&(kind, h)) {
        problem(format!("{} {h:#x} recorded at {at} was destroyed at {d}", NAMES[kind as usize]));
    }
    s.open.entry(cb).or_default().entry((kind, h)).or_insert(at);
}

/// The commands of `cb` use `kind` object `h`.
#[track_caller]
pub fn used(cb: vk::CommandBuffer, kind: u8, h: u64) {
    if h == 0 || !on() {
        return;
    }
    let at = Location::caller();
    COUNTS[1].fetch_add(1, Ordering::Relaxed);
    with(|s| note(s, cb.as_raw(), kind, h, at));
}

/// `cb` uses [off, off+size) of `buf` (`vk::WHOLE_SIZE`: the rest of it).
#[track_caller]
pub fn used_range(cb: vk::CommandBuffer, buf: vk::Buffer, off: u64, size: u64) {
    let h = buf.as_raw();
    if h == 0 || !on() {
        return;
    }
    let at = Location::caller();
    COUNTS[1].fetch_add(1, Ordering::Relaxed);
    with(|s| {
        note(s, cb.as_raw(), BUFFER, h, at);
        if let Some(&n) = s.sizes.get(&h) {
            if size != vk::WHOLE_SIZE && off.saturating_add(size) > n {
                problem(format!("buffer {h:#x} of {n:#x} bytes used at {off:#x}+{size:#x}, past its end, recorded at {at}"));
            }
        }
        if size != vk::WHOLE_SIZE && size != 0 && s.sparse.contains_key(&h) {
            s.ranges.entry(cb.as_raw()).or_default().push((h, off, size, at));
        }
    });
}

/// What the descriptor writes `w` refer to.
fn written(w: &[vk::WriteDescriptorSet<'_>]) -> Vec<(u8, u64)> {
    let mut v = Vec::new();
    for d in w {
        if !d.p_buffer_info.is_null() {
            for b in unsafe { std::slice::from_raw_parts(d.p_buffer_info, d.descriptor_count as usize) } {
                v.push((BUFFER, b.buffer.as_raw()));
            }
        }
        if !d.p_image_info.is_null() {
            for i in unsafe { std::slice::from_raw_parts(d.p_image_info, d.descriptor_count as usize) } {
                v.push((VIEW, i.image_view.as_raw()));
            }
        }
    }
    v
}

/// Descriptor writes of `cb`'s batch (their sets live in its pool).
#[track_caller]
pub fn writes(cb: vk::CommandBuffer, w: &[vk::WriteDescriptorSet<'_>]) {
    if !on() {
        return;
    }
    let at = Location::caller();
    let v = written(w);
    with(|s| {
        // (A set handle written here is a batch's own set: one a freed kept
        // set had held comes back with other contents -- its old entry would
        // have `bound` blame this set for the old set's buffers, as a "used
        // after destruction" of a page-copy set did, run 20261112-225840.)
        for d in w {
            s.sets.remove(&d.dst_set.as_raw());
        }
        for (k, h) in v {
            if h != 0 {
                note(s, cb.as_raw(), k, h, at);
            }
        }
    });
}

/// Descriptor writes of a set kept for later batches: `bound` notes them
/// each time. (Sets of a batch's pool are not entered: their handles come
/// back with other contents.)
pub fn kept(w: &[vk::WriteDescriptorSet<'_>]) {
    if !on() {
        return;
    }
    let v = written(w);
    with(|s| {
        if let Some(d) = w.first() {
            s.sets.insert(d.dst_set.as_raw(), v);
        }
    });
}

/// `cb` binds descriptor set `set`.
#[track_caller]
pub fn bound(cb: vk::CommandBuffer, set: vk::DescriptorSet) {
    if !on() {
        return;
    }
    let at = Location::caller();
    with(|s| {
        if let Some(held) = s.sets.get(&set.as_raw()).cloned() {
            for (k, h) in held {
                if h != 0 {
                    note(s, cb.as_raw(), k, h, at);
                }
            }
        }
    });
}

/// The command buffers `cmds` go to the GPU as batch `seq`.
pub fn submitted(seq: u64, cmds: &[vk::CommandBuffer]) {
    if !on() {
        return;
    }
    with(|s| {
        let mut all = Uses::new();
        for c in cmds {
            if let Some(u) = s.open.remove(&c.as_raw()) {
                all.extend(u);
            }
            if let Some(v) = s.ranges.remove(&c.as_raw()) {
                check_ranges(s, seq, v);
            }
            s.cbs.insert(c.as_raw(), seq);
        }
        // (`SOTC_LIFE_CHECK=2`: an object of this batch reported as destroyed,
        // nothing done to it: the checks' own proof. It is reported here, and
        // as used after its destruction in the next batch using it.)
        if s.test && all.len() > 8 {
            s.test = false;
            if let Some((&k, _)) = all.iter().find(|(k, _)| k.0 == BUFFER) {
                problem(format!("test: {} {:#x} of batch {seq} reported as destroyed", NAMES[k.0 as usize], k.1));
                s.dead.insert(k, Location::caller());
            }
        }
        s.flight.insert(seq, all);
    });
}

/// `cb` was reset without being submitted (or its work is over).
pub fn reset(cb: vk::CommandBuffer) {
    if !on() {
        return;
    }
    with(|s| {
        if let Some(seq) = s.cbs.get(&cb.as_raw()) {
            problem(format!("command buffer {:#x} reset while batch {seq} in flight runs it", cb.as_raw()));
        }
        s.open.remove(&cb.as_raw());
        s.ranges.remove(&cb.as_raw());
    });
}

/// Batches up to `seq` have completed.
pub fn done(seq: u64) {
    if !on() {
        return;
    }
    with(|s| {
        while s.flight.first_key_value().is_some_and(|(&k, _)| k <= seq) {
            s.flight.pop_first();
        }
        s.cbs.retain(|_, b| *b > seq);
    });
}

/// `kind` object `h` is being destroyed.
#[track_caller]
pub fn destroyed(kind: u8, h: u64) {
    if kind == BUFFER && h != 0 {
        super::sparsecheck::buffer_destroyed(h);
    }
    if h == 0 || !on() {
        return;
    }
    let at = Location::caller();
    COUNTS[2].fetch_add(1, Ordering::Relaxed);
    with(|s| {
        // (Its handle may come back as an ordinary buffer: three "not bound"
        // reports of tile maps, run 20261106-145448, were that.)
        if kind == BUFFER {
            s.sparse.remove(&h);
        }
        let name = NAMES[kind as usize];
        for (seq, u) in s.flight.iter() {
            if let Some(site) = u.get(&(kind, h)) {
                problem(format!("{name} {h:#x} destroyed at {at} [{}] while batch {seq} in flight uses it (recorded at {site})", crate::log::thread_name()));
            }
        }
        for (cb, u) in s.open.iter() {
            if let Some(site) = u.get(&(kind, h)) {
                problem(format!("{name} {h:#x} destroyed at {at} [{}] while command buffer {cb:#x} being recorded uses it (recorded at {site})", crate::log::thread_name()));
            }
        }
        s.dead.insert((kind, h), at);
        if kind == BUFFER {
            s.sizes.remove(&h);
        }
    });
}

/// Work outside the recorded batches (a readback's copy) uses `kind` object `h`.
#[track_caller]
pub fn alive(kind: u8, h: u64, what: &str) {
    if h == 0 || !on() {
        return;
    }
    let at = Location::caller();
    with(|s| {
        if let Some(d) = s.dead.get(&(kind, h)) {
            problem(format!("{what}: {} {h:#x} used at {at} was destroyed at {d}", NAMES[kind as usize]));
        }
    });
}

/// One line for the reports.
pub fn summary() -> String {
    let (open, flight) = STATE.lock().as_ref().map_or((0, 0), |s| (s.open.len(), s.flight.len()));
    format!(
        "life: {} problems; {} uses noted, {} objects destroyed; {open} command buffers open, {flight} batches in flight",
        COUNTS[0].load(Ordering::Relaxed),
        COUNTS[1].load(Ordering::Relaxed),
        COUNTS[2].load(Ordering::Relaxed)
    )
}
