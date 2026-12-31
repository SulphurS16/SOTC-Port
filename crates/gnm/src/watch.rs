//! What a chosen program is given the next time it runs: its user registers and the memory they lead to (`native watch HASH`).

use crate::Core;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::*};

static LEFT: AtomicU32 = AtomicU32::new(0);
static WANTED: Mutex<(String, u32, Option<u32>)> = Mutex::new((String::new(), 0, None));

/// Watches the next runs of programs whose name has `name` in it; `words`: how much of each table to show; `only`: the run to
/// show, counted from the first.
pub fn ask(name: &str, runs: u32, words: u32) {
    *WANTED.lock() = (name.to_string(), words, None);
    LEFT.store(runs, Release);
}

/// A program run with probes for one frame, and where they stand.
pub struct Probe {
    pub name: String,
    pub at: Vec<(u32, Option<u16>)>,
    /// Only lanes whose vector registers hold these values (`Variant::probe_lanes`).
    pub lanes: Vec<(u16, u32)>,
    /// Registers given values before places (`Variant::probe_sets`).
    pub sets: Vec<(u32, u16, u32)>,
    pipeline: std::sync::OnceLock<Option<gpu::Pipeline>>,
    /// A vertex program's translation with the probes, for the draws' pipelines (`vertex_probed`).
    vertex: std::sync::OnceLock<Option<gpu::Module>>,
}
static PROBE: Mutex<Option<&'static Probe>> = Mutex::new(None);

/// The watched draws (`context::WATCHED`, those with arguments in memory) whose numbers were asked for (`gpu::Gpu::numbers`), with the question that counts
/// the samples they left, since these were last taken.
pub static NUMBERED: Mutex<Vec<(u32, u32)>> = Mutex::new(Vec::new());
pub static PROBING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Runs compute programs whose name has `name` in it with probes from now on (empty: stops). `at`: places, each with a register
/// to keep; `lanes`: only lanes whose vector registers hold these values.
pub fn probe(core: &Core, name: &str, at: Vec<(u32, Option<u16>)>, lanes: Vec<(u16, u32)>, sets: Vec<(u32, u16, u32)>) {
    // SAFETY: the probes' buffer, mapped.
    unsafe { std::ptr::write_bytes(core.space.probes.ptr(), 0, core.space.probes.size as usize) };
    let on = !name.is_empty();
    TURN.fetch_add(on as u8, std::sync::atomic::Ordering::Relaxed);
    *PROBE.lock() = on.then(|| &*Box::leak(Box::new(Probe { name: name.to_string(), at, lanes, sets, pipeline: Default::default(), vertex: Default::default() })));
    PROBING.store(on, Release);
}
/// The pipeline with probes of a program that is probed now.
pub fn probed(core: &Core, p: &crate::programs::Program) -> Option<&'static gpu::Pipeline> {
    let x = (*PROBE.lock())?;
    if !p.name.contains(&x.name) {
        return None;
    }
    x.pipeline.get_or_init(|| core.programs.with_probes(p, &x.at, &x.lanes, &x.sets).map_err(|e| gpu::say(2, &format!("probes: {e}"))).ok()).as_ref()
}
static TURN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
/// Which probe it is, of 64.
pub fn turn() -> u8 {
    TURN.load(std::sync::atomic::Ordering::Relaxed) % 64
}
/// Whether a vertex program is probed now (its draws then get pipelines of their own: `Key::again` bit 2).
pub fn vertex_probing(p: &crate::programs::Program) -> bool {
    PROBING.load(std::sync::atomic::Ordering::Relaxed) && (*PROBE.lock()).is_some_and(|x| p.name.contains(&x.name))
}
/// The module with probes of a vertex program that is probed now.
pub fn vertex_probed(programs: &crate::programs::Programs, p: &crate::programs::Program) -> Option<&'static gpu::Module> {
    let x = (*PROBE.lock())?;
    if !p.name.contains(&x.name) {
        return None;
    }
    x.vertex.get_or_init(|| programs.vertex_with_probes(p, &x.at, &x.lanes, &x.sets).map_err(|e| gpu::say(2, &format!("probes: {e}"))).ok()).as_ref()
}

/// What the probes counted and kept since.
pub fn probes(core: &Core) -> Vec<String> {
    let Some(x) = *PROBE.lock() else { return vec![] };
    // SAFETY: the probes' buffer, mapped; the card writes whole words.
    let w = |i: usize| unsafe { (core.space.probes.ptr() as *const u32).add(i).read_volatile() };
    x.at.iter()
        .enumerate()
        .map(|(i, (pc, r))| {
            let v = w(2 * i + 1);
            format!("{pc:#06x}: {} lanes{}", w(2 * i), r.map_or(String::new(), |r| format!(", {}{} = {v:#x} = {}", if r >= 512 { "largest |v" } else if r >= 256 { "v" } else { "s" }, r % 256, f32::from_bits(v))))
        })
        .collect()
}

/// Who followed addresses of windows without memory (`SOTC_NULLS`): the upper half of the program's name, the instruction, the address's upper half and the lowest and highest of the lower ones, how often.
pub fn nulls(core: &Core) -> Vec<String> {
    // SAFETY: the probes' buffer, mapped; the card writes whole words.
    let w = |i: usize| unsafe { (core.space.probes.ptr() as *const u32).add(i).read_volatile() };
    let mut out: Vec<String> = (0..2047).map(|i| i * 8).filter(|i| w(i + 5) != 0).map(|i| format!("{:08x} at {:#06x}: {:#x}:{:08x} to {:08x}, {} times", w(i), w(i + 1), w(i + 2), !w(i + 3), w(i + 4), w(i + 5))).collect();
    out.sort();
    out.insert(0, format!("the windows with memory: {:x}", core.space.there()));
    // SAFETY: as above.
    unsafe { std::ptr::write_bytes(core.space.probes.ptr(), 0, core.space.probes.size as usize) };
    out
}

#[inline]
pub fn on() -> bool {
    LEFT.load(Relaxed) > 0
}

fn line(a: u64, at: u32, w: &[u32]) -> String {
    let f = |v: u32| {
        let x = f32::from_bits(v);
        if v == 0 { "0".into() } else if x.is_finite() && (1e-6..1e9).contains(&x.abs()) { format!("{x}({v:x})") } else { format!("{v:#x}") }
    };
    format!("  {a:#x}+{at:#05x}: {}", w.iter().map(|v| f(*v)).collect::<Vec<_>>().join("  "))
}

/// The tables watched draws were given, to be read again when the frame is whole (`again`).
static SEEN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The watched draws' tables as they stand now, when the game hands the frame over: whether the game wrote more into them after
/// the draw (what the card is given is copied then).
pub fn again(core: &Core) {
    let seen = std::mem::take(&mut *SEEN.lock());
    for a in seen {
        let w: Vec<u32> = (0..16u64).map_while(|i| core.space.read(a + i * 4)).collect();
        gpu::say(0, &format!("watch: at the flip {}", line(a, 0, &w)));
    }
}

/// How many more views' blocks are to be kept (`native views N`), and those kept: the part of the frame, the block's address, its words.
pub static VIEWS_LEFT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
pub static VIEWS: Mutex<Vec<(String, u64, Vec<u32>)>> = Mutex::new(Vec::new());
/// A view's block copied to where the card's programs find it (the game's SetViewParams): 0x2C0 words from there.
pub fn view(core: &Core, part: String, from: u64) {
    if VIEWS_LEFT.fetch_update(AcqRel, Acquire, |n| n.checked_sub(1)).is_ok() {
        let mut w: Vec<u32> = (0..0x2C0u64).map(|i| core.space.read(from + 4 * i).unwrap_or(0)).collect();
        // (Behind it the first lights of the frame's list, +0xAE0: 48 of 288 bytes.)
        let lights = w[0x2B8] as u64 | ((w[0x2B9] & 0xFFF) as u64) << 32;
        w.extend((0..48 * 72u64).map_while(|i| core.space.read(lights + 4 * i)));
        VIEWS.lock().push((part, from, w));
    }
}

/// Whether a program is watched now.
pub fn wanted(name: &str) -> bool {
    on() && name.contains(WANTED.lock().0.as_str())
}

/// Says what a program is given, if it is watched.
pub fn say(core: &Core, what: &str, name: &str, user: &[u32]) {
    let (wanted, words, _) = &*WANTED.lock();
    if !name.contains(wanted.as_str()) {
        return;
    }
    LEFT.fetch_sub(1, AcqRel);
    gpu::say(0, &format!("watch: {what} {name}: registers {user:x?}"));
    if user.len() >= 2 {
        SEEN.lock().push(user[0] as u64 | (user[1] as u64) << 32);
    }
    let mut seen = vec![];
    // Pointers in the registers, then those in what they lead to.
    // (Descriptions of buffers have how far apart their items lie above the address.)
    let to = |c: &[u32]| c[0] as u64 | (c[1] as u64 & 0xFFF) << 32;
    let mut next: Vec<(u64, u32)> = user.chunks(2).filter(|c| c.len() == 2).map(|c| (to(c), 0)).collect();
    while let Some((a, depth)) = next.pop() {
        if a & 3 != 0 || a < 1 << 32 || seen.contains(&a) || core.space.read(a).is_none() {
            continue;
        }
        seen.push(a);
        let n = if depth == 0 { 32.max(*words) } else { *words };
        let w: Vec<u32> = (0..n as u64).map_while(|i| core.space.read(a + i * 4)).collect();
        gpu::say(0, &format!("watch: at {a:#x} ({depth} steps away)"));
        for (i, c) in w.chunks(8).enumerate() {
            if c.iter().any(|v| *v != 0) {
                gpu::say(0, &line(a, i as u32 * 32, c));
            }
        }
        if depth == 0 {
            next.extend(w.chunks(2).take(16).filter(|c| c.len() == 2).map(|c| (to(c), depth + 1)));
        }
    }
}

/// Commands to run just before the next pass whose draw has a chosen pixel program (`native before HASH NAME`: a picture of a
/// target as that draw finds it). Outside any pass, in the order of the passes.
pub type Before = Box<dyn Fn(&mut gpu::Commands) + Send + Sync>;
static BEFORE: Mutex<Option<(String, Before)>> = Mutex::new(None);
static ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn before(name: &str, f: Before) {
    *BEFORE.lock() = Some((name.to_string(), f));
    ARMED.store(true, Release);
}

/// The commands asked for before a pass drawn with that program, once.
pub fn take_before(name: &str) -> Option<Before> {
    if !ARMED.load(Acquire) {
        return None;
    }
    let mut g = BEFORE.lock();
    if g.as_ref().is_some_and(|x| name.contains(&x.0)) {
        ARMED.store(false, Release);
        return g.take().map(|x| x.1);
    }
    None
}

// --- Where the card's writes don't last -------------------------------------------------------------------------------------------

/// Steps that wrote into memory whose copy on the card is made anew page by page from the processor's (`Space::patchy`): by program and place, up
/// to where, how often.
static ASTRAY: Mutex<std::collections::BTreeMap<(u64, u64), (u64, u64)>> = Mutex::new(std::collections::BTreeMap::new());

/// Noted, and said the first time. The grass's table was lost that way until 2026-12-23: right for two frames after it was made, then nothing, and
/// the plants stayed behind where the camera had been then.
pub fn astray(program: u64, from: u64, to: u64) {
    let mut l = ASTRAY.lock();
    if l.len() > 4096 {
        return;
    }
    let x = l.entry((program, from)).or_insert((to, 0));
    (x.0, x.1) = (x.0.max(to), x.1 + 1);
    if x.1 == 1 {
        gpu::say(1, &format!("the card writes where its memory is made anew from the processor's: a program {program:016x} at {from:#x}, {} bytes", to - from));
    }
}
/// (`native astray`) all of them: where, and what there is to say.
pub fn strays() -> Vec<(u64, String)> {
    ASTRAY.lock().iter().map(|((p, a), (to, n))| (*a, format!("{p:016x} at {a:#x}, {} bytes, {n} times", to - a))).collect()
}
