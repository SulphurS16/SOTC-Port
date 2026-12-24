//! What casts shadows, and what of it rays can know: draws that lay down depth alone, by a vertex program that puts plain corners into the world by three rows of
//! four numbers and does nothing else to them (`PLAIN`).
//!
//! While rays make the sun's shadows, they are asked about those; all else (leaves with holes, grass, fur, what sways in its program) stays with the sun's maps.
//! The maps themselves must stay whole: the fog, the particles and the water look things up in them. So behind each pass into one of them comes a second one with
//! only what rays don't know, into maps of the same kind (`OTHER`), and the engine's lookup is shown these (`native::rays`).

use crate::programs::Stand;
use crate::textures::Texture;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};

/// Vertex programs that do no more than that, by what they do (`shaders::sameness`, `Does::position`): the materials' own (6,256 programs of the game's), read 2026-12-24.
/// The first registers lead to the mesh's table: [0] a block with the V#s of its indices (+0) and corners (+0x10, three floats each), [0x10] one with the V# of the
/// instances' records (+0x10; 128 bytes each, their rows first).
pub const PLAIN: [u64; 1] = [0x4716_cbc5_be0b_5548];
pub fn plain(s: &Stand) -> bool {
    PLAIN.contains(&s.position)
}

/// Such a draw, by the game's addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Caster {
    pub corners: u64,
    pub step: u32,
    pub room: u32,
    pub indices: u64,
    pub wide: bool,
    pub count: u32,
    pub rows: Rows,
}
/// Where a thing's three rows are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rows {
    At(u64),
    /// Number so many of the list whose V# lies there, where only the card reads it: brought there by the engine's own program.
    Of(u64, u32),
}
/// The list of a mesh's instances: where it is and how far apart they are, or where its V# lies.
#[derive(Clone, Copy, Debug)]
pub enum List {
    At(u64, u64),
    By(u64),
}
impl List {
    pub fn rows(self, i: u32) -> Rows {
        match self {
            List::At(a, step) => Rows::At(a + i as u64 * step),
            List::By(v) => Rows::Of(v, i),
        }
    }
}
fn read_v(core: &crate::Core, at: u64) -> Option<[u32; 4]> {
    let mut w = [0; 4];
    for (k, x) in w.iter_mut().enumerate() {
        *x = core.space.read(at + 4 * k as u64)?;
    }
    Some(w)
}
fn pointer(core: &crate::Core, at: u64) -> Option<u64> {
    Some(core.space.read(at)? as u64 | ((core.space.read(at + 4)? & 0xFFFF) as u64) << 32)
}
/// Where a mesh's table leads: its corners (address, step, how many) and its instances' records.
pub fn table(core: &crate::Core, table: u64) -> Option<([u64; 3], List)> {
    let (mesh, things) = (pointer(core, table)?, pointer(core, table + 0x10)?);
    let base = |v: &[u32; 4]| v[0] as u64 | ((v[1] & 0xFFF) as u64) << 32;
    let step = |v: &[u32; 4]| (v[1] >> 16 & 0x3FFF) as u64;
    let c = read_v(core, mesh + 0x10)?;
    // (Three floats: data format 13, number format 7.)
    if c[3] >> 15 & 0xF != 13 || c[3] >> 12 & 7 != 7 || step(&c) < 12 {
        return None;
    }
    let c = [base(&c), step(&c), c[2] as u64];
    match read_v(core, things + 0x10) {
        Some(t) => (step(&t) >= 48).then_some((c, List::At(base(&t), step(&t)))),
        None => core.space.find(things + 0x10).map(|_| (c, List::By(things + 0x10))),
    }
}

/// Why a draw that should be known isn't: the first few times.
pub fn untold(why: impl FnOnce() -> String) {
    static N: AtomicU32 = AtomicU32::new(0);
    if N.fetch_add(1, Relaxed) < 6 {
        gpu::say(1, &format!("rays don't know a draw of plain corners: {}", why()));
    }
}

/// Whether draws are looked at at all, and whether the sun's maps get their second set in the frames recorded now.
pub static ON: AtomicBool = AtomicBool::new(false);
pub static SPLIT: AtomicBool = AtomicBool::new(false);
/// The sun's maps as the engine draws to them, and the second set.
pub static OTHER: Mutex<Option<(Arc<Texture>, Arc<Texture>)>> = Mutex::new(None);
pub fn is_sun(name: &str) -> bool {
    name.trim_start_matches("a view of ").starts_with("kRTT_CascadedShadow")
}

/// Which frame is being recorded (the caller counts), and what of it rays can know.
pub static EPOCH: AtomicU64 = AtomicU64::new(1);
static SEEN: [Mutex<(u64, Vec<Caster>)>; 4] = [const { Mutex::new((0, Vec::new())) }; 4];
pub fn note(c: Caster) {
    let e = EPOCH.load(Acquire);
    let mut l = SEEN[e as usize % 4].lock();
    if l.0 != e {
        *l = (e, Vec::new());
    }
    l.1.push(c);
}
/// All of a frame's, once each.
pub fn of_frame(e: u64) -> Vec<Caster> {
    let mut l = SEEN[e as usize % 4].lock();
    if l.0 != e {
        return Vec::new();
    }
    let l = std::mem::take(&mut l.1);
    let mut seen = std::collections::HashSet::with_capacity(l.len());
    l.into_iter().filter(|c| seen.insert(*c)).collect()
}

/// (`native casters`) so many frames more are counted.
pub static TELL: AtomicU32 = AtomicU32::new(0);
type Counts = HashMap<(String, u64, String, &'static str), (u32, u64)>;
static COUNTS: Mutex<Option<Counts>> = Mutex::new(None);

pub fn count(to: &str, stand: Option<&'static Stand>, name: impl Fn() -> String, how: &'static str, triangles: u64) {
    let k = (to.to_string(), stand.map_or(0, |s| s.position), if stand.is_some_and(|s| PLAIN.contains(&s.position)) { "plain".into() } else { name() }, how);
    let mut g = COUNTS.lock();
    let e = g.get_or_insert_with(HashMap::new).entry(k).or_default();
    e.0 += 1;
    e.1 += triangles;
}
/// In words, those with the most first.
pub fn told() -> Vec<String> {
    let g = COUNTS.lock().take().unwrap_or_default();
    let mut l: Vec<_> = g.into_iter().collect();
    l.sort_by(|a, b| a.0.0.cmp(&b.0.0).then(b.1.1.cmp(&a.1.1)).then(b.1.0.cmp(&a.1.0)));
    l.into_iter().map(|((to, position, name, how), (n, t))| format!("{to}: {n:4} {how} of {t:8} triangles, place {position:016x} {name}")).collect()
}
pub fn telling() -> bool {
    TELL.load(Relaxed) > 0
}
