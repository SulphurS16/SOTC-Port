//! The static world: the sections the engine builds out of models that never move (docs/native/BACKEND.md; its "XPR"), drawn
//! in whole passes.
//!
//! The engine has the card cull every fragment (a mesh's part in one place, with one material) for every view, waits in the
//! middle of the frame until it has the answer, a bit for each, and then records a draw for each bit. Here the card's answer
//! stays with the card: a program of ours (`programs/gather.comp`) puts each visible fragment's draw into the list of its
//! bucket, all that share programs and state; the processor only records one call for each bucket ("as many as there are").
//! What tells the draws of a bucket apart, the table of their resources, their programs fetch by the draw's number
//! (`shaders::Variant::record`).

use super::calls::{self, of};
use super::own::{COMPACT, GATHER, GATHERS, address};
use super::patch::{base, own, rd, wr};
use super::core;
use gnm::shaders::{How, Touch};
use gnm::context::{Counted, GeneratedPass, Lists, Prepared};
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::*};

own! {
    section_made(also): 0x19aad0, fn(u64, u64, u64, u64), section_made;
    section_gone(also): 0x19a950, fn(u64), section_gone;
    cull_main(also): 0x19b760, fn(u64, u64, u64, u64), cull_main;
    cull_shadow(also): 0x19c1a0, fn(f32, u64, u64, u32, u64, u64, u32), cull_shadow;
    main_views(also): 0xc6f70, fn(u64), main_views;
    shadow_views(also): 0xc6bd0, fn(u64), shadow_views;
    draw_pass: 0x11d7a0, fn(u64, u64, u64, u64), draw_pass;
}

// Of a section: its data, its number among those there can be.
const DATA: u64 = 0x18;
const NUMBER: u64 = 0x148;
// Of its data: each fragment's arguments and tables of resources, the processor's lists, how many of what.
const TABLES: u64 = 0x38;
const ARGUMENTS: u64 = 0x40;
const LISTS: u64 = 0x50;
const GROUPS: u64 = 0x60;
const FRAGMENTS: u64 = 0x64;
// Of the job's parameters: what the frame made visible, the render settings' globals, the frame's labels, the technique.
const VISIBLE: u64 = 0x38;
const LABELS: u64 = 0xE8;
const TECHNIQUE: u64 = 0xF4;

/// The kinds of passes a fragment says by bits whether it takes part in, and which of a material's programs each draws with.
/// 0 shadows, 1 depth, 2 and 3 colours (light baked into vertices, or by probes), 4, 5 and 7 the same for what fades in or out
/// (depth, depth inverted, shadows).
const KINDS: usize = 8;
const TECHNIQUES: [Option<u32>; KINDS] = [Some(0), Some(1), Some(2), Some(4), Some(10), Some(12), None, Some(13)];
/// Passes: 0 to 3 shadows of the sun, 4 to 7 of what fades, 8 to 15 the same for other lights, then the main view's.
const PASSES: usize = 0x16;

/// What a bucket's draws share.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct State {
    programs: [usize; 2],
    stages: u32,
    blend: [u32; 2],
    /// How the material chooses its states: raster, the two special cases of blending.
    choice: [u32; 3],
    /// Colour passes: the mark in the stencil.
    stencil: u8,
    /// Which buffer the indices lie in (the upper half of its address), and how wide they are.
    indices: u32,
    wide: bool,
    /// The formats the mesh's vertices have for the vertex program, by the number of their set (`gnm::programs::Programs::formats`): a bucket has one pipeline.
    formats: u16,
    /// Drawn for its depth alone, with the program that stands in for all that place their vertices alike (`Programs::depth_alone`): what the materials would
    /// draw with doesn't tell buckets apart then.
    alone: bool,
}

/// (Never freed: there are some hundred kinds of state in the whole game.)
struct Bucket {
    state: State,
    /// The materials drawn in it, by the section they belong to: any of them sets its state; and a table of resources each.
    materials: Mutex<Vec<(u64, u64, u64)>>,
    /// For each pass what its draws need, and under which circumstances that holds.
    prepared: [Mutex<Option<(u64, Prepared)>>; PASSES],
    /// For each pass how often that was worked out (the templates of commands the card makes itself are written from it
    /// when the frame's buckets are planned, `plan`, and hold if it wasn't worked out anew since).
    generation: [AtomicU64; PASSES],
}

#[derive(Default)]
struct Kind {
    numbers: HashMap<State, u32>,
    buckets: Vec<&'static Bucket>,
}

struct Section {
    fragments: u32,
    /// For the card: the fragments, and for each kind the bucket of each group of fragments of one mesh.
    records: u64,
    buckets: [u64; KINDS],
    /// For each kind: buckets and how many fragments they have.
    shares: [Vec<(u32, u32)>; KINDS],
    /// For each kind: buckets and a box around their fragments in the world (least x, y, z, most x, y, z), from the boxes the
    /// game's culling tests (the section's data +0x30, 64 bytes a fragment: three half axes and the centre as rows of a 3x4).
    boxes: [Vec<(u32, [f32; 6])>; KINDS],
    /// For rays (while they are asked, `native::rays`): each fragment's mesh and rows, and the meshes' numbers.
    pieces: u64,
    meshes: Vec<u32>,
}

/// Buckets whose box lies outside a pass's planes in every section culled for it left out (`native buckets cpu|card`): they
/// can draw nothing there. (The same draws in every pass at the plain and four fights, the game standing still, `tools/run/buckets.py`,
/// 2026-12-23: 982 buckets to 459, 2,019 to 687; 0.1 ms a frame.)
pub static CPU_BUCKETS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// The planes each pass was culled with in this frame (the game's lists; outside is where a plane's distance is positive).
static PLANES: Mutex<Vec<Vec<[f32; 4]>>> = Mutex::new(Vec::new());

/// Whether a box (least, most) lies wholly outside one of the planes, with room to spare.
fn outside(planes: &[[f32; 4]], b: &[f32; 6]) -> bool {
    let c = [(b[0] + b[3]) * 0.5, (b[1] + b[4]) * 0.5, (b[2] + b[5]) * 0.5];
    let e = [(b[3] - b[0]) * 0.5, (b[4] - b[1]) * 0.5, (b[5] - b[2]) * 0.5];
    planes.iter().any(|p| {
        let d = p[0] * c[0] + p[1] * c[1] + p[2] * c[2] + p[3];
        let r = p[0].abs() * e[0] + p[1].abs() * e[1] + p[2].abs() * e[2];
        d > 1.01 * r + 0.1
    })
}

/// Keeps a pass's planes from the game's list (its first and last address).
unsafe fn keep_planes(pass: usize, list: u64) {
    // SAFETY: the game's list of planes, as its culling reads it.
    unsafe {
        if list == 0 {
            return;
        }
        let (a, b): (u64, u64) = rd(list);
        if b < a || b - a > 64 * 16 {
            return;
        }
        let v: Vec<[f32; 4]> = (0..(b - a) / 16).map(|i| rd::<[f32; 4]>(a + i * 16)).collect();
        let mut p = PLANES.lock();
        if p.len() < PASSES {
            p.resize(PASSES, vec![]);
        }
        p[pass] = v;
    }
}

#[derive(Default)]
struct World {
    sections: BTreeMap<u64, Section>,
    kinds: [Kind; KINDS],
}
static WORLD: Mutex<Option<World>> = Mutex::new(None);

/// What one pass draws this frame.
#[derive(Default)]
struct Pass {
    epoch: u64,
    /// Bucket, place of its first draw, how many it may be, its counter.
    buckets: Vec<(&'static Bucket, u32, u32, u64)>,
    draws: u64,
    records: u64,
    /// Where the card makes the commands of its buckets itself (`gnm::generated`): its templates, written from what each
    /// bucket was last drawn with, and each bucket's `generation` then.
    generated: Option<(GeneratedPass, Vec<u64>)>,
}
static PLAN: [Mutex<Pass>; PASSES] = [const { Mutex::new(Pass { epoch: 0, buckets: Vec::new(), draws: 0, records: 0, generated: None }) }; PASSES];

/// Culling recorded by the job under way: the section, where the answer lies, for which pass and of which kind.
static ANSWERS: Mutex<Vec<(u64, u64, usize, usize)>> = Mutex::new(Vec::new());

/// The card's memory for all passes' draws: where, for how many. The two jobs of a frame share it.
static ROOM: Mutex<(u64, u32)> = Mutex::new((0, 0));
/// How many places this frame's passes have taken so far, and which frame that is.
static TAKEN: Mutex<(u64, u32)> = Mutex::new((0, 0));
static EPOCH: AtomicU64 = AtomicU64::new(1);

/// A frame has been recorded.
pub fn next_frame() {
    EPOCH.fetch_add(1, Relaxed);
}

// --- Sections come and go -----------------------------------------------------------------------------------------------------

extern "sysv64" fn section_made(section: u64, models: u64, c: u64, d: u64) {
    if let Some(f) = own::section_made() {
        f(section, models, c, d);
    }
    // SAFETY: as below.
    super::decals::forget(unsafe { rd(section + 0x20) });
    // SAFETY: the engine's section, just built.
    if let Err(e) = unsafe { take(section) } {
        crate::error!("native: a section of the static world can't be drawn: {e}");
    }
}
/// Reads all sections again, with what is switched now (`native alone 0|1`, `native formats 0|1`; tests).
pub fn again() {
    let l: Vec<u64> = WORLD.lock().as_ref().map(|w| w.sections.keys().copied().collect()).unwrap_or_default();
    for s in l {
        leave(s);
        // SAFETY: a section the engine has: it says when one goes (`section_gone`).
        if let Err(e) = unsafe { take(s) } {
            crate::error!("native: a section of the static world can't be drawn: {e}");
        }
    }
}

extern "sysv64" fn section_gone(section: u64) {
    // SAFETY: the engine's section, about to go: its list of decals.
    super::decals::forget(unsafe { rd(section + 0x20) });
    leave(section);
    if let Some(f) = own::section_gone() {
        f(section);
    }
}
fn leave(section: u64) {
    if let Some(w) = WORLD.lock().as_mut() {
        if let Some(s) = w.sections.remove(&section) {
            let a = &core().arena;
            super::rays::give(&s.meshes);
            for p in s.buckets.into_iter().chain([s.records, s.pieces]).filter(|p| *p != 0) {
                a.give(p);
            }
            for b in w.kinds.iter_mut().flat_map(|k| &mut k.buckets) {
                b.materials.lock().retain(|m| m.0 != section);
            }
        }
    }
}

/// Reads a section: its fragments for the card, the buckets they belong to.
///
/// # Safety
/// `section` is one of the engine's, whole.
unsafe fn take(section: u64) -> Result<(), String> {
    unsafe {
        let d: u64 = rd(section + DATA);
        if d == 0 {
            return Ok(());
        }
        let n = rd::<u16>(d + FRAGMENTS) as usize;
        let groups: u32 = rd(d + GROUPS);
        let (materials, meshes) = ((groups & 0xFFFF) as usize, (groups >> 16) as usize);
        let [material_begins, mesh_begins, material_list, mesh_list, kinds]: [u64; 5] = rd(rd::<u64>(d + LISTS));
        let (tables, arguments): (u64, u64) = (rd(d + TABLES), rd(d + ARGUMENTS));
        let begin = |p: u64, i: usize, count: usize| if i < count { rd::<u16>(p + i as u64 * 2) as usize } else { n };
        let c = core();
        let mut fragments: Vec<[u32; 8]> = Vec::with_capacity(n);
        let mut s = Section { fragments: n as u32, records: 0, buckets: [0; KINDS], shares: Default::default(), boxes: Default::default(), pieces: 0, meshes: Vec::new() };
        let mut known: Vec<Option<gnm::casters::Caster>> = Vec::new();
        let asked = super::rays::on();
        let obbs: u64 = rd(d + 0x30);
        let mut boxes: [HashMap<u32, [f32; 6]>; KINDS] = Default::default();
        let mut numbers = vec![[0u32; KINDS]; meshes];
        let mut shares: [HashMap<u32, u32>; KINDS] = Default::default();
        let mut w = WORLD.lock();
        let w = w.get_or_insert_with(World::default);
        let mut m = 0;
        for k in 0..meshes {
            let (from, to) = (begin(mesh_begins, k, meshes), begin(mesh_begins, k + 1, meshes));
            while m + 1 < materials && begin(material_begins, m + 1, materials) <= from {
                m += 1;
            }
            let material: u64 = rd(material_list + m as u64 * 8);
            // The mesh: where its indices lie, its table of resources, its mark in the stencil.
            let mesh = mesh_list + k as u64 * 0x20;
            let v: [u32; 2] = rd(mesh + 8);
            let indices = v[0] as u64 | ((v[1] & 0xFFF) as u64) << 32;
            let wide = v[1] & 0x3FFF_0000 == 0x4_0000;
            let table = tables + rd::<u16>(mesh + 0x18) as u64 * 4;
            let Some((_, at)) = c.space.find(indices) else { return Err(format!("indices at {indices:#x}, where the card has nothing")) };
            let first = (at / if wide { 4 } else { 2 }) as u32;
            let mut has = 0u32;
            // (The box around this mesh's fragments: each fragment's box at its centre with its half axes' reach.)
            let mut mesh_box = [f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN];
            if obbs != 0 {
                for i in from..to {
                    let r: [[f32; 4]; 3] = rd(obbs + i as u64 * 64);
                    for (a, row) in r.iter().enumerate() {
                        let reach = row[0].abs() + row[1].abs() + row[2].abs();
                        mesh_box[a] = mesh_box[a].min(row[3] - reach);
                        mesh_box[a + 3] = mesh_box[a + 3].max(row[3] + reach);
                    }
                }
            }
            for i in from..to {
                let a: [u32; 5] = rd(arguments + i as u64 * 20);
                let bits: u32 = rd(kinds + i as u64 * 4);
                has |= bits;
                fragments.push([a[0], a[2] + first, a[4], bits, table as u32, (table >> 32) as u32, k as u32, 0]);
                for q in 0..KINDS {
                    if bits >> q & 1 != 0 && TECHNIQUES[q].is_some() {
                        numbers[k][q] += 1;
                    }
                }
            }
            if asked {
                // (Rays know a mesh whose shadow, or depth, is drawn by corners and rows alone.)
                let solid = [0usize, 1].into_iter().find(|q| has >> q & 1 != 0).is_some_and(|q| {
                    let of = material + TECHNIQUES[q].unwrap_or(0) as u64 * 0x48;
                    let program = |p: u64| if p == 0 { None } else { calls::program(rd(p + 8)) };
                    program(rd(of + 0x70)).is_some_and(|v| c.programs.depth_alone(v, program(rd(of + 0x90))).is_some_and(gnm::casters::plain))
                });
                for i in from..to {
                    known.push(if solid { super::rays::piece(table, indices, wide, arguments + i as u64 * 20) } else { None });
                }
            }
            for q in 0..KINDS {
                let Some(t) = TECHNIQUES[q].filter(|_| has >> q & 1 != 0) else { continue };
                let of = material + t as u64 * 0x48;
                let program = |p: u64| if p == 0 { 0 } else { calls::program(rd(p + 8)).map_or(0, |p| p as *const _ as usize) };
                let mut programs = [program(rd(of + 0x70)), program(rd(of + 0x90))];
                // SAFETY: programs are never freed.
                let known = |p: usize| (p as *const gnm::programs::Program).as_ref();
                let stand = if matches!(t, 2 | 4) { None } else { known(programs[0]).and_then(|v| c.programs.depth_alone(v, known(programs[1]))) };
                // (As the draw's registers will lead there: the pointer to the mesh's table where the program takes the caller's few words.)
                let formats = known(programs[0]).map_or(0, |p| {
                    let at = p.source.usage.iter().find(|u| u.kind == gnm::shaders::program::usage::TABLE_OF_RESOURCES && u.register < 15).map_or(0, |u| u.register as usize);
                    let mut user = [0u32; 16];
                    (user[at], user[at + 1]) = (table as u32, (table >> 32) as u32);
                    match stand {
                        Some(s) => c.programs.formats_alone(s, &user, c),
                        None => c.programs.formats(p, &user, c),
                    }
                });
                if let Some(s) = stand {
                    programs = [s.program as *const _ as usize, 0];
                }
                let state = State {
                    programs,
                    stages: rd(of + 0x98),
                    // (Blending says nothing where no colour is drawn.)
                    blend: if stand.is_some() { [0; 2] } else { rd(material + 0x560) },
                    choice: if stand.is_some() { [rd::<u32>(material + 0x45c), 0, 0] } else { [rd::<u32>(material + 0x45c), (rd::<u32>(material + 0x458) == 7) as u32, (rd::<u32>(material + 0x460).wrapping_sub(7) < 2) as u32] },
                    stencil: if matches!(t, 2 | 4) { rd(mesh + 0x1a) } else { 0 },
                    indices: (indices >> 32) as u32,
                    wide,
                    formats,
                    alone: stand.is_some(),
                };
                let kind = &mut w.kinds[q];
                let next = kind.buckets.len() as u32;
                let b = *kind.numbers.entry(state).or_insert(next);
                if b == next {
                    // (The variants its counted draws take, made ahead.)
                    if let Some(s) = stand {
                        c.programs.ahead_alone(s, formats);
                    }
                    for p in state.programs.into_iter().filter(|_| stand.is_none()) {
                        // SAFETY: programs are never freed.
                        if let Some(p) = (p as *const gnm::programs::Program).as_ref() {
                            c.programs.ahead(p, formats);
                        }
                    }
                    kind.buckets.push(Box::leak(Box::new(Bucket { state, materials: Default::default(), prepared: [const { Mutex::new(None) }; PASSES], generation: [const { AtomicU64::new(0) }; PASSES] })));
                }
                let mut l = kind.buckets[b as usize].materials.lock();
                if !l.iter().any(|x| x.0 == section) {
                    l.push((section, material, table));
                }
                *shares[q].entry(b).or_default() += std::mem::replace(&mut numbers[k][q], b);
                if obbs != 0 && mesh_box.iter().all(|x| x.is_finite()) && mesh_box[0] <= mesh_box[3] {
                    let x = boxes[q].entry(b).or_insert([f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN]);
                    for a in 0..3 {
                        x[a] = x[a].min(mesh_box[a]);
                        x[a + 3] = x[a + 3].max(mesh_box[a + 3]);
                    }
                }
            }
        }
        for q in 0..KINDS {
            s.shares[q] = shares[q].drain().collect();
            s.shares[q].sort_unstable();
            s.boxes[q] = boxes[q].drain().collect();
            s.boxes[q].sort_unstable_by_key(|x| x.0);
        }
        let put = |bytes: &[u8]| -> Result<u64, String> {
            let a = c.arena.take(&c.space, bytes.len() as u64).ok_or("no video memory")?;
            c.arena.put(a, bytes)?;
            Ok(a)
        };
        let bytes = |w: &[u32]| std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4);
        if asked && known.len() == n && n > 0 {
            s.meshes = super::rays::take(&known);
            let l: Vec<[u32; 4]> = s.meshes.iter().zip(&known).map(|(m, k)| {
                let rows = k.and_then(|k| if let gnm::casters::Rows::At(a) = k.rows { c.space.find(a) } else { None }).map_or(0, |(b, at)| b.address + at);
                [if rows == 0 { 0 } else { *m }, 0, rows as u32, (rows >> 32) as u32]
            }).collect();
            s.pieces = put(bytes(l.as_flattened()))?;
        }
        if n > 0 {
            s.records = put(bytes(fragments.as_flattened()))?;
            for q in 0..KINDS {
                if !s.shares[q].is_empty() {
                    s.buckets[q] = put(bytes(&numbers.iter().map(|x| x[q]).collect::<Vec<_>>()))?;
                }
            }
        }
        w.sections.insert(section, s);
    }
    Ok(())
}

// --- Culling --------------------------------------------------------------------------------------------------------------------

/// Where a frame keeps the answers for a section.
unsafe fn answers(params: u64, section: u64) -> u64 {
    // SAFETY: the caller's.
    unsafe { rd::<u64>(params + VISIBLE) + rd::<u32>(section + NUMBER) as u64 * 0xA8 }
}

extern "sysv64" fn cull_main(section: u64, params: u64, view: u64, planes: u64) {
    if let Some(f) = own::cull_main() {
        f(section, params, view, planes);
    }
    // SAFETY: the engine's section and job parameters; its function has just put the answers' addresses there.
    unsafe {
        if rd::<u64>(section + DATA) != 0 {
            for pass in 0x10..0x15 {
                keep_planes(pass, planes);
            }
            let a = answers(params, section);
            let mut l = ANSWERS.lock();
            for (at, pass, kind) in [(8u64, 0x10, 1), (0x10, 0x11, 4), (0x18, 0x12, 5), (0, 0x13, 2), (0, 0x14, 3)] {
                l.push((section, rd(a + at), pass, kind));
            }
        }
    }
}
extern "sysv64" fn cull_shadow(scale: f32, section: u64, params: u64, view: u32, a: u64, b: u64, c: u32) {
    if let Some(f) = own::cull_shadow() {
        f(scale, section, params, view, a, b, c);
    }
    // SAFETY: as above.
    unsafe {
        if rd::<u64>(section + DATA) != 0 && view < 8 {
            let at = answers(params, section) + view as u64 * 8;
            let pass = if view < 4 { view as usize } else { 4 + view as usize };
            keep_planes(pass, b);
            keep_planes(pass + 4, b);
            let mut l = ANSWERS.lock();
            l.push((section, rd(at + 0x20), pass, 0));
            l.push((section, rd(at + 0x60), pass + 4, 7));
        }
    }
}

extern "sysv64" fn main_views(params: u64) {
    if let Some(f) = own::main_views() {
        f(params);
    }
    gather(params, 0x68, 0x10..0x15);
}
extern "sysv64" fn shadow_views(params: u64) {
    if let Some(f) = own::shadow_views() {
        f(params);
    }
    gather(params, 0x40, 0..0x10);
}

/// Has the card turn the answers of the culling just recorded into draws; then lets the jobs go on that wait for it.
fn gather(params: u64, label: u64, passes: std::ops::Range<usize>) {
    let l = std::mem::take(&mut *ANSWERS.lock());
    let epoch = EPOCH.load(Relaxed);
    if let Err(e) = plan(params, epoch, &l, passes) {
        static TOLD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if super::seldom(&TOLD) {
            crate::error!("native: the static world isn't drawn: {e}");
        }
    }
    // SAFETY: the frame's labels.
    unsafe { wr(rd::<u64>(params + LABELS) + label, 1u64) };
}

fn plan(params: u64, epoch: u64, l: &[(u64, u64, usize, usize)], passes: std::ops::Range<usize>) -> Result<(), String> {
    let c = core();
    let mut plans: Vec<_> = passes.clone().map(|p| PLAN[p].lock()).collect();
    let w = WORLD.lock();
    for p in &mut plans {
        p.epoch = epoch;
        p.buckets.clear();
        p.generated = None;
    }
    let Some(w) = w.as_ref() else { return Ok(()) };
    if l.is_empty() {
        return Ok(());
    }
    // How many draws each bucket may get in each pass: all of its fragments in the sections that were culled for it.
    let mut most: Vec<Vec<u32>> = plans.iter().map(|_| vec![]).collect();
    // (With `CPU_BUCKETS`: of those, the fragments in sections where the bucket's box isn't outside the pass's planes. A bucket
    // with none can draw nothing in the pass: left out, its place marked so that the card's gather skips it should it find one.)
    let cpu = CPU_BUCKETS.load(Relaxed);
    let planes = if cpu { PLANES.lock().clone() } else { vec![] };
    let mut seen: Vec<Vec<u32>> = plans.iter().map(|_| vec![]).collect();
    for &(section, bits, pass, kind) in l {
        let Some(s) = w.sections.get(&section) else { continue };
        if s.pieces != 0 && (pass < 4 || pass == 0x10) {
            super::rays::saw(section, pass.min(4), bits, s.pieces, s.fragments);
        }
        let m = &mut most[pass - passes.start];
        m.resize(w.kinds[kind].buckets.len(), 0);
        let v = &mut seen[pass - passes.start];
        v.resize(w.kinds[kind].buckets.len(), 0);
        let p = planes.get(pass).map_or(&[][..], |p| &p[..]);
        for &(b, n) in &s.shares[kind] {
            m[b as usize] += n;
            let out = !p.is_empty() && s.boxes[kind].binary_search_by_key(&b, |x| x.0).is_ok_and(|i| outside(p, &s.boxes[kind][i].1));
            if !out {
                v[b as usize] += n;
            }
        }
    }
    let left = |k: usize, b: usize| cpu && seen[k].get(b).copied().unwrap_or(0) == 0;
    let all: u32 = most.iter().enumerate().map(|(k, m)| m.iter().enumerate().filter(|(b, _)| !left(k, *b)).map(|x| *x.1).sum::<u32>()).sum();
    let counters = most.iter().enumerate().map(|(k, m)| m.iter().enumerate().filter(|(b, n)| **n > 0 && !left(k, *b)).count()).sum::<usize>() as u64;
    if all == 0 {
        return Ok(());
    }
    let frames = c.frames().ok_or("no memory for a frame's tables")?;
    // The place for them in the card's memory, behind what the frame's other job took.
    let (room, mut next) = {
        let mut t = TAKEN.lock();
        if t.0 != epoch {
            *t = (epoch, 0);
        }
        let first = t.1;
        t.1 += all;
        let mut r = ROOM.lock();
        if r.1 < t.1 {
            // (Twice what is needed: more sections come while one rides. What was planned in the old place is drawn from there.)
            let n = (t.1 * 2).max(1 << 18);
            let a = c.arena.take(&c.space, n as u64 * 28).ok_or("no video memory for its draws")?;
            if r.0 != 0 {
                c.arena.give(r.0);
            }
            crate::info!("native: room for {n} draws of the static world");
            *r = (a, n);
        }
        (*r, first)
    };
    let (draws, records) = (room.0, room.0 + room.1 as u64 * 20);
    let first = next as u64;
    let counts = frames.take_card(counters * 4, 16).ok_or("no memory for a frame's counters")?;
    let counts_at = counts;
    if frames.is_card(counts) {
        // (Zeroed on the card, in front of the lists to come: this one is among them.)
        c.arena.zero(counts, counters as u64 * 4);
    } else {
        // SAFETY: memory of this frame, ours alone.
        unsafe { std::ptr::write_bytes(counts as *mut u8, 0, counters as usize * 4) };
    }
    let mut counter = 0u32;
    let mut order: Vec<(usize, usize)> = vec![];
    let mut places = vec![0u64; plans.len()];
    let mut kinds = vec![0; plans.len()];
    l.iter().for_each(|x| kinds[x.2 - passes.start] = x.3);
    for (k, m) in most.iter().enumerate() {
        if m.is_empty() {
            continue;
        }
        let t = frames.take(m.len() as u64 * 8, 16).ok_or("no memory for a frame's places")?;
        places[k] = t;
        for (b, &n) in m.iter().enumerate().filter(|x| *x.1 > 0) {
            if left(k, b) {
                // SAFETY: as above.
                unsafe { wr(t + b as u64 * 8, [u32::MAX, 0]) };
                continue;
            }
            // SAFETY: as above.
            unsafe { wr(t + b as u64 * 8, [next, counter]) };
            plans[k].buckets.push((w.kinds[kinds[k]].buckets[b], next, n, counts + counter as u64 * 4));
            order.push((passes.start + k, w.kinds[kinds[k]].buckets[b] as *const Bucket as usize));
            next += n;
            counter += 1;
        }
        (plans[k].draws, plans[k].records) = (draws, records);
    }
    // SAFETY: the engine's job parameters begin with its render context.
    let x = of(unsafe { rd(params) }).ok_or("no list to record into")?;
    let p = GATHER.pipeline().ok_or("no program for it")?;
    // (Sections add to the same lists, each entry once: they need no order among themselves.)
    let written = |from: u64, bytes: u64, a: u64, b: u64| Touch::Memory { from: from + a * bytes, to: from + b * bytes, how: How::Written };
    let touches = [written(counts, 4, 0, counter as u64), written(draws, 20, first, next as u64), written(records, 8, first, next as u64)];
    let (Some(counts), Some(draws), Some(records)) = (address(counts), address(draws), address(records)) else { return Err("no address for its draws".into()) };
    x.barrier();
    // (All sections in one dispatch, from a table: one each, the card spent more starting them than on their work, some 0.3 ms
    // a frame at the plain, 2026-12-23. `native gather each`: one each again, to compare.)
    let one = GATHERS.pipeline().filter(|_| !EACH.load(Relaxed));
    let mut table: Vec<[u32; 12]> = vec![];
    let mut reads = vec![];
    let mut groups = 0;
    for &(section, bits, pass, kind) in l {
        let Some(s) = w.sections.get(&section).filter(|s| !s.shares[kind].is_empty()) else { continue };
        let read = Touch::Memory { from: bits, to: bits + s.fragments.div_ceil(32) as u64 * 4, how: How::Read };
        let (Some(bits), Some(f), Some(b), Some(t)) = (address(bits), address(s.records), address(s.buckets[kind]), address(places[pass - passes.start])) else { continue };
        if one.is_some() {
            table.push([bits[0], bits[1], f[0], f[1], b[0], b[1], t[0], t[1], s.fragments, kind as u32, groups, 0]);
            reads.push(read);
            groups += s.fragments.div_ceil(64);
            continue;
        }
        let words = [bits[0], bits[1], f[0], f[1], b[0], b[1], t[0], t[1], counts[0], counts[1], draws[0], draws[1], records[0], records[1], s.fragments, kind as u32];
        x.run("static draws", p, &words, [s.fragments.div_ceil(32 * 64), 1, 1], &[read, touches[0], touches[1], touches[2]]);
    }
    if let (Some(one), false) = (one, table.is_empty()) {
        let at = frames.take(table.len() as u64 * 48, 16).ok_or("no memory for a frame's table of sections")?;
        // SAFETY: memory of this frame, ours alone, room for the table.
        unsafe { std::ptr::copy_nonoverlapping(table.as_ptr() as *const u32, at as *mut u32, table.len() * 12) };
        let a = address(at).ok_or("no address for the table of sections")?;
        reads.extend_from_slice(&touches);
        x.run("static draws", one, &[a[0], a[1], counts[0], counts[1], draws[0], draws[1], records[0], records[1], table.len() as u32], [groups, 1, 1], &reads);
    }
    // Where the card makes the commands of the buckets itself (`gnm::generated`): each pass's lists, from templates written
    // now, once the counts are in. (Here, in the list of the culling, and not when the pass is recorded: this list may go to the
    // card before that, with the frame before, 2026-12-23. The templates come from what each bucket was drawn with last;
    // `draw_pass` checks that it still holds.)
    if gnm::generated::on(c.g) && !trial::on() {
        if let Some(cp) = COMPACT.pipeline() {
            // (After all of them: steps the game doesn't part by a wait run side by side, `gnm::order`.)
            x.barrier();
            // (Trial: `SOTC_GENERATED_PASSES=MASK`, hexadecimal: only the passes whose bits are set.)
            static MASK: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
            let mask = *MASK.get_or_init(|| std::env::var("SOTC_GENERATED_PASSES").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(u64::MAX));
            for (k, plan) in plans.iter_mut().enumerate().filter(|(k, p)| !p.buckets.is_empty() && mask >> (passes.start + k) & 1 != 0) {
                let pass = passes.start + k;
                let n = plan.buckets.len() as u64;
                let (Some(templates), Some(groups), Some(entries), Some(counts)) = (
                    frames.take(n * gnm::generated::TEMPLATE_WORDS as u64 * 4, 16),
                    frames.take((1 + 2 * n) * 4, 16),
                    frames.take_written(n * gnm::gpu::GENERATED_ENTRY as u64, 16),
                    frames.take_written(n * 4, 16),
                ) else {
                    break;
                };
                // (How many entries each list has: none until the card's program has run, as the buckets' counters, should the
                // pass be drawn before its culling.)
                // SAFETY: memory of this frame, ours alone.
                unsafe { std::ptr::write_bytes(counts as *mut u8, 0, n as usize * 4) };
                let lists = Lists { templates, groups, entries, counts, n: n as u32 };
                let mut list = Vec::with_capacity(n as usize);
                let mut generations = Vec::with_capacity(n as usize);
                for &(b, first, most, count) in &plan.buckets {
                    let p = b.prepared[pass].lock();
                    let Some((_, x)) = p.as_ref() else { break };
                    generations.push(b.generation[pass].load(Relaxed));
                    list.push((x.clone(), Counted { draws: plan.draws + first as u64 * 20, count, records: plan.records + first as u64 * 8, most, indices: (b.state.indices as u64) << 32, wide: b.state.wide }));
                }
                if list.len() != plan.buckets.len() {
                    // (A bucket never drawn yet: one by one this frame.)
                    continue;
                }
                let refs: Vec<(&Prepared, &Counted)> = list.iter().map(|(p, d)| (p, d)).collect();
                // (Sets of pipelines of its own for each pass: shared, the main view's passes lost the device, 2026-12-23.)
                let Some(made) = gnm::context::generated_pass(c, &lists, &refs, pass as u64 + 1) else { continue };
                let (Some(t), Some(g), Some(e), Some(k)) = (address(templates), address(groups), address(entries), address(counts)) else { continue };
                let read = Touch::Memory { from: counts_at, to: counts_at + counter as u64 * 4, how: How::Read };
                let written = Touch::Memory { from: entries, to: entries + n * gnm::gpu::GENERATED_ENTRY as u64, how: How::Written };
                let sizes = Touch::Memory { from: counts, to: counts + n * 4, how: How::Written };
                x.run("static commands", cp, &[t[0], t[1], g[0], g[1], e[0], e[1], k[0], k[1]], [n as u32, 1, 1], &[read, written, sizes]);
                plan.generated = Some((made, generations));
            }
        }
    }
    x.barrier();
    if trial::on() {
        trial::copy(x, counts_at, counter, order, epoch);
    }
    Ok(())
}

/// A trial, to measure what leaving out buckets that draw nothing would bring (`native without empty`): buckets that drew
/// nothing a few frames before are left out (what comes into view then shows a few frames late).
pub use trial::ON as TRIAL;
mod trial {
    use super::*;
    pub static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static SEEN: Mutex<Option<HashMap<(usize, usize), u32>>> = Mutex::new(None);
    static PENDING: Mutex<Vec<(u64, std::sync::Arc<gnm::gpu::Buffer>, Vec<(usize, usize)>)>> = Mutex::new(Vec::new());
    pub fn on() -> bool {
        ON.load(Relaxed)
    }
    pub fn copy(x: &mut gnm::context::Context, counts: u64, n: u32, order: Vec<(usize, usize)>, epoch: u64) {
        let (Some((b, at)), Ok(back)) = (core().space.find(counts), core().g.readback_buffer(n.max(1) as u64 * 4)) else { return };
        let back = std::sync::Arc::new(back);
        let to = back.clone();
        x.own_commands(move |c| c.copy_buffer(b, at, &to, 0, n as u64 * 4));
        PENDING.lock().push((epoch, back, order));
    }
    /// Whether a bucket drew nothing in a pass a few frames ago.
    pub fn empty(pass: usize, b: &'static Bucket) -> bool {
        let now = EPOCH.load(Relaxed);
        let mut seen = SEEN.lock();
        let seen = seen.get_or_insert_with(HashMap::new);
        let mut p = PENDING.lock();
        p.retain(|(e, back, order)| {
            if *e + 4 > now {
                return true;
            }
            // SAFETY: the card has written it frames ago.
            let w = unsafe { std::slice::from_raw_parts(back.ptr() as *const u32, order.len()) };
            for (k, &v) in order.iter().zip(w) {
                seen.insert(*k, v);
            }
            false
        });
        seen.get(&(pass, b as *const Bucket as usize)) == Some(&0)
    }
}

// --- Drawing --------------------------------------------------------------------------------------------------------------------

/// A dispatch for each section of the static world culled, as before 2026-12-23 (`native gather each`; `native gather one`
/// back), to compare.
pub static EACH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the next passes tell what they draw.
static TELL: AtomicU64 = AtomicU64::new(0);

/// Draws the sections of a list in one pass.
extern "sysv64" fn draw_pass(_world: u64, list: u64, params: u64, pass: u64) {
    let pass = pass & 0xFFFF_FFFF;
    // SAFETY: the engine's list, job parameters and frame, as its own function reads them.
    unsafe {
        if rd::<u64>(list + 0x10) == rd::<u64>(list + 8) {
            return;
        }
        let entry = rd::<u64>(params + VISIBLE) + 0xA800 + pass * 0x28;
        let kind = rd::<u32>(entry + 0x20) as usize;
        let technique: u32 = rd(params + TECHNIQUE);
        if pass as usize >= PASSES || kind >= KINDS || TECHNIQUES[kind] != Some(technique) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| crate::warn!("native: the static world isn't drawn in pass {pass:#x} (kind {kind}, technique {technique})"));
            return;
        }
        // (The job that records the culling comes first: on the console this waits for the card as well.)
        let wait: extern "sysv64" fn(u64, u64, u64, u32, u8) = std::mem::transmute(base() + 0x35590);
        wait(rd(base() + 0x2ea4718), rd(entry), 1, 0, 1);
        let mut plan = PLAN[pass as usize].lock();
        if plan.epoch != EPOCH.load(Relaxed) {
            return;
        }
        let rc: u64 = rd(params);
        let triangles: extern "sysv64" fn(u64, u32) = std::mem::transmute(base() + 0x94bf0);
        let state: extern "sysv64" fn(u64, u64) = std::mem::transmute(base() + 0xf8990);
        let tables: extern "sysv64" fn(u64, u64) = std::mem::transmute(base() + 0xae150);
        triangles(rc, 0);
        // (Ours is borrowed anew after each of the game's functions: they reach it as well.)
        // What the pass has set: its three choices of raster state, the masks beside the stencil's mark.
        let masks = [rd::<u32>(rc + 0x124) & 0xFFFF00, rd::<u32>(rc + 0x128) & 0xFFFF00];
        let set: [u32; 9] = rd(rc + 0x210);
        let Some(now) = of(rc).map(|c| c.circumstances(&[technique, masks[0], masks[1], set[0], set[1], set[2], set[3], set[4], set[5], set[6], set[7], set[8]])) else { return };
        let mut made = 0;
        let trying = trial::on();
        // (Where the card makes the commands itself: the buckets' needs gathered first, drawn after in one go, if none was
        // worked out anew since their templates were written.)
        let generated = if trying || !gnm::generated::on(core().g) { None } else { plan.generated.take() };
        let generating = generated.is_some();
        let mut held = true;
        let mut gathered: Vec<(Prepared, Counted)> = Vec::new();
        for &(b, first, most, count) in &plan.buckets {
            if trying && trial::empty(pass as usize, b) {
                continue;
            }
            let mut p = b.prepared[pass as usize].lock();
            let holds = p.as_ref().is_some_and(|p| p.0 == now);
            if !holds {
                // Through the engine's own functions, once.
                let Some(&(_, material, table)) = b.materials.lock().first() else { continue };
                state(material, params);
                tables(rc, table);
                let Some(c) = of(rc) else { return };
                if matches!(technique, 2 | 4) {
                    // (The engine keeps what it has set last.)
                    let v = masks.map(|m| m | b.state.stencil as u32 | 0x100_0000);
                    wr(rc + 0x124, v[0]);
                    wr(rc + 0x128, v[1]);
                    c.stencil_ref(v[0], v[1]);
                }
                made += 1;
                held = false;
                let Some((x, settled)) = c.prepare() else { continue };
                // (A program whose images may still turn out to be others is asked again.)
                *p = Some((if settled { now } else { !now }, x));
                b.generation[pass as usize].fetch_add(1, Relaxed);
            }
            let d = Counted { draws: plan.draws + first as u64 * 20, count, records: plan.records + first as u64 * 8, most, indices: (b.state.indices as u64) << 32, wide: b.state.wide };
            if generating {
                if let Some((_, x)) = p.as_ref() {
                    gathered.push((x.clone(), d));
                }
                continue;
            }
            let (Some((_, x)), Some(c)) = (p.as_ref(), of(rc)) else { continue };
            c.draw_counted(x, &d);
        }
        if let (Some((made, generations)), Some(c)) = (generated, of(rc)) {
            let unchanged = held && generations.len() == plan.buckets.len() && plan.buckets.iter().zip(&generations).all(|(x, g)| x.0.generation[pass as usize].load(Relaxed) == *g);
            if !(unchanged && c.draw_generated(made)) {
                for (p, d) in &gathered {
                    c.draw_counted(p, d);
                }
            }
        }
        // (The engine's own memory of the index buffer holds no longer.)
        wr(rc + 0x1C0, 0u64);
        wr(rc + 0x1C8, u32::MAX);
        if TELL.load(Relaxed) > 0 && TELL.fetch_sub(1, Relaxed) > 0 {
            crate::info!("native: static pass {pass:#x} kind {kind} view {}: {} buckets of up to {} draws, {made} worked out anew", rd::<u32>(entry + 0x24), plan.buckets.len(), plan.buckets.iter().map(|x| x.2 as u64).sum::<u64>());
            // (How many pipelines they change between: nearly one for each bucket, 2026-12-21.)
            {
                let l: Vec<(usize, String)> = plan.buckets.iter().filter_map(|x| x.0.prepared[pass as usize].lock().as_ref().map(|p| p.1.sameness())).collect();
                let pipelines = l.iter().map(|x| x.0).collect::<std::collections::HashSet<_>>().len();
                let with_raster = l.iter().collect::<std::collections::HashSet<_>>().len();
                let changes = l.windows(2).filter(|w| w[0].0 != w[1].0).count();
                let groups = plan.buckets.iter().filter_map(|x| x.0.prepared[pass as usize].lock().as_ref().map(|p| p.1.group())).collect::<std::collections::HashSet<_>>().len();
                // (Which of them need their pixel programs where nothing but depth is drawn: those that kill fragments or export
                // depth.)
                let progs: Vec<(u64, Option<(u64, u32)>)> = plan.buckets.iter().filter_map(|x| x.0.prepared[pass as usize].lock().as_ref().map(|p| p.1.programs())).collect();
                let vertex = progs.iter().map(|x| x.0).collect::<std::collections::HashSet<_>>().len();
                let pixel = progs.iter().filter_map(|x| x.1.map(|p| p.0)).collect::<std::collections::HashSet<_>>().len();
                let kill = progs.iter().filter(|x| x.1.is_some_and(|p| p.1 & 0x40 != 0)).count();
                let depth = progs.iter().filter(|x| x.1.is_some_and(|p| p.1 & 1 != 0)).count();
                let plain_vertex = progs.iter().filter(|x| x.1.is_none_or(|p| p.1 & 0x41 == 0)).map(|x| x.0).collect::<std::collections::HashSet<_>>().len();
                crate::info!("native: static pass {pass:#x}: {} buckets, {vertex} vertex programs, {pixel} pixel programs; {kill} may kill fragments, {depth} export depth; the others ({}) have {plain_vertex} vertex programs", progs.len(), progs.iter().filter(|x| x.1.is_none_or(|p| p.1 & 0x41 == 0)).count());
                crate::info!("native: static pass {pass:#x}: {} prepared, {pipelines} pipelines ({with_raster} with their raster states), {changes} changes of pipeline, {groups} groups alike but for their programs", l.len());
            }
            // (How many of them the card found something for: its counters copied where the processor can read them.)
            let counters: Vec<(&'static gnm::gpu::Buffer, u64)> = plan.buckets.iter().filter_map(|x| core().space.find(x.3)).collect();
            if let (Ok(back), Some(c)) = (core().g.readback_buffer(counters.len().max(1) as u64 * 4), of(rc)) {
                let back = std::sync::Arc::new(back);
                let (to, n) = (back.clone(), counters.len());
                c.own_commands(move |cmd| {
                    for (i, (b, at)) in counters.iter().enumerate() {
                        cmd.copy_buffer(b, *at, &to, i as u64 * 4, 4);
                    }
                });
                std::thread::spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(200));
                    // SAFETY: a readback buffer of n words the card has written by now.
                    let w = std::slice::from_raw_parts(back.ptr() as *const u32, n);
                    let zero = w.iter().filter(|x| **x == 0).count();
                    let ones = w.iter().filter(|x| **x == 1).count();
                    crate::info!("native: static pass {pass:#x}: of {n} buckets {zero} drew nothing, {ones} one fragment; {} draws", w.iter().map(|&x| x as u64).sum::<u64>());
                });
            }
        }
    }
}

/// Where the passes stand, for the report of a run that stands still.
pub fn report() {
    crate::info!("native: static world: frame {}, its passes planned for {:?}", EPOCH.load(Relaxed), PLAN.iter().map(|p| p.try_lock().map_or(0, |p| p.epoch)).collect::<Vec<_>>());
    crate::info!("native: locks free: world {}, answers {}, room {}, taken {}", WORLD.try_lock().is_some(), ANSWERS.try_lock().is_some(), ROOM.try_lock().is_some(), TAKEN.try_lock().is_some());
}

/// What the sections hold, in numbers (`native statics`).
pub fn survey() {
    TELL.store(28, Relaxed);
    if let Some(w) = WORLD.lock().as_ref() {
        crate::info!("native: {} sections of {} fragments; buckets by kind: {:?}", w.sections.len(), w.sections.values().map(|s| s.fragments as u64).sum::<u64>(), w.kinds.iter().map(|k| k.buckets.len()).collect::<Vec<_>>());
    }
}

/// What there would be for rays (`native world`): distinct meshes and their triangles, how often they stand, by kind of pass; and of a few meshes the tables their
/// programs read, with the programs' names.
pub fn world() {
    let l = WORLD.lock();
    let Some(w) = l.as_ref() else { return };
    let c = core();
    let mut unique: HashMap<(u64, u32, u32), u32> = HashMap::new();
    let mut tables_of: HashMap<u64, u32> = HashMap::new();
    let mut by_kind = [(0u64, 0u64); KINDS];
    let mut kinds_of: HashMap<(String, &'static str), (u64, u64, u64, u64)> = HashMap::new();
    let eye = super::camera::place();
    let near = super::camera::ahead(4.0, -2.0);
    for (section, s) in &w.sections {
        // SAFETY: a section the engine has (`section_gone` takes it out of the list first), read as `take` does.
        unsafe {
            let d: u64 = rd(section + DATA);
            let n = rd::<u16>(d + FRAGMENTS) as usize;
            let groups: u32 = rd(d + GROUPS);
            let (materials, meshes) = ((groups & 0xFFFF) as usize, (groups >> 16) as usize);
            let [material_begins, mesh_begins, material_list, mesh_list, kinds]: [u64; 5] = rd(rd::<u64>(d + LISTS));
            let (tables, arguments, boxes): (u64, u64, u64) = (rd(d + TABLES), rd(d + ARGUMENTS), rd(d + 0x30));
            let begin = |p: u64, i: usize, count: usize| if i < count { rd::<u16>(p + i as u64 * 2) as usize } else { n };
            let mut triangles = 0u64;
            let mut m = 0;
            for k in 0..meshes {
                let (from, to) = (begin(mesh_begins, k, meshes), begin(mesh_begins, k + 1, meshes));
                while m + 1 < materials && begin(material_begins, m + 1, materials) <= from {
                    m += 1;
                }
                let mesh = mesh_list + k as u64 * 0x20;
                let v: [u32; 4] = rd(mesh + 8);
                let indices = v[0] as u64 | ((v[1] & 0xFFF) as u64) << 32;
                let table = tables + rd::<u16>(mesh + 0x18) as u64 * 4;
                *tables_of.entry(table).or_default() += 1;
                for i in from..to {
                    let a: [u32; 5] = rd(arguments + i as u64 * 20);
                    let bits: u32 = rd(kinds + i as u64 * 4);
                    unique.insert((indices, a[2], a[3]), a[0] / 3);
                    triangles += a[0] as u64 / 3;
                    for (q, x) in by_kind.iter_mut().enumerate() {
                        if bits >> q & 1 != 0 {
                            x.0 += 1;
                            x.1 += a[0] as u64 / 3;
                        }
                    }
                }
                // How its corners get their places where it casts shadows, and whether its pixels can be dropped.
                let material: u64 = rd(material_list + m as u64 * 8);
                let program = |at: u64| { let p = rd::<u64>(material + at); if p == 0 { None } else { calls::program(rd(p + 8)) } };
                let (vs, ps) = (program(0x70), program(0x90));
                let place = vs.map_or("no program".to_string(), |v| match gnm::shaders::sameness::of(&v.source) {
                    Ok(d) if !d.needs.is_empty() => if gnm::casters::PLAIN.contains(&d.position) { "plain".into() } else { format!("{:016x}", d.position) },
                    Ok(_) => "leaps".into(),
                    Err(e) => e,
                });
                let pixel = ps.map_or("no pixels", |p| gnm::shaders::sameness::of(&p.source).map_or("pixels not understood", |d| if d.idle() { "idle" } else if d.kills { "drops" } else { "writes" }));
                // (What stands about a place four metres ahead of the camera and two below it: the ground, say.)
                for i in (from..to).filter(|_| boxes != 0) {
                    let r: [[f32; 4]; 3] = rd(boxes + i as u64 * 64);
                    let reach = |k: usize| r[k][..3].iter().map(|x| x.abs()).sum::<f32>();
                    if (0..3).all(|k| (r[k][3] - near[k]).abs() < reach(k) + 0.3) {
                        let a: [u32; 5] = rd(arguments + i as u64 * 20);
                        let known = s.meshes.get(i).copied();
                        crate::info!("native: world: here {section:#x} piece {i} mesh {k}: {} triangles by {place}, {pixel}, kinds {:#x}, half {:?}, rays' number {known:?}, corners {:x?}, table {:x?}", a[0] / 3, rd::<u32>(kinds + i as u64 * 4), [reach(0), reach(1), reach(2)], super::rays::piece(table, indices, true, arguments + i as u64 * 20), gnm::casters::table(c, table));
                    }
                }
                let e = kinds_of.entry((place, pixel)).or_default();
                for i in from..to {
                    let bits: u32 = rd(kinds + i as u64 * 4);
                    if bits & 1 != 0 {
                        let a: u32 = rd(arguments + i as u64 * 20);
                        e.0 += 1;
                        e.1 += a as u64 / 3;
                        if boxes != 0 {
                            let r: [[f32; 4]; 3] = rd(boxes + i as u64 * 64);
                            if (0..3).map(|k| (r[k][3] - eye[k]).powi(2)).sum::<f32>() < 100.0 * 100.0 {
                                e.2 += 1;
                                e.3 += a as u64 / 3;
                            }
                        }
                    }
                }
            }
            crate::info!("native: world: section {section:#x}: {} fragments, {meshes} meshes, {materials} materials, {} thousand triangles", s.fragments, triangles / 1000);
        }
    }
    crate::info!(
        "native: world: {} sections, {} distinct meshes of {} thousand triangles, {} tables; by kind (fragments, thousand triangles): {:?}",
        w.sections.len(), unique.len(), unique.values().map(|x| *x as u64).sum::<u64>() / 1000, tables_of.len(), by_kind.map(|x| (x.0, x.1 / 1000))
    );
    let mut l: Vec<_> = kinds_of.into_iter().collect();
    l.sort_by_key(|x| std::cmp::Reverse(x.1.1));
    for ((place, pixel), (n, t, near, near_t)) in l {
        crate::info!("native: world: casts by {place}, {pixel}: {n} pieces of {} thousand triangles; within 100 m {near} of {}", t / 1000, near_t / 1000);
    }
}
