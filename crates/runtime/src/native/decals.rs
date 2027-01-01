//! Decals of the static world. On the console the processor waits, in the middle of the frame, for the card to say which of
//! them can be seen, and then records those. Here it records all that lie within the view, and the card's answer goes straight
//! into the number of instances of each draw.
//!
//! **In bundles** (2026-12-24). The engine draws every decal twice, a mark in the stencil for the points its box's front leaves out and then its colours, each a
//! change of pipeline: at the plain some 1,070 draws a frame, two thirds of them of decals that can't be seen. What the mark says, whether a point's surface lies in
//! the box, their programs can work out themselves (`gnm::shaders::Variant::inside`). And a section's decals never move: they are arranged once, those of one kind
//! (the same programs and state) together wherever none of another kind that meets them in the world has to come between, and a bundle is one command.

use super::calls::of;
use super::own::{VISIBLES, address};
use super::patch::{base, own, rd, wr};
use super::core;
use gnm::context::{Counted, Prepared};
use gnm::shaders::{How, Touch};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::Arc;

own! {
    cull_all(also): 0xc5200, fn(u64), cull_all;
    cull(also): 0x19c7e0, fn(f32, u64, u64, u64, u64), cull;
    draw: 0x1a8a40, fn(u64, u64, u32, u64), draw;
    on_water(also): 0x1818e0, fn(u64, u64, u64), on_water;
    constants(also): 0x18b240, fn(f32, u64, u64), constants;
}

/// What the engine's list of a section's decals holds: how many, each one's material and tables (0x10 bytes), their bounds (0x50
/// bytes), the index range of the box they are all drawn with, and for each layer where its decals begin and end.
const ENTRIES: u64 = 8;
const BOUNDS: u64 = 0x28;
/// Where the tables of their resources lie, which an entry names by words from here.
const TABLES_AT: u64 = 0x30;
const INDICES: u64 = 0x48;
const BEGIN: u64 = 0x50;
const END: u64 = 0x80;

/// The bytes of arguments for one draw.
const DRAW: u64 = 20;

struct Answer {
    /// Each decal's place among the arguments, on the card (0: as they are numbered).
    places: u64,
    bits: u64,
    draws: u64,
    count: u32,
    indices: u32,
    first: u32,
}
/// Culling recorded by the job under way, whose answers are still to be turned into draws.
static ANSWERS: Mutex<Vec<Answer>> = Mutex::new(Vec::new());
/// This frame's view: its planes (their fronts look out), the eye, what a radius divided by its distance is multiplied with for
/// its size on the screen, or that size itself where the settings name one; how strong the decals of each list are.
#[derive(Clone)]
struct View {
    planes: Vec<[f32; 4]>,
    eye: [f32; 3],
    scale: f32,
    size: Option<f32>,
    strength: Vec<(u64, f32)>,
}
static VIEW: Mutex<View> = Mutex::new(View { planes: Vec::new(), eye: [0.0; 3], scale: 1.0, size: None, strength: Vec::new() });

/// The constants of a decal that isn't part of the static world: where it lies, as its programs want it, and a table that leads to them, in memory of this frame. The engine puts the new memory's address into an object all its
/// jobs share, works the numbers out, and reads the address there again. But two jobs lay such decals at the same time, the one before the lights and the one after the water, and on a PC they meet: now and then, for a single frame,
/// weed from the twelfth colossus's platform lay where a decal of the lake's bottom belongs, as a dark disc on the water (issue 14, 2027-01-01). Here every decal keeps its addresses to itself.
extern "sysv64" fn constants(strength: f32, decal: u64, params: u64) {
    if !OWN.load(std::sync::atomic::Ordering::Relaxed) {
        if let Some(f) = own::constants() {
            f(strength, decal, params);
        }
        return;
    }
    /// The engine's memory (bytes, heap, alignment, tag), and what works a decal's other numbers out.
    type Take = extern "sysv64" fn(u64, u32, u64, u64) -> u64;
    type Numbers = extern "sysv64" fn(f32, u64, u64);
    // SAFETY: what the engine's own function does (0x18b240), with the same functions, but for where the addresses wait.
    unsafe {
        let take: Take = std::mem::transmute(base() + 0x12820);
        let numbers: Numbers = std::mem::transmute(base() + 0x18ac10);
        let (objects, heap): (u64, u32) = (rd(base() + 0x2ee3ce0), rd(base() + 0x2ed1f54));
        // (A buffer's description: its address in the first word and twelve bits of the second; the object keeps its size behind it.)
        let of = |object: u64| {
            let at = take(rd::<u32>(object + 0x20) as u64, heap, 0x10, 0);
            let w: [u32; 4] = rd(object);
            (at, [at as u32, w[1] & 0xFFFF_F000 | (at >> 32) as u32 & 0xFFF, w[2], w[3]])
        };
        let (at, words) = of(objects + 0x4F8);
        numbers(strength, at, decal);
        // (Three rows out of columns.)
        let m: [f32; 12] = rd(decal + 0x5C);
        wr(at, std::array::from_fn::<f32, 12, _>(|i| m[i / 4 + i % 4 * 3]));
        let (table, _) = of(objects + 0x458);
        wr(table, words);
        wr(params + 0xA8, table & 0xFFF_FFFF_FFFF);
    }
}
/// `native decals own 0`: as the console does it, for comparing.
pub static OWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// The decals laid onto what is drawn after the solid world, water above all (`RenderForwardProjectedDecals`): four layers' lists of {decal, strength} the view's culling has made.
const ON_WATER: [u64; 4] = [0x748, 0x768, 0x788, 0x7A8];
/// `native decals water` writes them down whenever they change, into `on_water.txt` of the run's folder: the scene's time, then each one's address, strength, whether it is held back, where it lies and its half size.
pub static WATER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static WATER_OUT: Mutex<(Option<std::io::BufWriter<std::fs::File>>, String)> = Mutex::new((None, String::new()));
extern "sysv64" fn on_water(system: u64, seen: u64, params: u64) {
    if WATER.load(std::sync::atomic::Ordering::Relaxed) {
        use std::io::Write;
        // SAFETY: the engine's own lists, as its function reads them next.
        let (time, l) = unsafe {
            let mut l = String::new();
            for (k, at) in ON_WATER.into_iter().enumerate() {
                let (a, b): (u64, u64) = (rd(seen + at), rd(seen + at + 8));
                for e in (a..b).step_by(0x10) {
                    let (d, strength): (u64, f32) = (rd(e), rd(e + 8));
                    let (p, half): ([f32; 3], f32) = (rd(d + 0x50), rd(d + 0x4C));
                    l += &format!(" {k}:{d:x}:{strength:.3}:{}:{:.1},{:.1},{:.1}:{half:.1}", rd::<u32>(d + 0x28), p[0], p[1], p[2]);
                }
            }
            (rd::<f64>(rd::<u64>(params + 0x10) + 0xD68), l)
        };
        let mut o = WATER_OUT.lock();
        if o.0.is_none() {
            o.0 = crate::run_dir().and_then(|d| std::fs::File::create(d.join("on_water.txt")).ok()).map(std::io::BufWriter::new);
        }
        if o.1 != l {
            if let Some(f) = o.0.as_mut() {
                let _ = writeln!(f, "{time:.4}{l}").and_then(|_| f.flush());
            }
            o.1 = l;
        }
    }
    if let Some(f) = own::on_water() {
        f(system, seen, params);
    }
}

/// Culls one section's decals on the card.
extern "sysv64" fn cull(quality: f32, section: u64, params: u64, view: u64, planes: u64) {
    if let Some(f) = own::cull() {
        f(quality, section, params, view, planes);
    }
    // SAFETY: the engine's section, job parameters and list of planes, as its own function reads them.
    unsafe {
        let list: u64 = rd(section + 0x20);
        let count: u32 = rd(list);
        let place = rd::<u64>(params + 0x38) + 0xa0 + rd::<u32>(section + 0x148) as u64 * 0xa8;
        let indices: u64 = rd(list + INDICES);
        let bits: u64 = rd(place);
        let Some(draws) = core().frames().and_then(|f| f.take_card(count.max(1) as u64 * DRAW, 16)) else {
            wr(place, 0u64);
            return crate::error!("native: no memory for {count} decals");
        };
        {
            let (a, b): (u64, u64) = rd(planes);
            let mut v = VIEW.lock();
            v.planes.clear();
            v.planes.extend((0..(b - a) / 16).map(|i| rd::<[f32; 4]>(a + i * 16)));
            let settings: u64 = rd(params + 0x48);
            v.eye = rd(rd::<u64>(params + 0x30) + 0xB8);
            v.scale = rd(rd::<u64>(params + 0x10) + 0xD8C);
            v.size = (rd::<u8>(settings + 0x434) != 0).then(|| rd::<f32>(settings + 0x438)).filter(|s| *s > 0.0);
            v.strength.retain(|x| x.0 != list);
            v.strength.push((list, quality));
        }
        let places = arranged(list).map_or(0, |a| a.at);
        ANSWERS.lock().push(Answer { places, bits, draws, count, indices: (indices >> 32) as u32, first: indices as u32 });
        // (Where the drawing looks for the bits it now finds the draws.)
        wr(place, draws);
    }
}

/// The job that culls them all.
extern "sysv64" fn cull_all(params: u64) {
    if let Some(f) = own::cull_all() {
        f(params);
    }
    let l = std::mem::take(&mut *ANSWERS.lock());
    // SAFETY: the engine's job parameters begin with its render context.
    let (Some(c), Some(one), false) = (of(unsafe { rd(params) }), VISIBLES.pipeline(), l.is_empty()) else { return };
    c.barrier();
    // (All sections in one dispatch, from a table, as the static world's.)
    let (mut table, mut touches, mut most) = (Vec::<[u32; 10]>::new(), Vec::new(), 0);
    for a in &l {
        if let (Some(b), Some(d)) = (address(a.bits), address(a.draws)) {
            let t = [
                Touch::Memory { from: a.bits, to: a.bits + a.count.div_ceil(32) as u64 * 4, how: How::Read },
                Touch::Memory { from: a.draws, to: a.draws + a.count as u64 * DRAW, how: How::Written },
            ];
            let p = address(a.places).filter(|_| a.places != 0).unwrap_or([0; 2]);
            table.push([b[0], b[1], d[0], d[1], p[0], p[1], a.count, a.indices, a.first, 0]);
            touches.extend_from_slice(&t);
            most = most.max(a.count.div_ceil(64));
        }
    }
    if !table.is_empty() {
        let at = core().frames().and_then(|f| f.take(table.len() as u64 * 40, 16));
        if let Some((at, a)) = at.and_then(|at| Some((at, address(at)?))) {
            // SAFETY: memory of this frame, ours alone, room for the table.
            unsafe { std::ptr::copy_nonoverlapping(table.as_ptr() as *const u32, at as *mut u32, table.len() * 10) };
            c.run("visible decals", one, &[a[0], a[1]], [most, table.len() as u32, 1], &touches);
        } else {
            static TOLD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if super::seldom(&TOLD) {
                crate::error!("native: no memory for a frame's table of decals");
            }
        }
    }
    c.barrier();
    if SEEN.swap(false, std::sync::atomic::Ordering::Relaxed) {
        seen(c, l.iter().map(|a| (a.draws, a.count)).collect());
    }
}

/// (`native decals seen`) of the next frame's decals, how many the card draws after its look at the depths.
pub static SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn seen(c: &mut gnm::context::Context, l: Vec<(u64, u32)>) {
    let n: u64 = l.iter().map(|x| x.1 as u64 * DRAW).sum();
    let Ok(back) = core().g.readback_buffer(n.max(4)) else { return };
    let back = Arc::new(back);
    let (to, from) = (back.clone(), l.clone());
    c.own_commands(move |c| {
        let mut at = 0;
        for &(draws, count) in &from {
            if let Some((b, o)) = core().space.find(draws) {
                c.copy_buffer(b, o, &to, at, count as u64 * DRAW);
            }
            at += count as u64 * DRAW;
        }
    });
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(400));
        // SAFETY: a readback buffer the card has written by now.
        let w = unsafe { std::slice::from_raw_parts(back.ptr() as *const u32, (n / 4) as usize) };
        let drawn = w.chunks(5).filter(|d| d[1] != 0).count();
        crate::info!("native: of {} decals in {} sections the card draws {drawn}", n / DRAW, l.len());
    });
}

/// Whether a decal can't be seen for where it is, as the culling program works it out before it looks at depths. Its bounds: a
/// box, whose half axes and middle are the columns of the first three rows; a sphere; the sizes on the screen between which it
/// fades.
fn hidden(m: &[[f32; 4]; 5], v: &View) -> bool {
    let [near, far, ..] = m[4];
    if near > far {
        let d = (0..3).map(|k| (m[3][k] - v.eye[k]).powi(2)).sum::<f32>().sqrt();
        // (A little more than the card lets through: what it is certain of it leaves out itself.)
        if v.size.unwrap_or(v.scale * m[3][3] / d.max(1e-6)) * 1.001 < far {
            return true;
        }
    }
    let column = |k: usize| [m[0][k], m[1][k], m[2][k]];
    let dot = |p: &[f32; 4], v: [f32; 3]| p[0] * v[0] + p[1] * v[1] + p[2] * v[2];
    v.planes.iter().any(|p| dot(p, column(3)) + p[3] > 1.001 * (dot(p, column(0)).abs() + dot(p, column(1)).abs() + dot(p, column(2)).abs()) + 0.01)
}

/// The box in the world about a decal's (its bounds: three half axes and the centre by columns, as `hidden` reads them).
fn reach(b: &[[f32; 4]; 5]) -> [f32; 6] {
    let mut o = [0.0; 6];
    for a in 0..3 {
        let r = b[a][0].abs() + b[a][1].abs() + b[a][2].abs();
        (o[a], o[a + 3]) = (b[a][3] - r, b[a][3] + r);
    }
    o
}
/// Decals in their order, each with the box about it, by kind: those of one kind together, wherever none of another kind that meets them in the world has to come
/// between. Within a bundle they keep their order, as those that meet do from bundle to bundle.
fn bundles<K: PartialEq>(l: &[([f32; 6], K)]) -> Vec<Vec<usize>> {
    let meet = |a: &[f32; 6], b: &[f32; 6]| (0..3).all(|k| a[k] <= b[k + 3] && b[k] <= a[k + 3]);
    let mut out: Vec<(&K, Vec<usize>)> = vec![];
    for (i, (r, k)) in l.iter().enumerate() {
        // (The last batch with one that meets it: it can't come before that.)
        let first = out.iter().rposition(|b| b.1.iter().any(|&j| meet(r, &l[j].0))).unwrap_or(0);
        match (first..out.len()).find(|&b| out[b].0 == k) {
            Some(b) => out[b].1.push(i),
            None => out.push((k, vec![i])),
        }
    }
    out.into_iter().map(|x| x.1).collect()
}

/// A list's decals as they are drawn.
struct Arranged {
    /// Each decal's place among the arguments.
    places: Vec<u32>,
    /// The card's: those places (four bytes each), and in their order the pointers to the decals' tables (eight bytes each); how many each bundle has.
    at: u64,
    pointers: u64,
    counts: u64,
    layers: Vec<Mutex<Vec<Bundle>>>,
}
struct Bundle {
    members: Vec<u32>,
    first: u32,
    /// Its word among the counts.
    number: u32,
    /// What its command needs, and under which circumstances that holds.
    prepared: Option<(u64, Prepared)>,
    /// Its decals differ in more than their tables: drawn one by one.
    never: bool,
}
/// Decals drawn in bundles (`native decals together|each`).
pub static TOGETHER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// What a list's decals are arranged as; None: they stay as they are numbered.
type Kept = Option<Arc<Arranged>>;
static ARRANGED: Mutex<BTreeMap<u64, Kept>> = Mutex::new(BTreeMap::new());

fn arranged(list: u64) -> Kept {
    let mut l = ARRANGED.lock();
    // SAFETY: the engine's list of decals, whole when its section is culled for the first time.
    l.entry(list).or_insert_with(|| unsafe { arrange(list) }.map(Arc::new)).clone()
}

/// Whether a decal's constants describe its box as `shaders::Variant::inside` has it: from the box as it is drawn, half a metre about its middle each way, to the
/// world (three rows), and from there into the box, x and y from -1 to 1 and z from 0 to 1.
///
/// # Safety
/// `table` is a decal's.
unsafe fn boxed(table: u64) -> bool {
    unsafe {
        let own: u64 = rd::<u64>(rd::<u64>(table + 0x10)) & 0xFFFF_FFFF_FFFF;
        let (out, into): ([[f32; 4]; 3], [[f32; 4]; 4]) = (rd(own), rd(own + 0x30));
        // One after the other: what becomes of the box's own places.
        let m: [[f32; 4]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| into[r][k] * out[k][c]).sum::<f32>() + if c == 3 { into[r][3] } else { 0.0 }));
        let is = [[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.5], [0.0, 0.0, 0.0, 1.0]];
        m.iter().flatten().zip(is.iter().flatten()).all(|(a, b)| (a - b).abs() < 0.01)
    }
}

/// # Safety
/// `list` is one of the engine's.
unsafe fn arrange(list: u64) -> Option<Arranged> {
    unsafe {
        let n = rd::<u32>(list) as usize;
        let (entries, bounds, tables): (u64, u64, u64) = (rd(list + ENTRIES), rd(list + BOUNDS), rd(list + TABLES_AT));
        // (An entry: the material, where its table lies, its value for the stencil. Of a material's technique 6, a decal's colours: its programs, its stages.)
        let kind = |i: usize| {
            let e = entries + i as u64 * 0x10;
            let material: u64 = rd(e);
            let of = material + 6 * 0x48;
            (rd::<u64>(of + 0x70), rd::<u64>(of + 0x90), rd::<u32>(of + 0x98), rd::<[u32; 2]>(material + 0x560), rd::<[u32; 3]>(material + 0x458), rd::<u8>(e + 10))
        };
        let layers: Vec<(usize, usize)> = (0..(END - BEGIN) / 4).map(|k| (rd::<u32>(list + BEGIN + k * 4) as usize, rd::<u32>(list + END + k * 4) as usize)).collect();
        // (Every one's constants have to say of its box what the programs' test takes them to.)
        if let Some(i) = (0..n).find(|&i| !boxed(tables + rd::<u16>(entries + i as u64 * 0x10 + 8) as u64 * 4)) {
            crate::warn!("native: decals of list {list:#x} aren't drawn in bundles: number {i} of {n} has another box");
            return None;
        }
        // (Every decal in one layer, or they stay as they are.)
        let mut of = vec![0u8; n];
        for &(a, b) in &layers {
            of.get_mut(a..b.max(a))?.iter_mut().for_each(|x| *x += 1);
        }
        if n == 0 || of.iter().any(|x| *x != 1) {
            return None;
        }
        let (mut places, mut pointers, mut counts, mut next) = (vec![0u32; n], vec![0u64; n], vec![], 0u32);
        let mut out = vec![];
        for (a, b) in layers {
            let l: Vec<_> = (a..b).map(|i| (reach(&rd(bounds + i as u64 * 0x50)), kind(i))).collect();
            let mut bs = vec![];
            for m in bundles(&l) {
                let first = next;
                for &k in &m {
                    places[a + k] = next;
                    pointers[next as usize] = tables + rd::<u16>(entries + (a + k) as u64 * 0x10 + 8) as u64 * 4;
                    next += 1;
                }
                counts.push(m.len() as u32);
                bs.push(Bundle { members: m.iter().map(|k| (a + k) as u32).collect(), first, number: counts.len() as u32 - 1, prepared: None, never: false });
            }
            out.push(Mutex::new(bs));
        }
        let c = core();
        let put = |w: &[u32]| {
            let at = c.arena.take(&c.space, w.len() as u64 * 4)?;
            c.arena.put(at, std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4)).ok()?;
            Some(at)
        };
        let pointers: Vec<u32> = pointers.iter().flat_map(|p| [*p as u32, (*p >> 32) as u32]).collect();
        Some(Arranged { at: put(&places)?, pointers: put(&pointers)?, counts: put(&counts)?, places, layers: out })
    }
}

/// Draws a section's decals of one layer.
extern "sysv64" fn draw(list: u64, draws: u64, layer: u32, params: u64) {
    /// The engine's function for one decal: its mark in the stencil, then its colours.
    type One = extern "sysv64" fn(u64, u64, u64, u64);
    if draws == 0 || without() {
        return;
    }
    let view = VIEW.lock().clone();
    if view.strength.iter().any(|x| x.0 == list && x.1 <= 0.0) {
        return;
    }
    // SAFETY: as in `cull`; the function is the game's.
    unsafe {
        let one: One = std::mem::transmute(base() + 0x1a8c60);
        let globals: u64 = rd(base() + 0x2ee3ce0);
        let (from, to): (u32, u32) = (rd(list + BEGIN + layer as u64 * 4), rd(list + END + layer as u64 * 4));
        let (entries, bounds): (u64, u64) = (rd(list + ENTRIES), rd(list + BOUNDS));
        let rc: u64 = rd(params);
        // (Ours is borrowed anew for each step: the game's functions reach it as well.)
        let Some(now) = of(rc).map(|c| c.circumstances(&[layer])) else { return };
        // (The states a decal is drawn with stand in the engine's globals; nothing but the targets changes.)
        let known = {
            let mut k = KNOWN.lock();
            let l = k.entry(list).or_default().clone();
            l.lock().resize(rd::<u32>(list) as usize, None);
            l
        };
        let mut known = known.lock();
        let arranged = arranged(list);
        let place = |i: usize| draws + arranged.as_ref().map_or(i as u64, |a| a.places[i] as u64) * DRAW;
        let mut n = 0;
        // Draws one decal as the engine does, its mark and its colours; keeps what those needed.
        let alone = |i: usize, known: &mut Vec<Option<(u64, Vec<Prepared>)>>| match &known[i] {
            Some((then, l)) if *then == now => {
                if let Some(c) = of(rc) {
                    l.iter().for_each(|p| c.draw_again(p, place(i)));
                }
            }
            _ => {
                of(rc).map(|c| c.drawn_by(place(i)));
                one(params, list, entries + i as u64 * 0x10, globals + 0x29c);
                let (l, settled) = of(rc).map(|c| c.drawn()).unwrap_or_default();
                known[i] = (settled && l.len() == 2).then_some((now, l));
            }
        };
        let trying = TELL_LAYERS.load(std::sync::atomic::Ordering::Relaxed) > 0 || DIRECT.load(std::sync::atomic::Ordering::Relaxed) || NOWHERE.load(std::sync::atomic::Ordering::Relaxed);
        if let Some(a) = arranged.as_ref().filter(|a| TOGETHER.load(std::sync::atomic::Ordering::Relaxed) && !trying && (layer as usize) < a.layers.len()) {
            for b in a.layers[layer as usize].lock().iter_mut() {
                let seen: Vec<usize> = b.members.iter().map(|&i| i as usize).filter(|&i| !hidden(&rd(bounds + i as u64 * 0x50), &view)).collect();
                n += seen.len();
                let Some(&head) = seen.first() else { continue };
                if let (Some((then, p)), Some(c)) = (&b.prepared, of(rc)) {
                    if *then == now && p.there() {
                        let (indices, wide) = p.indexed();
                        c.draw_counted(p, &Counted { draws: draws + b.first as u64 * DRAW, count: a.counts + b.number as u64 * 4, records: a.pointers + b.first as u64 * 8, most: b.members.len() as u32, indices, wide });
                        continue;
                    }
                }
                seen.iter().for_each(|&i| alone(i, &mut known));
                if let (false, Some((then, l)), Some(c)) = (b.never, &known[head], of(rc)) {
                    if *then == now && b.prepared.as_ref().is_none_or(|p| p.0 != now) {
                        let table = rd::<u64>(list + TABLES_AT) + rd::<u16>(entries + head as u64 * 0x10 + 8) as u64 * 4;
                        b.prepared = c.together(&l[1], table).map(|p| (now, p));
                        b.never = b.prepared.is_none();
                    }
                }
            }
            wr(rc + 0x1C0, 0u64);
            wr(rc + 0x1C8, u32::MAX);
            COUNT.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            OF.fetch_add((to - from) as usize, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        // (`native decals tell`: how the layer's draws change pipelines and programs, once.)
        let telling = TELL_LAYERS.load(std::sync::atomic::Ordering::Relaxed) > 0 && TELL_LAYERS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed) > 0;
        let mut seq: Vec<(usize, u64, u64)> = vec![];
        // (With it: each decal's box in the world, its colours' pipeline and state, how many registers they have.)
        let mut placed: Vec<([f32; 6], String)> = vec![];
        let mut states: Vec<String> = vec![];
        // (`native decals nowhere`, a trial: what starting them costs, without their pixels.)
        let was = NOWHERE.load(std::sync::atomic::Ordering::Relaxed).then(|| of(rc).map(|c| c.nowhere(None))).flatten();
        for i in from as usize..to as usize {
            if hidden(&rd(bounds + i as u64 * 0x50), &view) {
                continue;
            }
            n += 1;
            let arguments = place(i);
            match &known[i] {
                Some((then, l)) if *then == now => {
                    if telling {
                        if TABLES.fetch_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |n| n.checked_sub(1)).is_ok() {
                            l.iter().for_each(tables);
                        }
                        let m: [[f32; 4]; 5] = rd(bounds + i as u64 * 0x50);
                        placed.push((reach(&m), l.last().map_or(String::new(), |p| format!("{} {}", p.sameness().0, p.sameness().1))));
                        seq.extend(l.iter().map(|p| { let (pl, _) = p.sameness(); let (v, px) = p.programs(); (pl, v, px.map_or(0, |x| x.0)) }));
                        if states.is_empty() {
                            states.extend(l.iter().map(|p| p.sameness().1));
                        }
                    }
                    if let Some(c) = of(rc) {
                        if DIRECT.load(std::sync::atomic::Ordering::Relaxed) {
                            // (A trial: drawn whatever the card says, without its arguments.)
                            let ix: u64 = rd(list + INDICES);
                            l.iter().for_each(|p| c.draw_given(p, (ix >> 32) as u32, ix as u32, 1));
                        } else {
                            l.iter().for_each(|p| c.draw_again(p, arguments));
                        }
                    }
                }
                _ => alone(i, &mut known),
            }
        }
        if let (Some(w), Some(c)) = (was, of(rc)) {
            c.nowhere(Some(w));
        }
        if telling && !seq.is_empty() {
            let changes = seq.windows(2).filter(|w| w[0].0 != w[1].0).count();
            let pipelines = seq.iter().map(|x| x.0).collect::<std::collections::HashSet<_>>().len();
            let pixels = seq.iter().map(|x| x.2).collect::<std::collections::HashSet<_>>().len();
            let marks_same = seq.chunks(2).filter(|c| c.len() == 2 && c[0].0 == c[1].0).count();
            crate::info!("native: decals of layer {layer}, list {list:#x}: {} in view of {}, {} bundles", placed.len(), to - from, bundles(&placed).len());
            crate::info!("native: decals of layer {layer}: {} draws, {changes} changes of pipeline, {pipelines} pipelines, {pixels} pixel programs; {marks_same} decals draw both with one pipeline; first: {:x?}; states {states:?}", seq.len(), &seq[..seq.len().min(4)]);
        }
        // (The engine's own memory of the index buffer holds no longer.)
        wr(rc + 0x1C0, 0u64);
        wr(rc + 0x1C8, u32::MAX);
        COUNT.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        OF.fetch_add((to - from) as usize, std::sync::atomic::Ordering::Relaxed);
    }
}
/// Decals drawn to no pixel, to measure what starting them costs (`native decals nowhere|somewhere`; a trial).
pub static NOWHERE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// So many decals more say where the tables of their programs lie (with `native decals tell`).
pub static TABLES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Where a kept draw's tables lie, two steps deep: which of the game's memories each address is in.
fn tables(p: &Prepared) {
    let place = |a: u64| {
        if super::memory::shown(a) {
            "THE PC'S"
        } else if (super::memory::CARD..super::memory::CARD_END).contains(&a) {
            "card (copied)"
        } else if (gnm::arena::START..gnm::arena::END).contains(&a) {
            "arena"
        } else if (0x1_0000_0000..0x4_0000_0000).contains(&a) {
            "this frame's"
        } else {
            ""
        }
    };
    let (v, px) = p.programs();
    let i = p.indexed();
    let mut s = format!("\n  indices {:#x} ({} bits) {}", i.0, if i.1 { 32 } else { 16 }, place(i.0));
    for (stage, w) in p.told().iter().enumerate() {
        s += &format!("\n  {} {:016x} registers {w:x?}", ["vertex", "pixel"][stage], if stage == 0 { v } else { px.map_or(0, |x| x.0) });
        let mut seen = vec![];
        let mut next: Vec<(u64, u32)> = w.windows(2).map(|x| (x[0] as u64 | (x[1] as u64) << 32, 0)).filter(|x| !place(x.0).is_empty()).collect();
        while let Some((a, deep)) = next.pop() {
            if seen.contains(&a) || seen.len() > 40 {
                continue;
            }
            seen.push(a);
            s += &format!("\n    {}{a:#x} {}", "  ".repeat(deep as usize), place(a));
            // (An arena's memory is the card's alone.)
            if deep < 3 && place(a) != "arena" {
                for i in (0..0x60).step_by(8) {
                    let (Some(x), Some(y)) = (core().space.read(a + i), core().space.read(a + i + 4)) else { continue };
                    let q = x as u64 | (y as u64) << 32;
                    // (A pointer, or the first half of a V#, whose stride and swizzle stand above the address.)
                    for q in [q, q & 0xFFF_FFFF_FFFF] {
                        if !place(q).is_empty() && q & 3 == 0 {
                            next.push((q, deep + 1));
                        }
                    }
                }
            }
        }
    }
    crate::info!("native: a decal's tables:{s}");
}
/// Layers left to describe (`native decals tell`).
pub static TELL_LAYERS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The decals left out, to measure what they cost (`native without decals`; tests only).
pub static OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Drawn with arguments of the processor's, not the card's (`native without indirect`; a trial of what reading them costs).
pub static DIRECT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn without() -> bool {
    OFF.load(std::sync::atomic::Ordering::Relaxed)
}
/// What the draws of each decal of a list need, and under which circumstances that holds.
type Decals = Arc<Mutex<Vec<Option<(u64, Vec<Prepared>)>>>>;
static KNOWN: Mutex<BTreeMap<u64, Decals>> = Mutex::new(BTreeMap::new());
/// A section's decals are gone, or it has others.
pub fn forget(list: u64) {
    KNOWN.lock().remove(&list);
    if let Some(Some(a)) = ARRANGED.lock().remove(&list) {
        for p in [a.at, a.pointers, a.counts] {
            core().arena.give(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decals_that_meet_keep_their_order() {
        let at = |x: f32, k: u8| ([x, 0.0, 0.0, x + 1.0, 1.0, 1.0], k);
        // Apart: by kind, whatever the order.
        assert_eq!(bundles(&[at(0.0, 1), at(5.0, 2), at(10.0, 1), at(15.0, 2)]), [vec![0, 2], vec![1, 3]]);
        // The third meets the second, of another kind: it can't join the first's bundle before that.
        assert_eq!(bundles(&[at(0.0, 1), at(5.0, 2), at(5.5, 1), at(15.0, 1)]), [vec![0, 3], vec![1], vec![2]]);
        // One kind over itself stays one bundle, in its order.
        assert_eq!(bundles(&[at(0.0, 1), at(0.5, 1), at(0.7, 1)]), [vec![0, 1, 2]]);
    }
}

/// Decals recorded, and there were, since this was last asked.
static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static OF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub fn counts() -> (usize, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    (COUNT.swap(0, Relaxed), OF.swap(0, Relaxed))
}
