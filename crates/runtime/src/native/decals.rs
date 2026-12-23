//! Decals of the static world. On the console the processor waits, in the middle of the frame, for the card to say which of
//! them can be seen, and then records those. Here it records all that lie within the view, and the card's answer goes straight
//! into the number of instances of each draw.

use super::calls::of;
use super::own::{VISIBLE, VISIBLES, address};
use super::patch::{base, own, rd, wr};
use super::core;
use gnm::context::Prepared;
use gnm::shaders::{How, Touch};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::Arc;

own! {
    cull_all(also): 0xc5200, fn(u64), cull_all;
    cull(also): 0x19c7e0, fn(f32, u64, u64, u64, u64), cull;
    draw: 0x1a8a40, fn(u64, u64, u32, u64), draw;
}

/// What the engine's list of a section's decals holds: how many, each one's material and tables (0x10 bytes), their bounds (0x50
/// bytes), the index range of the box they are all drawn with, and for each layer where its decals begin and end.
const ENTRIES: u64 = 8;
const BOUNDS: u64 = 0x28;
const INDICES: u64 = 0x48;
const BEGIN: u64 = 0x50;
const END: u64 = 0x80;

/// The bytes of arguments for one draw.
const DRAW: u64 = 20;

struct Answer {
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
        ANSWERS.lock().push(Answer { bits, draws, count, indices: (indices >> 32) as u32, first: indices as u32 });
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
    let (Some(c), Some(p), false) = (of(unsafe { rd(params) }), VISIBLE.pipeline(), l.is_empty()) else { return };
    c.barrier();
    // (All sections in one dispatch, from a table, as the static world's: `native gather each` goes back to one each.)
    let one = VISIBLES.pipeline().filter(|_| !super::statics::EACH.load(std::sync::atomic::Ordering::Relaxed));
    let (mut table, mut touches, mut most) = (Vec::<[u32; 8]>::new(), Vec::new(), 0);
    for a in &l {
        if let (Some(b), Some(d)) = (address(a.bits), address(a.draws)) {
            let t = [
                Touch::Memory { from: a.bits, to: a.bits + a.count.div_ceil(32) as u64 * 4, how: How::Read },
                Touch::Memory { from: a.draws, to: a.draws + a.count as u64 * DRAW, how: How::Written },
            ];
            if one.is_some() {
                table.push([b[0], b[1], d[0], d[1], a.count, a.indices, a.first, 0]);
                touches.extend_from_slice(&t);
                most = most.max(a.count.div_ceil(64));
                continue;
            }
            c.run("visible decals", p, &[b[0], b[1], d[0], d[1], a.count, a.indices, a.first], [a.count.div_ceil(64), 1, 1], &t);
        }
    }
    if let (Some(one), false) = (one, table.is_empty()) {
        let at = core().frames().and_then(|f| f.take(table.len() as u64 * 32, 16));
        if let Some((at, a)) = at.and_then(|at| Some((at, address(at)?))) {
            // SAFETY: memory of this frame, ours alone, room for the table.
            unsafe { std::ptr::copy_nonoverlapping(table.as_ptr() as *const u32, at as *mut u32, table.len() * 8) };
            c.run("visible decals", one, &[a[0], a[1]], [most, table.len() as u32, 1], &touches);
        } else {
            crate::error!("native: no memory for a frame's table of decals");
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
        let mut n = 0;
        // (`native decals tell`: how the layer's draws change pipelines and programs, once.)
        let telling = TELL_LAYERS.load(std::sync::atomic::Ordering::Relaxed) > 0 && TELL_LAYERS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed) > 0;
        let mut seq: Vec<(usize, u64, u64)> = vec![];
        let mut states: Vec<String> = vec![];
        // (`native decals nowhere`, a trial: what starting them costs, without their pixels.)
        let was = NOWHERE.load(std::sync::atomic::Ordering::Relaxed).then(|| of(rc).map(|c| c.nowhere(None))).flatten();
        for i in from as usize..to as usize {
            if hidden(&rd(bounds + i as u64 * 0x50), &view) {
                continue;
            }
            n += 1;
            let arguments = draws + i as u64 * DRAW;
            match &known[i] {
                Some((then, l)) if *then == now => {
                    if telling {
                        if TABLES.fetch_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |n| n.checked_sub(1)).is_ok() {
                            l.iter().for_each(tables);
                        }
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
                _ => {
                    of(rc).map(|c| c.drawn_by(arguments));
                    one(params, list, entries + i as u64 * 0x10, globals + 0x29c);
                    let (l, settled) = of(rc).map(|c| c.drawn()).unwrap_or_default();
                    known[i] = (settled && l.len() == 2).then_some((now, l));
                }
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
}

/// Decals recorded, and there were, since this was last asked.
static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static OF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub fn counts() -> (usize, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    (COUNT.swap(0, Relaxed), OF.swap(0, Relaxed))
}
