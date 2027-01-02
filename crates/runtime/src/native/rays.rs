//! Ray-traced shadows of the sun and ambient occlusion in this game's frame: what there is for rays to meet, and where the results go. The rays are the `rays` crate's.
//!
//! - **What rays know**: whatever the engine draws with plain corners and three rows of four numbers, and without holes (`gnm::casters`). The static world's pieces are taken
//!   up when a section comes (`statics`, `Rays`): each mesh is sorted once, 5,106 of them with 6.7 million triangles at the plain, however often it stands there, and the
//!   card itself puts those into the world its culling saw this frame, in the sun's maps or in the view. Things that move come from the draws into the sun's maps and the
//!   main depth; bodies skinned on the card and cloth are sorted anew each frame (`moving`).
//! - **What they don't know** (leaves, grass, fur, what sways) stays with the sun's maps: the engine's lookup is shown a second set of them with only that
//!   (`casters::SPLIT`), and what rays find goes in where it is darker.
//! - **Where**: behind `sunshadowresolve`, whose result every light takes (`kRTT_SunShadowResolve`, the first channel), and in front of `ambientshadow`, which takes the
//!   engine's own occlusion from `kRTT_SSAO` (the fourth). Only the lights ask for it: fog, particles and water have the maps.
//! - The commands are made later than the lists are written, for the whole frame at once: by then all is known that was drawn in it.

use super::core;
use super::own::Own;
use super::patch::rd;
use gnm::casters::{self, Caster, Rows};
use gnm::context::Context;
use gnm::gpu::{Access, Buffer, Commands};
use gnm::programs::Program;
use gnm::textures::{Texture, Use};
use parking_lot::{Condvar, Mutex};
use rays::{Built, Kind, Light, Mesh, Room, Scene, To, Want, two};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};

/// What is wanted. (The occlusion for every second pixel across and down: as large as the engine's own is.)
pub static SHADOWS: AtomicBool = AtomicBool::new(false);
pub static OCCLUSION: AtomicBool = AtomicBool::new(false);
/// How far the occlusion's rays go (metres), how many a point sends; how wide the sun is (degrees across), how far off things cast its shadows (`native rays ...`).
pub static REACH: AtomicU32 = AtomicU32::new(1.5f32.to_bits());
pub static MANY: AtomicU32 = AtomicU32::new(4);
pub static WIDTH: AtomicU32 = AtomicU32::new(0.6f32.to_bits());
pub static FAR: AtomicU32 = AtomicU32::new(400f32.to_bits());
/// The occlusion to this power is as strong on the whole as the game's own (at the plain and the third colossus 0.84 and 0.76 on average, by the rays 0.88 and 0.78).
pub static POWER: AtomicU32 = AtomicU32::new(1.4f32.to_bits());
/// Instead of the occlusion whether the triangles lie where the picture shows them.
pub static CHECK: AtomicBool = AtomicBool::new(false);
static FAILED: AtomicBool = AtomicBool::new(false);

/// `sunshadowresolve` (with and without the map right before the camera), `ambientshadow` (without and with somebody to cast one).
pub const RESOLVES: [u64; 2] = [0xdb2f277ff052fddc, 0x06f56138dd432807];
pub const AMBIENT: [u64; 2] = [0x6e6eb1dcbf5d6b28, 0xd546271386319919];
/// `cs_skinning`.
const SKINS: u64 = 0x4333aa8ac0be2cbd;

static CAMERA: Own = Own::new("rays_camera", include_bytes!("programs/rays_camera.spv"));
static ROWS: Own = Own::new("rays_rows", include_bytes!("programs/rays_rows.spv"));
static STATICS: Own = Own::new("rays_statics", include_bytes!("programs/rays_statics.spv"));

/// Whether the card can.
pub fn can() -> bool {
    super::CORE.get().is_some_and(|c| c.g.caps.rays)
}
/// The player's choices, at the start.
pub fn begin() {
    let s = crate::config::settings();
    SHADOWS.store(s.ray_traced_shadows, Relaxed);
    OCCLUSION.store(s.ray_traced_occlusion, Relaxed);
}

pub fn on() -> bool {
    casters::ON.load(Relaxed)
}

/// A frame has been recorded: what holds for the next one.
pub fn next_frame() {
    let g = core().g;
    let wanted = (SHADOWS.load(Relaxed) || OCCLUSION.load(Relaxed)) && !FAILED.load(Relaxed);
    if wanted && !g.caps.rays {
        FAILED.store(true, Relaxed);
        crate::warn!("native: the graphics card or its driver has no ray tracing: the game's own shadows and occlusion stay");
    }
    let on = wanted && g.caps.rays;
    if casters::ON.swap(on, AcqRel) != on {
        crate::info!("native: rays {}", if on { "are asked from now on" } else { "are asked no longer" });
        if !on {
            casters::SPLIT.store(false, Relaxed);
        }
        // (Sections know their meshes' numbers only while rays are asked.)
        super::statics::again();
        if !on {
            *STATE.lock() = None;
            *casters::OTHER.lock() = None;
        }
    }
    if on {
        let ready = STATE.lock().as_ref().is_some_and(|s| s.ready);
        let shadows = SHADOWS.load(Relaxed) && ready && second_maps();
        if casters::SPLIT.swap(shadows, Relaxed) != shadows {
            crate::info!("native: the sun's shadows by {}", if shadows { "rays, but for what they don't know" } else { "its maps" });
        }
    }
    casters::EPOCH.fetch_add(1, AcqRel);
}

/// One of the engine's targets by its name.
pub(super) fn named(name: &str) -> Option<Arc<Texture>> {
    static SEEN: Mutex<Option<HashMap<String, Arc<Texture>>>> = Mutex::new(None);
    let mut g = SEEN.lock();
    let m = g.get_or_insert_with(HashMap::new);
    m.retain(|_, t| !t.gone.load(Relaxed));
    if let Some(t) = m.get(name) {
        return Some(t.clone());
    }
    let mut found = None;
    core().textures.each(|_, t| {
        if found.is_none() && !t.gone.load(Relaxed) && t.name == name {
            found = Some(t.clone());
        }
    });
    if let Some(t) = &found {
        m.insert(name.to_string(), t.clone());
    }
    found
}

/// The sun's maps' second set, as large as the first. False: there are none.
fn second_maps() -> bool {
    let Some(main) = named("kRTT_CascadedShadow") else { return false };
    let mut o = casters::OTHER.lock();
    if o.as_ref().is_some_and(|o| Arc::ptr_eq(&o.0, &main)) {
        return true;
    }
    let c = core();
    *o = None;
    let layers = main.image.desc.layers;
    match c.textures.make("kRTT_CascadedShadow without what rays know", main.t, layers, Use::Depth, false) {
        Ok(n) => {
            let Some(t) = c.textures.get(n) else { return false };
            crate::info!("native: a second set of the sun's maps, {} x {} x {layers}", main.t.width, main.t.height);
            *o = Some((main, t));
            true
        }
        Err(e) => {
            crate::error!("native: {e}");
            false
        }
    }
}

// --- What is known of a frame before its commands are made ---------------------------------------------------------------------

/// Sets of corners made anew each frame, and the frame that was last seen in.
static MOVING: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
/// These corners are this frame's alone (the game's address): a body's, cloth.
pub fn moves(corners: u64) {
    if on() {
        MOVING.lock().get_or_insert_with(HashMap::new).insert(corners, casters::EPOCH.load(Relaxed));
    }
}

/// A section of the static world the engine's culling looked at: what was seen of it, by view (0 to 3 the sun's maps, 4 the main one), its pieces, how many.
#[derive(Clone, Copy)]
pub struct Seen {
    pub seen: [u64; 5],
    pub pieces: u64,
    pub n: u32,
}
static SECTIONS: [Mutex<(u64, Vec<(u64, Seen)>)>; 4] = [const { Mutex::new((0, Vec::new())) }; 4];
pub fn saw(section: u64, view: usize, bits: u64, pieces: u64, n: u32) {
    let e = casters::EPOCH.load(Acquire);
    let mut l = SECTIONS[e as usize % 4].lock();
    if l.0 != e {
        *l = (e, Vec::new());
    }
    match l.1.iter_mut().find(|s| s.0 == section) {
        Some(s) => s.1.seen[view] = bits,
        None => {
            let mut seen = [0; 5];
            seen[view] = bits;
            l.1.push((section, Seen { seen, pieces, n }));
        }
    }
}

/// Meshes of the static world: their numbers, taken and given back.
pub fn take(l: &[Option<Caster>]) -> Vec<u32> {
    let mut g = STATE.lock();
    if g.is_none() {
        match State::new() {
            Ok(s) => *g = Some(s),
            Err(e) => {
                fail(&e);
                return vec![0; l.len()];
            }
        }
    }
    // (`SOTC_RAYS_LATE=FRAMES`, a test: their turn comes so much later, and much has moved by then.)
    static LATE: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| std::env::var("SOTC_RAYS_LATE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8));
    let s = g.as_mut().unwrap();
    l.iter().map(|c| c.and_then(|c| mesh(&c)).map_or(0, |m| s.scene.take(&m, *LATE))).collect()
}
pub fn give(l: &[u32]) {
    if let Some(s) = STATE.lock().as_mut() {
        l.iter().filter(|n| **n != 0).for_each(|n| s.scene.give(*n));
    }
}

/// Where on the card the game's address leads now.
fn at(a: u64) -> Option<u64> {
    // (A mesh's data may lie anywhere, and where it is now holds for this frame's builds alone: it is kept there four frames after it moved.)
    if let Some((b, at, _)) = core().arena.still.as_ref().and_then(|s| s.find(a)) {
        return Some(b.address + at);
    }
    let (b, at) = core().space.find(a)?;
    Some(b.address + at)
}
/// By the game's addresses, which stay (`rays::Find`).
fn mesh(c: &Caster) -> Option<Mesh> {
    let m = Mesh { corners: c.corners, step: c.step, room: c.room, indices: c.indices, wide: c.wide, count: c.count };
    (m.good() && at(c.corners).is_some() && at(c.indices).is_some()).then_some(m)
}

// --- The game's dispatches ------------------------------------------------------------------------------------------------------

/// The last frame that looked the sun's shadows up, and the last one whose rays for them were recorded.
static LOOKED_UP: AtomicU64 = AtomicU64::new(0);
static DONE: (Mutex<u64>, Condvar) = (Mutex::new(0), Condvar::new());

fn pointer(a: u64) -> Option<u64> {
    let s = &core().space;
    Some(s.read(a)? as u64 | ((s.read(a + 4)? & 0xFFFF) as u64) << 32)
}
fn table(user: &[u32; 16]) -> u64 {
    user[0] as u64 | ((user[1] & 0xFFFF) as u64) << 32
}
/// Of the view's block the last word of the description of the sun's maps: their number.
const MAPS: u64 = 0x89C;

/// In front of a dispatch of the game's.
pub fn before(c: &mut Context, p: &'static Program, user: &[u32; 16]) {
    if !on() {
        return;
    }
    if p.code == SKINS {
        // (The table in its last registers names the corners it writes.)
        let n = (p.registers as usize).min(16);
        if n >= 2 {
            let t = user[n - 2] as u64 | ((user[n - 1] & 0xFFFF) as u64) << 32;
            if let (Some(a), Some(b)) = (core().space.read(t + 0x20), core().space.read(t + 0x24)) {
                moves(a as u64 | ((b & 0xFFF) as u64) << 32);
            }
        }
        return;
    }
    let e = casters::EPOCH.load(Acquire);
    if RESOLVES.contains(&p.code) && casters::SPLIT.load(Relaxed) {
        let Some(view) = pointer(table(user)) else { return };
        let Some(other) = casters::OTHER.lock().as_ref().map(|o| o.1.slots.first) else { return };
        let Some((b, at)) = core().space.find(view + MAPS) else { return };
        c.along(p.code, move |c| number(c, b, at, other));
    } else if AMBIENT.contains(&p.code) && OCCLUSION.load(Relaxed) {
        // (Its own table: +0 the view's block, always the same one; the shorter program never looks there.)
        static VIEW: AtomicU64 = AtomicU64::new(0);
        let view = pointer(table(user)).filter(|v| core().space.find(*v + MAPS).is_some() && *v > 1 << 32).unwrap_or(VIEW.load(Relaxed));
        if view == 0 {
            return;
        }
        VIEW.store(view, Relaxed);
        c.along(p.code, move |c| run(c, e, view, Kind::Occlusion));
    }
}
/// Behind one.
pub fn behind(c: &mut Context, p: &'static Program, user: &[u32; 16]) {
    if !RESOLVES.contains(&p.code) || !casters::SPLIT.load(Relaxed) {
        return;
    }
    let Some(view) = pointer(table(user)) else { return };
    let Some(main) = casters::OTHER.lock().as_ref().map(|o| o.0.slots.first) else { return };
    let Some((b, at)) = core().space.find(view + MAPS) else { return };
    let e = casters::EPOCH.load(Acquire);
    LOOKED_UP.store(e, Release);
    c.along(p.code, move |c| {
        number(c, b, at, main);
        run(c, e, view, Kind::Shadows);
    });
}
fn number(c: &mut Commands, b: &Buffer, at: u64, n: u32) {
    c.buffers(Access::Work, Access::CopyTo);
    c.barriers();
    c.write_buffer(b, at, &[n]);
    c.buffers(Access::CopyTo, Access::Work);
    c.barriers();
}

// --- While the commands are made -----------------------------------------------------------------------------------------------

struct State {
    scene: Scene,
    light: Light,
    /// How this picture is seen, and what is kept of that for the next frame's.
    camera: Buffer,
    last: Buffer,
    /// (Behind which point the card is done with it; whether this frame uses it.)
    tables: Vec<(gnm::gpu::Point, Option<Buffer>, bool)>,
    /// Where things stand that move, this frame.
    rows: Option<Buffer>,
    /// The frame whose triangles are ready.
    of: u64,
    built: Built,
    /// All that was there when rays were switched on has been sorted: from then on they make the shadows.
    ready: bool,
    told: std::time::Instant,
    frames: u32,
    cpu: std::time::Duration,
    counts: [usize; 3],
}
static STATE: Mutex<Option<State>> = Mutex::new(None);

fn fail(e: &str) {
    crate::error!("native: rays stop: {e}");
    FAILED.store(true, Relaxed);
}

/// The rays of one kind for frame `e`, whose view's block stands at `view`.
fn run(c: &mut Commands, e: u64, view: u64, kind: Kind) {
    // (The two may be recorded by two threads. The card does the shadows first; so what both need is made with them, if there are any.)
    let picture = crate::upscale::picture();
    if kind == Kind::Occlusion && LOOKED_UP.load(Acquire) == e {
        let mut d = DONE.0.lock();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while *d != e && !DONE.1.wait_until(&mut d, until).timed_out() {}
    }
    let t = std::time::Instant::now();
    let r = {
        let mut g = STATE.lock();
        match g.as_mut() {
            Some(s) => s.picture(c, e, view, kind, picture > 0).map(|_| {
                s.frames += (picture == 0) as u32;
                s.cpu += t.elapsed();
            }),
            None => Ok(()),
        }
    };
    if kind == Kind::Shadows {
        *DONE.0.lock() = e;
        DONE.1.notify_all();
    }
    if let Err(x) = r {
        if picture == 0 {
            fail(&x);
        }
    }
}

impl State {
    fn new() -> Result<State, String> {
        let g = core().g;
        Ok(State {
            scene: Scene::new(g, at)?,
            light: Light::new(g)?,
            camera: g.buffer(256)?,
            last: g.buffer(256)?,
            tables: Vec::new(),
            rows: None,
            of: 0,
            built: Built::default(),
            ready: false,
            told: std::time::Instant::now(),
            frames: 0,
            cpu: Default::default(),
            counts: [0; 3],
        })
    }

    fn picture(&mut self, c: &mut Commands, e: u64, view: u64, kind: Kind, between: bool) -> Result<(), String> {
        let depth = named("kRTT_MainDepth").ok_or("no kRTT_MainDepth")?;
        let to = named(if kind == Kind::Shadows { "kRTT_SunShadowResolve" } else { "kRTT_SSAO" }).ok_or("no image for the result")?;
        let normals = named("kRTT_Normal_Roughness").ok_or("no kRTT_Normal_Roughness")?;
        if between && self.of == 0 {
            return Ok(());
        }
        let size = (depth.t.width, depth.t.height);
        let first = !between && self.of != e;
        if first {
            self.light.begin();
        }
        // How it is seen. (Once a picture for what is kept of it: with the first of the two kinds.)
        let (v, l, t) = (two(at(view).ok_or("no address of the view's block")?), two(self.last.address), two(self.camera.address));
        let p = CAMERA.pipeline().ok_or("no program for the camera")?;
        c.buffers(Access::Work, Access::Storage);
        c.barriers();
        if first {
            // (Before the last frame's view is written over: it belongs to both kinds.)
            c.compute(p, &[v[0], v[1], l[0], l[1], t[0], t[1], size.0, size.1, 0], 1, 1, 1);
        } else if between && kind == Kind::Shadows || between && LOOKED_UP.load(Relaxed) != e {
            c.compute(p, &[v[0], v[1], l[0], l[1], t[0], t[1], size.0, size.1, 1], 1, 1, 1);
        }
        c.buffers(Access::Storage, Access::Storage);
        c.barriers();
        if first {
            self.of = e;
            self.triangles(c, e)?;
        }
        if self.built.tree == 0 {
            return Ok(());
        }
        self.light.checks = CHECK.load(Relaxed);
        let f = |x: &AtomicU32| f32::from_bits(x.load(Relaxed));
        let want = Want {
            size,
            camera: self.camera.address,
            depth: depth.slots.first,
            normals: normals.slots.first,
            none: 0.0,
            every: if kind == Kind::Shadows { 1 } else { 2 },
            rays: MANY.load(Relaxed).clamp(1, 64),
            reach: f(&REACH),
            width: (f(&WIDTH) * 0.5).to_radians().sin(),
            far: f(&FAR),
        };
        self.light.trace(c, &self.built, kind, &want, between)?;
        self.light.put(c, kind, &To { image: to.slots.first, size: (to.t.width, to.t.height), power: f(&POWER) });
        if first {
            self.tell();
        }
        Ok(())
    }

    /// Words for the card, in memory it is done with.
    fn table(&mut self, words: &[u32]) -> Result<u64, String> {
        let g = core().g;
        let need = (words.len() as u64 * 4).max(16);
        let i = match self.tables.iter_mut().position(|t| !t.2 && t.1.as_ref().is_some_and(|b| b.size >= need) && g.passed(&mut t.0)) {
            Some(i) => i,
            None => {
                self.tables.push((g.point(), Some(g.upload_buffer(need.next_power_of_two().max(16384))?), false));
                self.tables.len() - 1
            }
        };
        self.tables[i].2 = true;
        let b = self.tables[i].1.as_ref().unwrap();
        // SAFETY: room for as much, and nobody reads it any more.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), b.ptr() as *mut u32, words.len()) };
        Ok(b.address)
    }

    /// Makes the frame's triangles ready.
    fn triangles(&mut self, c: &mut Commands, e: u64) -> Result<(), String> {
        let g = core().g;
        self.scene.begin();
        let l = casters::of_frame(e);
        self.counts = [l.len(), 0, 0];
        let mut words: Vec<u32> = Vec::with_capacity(l.len() * 4);
        let mut things: Vec<(Mesh, bool)> = Vec::with_capacity(l.len());
        {
            let mut m = MOVING.lock();
            let m = m.get_or_insert_with(HashMap::new);
            m.retain(|_, n| *n + 8 > e);
            for k in &l {
                let (from, i, list) = match k.rows {
                    Rows::At(a) => (at(a), 0, 0),
                    Rows::Of(v, i) => (at(v), i, 1),
                };
                let (Some(x), Some(from)) = (mesh(k), from) else { continue };
                words.extend(two(from));
                words.extend([i, list]);
                // (What lies in memory both see is written anew by the processor.)
                things.push((x, m.contains_key(&k.corners) || core().space.shared(k.corners)));
            }
        }
        if !things.is_empty() {
            let need = things.len() as u64 * 48;
            if self.rows.as_ref().is_none_or(|b| b.size < need) {
                self.rows = Some(g.buffer((need * 2).max(1 << 16))?);
            }
            let to = self.rows.as_ref().unwrap().address;
            for (i, (x, moves)) in things.iter().enumerate() {
                if *moves {
                    self.counts[1] += 1;
                    self.scene.moving(x, to + i as u64 * 48);
                } else {
                    self.scene.stand(x, to + i as u64 * 48);
                }
            }
            let (from, to, p) = (two(self.table(&words)?), two(to), ROWS.pipeline().ok_or("no program for where things stand")?);
            c.compute(p, &[from[0], from[1], to[0], to[1], things.len() as u32], (things.len() as u32).div_ceil(64), 1, 1);
        }
        let sections: Vec<Seen> = {
            let mut l = SECTIONS[e as usize % 4].lock();
            if l.0 == e { std::mem::take(&mut l.1).into_iter().map(|x| x.1).collect() } else { Vec::new() }
        };
        self.counts[2] = sections.len();
        // Their table, in memory the card is done with.
        let mut words: Vec<u32> = Vec::with_capacity(sections.len() * 14);
        let mut groups = 0;
        for s in &sections {
            let Some(pieces) = at(s.pieces) else { continue };
            for b in s.seen {
                words.extend(two(if b == 0 { 0 } else { at(b).unwrap_or(0) }));
            }
            words.extend(two(pieces));
            words.extend([s.n, groups]);
            groups += s.n.div_ceil(64);
        }
        let n = words.len() as u32 / 14;
        let from = two(self.table(&words)?);
        let p = STATICS.pipeline().ok_or("no program for the static world's pieces")?;
        let scene = &mut self.scene;
        self.built = self.light.timed(c, 0, |_, c| {
            scene.build(c, |c: &mut Commands, r: &Room| {
                if groups > 0 {
                    let (a, b, k) = (two(r.trees), two(r.places), two(r.count));
                    c.compute(p, &[from[0], from[1], a[0], a[1], b[0], b[1], k[0], k[1], n, r.most], groups, 1, 1);
                }
                Ok(())
            })
        })?;
        for t in &mut self.tables {
            if t.2 {
                *t = (g.point(), t.1.take(), false);
            }
        }
        self.ready |= self.scene.kept().2 == 0 && n > 0;
        Ok(())
    }

    fn tell(&mut self) {
        if self.told.elapsed().as_secs() < 5 {
            return;
        }
        let ((bytes, kept, wanted), t, b) = (self.scene.kept(), self.light.times, &self.built);
        crate::info!(
            "native: rays: {} places ({} draws, {} of them moving in themselves with {} thousand triangles; {} sections); {kept} meshes kept in {} MiB, {wanted} to come; of the card {:.2} ms for triangles, shadows {:.2} + {:.2}, occlusion {:.2} + {:.2}; {:.0} us to record",
            b.places, self.counts[0], self.counts[1], b.moving / 1000, self.counts[2], bytes >> 20, t.trees, t.shadows[0], t.shadows[1], t.occlusion[0], t.occlusion[1],
            self.cpu.as_secs_f64() * 1e6 / self.frames.max(1) as f64
        );
        self.told = std::time::Instant::now();
        (self.frames, self.cpu) = (0, Default::default());
    }
}

/// `native rays ...`: shadows on|off, occlusion on|off, check on|off, reach METRES, many N, width DEGREES, far METRES.
pub fn control(l: &[&str]) {
    let f = |i: usize| l.get(i).and_then(|v| v.parse::<f32>().ok());
    match (l.first().copied(), l.get(1).copied()) {
        (Some("shadows"), v) => SHADOWS.store(v != Some("off"), Relaxed),
        (Some("occlusion"), v) => OCCLUSION.store(v != Some("off"), Relaxed),
        (Some("check"), v) => CHECK.store(v != Some("off"), Relaxed),
        (Some("reach"), _) => REACH.store(f(1).unwrap_or(1.5).to_bits(), Relaxed),
        (Some("many"), _) => MANY.store(f(1).unwrap_or(4.0) as u32, Relaxed),
        (Some("width"), _) => WIDTH.store(f(1).unwrap_or(0.6).to_bits(), Relaxed),
        (Some("power"), _) => POWER.store(f(1).unwrap_or(1.4).to_bits(), Relaxed),
        (Some("far"), _) => FAR.store(f(1).unwrap_or(400.0).to_bits(), Relaxed),
        _ => crate::warn!("native: rays shadows|occlusion|check|reach|many|width|far ..."),
    }
}

/// What the static world tells of a piece: its caster, where rays can know it.
///
/// # Safety
/// `table` is one of the engine's tables of a mesh's resources, `arguments` the piece's five words.
pub unsafe fn piece(table: u64, indices: u64, wide: bool, arguments: u64) -> Option<Caster> {
    // SAFETY: the caller's.
    let a: [u32; 5] = unsafe { rd(arguments) };
    let (c, r) = casters::table(core(), table)?;
    Some(Caster { corners: c[0], step: c[1] as u32, room: c[2] as u32, indices: indices + a[2] as u64 * if wide { 4 } else { 2 }, wide, count: a[0] / 3 * 3, rows: r.rows(a[4] & 0xFFFF) })
}
