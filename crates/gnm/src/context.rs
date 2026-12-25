//! Recording: what the game tells Sony's library (programs, user registers, state, draws) as commands of the card. One
//! context is one list of the game's, recorded by one thread at a time and submitted once.
//!
//! What is recorded goes onto a tape (`tape`), of which the card's commands are made later. The state words are the console's; they are taken apart when they are set, so a draw only puts together what changed.

use crate::Core;
use crate::programs::{Key, NO_RECORD, Planned, Program};
use crate::textures::Texture;
use crate::tape::{About, Begun, Made, State, Step, Tape, What};
use gpu::{Access, Buffer, Commands, Compare, Format, FormatClass, Load, Pipeline, RasterState, Rect, Region, StencilFace, Topology, Viewport};
use shaders::{How, Touch};
use std::sync::Arc;

/// Work of the port's own in place of a compute program's dispatch: given the program, its user registers and its groups, it
/// records what it wants with `Context::instead` and answers true; false: the dispatch runs as the game's.
pub type Instead = fn(&mut Context, &'static Program, &[u32; 16], &What) -> bool;
pub static INSTEAD: std::sync::OnceLock<Instead> = std::sync::OnceLock::new();
/// The same behind the dispatch of one of the game's programs, while somebody wants it (`casters::ON`).
pub type After = fn(&mut Context, &'static Program, &[u32; 16]);
pub static AFTER: std::sync::OnceLock<After> = std::sync::OnceLock::new();

/// Stages, by Sony's numbers.
pub const COMPUTE: usize = 0;
pub const PIXEL: usize = 1;
pub const VERTEX: usize = 2;

/// The kinds of slots a program can name its resources by (Sony's table of where each goes).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Slot {
    Constants,
    /// Textures and buffers that are read.
    Read,
    /// The same, written.
    Write,
    Sampler,
}

const SCRATCH: usize = 0x600;

struct Bound {
    program: Option<&'static Program>,
    user: [u32; 16],
    /// Sony's table of the program's slots; 0: none.
    slots: u64,
    scratch: Box<[u32; SCRATCH]>,
    dirty: bool,
}

#[derive(Clone)]
struct Target {
    texture: Arc<Texture>,
    mip: u32,
    layer: u32,
    layers: u32,
    format: Format,
}

impl Target {
    fn size(&self) -> (u32, u32) {
        let d = &self.texture.image.desc;
        ((d.width >> self.mip).max(1), (d.height >> self.mip).max(1))
    }
}

/// What the recording under way has been told for its draws, since the last compute work.
#[derive(Default)]
struct Told {
    graphics: usize,
    raster: Option<RasterState>,
    view: Option<(Viewport, Rect)>,
    topology: Option<Topology>,
    index: Option<(u64, bool)>,
    words: [u32; 32],
    /// How many of the words, of each half, hold.
    known: [u32; 2],
}

/// What a list did, for the performance figures.
#[derive(Clone, Copy, Default, Debug)]
pub struct Counts {
    pub draws: u32,
    pub dispatches: u32,
    pub passes: u32,
    pub barriers: u32,
    /// Pipelines put in place.
    pub pipelines: u32,
    /// Draws and dispatches left out because something was missing.
    pub lost: u32,
    /// Draws with the vertex program asked for (`WATCHED`).
    pub watched: u32,
}

/// (`native count HASH`) the vertex program whose draws are counted frame by frame; 0: none.
pub static WATCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Where the arguments of the last indirect one lie.
pub static WATCHED_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws the card has counted (`Context::draw_counted`): addresses of the game's for the first one's arguments (20 bytes
/// each), the word that says how many there are, the first one's pointer (8 bytes each); the indices' buffer.
pub struct Counted {
    pub draws: u64,
    pub count: u64,
    pub records: u64,
    pub most: u32,
    pub indices: u64,
    pub wide: bool,
}

/// One pass's lists of commands the card makes itself (`generated`), taken when its buckets were planned: the templates and
/// the table of groups the processor writes (`Context::draw_generated`), the entries and their counts the caller's program
/// writes from them on the card once it has culled. The game's addresses; room for `n` buckets.
#[derive(Clone, Copy, Debug)]
pub struct Lists {
    pub templates: u64,
    pub groups: u64,
    pub entries: u64,
    pub counts: u64,
    pub n: u32,
}

/// A bucket drawn on its own where its group's set can't be had (`Context::draw_generated`).
struct One {
    pipeline: &'static Planned,
    words: [u32; 32],
    index: (&'static Buffer, u64, bool),
    draws: (&'static Buffer, u64),
    count: (&'static Buffer, u64),
    most: u32,
}

/// Buckets alike but for their programs: one list of entries, one set of pipelines.
struct Generated {
    set: &'static crate::generated::Set,
    /// Places of the set the entries may name: below this.
    upto: u32,
    raster: RasterState,
    /// The device's addresses of the list and of the word that says how many entries it has.
    entries: u64,
    count: u64,
    members: u32,
    most: u32,
    ones: Vec<One>,
}

/// A pass's buckets made ready to be drawn by commands the card makes itself (`generated_pass`, `Context::draw_generated`).
pub struct GeneratedPass {
    groups: Vec<Generated>,
    lists: Lists,
    buckets: usize,
}

/// Writes the templates of a pass's buckets and the table of their groups into `lists`, where its program (`compact.comp`,
/// recorded by the caller right after the culling, in the same list of commands) turns them into the card's lists: each
/// bucket's `Prepared` and draws, in their order. Groups of buckets alike in everything but their programs, in the order they
/// first come. None: not to be had (the device can't, it is switched off, or something is missing).
/// `own`: what tells the caller's passes apart; each has sets of its own.
pub fn generated_pass(core: &Core, lists: &Lists, buckets: &[(&Prepared, &Counted)], own: u64) -> Option<GeneratedPass> {
    use crate::generated::TEMPLATE_WORDS;
    if !crate::generated::on(core.g) || buckets.is_empty() || buckets.len() > lists.n as usize {
        return None;
    }
    let find = |a: u64| core.space.find(a);
    let ((eb, eat), (cb, cat)) = (find(lists.entries)?, find(lists.counts)?);
    let (entries, counts) = (eb.address + eat, cb.address + cat);
    let mut order: Vec<(u64, Vec<usize>)> = vec![];
    for (i, (p, _)) in buckets.iter().enumerate() {
        let g = p.group() ^ own.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        match order.iter_mut().find(|x| x.0 == g) {
            Some(x) => x.1.push(i),
            None => order.push((g, vec![i])),
        }
    }
    let mut groups = Vec::with_capacity(order.len());
    let mut t = 0usize;
    let table = lists.groups as *mut u32;
    for (k, (g, members)) in order.iter().enumerate() {
        let head = buckets[members[0]].0;
        let set = crate::generated::set(*g, head.pipeline.has_pixel());
        let (mut upto, mut most, first) = (0u32, 0u32, t);
        let mut ones = Vec::with_capacity(members.len());
        for &i in members {
            let (p, d) = buckets[i];
            let ((b, at), (n, n_at), (r, r_at), (ib, iat)) = (find(d.draws)?, find(d.count)?, find(d.records)?, find(d.indices)?);
            let place = set.place(p.pipeline)?;
            upto = upto.max(place + 1);
            most = most.max(d.most);
            let mut words = [0u32; 32];
            let mut u = p.user[0];
            if p.record != NO_RECORD {
                let a = r.address + r_at;
                (u[p.record as usize], u[p.record as usize + 1]) = (a as u32, (a >> 32) as u32);
            }
            words[..p.registers[0]].copy_from_slice(&u[..p.registers[0]]);
            words[16..16 + p.registers[1]].copy_from_slice(&p.user[1][..p.registers[1]]);
            let (ia, da, ca) = (ib.address + iat, b.address + at, n.address + n_at);
            // The entry as the card reads it (`gpu::GENERATED_ENTRY`), the most draws in its last word, the counter after it.
            let mut w = [0u32; TEMPLATE_WORDS];
            w[0] = place;
            w[4..36].copy_from_slice(&words);
            (w[36], w[37], w[38], w[39]) = (ia as u32, (ia >> 32) as u32, ib.size.saturating_sub(iat).min(u32::MAX as u64) as u32, d.wide as u32);
            (w[40], w[41], w[42], w[43]) = (da as u32, (da >> 32) as u32, 20, d.most);
            (w[44], w[45]) = (ca as u32, (ca >> 32) as u32);
            // SAFETY: the frame's memory for these lists, room for `n` templates, ours alone.
            unsafe { std::ptr::copy_nonoverlapping(w.as_ptr(), (lists.templates as *mut u32).add(t * TEMPLATE_WORDS), TEMPLATE_WORDS) };
            ones.push(One { pipeline: p.pipeline, words, index: (ib, iat, d.wide), draws: (b, at), count: (n, n_at), most: d.most });
            t += 1;
        }
        // SAFETY: as above; room for `n` groups.
        unsafe {
            table.add(1 + 2 * k).write(first as u32);
            table.add(2 + 2 * k).write(members.len() as u32);
        }
        let entries = entries + first as u64 * gpu::GENERATED_ENTRY as u64;
        groups.push(Generated { set, upto, raster: head.raster, entries, count: counts + k as u64 * 4, members: members.len() as u32, most, ones });
    }
    // SAFETY: as above.
    unsafe { table.write(order.len() as u32) };
    Some(GeneratedPass { groups, lists: *lists, buckets: buckets.len() })
}

/// What a kind of draw needs, worked out once (`Context::prepare`).
#[derive(Clone)]
pub struct Prepared {
    pipeline: &'static Planned,
    raster: RasterState,
    indices: (u64, bool),
    /// The vertex program's first register for a draw's own pointer; how many registers each program takes, and what they hold.
    record: u8,
    registers: [usize; 2],
    user: [[u32; 16]; 2],
}

impl Prepared {
    /// Its pipeline is made.
    pub fn there(&self) -> bool {
        self.pipeline.there()
    }
    /// What tells draws apart for the card's work of changing between them: the pipeline and its raster state (diagnostics).
    pub fn sameness(&self) -> (usize, String) {
        (self.pipeline as *const Planned as usize, format!("{:?}", self.raster))
    }
    /// What the vertex and the pixel program find in their first registers (diagnostics).
    pub fn told(&self) -> [&[u32]; 2] {
        [&self.user[0][..self.registers[0]], &self.user[1][..self.registers[1]]]
    }
    /// Where its indices lie, and whether they are 32 bits wide (diagnostics).
    pub fn indexed(&self) -> (u64, bool) {
        self.indices
    }
    /// Its pipeline's programs (diagnostics, `Planned::programs`).
    pub fn programs(&self) -> (u64, Option<(u64, u32)>) {
        self.pipeline.programs()
    }
    /// Everything but the programs, as a number: draws alike in it can be drawn by commands the card makes itself (one set of
    /// pipelines, the state set once).
    pub fn group(&self) -> u64 {
        let r = &self.raster;
        let mut h = self.pipeline.state();
        let mut add = |v: u64| h = (h ^ v).wrapping_mul(0x100_0000_01B3).rotate_left(23);
        add(r.cull_front as u64 | (r.cull_back as u64) << 1 | (r.front_ccw as u64) << 2 | (r.depth_test as u64) << 3 | (r.depth_write as u64) << 4 | (r.stencil as u64) << 5);
        r.bias.iter().for_each(|b| add(b.to_bits() as u64));
        add(r.depth_compare as u64);
        add(r.stencil_read as u64 | (r.stencil_write as u64) << 8 | (r.stencil_ref as u64) << 16);
        for f in [&r.front, &r.back] {
            add(u32::from_le_bytes([f.ops[0], f.ops[1], f.ops[2], f.compare]) as u64);
        }
        add(self.indices.1 as u64);
        h
    }
}

/// A pass into one of the sun's maps under way, while it has a second one behind it (`casters`).
struct Sun {
    layer: u32,
    size: (u32, u32, u32),
    /// Its first entry, how things stood there, the draws rays know, how many there are in all, what it cleared the map to.
    from: usize,
    state: State,
    known: Vec<u32>,
    draws: u32,
    clear: Option<f32>,
}

pub struct Context {
    core: &'static Core,
    tape: Tape,
    sun: Option<Sun>,
    /// Draws of the pass under way are looked at for rays.
    looked_at: bool,
    stages: [Bound; 3],
    /// Memory of the game for tables of slots, where there is none of ours left: where the next goes, where it ends.
    tables: (u64, u64),
    colors: [Option<Target>; 8],
    depth: Option<Target>,
    targets_changed: bool,
    in_pass: bool,
    area: (u32, u32, u32),
    clear_colors: [Option<[f32; 4]>; 8],
    clear_depth: Option<f32>,
    clear_stencil: Option<u8>,
    key: Key,
    key_changed: bool,
    /// The program that stands in for the vertex program set, where the pass counts nothing but the depth (`Programs::depth_alone`).
    stand: Option<&'static crate::programs::Stand>,
    pipeline: Option<&'static Planned>,
    mask: u32,
    colors_off: bool,
    raster: RasterState,
    /// The game's stencil registers as last set: DB_STENCIL_CONTROL, DB_STENCILREFMASK, and whether back faces have their own
    /// (DB_DEPTH_CONTROL's BACKFACE_ENABLE); `raster` holds what the card makes of them.
    stencil_words: (u32, u32, bool),
    viewport: Viewport,
    scissor: [i32; 4],
    scissor_on: bool,
    /// Where what is drawn now begins in a target with a part of its own for it (`Texture::part`), when not where that part does.
    pub moved: Option<[f32; 2]>,
    /// That part's edges are carried on to the target's already (`spread_bound`); false again when something more is drawn that should be.
    pub carried: bool,
    topology: Topology,
    index: u64,
    wide: bool,
    instances: u32,
    arguments: u64,
    /// Where the next draws' arguments lie, though the game gives them itself (`drawn_by`), and what those draws needed.
    by: Option<u64>,
    kept: Vec<(Prepared, bool)>,
    wait: bool,
    told: Told,
    pub counts: Counts,
    labels: u32,
    /// Steps marked for `trail`, and the name of the part the game is in.
    steps: Vec<(u32, String)>,
    part: Vec<String>,
    trace: Vec<crate::trail::Step>,
    /// Times taken (`trail::TIMING`), and what has been done since the last.
    times: Vec<(u32, String)>,
    since: Vec<(String, u32)>,
}

/// SAFETY: a context moves between threads only as a whole; the addresses in it are the game's.
unsafe impl Send for Context {}

use crate::programs::NO_KEY;

/// # Safety
/// `a` is readable memory of the game.
#[inline]
unsafe fn rd<T: Copy>(a: u64) -> T {
    unsafe { std::ptr::read_unaligned(a as *const T) }
}

impl Context {
    pub fn new(core: &'static Core) -> Context {
        let face = StencilFace { ops: [0; 3], compare: 7 };
        Context {
            core,
            tape: Tape::default(),
            sun: None,
            looked_at: false,
            stages: std::array::from_fn(|_| Bound { program: None, user: [0; 16], slots: 0, scratch: Box::new([0; SCRATCH]), dirty: false }),
            tables: (0, 0),
            colors: [const { None }; 8],
            depth: None,
            targets_changed: true,
            in_pass: false,
            area: (0, 0, 1),
            clear_colors: [None; 8],
            clear_depth: None,
            clear_stencil: None,
            key: NO_KEY,
            key_changed: true,
            stand: None,
            pipeline: None,
            mask: 0xFFFF_FFFF,
            colors_off: false,
            raster: RasterState {
                cull_front: false,
                cull_back: false,
                front_ccw: true,
                bias: [0.0; 3],
                depth_test: false,
                depth_write: false,
                depth_compare: Compare::Always,
                stencil: false,
                stencil_read: 255,
                stencil_write: 255,
                front: face,
                back: face,
                stencil_ref: 0,
            },
            stencil_words: (0, 0xFFFF00, false),
            viewport: Viewport { x: 0.0, y: 0.0, width: 1.0, height: 1.0, min: 0.0, max: 1.0 },
            scissor: [0, 0, 16384, 16384],
            scissor_on: true,
            moved: None,
            carried: false,
            topology: Topology::Triangles,
            index: 0,
            wide: false,
            instances: 1,
            arguments: 0,
            by: None,
            kept: Vec::new(),
            wait: false,
            told: Told::default(),
            counts: Counts::default(),
            labels: 0,
            steps: Vec::new(),
            part: Vec::new(),
            trace: Vec::new(),
            times: Vec::new(),
            since: Vec::new(),
        }
    }

    /// Ready for the game's next list. (Its programs' scratch tables may keep what they hold: nobody reads it unset.)
    pub fn reset(&mut self, tables: (u64, u64)) {
        let core = self.core;
        let stages = std::mem::replace(&mut self.stages, std::array::from_fn(|_| Bound { program: None, user: [0; 16], slots: 0, scratch: Box::new([0; SCRATCH]), dirty: false }));
        *self = Context::new(core);
        self.tape = core.tape();
        self.tape.kept = crate::tape::KEEP.load(std::sync::atomic::Ordering::Relaxed);
        for (a, b) in self.stages.iter_mut().zip(stages) {
            a.scratch = b.scratch;
        }
        self.tables = tables;
        self.time();
    }

    pub fn core(&self) -> &'static Core {
        self.core
    }

    // --- Programs and their registers ---------------------------------------------------------------------------------

    pub fn program(&mut self, stage: usize, p: Option<&'static Program>, slots: u64) {
        let b = &mut self.stages[stage];
        b.program = p;
        b.slots = slots;
        b.dirty = true;
        if stage != COMPUTE {
            let a = p.map_or(0, |p| p as *const Program as usize);
            let k = if stage == VERTEX { &mut self.key.vertex } else { &mut self.key.pixel };
            if *k != a {
                *k = a;
                self.key_changed = true;
            }
        }
    }

    /// Words for user registers from `first` on.
    #[inline]
    pub fn user(&mut self, stage: usize, first: usize, words: &[u32]) {
        let n = words.len().min(16usize.saturating_sub(first));
        self.stages[stage].user[first..first + n].copy_from_slice(&words[..n]);
    }

    /// The few words a program with one table of resources takes; they go where its slots say.
    ///
    /// # Safety
    /// `words` is readable for as many words as the program's table names.
    pub unsafe fn table(&mut self, stage: usize, words: u64) {
        let s = self.stages[stage].slots;
        if s == 0 || words == 0 {
            return;
        }
        // SAFETY: Sony's table of slots is 0xD8 bytes; the words are the caller's.
        unsafe {
            let (first, n) = (rd::<u8>(s + 0x10) as usize, rd::<u8>(s + 0x11) as usize);
            if first < 16 && n <= 16 {
                let w: [u32; 16] = std::array::from_fn(|i| if i < n { rd(words + i as u64 * 4) } else { 0 });
                self.user(stage, first, &w[..n]);
            }
        }
    }

    /// Descriptions for slots of a program: each goes into the registers or the place of the table the program says.
    ///
    /// # Safety
    /// `from` holds `count` descriptions of `words` words.
    pub unsafe fn slots(&mut self, stage: usize, kind: Slot, first: u32, count: u32, from: u64, words: usize) {
        let b = &mut self.stages[stage];
        if b.slots == 0 || from == 0 {
            return;
        }
        let (at, most) = match kind {
            Slot::Read => (0x22, 16),
            Slot::Write => (0x42, 16),
            Slot::Sampler => (0x62, 16),
            Slot::Constants => (0x82, 20),
        };
        for i in 0..count {
            if first + i >= most {
                break;
            }
            // SAFETY: as above.
            let (entry, w) = unsafe { (rd::<u16>(b.slots + at + 2 * (first + i) as u64), from + i as u64 * words as u64 * 4) };
            if entry == 0xFFFF {
                continue;
            }
            let (to, n): (&mut [u32], usize) = if entry & 0x8000 != 0 { (&mut b.user[..], (entry & 0x3FFF) as usize) } else { (&mut b.scratch[..], (entry & 0x3FFF) as usize) };
            for k in 0..words {
                if let Some(t) = to.get_mut(n + k) {
                    // SAFETY: as above.
                    *t = unsafe { rd(w + k as u64 * 4) };
                }
            }
            if entry & 0x8000 == 0 {
                b.dirty = true;
            }
        }
    }

    /// Hands a program's table of slots over: a copy in the frame's memory, its address in the registers named.
    fn hand_over(&mut self, stage: usize) {
        let b = &mut self.stages[stage];
        if !b.dirty {
            return;
        }
        b.dirty = false;
        if b.slots == 0 {
            return;
        }
        // SAFETY: Sony's table of slots; the frame's memory was given by the game for this.
        unsafe {
            let n = rd::<u16>(b.slots) as usize;
            if n == 0 || n > SCRATCH {
                return;
            }
            let at = match self.core.frames().and_then(|f| f.take(n as u64 * 4, 16)) {
                Some(a) => a,
                None => {
                    let at = self.tables.0.next_multiple_of(16);
                    if at == 0 || at + n as u64 * 4 > self.tables.1 {
                        return;
                    }
                    self.tables.0 = at + n as u64 * 4;
                    at
                }
            };
            std::ptr::copy_nonoverlapping(b.scratch.as_ptr(), at as *mut u32, n);
            for (register, begin) in [(7u64, None), (8, Some(0x16u64)), (9, Some(0x1A)), (10, Some(0x1C)), (11, Some(0x1E)), (5, Some(0x18))] {
                let r = rd::<u8>(b.slots + register) as usize;
                if r < 15 {
                    let a = at + begin.map_or(0, |x| rd::<u16>(b.slots + x) as u64 * 4);
                    b.user[r] = a as u32;
                    b.user[r + 1] = (a >> 32) as u32;
                }
            }
        }
    }

    // --- Targets and state --------------------------------------------------------------------------------------------

    fn target_changes(&mut self) {
        // (What was to be cleared belongs to the targets before.)
        self.settle_clears();
        self.targets_changed = true;
        self.key_changed = true;
    }

    /// A colour target: its texture and which level, layers and format are drawn to.
    pub fn color(&mut self, slot: usize, t: Option<(Arc<Texture>, u32, u32, u32, Format)>) {
        let same = match (&self.colors[slot], &t) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(&a.texture, &b.0) && (a.mip, a.layer, a.layers, a.format) == (b.1, b.2, b.3, b.4),
            _ => false,
        };
        if !same {
            self.target_changes();
            self.colors[slot] = t.map(|t| Target { texture: t.0, mip: t.1, layer: t.2, layers: t.3, format: t.4 });
        }
    }

    pub fn depth(&mut self, t: Option<(Arc<Texture>, u32, u32, u32)>) {
        let same = match (&self.depth, &t) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(&a.texture, &b.0) && (a.mip, a.layer, a.layers) == (b.1, b.2, b.3),
            _ => false,
        };
        if !same {
            self.target_changes();
            self.depth = t.map(|t| Target { format: t.0.format, texture: t.0, mip: t.1, layer: t.2, layers: t.3 });
        }
    }

    /// The rectangle drawn to, and what becomes of depth.
    pub fn viewport(&mut self, l: i32, t: i32, r: i32, b: i32, scale: f32, offset: f32) {
        self.viewport = Viewport { x: l as f32, y: t as f32, width: (r - l) as f32, height: (b - t) as f32, min: offset, max: offset + scale };
    }
    pub fn scissor(&mut self, l: i32, t: i32, r: i32, b: i32) {
        self.scissor = [l, t, r, b];
    }
    pub fn scissor_on(&mut self, on: bool) {
        self.scissor_on = on;
    }
    pub fn target_mask(&mut self, m: u32) {
        if self.mask != m {
            self.mask = m;
            self.key_changed = true;
        }
    }
    /// Whether colours are written at all.
    pub fn colors_on(&mut self, on: bool) {
        if self.colors_off == on {
            self.colors_off = !on;
            self.key_changed = true;
        }
    }
    /// CB_BLENDn_CONTROL.
    pub fn blend(&mut self, target: usize, w: u32) {
        if let Some(b) = self.key.blend.get_mut(target) {
            if *b != w {
                *b = w;
                self.key_changed = true;
            }
        }
    }
    /// DB_DEPTH_CONTROL.
    pub fn depth_control(&mut self, w: u32) {
        let r = &mut self.raster;
        (r.stencil, r.depth_test, r.depth_write) = (w & 1 != 0, w & 2 != 0, w & 4 != 0);
        r.depth_compare = Compare::from_index(w >> 4);
        r.front.compare = (w >> 8 & 7) as u8;
        r.back.compare = if w & 0x80 != 0 { (w >> 20 & 7) as u8 } else { r.front.compare };
        if self.stencil_words.2 != (w & 0x80 != 0) {
            self.stencil_words.2 = w & 0x80 != 0;
            self.settle_stencil();
        }
    }
    /// DB_STENCIL_CONTROL.
    pub fn stencil_ops(&mut self, w: u32) {
        self.stencil_words.0 = w;
        self.settle_stencil();
    }
    /// DB_STENCILREFMASK and its twin for back faces (the engine sets both alike).
    pub fn stencil_ref(&mut self, front: u32, _back: u32) {
        self.stencil_words.1 = front;
        self.settle_stencil();
    }
    /// The card's stencil operations and values from the game's registers. The game's card writes all ones, the test's value
    /// or a value of the operation's own (STENCILOPVAL, the top byte of DB_STENCILREFMASK, also what it counts up and down
    /// by); Vulkan writes only the one value its test compares with, so that value is what is written when the test doesn't
    /// need it (always, never) or the two agree where the masks look. Back faces take the front's operations unless the game
    /// gave them their own (BACKFACE_ENABLE). (Before, all three writes wrote the test's value and back faces kept their own
    /// unset operations: the grass, seen from both sides, didn't mark its pixels, and the ground's decals painted over it.)
    fn settle_stencil(&mut self) {
        let (control, masks, own_back) = self.stencil_words;
        let (test, read, write, by) = (masks as u8, (masks >> 8) as u8, (masks >> 16) as u8, (masks >> 24) as u8);
        let mut written: Option<u8> = None;
        let mut odd = false;
        // Keep, zero, all ones, the test's value, the operation's value, up and down to the end, invert, up and down around;
        // the logical operations with the operation's value aren't in Vulkan (kept, and told).
        let mut face = |w: u32| -> [u8; 3] {
            [w, w >> 8, w >> 4].map(|v| {
                let (op, value) = match v & 15 {
                    0 => (0, None),
                    1 => (1, None),
                    2 => (2, Some(0xFF)),
                    3 => (2, Some(test)),
                    4 => (2, Some(by)),
                    5 => (3, None),
                    6 => (4, None),
                    7 => (5, None),
                    8 => (6, None),
                    9 => (7, None),
                    _ => {
                        odd = true;
                        (0, None)
                    }
                };
                if matches!(v & 15, 5 | 6 | 8 | 9) && by != 1 {
                    odd = true;
                }
                if let Some(value) = value {
                    if written.is_some_and(|w| (w ^ value) & write != 0) {
                        odd = true;
                    }
                    written = Some(value);
                }
                op
            })
        };
        let front = face(control);
        let back = if own_back { face(control >> 12) } else { front };
        let r = &mut self.raster;
        (r.front.ops, r.back.ops, r.stencil_read, r.stencil_write) = (front, back, read, write);
        let tests = |c: u8| c != 0 && c != 7;
        r.stencil_ref = match written {
            Some(value) if (value ^ test) & write != 0 => {
                if r.stencil && (tests(r.front.compare) || tests(r.back.compare)) && (value ^ test) & read != 0 {
                    odd = true;
                    test
                } else {
                    value
                }
            }
            _ => test,
        };
        if odd && r.stencil {
            static TOLD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                gpu::say(1, &format!("a stencil state the card can't do exactly: control {control:06x} masks {masks:08x} compares {} {}", r.front.compare, r.back.compare));
            }
        }
    }
    /// PA_SU_SC_MODE_CNTL.
    pub fn raster(&mut self, w: u32) {
        let r = &mut self.raster;
        (r.cull_front, r.cull_back, r.front_ccw) = (w & 1 != 0, w & 2 != 0, w & 4 == 0);
        let lines = w >> 3 & 3 != 0 && w >> 5 & 7 == 1;
        if lines != self.key.lines {
            self.key.lines = lines;
            self.key_changed = true;
        }
    }
    /// Depth bias: by the slope (in sixteenths) and constant. (Both faces are set alike.)
    pub fn bias(&mut self, slope: f32, constant: f32) {
        self.raster.bias = [constant, 0.0, slope / 16.0];
    }

    pub fn primitive(&mut self, kind: u32) {
        let t = match kind {
            1 => Topology::Points,
            2 => Topology::Lines,
            3 => Topology::LineStrip,
            5 => Topology::TriangleFan,
            6 => Topology::TriangleStrip,
            _ => Topology::Triangles,
        };
        self.topology = t;
        let class = match t {
            Topology::Points => t,
            Topology::Lines | Topology::LineStrip => Topology::Lines,
            _ => Topology::Triangles,
        };
        if class != self.key.topology {
            self.key.topology = class;
            self.key_changed = true;
        }
    }
    pub fn index_size(&mut self, wide: bool) {
        self.wide = wide;
    }
    pub fn index_buffer(&mut self, address: u64) {
        self.index = address;
    }
    pub fn instances(&mut self, n: u32) {
        self.instances = n;
    }
    pub fn arguments(&mut self, address: u64) {
        self.arguments = address;
    }

    // --- Order ----------------------------------------------------------------------------------------------------------

    /// What comes after sees everything that came before.
    pub fn barrier(&mut self) {
        self.wait = true;
    }
    /// What comes after waits for a label (`function` 5: at least `value`, 3: equal).
    pub fn wait_for(&mut self, address: u64, function: u32, value: u32) {
        self.end_pass();
        self.wait = true;
        self.tape.label(address, crate::tape::Named::Waits);
        self.parted();
        self.step(None, |_| format!("wait for label {address:#x} {} {value}", if function == 3 { "==" } else { ">=" }));
    }
    /// The list sets a label here, once its work so far is done.
    pub fn sets(&mut self, address: u64, how: crate::tape::Named) {
        self.settle_clears();
        self.tape.label(address, how);
        self.parted();
    }
    /// The list may be cut at a label, where jobs go to the queue beside the first (`tape::Frame::scan`): what follows may be in
    /// another list of commands and tells the card everything anew. (Without this, draws behind a cut had no program and no
    /// registers: colossi 2 and 9 lost the card at their first frames, a write to address 0, 2026-12-23.)
    fn parted(&mut self) {
        if self.core.g.caps.beside {
            self.told = Told::default();
        }
    }
    /// What follows in this list is a job the console runs on one of its compute queues, beside what it draws.
    pub fn beside(&mut self) {
        self.outside();
        self.tape.beside();
    }
    fn watched(&self) -> u32 {
        let w = WATCHED.load(std::sync::atomic::Ordering::Relaxed);
        (w != 0 && self.stages[VERTEX].program.is_some_and(|p| p.code == w)) as u32
    }
    /// What the list couldn't do, for the list of a frame's steps.
    fn lose(&mut self, what: &str) {
        self.counts.lost += 1;
        self.step(None, |s| format!("LEFT OUT: {what} with {}", s.drawn_with()));
    }

    /// The pass under way is over; behind one into the sun's maps comes the one for what rays don't know (`casters`).
    fn close_pass(&mut self) {
        self.in_pass = false;
        let end = self.tape.len();
        self.tape.end();
        self.tape.buffers(Access::Color, Access::Color);
        self.tape.buffers(Access::Depth, Access::Depth);
        let Some(s) = self.sun.take() else { return };
        let Some(other) = crate::casters::OTHER.lock().as_ref().map(|o| o.1.clone()) else { return };
        if s.draws == s.known.len() as u32 && s.clear.is_none() {
            return;
        }
        match other.target(0, s.layer, s.size.2.max(1), other.format) {
            Ok(v) => {
                let v: *const gpu::View = v;
                let b = Begun { colors: [None; 8], depth: Some((v, s.clear.map_or(Load::Keep, |d| Load::Clear([d, 0.0, 0.0, 0.0])), Load::Keep, false)), size: s.size, keep: vec![other] };
                self.apart();
                self.tape.second(s.from..end, &s.known, b, &s.state);
            }
            Err(e) => gpu::say(2, &format!("the sun's second maps: {e}")),
        }
    }
    /// The draw about to be told is one rays know (true), or not.
    fn casting(&mut self, known: bool) {
        let at = self.tape.len() as u32;
        if let Some(s) = &mut self.sun {
            s.draws += 1;
            if known {
                s.known.push(at);
            }
        }
    }
    /// The draw of so many corners just made ready, where only depth is drawn and rays could know it: whether they do.
    fn cast(&mut self, first: u32, count: u32) -> bool {
        if !self.looked_at || !self.stand.is_some_and(crate::casters::plain) || self.topology != Topology::Triangles {
            return false;
        }
        let b = &self.stages[VERTEX];
        let t = b.user[0] as u64 | ((b.user[1] & 0xFFFF) as u64) << 32;
        let Some((c, r)) = crate::casters::table(self.core, t) else {
            crate::casters::untold(|| {
                let l: Vec<String> = [0u64, 0x10].iter().map(|k| {
                    let p = self.core.space.read(t + k).zip(self.core.space.read(t + k + 4)).map(|(a, b)| a as u64 | ((b & 0xFFFF) as u64) << 32);
                    format!("+{k:#x} -> {p:x?}: {:x?}", p.map(|p| (4..8).map(|i| self.core.space.read(p + 4 * i)).collect::<Vec<_>>()))
                }).collect();
                format!("table {t:#x} {}", l.join("; "))
            });
            return false;
        };
        let i = self.first_instance() & 0xFFFF;
        let indices = self.index + first as u64 * if self.wide { 4 } else { 2 };
        for k in 0..self.instances.min(64) {
            crate::casters::note(crate::casters::Caster { corners: c[0], step: c[1] as u32, room: c[2] as u32, indices, wide: self.wide, count: count / 3 * 3, rows: r.rows(i + k) });
        }
        true
    }

    fn end_pass(&mut self) {
        if self.in_pass {
            self.close_pass();
            self.time();
            self.mark(|s| format!("a pass that ended with {} and {}", s.stages[VERTEX].program.map_or("-", |p| &p.name), s.stages[PIXEL].program.map_or("-", |p| &p.name)));
        }
    }

    /// A mark for `trail`, where it is on.
    fn mark(&mut self, name: impl FnOnce(&Self) -> String) {
        if let Some(t) = crate::trail::on() {
            let n = format!("{}: {}", self.part.join(" / "), name(self));
            let n = t.number(n, &mut self.steps);
            self.tape.other(About::Frame, move |c| t.mark(c, n));
        }
    }

    /// The card's clock here, after all that has been done since the last time it was asked; where times are taken.
    fn time(&mut self) {
        if !crate::trail::timing() {
            return;
        }
        let name = self.since.iter().map(|(n, k)| if *k > 1 { format!("{n} x {k}") } else { n.clone() }).collect::<Vec<_>>().join(", ");
        if let Some(q) = self.core.g.query(gpu::Query::Time) {
            self.since.clear();
            self.tape.other(About::Frame, move |c| c.note_time(q));
            self.times.push((q, name));
        }
    }
    fn did(&mut self, what: impl FnOnce(&Self) -> String) {
        if crate::trail::timing() {
            let n = what(self);
            match self.since.iter_mut().find(|x| x.0 == n) {
                Some(x) => x.1 += 1,
                None => self.since.push((n, 1)),
            }
        }
    }

    /// A step for the list of what a frame does, where it is asked for.
    #[inline]
    fn step(&mut self, arguments: Option<(u64, u32)>, what: impl FnOnce(&Self) -> String) {
        if crate::trail::tracing() {
            let what = format!("{} | {}", self.part.join(" / "), what(self));
            self.trace.push(crate::trail::Step { what, arguments });
        }
    }
    fn dispatched(&self) -> String {
        format!("{} {}", self.part.join(" / "), self.stages[COMPUTE].program.map_or("-".into(), |p| p.name.replace("a program ", "")))
    }
    fn drawn_with(&self) -> String {
        let name = |s: usize| self.stages[s].program.map_or("-".into(), |p| p.name.replace("a program ", ""));
        let t: Vec<String> = self.colors.iter().flatten().map(|t| format!("{}{}({:?}, image {:?})", t.texture.name, if t.layer + t.mip > 0 { format!("[{} {}]", t.mip, t.layer) } else { String::new() }, t.format, std::sync::Arc::as_ptr(&t.texture.image))).collect();
        let d = self.depth.as_ref().map_or(String::new(), |t| format!(" depth {}[{}]", t.texture.name, t.layer));
        // (The blending of the targets that blend: CB_BLENDn_CONTROL, and the channel mask.)
        let b: Vec<String> = (0..8).filter(|&i| self.colors[i].is_some() && self.key.blend[i] >> 30 & 1 != 0).map(|i| format!("{i}:{:08x}", self.key.blend[i])).collect();
        let b = if b.is_empty() { format!(" mask {:08x} (game {:08x}{})", self.key.mask, self.mask, if self.colors_off { ", colours off" } else { "" }) } else { format!(" blend {} mask {:08x}", b.join(" "), self.key.mask) };
        let r = &self.raster;
        let z = if self.depth.is_some() {
            let (control, masks, own_back) = self.stencil_words;
            let back = if r.back != r.front { format!(" back {:?}", r.back) } else { String::new() };
            format!(" depth test {} {:?} write {} stencil {} {:?}{back} value {:02x} (game: control {control:06x}{} masks {masks:08x}) cull{}{} {}", r.depth_test, r.depth_compare, r.depth_write, r.stencil, r.front, r.stencil_ref, if own_back { " with back faces" } else { "" }, if r.cull_front { " front" } else { "" }, if r.cull_back { " back" } else { "" }, if r.front_ccw { "ccw" } else { "cw" })
        } else {
            String::new()
        };
        format!("{} {} to {}{d}{b}{z}{}", name(VERTEX), name(PIXEL), t.join(" "), self.looks_at(PIXEL))
    }
    /// The textures a stage's program looks at with its registers as they are, for the step list.
    fn looks_at(&self, stage: usize) -> String {
        self.stages[stage].program.map_or(String::new(), |p| crate::kinds::names(self.core, p, &self.stages[stage].user))
    }

    /// Clears asked for and not yet part of a pass.
    fn settle_clears(&mut self) {
        if !self.in_pass && (self.clear_colors.iter().any(|c| c.is_some()) || self.clear_depth.is_some() || self.clear_stencil.is_some()) {
            self.begin_pass();
        }
        self.end_pass();
    }

    /// Outside any pass, with what was waited for asked for.
    fn ordered(&mut self) {
        self.settle_clears();
        if self.wait {
            self.wait = false;
            self.counts.barriers += 1;
            if !self.since.is_empty() {
                self.time();
            }
            self.tape.wait();
        }
    }
    /// The same, and done.
    fn outside(&mut self) -> &mut Tape {
        self.ordered();
        self.tape.barriers();
        &mut self.tape
    }
    /// Commands of the port's own after everything before them (tests and diagnostics: the pass under way ends).
    pub fn own_commands(&mut self, f: impl Fn(&mut Commands) + Send + Sync + 'static) {
        self.barrier();
        self.other(About::Frame, f);
        self.barrier();
    }
    /// Something the tape has no entry for, after which the card knows nothing of what it was told.
    fn other(&mut self, about: About, f: impl Fn(&mut Commands) + Send + Sync + 'static) {
        self.settle_clears();
        self.apart();
        self.outside().other(about, f);
        self.told = Told::default();
    }

    fn begin_pass(&mut self) -> bool {
        if self.in_pass {
            self.close_pass();
        }
        if !self.since.is_empty() {
            self.time();
        }
        self.apart();
        self.targets_changed = false;
        if self.wait {
            self.wait = false;
            self.counts.barriers += 1;
            self.tape.wait();
        }
        let mut p = Begun { colors: [None; 8], depth: None, size: (u32::MAX, u32::MAX, u32::MAX), keep: Vec::new() };
        let mut formats = [Format::NONE; 8];
        for (i, t) in self.colors.iter().enumerate() {
            let Some(t) = t else { continue };
            match t.texture.target(t.mip, t.layer, t.layers, t.format) {
                Ok(v) => {
                    let load = self.clear_colors[i].take().map_or(Load::Keep, Load::Clear);
                    p.colors[i] = Some((v, load));
                    p.keep.push(t.texture.clone());
                    formats[i] = t.format;
                    let s = t.size();
                    p.size = (p.size.0.min(s.0), p.size.1.min(s.1), p.size.2.min(t.layers));
                }
                Err(e) => gpu::say(2, &format!("{}: {e}", t.texture.name)),
            }
        }
        let mut depth = Format::NONE;
        if let Some(t) = &self.depth {
            match t.texture.target(t.mip, t.layer, t.layers, t.format) {
                Ok(v) => {
                    let d = self.clear_depth.take().map_or(Load::Keep, |d| Load::Clear([d, 0.0, 0.0, 0.0]));
                    let s = self.clear_stencil.take().map_or(Load::Keep, |s| Load::Clear([0.0, s as f32, 0.0, 0.0]));
                    p.depth = Some((v, d, s, false));
                    p.keep.push(t.texture.clone());
                    depth = t.format;
                    let s = t.size();
                    p.size = (p.size.0.min(s.0), p.size.1.min(s.1), p.size.2.min(t.layers));
                }
                Err(e) => gpu::say(2, &format!("{}: {e}", t.texture.name)),
            }
        }
        self.clear_colors = [None; 8];
        (self.clear_depth, self.clear_stencil) = (None, None);
        if (formats, depth) != (self.key.colors, self.key.depth) {
            (self.key.colors, self.key.depth) = (formats, depth);
            self.key_changed = true;
        }
        if p.size.0 == u32::MAX {
            // No targets at all: draws whose pixel programs write memory themselves (the wetness of things, `UpdateWetItems`:
            // five a frame at the plain, left out until 2026-12-21). The pass is as large as the viewport.
            let v = self.viewport;
            let (w, h) = ((v.x + v.width).ceil(), (v.y + v.height).ceil());
            if !(w >= 1.0 && h >= 1.0) {
                return false;
            }
            p.size = ((w as u32).min(16384), (h as u32).min(16384), 1);
        }
        self.area = p.size;
        self.counts.passes += 1;
        if let Some(f) = self.stages[PIXEL].program.and_then(|x| crate::watch::take_before(&x.name)) {
            self.tape.other(About::Frame, f);
        }
        self.looked_at = false;
        if crate::casters::ON.load(std::sync::atomic::Ordering::Relaxed) && p.colors.iter().all(|c| c.is_none()) {
            if let Some(t) = &self.depth {
                let sun = crate::casters::is_sun(&t.texture.name);
                self.looked_at = sun || t.texture.name.starts_with("kRTT_MainDepth");
                if sun && crate::casters::SPLIT.load(std::sync::atomic::Ordering::Relaxed) {
                    let clear = match p.depth { Some((_, Load::Clear(c), ..)) => Some(c[0]), _ => None };
                    let state = self.state(None);
                    self.sun = Some(Sun { layer: t.layer, size: p.size, from: self.tape.len() + 1, state, known: Vec::new(), draws: 0, clear });
                }
            }
        }
        self.tape.begin(p);
        self.in_pass = true;
        self.did(|s| {
            let t: Vec<&str> = s.colors.iter().flatten().chain(&s.depth).map(|t| t.texture.name.as_str()).collect();
            format!("pass {} to {}", s.part.join(" / "), t.join(" "))
        });
        true
    }

    // --- Work -----------------------------------------------------------------------------------------------------------

    /// Everything a draw needs. False: something is missing, the draw is left out.
    fn ready(&mut self) -> bool {
        self.ready_for([NO_RECORD; 2])
    }
    fn ready_for(&mut self, record: [u8; 2]) -> bool {
        let Some(vertex) = self.stages[VERTEX].program else { return false };
        // (A target larger than the game takes it for: the picture at the screen's size.)
        let record = if record[1] == NO_RECORD && self.colors[0].as_ref().is_some_and(|t| t.texture.drawn_as.get().is_some()) {
            [record[0], if self.core.large.load(std::sync::atomic::Ordering::Relaxed) { crate::programs::LAST } else { crate::programs::LAST_SMALL }]
        } else {
            record
        };
        if self.key.record != record {
            self.key.record = record;
            self.key_changed = true;
        }
        self.hand_over(VERTEX);
        self.hand_over(PIXEL);
        if self.tape.kept && crate::tape::WATCHED.get().is_some_and(|l| l.contains(&vertex.code)) {
            let now = (vertex.code, self.stages[VERTEX].user);
            if self.tape.watched.last() != Some(&now) {
                self.tape.watched.push(now);
            }
        }
        let turn = self.counts.draws.wrapping_add(self.core.turn.load(std::sync::atomic::Ordering::Relaxed));
        for (i, stage) in [VERTEX, PIXEL].into_iter().enumerate() {
            let e = match self.stages[stage].program {
                Some(p) if p.asks(turn) => self.core.programs.settle(p, &self.stages[stage].user, self.core),
                Some(p) => p.edition(),
                None => 0,
            };
            if let Some(p) = self.stages[stage].program.filter(|_| crate::kinds::on()) {
                self.core.programs.look_at_kinds(p, e, &self.stages[stage].user, self.core);
                let mut t: Vec<(&str, &'static str)> = self.colors.iter().enumerate().filter_map(|(i, t)| Some((t.as_ref()?.texture.name.as_str(), if !self.colors_off && self.mask >> (4 * i) & 15 != 0 { "colour, written" } else { "colour, not written" }))).collect();
                t.extend(self.depth.as_ref().map(|t| (t.texture.name.as_str(), if self.raster.depth_write && self.raster.depth_test { "depth, written" } else if self.raster.stencil { "depth, stencil in use" } else { "depth, not written" })));
                crate::kinds::own_targets(self.core, p, &self.stages[stage].user, &t);
            }
            if self.key.editions[i] != e {
                self.key.editions[i] = e;
                self.key_changed = true;
            }
        }
        if crate::follow::on() {
            for stage in [VERTEX, PIXEL] {
                if let Some(p) = self.stages[stage].program {
                    crate::follow::write(self.core, p, &self.stages[stage].user, &self.part.join(" / "));
                }
            }
        }
        // (Tests: `GNM_NO_PIXEL=<hash>,...` draws whose vertex program is one of these without a pixel program: depth alone.)
        static NO_PIXEL: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        let np = NO_PIXEL.get_or_init(|| std::env::var("GNM_NO_PIXEL").map(|v| v.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect()).unwrap_or_default());
        if !np.is_empty() {
            let real = self.stages[PIXEL].program.map_or(0, |p| p as *const Program as usize);
            let want = if np.iter().any(|h| vertex.name.contains(h.as_str())) { 0 } else { real };
            if self.key.pixel != want {
                self.key.pixel = want;
                self.key_changed = true;
            }
        }
        // (Tests: `GNM_PIXEL_AS=<hash>:<hash>`: draws with the first pixel program use the second instead.)
        static PIXEL_AS: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
        if let Some((from, to)) = *PIXEL_AS.get_or_init(|| {
            let v = std::env::var("GNM_PIXEL_AS").ok()?;
            let (a, b) = v.split_once(':')?;
            Some((u64::from_str_radix(a, 16).ok()?, u64::from_str_radix(b, 16).ok()?))
        }) {
            if self.stages[PIXEL].program.is_some_and(|p| p.code == from) {
                if let Some(q) = self.core.programs.by_code(to) {
                    let want = q as *const Program as usize;
                    if self.key.pixel != want {
                        self.key.pixel = want;
                        self.key_changed = true;
                    }
                }
            }
        }
        // (`GNM_VERTEX_AS=<hash>:<hash>`: the same for the vertex program.)
        static VERTEX_AS: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
        if let Some((from, to)) = *VERTEX_AS.get_or_init(|| {
            let v = std::env::var("GNM_VERTEX_AS").ok()?;
            let (a, b) = v.split_once(':')?;
            Some((u64::from_str_radix(a, 16).ok()?, u64::from_str_radix(b, 16).ok()?))
        }) {
            if vertex.code == from {
                if let Some(q) = self.core.programs.by_code(to) {
                    let want = q as *const Program as usize;
                    if self.key.vertex != want {
                        self.key.vertex = want;
                        self.key_changed = true;
                    }
                }
            }
        }
        let probed = crate::watch::vertex_probing(vertex) as u8 | (self.stages[PIXEL].program.is_some_and(crate::watch::vertex_probing) as u8) << 1;
        // (Each probe has its own: a second one of the same program got the first one's pixel, 2026-12-25.)
        let probed = if probed != 0 { probed | crate::watch::turn() << 2 } else { 0 };
        if probed != self.key.probed {
            self.key.probed = probed;
            self.key_changed = true;
        }
        if (self.wait || self.targets_changed || !self.in_pass) && !self.begin_pass() {
            return false;
        }
        // (Where nothing but the depth counts, one program stands in for all that place their vertices alike.)
        if self.key_changed {
            let bare = self.key.colors.iter().all(|c| *c == Format::NONE) && self.key.probed == 0 && np.is_empty();
            self.stand = if bare { self.core.programs.depth_alone(vertex, self.stages[PIXEL].program) } else { None };
        }
        // (The formats this draw's vertex buffers have: its pipeline is made for them, `Programs::formats`.)
        let formats = match self.stand {
            Some(s) => self.core.programs.formats_alone(s, &self.stages[VERTEX].user, self.core),
            None => self.core.programs.formats(vertex, &self.stages[VERTEX].user, self.core),
        };
        if self.key.formats != formats {
            self.key.formats = formats;
            self.key_changed = true;
        }
        if self.key_changed {
            self.key_changed = false;
            let written = self.stages[PIXEL].program.map_or(0, |p| p.source.registers.get(11).copied().unwrap_or(0));
            self.key.mask = if self.colors_off { 0 } else { self.mask & written };
            for i in 0..8 {
                // (What nothing is drawn to doesn't make another pipeline.)
                if self.key.colors[i] == Format::NONE {
                    self.key.mask &= !(15 << (4 * i));
                }
            }
            let k = match self.stand {
                Some(s) => Key { vertex: s.program as *const Program as usize, depth: self.key.depth, topology: self.key.topology, lines: self.key.lines, record: [self.key.record[0], NO_RECORD], formats, alone: true, ..NO_KEY },
                None => self.key,
            };
            self.pipeline = Some(self.core.programs.graphics(&k));
        }
        let Some(pipeline) = self.pipeline else { return false };
        let has_depth = self.key.depth != Format::NONE;
        let mut raster = self.raster;
        raster.depth_test &= has_depth;
        raster.stencil &= self.key.depth.class() == FormatClass::DepthStencil;
        // (Tests: `GNM_DEPTH_OFF=<hash>,...` draws whose vertex program is one of these with a depth test that always passes (it
        // still writes where the draw writes depth: Vulkan writes depth only with the test on), no stencil test and no culling, to
        // see where their triangles land.)
        static DEPTH_OFF: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        let off = DEPTH_OFF.get_or_init(|| std::env::var("GNM_DEPTH_OFF").map(|v| v.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect()).unwrap_or_default());
        if !off.is_empty() && off.iter().any(|h| vertex.name.contains(h.as_str())) {
            (raster.depth_compare, raster.stencil, raster.cull_back, raster.cull_front) = (gpu::Compare::Always, false, false, false);
        }
        // (`GNM_NO_CULL=<hash>,...`: no culling of faces, all else as the game sets it.)
        static NO_CULL: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        let nc = NO_CULL.get_or_init(|| std::env::var("GNM_NO_CULL").map(|v| v.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect()).unwrap_or_default());
        if !nc.is_empty() && nc.iter().any(|h| vertex.name.contains(h.as_str())) {
            (raster.cull_back, raster.cull_front) = (false, false);
        }
        // (`GNM_DEPTH_ALWAYS=<hash>,...`: only the depth compare, made "always"; stencil and culling as the game sets them.)
        static ALWAYS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        let al = ALWAYS.get_or_init(|| std::env::var("GNM_DEPTH_ALWAYS").map(|v| v.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect()).unwrap_or_default());
        if !al.is_empty() && al.iter().any(|h| vertex.name.contains(h.as_str())) {
            raster.depth_compare = gpu::Compare::Always;
        }
        self.place(pipeline, &raster);
        let (c, told) = (&mut self.tape, &mut self.told);
        Self::words(c, told, 0, &self.stages[VERTEX].user[..(vertex.registers as usize).max(1)]);
        if let Some(p) = self.stages[PIXEL].program {
            Self::words(c, told, 1, &self.stages[PIXEL].user[..(p.registers as usize).max(1)]);
            if crate::watch::on() {
                crate::watch::say(self.core, "pixels", &p.name, &self.stages[PIXEL].user);
            }
        }
        if crate::watch::on() {
            crate::watch::say(self.core, "vertices", &vertex.name, &self.stages[VERTEX].user);
            // (And where its slots go: Sony's table of slots, as 16-bit entries; and its scratch table as handed over.)
            let s = self.stages[VERTEX].slots;
            if s != 0 && crate::watch::wanted(&vertex.name) {
                // SAFETY: Sony's table of slots is 0xD8 bytes.
                let t: Vec<String> = (0..0x6Cu64).map(|i| format!("{:04x}", unsafe { rd::<u16>(s + 2 * i) })).collect();
                gpu::say(0, &format!("watch: slots of {} at {s:#x}: {}", vertex.name, t.join(" ")));
                let n = unsafe { rd::<u16>(s) } as usize;
                gpu::say(0, &format!("watch: scratch ({n} words): {:x?}", &self.stages[VERTEX].scratch[..n.min(SCRATCH)]));
            }
        }
        true
    }

    /// Tells the card a draw's pipeline and state, as far as it doesn't know them.
    #[inline]
    fn place(&mut self, pipeline: &'static Planned, raster: &RasterState) {
        // The rectangle drawn to is cut to the targets: nothing may go beyond them.
        let v = self.viewport;
        let (v, rect) = self.rectangle(v);
        let (c, told) = (&mut self.tape, &mut self.told);
        let a = pipeline as *const Planned as usize;
        if told.graphics != a {
            told.graphics = a;
            self.counts.pipelines += 1;
            c.pipeline(pipeline);
        }
        if told.raster != Some(*raster) {
            c.raster(raster);
            told.raster = Some(*raster);
        }
        if told.view != Some((v, rect)) {
            told.view = Some((v, rect));
            c.view(v, rect);
        }
        if told.topology != Some(self.topology) {
            told.topology = Some(self.topology);
            c.topology(self.topology);
        }
    }

    /// The viewport, and the rectangle drawn to, cut to the targets. In a target with a part of its own for what the game draws at its
    /// beginning (`Texture::part`), both begin there. (The viewport stays as large as the game has it, the whole target: its places are
    /// points of that.)
    #[inline]
    fn rectangle(&self, mut v: Viewport) -> (Viewport, Rect) {
        let mut s = if self.scissor_on { self.scissor } else { [0, 0, 16384, 16384] };
        if let Some(&[x, y, ..]) = self.colors[0].as_ref().and_then(|t| t.texture.part.get()) {
            let [x, y] = self.moved.unwrap_or([x as f32, y as f32]);
            (v.x, v.y) = (v.x + x, v.y + y);
            let (x, y) = (x.round() as i32, y.round() as i32);
            s = [s[0] + x, s[1] + y, s[2] + x, s[3] + y];
        }
        if let Some((d, &[w, h])) = self.colors[0].as_ref().and_then(|t| Some((t.texture.image.desc, t.texture.drawn_as.get()?))) {
            let (kx, ky) = (d.width as f32 / w as f32, d.height as f32 / h as f32);
            (v.x, v.width, v.y, v.height) = (v.x * kx, v.width * kx, v.y * ky, v.height * ky);
            s = [(s[0] as f32 * kx) as i32, (s[1] as f32 * ky) as i32, (s[2] as f32 * kx).ceil() as i32, (s[3] as f32 * ky).ceil() as i32];
        }
        let (x0, y0) = (s[0].max(v.x as i32).max(0), s[1].max(v.y as i32).max(0));
        let (x1, y1) = (s[2].min((v.x + v.width) as i32).min(self.area.0 as i32), s[3].min((v.y + v.height) as i32).min(self.area.1 as i32));
        (v, Rect { x: x0, y: y0, width: (x1 - x0).max(0) as u32, height: (y1 - y0).max(0) as u32 })
    }

    /// The edges of a target's part (`Texture::part`) carried on to the target's: what covers the whole canvas, a fade or a menu's sheet,
    /// covers the whole picture. (Not once more where `spread_bound` has done it: something was drawn over the sides since.)
    pub fn spread(&mut self, t: &Arc<Texture>) {
        if std::mem::take(&mut self.carried) {
            return;
        }
        let t = t.clone();
        self.other(About::Texture(t.clone()), move |c| {
            let Some(&[x, y, w, h]) = t.part.get() else { return };
            let (tw, th) = (t.image.desc.width, t.image.desc.height);
            c.buffers(Access::All, Access::CopyFrom);
            c.buffers(Access::All, Access::CopyTo);
            c.barriers();
            let r = |x: u32, y: u32, w: u32, h: u32| Region { mip: 0, layer: 0, layers: 1, offset: [x as i32, y as i32, 0], size: [w, h, 1] };
            // (At its sides row by row, for the black bars of a cutscene end there. Above and below it the corner's colour: such bars, fades
            // and sheets reach the corners, while the map's parchment, which lies on the edge between them, would be smeared.)
            // (Taken from two points inside: a sheet moved by part of a point ends a little before the canvas does.)
            let (i, j) = (if x > 0 { 2 } else { 0 }, if y > 0 { 2 } else { 0 });
            let (right, low) = ((x + w).min(tw) - i, (y + h).min(th) - j);
            let sides = [(r(x + i, 0, 1, th), r(0, 0, x + i, th)), (r(right - 1, 0, 1, th), r(right, 0, tw - right, th))];
            let ends = [(r(0, y + j, 1, 1), r(0, 0, tw, y + j)), (r(0, low - 1, 1, 1), r(0, low, tw, th - low))];
            for (from, to) in sides.into_iter().filter(|_| i > 0).chain(ends.into_iter().filter(|_| j > 0)) {
                if to.size[0] > 0 && to.size[1] > 0 {
                    c.blit(&t.image, &from, &t.image, &to, false);
                }
            }
            c.buffers(Access::CopyTo, Access::Work);
        });
    }

    /// The same for the target being drawn to, before something is drawn over all of it.
    pub fn spread_bound(&mut self) {
        if let Some(t) = self.colors[0].as_ref().map(|t| t.texture.clone()).filter(|t| t.part.get().is_some()) {
            self.carried = false;
            self.spread(&t);
            self.carried = true;
        }
    }

    /// Tells the card the user registers of a half that it doesn't know yet.
    #[inline]
    fn words(c: &mut Tape, told: &mut Told, half: usize, w: &[u32]) {
        let at = half * 16;
        let known = told.known[half] as usize;
        if w.len() <= known && told.words[at..at + w.len()] == *w {
            return;
        }
        told.words[at..at + w.len()].copy_from_slice(w);
        told.known[half] = known.max(w.len()) as u32;
        c.words(at as u32, w);
    }

    /// Says on the tape how things stand, when it is time: it can be cut there.
    #[inline]
    fn stand(&mut self) {
        if self.tape.due() {
            let pass = self.in_pass.then(|| self.tape.pass());
            self.stands(pass);
        }
    }
    /// (For a frame that is kept) in front of what may come again, or may not: a pass, commands of the port's own.
    fn apart(&mut self) {
        if self.tape.kept {
            self.stands(None);
        }
    }
    fn stands(&mut self, pass: Option<u32>) {
        let s = self.state(pass);
        self.tape.state(s);
    }
    fn state(&self, pass: Option<u32>) -> State {
        let t = &self.told;
        // SAFETY: slots of draws' pipelines are never freed.
        let pipeline = unsafe { (t.graphics as *const Planned).as_ref() };
        let index = t.index.and_then(|(a, wide)| self.core.space.find(a).map(|(b, at)| (b, at, wide)));
        State { pass, pipeline, raster: t.raster, view: t.view, topology: t.topology, index, words: t.words, known: t.known }
    }

    /// (Tests: `GNM_NO_DRAW=<hash>,...` draws whose vertex program is one of these are left out, counted ones too.)
    fn left_out(&self) -> bool {
        static NO_DRAW: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        let l = NO_DRAW.get_or_init(|| std::env::var("GNM_NO_DRAW").map(|v| v.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect()).unwrap_or_default());
        !l.is_empty() && self.stages[VERTEX].program.is_some_and(|v| l.iter().any(|h| v.name.contains(h.as_str())))
    }

    /// Where a draw's first instance stands in the registers (zero, unless the game sets it).
    fn first_instance(&self) -> u32 {
        let b = &self.stages[VERTEX];
        b.program.and_then(|p| p.instance_register).map_or(0, |r| b.user[r as usize])
    }

    fn indices(&mut self) -> bool {
        if self.told.index == Some((self.index, self.wide)) {
            return true;
        }
        let Some((b, at)) = self.core.space.find(self.index) else { return false };
        self.told.index = Some((self.index, self.wide));
        self.tape.index_buffer(b, at, self.wide);
        true
    }

    pub fn draw(&mut self, count: u32) {
        if !self.ready() {
            self.lose("a draw");
            return;
        }
        let first = self.first_instance();
        self.counts.draws += 1;
        self.counts.watched += self.watched();
        self.step(None, |s| format!("draw {count} x {} with {}", s.instances, s.drawn_with()));
        self.casts("without indices", count as u64 / 3 * self.instances as u64);
        self.casting(false);
        self.tape.draw(count, self.instances, 0, first);
        self.stand();
    }

    /// The indexed draws to come take their arguments from there, whatever the game says: the card has had its word on them.
    pub fn drawn_by(&mut self, arguments: u64) {
        self.by = Some(arguments);
    }
    /// No longer. What those draws needed is given back, to draw them again without asking the game (`draw_again`); `true`: that
    /// holds as long as the circumstances do.
    pub fn drawn(&mut self) -> (Vec<Prepared>, bool) {
        self.by = None;
        let l = std::mem::take(&mut self.kept);
        let settled = l.iter().all(|x| x.1);
        (l.into_iter().map(|x| x.0).collect(), settled)
    }
    /// The rectangle drawn to made empty, or as it was (a trial: draws that touch no pixel). Returns what it was.
    pub fn nowhere(&mut self, was: Option<([i32; 4], bool)>) -> ([i32; 4], bool) {
        let now = (self.scissor, self.scissor_on);
        (self.scissor, self.scissor_on) = was.unwrap_or(([0; 4], true));
        now
    }

    /// A draw as it was before, with arguments from memory.
    pub fn draw_again(&mut self, p: &Prepared, arguments: u64) {
        let Some((b, at)) = self.core.space.find(arguments) else { return self.lose("a draw") };
        if (self.wait || self.targets_changed || !self.in_pass) && !self.begin_pass() {
            return self.lose("a draw");
        }
        self.place(p.pipeline, &p.raster);
        (self.index, self.wide) = p.indices;
        if !self.indices() {
            return self.lose("a draw");
        }
        let (c, told) = (&mut self.tape, &mut self.told);
        Self::words(c, told, 0, &p.user[0][..p.registers[0]]);
        Self::words(c, told, 1, &p.user[1][..p.registers[1]]);
        self.counts.draws += 1;
        self.casting(false);
        let c = &mut self.tape;
        c.draw_indirect(b, at, true);
        self.stand();
        self.step(Some((arguments, 5)), |s| format!("a draw again with {}", s.drawn_with()));
    }

    /// A draw as it was before, with its arguments given here (`draw_again` without the card's word on them; trials).
    pub fn draw_given(&mut self, p: &Prepared, count: u32, first: u32, instances: u32) {
        if (self.wait || self.targets_changed || !self.in_pass) && !self.begin_pass() {
            return self.lose("a draw");
        }
        self.place(p.pipeline, &p.raster);
        (self.index, self.wide) = p.indices;
        if !self.indices() {
            return self.lose("a draw");
        }
        let (c, told) = (&mut self.tape, &mut self.told);
        Self::words(c, told, 0, &p.user[0][..p.registers[0]]);
        Self::words(c, told, 1, &p.user[1][..p.registers[1]]);
        self.counts.draws += 1;
        self.casting(false);
        let c = &mut self.tape;
        c.draw_indexed(count, instances, first, 0);
        self.stand();
    }

    pub fn draw_indexed(&mut self, first: u32, count: u32) {
        if let Some(a) = self.by {
            let before = std::mem::replace(&mut self.arguments, a);
            self.draw_indirect(0, true);
            self.arguments = before;
            if let Some(p) = self.prepared(NO_RECORD) {
                self.kept.push(p);
            }
            return;
        }
        if !self.ready() || !self.indices() {
            self.lose("a draw");
            return;
        }
        let instance = self.first_instance();
        self.counts.draws += 1;
        self.counts.watched += self.watched();
        self.step(None, |s| format!("draw indexed {count} from {first} x {} with {}", s.instances, s.drawn_with()));
        self.casts("direct", count as u64 / 3 * self.instances as u64);
        let known = self.cast(first, count);
        self.casting(known);
        self.tape.draw_indexed(count, self.instances, first, instance);
        self.stand();
    }
    /// (`native casters`) A draw into a picture of depths alone is counted.
    fn casts(&self, how: &'static str, triangles: u64) {
        if !crate::casters::telling() || self.colors.iter().any(|c| c.is_some()) {
            return;
        }
        let Some(d) = &self.depth else { return };
        let v = self.stages[VERTEX].program.map_or(String::new(), |p| p.name.clone());
        let name = || format!("{v} with {}", self.stages[PIXEL].program.map_or("none", |p| &p.name));
        crate::casters::count(&format!("{} {} {}", d.texture.name, d.layer, self.part.join(" / ")), self.stand, name, how, triangles);
    }

    /// What of the state at this moment, apart from what a material sets, decides about a draw: if it is the same, so is what
    /// `prepare` gives. `more`: what the caller knows besides.
    pub fn circumstances(&self, more: &[u32]) -> u64 {
        let r = &self.raster;
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        let mut add = |v: u32| h = (h ^ v as u64).wrapping_mul(0x100_0000_01B3).rotate_left(23);
        for t in &self.colors {
            add(t.as_ref().map_or(0, |t| t.format.0 as u32));
        }
        add(self.depth.as_ref().map_or(0, |t| t.format.0 as u32));
        let on = [self.colors_off, r.depth_test, r.depth_write, r.stencil].iter().fold(0, |w, b| w << 1 | *b as u32);
        add(on << 8 | r.depth_compare as u32);
        for f in [&r.front, &r.back] {
            add(u32::from_le_bytes([f.ops[0], f.ops[1], f.ops[2], f.compare]));
        }
        // (A program made for images of another kind than these draws were worked out with.)
        add(self.core.programs.changed.load(std::sync::atomic::Ordering::Relaxed));
        more.iter().for_each(|v| add(*v));
        h
    }

    /// Works out what draws with the programs, tables and state set now need, for `draw_counted`: each takes a pointer of its
    /// own in place of the table of resources set last (which only has to be one of its kind). None: not now. `true`: it holds
    /// for as long as the circumstances do.
    pub fn prepare(&mut self) -> Option<(Prepared, bool)> {
        let register = |b: &Bound| {
            // SAFETY: Sony's table of the program's slots: where the pointer goes, how many words it has.
            let (first, n) = if b.slots == 0 { (0, 0) } else { unsafe { (rd::<u8>(b.slots + 0x10), rd::<u8>(b.slots + 0x11)) } };
            if b.program.is_some() && n == 2 && first < 15 { first } else { NO_RECORD }
        };
        let record = [register(&self.stages[VERTEX]), register(&self.stages[PIXEL])];
        if !self.ready_for(record) {
            return None;
        }
        self.prepared(record[0])
    }
    /// What many decals of one kind need to be drawn with one command (`draw_counted`), from what the colours of one of them were drawn with alone: each finds its own
    /// table of resources, `table` for the one given, by its number, and leaves out what is outside its box itself, without the bit in the stencil that its mark sets
    /// (0x80). None: they take more than that table.
    pub fn together(&self, p: &Prepared, table: u64) -> Option<Prepared> {
        let k = p.pipeline.key();
        // SAFETY: programs are never freed; the key was made from references to them.
        let register = |a: usize| unsafe { (a as *const Program).as_ref() }?.source.usage.iter().find(|u| u.kind == shaders::program::usage::TABLE_OF_RESOURCES && u.register < 15).map(|u| u.register);
        let at = [register(k.vertex)?, register(k.pixel)?];
        let is = |s: usize| p.user[s][at[s] as usize] as u64 | (p.user[s][at[s] as usize + 1] as u64) << 32;
        if k.record != [NO_RECORD; 2] || is(0) != table || is(1) != table {
            return None;
        }
        let mut raster = p.raster;
        (raster.stencil_read, raster.stencil_ref, raster.stencil_write) = (raster.stencil_read & !0x80, raster.stencil_ref & !0x80, 0);
        for f in [&mut raster.front, &mut raster.back] {
            f.ops = [0; 3];
        }
        let record = [at[0], at[1] | crate::programs::INSIDE];
        Some(Prepared { pipeline: self.core.programs.graphics(&Key { record, ..k }), raster, indices: p.indices, record: at[0], registers: p.registers, user: p.user })
    }
    /// What the draw needs that was just made ready.
    fn prepared(&self, record: u8) -> Option<(Prepared, bool)> {
        let has_depth = self.key.depth != Format::NONE;
        let mut raster = self.raster;
        raster.depth_test &= has_depth;
        raster.stencil &= self.key.depth.class() == FormatClass::DepthStencil;
        let count = |s: usize| self.stages[s].program.map_or(0, |p| (p.registers as usize).max(1));
        let settled = [VERTEX, PIXEL].iter().all(|s| self.stages[*s].program.is_none_or(|p| p.settled()));
        Some((Prepared { pipeline: self.pipeline?, raster, indices: (self.index, self.wide), record, registers: [count(VERTEX), count(PIXEL)], user: [self.stages[VERTEX].user, self.stages[PIXEL].user] }, settled))
    }

    /// As many indexed draws as the card has counted, with arguments it wrote.
    pub fn draw_counted(&mut self, p: &Prepared, d: &Counted) {
        if self.left_out() {
            return;
        }
        let find = |a: u64| self.core.space.find(a);
        let (Some((b, at)), Some((n, n_at)), Some((r, r_at))) = (find(d.draws), find(d.count), find(d.records)) else { return self.lose("counted draws") };
        if (self.wait || self.targets_changed || !self.in_pass) && !self.begin_pass() {
            return self.lose("counted draws");
        }
        self.place(p.pipeline, &p.raster);
        (self.index, self.wide) = (d.indices, d.wide);
        if !self.indices() {
            return self.lose("counted draws");
        }
        let (c, told) = (&mut self.tape, &mut self.told);
        let mut u = p.user[0];
        if p.record != NO_RECORD {
            let a = r.address + r_at;
            (u[p.record as usize], u[p.record as usize + 1]) = (a as u32, (a >> 32) as u32);
        }
        Self::words(c, told, 0, &u[..p.registers[0]]);
        Self::words(c, told, 1, &p.user[1][..p.registers[1]]);
        self.counts.draws += 1;
        if self.sun.is_some() {
            // (The static world's solid pieces, all in one list: the caller tells rays of them itself, `native::rays`.)
            let k = p.pipeline.key();
            // SAFETY: programs are never freed; the key was made from a reference to it.
            let v: &'static Program = unsafe { &*(k.vertex as *const Program) };
            let known = k.alone && self.core.programs.depth_alone(v, None).is_some_and(crate::casters::plain);
            self.casting(known);
        }
        let c = &mut self.tape;
        c.draw_counted(b, at, n, n_at, d.most);
        if crate::casters::telling() {
            let k = p.pipeline.key();
            // SAFETY: programs are never freed; the key was made from a reference to it.
            let v: &'static Program = unsafe { &*(k.vertex as *const Program) };
            let was = std::mem::replace(&mut self.stand, if k.alone { self.core.programs.depth_alone(v, None) } else { None });
            self.casts("counted", 0);
            self.stand = was;
        }
        self.stand();
        self.step(Some((d.count, 1)), |s| format!("up to {} draws with {}", d.most, s.drawn_with()));
    }

    /// Draws a pass's buckets by commands the card makes itself (`generated_pass`, whose lists the caller's program has made
    /// on the card since). False: not so (the caller draws them one by one).
    pub fn draw_generated(&mut self, g: GeneratedPass) -> bool {
        if !crate::generated::on(self.core.g) || g.groups.is_empty() || self.left_out() {
            return false;
        }
        if (self.wait || self.targets_changed || !self.in_pass) && !self.begin_pass() {
            self.lose("buckets drawn by commands the card makes");
            return true;
        }
        // The rectangle drawn to is cut to the targets, as `place` does.
        let (v, rect) = self.rectangle(self.viewport);
        let (topology, gpu, programs, n, buckets) = (self.topology, self.core.g, self.core.programs, g.groups.len(), g.buckets);
        let show = crate::generated::SHOW.swap(0, std::sync::atomic::Ordering::Relaxed) != 0;
        let lists = g.lists;
        let groups = g.groups;
        self.tape.arguments();
        self.tape.other(About::Pass, move |c| {
            c.viewports(&[v], &[rect]);
            c.topology(topology);
            for x in &groups {
                c.raster(&x.raster, None);
                if let Some((set, first)) = x.set.ready(gpu, programs, x.upto).filter(|_| crate::generated::drawn()) {
                    let (bytes, align, types) = set.requirements(x.members, x.most);
                    if let Some(work) = crate::generated::work(gpu, bytes, align, types) {
                        // (The set's first pipeline bound, as the interface asks; the entries change to theirs.)
                        c.pipeline(first);
                        c.execute_generated(set, x.entries, x.members, x.count, x.most, work);
                        continue;
                    }
                }
                // (Without the set: one by one, as `draw_counted` does.)
                for o in &x.ones {
                    let Some(p) = o.pipeline.get(programs) else { continue };
                    c.pipeline(p);
                    c.index_buffer(o.index.0, o.index.1, o.index.2);
                    c.words(0, &o.words);
                    c.draw_counted(o.draws.0, o.draws.1, o.count.0, o.count.1, o.most, 20);
                }
            }
        });
        // (Afterwards the card knows no pipeline, push constants or index buffer.)
        self.told = Told::default();
        if show {
            self.show_lists(&lists);
        }
        self.counts.draws += buckets as u32;
        self.step(None, |_| format!("{buckets} buckets in {n} groups drawn by commands the card makes"));
        true
    }

    /// The card's lists of a pass copied where the processor can read them, and the first entries written to the log
    /// (`native generated show`).
    fn show_lists(&mut self, lists: &Lists) {
        let find = |a: u64| self.core.space.find(a);
        let n = lists.n as u64;
        let (Ok(back), Some((eb, eat)), Some((cb, cat))) = (self.core.g.readback_buffer(n * gpu::GENERATED_ENTRY as u64 + n * 4 + 16), find(lists.entries), find(lists.counts)) else { return };
        let back = std::sync::Arc::new(back);
        let to = back.clone();
        // SAFETY: the table the processor wrote this frame, `1 + 2 n` words.
        let groups: Vec<u32> = (0..1 + 2 * n as usize).map(|i| unsafe { (lists.groups as *const u32).add(i).read() }).collect();
        self.other(About::Frame, move |c| {
            c.copy_buffer(eb, eat, &to, 0, n * gpu::GENERATED_ENTRY as u64);
            c.copy_buffer(cb, cat, &to, n * gpu::GENERATED_ENTRY as u64, n * 4);
        });
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            // SAFETY: a readback buffer the card has written by now.
            let w = unsafe { std::slice::from_raw_parts(back.ptr() as *const u32, (n * gpu::GENERATED_ENTRY as u64 / 4 + n) as usize) };
            let (entries, counts) = w.split_at((n * gpu::GENERATED_ENTRY as u64 / 4) as usize);
            let g = (groups[0] as usize).min(n as usize);
            gpu::say(0, &format!("generated lists: {g} groups, table {:?}, counts {:?}", &groups[..1 + 2 * g], &counts[..g]));
            for k in 0..g.min(4) {
                let first = groups[1 + 2 * k] as usize;
                for e in 0..(counts[k] as usize).min(3) {
                    let x = &entries[(first + e) * crate::generated::ENTRY_WORDS..(first + e + 1) * crate::generated::ENTRY_WORDS];
                    gpu::say(0, &format!("  group {k} entry {e}: place {}, words {:08x?}, indices {:#x} ({} bytes, type {}), draws {:#x} stride {} count {}", x[0], &x[4..12], x[36] as u64 | (x[37] as u64) << 32, x[38], x[39], x[40] as u64 | (x[41] as u64) << 32, x[42], x[43]));
                }
            }
        });
    }

    /// A draw whose arguments lie in memory, at an offset from where `arguments` says.
    pub fn draw_indirect(&mut self, offset: u32, indexed: bool) {
        if self.left_out() {
            return;
        }
        let a = self.core.space.find(self.arguments + offset as u64);
        if !self.ready() || indexed && !self.indices() || a.is_none() {
            self.lose("a draw");
            return;
        }
        let (b, at) = a.unwrap();
        self.counts.draws += 1;
        self.counts.watched += self.watched();
        if self.watched() != 0 {
            WATCHED_AT.store(self.arguments + offset as u64, std::sync::atomic::Ordering::Relaxed);
        }
        self.step(Some((self.arguments + offset as u64, if indexed { 5 } else { 4 })), |s| {
            let v = &s.viewport;
            let i = if indexed { format!(" indices at {:#x} ({} bits, {:?})", s.index, if s.wide { 32 } else { 16 }, s.topology) } else { String::new() };
            let i = format!("{i} view {}x{} at {},{} depth {}..{} scissor {:?} {}", v.width, v.height, v.x, v.y, v.min, v.max, s.scissor, if s.scissor_on { "on" } else { "off" });
            format!("draw {}indirect{i} with {}", if indexed { "indexed " } else { "" }, s.drawn_with())
        });
        // (Test: `GNM_DIRECT=<hash>:<indices>:<instances>` indexed indirect draws whose vertex program is that one drawn with
        // these counts from the first index and instance instead of the card's arguments.)
        static DIRECT: std::sync::OnceLock<Option<(String, u32, u32)>> = std::sync::OnceLock::new();
        if let (true, Some((h, count, instances))) = (indexed, DIRECT.get_or_init(|| {
            let v = std::env::var("GNM_DIRECT").ok()?;
            let mut p = v.split(':');
            Some((p.next()?.to_string(), p.next()?.parse().ok()?, p.next()?.parse().ok()?))
        })) {
            if self.stages[VERTEX].program.is_some_and(|v| v.name.contains(h.as_str())) {
                self.tape.draw_indexed(*count, *instances, 0, 0);
                self.stand();
                return;
            }
        }
        // (`GPU_NUMBERS=1`: what the card does with a watched one.)
        let g = self.core.g;
        let asked = if self.watched() != 0 && g.caps.numbers { g.numbers().zip(g.query(gpu::Query::Samples)) } else { None };
        if let Some((n, s)) = asked {
            self.tape.other(crate::tape::About::Pass, move |c| {
                c.number(n, true);
                c.count_samples(s, true);
            });
        }
        self.casts("indirect", 0);
        self.casting(false);
        self.tape.draw_indirect(b, at, indexed);
        if let Some((n, s)) = asked {
            self.tape.other(crate::tape::About::Pass, move |c| {
                c.count_samples(s, false);
                c.number(n, false);
            });
            crate::watch::NUMBERED.lock().push((n, s));
        }
        self.stand();
    }

    /// A dispatch of the game's was just told: what somebody wants done behind it (`AFTER`).
    fn behind(&mut self) {
        if crate::casters::ON.load(std::sync::atomic::Ordering::Relaxed) {
            if let (Some(f), Some(p)) = (AFTER.get(), self.stages[COMPUTE].program) {
                let user = self.stages[COMPUTE].user;
                f(self, p, &user);
            }
        }
    }
    /// Compute work with the program and registers set. False: something is missing.
    fn compute(&mut self, what: What) -> bool {
        let Some(p) = self.stages[COMPUTE].program else { return false };
        self.hand_over(COMPUTE);
        // (Work of the port's own in its place, where it wants: an upscaler in the game's temporal anti-aliasing's.)
        if let Some(f) = INSTEAD.get() {
            let user = self.stages[COMPUTE].user;
            if f(self, p, &user, &what) {
                return true;
            }
        }
        let turn = self.counts.dispatches.wrapping_add(self.core.turn.load(std::sync::atomic::Ordering::Relaxed));
        let edition = if p.asks(turn) { self.core.programs.settle(p, &self.stages[COMPUTE].user, self.core) } else { p.edition() };
        if crate::kinds::on() {
            self.core.programs.look_at_kinds(p, edition, &self.stages[COMPUTE].user, self.core);
        }
        if crate::follow::on() {
            crate::follow::write(self.core, p, &self.stages[COMPUTE].user, &self.part.join(" / "));
        }
        if !p.seen.load(std::sync::atomic::Ordering::Relaxed) {
            self.core.programs.dispatched(p);
        }
        let probed = if crate::watch::PROBING.load(std::sync::atomic::Ordering::Relaxed) { crate::watch::probed(self.core, p) } else { None };
        // (Things that move note how far they went, for the pictures between two frames: another edition of the program, some words more.)
        let noting = if crate::moves::ON.load(std::sync::atomic::Ordering::Relaxed) && probed.is_none() { crate::moves::noting(self.core, p, edition, &self.stages[COMPUTE].user) } else { None };
        let (edition, words, count) = match noting {
            Some((e, w)) => (e, w, 16),
            None => (edition, self.stages[COMPUTE].user, p.registers.clamp(1, 16) as u8),
        };
        let pipeline = match probed {
            Some(x) => Made::Now(x),
            None if crate::programs::compute_later() => {
                if !self.core.programs.want(p, edition) {
                    return false;
                }
                Made::Later(p, edition)
            }
            None => match self.core.programs.compute(p, edition) {
                Some(x) => Made::Now(x),
                None => return false,
            },
        };
        if crate::watch::on() {
            crate::watch::say(self.core, "dispatch", &p.name, &self.stages[COMPUTE].user);
        }
        self.add(Step { pipeline: Some(pipeline), program: Some(p), edition, what, words, count, own: (0, 0), name: None, read_after: false }, &[]);
        true
    }
    fn add(&mut self, mut s: Step, touches: &[Touch]) {
        self.ordered();
        if crate::trail::naming() {
            s.name = Some(self.part.join(" / ").into());
        }
        self.tape.step(s, touches);
        self.counts.dispatches += 1;
        // (It may be moved into other lists of commands: draws that follow tell the card everything anew.)
        self.told = Told::default();
    }
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        if grass_order() && self.stages[COMPUTE].program.is_some_and(|p| p.code == 0xb09b_a8b5_7722_fd75) && self.stages[COMPUTE].user[2] == 0x610 / 4 {
            self.tape.marks |= 1;
        }
        if x == 11 && crate::watch::VIEWS_LEFT.load(std::sync::atomic::Ordering::Relaxed) > 0 && self.stages[COMPUTE].user[2] == 0x2C0 {
            let u = &self.stages[COMPUTE].user;
            crate::watch::view(self.core, self.part.join(" / "), u[0] as u64 | ((u[1] & 0xFFF) as u64) << 32);
        }
        if self.compute(What::Groups([x, y, z])) {
            self.did(|s| s.dispatched());
            self.mark(|s| format!("{x} x {y} x {z} of {}", s.stages[COMPUTE].program.map_or("-", |p| &p.name)));
            self.behind();
            self.step(None, |s| {
                let u = &s.stages[COMPUTE].user;
                // (A copy of a view's 0xB00 bytes, SetViewParams: the camera's place it carries, +0x230.)
                let from = u[0] as u64 | ((u[1] & 0xFFF) as u64) << 32;
                let camera = if x == 11 && u[2] == 0x2c0 {
                    let f: Vec<String> = (0..3u64).map(|i| s.core.space.read(from + 0x230 + 4 * i).map_or("?".into(), |w| format!("{:.2}", f32::from_bits(w)))).collect();
                    format!(" camera at {}", f.join(" "))
                } else {
                    String::new()
                };
                format!("dispatch {x} x {y} x {z} of {} registers {:x?}{camera}{}", s.stages[COMPUTE].program.map_or("-", |p| &p.name), &u[..8], s.looks_at(COMPUTE))
            });
        } else {
            self.lose("a dispatch");
        }
    }
    /// Groups as the words say that lie at an offset from where `arguments` says.
    pub fn dispatch_arguments(&mut self, offset: u32) {
        self.dispatch_indirect(self.arguments + offset as u64);
    }
    pub fn dispatch_indirect(&mut self, address: u64) {
        if grass_order() && self.stages[COMPUTE].program.is_some_and(|p| p.code == 0xc0c5_e8c1_a2d2_5ecf) {
            self.tape.marks |= 2;
        }
        let a = self.core.space.find(address);
        if a.is_some_and(|(b, at)| self.compute(What::Indirect { b, at, address })) {
            self.did(|s| s.dispatched());
            self.mark(|s| format!("as many as {address:#x} says of {}", s.stages[COMPUTE].program.map_or("-", |p| &p.name)));
            self.behind();
            self.step(Some((address, 3)), |s| format!("dispatch indirect of {}{}", s.stages[COMPUTE].program.map_or("-", |p| &p.name), s.looks_at(COMPUTE)));
        } else {
            self.lose("a dispatch");
        }
    }

    /// Commands of the port's own beside a dispatch of one of the game's programs: they come again for a picture between two frames where that does.
    pub fn along(&mut self, code: u64, f: impl Fn(&mut Commands) + Send + Sync + 'static) {
        self.barrier();
        self.other(About::Program(code), f);
        self.barrier();
    }

    /// Commands of the port's own in a dispatch's place (`INSTEAD`), recorded where the dispatch would have been: the compute
    /// work before and after stays apart from it (it ends a run), and nothing bound before holds after it but the table.
    pub fn instead(&mut self, f: impl Fn(&mut Commands) + Send + Sync + 'static) {
        self.settle_clears();
        self.apart();
        self.ordered();
        self.tape.other(About::Program(self.stages[COMPUTE].program.map_or(0, |p| p.code)), f);
        self.counts.dispatches += 1;
        self.told = Told::default();
    }

    /// A program of the port's own, with the words it takes and what it touches.
    pub fn run(&mut self, name: &str, p: &'static Pipeline, words: &[u32], groups: [u32; 3], touches: &[Touch]) {
        let mut w = [0; 16];
        w[..words.len()].copy_from_slice(words);
        self.add(Step { pipeline: Some(Made::Now(p)), program: None, edition: 0, what: What::Groups(groups), words: w, count: words.len() as u8, own: (0, 0), name: None, read_after: false }, touches);
        self.did(|s| format!("{} {name}", s.part.join(" / ")));
        self.mark(|_| format!("{groups:?} of {name}"));
        self.step(None, |_| format!("dispatch {groups:?} of {name}"));
    }

    // --- Clears, copies, labels -------------------------------------------------------------------------------------------

    /// Clears what is bound: all colour targets, depth, stencil.
    pub fn clear_bound(&mut self, color: Option<[f32; 4]>, depth: Option<f32>, stencil: Option<u8>) {
        let has_depth = self.depth.is_some();
        let has_stencil = self.depth.as_ref().is_some_and(|t| t.texture.format.class() == FormatClass::DepthStencil);
        let (depth, stencil) = (depth.filter(|_| has_depth), stencil.filter(|_| has_stencil));
        if self.in_pass && !self.targets_changed && !self.wait {
            let l: Vec<_> = (0..8).filter_map(|i| Some((i as u32, clear_value(color?, self.colors[i].as_ref()?.format)?))).collect();
            if !l.is_empty() || depth.is_some() || stencil.is_some() {
                let (area, layers) = (Rect { x: 0, y: 0, width: self.area.0, height: self.area.1 }, self.area.2);
                self.tape.other(About::Pass, move |c| c.clear_targets(&l, depth, stencil, area, layers));
            }
            return;
        }
        if self.in_pass {
            self.end_pass();
        }
        for i in 0..8 {
            if let (Some(c), Some(t)) = (color, &self.colors[i]) {
                self.clear_colors[i] = clear_value(c, t.format).or(self.clear_colors[i]);
            }
        }
        self.clear_depth = depth.or(self.clear_depth);
        self.clear_stencil = stencil.or(self.clear_stencil);
    }

    /// Clears layers of one level of a texture.
    pub fn clear_color(&mut self, t: &Arc<Texture>, mip: u32, layer: u32, layers: u32, format: Format, color: [f32; 4]) {
        let Some(v) = clear_value(color, format) else { return };
        let t = t.clone();
        self.other(About::Texture(t.clone()), move |c| {
            c.buffers(Access::Work, Access::CopyTo);
            c.barriers();
            c.clear_image(&t.image, mip, layer, layers, v, crate::programs::whole(format));
            c.buffers(Access::CopyTo, Access::Work);
        });
    }

    /// Copies all of one texture's levels into layers of another.
    pub fn copy_into_layer(&mut self, to: &Arc<Texture>, layer: u32, from: &Arc<Texture>) {
        let (to, from) = (to.clone(), from.clone());
        self.other(About::Texture(to.clone()), move |c| {
            c.buffers(Access::Work, Access::CopyFrom);
            c.buffers(Access::Work, Access::CopyTo);
            c.barriers();
            copy_levels(c, &to, layer, &from);
            c.buffers(Access::CopyTo, Access::Work);
        });
    }

    /// What programs wrote beside a depth texture becomes its depth.
    pub fn settle_depth(&mut self, t: &Arc<Texture>) {
        let (core, t) = (self.core, t.clone());
        self.other(About::Texture(t.clone()), move |c| {
            if let Err(e) = core.textures.settle_depth(c, &t, false) {
                gpu::say(2, &format!("{}: {e}", t.name));
            }
        });
    }

    /// Writes words into the game's memory once everything before is done and can be seen. False: the card can't reach it.
    pub fn write(&mut self, address: u64, words: &[u32]) -> bool {
        let Some((b, at)) = self.core.space.find(address) else { return false };
        let mut w = [0; 16];
        let n = words.len().min(16);
        w[..n].copy_from_slice(&words[..n]);
        self.barrier();
        self.step(None, |_| format!("label {address:#x} = {:x?}", &words[..n]));
        let t = Touch::Memory { from: address, to: address + n as u64 * 4, how: How::Written };
        let shared = self.core.space.shared(address);
        self.add(Step { pipeline: None, program: None, edition: 0, what: What::Write { b, at, shared }, words: w, count: n as u8, own: (0, 0), name: None, read_after: false }, &[t]);
        self.barrier();
        true
    }

    /// Names what follows, for frame debuggers.
    pub fn label(&mut self, name: &str) {
        if crate::trail::naming() {
            self.part.push(name.to_string());
        }
        if self.core.g.validating() {
            self.settle_clears();
            let name = name.to_string();
            self.tape.other(About::Frame, move |c| c.label(&name));
            self.labels += 1;
        }
    }
    pub fn label_end(&mut self) {
        self.part.pop();
        if self.labels > 0 {
            self.labels -= 1;
            self.settle_clears();
            self.tape.other(About::Frame, |c| c.label_end());
        }
    }

    /// The list is whole.
    pub fn finish(&mut self) -> Tape {
        while self.labels > 0 {
            self.label_end();
        }
        self.settle_clears();
        if self.wait {
            // (What the next list does waits as well.)
            self.outside();
        }
        self.time();
        self.since.clear();
        if !self.times.is_empty() {
            crate::trail::timed(std::mem::take(&mut self.times));
        }
        if let Some(t) = crate::trail::on() {
            t.submitted(std::mem::take(&mut self.steps));
        }
        if !self.trace.is_empty() {
            crate::trail::traced(std::mem::take(&mut self.trace));
        }
        std::mem::take(&mut self.tape)
    }
}

/// Copies all levels of `from` into `to`, from layer `layer` on.
pub(crate) fn copy_levels(c: &mut Commands, to: &Texture, layer: u32, from: &Texture) {
    let (a, b) = (&from.image.desc, &to.image.desc);
    // (Levels as the game counts them; either may be without its largest, `textures::DROP`, or have them in images of their own.)
    let (x, y) = (from.dropped, to.dropped);
    for mip in from.top().max(y)..(a.mips + x).min(b.mips + y) {
        let Some((image, begins)) = from.holds(mip) else { continue };
        let size = [(image.desc.width >> (mip - begins)).max(1), (image.desc.height >> (mip - begins)).max(1), 1];
        let layers = a.layers.min(b.layers.saturating_sub(layer));
        if layers == 0 {
            return;
        }
        let r = |mip, layer| Region { mip, layer, layers, offset: [0; 3], size };
        c.copy_image(&image, &r(mip - begins, 0), &to.image, &r(mip - y, layer));
    }
}

/// The value that leaves in a target what the console's clear would: its clears write the numbers as they are, ours go through
/// the target's curve. None: the console doesn't clear such a format.
fn clear_value(c: [f32; 4], f: Format) -> Option<[f32; 4]> {
    if matches!(f.0, 2 | 16 | 41) {
        return None;
    }
    if f.srgb_pair().is_some_and(|p| p.1 == f) {
        let linear = |v: f32| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        return Some([linear(c[0]), linear(c[1]), linear(c[2]), c[3]]);
    }
    Some(c)
}

/// (Test switch `SOTC_GRASS_ORDER=1`) whether each frame says in which of its lists the grass's table was copied and the grass culled.
fn grass_order() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_GRASS_ORDER").is_ok_and(|v| v == "1"))
}
