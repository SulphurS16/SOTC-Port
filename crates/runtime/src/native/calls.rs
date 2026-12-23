//! Sony's graphics library as this game calls it, answered by `gnm`: every function that would write commands for the
//! console's card (docs/native/GNM.md). What only computes words (formats, descriptions, sizes) stays the game's own code.
//!
//! The game's graphics context carries ours: its pointer lies in the scratch table of the geometry stage, which no program of
//! this game uses.

use super::patch::{own, rd, wr};
use super::{core, frame};
use gnm::context::{COMPUTE, PIXEL, VERTEX};
use gnm::programs::Program;
use gnm::{Context, Slot};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};

/// Where our context's pointer lies in the game's.
const PLACE: u64 = 0x4B78;
/// The binding half of a graphics context.
const BINDING: u64 = 0x2E8;

static POOL: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Our context of one of the game's; None for one that was submitted already.
#[inline]
pub fn cx(ctx: u64) -> Option<&'static mut Context> {
    // SAFETY: the game's contexts are 0xCBB8 bytes, cleared when made; ours is used by the one job that records the list.
    unsafe { (rd::<u64>(ctx + PLACE) as *mut Context).as_mut() }
}
#[inline]
fn binding(lcue: u64) -> Option<&'static mut Context> {
    cx(lcue - BINDING)
}
/// The context of the engine's render context (its first word is the library's).
#[inline]
pub fn of(rc: u64) -> Option<&'static mut Context> {
    // SAFETY: the engine's context, as its functions are given it.
    cx(unsafe { rd(rc) })
}

/// Takes our context out of the game's.
pub fn take(ctx: u64) -> Option<&'static mut Context> {
    let c = cx(ctx);
    // SAFETY: as in `cx`.
    unsafe { wr(ctx + PLACE, 0u64) };
    c
}
pub fn give_back(c: &'static mut Context) {
    POOL.lock().push(c as *mut Context as usize);
}

/// The program of one of Sony's shader objects: the loader put it where the code's address was (`textures::programs`).
pub fn program(shader: u64) -> Option<&'static Program> {
    if shader == 0 {
        return None;
    }
    // SAFETY: a shader object of the game's; programs are never freed.
    unsafe { (rd::<u64>(shader + 8) as *const Program).as_ref() }
}

own! {
    init(also): 0x862690, fn(u64, u64, u32, u64, u32, u64, u32), init;
    submit: 0x8636e0, fn(u64, u64) -> i32, submit;
    submit_and_flip: 0x863aa0, fn(u64, i32, i32, i32, i64) -> i32, submit_and_flip;
    default_state: 0x869290, fn(u64), nothing;
    safe_for_rendering: 0x86f700, fn(u64), nothing;
    submits_allowed: 0x882cf0, fn() -> u32, yes;

    compute_program: 0x8616f0, fn(u64, u64, u64), compute_program;
    vertex_program: 0x861520, fn(u64, u64, u32, u64, u64), vertex_program;
    pixel_program: 0x861600, fn(u64, u64, u64), pixel_program;
    constants: 0x8619a0, fn(u64, u32, u32, u32, u64), constants;
    buffers: 0x861ce0, fn(u64, u32, u32, u32, u64), buffers;
    rw_buffers: 0x861e60, fn(u64, u32, u32, u32, u64), rw_buffers;
    textures: 0x861fe0, fn(u64, u32, u32, u32, u64), textures;
    rw_textures: 0x862160, fn(u64, u32, u32, u32, u64), rw_textures;
    samplers: 0x8622e0, fn(u64, u32, u32, u32, u64), samplers;
    counters: 0x8618e0, fn(u64), nothing;
    resources: 0x862490, fn(u64, u32, u64), resources;
    offsets: 0x862510, fn(u64, u32, u32), offsets;
    before_draw: 0x85fc10, fn(u64), nothing;
    before_dispatch: 0x85f220, fn(u64), nothing;

    color_target: 0x85cbc0, fn(u64, u32, u64), color_target;
    depth_target: 0x86a290, fn(u64, u64), depth_target;
    viewport: 0x85de40, fn(f32, f32, u64, i32, i32, i32, i32), viewport;
    scissor: 0x86d890, fn(u64, u32, i32, i32, i32, i32, u32), scissor;
    scan_mode: 0x86e4f0, fn(u64, u32, u32), scan_mode;
    target_mask: 0x869990, fn(u64, u32), target_mask;
    blend: 0x869a50, fn(u64, u32, u32), blend;
    color_mode: 0x869ce0, fn(u64, u32, u32), color_mode;
    depth_control: 0x869d60, fn(u64, u32), depth_control;
    stencil_ops: 0x869dc0, fn(u64, u32), stencil_ops;
    stencil_ref: 0x869bb0, fn(u64, u32, u32), stencil_ref;
    depth_clear_value: 0x869f50, fn(u64), nothing;
    pixel_inputs: 0x86bc00, fn(u64), nothing;
    db_control: 0x86dd20, fn(u64), nothing;
    db_override: 0x86be10, fn(u64), nothing;
    raster: 0x86e1a0, fn(u64, u32), raster;
    clip_control: 0x86ded0, fn(u64), nothing;
    bias_front: 0x86e410, fn(f32, f32, u64), bias;
    bias_back: 0x86e480, fn(u64), nothing;
    bias_format: 0x86e3a0, fn(u64), nothing;
    active_stages: 0x86d160, fn(u64), nothing;
    no_geometry: 0x86c5f0, fn(u64), nothing;
    border_colors: 0x86c840, fn(u64), nothing;
    end_predication: 0x86e800, fn(u64), nothing;
    primitive: 0x86a900, fn(u64, u32), primitive;

    index_size: 0x86bed0, fn(u64, u32, u32), index_size;
    index_buffer: 0x86bf50, fn(u64, u64), index_buffer;
    index_count: 0x86bfb0, fn(u64), nothing;
    instances: 0x86c000, fn(u64, u32), instances;
    draw_indexed: 0x86b040, fn(u64, u32, u32, u32), draw_indexed;
    draw: 0x86ac10, fn(u64, u32, u32), draw;
    arguments: 0x86ad40, fn(u64, u32, u64), arguments;
    draw_indexed_indirect: 0x86b3d0, fn(u64, u32), draw_indexed_indirect;
    draw_indirect: 0x86b150, fn(u64, u32), draw_indirect;
    dispatch: 0x86b9e0, fn(u64, u32, u32, u32, u32), dispatch;
    dispatch_indirect: 0x86bac0, fn(u64, u32, u32), dispatch_indirect;

    write_at_end: 0x86eb60, fn(u64, u32, u32, u64, u32, u64), write_at_end;
    write_after_shader: 0x86f5e0, fn(u64, u32, u64, u32), write_after_shader;
    wait_label: 0x86edc0, fn(u64, u64, u32, u32, u32), wait_label;
    wait_label_stall: 0x86eec0, fn(u64, u64, u32, u32), wait_label_stall;
    stall: 0x86ee70, fn(u64), stall;
    flush: 0x86f1d0, fn(u64), wait;
    wait_writes: 0x86cf40, fn(u64), wait;
    event: 0x86ced0, fn(u64), nothing;
    dma: 0x86a700, fn(u64), nothing;
    mip_demand: 0x86a880, fn(u64, u64, u32), mip_demand;
    marker: 0x86e670, fn(u64), nothing;
    push_marker: 0x86f2a0, fn(u64, u64), push_marker;
    pop_marker: 0x86f3a0, fn(u64), pop_marker;

    // The engine's own helpers that only order work: one wait each, no label.
    after_pixels_flush: 0x92640, fn(u64), wait_rc;
    after_pixels: 0x926c0, fn(u64), wait_rc;
    after_all: 0x92720, fn(u64), wait_rc;
    after_compute: 0x927d0, fn(u64), wait_rc;
    labels(also): 0x92500, fn(u64, u32, u64) -> u64, labels;
    compute_list: 0x90670, fn(u64, u64) -> u64, compute_list;
}

extern "sysv64" fn nothing(_: u64) {}
extern "sysv64" fn yes() -> u32 {
    1
}

// --- Contexts ---------------------------------------------------------------------------------------------------------

extern "sysv64" fn init(ctx: u64, commands: u64, bytes: u32, tables: u64, table_bytes: u32, global: u64, entries: u32) {
    if let Some(f) = own::init() {
        f(ctx, commands, bytes, tables, table_bytes, global, entries);
    }
    let c = match POOL.lock().pop() {
        // SAFETY: from `give_back`.
        Some(p) => unsafe { &mut *(p as *mut Context) },
        None => Box::leak(Box::new(Context::new(core()))),
    };
    c.reset((tables, tables + table_bytes as u64));
    // SAFETY: as in `cx`.
    unsafe { wr(ctx + PLACE, c as *mut Context as u64) };
}

/// A job the console runs on one of its compute queues asks for a list of such a queue (`RunFunctionAsRenderJob` 0xc12a0, with what
/// the job is told). It gets none, as with `enableAsyncCompute` 0, and goes on in its caller's list, whose rest is the job's alone:
/// the caller is given a new one. The frame builder may still take it to the card's own queue beside the first (`gnm::tape`).
///
/// What such a job knows of the view: on the console it reads the block where the processor wrote it, in the frame's own memory (+0xE0 of what it is
/// told), not the one place the card copies each view's to before that view is drawn (+0x98): its queue doesn't go with the drawing. It is given that
/// one here too.
extern "sysv64" fn compute_list(_backend: u64, params: u64) -> u64 {
    // SAFETY: what a render job is told begins with the engine's context.
    unsafe {
        let own: u64 = rd(params + 0xE0);
        if own != 0 && OWN_VIEW.load(Relaxed) {
            wr(params + 0x98, own);
        }
        if let Some(c) = of(rd(params)) {
            c.beside();
        }
    }
    0
}
/// (`native viewblock shared|own`, to compare.)
pub static OWN_VIEW: AtomicBool = AtomicBool::new(true);

extern "sysv64" fn submit(ctx: u64, _frame: u64) -> i32 {
    frame::submit(ctx);
    0
}
extern "sysv64" fn submit_and_flip(ctx: u64, _handle: i32, buffer: i32, _mode: i32, arg: i64) -> i32 {
    frame::flip(ctx, buffer, arg);
    0
}

// --- Binding ------------------------------------------------------------------------------------------------------------

extern "sysv64" fn compute_program(lcue: u64, shader: u64, slots: u64) {
    if let Some(c) = binding(lcue) {
        c.program(COMPUTE, program(shader), slots);
    }
}
extern "sysv64" fn vertex_program(lcue: u64, shader: u64, _modifier: u32, _fetch: u64, slots: u64) {
    // (The engine looks the bound one up there before indirect draws.)
    // SAFETY: the binding half of a context.
    unsafe { wr(lcue + 0xC0B0, shader) };
    if let Some(c) = binding(lcue) {
        c.program(VERTEX, program(shader), slots);
    }
}
extern "sysv64" fn pixel_program(lcue: u64, shader: u64, slots: u64) {
    if let Some(c) = binding(lcue) {
        c.program(PIXEL, program(shader), slots);
    }
}

fn bind(lcue: u64, stage: u32, kind: Slot, first: u32, count: u32, from: u64, words: usize) {
    if let (Some(c), true) = (binding(lcue), stage <= 2) {
        // SAFETY: the game's descriptions, as many as it says.
        unsafe { c.slots(stage as usize, kind, first, count, from, words) };
    }
}
extern "sysv64" fn constants(lcue: u64, stage: u32, first: u32, count: u32, from: u64) {
    bind(lcue, stage, Slot::Constants, first, count, from, 4);
}
extern "sysv64" fn buffers(lcue: u64, stage: u32, first: u32, count: u32, from: u64) {
    bind(lcue, stage, Slot::Read, first, count, from, 4);
}
extern "sysv64" fn rw_buffers(lcue: u64, stage: u32, first: u32, count: u32, from: u64) {
    bind(lcue, stage, Slot::Write, first, count, from, 4);
}
extern "sysv64" fn textures(lcue: u64, stage: u32, first: u32, count: u32, from: u64) {
    bind(lcue, stage, Slot::Read, first, count, from, 8);
}
extern "sysv64" fn rw_textures(lcue: u64, stage: u32, first: u32, count: u32, from: u64) {
    bind(lcue, stage, Slot::Write, first, count, from, 8);
}
extern "sysv64" fn samplers(lcue: u64, stage: u32, first: u32, count: u32, from: u64) {
    bind(lcue, stage, Slot::Sampler, first, count, from, 4);
}
extern "sysv64" fn resources(lcue: u64, stage: u32, words: u64) {
    if gnm::trail::on().is_some() {
        // SAFETY: the words the program's table names: a pointer.
        let p: u64 = unsafe { rd(words) };
        if !super::memory::shown(p) {
            crate::warn!("native: a table of resources at {p:#x}, which the card can't see");
        }
    }
    if let (Some(c), true) = (binding(lcue), stage <= 2) {
        // SAFETY: the words the program's table names.
        unsafe { c.table(stage as usize, words) };
    }
}
extern "sysv64" fn offsets(lcue: u64, _vertex: u32, instance: u32) {
    if let Some(c) = binding(lcue) {
        // SAFETY: the bound vertex program's object, stored by `vertex_program`.
        let register = unsafe {
            let s = rd::<u64>(lcue + 0xC0B0);
            if s == 0 { 0 } else { rd::<u8>(s + 0x27) >> 4 }
        };
        if register != 0 {
            c.user(VERTEX, register as usize, &[instance]);
        }
    }
}

// --- Targets and state ----------------------------------------------------------------------------------------------------

/// A colour target's description taken apart: its texture, level, layers and format.
pub fn target_of(rt: u64) -> Option<(std::sync::Arc<gnm::textures::Texture>, u32, u32, u32, gnm::gpu::Format)> {
    // SAFETY: the library's render target, 16 words; its unused seventh holds our texture's number (`textures::adopt`).
    let w: [u32; 16] = unsafe { rd(rt) };
    let t = core().textures.get(w[6])?;
    // (The kinds of numbers are counted otherwise than in textures: sRGB is 6.)
    let number = match w[4] >> 8 & 7 {
        6 => 9,
        n => n as u8,
    };
    let f = gnm::sharp::format((w[4] >> 2 & 31) as u8, number)?;
    let (first, last) = (w[3] & 0x7FF, w[3] >> 13 & 0x7FF);
    let (mip, layers) = (t.t.first_mip, t.image.desc.layers);
    let first = first.min(layers - 1);
    Some((t, mip, first, last.clamp(first, layers - 1) + 1 - first, f))
}
pub fn depth_of(rt: u64) -> Option<(std::sync::Arc<gnm::textures::Texture>, u32, u32, u32)> {
    // SAFETY: the library's depth target, 13 words; the place of its compression's address holds our texture's number.
    let w: [u32; 13] = unsafe { rd(rt) };
    let t = core().textures.get(w[9])?;
    let (first, last) = (w[8] & 0x7FF, w[8] >> 13 & 0x7FF);
    let (mip, layers) = (t.t.first_mip, t.image.desc.layers);
    let first = first.min(layers - 1);
    Some((t, mip, first, last.clamp(first, layers - 1) + 1 - first))
}

extern "sysv64" fn color_target(ctx: u64, slot: u32, rt: u64) {
    if let Some(c) = cx(ctx) {
        let t = if rt == 0 { None } else { target_of(rt) };
        c.color(slot as usize & 7, t);
    }
}
extern "sysv64" fn depth_target(ctx: u64, rt: u64) {
    if let Some(c) = cx(ctx) {
        c.depth(if rt == 0 { None } else { depth_of(rt) });
    }
}
extern "sysv64" fn viewport(scale: f32, offset: f32, ctx: u64, l: i32, t: i32, r: i32, b: i32) {
    if let Some(c) = cx(ctx) {
        c.viewport(l, t, r, b, scale, offset);
    }
}
extern "sysv64" fn scissor(ctx: u64, _viewport: u32, l: i32, t: i32, r: i32, b: i32, _offset: u32) {
    if let Some(c) = cx(ctx) {
        c.scissor(l, t, r, b);
    }
}
extern "sysv64" fn scan_mode(ctx: u64, _samples: u32, scissor: u32) {
    if let Some(c) = cx(ctx) {
        c.scissor_on(scissor != 0);
    }
}
extern "sysv64" fn target_mask(ctx: u64, m: u32) {
    if let Some(c) = cx(ctx) {
        c.target_mask(m);
    }
}
extern "sysv64" fn blend(ctx: u64, target: u32, w: u32) {
    if let Some(c) = cx(ctx) {
        c.blend(target as usize, w);
    }
}
extern "sysv64" fn color_mode(ctx: u64, mode: u32, _operation: u32) {
    if let Some(c) = cx(ctx) {
        c.colors_on(mode == 1);
    }
}
extern "sysv64" fn depth_control(ctx: u64, w: u32) {
    if let Some(c) = cx(ctx) {
        c.depth_control(w);
    }
}
extern "sysv64" fn stencil_ops(ctx: u64, w: u32) {
    if let Some(c) = cx(ctx) {
        c.stencil_ops(w);
    }
}
extern "sysv64" fn stencil_ref(ctx: u64, front: u32, back: u32) {
    if let Some(c) = cx(ctx) {
        c.stencil_ref(front, back);
    }
}
extern "sysv64" fn raster(ctx: u64, w: u32) {
    if let Some(c) = cx(ctx) {
        c.raster(w);
    }
}
extern "sysv64" fn bias(slope: f32, constant: f32, ctx: u64) {
    if let Some(c) = cx(ctx) {
        c.bias(slope, constant);
    }
}
extern "sysv64" fn primitive(ctx: u64, kind: u32) {
    if let Some(c) = cx(ctx) {
        c.primitive(kind);
    }
}

// --- Draws and dispatches ---------------------------------------------------------------------------------------------------

extern "sysv64" fn index_size(ctx: u64, size: u32, _policy: u32) {
    if let Some(c) = cx(ctx) {
        c.index_size(size == 1);
    }
}
extern "sysv64" fn index_buffer(ctx: u64, address: u64) {
    if let Some(c) = cx(ctx) {
        c.index_buffer(address);
    }
}
extern "sysv64" fn instances(ctx: u64, n: u32) {
    if let Some(c) = cx(ctx) {
        c.instances(n);
    }
}
extern "sysv64" fn draw_indexed(ctx: u64, first: u32, count: u32, _modifier: u32) {
    if let Some(c) = cx(ctx) {
        c.draw_indexed(first, count);
    }
}
extern "sysv64" fn draw(ctx: u64, count: u32, _modifier: u32) {
    if let Some(c) = cx(ctx) {
        c.draw(count);
    }
}
extern "sysv64" fn arguments(ctx: u64, _compute: u32, address: u64) {
    if let Some(c) = cx(ctx) {
        c.arguments(super::buffers::twin(address & !7));
    }
}
extern "sysv64" fn draw_indexed_indirect(ctx: u64, offset: u32) {
    if let Some(c) = cx(ctx) {
        c.draw_indirect(offset, true);
    }
}
extern "sysv64" fn draw_indirect(ctx: u64, offset: u32) {
    if let Some(c) = cx(ctx) {
        c.draw_indirect(offset, false);
    }
}
extern "sysv64" fn dispatch(ctx: u64, x: u32, y: u32, z: u32, _mode: u32) {
    if let Some(c) = cx(ctx) {
        c.dispatch(x, y, z);
    }
}
extern "sysv64" fn dispatch_indirect(ctx: u64, offset: u32, _mode: u32) {
    if let Some(c) = cx(ctx) {
        c.dispatch_arguments(offset);
    }
}

// --- Order --------------------------------------------------------------------------------------------------------------------

extern "sysv64" fn wait(ctx: u64) {
    if let Some(c) = cx(ctx) {
        c.barrier();
    }
}
/// A wait for a label: the card's work that follows waits for what wrote it.
extern "sysv64" fn wait_label(ctx: u64, address: u64, _mask: u32, function: u32, value: u32) {
    if let Some(c) = cx(ctx) {
        c.wait_for(address, function, value);
    }
}
extern "sysv64" fn wait_label_stall(ctx: u64, address: u64, _mask: u32, value: u32) {
    if let Some(c) = cx(ctx) {
        c.wait_for(address, 5, value);
    }
}
/// `stallCommandBufferParser` (PFP_SYNC_ME): the part of the console's command processor that reads arguments ahead catches up with
/// the part that draws and dispatches, which may be waiting for a label. No running program is waited for: that label's wait does it,
/// ours too. Taken for a full wait until 2026-12-23, it put the fur's 16 indirect dispatches of each step, which the game has the
/// card do at once, one behind the other on levels of their own (some 30 a frame), and began passes again. (`native stall wait`: so.)
extern "sysv64" fn stall(ctx: u64) {
    if STALLS.load(Relaxed) {
        wait(ctx);
    }
}
pub static STALLS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
extern "sysv64" fn wait_rc(rc: u64) {
    if let Some(c) = of(rc) {
        c.barrier();
    }
}

/// The frame's 39 labels (docs/native/WAITS.md, 4.2).
static LABELS: AtomicU64 = AtomicU64::new(0);

/// What one of the frame's labels means for the card's queue beside the first, by its place among them. `Opens`: what jobs of the
/// console's compute queues wait for: the frame's data copied, all shadows, the depths done, their mips and what the fog reads,
/// its particles. `Stays`: set by jobs whose results the drawing needs at once (skinning, what the materials say, the foliage's
/// displacers), by one that ran five times slower beside the G-buffer (the sun's shadows, 2026-12-23), and by small ones not worth
/// parting the frame for (the particles' light, the post effects' preparation, the water's step). So beside the drawing go the
/// fur, the particles, the foliage's culling, the probes, the lights' clusters, the fur's occlusion and the fog. (Bit 63: also
/// jobs that set labels of their own stay.)
pub static OPENS: AtomicU64 = AtomicU64::new(1 | 1 << (0x80 / 8) | 1 << (0xd0 / 8) | 1 << (0xa0 / 8) | 1 << (0x98 / 8) | 1 << (0x88 / 8));
pub static STAYS: AtomicU64 = AtomicU64::new(0x34_AA00_0086);
fn named(address: u64) -> gnm::tape::Named {
    let k = address.wrapping_sub(LABELS.load(Acquire));
    let is = |m: &AtomicU64| k < 39 * 8 && m.load(Relaxed) >> (k / 8) & 1 != 0;
    if is(&STAYS) || k >= 39 * 8 && STAYS.load(Relaxed) >> 63 != 0 {
        gnm::tape::Named::Stays
    } else if is(&OPENS) {
        gnm::tape::Named::Opens
    } else {
        gnm::tape::Named::Sets
    }
}

extern "sysv64" fn labels(rc: u64, n: u32, first: u64) -> u64 {
    let a = own::labels().map_or(0, |f| f(rc, n, first));
    if n == 39 {
        LABELS.store(a, Release);
    }
    a
}

/// The latest labels the card was told to write (address, value), for the report of a run that stands still.
static WRITTEN: Mutex<std::collections::VecDeque<(u64, u64)>> = Mutex::new(std::collections::VecDeque::new());
pub fn report() {
    let frame = LABELS.load(Acquire);
    if frame != 0 {
        // SAFETY: the frame's labels.
        crate::info!("native: the frame's labels: {:?}", unsafe { rd::<[u64; 32]>(frame) });
    }
    super::statics::report();
    for (a, v) in WRITTEN.lock().iter() {
        // SAFETY: the game's memory for labels, read as its own code does.
        let now: u64 = unsafe { rd(*a) };
        crate::info!("native: label {a:#x}{} was to become {v:#x}, is {now:#x}", if (frame..frame + 312).contains(a) { format!(" (+{:#x} of the frame's)", a - frame) } else { String::new() });
    }
}

/// Whether the game's processor code looks at a label, so that the card must write it: any that doesn't lie among a list's own
/// commands. (Three of the frame's say that the culling's results lie ready; those go to the card alone now.)
fn watched(ctx: u64, address: u64) -> bool {
    let frame = LABELS.load(Acquire);
    if (frame..frame + 39 * 8).contains(&address) {
        return false;
    }
    // SAFETY: the context's command buffer: where its memory begins and ends.
    let (begin, end) = unsafe { (rd::<u64>(ctx), rd::<u64>(ctx + 0x138)) };
    !(begin..end.max(begin)).contains(&address)
}

extern "sysv64" fn write_at_end(ctx: u64, _event: u32, _to: u32, address: u64, source: u32, value: u64) {
    if address == 0 {
        return;
    }
    let Some(c) = cx(ctx) else { return };
    c.sets(address, named(address));
    if matches!(address.wrapping_sub(LABELS.load(Acquire)), 0x40 | 0x68) {
        return; // (Theirs to write, once its draws are planned.)
    }
    // SAFETY: the label the game names. What nobody waits for on the processor counts as written at once: with one queue
    // the order of the lists is all its readers need.
    unsafe {
        match source {
            1 | 2 if watched(ctx, address) => {
                if !c.write(address, &[value as u32, (value >> 32) as u32][..source as usize]) {
                    crate::error!("native: label {address:#x} lies where the card can't write");
                    wr(address, value as u32);
                }
                let mut w = WRITTEN.lock();
                w.push_back((address, value));
                if w.len() > 40 {
                    w.pop_front();
                }
            }
            1 => wr(address, value as u32),
            2 => wr(address, value),
            // (The card's clock: none, which the engine takes for "no time".)
            _ => wr(address, 0u64),
        }
    }
}
extern "sysv64" fn write_after_shader(ctx: u64, _event: u32, address: u64, value: u32) {
    write_at_end(ctx, 0, 0, address, 1, value as u64);
}

/// Which mips the textures were read with: not counted yet, so every one is wanted whole.
extern "sysv64" fn mip_demand(_ctx: u64, to: u64, bytes: u32) {
    if to == 0 {
        return;
    }
    // SAFETY: the game's memory for it: 0x40 bytes, then two halves of 256 entries.
    unsafe {
        for i in 0..(bytes.saturating_sub(0x40) / 8) as u64 {
            wr(to + 0x40 + i * 8, 0x1000u64 << 32);
        }
    }
}

extern "sysv64" fn push_marker(ctx: u64, text: u64) {
    if let (Some(c), true) = (cx(ctx), text != 0) {
        if core().g.validating() || gnm::trail::on().is_some() || gnm::trail::tracing() || gnm::trail::timing() {
            // SAFETY: a C string of the game's.
            let s = unsafe { std::ffi::CStr::from_ptr(text as *const _) }.to_string_lossy();
            c.label(&s);
        }
    }
}
extern "sysv64" fn pop_marker(ctx: u64) {
    if let Some(c) = cx(ctx) {
        c.label_end();
    }
}
