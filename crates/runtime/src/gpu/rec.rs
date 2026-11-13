//! Deferred command recording (`tune recorder`): the CP threads, under the
//! renderer lock, queue the driver work of their batches - command-buffer
//! recording, ending, resets, sparse binds and submits - and one recorder
//! thread makes those calls in queue order while the CPs go on with the next
//! commands. The driver calls were ~15% of the graphics CP's time (profile
//! 2026-10-14), all of it under the renderer lock the compute CPs wait for.
//!
//! `REC` has the `ash::Device` methods the renderer records with, with the
//! same signatures: a call site only changes its receiver. Each batch is
//! recorded either deferred or directly (`set_mode` at its start); work that
//! relies on submission order outside the queue (presents) waits for it
//! first (`drain`), and lazy write-back read-backs learn of submits from the
//! recorder (`lazywb::submitted`). Objects recorded into a batch must stay
//! alive until it completes, as before; nothing waits on a batch before its
//! submit was queued (fences may be waited on before the recorder submits).
//!
//! Operations are queued only by renderer methods, under the renderer lock
//! (`LOCAL` relies on it): they collect in `LOCAL` and are published to the
//! recorder in groups (`tune rec_batch`) and with every submit.

use ash::vk;
use parking_lot::{Condvar, Mutex};
use smallvec::SmallVec;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use super::vk::ctx;

type Thunk = Box<dyn FnOnce(&ash::Device) + Send>;

/// Buffers of imported guest memory with their sizes (zero-copy,
/// `render::zc_binding`): the commands and descriptors recorded on them are
/// checked against their ends -- one past an import's end faults the GPU
/// (STATUS gap 9) -- and the first such logged with the render.rs line.
static ZC_BUFS: Mutex<Option<std::collections::HashMap<vk::Buffer, u64>>> = Mutex::new(None);
static ZC_CHECK: AtomicBool = AtomicBool::new(false);

/// Buffer `buf` of `size` bytes is imported guest memory (or no longer is:
/// `size` 0).
pub fn zc_register(buf: vk::Buffer, size: u64) {
    let mut g = ZC_BUFS.lock();
    let m = g.get_or_insert_with(Default::default);
    if size == 0 {
        m.remove(&buf);
    } else {
        m.insert(buf, size);
    }
    ZC_CHECK.store(!m.is_empty(), Ordering::Release);
}

fn zc_checking() -> bool {
    ZC_CHECK.load(Ordering::Relaxed)
}

#[track_caller]
fn zc_check(buf: vk::Buffer, off: u64, size: u64, what: &str) {
    if !zc_checking() {
        return;
    }
    let n = ZC_BUFS.lock().as_ref().and_then(|m| m.get(&buf).copied());
    if let Some(n) = n {
        if off.checked_add(size).is_none_or(|e| e > n) {
            static LOGGED: AtomicU32 = AtomicU32::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
                crate::error!("zero-copy: {what} past an imported buffer's end: {off:#x}+{size:#x} of {n:#x} ({})", std::panic::Location::caller());
            }
        }
    }
}

/// One descriptor of a pushed set (`cmd_push_descriptor_set`).
#[derive(Clone, Copy)]
pub enum DescInfo {
    Buf(vk::DescriptorBufferInfo),
    Img(vk::DescriptorImageInfo),
}

/// A pushed set's descriptors: (binding, type, descriptor).
pub type PushWrites = SmallVec<[(u32, vk::DescriptorType, DescInfo); 36]>;
type PushEntry = (u32, vk::DescriptorType, DescInfo);

fn push_set_now(cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, layout: vk::PipelineLayout, set: u32, w: &[PushEntry]) {
    let writes: SmallVec<[vk::WriteDescriptorSet; 36]> = w
        .iter()
        .map(|(binding, ty, info)| {
            let wd = vk::WriteDescriptorSet::default().dst_binding(*binding).descriptor_type(*ty);
            match info {
                DescInfo::Buf(b) => wd.buffer_info(std::slice::from_ref(b)),
                DescInfo::Img(i) => wd.image_info(std::slice::from_ref(i)),
            }
        })
        .collect();
    unsafe { ctx().push_desc.cmd_push_descriptor_set(cb, bp, layout, set, &writes) };
}

/// One queued operation; the frequent ones without a heap allocation.
enum Op {
    Barrier(vk::CommandBuffer, vk::PipelineStageFlags, vk::PipelineStageFlags, vk::MemoryBarrier<'static>),
    BindPipeline(vk::CommandBuffer, vk::PipelineBindPoint, vk::Pipeline),
    /// A pipeline still compiling (`pcompile`): bound once it is made.
    BindPipelineSlot(vk::CommandBuffer, vk::PipelineBindPoint, std::sync::Arc<super::pcompile::PipeSlot>),
    BindSet(vk::CommandBuffer, vk::PipelineBindPoint, vk::PipelineLayout, u32, vk::DescriptorSet),
    /// Descriptors [start, start+len) of the published operations' push data.
    PushSet(vk::CommandBuffer, vk::PipelineBindPoint, vk::PipelineLayout, u32, u32, u32),
    PushConstants(vk::CommandBuffer, vk::PipelineLayout, vk::ShaderStageFlags, u32, SmallVec<[u8; 32]>),
    Dispatch(vk::CommandBuffer, u32, u32, u32),
    Draw(vk::CommandBuffer, u32, u32, u32, u32),
    DrawIndexed(vk::CommandBuffer, u32, u32, u32, i32, u32),
    /// Draws at an offset of a buffer (`Rec::tail_multi`): count, stride.
    DrawIndexedIndirect(vk::CommandBuffer, vk::Buffer, u64, u32, u32),
    BindIndexBuffer(vk::CommandBuffer, vk::Buffer, u64, vk::IndexType),
    CopyBuffer(vk::CommandBuffer, vk::Buffer, vk::Buffer, SmallVec<[vk::BufferCopy; 2]>),
    FillBuffer(vk::CommandBuffer, vk::Buffer, u64, u64, u32),
    Timestamp(vk::CommandBuffer, vk::PipelineStageFlags, vk::QueryPool, u32),
    EndRendering(vk::CommandBuffer),
    Viewport(vk::CommandBuffer, vk::Viewport),
    Scissor(vk::CommandBuffer, vk::Rect2D),
    Dyn(vk::CommandBuffer, DynOp),
    Begin(vk::CommandBuffer),
    End(vk::CommandBuffer),
    Reset(vk::CommandBuffer),
    /// Sparse binds and their semaphore, with the ring copies the batch they
    /// belong to waits for (`Rec::bind_sparse`).
    BindSparse(Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)>, vk::Semaphore, u64),
    /// Sparse-resident images' binds (`Rec::bind_image_sparse`, `tune
    /// tex_sparse`): every submission after them waits for them.
    BindImages(Vec<super::vk::ImageBind>),
    Submit { cmds: SmallVec<[vk::CommandBuffer; 2]>, waits: SmallVec<[(vk::Semaphore, vk::PipelineStageFlags); 1]>, fence: vk::Fence, lazy: Option<u64>, seq: u64, copies: u64 },
    /// A recording worker's batch held for the next submission on the main
    /// queue (`Rec::defer`, `tune par_merge`).
    Defer(Held),
    Fn(Thunk),
}

/// A batch the recorder holds to go with the next submission on the main
/// queue (`tune par_merge`): its command buffers and waits, its own fence
/// (used only when it goes without one), its lazy write-back skip, number,
/// ring copies, and when it was held.
pub struct Held {
    cmds: SmallVec<[vk::CommandBuffer; 2]>,
    waits: SmallVec<[(vk::Semaphore, vk::PipelineStageFlags); 1]>,
    fence: vk::Fence,
    lazy: Option<u64>,
    seq: u64,
    copies: u64,
    at: std::time::Instant,
}

/// Batches held now (the recorder's `held`), for `drain` and the CPs.
static HELD_N: AtomicU64 = AtomicU64::new(0);
/// A batch was deferred (`Rec::defer`) since the last submission was queued
/// (both under the submission counter's lock): the next submission takes it.
static DEFER_PENDING: AtomicBool = AtomicBool::new(false);

/// Whether a deferred batch waits for a submission to take it
/// (`render::carry_held`).
pub fn defer_pending() -> bool {
    DEFER_PENDING.load(Ordering::Acquire)
}
/// A thread waits in `drain`: held batches go at once.
static FLUSH_HELD: AtomicBool = AtomicBool::new(false);
/// Which fence a held batch's completion waits for once it was submitted:
/// the submission that took it (`MERGED[seq % MERGED_N]`: sequence number,
/// raw fence handle). (Batches in flight are bounded by the renderers' slots
/// and ring segments, tens of batches: an entry is long read when a batch
/// `MERGED_N` numbers later takes it over.)
const MERGED_N: u64 = 4096;
static MERGED: [(AtomicU64, AtomicU64); MERGED_N as usize] = [const { (AtomicU64::new(0), AtomicU64::new(0)) }; MERGED_N as usize];
/// Merged submissions (SOTC_PERF): submissions that took held batches,
/// batches they took, held batches that went on their own (before a sparse
/// bind, for a drain, or idle past `tune par_merge_us`), and the held time
/// (ns) in all.
pub static MERGE_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The fence batch `seq` completes with when it went in another batch's
/// submission (`tune par_merge`), once it was submitted (`wait_submitted`).
pub fn merged_fence(seq: u64) -> Option<vk::Fence> {
    let (s, f) = &MERGED[(seq % MERGED_N) as usize];
    if s.load(Ordering::Acquire) != seq {
        return None;
    }
    let raw = f.load(Ordering::Acquire);
    // (Still this batch's entry once the handle is read.)
    (s.load(Ordering::Acquire) == seq).then(|| vk::Handle::from_raw(raw))
}

fn note_merged(seq: u64, fence: vk::Fence) {
    let (s, f) = &MERGED[(seq % MERGED_N) as usize];
    // (The number cleared first: a reader never pairs this fence with the
    // entry's previous batch.)
    s.store(0, Ordering::Release);
    f.store(vk::Handle::as_raw(fence), Ordering::Release);
    s.store(seq, Ordering::Release);
}

/// When the recorder submitted batch `seq` (`SUBMITS`).
fn note_submit_time(seq: u64) {
    let ns = EPOCH.get().map_or(0, |t| t.elapsed().as_nanos() as u64);
    let (s, t) = &SUBMITS[(seq % 64) as usize];
    t.store(ns, Ordering::Relaxed);
    s.store(seq, Ordering::Release);
}

/// Image binds the recorder took (`Op::BindImages`, `tune tex_sparse`), handed
/// to the queue in one call before its next submission or buffer bind and at
/// the end of the operations it took: one vkQueueBindSparse a texture took
/// ~0.3 ms in play, up to 87 ms of the recorder's second in a load (run
/// 20261113-083505).
static PENDING_IMG: Mutex<Vec<super::vk::ImageBind>> = Mutex::new(Vec::new());

fn flush_image_binds() {
    let binds = std::mem::take(&mut *PENDING_IMG.lock());
    if binds.is_empty() {
        return;
    }
    let t0 = std::time::Instant::now();
    let prev = PHASE.swap(5, Ordering::Relaxed);
    if let Err(e) = ctx().bind_image_sparse(&binds) {
        crate::error!("render: {e}");
    }
    PHASE.store(prev, Ordering::Relaxed);
    IMAGE_BINDS[0].fetch_add(1, Ordering::Relaxed);
    IMAGE_BINDS[1].fetch_add(binds.len() as u64, Ordering::Relaxed);
    IMAGE_BINDS[2].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// The held batches, submitted in one call with the last one's own fence (no
/// submission came to take them: a sparse bind follows, a drain waits, or
/// none came in time).
fn flush_held(held: &mut Vec<Held>, _why: usize) {
    if held.is_empty() {
        return;
    }
    flush_image_binds();
    let copies = held.iter().map(|h| h.copies).max().unwrap_or(0);
    super::copier::wait(copies);
    let fence = held.last().unwrap().fence;
    let batches: Vec<(&[(vk::Semaphore, vk::PipelineStageFlags)], &[vk::CommandBuffer])> = held.iter().map(|h| (&h.waits[..], &h.cmds[..])).collect();
    if let Err(e) = ctx().submit_batches(&batches, fence) {
        crate::error!("render submit (held batches): {e}");
        if e.contains("lost") {
            super::vk::report_device_lost();
        }
    }
    let last = held.last().unwrap().seq;
    for h in held.iter() {
        note_merged(h.seq, fence);
        note_submit_time(h.seq);
        MERGE_STATS[3].fetch_add(h.at.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    MERGE_STATS[2].fetch_add(held.len() as u64, Ordering::Relaxed);
    note_submitted(last);
    for h in held.drain(..) {
        if let Some(t) = h.lazy {
            super::lazywb::submitted(t, h.seq);
        }
    }
    HELD_N.store(0, Ordering::Release);
}

/// What `Rec::tail_draw` found.
pub enum TailDraw {
    One { indices: u32, instances: u32, first_index: u32, vertex_offset: i32, first_instance: u32 },
    Many(u32),
}

/// Dynamic-state settings (one per setter).
#[derive(Clone, Copy)]
enum DynOp {
    CullMode(vk::CullModeFlags),
    FrontFace(vk::FrontFace),
    Topology(vk::PrimitiveTopology),
    RestartEnable(bool),
    RasterizerDiscard(bool),
    LineWidth(f32),
    DepthTest(bool),
    DepthWrite(bool),
    DepthCompare(vk::CompareOp),
    DepthBoundsTest(bool),
    DepthBounds(f32, f32),
    DepthBiasEnable(bool),
    DepthBias(f32, f32, f32),
    StencilTest(bool),
    StencilOp(vk::StencilFaceFlags, vk::StencilOp, vk::StencilOp, vk::StencilOp, vk::CompareOp),
    StencilRef(vk::StencilFaceFlags, u32),
    StencilCompareMask(vk::StencilFaceFlags, u32),
    StencilWriteMask(vk::StencilFaceFlags, u32),
    BlendConstants([f32; 4]),
}

/// Operations and the descriptors their `PushSet`s push (no allocation per
/// push: published together).
struct Queue {
    ops: Vec<Op>,
    data: Vec<PushEntry>,
}

/// Operations queued but not yet published to the recorder, per renderer
/// instance. Only renderer methods queue operations, with that renderer's
/// lock held: that lock serializes all access to its queue.
struct Local(std::cell::UnsafeCell<Queue>);

// SAFETY: accessed only under the lock of the renderer it belongs to (see
// `local`).
unsafe impl Sync for Local {}

static LOCAL: [Local; super::render::MAX_INST] = [const { Local(std::cell::UnsafeCell::new(Queue { ops: Vec::new(), data: Vec::new() })) }; super::render::MAX_INST];

thread_local! {
    /// The renderer instance whose lock this thread holds (`set_inst`).
    static INST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// This thread records for renderer instance `inst` (while it holds that
/// renderer's lock); returns the instance it recorded for before.
pub fn set_inst(inst: usize) -> usize {
    INST.with(|c| c.replace(inst))
}

/// The unpublished operations of the renderer this thread records for.
fn local() -> &'static mut Queue {
    // SAFETY: only renderer methods queue operations, under the lock of the
    // renderer `INST` names, which serializes every access to its queue.
    unsafe { &mut *LOCAL[INST.with(|c| c.get())].0.get() }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue { ops: Vec::new(), data: Vec::new() });
/// What the recorder thread is doing (diagnostics, `phase_report`): the low
/// byte 1 waiting for a batch's copies before its submit, 2 submitting, 3
/// waiting for copies before a sparse bind, 4 binding, 5 binding sparse
/// textures' memory (`flush_image_binds`), 0 otherwise; above it the batch's
/// sequence number (the copies' for binds).
static PHASE: AtomicU64 = AtomicU64::new(0);

/// The recorder thread's raw phase and the newest batch submitted (cheap,
/// for `Renderer::rotate_ctx`'s slow slot waits: `phase_text` formats it).
pub fn phase_now() -> (u64, u64) {
    (PHASE.load(Ordering::Relaxed), SUBMITTED_SEQ.load(Ordering::SeqCst))
}

/// `phase_report` for a phase taken earlier (`phase_now`).
pub fn phase_text(p: u64) -> String {
    let what = match p & 0xFF {
        1 => "waiting for the copies of batch",
        2 => "submitting batch",
        3 => "waiting before a sparse bind for copies up to",
        4 => "binding sparse memory for copies up to",
        5 => return "recorder binding sparse textures' memory".into(),
        _ => return "recorder elsewhere".into(),
    };
    format!("recorder {what} #{}", p >> 8)
}

/// The recorder thread's phase, for stall reports.
pub fn phase_report() -> String {
    let p = PHASE.load(Ordering::Relaxed);
    let what = match p & 0xFF {
        1 => "waiting for the copies of batch",
        2 => "submitting batch",
        3 => "waiting before a sparse bind for copies up to",
        4 => "binding sparse memory for copies up to",
        5 => return "recorder binding sparse textures' memory".into(),
        _ => return "recorder elsewhere".into(),
    };
    format!("recorder {what} #{}", p >> 8)
}
static CV: Condvar = Condvar::new();
static SLEEPING: AtomicBool = AtomicBool::new(false);
/// Operations queued and performed so far.
static PUSHED: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);
static DRAIN_LOCK: Mutex<()> = Mutex::new(());
static DRAIN_CV: Condvar = Condvar::new();
static DRAINERS: AtomicU32 = AtomicU32::new(0);
/// The current batch is recorded through the queue.
static DEFERRED: AtomicBool = AtomicBool::new(false);
static STARTED: std::sync::Once = std::sync::Once::new();
/// When the recorder submitted batch `seq` (`SUBMITS[seq % 64]`: seq and
/// nanoseconds since `EPOCH`), for the GPU-busy accounting.
static SUBMITS: [(AtomicU64, AtomicU64); 64] = [const { (AtomicU64::new(0), AtomicU64::new(0)) }; 64];
static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
/// Operations performed, and how many arrived while the recorder slept
/// (SOTC_PERF).
pub static OPS: AtomicU64 = AtomicU64::new(0);
pub static WAKES: AtomicU64 = AtomicU64::new(0);
/// Recorder thread time in driver calls (ns).
pub static BUSY_NS: AtomicU64 = AtomicU64::new(0);
/// Sparse binds (SOTC_PERF): calls, blocks bound or unbound, ns in
/// vkQueueBindSparse, ns waiting for the batch's ring copies before it.
pub static BINDS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Image binds (SOTC_PERF, `tune tex_sparse`): calls, images, ns in
/// vkQueueBindSparse.
pub static IMAGE_BINDS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Queued operations at which a sleeping recorder is woken (submits and
/// `drain` always wake it).
const WAKE_AT: usize = 32;

pub fn deferred() -> bool {
    DEFERRED.load(Ordering::Relaxed)
}

/// At the start of a batch (renderer lock held, nothing recorded): records
/// it through the queue or directly. Going direct, queued work of earlier
/// batches is performed first.
pub fn set_mode(defer: bool) {
    if defer == deferred() {
        return;
    }
    if defer {
        STARTED.call_once(|| {
            EPOCH.get_or_init(std::time::Instant::now);
            crate::thread::spawn_host("GPU-record", 8 << 20, Box::new(run)).expect("recorder thread");
        });
    } else {
        // (The renderer's lock is held: a batch is starting.)
        publish(local(), true);
        drain();
    }
    DEFERRED.store(defer, Ordering::Relaxed);
}

/// Queues `op` (renderer lock held: see `Local`); `now` publishes the
/// operations collected so far at once and wakes the recorder (submits).
fn push(op: Op, now: bool) {
    let l = local();
    l.ops.push(op);
    if now || l.ops.len() >= crate::tune::get(crate::tune::REC_BATCH).max(1) as usize {
        publish(l, now);
    }
}

fn publish(l: &mut Queue, wake: bool) {
    if l.ops.is_empty() {
        return;
    }
    let n = l.ops.len() as u64;
    let queued = {
        let mut q = QUEUE.lock();
        // (Push data offsets: from the start of the queue's data.)
        let base = q.data.len() as u32;
        if base != 0 && !l.data.is_empty() {
            for op in l.ops.iter_mut() {
                if let Op::PushSet(_, _, _, _, start, _) = op {
                    *start += base;
                }
            }
        }
        q.ops.append(&mut l.ops);
        q.data.append(&mut l.data);
        PUSHED.fetch_add(n, Ordering::Release);
        q.ops.len()
    };
    if (wake || queued >= WAKE_AT) && SLEEPING.load(Ordering::SeqCst) {
        CV.notify_one();
    }
}

fn thunk(f: impl FnOnce(&ash::Device) + Send + 'static) {
    push(Op::Fn(Box::new(f)), false);
}

/// Waits until everything published so far has been performed (all
/// submits queued so far: they are published at once).
pub fn drain() {
    let target = PUSHED.load(Ordering::Acquire);
    if DONE.load(Ordering::Acquire) >= target {
        drain_held();
        return;
    }
    DRAINERS.fetch_add(1, Ordering::SeqCst);
    {
        // (Wake the recorder if it waits for more work.)
        let _q = QUEUE.lock();
        CV.notify_one();
    }
    let mut g = DRAIN_LOCK.lock();
    while DONE.load(Ordering::Acquire) < target {
        DRAIN_CV.wait_for(&mut g, std::time::Duration::from_millis(1));
    }
    drop(g);
    drain_held();
    DRAINERS.fetch_sub(1, Ordering::SeqCst);
}

/// Held batches (`tune par_merge`) submitted before a drain returns: what
/// waits for "everything queued so far" waits for them too.
fn drain_held() {
    if HELD_N.load(Ordering::Acquire) == 0 {
        return;
    }
    FLUSH_HELD.store(true, Ordering::SeqCst);
    {
        let _q = QUEUE.lock();
        CV.notify_one();
    }
    let mut g = DRAIN_LOCK.lock();
    while HELD_N.load(Ordering::Acquire) != 0 {
        DRAIN_CV.wait_for(&mut g, std::time::Duration::from_millis(1));
    }
    drop(g);
    FLUSH_HELD.store(false, Ordering::SeqCst);
}

/// The newest batch handed to the driver.
static SUBMITTED_SEQ: AtomicU64 = AtomicU64::new(0);
static SUBMIT_WAITERS: AtomicU32 = AtomicU32::new(0);
static SUBMIT_LOCK: Mutex<()> = Mutex::new(());
static SUBMIT_CV: Condvar = Condvar::new();

/// Batch `seq` is with the driver (or failed to get there).
fn note_submitted(seq: u64) {
    SUBMITTED_SEQ.fetch_max(seq, Ordering::SeqCst);
    if SUBMIT_WAITERS.load(Ordering::SeqCst) != 0 {
        let _g = SUBMIT_LOCK.lock();
        SUBMIT_CV.notify_all();
    }
}

/// Waits until the recorder has handed batch `seq` to the driver. A fence may
/// not be waited on while vkQueueSubmit takes it (its host access is to be
/// synchronized by the application: the validation layer's threading errors
/// of 2026-11-05, on nearly every batch, the completion thread being ahead
/// of the recorder), and a wait going into the driver before the submission
/// has nothing to wait for there: every wait on a batch's fence comes here
/// first.
pub fn wait_submitted(seq: u64) {
    if SUBMITTED_SEQ.load(Ordering::SeqCst) >= seq || crate::tune::get(crate::tune::WAIT_SUBMITTED) == 0 {
        return;
    }
    let spin = crate::tune::get(crate::tune::WAIT_SPIN_NS);
    if spin > 0 {
        let t0 = std::time::Instant::now();
        let spin = std::time::Duration::from_nanos(spin as u64);
        while t0.elapsed() < spin {
            for _ in 0..32 {
                std::hint::spin_loop();
            }
            if SUBMITTED_SEQ.load(Ordering::SeqCst) >= seq {
                return;
            }
        }
    }
    SUBMIT_WAITERS.fetch_add(1, Ordering::SeqCst);
    let mut g = SUBMIT_LOCK.lock();
    while SUBMITTED_SEQ.load(Ordering::SeqCst) < seq {
        SUBMIT_CV.wait_for(&mut g, std::time::Duration::from_millis(1));
    }
    drop(g);
    SUBMIT_WAITERS.fetch_sub(1, Ordering::SeqCst);
}

/// When the recorder submitted batch `seq`, if it did (and still knows).
pub fn submit_time(seq: u64) -> Option<std::time::Instant> {
    let (s, ns) = &SUBMITS[(seq % 64) as usize];
    if s.load(Ordering::Acquire) != seq {
        return None;
    }
    Some(*EPOCH.get()? + std::time::Duration::from_nanos(ns.load(Ordering::Relaxed)))
}

fn run() {
    crate::log::set_thread_name("GPU-record");
    crate::thread::raise_priority();
    let mut spare: Vec<Op> = Vec::with_capacity(1024);
    let mut spare_data: Vec<PushEntry> = Vec::with_capacity(1024);
    // (A failed sparse bind never signals its semaphore: the submit waiting
    // for it must not.)
    let mut unsignaled: Option<vk::Semaphore> = None;
    // (Recording workers' batches held for the next submission, `tune
    // par_merge`.)
    let mut held: Vec<Held> = Vec::new();
    let mut placed = 0;
    loop {
        crate::thread::place_poller(&mut placed);
        let taken = {
            let mut q = QUEUE.lock();
            if q.ops.is_empty() {
                drop(q);
                // Briefly busy: CPs recording queue more within microseconds
                // (`tune rec_spin_us`).
                let spin = std::time::Duration::from_micros(crate::tune::get(crate::tune::REC_SPIN_US).max(0) as u64);
                crate::thread::spin_until(spin, || PUSHED.load(Ordering::Acquire) != DONE.load(Ordering::Acquire));
                q = QUEUE.lock();
                while q.ops.is_empty() {
                    // (Held batches: no longer than `tune par_merge_us` for a
                    // submission to take them, and not past a drain.)
                    if !held.is_empty() {
                        let limit = std::time::Duration::from_micros(crate::tune::get(crate::tune::PAR_MERGE_US).max(0) as u64);
                        let until = held[0].at + limit;
                        if FLUSH_HELD.load(Ordering::SeqCst) || std::time::Instant::now() >= until {
                            drop(q);
                            flush_held(&mut held, 1);
                            q = QUEUE.lock();
                            continue;
                        }
                        SLEEPING.store(true, Ordering::SeqCst);
                        CV.wait_until(&mut q, until);
                        SLEEPING.store(false, Ordering::SeqCst);
                        continue;
                    }
                    SLEEPING.store(true, Ordering::SeqCst);
                    CV.wait(&mut q);
                    SLEEPING.store(false, Ordering::SeqCst);
                    WAKES.fetch_add(1, Ordering::Relaxed);
                }
            }
            let data = std::mem::replace(&mut q.data, std::mem::take(&mut spare_data));
            (std::mem::replace(&mut q.ops, std::mem::take(&mut spare)), data)
        };
        let (mut ops, mut data) = taken;
        let n = ops.len() as u64;
        let t0 = std::time::Instant::now();
        let d = &ctx().device;
        for op in ops.drain(..) {
            unsafe { perform(d, op, &data, &mut unsignaled, &mut held) };
        }
        flush_image_binds();
        if FLUSH_HELD.load(Ordering::SeqCst) {
            flush_held(&mut held, 2);
        }
        data.clear();
        spare_data = data;
        BUSY_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        OPS.fetch_add(n, Ordering::Relaxed);
        spare = ops;
        DONE.fetch_add(n, Ordering::Release);
        if DRAINERS.load(Ordering::SeqCst) != 0 {
            let _g = DRAIN_LOCK.lock();
            DRAIN_CV.notify_all();
        }
    }
}

/// Draws (index 0) or dispatches (1) are left out until the next pipeline
/// bind of their kind: the last pipeline bound for them failed to compile
/// (`pcompile`; the CP recorded the commands that use it before that).
static NO_PIPELINE: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];

fn bp_index(bp: vk::PipelineBindPoint) -> usize {
    (bp == vk::PipelineBindPoint::COMPUTE) as usize
}

fn skipping(bp: vk::PipelineBindPoint) -> bool {
    NO_PIPELINE[bp_index(bp)].load(Ordering::Relaxed)
}

/// Binds of compiling pipelines that waited for the compile, and the time
/// they waited (SOTC_PERF: the stalls new pipelines cause).
pub static COMPILE_WAITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Binds a compiling pipeline's slot: waits until it is made.
unsafe fn bind_slot(d: &ash::Device, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, s: &super::pcompile::PipeSlot) {
    let r = match s.get() {
        Some(r) => r,
        None => {
            let t0 = std::time::Instant::now();
            super::pcompile::wait_begin();
            // (Not started yet: compiled here, `tune compile_prio`.)
            super::pcompile::help(s);
            let r = s.wait();
            super::pcompile::wait_end();
            COMPILE_WAITS[0].fetch_add(1, Ordering::Relaxed);
            COMPILE_WAITS[1].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            r
        }
    };
    match r {
        Ok(p) => {
            NO_PIPELINE[bp_index(bp)].store(false, Ordering::Relaxed);
            unsafe { d.cmd_bind_pipeline(cb, bp, p) }
        }
        // (Logged by the compile.)
        Err(_) => NO_PIPELINE[bp_index(bp)].store(true, Ordering::Relaxed),
    }
}

unsafe fn perform(d: &ash::Device, op: Op, data: &[PushEntry], unsignaled: &mut Option<vk::Semaphore>, held: &mut Vec<Held>) {
    unsafe {
        match op {
            Op::Barrier(cb, src, dst, mb) => d.cmd_pipeline_barrier(cb, src, dst, vk::DependencyFlags::empty(), &[mb], &[], &[]),
            Op::BindPipeline(cb, bp, p) => {
                NO_PIPELINE[bp_index(bp)].store(false, Ordering::Relaxed);
                d.cmd_bind_pipeline(cb, bp, p)
            }
            Op::BindPipelineSlot(cb, bp, s) => bind_slot(d, cb, bp, &s),
            Op::BindSet(cb, bp, layout, first, set) => d.cmd_bind_descriptor_sets(cb, bp, layout, first, &[set], &[]),
            Op::PushSet(cb, bp, layout, set, start, len) => {
                let ns = crate::tune::get(crate::tune::DELAY_REC_NS);
                if ns > 0 {
                    let t0 = std::time::Instant::now();
                    while (t0.elapsed().as_nanos() as i64) < ns {
                        std::hint::spin_loop();
                    }
                }
                push_set_now(cb, bp, layout, set, &data[start as usize..(start + len) as usize])
            }
            Op::PushConstants(cb, layout, stages, off, data) => d.cmd_push_constants(cb, layout, stages, off, &data),
            Op::Dispatch(cb, x, y, z) => {
                if !skipping(vk::PipelineBindPoint::COMPUTE) {
                    d.cmd_dispatch(cb, x, y, z)
                }
            }
            Op::Draw(cb, a, b, c, e) => {
                if !skipping(vk::PipelineBindPoint::GRAPHICS) {
                    d.cmd_draw(cb, a, b, c, e)
                }
            }
            Op::DrawIndexed(cb, a, b, c, v, e) => {
                if !skipping(vk::PipelineBindPoint::GRAPHICS) {
                    d.cmd_draw_indexed(cb, a, b, c, v, e)
                }
            }
            Op::DrawIndexedIndirect(cb, buf, off, count, stride) => {
                if !skipping(vk::PipelineBindPoint::GRAPHICS) {
                    d.cmd_draw_indexed_indirect(cb, buf, off, count, stride)
                }
            }
            Op::BindIndexBuffer(cb, buf, off, ty) => d.cmd_bind_index_buffer(cb, buf, off, ty),
            Op::CopyBuffer(cb, src, dst, regions) => d.cmd_copy_buffer(cb, src, dst, &regions),
            Op::FillBuffer(cb, buf, off, size, data) => d.cmd_fill_buffer(cb, buf, off, size, data),
            Op::Timestamp(cb, stage, pool, q) => d.cmd_write_timestamp(cb, stage, pool, q),
            Op::EndRendering(cb) => d.cmd_end_rendering(cb),
            Op::Viewport(cb, v) => d.cmd_set_viewport(cb, 0, &[v]),
            Op::Scissor(cb, r) => d.cmd_set_scissor(cb, 0, &[r]),
            Op::Dyn(cb, o) => match o {
                DynOp::CullMode(m) => d.cmd_set_cull_mode(cb, m),
                DynOp::FrontFace(f) => d.cmd_set_front_face(cb, f),
                DynOp::Topology(t) => d.cmd_set_primitive_topology(cb, t),
                DynOp::RestartEnable(e) => d.cmd_set_primitive_restart_enable(cb, e),
                DynOp::RasterizerDiscard(e) => d.cmd_set_rasterizer_discard_enable(cb, e),
                DynOp::LineWidth(w) => d.cmd_set_line_width(cb, w),
                DynOp::DepthTest(e) => d.cmd_set_depth_test_enable(cb, e),
                DynOp::DepthWrite(e) => d.cmd_set_depth_write_enable(cb, e),
                DynOp::DepthCompare(op) => d.cmd_set_depth_compare_op(cb, op),
                DynOp::DepthBoundsTest(e) => d.cmd_set_depth_bounds_test_enable(cb, e),
                DynOp::DepthBounds(lo, hi) => d.cmd_set_depth_bounds(cb, lo, hi),
                DynOp::DepthBiasEnable(e) => d.cmd_set_depth_bias_enable(cb, e),
                DynOp::DepthBias(c, cl, sl) => d.cmd_set_depth_bias(cb, c, cl, sl),
                DynOp::StencilTest(e) => d.cmd_set_stencil_test_enable(cb, e),
                DynOp::StencilOp(f, a, b, c, op) => d.cmd_set_stencil_op(cb, f, a, b, c, op),
                DynOp::StencilRef(f, r) => d.cmd_set_stencil_reference(cb, f, r),
                DynOp::StencilCompareMask(f, m) => d.cmd_set_stencil_compare_mask(cb, f, m),
                DynOp::StencilWriteMask(f, m) => d.cmd_set_stencil_write_mask(cb, f, m),
                DynOp::BlendConstants(c) => d.cmd_set_blend_constants(cb, &c),
            },
            Op::Begin(cb) => {
                if let Err(e) = d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) {
                    crate::error!("recorder: vkBeginCommandBuffer: {e}");
                }
            }
            Op::End(cb) => {
                if let Err(e) = d.end_command_buffer(cb) {
                    crate::error!("recorder: vkEndCommandBuffer: {e}");
                }
            }
            Op::Reset(cb) => {
                if let Err(e) = d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) {
                    crate::error!("recorder: vkResetCommandBuffer: {e}");
                }
            }
            Op::Defer(h) => {
                held.push(h);
                HELD_N.store(held.len() as u64, Ordering::Release);
            }
            Op::BindSparse(binds, sem, copies) => {
                flush_image_binds();
                // (Held batches go first: the bind is behind them in queue
                // order -- it may unbind blocks they read.)
                flush_held(held, 3);
                // (The batch's copies first, see `Rec::bind_sparse`.)
                let t0 = std::time::Instant::now();
                if crate::tune::get(crate::tune::BIND_AFTER_COPIES) != 0 {
                    PHASE.store(copies << 8 | 3, Ordering::Relaxed);
                    super::copier::wait(copies);
                }
                let t1 = std::time::Instant::now();
                PHASE.store(copies << 8 | 4, Ordering::Relaxed);
                let r = ctx().bind_sparse(&binds, sem);
                PHASE.store(copies << 8, Ordering::Relaxed);
                BINDS[0].fetch_add(1, Ordering::Relaxed);
                BINDS[1].fetch_add(binds.iter().map(|(_, v)| v.len() as u64).sum(), Ordering::Relaxed);
                BINDS[2].fetch_add(t1.elapsed().as_nanos() as u64, Ordering::Relaxed);
                BINDS[3].fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
                if let Err(e) = r {
                    crate::error!("render: {e}");
                    *unsignaled = Some(sem);
                }
            }
            Op::BindImages(binds) => {
                PENDING_IMG.lock().extend(binds);
            }
            Op::Submit { cmds, mut waits, fence, lazy, seq, copies } => {
                // (The image binds taken before it go first: it waits for them.)
                flush_image_binds();
                if let Some(s) = unsignaled.take() {
                    waits.retain(|w| w.0 != s);
                }
                // (The batch reads the ring bytes its queued copies fill.)
                let tl = super::timeline::mark();
                PHASE.store(seq << 8 | 1, Ordering::Relaxed);
                let copies = held.iter().map(|h| h.copies).max().unwrap_or(0).max(copies);
                super::copier::wait(copies);
                PHASE.store(seq << 8 | 2, Ordering::Relaxed);
                let t_sub = std::time::Instant::now();
                // (Held batches first, in one call: `tune par_merge`.)
                let r = if held.is_empty() {
                    ctx().submit_cmds(&cmds, &waits, &[], fence)
                } else {
                    let mut batches: Vec<(&[(vk::Semaphore, vk::PipelineStageFlags)], &[vk::CommandBuffer])> = held.iter().map(|h| (&h.waits[..], &h.cmds[..])).collect();
                    batches.push((&waits[..], &cmds[..]));
                    let r = ctx().submit_batches(&batches, fence);
                    MERGE_STATS[0].fetch_add(1, Ordering::Relaxed);
                    MERGE_STATS[1].fetch_add(held.len() as u64, Ordering::Relaxed);
                    for h in held.iter() {
                        note_merged(h.seq, fence);
                        note_submit_time(h.seq);
                        MERGE_STATS[3].fetch_add(h.at.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    r
                };
                PHASE.store(seq << 8, Ordering::Relaxed);
                if t_sub.elapsed() > std::time::Duration::from_millis(100) {
                    crate::info!("slow vkQueueSubmit: batch #{seq}, {} ms, {} command buffers, {} waits", t_sub.elapsed().as_millis(), cmds.len(), waits.len());
                    crate::sampler::spike(t_sub, std::time::Instant::now(), format!("vkQueueSubmit #{seq}"));
                }
                super::timeline::end("vk submit", tl, || format!("#{seq}"));
                if let Err(e) = r {
                    crate::error!("render submit: {e}");
                    if e.contains("lost") {
                        super::vk::report_device_lost();
                    }
                }
                let ns = EPOCH.get().map_or(0, |t| t.elapsed().as_nanos() as u64);
                let (s, t) = &SUBMITS[(seq % 64) as usize];
                t.store(ns, Ordering::Relaxed);
                s.store(seq, Ordering::Release);
                note_submitted(seq);
                for h in held.drain(..) {
                    if let Some(t) = h.lazy {
                        super::lazywb::submitted(t, h.seq);
                    }
                }
                HELD_N.store(0, Ordering::Release);
                if let Some(t) = lazy {
                    super::lazywb::submitted(t, seq);
                }
            }
            Op::Fn(f) => f(d),
        }
    }
}

/// `MemoryBarrier` without its (unused) extension chain, to keep.
fn mem_barrier(m: &vk::MemoryBarrier<'_>) -> vk::MemoryBarrier<'static> {
    debug_assert!(m.p_next.is_null());
    vk::MemoryBarrier::default().src_access_mask(m.src_access_mask).dst_access_mask(m.dst_access_mask)
}

fn buffer_barrier(b: &vk::BufferMemoryBarrier<'_>) -> vk::BufferMemoryBarrier<'static> {
    debug_assert!(b.p_next.is_null());
    vk::BufferMemoryBarrier::default()
        .src_access_mask(b.src_access_mask)
        .dst_access_mask(b.dst_access_mask)
        .src_queue_family_index(b.src_queue_family_index)
        .dst_queue_family_index(b.dst_queue_family_index)
        .buffer(b.buffer)
        .offset(b.offset)
        .size(b.size)
}

fn image_barrier(b: &vk::ImageMemoryBarrier<'_>) -> vk::ImageMemoryBarrier<'static> {
    debug_assert!(b.p_next.is_null());
    vk::ImageMemoryBarrier::default()
        .src_access_mask(b.src_access_mask)
        .dst_access_mask(b.dst_access_mask)
        .old_layout(b.old_layout)
        .new_layout(b.new_layout)
        .src_queue_family_index(b.src_queue_family_index)
        .dst_queue_family_index(b.dst_queue_family_index)
        .image(b.image)
        .subresource_range(b.subresource_range)
}

fn attachment(a: &vk::RenderingAttachmentInfo<'_>) -> vk::RenderingAttachmentInfo<'static> {
    debug_assert!(a.p_next.is_null());
    vk::RenderingAttachmentInfo::default()
        .image_view(a.image_view)
        .image_layout(a.image_layout)
        .resolve_mode(a.resolve_mode)
        .resolve_image_view(a.resolve_image_view)
        .resolve_image_layout(a.resolve_image_layout)
        .load_op(a.load_op)
        .store_op(a.store_op)
        .clear_value(a.clear_value)
}

/// The recording entry points (see the module comment).
pub struct Rec;

pub static REC: Rec = Rec;

#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
impl Rec {
    /// Arbitrary recording work for the current batch, in order (`f` gets
    /// the device).
    pub fn raw(&self, f: impl FnOnce(&ash::Device) + Send + 'static) {
        if deferred() {
            thunk(f);
        } else {
            f(&ctx().device);
        }
    }

    pub unsafe fn begin_command_buffer(&self, cb: vk::CommandBuffer, info: &vk::CommandBufferBeginInfo<'_>) -> ash::prelude::VkResult<()> {
        if deferred() {
            // (The renderer begins every batch command buffer this way.)
            debug_assert!(info.flags == vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT && info.p_inheritance_info.is_null());
            push(Op::Begin(cb), false);
            return Ok(());
        }
        unsafe { ctx().device.begin_command_buffer(cb, info) }
    }

    pub unsafe fn end_command_buffer(&self, cb: vk::CommandBuffer) -> ash::prelude::VkResult<()> {
        if deferred() {
            push(Op::End(cb), false);
            return Ok(());
        }
        unsafe { ctx().device.end_command_buffer(cb) }
    }

    pub unsafe fn reset_command_buffer(&self, cb: vk::CommandBuffer, flags: vk::CommandBufferResetFlags) -> ash::prelude::VkResult<()> {
        super::life::reset(cb);
        if deferred() {
            debug_assert!(flags.is_empty());
            push(Op::Reset(cb), false);
            return Ok(());
        }
        unsafe { ctx().device.reset_command_buffer(cb, flags) }
    }

    /// `Ctx::bind_sparse` in queue order (a failure is logged by the
    /// recorder, whose submit then skips the semaphore), once the ring copies
    /// up to `copies` -- those of the batch the binds belong to -- are done:
    /// the bind and its batch's submit then follow each other with no wait
    /// between, and no bind is pending while the recorder waits. Bound
    /// first, a copy of the batch that faulted on lazily held data read the
    /// range back with the bind already queued ahead of the submit that
    /// waited for that copy: in two device losses that readback's GPU copy
    /// never completed (runs 20261101-051907, -073925; STATUS gap 7).
    pub fn bind_sparse(&self, binds: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)>, signal: vk::Semaphore, copies: u64) -> Result<(), String> {
        super::life::sparse_bound(&binds);
        if deferred() {
            push(Op::BindSparse(binds, signal, copies), false);
            return Ok(());
        }
        if crate::tune::get(crate::tune::BIND_AFTER_COPIES) != 0 {
            super::copier::wait(copies);
        }
        ctx().bind_sparse(&binds, signal)
    }

    /// `Ctx::bind_image_sparse` in queue order (`tune tex_sparse`), handed to
    /// the recorder at once: the renderer registers the image after this, so
    /// a batch of any renderer that uses it is queued after the bind, and
    /// every submission after the bind waits for it (`Ctx::submit_to`).
    pub fn bind_image_sparse(&self, binds: Vec<super::vk::ImageBind>) -> Result<(), String> {
        if deferred() {
            push(Op::BindImages(binds), true);
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let r = ctx().bind_image_sparse(&binds);
        IMAGE_BINDS[0].fetch_add(1, Ordering::Relaxed);
        IMAGE_BINDS[1].fetch_add(binds.len() as u64, Ordering::Relaxed);
        IMAGE_BINDS[2].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }

    /// `Ctx::submit_cmds` of batch `seq` in queue order once the copies up
    /// to `copies` are done (`copier`); `lazy`: the batch's last lazy
    /// write-back skip (`lazywb::submitted` once submitted).
    pub fn submit(&self, cmds: &[vk::CommandBuffer], waits: &[(vk::Semaphore, vk::PipelineStageFlags)], fence: vk::Fence, lazy: Option<u64>, seq: u64, copies: u64) -> Result<(), String> {
        super::life::submitted(seq, cmds);
        DEFER_PENDING.store(false, Ordering::Release);
        if deferred() {
            push(Op::Submit { cmds: SmallVec::from_slice(cmds), waits: SmallVec::from_slice(waits), fence, lazy, seq, copies }, true);
            return Ok(());
        }
        super::copier::wait(copies);
        let r = ctx().submit_cmds(cmds, waits, &[], fence);
        note_submitted(seq);
        if let Some(t) = lazy {
            super::lazywb::submitted(t, seq);
        }
        r
    }

    /// `submit` of a recording worker's batch held for the next submission
    /// on the main queue, to go in the same call (`tune par_merge`): batch
    /// `seq` completes with that submission's fence (`merged_fence`).
    /// Deferred recording only.
    pub fn defer(&self, cmds: &[vk::CommandBuffer], waits: &[(vk::Semaphore, vk::PipelineStageFlags)], fence: vk::Fence, lazy: Option<u64>, seq: u64, copies: u64) {
        super::life::submitted(seq, cmds);
        debug_assert!(deferred());
        push(Op::Defer(Held { cmds: SmallVec::from_slice(cmds), waits: SmallVec::from_slice(waits), fence, lazy, seq, copies, at: std::time::Instant::now() }), true);
        DEFER_PENDING.store(true, Ordering::Release);
    }

    #[track_caller]
    pub unsafe fn cmd_pipeline_barrier(
        &self,
        cb: vk::CommandBuffer,
        src: vk::PipelineStageFlags,
        dst: vk::PipelineStageFlags,
        dep: vk::DependencyFlags,
        mem: &[vk::MemoryBarrier<'_>],
        buf: &[vk::BufferMemoryBarrier<'_>],
        img: &[vk::ImageMemoryBarrier<'_>],
    ) {
        if super::life::on() {
            for b in buf {
                super::life::used_range(cb, b.buffer, b.offset, b.size);
            }
            for i in img {
                super::life::used(cb, super::life::IMAGE, vk::Handle::as_raw(i.image));
            }
        }
        if !deferred() {
            return unsafe { ctx().device.cmd_pipeline_barrier(cb, src, dst, dep, mem, buf, img) };
        }
        if dep.is_empty() && mem.len() == 1 && buf.is_empty() && img.is_empty() {
            return push(Op::Barrier(cb, src, dst, mem_barrier(&mem[0])), false);
        }
        let mem: SmallVec<[vk::MemoryBarrier<'static>; 1]> = mem.iter().map(mem_barrier).collect();
        let buf: SmallVec<[vk::BufferMemoryBarrier<'static>; 1]> = buf.iter().map(buffer_barrier).collect();
        let img: SmallVec<[vk::ImageMemoryBarrier<'static>; 2]> = img.iter().map(image_barrier).collect();
        thunk(move |d| unsafe { d.cmd_pipeline_barrier(cb, src, dst, dep, &mem, &buf, &img) });
    }

    pub unsafe fn cmd_bind_pipeline(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, p: vk::Pipeline) {
        if deferred() {
            return push(Op::BindPipeline(cb, bp, p), false);
        }
        NO_PIPELINE[bp_index(bp)].store(false, Ordering::Relaxed);
        unsafe { ctx().device.cmd_bind_pipeline(cb, bp, p) }
    }

    /// Binds the pipeline of `slot` (`pcompile`) once it is compiled: the
    /// recorder waits for it there; recording directly, this waits.
    pub unsafe fn cmd_bind_pipeline_slot(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, slot: std::sync::Arc<super::pcompile::PipeSlot>) {
        if deferred() {
            return push(Op::BindPipelineSlot(cb, bp, slot), false);
        }
        unsafe { bind_slot(&ctx().device, cb, bp, &slot) }
    }

    #[track_caller]
    pub unsafe fn cmd_bind_descriptor_sets(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, layout: vk::PipelineLayout, first: u32, sets: &[vk::DescriptorSet], dynamic: &[u32]) {
        if super::life::on() {
            for s in sets {
                super::life::bound(cb, *s);
            }
        }
        if !deferred() {
            return unsafe { ctx().device.cmd_bind_descriptor_sets(cb, bp, layout, first, sets, dynamic) };
        }
        if sets.len() == 1 && dynamic.is_empty() {
            return push(Op::BindSet(cb, bp, layout, first, sets[0]), false);
        }
        let (sets, dynamic) = (sets.to_vec(), dynamic.to_vec());
        thunk(move |d| unsafe { d.cmd_bind_descriptor_sets(cb, bp, layout, first, &sets, &dynamic) });
    }

    /// vkCmdPushDescriptorSetKHR with the descriptors `w`.
    #[track_caller]
    pub unsafe fn cmd_push_descriptor_set(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, layout: vk::PipelineLayout, set: u32, w: &[PushEntry]) {
        if super::life::on() {
            for (_, _, info) in w {
                match info {
                    DescInfo::Buf(b) => super::life::used_range(cb, b.buffer, b.offset, b.range),
                    DescInfo::Img(i) => super::life::used(cb, super::life::VIEW, vk::Handle::as_raw(i.image_view)),
                }
            }
        }
        if zc_checking() {
            for (_, _, info) in w {
                if let DescInfo::Buf(b) = info {
                    if b.range != vk::WHOLE_SIZE {
                        zc_check(b.buffer, b.offset, b.range, "descriptor");
                    }
                }
            }
        }
        if deferred() {
            // (The data is published with the operation that refers to it.)
            let l = local();
            let start = l.data.len() as u32;
            l.data.extend_from_slice(w);
            return push(Op::PushSet(cb, bp, layout, set, start, w.len() as u32), false);
        }
        push_set_now(cb, bp, layout, set, w);
    }

    pub unsafe fn cmd_push_constants(&self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, offset: u32, data: &[u8]) {
        if deferred() {
            return push(Op::PushConstants(cb, layout, stages, offset, SmallVec::from_slice(data)), false);
        }
        unsafe { ctx().device.cmd_push_constants(cb, layout, stages, offset, data) }
    }

    /// `f` with the command buffer, in stream order: a library recording into
    /// it (`upscale`). What it binds stays bound: the renderer's next
    /// commands bind their own (the caller forgets its bound pipeline).
    pub unsafe fn cmd_external(&self, cb: vk::CommandBuffer, f: impl FnOnce(vk::CommandBuffer) + Send + 'static) {
        if deferred() {
            return thunk(move |_| f(cb));
        }
        f(cb)
    }

    pub unsafe fn cmd_dispatch(&self, cb: vk::CommandBuffer, x: u32, y: u32, z: u32) {
        if deferred() {
            return push(Op::Dispatch(cb, x, y, z), false);
        }
        if !skipping(vk::PipelineBindPoint::COMPUTE) {
            unsafe { ctx().device.cmd_dispatch(cb, x, y, z) }
        }
    }

    pub unsafe fn cmd_dispatch_base(&self, cb: vk::CommandBuffer, bx: u32, by: u32, bz: u32, x: u32, y: u32, z: u32) {
        let f = move |d: &ash::Device| {
            if !skipping(vk::PipelineBindPoint::COMPUTE) {
                unsafe { d.cmd_dispatch_base(cb, bx, by, bz, x, y, z) }
            }
        };
        if deferred() {
            return thunk(f);
        }
        f(&ctx().device)
    }

    #[track_caller]
    pub unsafe fn cmd_dispatch_indirect(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64) {
        super::life::used_range(cb, buf, off, 12);
        zc_check(buf, off, 12, "indirect dispatch arguments");
        let f = move |d: &ash::Device| {
            if !skipping(vk::PipelineBindPoint::COMPUTE) {
                unsafe { d.cmd_dispatch_indirect(cb, buf, off) }
            }
        };
        if deferred() {
            return thunk(f);
        }
        f(&ctx().device)
    }

    pub unsafe fn cmd_draw(&self, cb: vk::CommandBuffer, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        if deferred() {
            return push(Op::Draw(cb, vertices, instances, first_vertex, first_instance), false);
        }
        if !skipping(vk::PipelineBindPoint::GRAPHICS) {
            unsafe { ctx().device.cmd_draw(cb, vertices, instances, first_vertex, first_instance) }
        }
    }

    pub unsafe fn cmd_draw_indexed(&self, cb: vk::CommandBuffer, indices: u32, instances: u32, first_index: u32, vertex_offset: i32, first_instance: u32) {
        if deferred() {
            return push(Op::DrawIndexed(cb, indices, instances, first_index, vertex_offset, first_instance), false);
        }
        if !skipping(vk::PipelineBindPoint::GRAPHICS) {
            unsafe { ctx().device.cmd_draw_indexed(cb, indices, instances, first_index, vertex_offset, first_instance) }
        }
    }

    /// The indexed draw the operations queued for `cb` end with, not yet
    /// published: a further draw with its pipeline, bindings and state can
    /// join it (`Renderer::try_multi`). Anything queued after it, or a
    /// publication, ends that.
    pub fn tail_draw(&self, cb: vk::CommandBuffer) -> Option<TailDraw> {
        if !deferred() {
            return None;
        }
        match local().ops.last() {
            Some(&Op::DrawIndexed(c, indices, instances, first_index, vertex_offset, first_instance)) if c == cb => Some(TailDraw::One { indices, instances, first_index, vertex_offset, first_instance }),
            Some(&Op::DrawIndexedIndirect(c, _, _, count, _)) if c == cb => Some(TailDraw::Many(count)),
            _ => None,
        }
    }

    /// That draw becomes `count` draws from the commands at `buf`+`off`
    /// (20 bytes each).
    pub fn tail_multi(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64, count: u32) {
        if let Some(op) = local().ops.last_mut() {
            *op = Op::DrawIndexedIndirect(cb, buf, off, count, 20);
        }
    }

    #[track_caller]
    pub unsafe fn cmd_draw_indirect(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64, count: u32, stride: u32) {
        super::life::used_range(cb, buf, off, 16);
        zc_check(buf, off, (count.max(1) as u64 - 1) * stride as u64 + 16, "indirect draw arguments");
        let f = move |d: &ash::Device| {
            if !skipping(vk::PipelineBindPoint::GRAPHICS) {
                unsafe { d.cmd_draw_indirect(cb, buf, off, count, stride) }
            }
        };
        if deferred() {
            return thunk(f);
        }
        f(&ctx().device)
    }

    #[track_caller]
    pub unsafe fn cmd_draw_indexed_indirect(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64, count: u32, stride: u32) {
        super::life::used_range(cb, buf, off, 20);
        zc_check(buf, off, (count.max(1) as u64 - 1) * stride as u64 + 20, "indirect indexed draw arguments");
        let f = move |d: &ash::Device| {
            if !skipping(vk::PipelineBindPoint::GRAPHICS) {
                unsafe { d.cmd_draw_indexed_indirect(cb, buf, off, count, stride) }
            }
        };
        if deferred() {
            return thunk(f);
        }
        f(&ctx().device)
    }

    #[track_caller]
    pub unsafe fn cmd_bind_index_buffer(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64, ty: vk::IndexType) {
        super::life::used_range(cb, buf, off, 0);
        zc_check(buf, off, 2, "index buffer");
        if deferred() {
            return push(Op::BindIndexBuffer(cb, buf, off, ty), false);
        }
        unsafe { ctx().device.cmd_bind_index_buffer(cb, buf, off, ty) }
    }

    #[track_caller]
    pub unsafe fn cmd_copy_buffer(&self, cb: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, regions: &[vk::BufferCopy]) {
        if super::life::on() {
            for r in regions {
                super::life::used_range(cb, src, r.src_offset, r.size);
                super::life::used_range(cb, dst, r.dst_offset, r.size);
            }
        }
        if zc_checking() {
            for r in regions {
                zc_check(src, r.src_offset, r.size, "copy source");
                zc_check(dst, r.dst_offset, r.size, "copy destination");
            }
        }
        if deferred() {
            return push(Op::CopyBuffer(cb, src, dst, SmallVec::from_slice(regions)), false);
        }
        unsafe { ctx().device.cmd_copy_buffer(cb, src, dst, regions) }
    }

    #[track_caller]
    pub unsafe fn cmd_fill_buffer(&self, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64, size: u64, data: u32) {
        super::life::used_range(cb, buf, off, size);
        zc_check(buf, off, if size == vk::WHOLE_SIZE { 0 } else { size }, "fill");
        if deferred() {
            return push(Op::FillBuffer(cb, buf, off, size, data), false);
        }
        unsafe { ctx().device.cmd_fill_buffer(cb, buf, off, size, data) }
    }

    pub unsafe fn cmd_write_timestamp(&self, cb: vk::CommandBuffer, stage: vk::PipelineStageFlags, pool: vk::QueryPool, query: u32) {
        if deferred() {
            return push(Op::Timestamp(cb, stage, pool, query), false);
        }
        unsafe { ctx().device.cmd_write_timestamp(cb, stage, pool, query) }
    }

    pub unsafe fn cmd_reset_query_pool(&self, cb: vk::CommandBuffer, pool: vk::QueryPool, first: u32, count: u32) {
        if deferred() {
            return thunk(move |d| unsafe { d.cmd_reset_query_pool(cb, pool, first, count) });
        }
        unsafe { ctx().device.cmd_reset_query_pool(cb, pool, first, count) }
    }

    pub unsafe fn cmd_begin_query(&self, cb: vk::CommandBuffer, pool: vk::QueryPool, query: u32, flags: vk::QueryControlFlags) {
        if deferred() {
            return thunk(move |d| unsafe { d.cmd_begin_query(cb, pool, query, flags) });
        }
        unsafe { ctx().device.cmd_begin_query(cb, pool, query, flags) }
    }

    pub unsafe fn cmd_end_query(&self, cb: vk::CommandBuffer, pool: vk::QueryPool, query: u32) {
        if deferred() {
            return thunk(move |d| unsafe { d.cmd_end_query(cb, pool, query) });
        }
        unsafe { ctx().device.cmd_end_query(cb, pool, query) }
    }

    #[track_caller]
    pub unsafe fn cmd_begin_rendering(&self, cb: vk::CommandBuffer, info: &vk::RenderingInfo<'_>) {
        if super::life::on() {
            let colors = unsafe { std::slice::from_raw_parts(info.p_color_attachments, info.color_attachment_count as usize) };
            for a in colors.iter().chain(unsafe { info.p_depth_attachment.as_ref() }).chain(unsafe { info.p_stencil_attachment.as_ref() }) {
                super::life::used(cb, super::life::VIEW, vk::Handle::as_raw(a.image_view));
            }
        }
        if !deferred() {
            return unsafe { ctx().device.cmd_begin_rendering(cb, info) };
        }
        debug_assert!(info.p_next.is_null());
        let colors: SmallVec<[vk::RenderingAttachmentInfo<'static>; 4]> = unsafe { std::slice::from_raw_parts(info.p_color_attachments, info.color_attachment_count as usize) }.iter().map(attachment).collect();
        let depth = unsafe { info.p_depth_attachment.as_ref() }.map(attachment);
        let stencil = unsafe { info.p_stencil_attachment.as_ref() }.map(attachment);
        let (flags, area, layers, mask) = (info.flags, info.render_area, info.layer_count, info.view_mask);
        thunk(move |d| {
            let mut ri = vk::RenderingInfo::default().flags(flags).render_area(area).layer_count(layers).view_mask(mask).color_attachments(&colors);
            if let Some(a) = &depth {
                ri = ri.depth_attachment(a);
            }
            if let Some(a) = &stencil {
                ri = ri.stencil_attachment(a);
            }
            unsafe { d.cmd_begin_rendering(cb, &ri) }
        });
    }

    pub unsafe fn cmd_end_rendering(&self, cb: vk::CommandBuffer) {
        if deferred() {
            return push(Op::EndRendering(cb), false);
        }
        unsafe { ctx().device.cmd_end_rendering(cb) }
    }

    pub unsafe fn cmd_clear_attachments(&self, cb: vk::CommandBuffer, attachments: &[vk::ClearAttachment], rects: &[vk::ClearRect]) {
        if deferred() {
            let (a, r) = (attachments.to_vec(), rects.to_vec());
            return thunk(move |d| unsafe { d.cmd_clear_attachments(cb, &a, &r) });
        }
        unsafe { ctx().device.cmd_clear_attachments(cb, attachments, rects) }
    }

    #[track_caller]
    pub unsafe fn cmd_clear_color_image(&self, cb: vk::CommandBuffer, image: vk::Image, layout: vk::ImageLayout, value: &vk::ClearColorValue, ranges: &[vk::ImageSubresourceRange]) {
        super::life::used(cb, super::life::IMAGE, vk::Handle::as_raw(image));
        if deferred() {
            let (v, r) = (*value, ranges.to_vec());
            return thunk(move |d| unsafe { d.cmd_clear_color_image(cb, image, layout, &v, &r) });
        }
        unsafe { ctx().device.cmd_clear_color_image(cb, image, layout, value, ranges) }
    }

    #[track_caller]
    pub unsafe fn cmd_clear_depth_stencil_image(&self, cb: vk::CommandBuffer, image: vk::Image, layout: vk::ImageLayout, value: &vk::ClearDepthStencilValue, ranges: &[vk::ImageSubresourceRange]) {
        super::life::used(cb, super::life::IMAGE, vk::Handle::as_raw(image));
        if deferred() {
            let (v, r) = (*value, ranges.to_vec());
            return thunk(move |d| unsafe { d.cmd_clear_depth_stencil_image(cb, image, layout, &v, &r) });
        }
        unsafe { ctx().device.cmd_clear_depth_stencil_image(cb, image, layout, value, ranges) }
    }

    #[track_caller]
    pub unsafe fn cmd_copy_buffer_to_image(&self, cb: vk::CommandBuffer, src: vk::Buffer, dst: vk::Image, layout: vk::ImageLayout, regions: &[vk::BufferImageCopy]) {
        super::life::used_range(cb, src, 0, 0);
        super::life::used(cb, super::life::IMAGE, vk::Handle::as_raw(dst));
        if deferred() {
            let r = regions.to_vec();
            return thunk(move |d| unsafe { d.cmd_copy_buffer_to_image(cb, src, dst, layout, &r) });
        }
        unsafe { ctx().device.cmd_copy_buffer_to_image(cb, src, dst, layout, regions) }
    }

    #[track_caller]
    pub unsafe fn cmd_copy_image_to_buffer(&self, cb: vk::CommandBuffer, src: vk::Image, layout: vk::ImageLayout, dst: vk::Buffer, regions: &[vk::BufferImageCopy]) {
        super::life::used(cb, super::life::IMAGE, vk::Handle::as_raw(src));
        super::life::used_range(cb, dst, 0, 0);
        if deferred() {
            let r = regions.to_vec();
            return thunk(move |d| unsafe { d.cmd_copy_image_to_buffer(cb, src, layout, dst, &r) });
        }
        unsafe { ctx().device.cmd_copy_image_to_buffer(cb, src, layout, dst, regions) }
    }

    #[track_caller]
    pub unsafe fn cmd_copy_image(&self, cb: vk::CommandBuffer, src: vk::Image, src_layout: vk::ImageLayout, dst: vk::Image, dst_layout: vk::ImageLayout, regions: &[vk::ImageCopy]) {
        super::life::used(cb, super::life::IMAGE, vk::Handle::as_raw(src));
        super::life::used(cb, super::life::IMAGE, vk::Handle::as_raw(dst));
        if deferred() {
            let r = regions.to_vec();
            return thunk(move |d| unsafe { d.cmd_copy_image(cb, src, src_layout, dst, dst_layout, &r) });
        }
        unsafe { ctx().device.cmd_copy_image(cb, src, src_layout, dst, dst_layout, regions) }
    }

    pub unsafe fn cmd_set_viewport(&self, cb: vk::CommandBuffer, first: u32, viewports: &[vk::Viewport]) {
        if deferred() {
            if let ([v], 0) = (viewports, first) {
                return push(Op::Viewport(cb, *v), false);
            }
            let v: SmallVec<[vk::Viewport; 1]> = SmallVec::from_slice(viewports);
            return thunk(move |d| unsafe { d.cmd_set_viewport(cb, first, &v) });
        }
        unsafe { ctx().device.cmd_set_viewport(cb, first, viewports) }
    }

    pub unsafe fn cmd_set_scissor(&self, cb: vk::CommandBuffer, first: u32, scissors: &[vk::Rect2D]) {
        if deferred() {
            if let ([r], 0) = (scissors, first) {
                return push(Op::Scissor(cb, *r), false);
            }
            let s: SmallVec<[vk::Rect2D; 1]> = SmallVec::from_slice(scissors);
            return thunk(move |d| unsafe { d.cmd_set_scissor(cb, first, &s) });
        }
        unsafe { ctx().device.cmd_set_scissor(cb, first, scissors) }
    }
}

/// Dynamic-state setters: queued as `DynOp`s.
macro_rules! dyn_setters {
    ($($name:ident($($arg:ident: $ty:ty),*) => $variant:ident;)*) => {
        #[allow(clippy::missing_safety_doc)]
        impl Rec {
            $(
                pub unsafe fn $name(&self, cb: vk::CommandBuffer, $($arg: $ty),*) {
                    if deferred() {
                        return push(Op::Dyn(cb, DynOp::$variant($($arg),*)), false);
                    }
                    unsafe { ctx().device.$name(cb, $($arg),*) }
                }
            )*
        }
    };
}

dyn_setters! {
    cmd_set_cull_mode(mode: vk::CullModeFlags) => CullMode;
    cmd_set_front_face(face: vk::FrontFace) => FrontFace;
    cmd_set_primitive_topology(topology: vk::PrimitiveTopology) => Topology;
    cmd_set_primitive_restart_enable(enable: bool) => RestartEnable;
    cmd_set_rasterizer_discard_enable(enable: bool) => RasterizerDiscard;
    cmd_set_line_width(width: f32) => LineWidth;
    cmd_set_depth_test_enable(enable: bool) => DepthTest;
    cmd_set_depth_write_enable(enable: bool) => DepthWrite;
    cmd_set_depth_compare_op(op: vk::CompareOp) => DepthCompare;
    cmd_set_depth_bounds_test_enable(enable: bool) => DepthBoundsTest;
    cmd_set_depth_bounds(min: f32, max: f32) => DepthBounds;
    cmd_set_depth_bias_enable(enable: bool) => DepthBiasEnable;
    cmd_set_depth_bias(constant: f32, clamp: f32, slope: f32) => DepthBias;
    cmd_set_stencil_test_enable(enable: bool) => StencilTest;
    cmd_set_stencil_op(face: vk::StencilFaceFlags, fail: vk::StencilOp, pass: vk::StencilOp, depth_fail: vk::StencilOp, compare: vk::CompareOp) => StencilOp;
    cmd_set_stencil_reference(face: vk::StencilFaceFlags, reference: u32) => StencilRef;
    cmd_set_stencil_compare_mask(face: vk::StencilFaceFlags, mask: u32) => StencilCompareMask;
    cmd_set_stencil_write_mask(face: vk::StencilFaceFlags, mask: u32) => StencilWriteMask;
}

#[allow(clippy::missing_safety_doc)]
impl Rec {
    pub unsafe fn cmd_set_blend_constants(&self, cb: vk::CommandBuffer, constants: &[f32; 4]) {
        if deferred() {
            return push(Op::Dyn(cb, DynOp::BlendConstants(*constants)), false);
        }
        unsafe { ctx().device.cmd_set_blend_constants(cb, constants) }
    }
}
