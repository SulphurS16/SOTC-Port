//! Command processor: executes PM4 streams. Rendering hooks are called for
//! draws/dispatches; memory/synchronization packets are executed exactly.

use super::pm4::{self, op};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const CE_RAM_DWORDS: usize = 0x3000;

#[derive(Clone)]
pub struct Regs {
    pub ctx: Vec<u32>,
    pub sh: Vec<u32>,
    pub uconfig: Vec<u32>,
    pub config: Vec<u32>,
    /// Changes whenever a context register's value changes (writes of the
    /// value it has leave it): state derived from the context registers
    /// alone is still current while it is unchanged.
    pub ctx_gen: u64,
}

impl Regs {
    pub fn new() -> Regs {
        Regs { ctx: vec![0; 0x400], sh: vec![0; 0x400], uconfig: vec![0; 0x400], config: vec![0; 0xC00], ctx_gen: 0 }
    }
    /// `o`'s registers, without allocating.
    pub fn copy_from(&mut self, o: &Regs) {
        self.ctx.copy_from_slice(&o.ctx);
        self.sh.copy_from_slice(&o.sh);
        self.uconfig.copy_from_slice(&o.uconfig);
        self.config.copy_from_slice(&o.config);
        self.ctx_gen = o.ctx_gen;
    }
    pub fn ctx(&self, reg: u32) -> u32 {
        self.ctx[(reg - pm4::CONTEXT_REG_BASE) as usize]
    }
    pub fn sh(&self, reg: u32) -> u32 {
        self.sh[(reg - pm4::SH_REG_BASE) as usize]
    }
    /// Registers [reg, reg+n) when they lie in one register file (the
    /// ranges `CommandProcessor::write_reg` stores).
    fn run_mut(&mut self, reg: u32, n: u32) -> Option<&mut [u32]> {
        let (r, end) = (reg as usize, reg as usize + n as usize);
        let (file, base) = match r {
            0xA000..0xA400 => (&mut self.ctx, 0xA000),
            0x2C00..0x3000 => (&mut self.sh, 0x2C00),
            0xC000..0xC400 => (&mut self.uconfig, 0xC000),
            0x2000..0x2C00 => (&mut self.config, 0x2000),
            _ => return None,
        };
        (end - base <= file.len()).then(|| &mut file[r - base..end - base])
    }
}

#[derive(Default, Clone, Debug)]
pub struct Stats {
    pub packets: u64,
    pub draws: u64,
    pub dispatches: u64,
    pub eops: u64,
    pub waits: u64,
    /// Memory waits met by our own in-flight end-of-pipe writes (no stall).
    pub virtual_waits: u64,
    /// Memory waits met by this CP's own queued (not yet committed)
    /// end-of-pipe writes: ordered by a barrier within the current batch.
    pub inbatch_waits: u64,
    /// Memory waits met by another CP's queued end-of-pipe writes (same).
    pub cross_waits: u64,
    pub unknown: u64,
    /// Memory-to-memory DMA_DATA recorded as GPU copies (see `Hooks::dma_on_gpu`).
    pub dma_gpu: u64,
    /// DISPATCH_INDIRECT with arguments read on the GPU (`Hooks::dispatch_indirect`).
    pub indirect_on_gpu: u64,
    /// Indirect draws with arguments read on the GPU (`Hooks::draw_indirect_gpu`).
    pub indirect_draws_gpu: u64,
}

/// Command words fetched at submission time, keyed by guest start address.
/// The emulated CP fetches a submitted command buffer (and the indirect
/// buffers it calls) when it is submitted, so later CPU reuse of that memory
/// cannot alter queued work however far the GPU thread lags behind.
pub type Captured = HashMap<u64, Arc<Words>>;

/// A captured buffer's words in a vector from `WORD_POOL`, returned there
/// when the last holder drops it: captures are taken on the submitting title
/// thread, between its submission and the CP (~2 MB a frame in Falling
/// Bridge), and fresh vectors cost it their allocation and page faults.
pub struct Words(Vec<u32>);

impl std::ops::Deref for Words {
    type Target = Vec<u32>;
    fn deref(&self) -> &Vec<u32> {
        &self.0
    }
}

impl Drop for Words {
    fn drop(&mut self) {
        let v = std::mem::take(&mut self.0);
        let cap = v.capacity();
        if cap == 0 {
            return;
        }
        // (Class: the largest power of two the vector holds.)
        let class = (usize::BITS - 1 - cap.leading_zeros()) as usize;
        let mut pool = WORD_POOL.lock();
        if class < WORD_CLASSES && pool.0[class].len() < WORD_CLASS_MAX && pool.1 + cap <= WORD_POOL_DWORDS {
            pool.1 += cap;
            pool.0[class].push(v);
        }
    }
}

/// Recycled capture vectors by size class (each keeps its length: all of it
/// initialized) and their total capacity in dwords.
static WORD_POOL: parking_lot::Mutex<([Vec<Vec<u32>>; WORD_CLASSES], usize)> = parking_lot::Mutex::new(([const { Vec::new() }; WORD_CLASSES], 0));
const WORD_CLASSES: usize = 25;
const WORD_CLASS_MAX: usize = 64;
const WORD_POOL_DWORDS: usize = 16 << 20;

/// A vector of `n` initialized words for a capture (from the pool when one
/// of the next size classes has one; only the part beyond a recycled
/// vector's length is zeroed).
fn take_words(n: usize) -> Vec<u32> {
    let class = n.max(1).next_power_of_two().trailing_zeros() as usize;
    let mut v = {
        let mut pool = WORD_POOL.lock();
        let got = (class..(class + 3).min(WORD_CLASSES)).find_map(|c| pool.0[c].pop());
        if let Some(v) = &got {
            pool.1 -= v.capacity();
        }
        got.unwrap_or_default()
    };
    if v.len() >= n {
        v.truncate(n);
    } else {
        v.resize(n, 0);
    }
    v
}

struct Frame {
    cur: u64,
    end: u64,
    base: u64,
    data: Option<Arc<Words>>,
}

/// An end-of-pipe/shader event: memory write and/or interrupt, performed
/// once all GPU work submitted before it has completed.
pub struct EopAction {
    pub addr: u64,
    pub data_sel: u32,
    pub lo: u32,
    pub hi: u32,
    pub interrupt: bool,
    /// Raised by the graphics queue (compute-queue interrupts are not
    /// graphics EOP events).
    pub gfx: bool,
    /// `OCCL_DUMP` actions: the occlusion queries counted since the previous
    /// dump (see `render::occlusion_write`).
    pub occl: Option<Box<[u32]>>,
}

/// `EopAction::data_sel` of a PIXEL_PIPE_STAT_DUMP: the occlusion counters
/// of the 8 depth blocks, 64-bit each with the valid bit 63, at a 16-byte
/// stride (a query's begin dump at +0, its end dump at +8).
pub const OCCL_DUMP: u32 = 0x100;

impl EopAction {
    /// Guest bytes the action writes.
    pub fn span(&self) -> Option<(u64, u64)> {
        match self.data_sel {
            1 => Some((self.addr, 4)),
            2..=4 => Some((self.addr, 8)),
            OCCL_DUMP => Some((self.addr, 8 * 16)),
            _ => None,
        }
    }

    pub fn overlaps(&self, addr: u64, len: u64) -> bool {
        self.span().is_some_and(|(a, n)| a < addr + len && addr < a + n)
    }

    /// Performs the write and interrupt (completion time).
    pub fn perform(&self) {
        if self.data_sel == OCCL_DUMP {
            super::render::occlusion_write(self.addr, self.occl.as_deref().unwrap_or(&[]));
            return;
        }
        let (n, val) = match self.data_sel {
            0 => (0, 0),
            1 => (4, self.lo as u64),
            2 => (8, (self.lo as u64) | ((self.hi as u64) << 32)),
            3 | 4 => (8, unsafe { core::arch::x86_64::_rdtsc() }),
            other => {
                crate::warn!("EOP data_sel {other} unsupported");
                (0, 0)
            }
        };
        if n != 0 {
            if super::render::trace_frame() {
                crate::info!("FRAME completion label end-of-pipe write {:#x} performed (value {:#x})", self.addr, val);
            }
            if guest_ok(self.addr, n) {
                // (Noted before the write: a wait that sees the value finds
                // it ours, `wait_reg_mem`.)
                if self.data_sel <= 2 {
                    super::render::note_own_label(self.addr, val as u32);
                    if n == 8 {
                        super::render::note_own_label(self.addr + 4, (val >> 32) as u32);
                    }
                }
                unsafe {
                    if n == 4 {
                        std::ptr::write_volatile(self.addr as *mut u32, val as u32);
                    } else {
                        std::ptr::write_volatile(self.addr as *mut u64, val);
                    }
                }
                super::timeline::label_written(self.addr, None);
            } else {
                crate::error!("EOP write to invalid address {:#x}", self.addr);
            }
        }
        // (Not to the title while a frame is replayed: it is held.)
        if self.interrupt && self.gfx && !super::replay::replaying() {
            super::graphics_eop_interrupt();
        }
        // (Title jobs may wait for this write: idle job workers look again.)
        crate::hle::kernel::sync::job_wake();
    }
}

/// One PM4 instruction stream with an indirect-buffer call stack, followed
/// by further top-level buffers (the DCBs or CCBs of one submission run as
/// one stream per engine, as the hardware queues them on its ring).
pub struct Stream {
    frames: Vec<Frame>,
    queue: std::collections::VecDeque<(u64, u32)>,
    captured: Arc<Captured>,
    /// A dry run's stream (`guard`): whether its submission is still worth
    /// reading (alive(tag)); its buffers stay within committed mappings.
    guard: Option<(fn(u64) -> bool, u64)>,
}

impl Stream {
    /// Stream read live from guest memory.
    pub fn new(addr: u64, dwords: u32) -> Stream {
        Stream::with_capture(addr, dwords, Arc::new(Captured::new()))
    }
    /// Stream executing captured command words where available.
    pub fn with_capture(addr: u64, dwords: u32, captured: Arc<Captured>) -> Stream {
        let mut s = Stream::chained(captured);
        s.push(addr, dwords);
        s
    }
    /// Empty stream; top-level buffers are added with `chain`.
    pub fn chained(captured: Arc<Captured>) -> Stream {
        Stream { frames: Vec::new(), queue: Default::default(), captured, guard: None }
    }
    /// A dry run reads a submission the title may free once the graphics CP
    /// is past it (`prepahead`, without decoded output: run 20261026-034727
    /// faulted on such a read): the stream ends as soon as `alive(tag)` is
    /// false, and buffers are read only within their committed mapping.
    pub fn guard(&mut self, alive: fn(u64) -> bool, tag: u64) {
        self.guard = Some((alive, tag));
    }
    pub fn empty() -> Stream {
        Stream::chained(Arc::new(Captured::new()))
    }
    /// Appends a top-level buffer, run after everything before it.
    pub fn chain(&mut self, addr: u64, dwords: u32) {
        if addr != 0 && dwords != 0 {
            self.queue.push_back((addr, dwords));
        }
    }
    /// Start of the next queued top-level buffer (diagnostics).
    fn next_root(&self) -> Option<u64> {
        self.queue.front().map(|q| q.0)
    }
    fn push(&mut self, addr: u64, dwords: u32) {
        let data = self.captured.get(&addr).filter(|d| d.len() >= dwords as usize).cloned();
        let mut end = addr + dwords as u64 * 4;
        if self.guard.is_some() && data.is_none() {
            // (A guarded stream: up to the end of the mapped memory there,
            // across adjacent mappings - command buffers span the title's
            // separate mappings; not at all outside one.)
            let st = crate::mem::map_read();
            let mut lim = addr;
            while lim < end {
                match st.find(lim).filter(|v| v.kind != crate::mem::VmaKind::Reserved) {
                    Some(v) => lim = v.end(),
                    None => break,
                }
            }
            if lim == addr {
                return;
            }
            end = end.min(lim);
        }
        self.frames.push(Frame { cur: addr, end, base: addr, data });
    }
    /// The next packet's address.
    pub fn position(&self) -> u64 {
        self.frames.last().map_or(u64::MAX, |f| f.cur)
    }

    fn top(&self) -> (u64, u64) {
        let f = self.frames.last().unwrap();
        (f.cur, f.end)
    }
    fn set_cur(&mut self, cur: u64) {
        self.frames.last_mut().unwrap().cur = cur;
    }
    /// Command word at `addr` in the current buffer.
    pub(super) fn word(&self, addr: u64) -> u32 {
        if let Some(f) = self.frames.last() {
            if let Some(d) = &f.data {
                let i = ((addr - f.base) / 4) as usize;
                if addr >= f.base && i < d.len() {
                    return d[i];
                }
            }
        }
        unsafe { rd(addr) }
    }
    fn done(&mut self) -> bool {
        loop {
            while let Some(f) = self.frames.last() {
                if f.cur < f.end {
                    return false;
                }
                self.frames.pop();
            }
            match self.queue.pop_front() {
                Some((a, n)) => self.push(a, n),
                None => return true,
            }
        }
    }
}

/// Fetches the command words of `roots` and, transitively, of the indirect
/// buffers they call.
pub fn capture(roots: &[(u64, u32)]) -> Captured {
    const LIMIT_DWORDS: usize = 16 << 20;
    let mut out = Captured::new();
    let mut work: Vec<(u64, u32, u32)> = roots.iter().map(|&(a, n)| (a, n, 0)).collect();
    let mut total = 0usize;
    while let Some((addr, dw, depth)) = work.pop() {
        if dw == 0 || out.contains_key(&addr) || !guest_ok(addr, dw as u64 * 4) || total + dw as usize > LIMIT_DWORDS {
            continue;
        }
        let perf = super::render::perf_on();
        let t0 = if perf { unsafe { core::arch::x86_64::_rdtsc() } } else { 0 };
        let mut words = take_words(dw as usize);
        // SAFETY: the dwords' storage, as bytes.
        super::resources::copy_from_guest(unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, dw as usize * 4) }, addr);
        let t1 = if perf { unsafe { core::arch::x86_64::_rdtsc() } } else { 0 };
        let mut i = 0usize;
        while i < words.len() {
            let h = words[i];
            match h >> 30 {
                0 => i += 2 + ((h >> 16) & 0x3FFF) as usize,
                2 => i += 1,
                3 => {
                    let n = ((h >> 16) & 0x3FFF) as usize + 1;
                    let opcode = (h >> 8) & 0xFF;
                    if (opcode == op::INDIRECT_BUFFER || opcode == op::INDIRECT_BUFFER_CONST) && i + 3 < words.len() && depth < 8 {
                        let a = (words[i + 1] as u64 & !3) | ((words[i + 2] as u64 & 0xFFFF) << 32);
                        work.push((a, words[i + 3] & 0xFFFFF, depth + 1));
                    }
                    i += 1 + n;
                }
                _ => break,
            }
        }
        total += words.len();
        out.insert(addr, Arc::new(Words(words)));
        if perf {
            use std::sync::atomic::Ordering::Relaxed;
            let t2 = unsafe { core::arch::x86_64::_rdtsc() };
            CAPTURE_PARTS[0].fetch_add(1, Relaxed);
            CAPTURE_PARTS[1].fetch_add(t1.wrapping_sub(t0), Relaxed);
            CAPTURE_PARTS[2].fetch_add(t2.wrapping_sub(t1), Relaxed);
        }
    }
    out
}

/// SOTC_PERF: command buffers captured (`capture`), TSC cycles copying them
/// and scanning them for indirect buffers (with the rest of the loop).
pub static CAPTURE_PARTS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Engine {
    Draw,
    Constant,
    Compute,
}

pub(super) enum Step {
    Ok,
    Blocked,
    Done,
}

/// Transfers to or from the global data share, performed in order with the
/// GPU work recorded before them.
#[derive(Clone, Copy, Debug)]
pub enum GdsOp {
    /// GDS [offset, offset+bytes) = value (per dword).
    Fill { offset: u32, bytes: u32, value: u32 },
    /// Guest memory [src, src+bytes) -> GDS at offset.
    Load { offset: u32, src: u64, bytes: u32 },
    /// GDS [offset, offset+bytes) -> guest memory at dst.
    Store { offset: u32, dst: u64, bytes: u32 },
}

pub trait Hooks {
    fn draw(&mut self, cp: &CommandProcessor, kind: &'static str, count: u32, index_addr: u64);
    fn dispatch(&mut self, cp: &CommandProcessor, x: u32, y: u32, z: u32);
    /// DISPATCH_INDIRECT whose arguments at guest `addr` the GPU reads in
    /// queue order (no CP writes of them pending); false when the renderer
    /// cannot (the CP then waits for them and dispatches directly).
    fn dispatch_indirect(&mut self, _cp: &CommandProcessor, _addr: u64) -> bool {
        false
    }
    /// An indirect draw whose arguments at guest `addr` (`indexed`: 5
    /// dwords, else 4) earlier GPU work is still writing: drawn with the
    /// arguments read on the GPU, the base vertex / start instance going to
    /// the user-data registers at `vtx_loc` / `inst_loc` (0: none). False
    /// when the renderer cannot or need not (the CP reads them itself).
    fn draw_indirect_gpu(&mut self, _cp: &CommandProcessor, _addr: u64, _indexed: bool, _vtx_loc: u32, _inst_loc: u32) -> bool {
        false
    }
    /// Completes all outstanding GPU work and end-of-pipe actions (blocking).
    fn flush(&mut self, cp: &CommandProcessor);
    /// A wait met by memory the title's CPU may have written (`tune
    /// ww_clock`): what the commands behind it read is validated again.
    fn cpu_released(&mut self, _cp: &CommandProcessor) {}
    /// Hands end-of-pipe actions over to be performed after all work recorded
    /// so far has completed (may return before that happens).
    fn commit(&mut self, cp: &CommandProcessor, actions: Vec<EopAction>);
    /// Waits for submitted work whose completion writes overlap guest memory
    /// [addr, addr+len) (end-of-pipe writes, buffer write-backs).
    fn sync_range(&mut self, cp: &CommandProcessor, addr: u64, len: u64);
    /// Before the CP writes guest memory [addr, addr+len): waits for recorded
    /// GPU work that still reads that memory in place.
    fn sync_write(&mut self, cp: &CommandProcessor, addr: u64, len: u64) {
        let _ = (cp, addr, len);
    }
    /// DMA_DATA memory -> memory: records the copy on the GPU, in order with
    /// the work recorded so far, when that work wrote the source (instead of
    /// the CP waiting for it). False: the CP copies.
    fn dma_on_gpu(&mut self, cp: &CommandProcessor, src: u64, dst: u64, bytes: u64) -> bool {
        let _ = (cp, src, dst, bytes);
        false
    }
    /// DMA_DATA memory -> GDS: records the load on the GPU when work
    /// recorded so far wrote the source (see `dma_on_gpu`). False: the CP
    /// synchronizes and the load reads guest memory as usual.
    fn gds_load_on_gpu(&mut self, cp: &CommandProcessor, offset: u32, src: u64, bytes: u32) -> bool {
        let _ = (cp, offset, src, bytes);
        false
    }
    /// A memory wait met by this CP's own queued end-of-pipe writes: work
    /// recorded after this point must execute after all work recorded before
    /// it (a full barrier within the current batch).
    fn order_barrier(&mut self, cp: &CommandProcessor) {
        let _ = cp;
    }
    /// Whether guest memory [addr, addr+len) is touched only by end-of-pipe
    /// writes (no shader or copy work recorded or in flight reads or writes
    /// it): a CP write ordered behind those can be queued behind them.
    fn label_only(&mut self, cp: &CommandProcessor, addr: u64, len: u64) -> bool {
        let _ = (cp, addr, len);
        false
    }
    /// GDS transfer (DMA_DATA to/from GDS, end-of-shader GDS store).
    fn gds(&mut self, cp: &CommandProcessor, op: GdsOp) {
        let _ = cp;
        crate::warn!("GDS transfer without a renderer ignored: {op:?}");
    }
    /// A dry-run CP's write of guest memory [addr, addr+4*len) (`prepahead`).
    fn dry_write(&mut self, addr: u64, data: &[u32]) {
        let _ = (addr, data);
    }
    /// A dry-run CP executes command memory at guest [addr, addr+len)
    /// (indirect buffers; `prepahead` diagnostics).
    fn dry_commands(&mut self, addr: u64, len: u64) {
        let _ = (addr, len);
    }
    /// A dry-run CP is about to read command words at guest [addr, addr+len):
    /// returns once CP writes there recorded before have been performed
    /// (`prepahead`: the graphics CP executes them).
    fn dry_sync(&mut self, addr: u64, len: u64) {
        let _ = (addr, len);
    }
    /// A dry-run CP reached a DISPATCH_INDIRECT (`prepahead`: its pipeline).
    fn dry_dispatch_indirect(&mut self, cp: &CommandProcessor) {
        let _ = cp;
    }
    /// A dry-run CP executed a type-3 packet (decoded stream, `prepahead`).
    fn dry_emit(&mut self, opcode: u32, body: &[u32], addr: u64, constant: bool) {
        let _ = (opcode, body, addr, constant);
    }
    /// A dry-run CP wrote registers [reg, reg+len) from a type-0 packet.
    fn dry_emit_regs(&mut self, reg: u32, vals: &[u32]) {
        let _ = (reg, vals);
    }
    /// PIXEL_PIPE_STAT_DUMP at this point of the command stream (`begin`:
    /// a query's begin sample): the occlusion queries counted since the
    /// previous dump, whose results its write adds up.
    fn occlusion_dump(&mut self, cp: &CommandProcessor, begin: bool) -> Option<Vec<u32>> {
        let _ = (cp, begin);
        None
    }
}

pub struct CommandProcessor {
    pub name: String,
    /// When this CP last queued a label write another queue was waiting for
    /// (SOTC_PERF: the work between it and this CP's next blocking wait,
    /// `CHAIN_GAPS`).
    last_label_queued: Option<Instant>,
    /// Report activity to the GPU stall watchdog (graphics queue only).
    pub watch: bool,
    /// Compute virtual queue id (0 = graphics), for the stall watchdog.
    pub queue: usize,
    /// End-of-pipe writes/interrupts not yet handed to the renderer (see `commit`).
    pending: Vec<EopAction>,
    pub regs: Regs,
    pub ce_ram: Vec<u32>,
    /// The constant RAM as a snapshot holds it, while it is unchanged since:
    /// 48 KiB not copied for each of a parallel run's states.
    ce_snap: Option<std::sync::Arc<Vec<u32>>>,
    /// The command processor stepping parallel runs' register state
    /// (`par_plan`), kept for the next run.
    plan_scan: Option<Box<CommandProcessor>>,
    pub ce_count: u64,
    pub de_count: u64,
    /// Let the next draw/constant engine counter wait pass (it cannot be
    /// satisfied within the submission).
    skip_de_wait: bool,
    skip_ce_wait: bool,
    /// Address and engine of the packet being executed (diagnostics).
    cur_packet: (u64, bool),
    /// The draw within a multi-draw packet being executed (`command_pos`).
    multi_k: u32,
    /// A multi-draw packet to resume at a later draw (its address, the
    /// draw): a recording worker stopped in it after emitting the draws
    /// before (`gpu::par`).
    pub multi_skip: (u64, u32),
    /// A resumable queue's memory wait not met (`timeline`): its packet,
    /// when it first was not, the label.
    tl_blocked: Option<(u64, i64, u64)>,
    /// Draw-engine packets executed since it was last cleared (the
    /// submission's progress, `prepahead::progress`).
    pub de_packets: u64,
    pub index_base: u64,
    pub index_type: u32,
    pub index_size: u32,
    /// Indices the current indexed draw may fetch (its packet's MAX_SIZE,
    /// counted from the draw's first index; u32::MAX = no limit): beyond it
    /// the VGT fetches index 0 instead of reading past the buffer.
    pub draw_index_valid: u32,
    pub num_instances: u32,
    pub indirect_base: u64,
    pub stats: Stats,
    pub markers: Vec<String>,
    /// Popped markers' strings, reused by later pushes (no allocation per
    /// marker: the title pushes hundreds a frame).
    spare_markers: Vec<String>,
    pub trace: bool,
    /// Dry run (`prepahead`): registers, indirect buffers, constant RAM and
    /// the draw/dispatch hooks only; memory writes go to `Hooks::dry_write`.
    pub dry: bool,
    /// Resumable (the compute queues, `super::advance`): a memory wait that
    /// is not met makes `step` return Blocked without advancing the stream,
    /// instead of waiting inside it.
    pub nonblocking: bool,
    /// Synchronizing packets since this CP's last dispatch, and those before
    /// the dispatch being executed (`SYNC_*` bits; SOTC_PERF).
    pub sync_seen: u8,
    pub last_sync: u8,
    /// Packets executed that may touch memory, wait or synchronize: all but
    /// register writes, draws, markers, cache events and acquires (`tune
    /// follow`: a draw that only changed user data since the previous one,
    /// with none of these in between, takes that draw's prepared stages).
    pub impure: u64,
    /// The opcode of the last such packet (SOTC_PERF: `FOLLOW_IMPURE`).
    pub last_impure: u32,
    /// Where the last run the census scanned ends (`run_census`; class 2's
    /// apart).
    census_end: u64,
    census_end2: u64,
    census_end3: u64,
    census_end4: u64,
    /// The parallel run under way (`gpu::par`), and the last run considered
    /// for one ([start, end)).
    par: Option<Box<ParRun>>,
    par_seen: (u64, u64),
    /// `tune par_adapt`: runs planned this frame, and how each place in the
    /// frame was divided last.
    par_run_no: usize,
    par_shares: Vec<RunShares>,
}

/// How a run of the frame was divided last time (`tune par_adapt`): frames
/// repeat, and chunks of equal bytes do not take equal time: a material change
/// costs more than its bytes, and the graphics CP's chunk carries the compute
/// queues' slices -- in the Shrine runs took 26 ms a frame where balanced
/// chunks would have taken 22.5, at colossus 15 31 against 26.5.
#[derive(Clone, Copy, Default)]
struct RunShares {
    /// The run's commands and workers: another run in this place starts anew.
    n: u32,
    k: u8,
    /// Each chunk's part of the run, by the measure `par_plan` divides.
    share: [f32; 9],
}

/// A parallel run of the graphics CP (`gpu::par`): chunk i covers [bounds[i],
/// bounds[i+1]); chunk 0 is the graphics CP's own, chunk i > 0 worker i-1's.
pub struct ParRun {
    bounds: Vec<u64>,
    /// The next chunk to collect.
    next: usize,
    /// Each worker chunk's planned start state (checked at its collection
    /// against the exact end state of the chunk before it).
    starts: Vec<Box<CpSnap>>,
    /// The image write ticks' base: chunk i's range starts at base + i *
    /// `render::CHUNK_TICKS` (`render::write_tick`).
    tick_base: u64,
    /// `tune par_serial`: the worker chunks not handed out yet (each at its
    /// start).
    pending: Vec<Option<super::par::Job>>,
    /// The time this CP waited for the workers' chunks at their collection
    /// (ns; `par::note_main_wait`).
    waited: u64,
    /// `tune par_adapt`: the run's place in the frame, the division it was
    /// given, when it began, what each chunk took (ns; 0: not measured).
    run_no: usize,
    shares: RunShares,
    began: Instant,
    took: [u64; 9],
}

/// Registers whose values differ between two states (file, index): the
/// context, SH, uconfig and config files; the draw state's fields as file
/// 'd'.
fn snap_diff(a: &CpSnap, b: &CpSnap) -> Vec<(char, usize)> {
    let mut d = Vec::new();
    for (f, x, y) in [('c', &a.regs.ctx, &b.regs.ctx), ('s', &a.regs.sh, &b.regs.sh), ('u', &a.regs.uconfig, &b.regs.uconfig), ('g', &a.regs.config, &b.regs.config)] {
        d.extend(x.iter().zip(y.iter()).enumerate().filter(|(_, (p, q))| p != q).map(|(i, _)| (f, i)));
    }
    if a.index != b.index {
        d.push(('d', 0));
    }
    if a.num_instances != b.num_instances {
        d.push(('d', 1));
    }
    if a.indirect_base != b.indirect_base {
        d.push(('d', 2));
    }
    d
}

/// Worker chunks whose planned start state differed from the exact one
/// (`par_collect`), and the first such differences logged.
pub static PAR_START_MISMATCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draw and dispatch packets: the commands a parallel run is made of.
fn is_command(opcode: u32) -> bool {
    matches!(
        opcode,
        op::DRAW_INDEX_2
            | op::DRAW_INDEX_AUTO
            | op::DRAW_INDEX_OFFSET_2
            | op::DRAW_INDEX_MULTI_AUTO
            | op::DRAW_INDIRECT
            | op::DRAW_INDEX_INDIRECT
            | op::DRAW_INDIRECT_MULTI
            | op::DRAW_INDEX_INDIRECT_MULTI
            | op::DRAW_INDEX_INDIRECT_COUNT_MULTI
            | op::DISPATCH_DIRECT
            | op::DISPATCH_INDIRECT
    )
}

/// Packets a parallel run passes: register state only (a chunk's command
/// processor applies them from the run's start state).
fn is_state(opcode: u32) -> bool {
    matches!(
        opcode,
        op::SET_CONTEXT_REG
            | op::SET_SH_REG
            | op::SET_UCONFIG_REG
            | op::SET_CONFIG_REG
            | op::INDEX_TYPE
            | op::INDEX_BASE
            | op::INDEX_BUFFER_SIZE
            | op::NUM_INSTANCES
            | op::SET_BASE
            | op::DRAW_PREAMBLE
            | op::CONTEXT_CONTROL
    )
}

/// The census of parallel runs (while a frame is replayed, or `tune
/// par_census`), by class -- the graphics CP [0], the compute queues' CPs
/// [1], those again with end-of-pipe label writes passed [2], and with those,
/// events, cache actions and waits met by a label the run wrote passed [3],
/// the graphics CP's with all of those passed [4] (what-if: what its runs
/// would be if the workers took such packets inside their chunks):
/// runs of commands between packets other than register state and markers,
/// by length, and what ends them.
pub static CENSUS_RUNS: [[std::sync::atomic::AtomicU64; 6]; 5] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 6] }; 5];
pub static CENSUS_CMDS: [[std::sync::atomic::AtomicU64; 6]; 5] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 6] }; 5];
/// Run ends by packet (opcode, or 0x100 + EVENT_WRITE's event type, 0x200
/// the end of the command buffer, 0x300 + a private marker's tag low byte):
/// (runs, commands before).
pub static CENSUS_ENDS: [parking_lot::Mutex<Option<std::collections::BTreeMap<u32, (u64, u64)>>>; 5] = [const { parking_lot::Mutex::new(None) }; 5];
/// DMA_DATA packets into register space the census passed (classes 2 and 3:
/// and end-of-pipe label writes).
pub static CENSUS_DMA_REG: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
/// Classes 3 and 4's passed packets: events, cache actions, waits met by the
/// run's own label writes, waits on registers.
pub static CENSUS_PASSED: [[std::sync::atomic::AtomicU64; 4]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 4] }; 2];
/// Length buckets: 1, 2-15, 16-63, 64-127, 128-255, 256+.
const CENSUS_BUCKETS: [&str; 6] = ["1", "2-15", "16-63", "64-127", "128-255", "256+"];

fn census_on() -> bool {
    super::replay::replaying() || crate::tune::get(crate::tune::PAR_CENSUS) != 0
}

/// Scans the run from the command at `from` to the first packet that is
/// neither a command nor register state or a marker, within its command
/// buffer [.., end): counts it by length and end in census class `class`
/// (`CENSUS_RUNS`), returns where it ends.
fn run_census(s: &Stream, from: u64, end: u64, class: usize) -> u64 {
    let mut c = from;
    let mut n = 0u64;
    // (Class 3: the label values the run wrote so far.)
    let mut labels: Vec<(u64, u32)> = Vec::new();
    let why = loop {
        if c + 4 > end {
            break 0x200;
        }
        let h = s.word(c);
        match h >> 30 {
            0 => {
                c += 4 + (((h >> 16) & 0x3FFF) as u64 + 1) * 4;
                continue;
            }
            2 => {
                c += 4;
                continue;
            }
            3 => {}
            _ => break 0x201,
        }
        let count = ((h >> 16) & 0x3FFF) as u64 + 1;
        let opc = (h >> 8) & 0xFF;
        let next = c + 4 + count * 4;
        if next > end {
            break 0x200;
        }
        if is_command(opc) {
            n += 1;
        } else if opc == op::DMA_DATA && count >= 6 {
            // (Into register space: the title's shader-code prefetches into
            // one register -- ~1,450 a Shrine frame, source through L2,
            // `dma_data` writes the register alone -- and register loads from
            // memory: state, read from memory where a chunk starts. Memory to
            // memory ends a run.)
            let (w0, w5) = (s.word(c + 4), s.word(c + 4 + 5 * 4));
            if w5 & (1 << 27) == 0 {
                break 0x400 + (((w0 >> 29) & 3) << 2 | (w0 >> 20) & 3);
            }
            CENSUS_DMA_REG[class].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else if opc == op::NOP {
            let tag = if count >= 1 { s.word(c + 4) } else { 0 };
            if !matches!(tag, pm4::marker::PUSH | pm4::marker::POP | pm4::marker::SET) && tag >> 16 == 0x4242 {
                break 0x300 + (tag & 0xFF);
            }
        } else if class >= 3 && matches!(opc, op::EVENT_WRITE | op::ACQUIRE_MEM) {
            CENSUS_PASSED[class - 3][if opc == op::EVENT_WRITE { 0 } else { 1 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else if opc == op::EVENT_WRITE {
            break 0x100 + (s.word(c + 4) & 0x3F);
        } else if class >= 2 && matches!(opc, op::RELEASE_MEM | op::EVENT_WRITE_EOP | op::EVENT_WRITE_EOS) {
            CENSUS_DMA_REG[class].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // (The value written, when the packet names one: data_sel 1/2.)
            let w = |i: u64| s.word(c + 4 + 4 * i);
            let (addr, sel, lo) = match opc {
                op::RELEASE_MEM if count >= 6 => ((w(2) as u64) | ((w(3) as u64) << 32), (w(1) >> 29) & 7, w(4)),
                op::EVENT_WRITE_EOP if count >= 5 => ((w(1) as u64) | ((w(2) as u64 & 0xFFFF) << 32), (w(2) >> 29) & 7, w(3)),
                op::EVENT_WRITE_EOS if count >= 4 && (w(2) >> 29) & 7 == 2 => ((w(1) as u64) | ((w(2) as u64 & 0xFFFF) << 32), 1, w(3)),
                _ => (0, 0, 0),
            };
            if class >= 3 && matches!(sel, 1 | 2) {
                labels.retain(|l| l.0 != addr & !3);
                labels.push((addr & !3, lo));
            }
        } else if class >= 3 && opc == op::WAIT_REG_MEM && count >= 5 {
            let w = |i: u64| s.word(c + 4 + 4 * i);
            let (b0, addr, reference, mask) = (w(0), (w(1) as u64 & !3) | ((w(2) as u64 & 0xFFFF) << 32), w(3), w(4));
            if b0 & (1 << 4) == 0 {
                CENSUS_PASSED[class - 3][3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                let met = labels.iter().find(|l| l.0 == addr).is_some_and(|l| {
                    let v = l.1 & mask;
                    match b0 & 7 {
                        0 => true,
                        1 => v < reference,
                        2 => v <= reference,
                        3 => v == reference,
                        4 => v != reference,
                        5 => v >= reference,
                        6 => v > reference,
                        _ => true,
                    }
                });
                if !met {
                    // (Whether the label is one the run wrote, met or not.)
                    break if labels.iter().any(|l| l.0 == addr) { 0x500 } else { 0x501 };
                }
                CENSUS_PASSED[class - 3][2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        } else if !is_state(opc) {
            break opc;
        }
        c = next;
    };
    let b = match n {
        0 | 1 => 0,
        2..=15 => 1,
        16..=63 => 2,
        64..=127 => 3,
        128..=255 => 4,
        _ => 5,
    };
    CENSUS_RUNS[class][b].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    CENSUS_CMDS[class][b].fetch_add(n.max(1), std::sync::atomic::Ordering::Relaxed);
    let mut g = CENSUS_ENDS[class].lock();
    let e = g.get_or_insert_with(Default::default).entry(why).or_default();
    e.0 += 1;
    e.1 += n.max(1);
    c
}

/// Census class `class`'s counts so far as a log line (`CENSUS_RUNS`), and
/// its counts reset.
pub fn census_report(class: usize) -> String {
    let runs: Vec<u64> = CENSUS_RUNS[class].iter().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed)).collect();
    let cmds: Vec<u64> = CENSUS_CMDS[class].iter().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed)).collect();
    let total: u64 = cmds.iter().sum();
    let ends = CENSUS_ENDS[class].lock().take().unwrap_or_default();
    let mut ends: Vec<(u32, (u64, u64))> = ends.into_iter().collect();
    ends.sort_by(|a, b| b.1.1.cmp(&a.1.1));
    let name = |w: u32| match w {
        0x200 => "buffer end".to_string(),
        0x201 => "bad packet".to_string(),
        0x100..=0x1FF => format!("EVENT_WRITE {:#x}", w - 0x100),
        0x300..=0x3FF => format!("marker {:#x}", w - 0x300),
        0x400..=0x40F => format!("DMA_DATA to memory (src_sel {}, dst_sel {})", (w - 0x400) >> 2, (w - 0x400) & 3),
        0x500 => "a wait on a label the run wrote, not met by it".to_string(),
        0x501 => "a wait on another label".to_string(),
        o => format!("op {o:#04x}"),
    };
    let b: Vec<String> = (0..6).map(|i| format!("{} {} runs {} cmds ({:.0}%)", CENSUS_BUCKETS[i], runs[i], cmds[i], 100.0 * cmds[i] as f64 / total.max(1) as f64)).collect();
    let e: Vec<String> = ends.iter().take(12).map(|(w, (r, c))| format!("{} {r} runs / {c} cmds", name(*w))).collect();
    let dma = CENSUS_DMA_REG[class].swap(0, std::sync::atomic::Ordering::Relaxed);
    let who = ["graphics CP", "compute queues' CPs", "compute queues' CPs, end-of-pipe label writes passed", "compute queues' CPs, label writes, events, cache actions and waits on the run's own labels passed", "graphics CP, label writes, events, cache actions and waits on the run's own labels passed (what-if)"][class.min(4)];
    let passed = if class >= 3 {
        let p: Vec<u64> = CENSUS_PASSED[class - 3].iter().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed)).collect();
        format!("; passed: events {}, cache actions {}, waits on own labels {}, waits on registers {}", p[0], p[1], p[2], p[3])
    } else {
        String::new()
    };
    format!("parallel-run census ({who}): {total} commands; by run length: {}; runs end at: {}; DMA_DATA into registers passed: {dma}{passed}", b.join(", "), e.join(", "))
}

/// Hooks of the planner's state scan (`par_plan`): register state only.
pub(super) struct PlanHooks;

impl Hooks for PlanHooks {
    fn draw(&mut self, _cp: &CommandProcessor, _kind: &'static str, _count: u32, _index_addr: u64) {}
    fn dispatch(&mut self, _cp: &CommandProcessor, _x: u32, _y: u32, _z: u32) {}
    fn flush(&mut self, _cp: &CommandProcessor) {}
    fn commit(&mut self, _cp: &CommandProcessor, _actions: Vec<EopAction>) {}
    fn sync_range(&mut self, _cp: &CommandProcessor, _addr: u64, _len: u64) {}
}

/// The run from the command at `from` (as `run_census` scans it): where each
/// command's packet ends, where the run ends, and whether it ends at its
/// command buffer's end (not planned: the stream leaves the buffer there).
fn run_commands(s: &Stream, from: u64, end: u64) -> (Vec<u64>, u64, bool) {
    let mut c = from;
    let mut after = Vec::new();
    let mut at_end = false;
    loop {
        if c + 4 > end {
            at_end = true;
            break;
        }
        let h = s.word(c);
        match h >> 30 {
            0 => {
                c += 4 + (((h >> 16) & 0x3FFF) as u64 + 1) * 4;
                continue;
            }
            2 => {
                c += 4;
                continue;
            }
            3 => {}
            _ => break,
        }
        let count = ((h >> 16) & 0x3FFF) as u64 + 1;
        let opc = (h >> 8) & 0xFF;
        let next = c + 4 + count * 4;
        if next > end {
            at_end = true;
            break;
        }
        if is_command(opc) {
            // (Dispatches end a parallel run, `tune par_dispatches` 0: they
            // write what later commands read -- a worker records those
            // before the GPU or this CP wrote them.)
            if matches!(opc, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT) && crate::tune::get(crate::tune::PAR_DISPATCHES) == 0 && !after.is_empty() {
                break;
            }
            after.push(next);
        } else if opc == op::DMA_DATA && count >= 6 {
            if s.word(c + 4 + 5 * 4) & (1 << 27) == 0 {
                break;
            }
        } else if opc == op::NOP {
            let tag = s.word(c + 4);
            if !matches!(tag, pm4::marker::PUSH | pm4::marker::POP | pm4::marker::SET) && tag >> 16 == 0x4242 {
                break;
            }
        } else if !is_state(opc)
            && !(opc == op::SET_PREDICATION && crate::tune::get(crate::tune::PAR_PRED) != 0)
            // (`tune par_eop`: queued by the chunk's recorder, submitted with
            // its batch after the chunk's work -- `par::worker`.)
            && !(matches!(opc, op::EVENT_WRITE_EOP | op::RELEASE_MEM) && crate::tune::get(crate::tune::PAR_EOP) != 0)
        {
            break;
        }
        c = next;
    }
    (after, c, at_end)
}

/// `tune par_breaks`: per packet that ended a run (opcode; NOPs with their
/// tag; 0x10000: the stream's end): runs, their commands, commands in runs
/// too short to split.
static RUN_BREAKS: parking_lot::Mutex<Option<std::collections::BTreeMap<u64, (u64, u64, u64)>>> = parking_lot::Mutex::new(None);

fn note_run_break(s: &Stream, at: u64, at_end: bool, n: u64) {
    let key = if at_end {
        0x10000
    } else {
        let h = s.word(at);
        let opc = ((h >> 8) & 0xFF) as u64;
        if h >> 30 != 3 {
            0x20000
        } else if opc == op::NOP as u64 {
            0x30000 | (s.word(at + 4) as u64 >> 16 & 0xFFFF) << 20
        } else if opc == op::EVENT_WRITE as u64 {
            0x40000 | (s.word(at + 4) as u64 & 0x3F) << 20
        } else {
            opc
        }
    };
    let short = n < crate::tune::get(crate::tune::PAR_MIN).max(2) as u64;
    let mut g = RUN_BREAKS.lock();
    let e = g.get_or_insert_with(Default::default).entry(key).or_default();
    e.0 += 1;
    e.1 += n;
    if short {
        e.2 += n;
    }
}

/// The report of `tune par_breaks` since the last one.
pub fn run_breaks_report() -> Option<String> {
    let m = RUN_BREAKS.lock().take()?;
    let mut v: Vec<(u64, (u64, u64, u64))> = m.into_iter().collect();
    v.sort_by_key(|e| std::cmp::Reverse(e.1.2));
    let total: u64 = v.iter().map(|e| e.1.1).sum();
    let short: u64 = v.iter().map(|e| e.1.2).sum();
    let top: Vec<String> = v.iter().take(14).map(|&(k, (r, c, sh))| format!("{k:#x}: {r} runs, {c} commands, {sh} in short ones")).collect();
    Some(format!("what ended the graphics queue's runs/s: {total} commands, {short} in runs too short to split; {}", top.join("; ")))
}

/// `tune repeat_stat`: how much of the graphics queue's run commands repeat
/// earlier frames', hashing each command's packets (state and draw): the
/// counts by how many frames ago the same bytes came last, and with the user
/// data's values left out. 0 commands, 1-3 the same bytes 1-3 frames ago, 4
/// older, 5 new, 6 structure seen within 3 frames, 7 in streaks of 16 or more
/// repeating commands, 8 the same bytes earlier in the same frame, 9 in whole
/// runs seen 1-2 frames ago, 10 in chunks (cut by content, ~16 commands each)
/// seen 1-2 frames ago, 11 runs, 12 chunks.
pub static REPEAT_STATS: [std::sync::atomic::AtomicU64; 13] = [const { std::sync::atomic::AtomicU64::new(0) }; 13];
static REPEAT_SEEN: parking_lot::Mutex<Option<(FastSeen, FastSeen)>> = parking_lot::Mutex::new(None);
type FastSeen = std::collections::HashMap<u64, u64>;

fn repeat_note(s: &Stream, from: u64, after: &[u64]) {
    use std::sync::atomic::Ordering::Relaxed;
    let frame = super::FRAMES.load(Relaxed) as u64;
    let mut g = REPEAT_SEEN.lock();
    let (bytes, shape) = g.get_or_insert_with(Default::default);
    if bytes.len() > 1 << 22 {
        bytes.clear();
        shape.clear();
    }
    let mut prev = from;
    let mut streak = 0u64;
    let (mut run_hash, mut chunk_hash, mut chunk_n) = (0u64, 0u64, 0u64);
    let seen = |m: &mut FastSeen, h: u64| m.insert(h ^ 0x5151, frame).is_some_and(|f| (1..=2).contains(&frame.saturating_sub(f)));
    for &end in after {
        let (mut h1, mut h2) = (0xcbf2_9ce4_8422_2325u64, 0xcbf2_9ce4_8422_2325u64);
        let mix = |h: &mut u64, w: u32| {
            *h ^= w as u64;
            *h = h.wrapping_mul(0x0000_0100_0000_01B3);
        };
        let mut c = prev;
        while c < end {
            let hd = s.word(c);
            mix(&mut h1, hd);
            mix(&mut h2, hd);
            let (n, opc) = if hd >> 30 == 3 { (((hd >> 16) & 0x3FFF) as u64 + 1, (hd >> 8) & 0xFF) } else if hd >> 30 == 0 { (((hd >> 16) & 0x3FFF) as u64 + 1, 0) } else { (0, 0) };
            for k in 0..n {
                let w = s.word(c + 4 + k * 4);
                mix(&mut h1, w);
                if opc != op::SET_SH_REG || k == 0 {
                    mix(&mut h2, w);
                }
            }
            c += 4 + n * 4;
        }
        prev = end;
        REPEAT_STATS[0].fetch_add(1, Relaxed);
        let last = bytes.insert(h1, frame);
        let age = last.map(|f| frame.saturating_sub(f));
        let slot = match age {
            Some(0) => 8,
            Some(1) => 1,
            Some(2) => 2,
            Some(3) => 3,
            Some(_) => 4,
            None => 5,
        };
        REPEAT_STATS[slot].fetch_add(1, Relaxed);
        if shape.insert(h2, frame).is_some_and(|f| frame.saturating_sub(f) <= 3) {
            REPEAT_STATS[6].fetch_add(1, Relaxed);
        }
        run_hash = run_hash.rotate_left(7) ^ h1;
        chunk_hash = chunk_hash.rotate_left(7) ^ h1;
        chunk_n += 1;
        if h1 >> 60 == 0 {
            REPEAT_STATS[12].fetch_add(1, Relaxed);
            if seen(bytes, chunk_hash) {
                REPEAT_STATS[10].fetch_add(chunk_n, Relaxed);
            }
            (chunk_hash, chunk_n) = (0, 0);
        }
        if slot <= 3 || slot == 8 {
            streak += 1;
        } else {
            if streak >= 16 {
                REPEAT_STATS[7].fetch_add(streak, Relaxed);
            }
            streak = 0;
        }
    }
    if streak >= 16 {
        REPEAT_STATS[7].fetch_add(streak, Relaxed);
    }
    if chunk_n != 0 && seen(bytes, chunk_hash) {
        REPEAT_STATS[10].fetch_add(chunk_n, Relaxed);
    }
    REPEAT_STATS[11].fetch_add(1, Relaxed);
    if seen(bytes, run_hash) {
        REPEAT_STATS[9].fetch_add(after.len() as u64, Relaxed);
    }
}

/// Parallel runs planned and chunks stopped (`gpu::par`; SOTC_PERF and the
/// replay's summary): runs, chunks handed out, chunks stopped, commands the
/// workers recorded.
pub static PAR_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// The same chunks handed out and stopped, for SOTC_PERF's per-second line
/// (`PAR_STATS` is the replay's).
pub static PAR_SECOND: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Parallel runs met since the replayed frame's start (reset where an
/// iteration restores the graphics CP's state; `tune par_runs`), and the
/// runs logged this replay (a mask by that index).
pub static PAR_RUN_INDEX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PAR_RUN_LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl CommandProcessor {
    /// At a command outside runs considered (graphics CP, `gpu::par`): the
    /// run from it; long enough, split into chunks whose start states a
    /// scratch command processor finds by stepping the run's register state,
    /// the chunks after the first handed to the workers.
    fn par_plan(&mut self, s: &Stream, from: u64, end: u64, hooks: &mut dyn Hooks) {
        let (after, run_end, at_end) = run_commands(s, from, end);
        self.par_seen = (from, run_end.max(from + 4));
        if crate::tune::get(crate::tune::PAR_BREAKS) != 0 {
            note_run_break(s, run_end, at_end, after.len() as u64);
        }
        if crate::tune::get(crate::tune::REPEAT_STAT) != 0 {
            repeat_note(s, from, &after);
        }
        let n = after.len();
        let k = super::par::workers().min(n / 32);
        if at_end || n < crate::tune::get(crate::tune::PAR_MIN).max(2) as usize || k == 0 {
            return;
        }
        let k = super::par::ready(k);
        if k == 0 {
            return;
        }
        let idx = PAR_RUN_INDEX.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if idx < 64 && PAR_RUN_LOGGED.fetch_or(1 << idx, std::sync::atomic::Ordering::Relaxed) & (1 << idx) == 0 {
            crate::info!("par: run {idx} at {from:#x}: {n} commands, markers {:?}", self.markers);
        }
        let mask = crate::tune::get(crate::tune::PAR_RUNS);
        if mask != -1 && (idx >= 63 || mask >> idx & 1 == 0) {
            return;
        }
        // (Chunks of equal command counts, this CP's weighted against a
        // worker's -- `par::main_weight`; a chunk starts after the last
        // command of the one before.)
        let w = super::par::main_weight();
        let run_no = self.par_run_no;
        self.par_run_no += 1;
        let mut shares = RunShares { n: n as u32, k: k as u8, share: [0.0; 9] };
        for (j, s) in shares.share.iter_mut().enumerate().take(k + 1) {
            *s = ((if j == 0 { w } else { 1.0 }) / (w + k as f64)) as f32;
        }
        if crate::tune::get(crate::tune::PAR_ADAPT) != 0 {
            if let Some(h) = self.par_shares.get(run_no).filter(|h| h.k == k as u8 && (h.n as i64 - n as i64).abs() * 4 <= n as i64) {
                shares.share = h.share;
            }
        }
        let mut bounds = vec![from];
        // (`tune par_bytes`: by the command stream's bytes -- a material
        // change writes many registers and takes many times a repeated
        // draw's time, so equal counts left one chunk far behind -- plus
        // that many bytes for each command.)
        let per_cmd = crate::tune::get(crate::tune::PAR_BYTES);
        if per_cmd >= 0 {
            let total = (run_end - from) as f64 + (per_cmd as u64 * n as u64) as f64;
            let mut j = 1usize;
            let target = |j: usize| total * shares.share[..j].iter().sum::<f32>() as f64;
            for (i, &a) in after.iter().enumerate() {
                let done = (a - from) as f64 + (per_cmd as u64 * (i as u64 + 1)) as f64;
                if j <= k && done >= target(j) && n - (i + 1) >= k + 1 - j {
                    bounds.push(a);
                    j += 1;
                }
            }
            if j <= k {
                return;
            }
        } else {
            let n0 = ((n as f64 * w / (w + k as f64)).round() as usize).clamp(1, n - k);
            let per = (n - n0) / k;
            for j in 1..=k {
                bounds.push(after[n0 + (j - 1) * per - 1]);
            }
        }
        bounds.push(run_end);
        if bounds.windows(2).any(|w| w[0] >= w[1]) {
            return;
        }
        // (The chunks' start states: the run's register writes stepped -- by
        // each worker up to its chunk, `tune par_scan` 1, while this CP records
        // its own: here they were ~6% of this thread, ahead of all recording.)
        let worker_scan = crate::tune::get(crate::tune::PAR_SCAN) != 0 && crate::tune::get(crate::tune::PAR_CHECK) == 0;
        let mut starts = Vec::with_capacity(k);
        if worker_scan {
            let here = Box::new(self.snapshot());
            for _ in 0..k {
                starts.push(here.clone());
            }
        } else {
            let mut scan = self.plan_scan.take().unwrap_or_else(|| Box::new(CommandProcessor::new("gfx-plan")));
            // (End-of-pipe writes an earlier scan queued: nothing's to submit.)
            let _ = scan.take_pending();
            let here = self.snapshot();
            scan.restore(&here);
            drop(here);
            let mut plan_hooks = PlanHooks;
            let mut st = Stream::new(from, ((bounds[k] - from) / 4) as u32);
            for &b in &bounds[1..=k] {
                if !scan.scan_to(&mut st, b, Engine::Draw, &mut plan_hooks) {
                    self.plan_scan = Some(scan);
                    return;
                }
                starts.push(Box::new(scan.snapshot()));
            }
            self.plan_scan = Some(scan);
        }
        // (This CP's recorded work to the GPU first: in flight, every
        // renderer's checks see its writes -- an open batch's only its own
        // renderer's, so a worker's indirect draw read arguments the GPU had
        // yet to write: wrong instances drawn, `replay .. cmp`.)
        self.commit(hooks);
        super::render::submit_open(0);
        super::render::set_par_running(true);
        super::prepahead::note_worker_chunks(bounds[1], *bounds.last().unwrap());
        let kept: Vec<Box<CpSnap>> = if crate::tune::get(crate::tune::PAR_CHECK) != 0 { starts.iter().cloned().collect() } else { Vec::new() };
        let tick_base = super::render::write_tick_base();
        let serial = crate::tune::get(crate::tune::PAR_SERIAL) != 0;
        let mut pending = Vec::new();
        for (j, start) in starts.into_iter().enumerate() {
            let tick = tick_base + (j as u64 + 1) * super::render::CHUNK_TICKS;
            let job = super::par::Job { from: bounds[j + 1], to: bounds[j + 2], start, scan_from: if worker_scan { Some(from) } else { None }, tick, last: j + 3 == bounds.len() };
            if serial {
                pending.push(Some(job));
                continue;
            }
            if !super::par::start(j, job) {
                // (No worker: this CP records the rest.)
                bounds.truncate(j + 1);
                bounds.push(run_end);
                break;
            }
        }
        if bounds.len() == 2 {
            super::render::set_par_running(false);
            return;
        }
        PAR_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        PAR_STATS[1].fetch_add(bounds.len() as u64 - 2, std::sync::atomic::Ordering::Relaxed);
        PAR_SECOND[0].fetch_add(bounds.len() as u64 - 2, std::sync::atomic::Ordering::Relaxed);
        self.par = Some(Box::new(ParRun { bounds, next: 1, starts: kept, tick_base, pending, waited: 0, run_no, shares, began: Instant::now(), took: [0; 9] }));
    }

    /// Steps the state over the packets of `s` up to `to`, as `step` with
    /// `PlanHooks` does, register writes and register loads from memory -- most
    /// of the packets -- without `step`'s work per packet: a worker's way to
    /// its chunk took up to 0.5 ms of a run, 2.9 ms of the Shrine's frame,
    /// while the CP waited at the chunks' collection (STATUS gap 7). False when
    /// a step does not go on. (`tune par_check` compares the states it gives.)
    pub(super) fn scan_to(&mut self, s: &mut Stream, to: u64, engine: Engine, hooks: &mut PlanHooks) -> bool {
        let fast = crate::tune::get(crate::tune::PAR_FAST_SCAN) != 0;
        let mut body = [0u32; 128];
        while s.position() < to {
            let cur = s.position();
            let h = s.word(cur);
            if fast && h >> 30 == 3 && h & 1 == 0 {
                let count = (((h >> 16) & 0x3FFF) + 1) as usize;
                let opc = (h >> 8) & 0xFF;
                let next = cur + 4 + count as u64 * 4;
                let known = match opc {
                    op::SET_CONTEXT_REG | op::SET_SH_REG | op::SET_UCONFIG_REG | op::SET_CONFIG_REG | op::NOP | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_2 | op::DRAW_INDEX_OFFSET_2 => true,
                    op::INDEX_TYPE | op::INDEX_BASE | op::INDEX_BUFFER_SIZE | op::NUM_INSTANCES | op::SET_BASE | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT => true,
                    op::DMA_DATA => count >= 6 && s.word(cur + 4 + 5 * 4) & (1 << 27) != 0 && (s.word(cur + 4) >> 29) & 3 == 0,
                    _ => false,
                };
                if known && next <= to && count <= body.len() {
                    for (i, w) in body[..count].iter_mut().enumerate() {
                        *w = s.word(cur + 4 + i as u64 * 4);
                    }
                    let b = &body[..count];
                    match opc {
                        op::SET_CONTEXT_REG => self.set_regs(pm4::CONTEXT_REG_BASE, b),
                        op::SET_SH_REG => self.set_regs(pm4::SH_REG_BASE, b),
                        op::SET_UCONFIG_REG => self.set_regs(pm4::UCONFIG_REG_BASE, b),
                        op::SET_CONFIG_REG => self.set_regs(pm4::CONFIG_REG_BASE, b),
                        op::DMA_DATA => self.dma_data(b),
                        op::NOP => self.nop(b),
                        op::INDEX_TYPE => self.index_type = b[0] & 3,
                        op::INDEX_BASE => self.index_base = (b[0] as u64 & !1) | ((b[1] as u64 & 0xFFFF) << 32),
                        op::INDEX_BUFFER_SIZE => self.index_size = b[0],
                        op::NUM_INSTANCES => self.num_instances = b[0].max(1),
                        op::SET_BASE if b[0] & 0xF == 1 => self.indirect_base = (b[1] as u64 & !7) | ((b[2] as u64 & 0xFFFF) << 32),
                        op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT => self.draw_indirect(hooks, self.indirect_base + b[0] as u64, opc == op::DRAW_INDEX_INDIRECT, b[1] & 0xFFFF, b[2] & 0xFFFF),
                        // (Direct draws change no state.)
                        _ => {}
                    }
                    s.set_cur(next);
                    continue;
                }
            }
            if !matches!(self.step(s, engine, hooks), Step::Ok) {
                return false;
            }
        }
        s.position() == to
    }

    /// A run collected: its chunks' shares for the same place in the next
    /// frame, each moved halfway (by the square root of its ratio) towards
    /// what would have made them equal.
    fn par_adapt(&mut self, r: &ParRun) {
        let k = r.shares.k as usize;
        let t = &r.took[..=k];
        if crate::tune::get(crate::tune::PAR_ADAPT) == 0 || t.iter().any(|&x| x == 0) {
            return;
        }
        let mean = t.iter().sum::<u64>() as f32 / (k + 1) as f32;
        let mut s = r.shares;
        for j in 0..=k {
            s.share[j] = (s.share[j] * (mean / t[j] as f32).sqrt()).clamp(0.08, 0.8);
        }
        let sum: f32 = s.share[..=k].iter().sum();
        for v in &mut s.share[..=k] {
            *v /= sum;
        }
        if self.par_shares.len() <= r.run_no {
            self.par_shares.resize(r.run_no + 1, RunShares::default());
        }
        self.par_shares[r.run_no] = s;
    }

    /// A new frame: runs count from its first again (`tune par_adapt`).
    pub fn par_new_frame(&mut self) {
        self.par_run_no = 0;
    }

    /// At chunk `next`'s start (graphics CP): this CP's work before it goes
    /// to the GPU, then the chunk's batch, in program order; the chunk's end
    /// state taken over. A chunk its worker stopped is recorded on from the
    /// stop here; a chunk that ran to its end lets the next be collected.
    fn par_collect(&mut self, s: &mut Stream, hooks: &mut dyn Hooks) {
        // (This CP's chunk: done when its first collection comes.)
        if let Some(r) = self.par.as_mut().filter(|r| r.next == 1) {
            r.took[0] = r.began.elapsed().as_nanos() as u64;
        }
        loop {
            let (i, last) = {
                let r = self.par.as_ref().unwrap();
                (r.next, r.bounds.len() - 1)
            };
            if i >= last {
                // (`tune par_merge`: the chunks' batches the recorder holds go
                // now, in a batch of this CP's.)
                super::render::carry_held();
                // (Later image writes newer than every chunk's.)
                let r = self.par.take().unwrap();
                self.par_adapt(&r);
                super::par::note_main_wait(r.waited);
                super::render::raise_write_tick(r.tick_base + r.bounds.len() as u64 * super::render::CHUNK_TICKS);
                super::render::set_par_running(false);
                return;
            }
            self.commit(hooks);
            super::render::submit_open(0);
            // (This CP's state here is the exact one at chunk i's start: it
            // recorded what came before, or took over the end state of the
            // chunk before. `tune par_check`.)
            // (A run planned before `par_check` was switched on kept no start
            // states: nothing to compare -- indexing them aborted the process,
            // run 20261108-122228.)
            if let Some(planned) = (crate::tune::get(crate::tune::PAR_CHECK) != 0).then(|| self.par.as_ref().unwrap().starts.get(i - 1).cloned()).flatten() {
                let exact = self.snapshot();
                let planned = &planned;
                let d = snap_diff(&exact, planned);
                if !d.is_empty() {
                    let n = PAR_START_MISMATCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if n < 16 {
                        let regs: Vec<String> = d.iter().take(12).map(|&(f, i)| format!("{f}{i:#x}")).collect();
                        crate::info!("par: chunk {i}'s planned start state differs from the exact one in {} registers: {}", d.len(), regs.join(" "));
                    }
                }
            }
            // (`tune par_serial` 2, diagnosis: the batch splits alone -- this
            // CP records the chunk.)
            if crate::tune::get(crate::tune::PAR_SERIAL) == 2 {
                self.par.as_mut().unwrap().next += 1;
                return;
            }
            // (`tune par_serial`: the chunk's worker starts now.)
            if let Some(job) = self.par.as_mut().unwrap().pending.get_mut(i - 1).and_then(|j| j.take()) {
                if !super::par::start(i - 1, job) {
                    // (No worker: this CP records the rest.)
                    let r = self.par.take().unwrap();
                    super::render::raise_write_tick(r.tick_base + r.bounds.len() as u64 * super::render::CHUNK_TICKS);
                    super::render::set_par_running(false);
                    return;
                }
            }
            let tl = super::timeline::mark();
            super::render::release_guards(0);
            let tw = std::time::Instant::now();
            let done = super::par::wait_recorded(i - 1);
            self.par.as_mut().unwrap().waited += tw.elapsed().as_nanos() as u64;
            super::par::submit_turn(i - 1);
            super::timeline::end("gpu-gfx", tl, || format!("wait: parallel chunk {i}"));
            // (What this CP records after chunk i -- the rest of a stopped
            // chunk, then up to the next -- is newer than chunk i's writes
            // and older than chunk i+1's.)
            let tb = self.par.as_ref().unwrap().tick_base;
            super::render::raise_write_tick(tb + i as u64 * super::render::CHUNK_TICKS + super::render::CHUNK_TICKS / 2);
            // (Chunks that ran to their end, but for the run's last: the next
            // chunk's state replaces theirs.)
            if let Some(state) = &done.state {
                self.restore(state);
            }
            // (The chunk's packets counted: the dry run's count meets this
            // CP's again, `prepahead::progress`.)
            if crate::tune::get(crate::tune::PREP_PAR_PROGRESS) != 0 {
                self.de_packets += done.de_packets;
            }
            super::render::break_sequence(0);
            PAR_STATS[3].fetch_add(done.commands, std::sync::atomic::Ordering::Relaxed);
            let r = self.par.as_mut().unwrap();
            // (A stopped chunk says nothing of its share.)
            if let Some(t) = r.took.get_mut(i) {
                *t = if done.stopped.is_some() { 0 } else { done.ns };
            }
            r.next += 1;
            match done.stopped {
                Some((p, skip)) => {
                    PAR_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    PAR_SECOND[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    s.set_cur(p);
                    self.multi_skip = if skip > 0 { (p, skip) } else { (0, 0) };
                    return;
                }
                None => {
                    let b = r.bounds[i + 1];
                    s.set_cur(b);
                }
            }
        }
    }
}

/// A command processor's state saved for a replayed frame
/// (`CommandProcessor::snapshot`).
#[derive(Clone)]
pub struct CpSnap {
    regs: Regs,
    ce_ram: std::sync::Arc<Vec<u32>>,
    counts: (u64, u64, bool, bool),
    index: (u64, u32, u32, u32),
    num_instances: u32,
    indirect_base: u64,
    markers: Vec<String>,
}

/// Indirect draws a dry run prepared with implausible arguments (SOTC_PERF).
pub static DRY_IMPLAUSIBLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// The draw this thread's CP is at comes from an indirect draw packet.
    static INDIRECT_DRAW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// That packet's SH registers for the base vertex and start instance
    /// (0: none).
    static INDIRECT_LOCS: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

/// Whether the draw this thread's CP is at comes from an indirect draw
/// packet (`prepahead`).
pub fn indirect_draw() -> bool {
    INDIRECT_DRAW.with(|c| c.get())
}

/// The SH register offsets the indirect draw this thread's CP is at sets
/// from its arguments: base vertex, start instance (0: none).
pub fn indirect_locs() -> (u32, u32) {
    INDIRECT_LOCS.with(|c| c.get())
}

impl CommandProcessor {
    /// Where in its submission the command being executed is: its packet's
    /// address and its draw within a multi-draw packet. A dry run of the
    /// submission meets the same commands at the same positions
    /// (`prepahead::take`).
    pub fn command_pos(&self) -> u64 {
        self.cur_packet.0 << 12 | (self.multi_k as u64 & 0xFFF)
    }
}

fn guest_ok(addr: u64, len: u64) -> bool {
    crate::mem::is_guest(addr, len)
}

unsafe fn rd(addr: u64) -> u32 {
    unsafe { std::ptr::read_volatile(addr as *const u32) }
}

/// Type-3 packets executed per opcode (graphics queue; +256 compute queues).
pub static OPCODES: [std::sync::atomic::AtomicU64; 512] = [const { std::sync::atomic::AtomicU64::new(0) }; 512];

/// Counts a packet in `OPCODES` (graphics CP, else the compute CPs) with a
/// plain increment: a locked one per packet - ~400,000 a second in the
/// Shrine - stalled the CPs (two threads may lose a count to each other).
#[inline]
fn count_opcode(opcode: u32, gfx: bool) {
    let c = &OPCODES[(opcode as usize & 0xFF) | if gfx { 0 } else { 256 }];
    c.store(c.load(std::sync::atomic::Ordering::Relaxed) + 1, std::sync::atomic::Ordering::Relaxed);
}

/// `CommandProcessor::sync_seen` bits: EVENT_WRITE CS_PARTIAL_FLUSH, other
/// EVENT_WRITE events, ACQUIRE_MEM/SURFACE_SYNC, WAIT_REG_MEM, end-of-pipe/
/// shader releases, CP memory writes (WRITE_DATA, COPY_DATA, DMA_DATA), draws.
pub const SYNC_CS_FLUSH: u8 = 1;
pub const SYNC_EVENT: u8 = 2;
pub const SYNC_ACQUIRE: u8 = 4;
pub const SYNC_WAIT: u8 = 8;
pub const SYNC_RELEASE: u8 = 16;
pub const SYNC_CP_WRITE: u8 = 32;
pub const SYNC_DRAW: u8 = 64;

/// Synchronization points of the title's command streams, all queues: label
/// waits once met, ACQUIRE_MEM/SURFACE_SYNC, EVENT_WRITE events. GPU work
/// recorded with no synchronization point after it is unordered with later
/// work on PS4 (the CP does not serialize dispatches): `tune title_sync`.
/// A sequence over all queues, and per queue the sequence number of its
/// latest synchronization point (`tune title_sync 2`: a queue's dispatch is
/// ordered behind work its own queue synchronized with since; work of other
/// queues orders it only through a wait of its own, which comes later).
pub static TITLE_SYNC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static QUEUE_SYNC: [std::sync::atomic::AtomicU64; 64] = [const { std::sync::atomic::AtomicU64::new(0) }; 64];

/// A synchronization point of the command stream of queue `q`.
fn title_sync_point(q: usize) {
    let s = TITLE_SYNC.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
    QUEUE_SYNC[q & 63].store(s, std::sync::atomic::Ordering::SeqCst);
}

/// EVENT_WRITE packets by VGT event type. They are not acted on: caches are
/// coherent and partial flushes are implied by our ordering. Counter samples
/// would need results: occlusion queries (ZPASS_DONE 0x15; on this GPU the
/// title uses PIXEL_PIPE_STAT_CONTROL/DUMP 0x38/0x39, a dump writing 8 DB
/// counters at a 16-byte stride) and pipeline statistics (0x1E, 0x20).
pub static EVENT_TYPES: [std::sync::atomic::AtomicU64; 64] = [const { std::sync::atomic::AtomicU64::new(0) }; 64];

/// CP memory accesses that waited for GPU work (or its write-backs), by
/// cp.rs line of the packet handler: (count, microseconds) (SOTC_PERF report).
pub static SYNC_SITES: parking_lot::Mutex<Option<HashMap<u32, (u64, u64)>>> = parking_lot::Mutex::new(None);

/// WRITE_DATA packets queued behind end-of-pipe writes (`defer_label_write`).
pub static DEFERRED_WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Each CP's queued end-of-pipe writes with known data, by queue: (addr,
/// data_sel, lo, hi) as in `CommandProcessor::pending` (`queued_label_value`).
static QUEUED: parking_lot::Mutex<Vec<(usize, Vec<(u64, u32, u32, u32)>)>> = parking_lot::Mutex::new(Vec::new());

/// The value another queue's queued (not yet committed) end-of-pipe writes
/// leave at `addr` (the last one covering it), if any. Their CPs recorded
/// the work before them already: in the one batch all queues record into,
/// work recorded after a full barrier from now on runs after it.
/// Whether CP queue `q`'s memory waits may be met by another queue's queued
/// writes (`tune cross_waits`: 1 every queue, 2 the graphics queue and the
/// device compute queue 13 only - their one-dispatch hand-offs at frame start -
/// not the per-frame compute queues, whose large chunks would interleave with
/// the graphics CP on the renderer lock).
fn cross_waits_for(q: usize) -> bool {
    match crate::tune::get(crate::tune::CROSS_WAITS) {
        0 => false,
        2 => q == 0 || q == 13,
        _ => true,
    }
}

/// SOTC_PERF: the graphics CP's waits over 0.5 ms with a label write queued
/// before them: count, us since that write in total, us waited in total, and
/// counts of the gap under 0.1 / 0.5 / 1 / 2 ms and longer.
pub static CHAIN_GAPS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Commit requests (`tune early_release`): set for a queue whose queued
/// writes another queue's wait needs; it commits at its next packet.
pub static COMMIT_REQ: [std::sync::atomic::AtomicBool; 64] = [const { std::sync::atomic::AtomicBool::new(false) }; 64];
/// Commits made on request (SOTC_PERF).
pub static COMMITS_REQUESTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// SOTC_PERF: CP commits by (graphics queue, cp.rs line of the call).
pub static COMMIT_SITES: parking_lot::Mutex<Option<std::collections::HashMap<(bool, u32), u64>>> = parking_lot::Mutex::new(None);

fn early_release() -> bool {
    crate::tune::get(crate::tune::EARLY_RELEASE) != 0
}

/// The queue (other than `except_queue`) whose queued writes leave a value
/// at `addr` that `test` accepts (the last one covering it): asked to commit
/// them.
fn request_commit(addr: u64, except_queue: usize, test: impl Fn(u32) -> bool) {
    let mut found = None;
    for (q, writes) in QUEUED.lock().iter() {
        if *q == except_queue {
            continue;
        }
        for &(a, data_sel, lo, hi) in writes {
            let n = if data_sel == 1 { 4 } else { 8 };
            if addr < a || addr + 4 > a + n {
                continue;
            }
            found = Some((*q, if data_sel == 1 || addr == a { lo } else { hi }));
        }
    }
    if let Some((q, v)) = found.filter(|&(_, v)| test(v)) {
        let _ = v;
        COMMIT_REQ[q & 63].store(true, std::sync::atomic::Ordering::Release);
    }
}

pub fn queued_label_value(addr: u64, except_queue: usize) -> Option<u32> {
    let mut val = None;
    for (q, writes) in QUEUED.lock().iter() {
        if *q == except_queue {
            continue;
        }
        for &(a, data_sel, lo, hi) in writes {
            let n = if data_sel == 1 { 4 } else { 8 };
            if addr < a || addr + 4 > a + n {
                continue;
            }
            val = Some(if data_sel == 1 || addr == a { lo } else { hi });
        }
    }
    val
}

/// WAIT_REG_MEM polls over 0.5 ms (SOTC_PERF report): (queue, function,
/// reference, value at the start, value when met) -> (count, microseconds).
pub type PollKey = (usize, u32, u32, u32, u32);
pub static POLLS: parking_lot::Mutex<Option<std::collections::HashMap<PollKey, (u64, u64)>>> = parking_lot::Mutex::new(None);

/// SOTC_WD_TRACE=1: WRITE_DATA packets whose ordering with earlier GPU work
/// made the CP wait (address, data, the end-of-pipe writes involved).
fn wd_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SOTC_WD_TRACE").is_some())
}

/// A start time for the CP's synchronization statistics (`note_sync`,
/// `QUEUE_WAIT_REG_NS`): the time-stamp counter, read in a few cycles and
/// converted when a statistic is taken -- `Instant::now` (the performance
/// counter and its conversion) at these sites was ~2% of the graphics
/// thread in the Shrine (run 20261026-150948). `tune cp_tsc` 0: `Instant`.
#[derive(Clone, Copy)]
enum Stamp {
    Tsc(u64),
    Qpc(Instant),
}

impl Stamp {
    #[inline]
    fn now() -> Stamp {
        if crate::tune::get(crate::tune::CP_TSC) != 0 {
            Stamp::Tsc(unsafe { core::arch::x86_64::_rdtsc() })
        } else {
            Stamp::Qpc(Instant::now())
        }
    }

    /// Nanoseconds since `self` (0 before the clock is calibrated).
    fn elapsed_ns(self) -> u64 {
        match self {
            Stamp::Tsc(t) => {
                // (Nanoseconds per tick as f64 bits, from the calibrated rate.)
                static NS_PER_TICK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let mut k = f64::from_bits(NS_PER_TICK.load(std::sync::atomic::Ordering::Relaxed));
                if k == 0.0 {
                    let hz = crate::hle::kernel::time::tsc_hz_or(0);
                    if hz == 0 {
                        return 0;
                    }
                    k = 1e9 / hz as f64;
                    NS_PER_TICK.store(k.to_bits(), std::sync::atomic::Ordering::Relaxed);
                }
                (unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t) as f64 * k) as u64
            }
            Stamp::Qpc(i) => i.elapsed().as_nanos() as u64,
        }
    }
}

fn note_sync(line: u32, t0: Stamp) {
    let us = t0.elapsed_ns() / 1000;
    if us >= 10 {
        let mut g = SYNC_SITES.lock();
        let e = g.get_or_insert_with(HashMap::new).entry(line).or_default();
        e.0 += 1;
        e.1 += us;
    }
}

/// Nonzero `EVENT_TYPES` as "type:count" pairs.
pub fn event_type_counts() -> String {
    let v: Vec<String> = EVENT_TYPES
        .iter()
        .enumerate()
        .filter_map(|(i, n)| {
            let n = n.load(std::sync::atomic::Ordering::Relaxed);
            (n != 0).then(|| format!("{i:#04x}:{n}"))
        })
        .collect();
    v.join(" ")
}

/// Logs the dwords around a malformed packet (first few occurrences only).
/// Whether register writes are logged (SOTC_WATCH_REG); cached.
#[inline]
fn reg_watching() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var_os("SOTC_WATCH_REG").is_some();
            STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

fn dump_context(cur: u64, end: u64) {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 4 {
        return;
    }
    let start = if crate::mem::is_guest(cur.saturating_sub(64), 64) { cur.saturating_sub(64) } else { cur };
    let mut s = String::new();
    let mut a = start;
    while a < (cur + 64).min(end + 32) {
        if guest_ok(a, 4) {
            s.push_str(&format!("{}{:08x} ", if a == cur { ">" } else { "" }, unsafe { rd(a) }));
        }
        a += 4;
    }
    crate::error!("  context from {start:#x}: {s}");
}

impl CommandProcessor {
    pub fn new(name: &str) -> CommandProcessor {
        CommandProcessor {
            name: name.to_string(),
            last_label_queued: None,
            watch: name == "gfx",
            queue: 0,
            pending: Vec::new(),
            regs: Regs::new(),
            ce_ram: vec![0; CE_RAM_DWORDS],
            ce_snap: None,
            plan_scan: None,
            ce_count: 0,
            de_count: 0,
            skip_de_wait: false,
            skip_ce_wait: false,
            cur_packet: (0, false),
            multi_k: 0,
            multi_skip: (0, 0),
            tl_blocked: None,
            de_packets: 0,
            index_base: 0,
            index_type: 0,
            index_size: 0,
            draw_index_valid: u32::MAX,
            num_instances: 1,
            indirect_base: 0,
            stats: Stats::default(),
            markers: Vec::new(),
            spare_markers: Vec::new(),
            trace: false,
            dry: false,
            nonblocking: false,
            sync_seen: 0,
            last_sync: 0,
            impure: 0,
            last_impure: 0,
            census_end: 0,
            census_end2: 0,
            census_end3: 0,
            census_end4: 0,
            par: None,
            par_seen: (0, 0),
            par_run_no: 0,
            par_shares: Vec::new(),
        }
    }

    /// The state a replayed frame starts from (`replay`): registers, constant
    /// RAM, engine counters, draw state and the marker stack. Taken with no
    /// end-of-pipe action queued (the queues idle).
    pub fn snapshot(&mut self) -> CpSnap {
        CpSnap {
            regs: self.regs.clone(),
            ce_ram: self.shared_ce_ram(),
            counts: (self.ce_count, self.de_count, self.skip_de_wait, self.skip_ce_wait),
            index: (self.index_base, self.index_type, self.index_size, self.draw_index_valid),
            num_instances: self.num_instances,
            indirect_base: self.indirect_base,
            markers: self.markers.clone(),
        }
    }

    pub fn restore(&mut self, s: &CpSnap) {
        self.regs.copy_from(&s.regs);
        // (Every derived state keyed by the context generation renewed.)
        self.regs.ctx_gen = self.regs.ctx_gen.wrapping_add(1 << 40);
        if !self.ce_snap.as_ref().is_some_and(|a| std::sync::Arc::ptr_eq(a, &s.ce_ram)) {
            self.ce_ram.copy_from_slice(&s.ce_ram);
            self.ce_snap = Some(s.ce_ram.clone());
        }
        (self.ce_count, self.de_count, self.skip_de_wait, self.skip_ce_wait) = s.counts;
        (self.index_base, self.index_type, self.index_size, self.draw_index_valid) = s.index;
        self.num_instances = s.num_instances;
        self.indirect_base = s.indirect_base;
        self.markers = s.markers.clone();
        self.impure = self.impure.wrapping_add(1);
    }

    /// The constant RAM for a snapshot.
    fn shared_ce_ram(&mut self) -> std::sync::Arc<Vec<u32>> {
        if self.ce_snap.is_none() {
            self.ce_snap = Some(std::sync::Arc::new(self.ce_ram.clone()));
        }
        self.ce_snap.clone().unwrap()
    }

    /// Runs a draw stream and an optional constant stream to completion,
    /// interleaving them at CE/DE counter synchronization points.
    pub fn run(&mut self, de: &mut Stream, ce: &mut Stream, hooks: &mut dyn Hooks) {
        loop {
            // Run the constant engine until it blocks or finishes.
            let ce_blocked = loop {
                match self.step(ce, Engine::Constant, hooks) {
                    Step::Ok => {}
                    Step::Blocked => break true,
                    Step::Done => break false,
                }
            };
            let ce_done = ce.done();
            // Run the draw engine until it blocks or finishes.
            let de_blocked = loop {
                match self.step(de, Engine::Draw, hooks) {
                    Step::Ok => {}
                    Step::Blocked => break true,
                    Step::Done => break false,
                }
                // Let the CE make progress after each DE step.
                if ce_blocked && !ce_done {
                    break false;
                }
            };
            let de_done = de.done();
            if de_done && ce_done {
                return;
            }
            if de_blocked && (ce_blocked || ce_done) {
                // The other engine cannot make progress within this
                // submission: release the draw engine's wait (constants it
                // waits for may be stale) instead of dropping its commands.
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 10 {
                    crate::warn!(
                        "{}: CE/DE counter wait cannot be satisfied in this submission (ce_count {}, de_count {}, CE {}); releasing the DE wait",
                        self.name,
                        self.ce_count,
                        self.de_count,
                        if ce_done { "finished" } else { "blocked" }
                    );
                }
                self.skip_de_wait = true;
                continue;
            }
            if de_done && ce_blocked {
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 10 {
                    crate::warn!("{}: CE blocked after DE finished (ce_count {}, de_count {}); releasing the CE wait", self.name, self.ce_count, self.de_count);
                }
                self.skip_ce_wait = true;
                continue;
            }
        }
    }

    /// Executes the next packet of `s` (Blocked: a counter wait, or a memory
    /// wait of a resumable queue, not met; the stream stays on it).
    pub(super) fn step(&mut self, s: &mut Stream, engine: Engine, hooks: &mut dyn Hooks) -> Step {
        if s.done() {
            return Step::Done;
        }
        // (A guarded dry run whose submission the graphics CP is past: its
        // buffers may be freed by now.)
        if let Some((alive, tag)) = s.guard {
            if !alive(tag) {
                s.frames.clear();
                s.queue.clear();
                return Step::Done;
            }
        }
        // (`tune early_release`: another queue waits for our queued writes.)
        if COMMIT_REQ[self.queue & 63].load(std::sync::atomic::Ordering::Relaxed) && COMMIT_REQ[self.queue & 63].swap(false, std::sync::atomic::Ordering::Acquire) {
            if super::render::perf_on() {
                COMMITS_REQUESTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            self.commit(hooks);
        }
        let (cur, end) = s.top();
        if !guest_ok(cur, 4) {
            crate::error!("{}: command pointer {:#x} outside guest memory", self.name, cur);
            s.frames.clear();
            return Step::Done;
        }
        if self.watch {
            super::set_phase(super::phase::PACKET, cur);
        } else if self.queue != 0 {
            super::set_qphase(self.queue, super::phase::PACKET, cur);
        }
        if self.dry {
            hooks.dry_sync(cur, 4);
        }
        let header = s.word(cur);
        let ptype = header >> 30;
        self.cur_packet = (cur, engine == Engine::Constant);
        match ptype {
            2 => {
                s.set_cur(cur + 4);
                return Step::Ok;
            }
            0 => {
                let base = header & 0xFFFF;
                let count = ((header >> 16) & 0x3FFF) + 1;
                if self.dry {
                    hooks.dry_sync(cur, 4 + count as u64 * 4);
                    let vals: Vec<u32> = (0..count).map(|i| s.word(cur + 4 + i as u64 * 4)).collect();
                    for (i, &v) in vals.iter().enumerate() {
                        self.write_reg(base + i as u32, v);
                    }
                    hooks.dry_emit_regs(base, &vals);
                } else {
                    for i in 0..count {
                        let v = s.word(cur + 4 + i as u64 * 4);
                        self.write_reg(base + i, v);
                    }
                }
                s.set_cur(cur + 4 + count as u64 * 4);
                self.stats.packets += 1;
                self.de_packets += (engine == Engine::Draw) as u64;
                return Step::Ok;
            }
            3 => {}
            _ => {
                // (A dry run may read command memory reused since: not the
                // GPU's error.)
                if !self.dry {
                    crate::error!("{}: unsupported PM4 packet type {} ({:#010x}) at {:#x} (frame end {:#x}, depth {})", self.name, ptype, header, cur, end, s.frames.len());
                    dump_context(cur, end);
                }
                s.set_cur(end);
                return Step::Ok;
            }
        }
        let count = ((header >> 16) & 0x3FFF) + 1;
        let opcode = (header >> 8) & 0xFF;
        if header & 1 != 0 {
            // PREDICATE bit: executed only while predication passes (ignored).
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 10 {
                crate::info!("{}: predicated packet {:#04x} at {:#x} (predication not emulated: executed)", self.name, opcode, cur);
            }
        }
        let next = cur + 4 + count as u64 * 4;
        if next > end && self.dry {
            s.set_cur(end);
            return Step::Ok;
        }
        if next > end {
            crate::error!(
                "{}: packet {:#x} at {:#x} overruns its buffer (frame end {:#x}, depth {}, next top-level buffer {:x?})",
                self.name,
                opcode,
                cur,
                end,
                s.frames.len(),
                s.next_root()
            );
            dump_context(cur, end);
            s.set_cur(end);
            return Step::Ok;
        }
        if self.dry {
            hooks.dry_sync(cur, next - cur);
        }
        // (Parallel runs, `gpu::par`: at the next chunk's start, its
        // collection; at a command outside runs considered, the planning.)
        if self.watch && !self.dry && self.queue == 0 {
            if let Some(b) = self.par.as_ref().map(|r| r.bounds[r.next]) {
                if cur == b {
                    self.par_collect(s, hooks);
                    return Step::Ok;
                }
            } else if is_command(opcode) && !(self.par_seen.0..self.par_seen.1).contains(&cur) && super::par::workers() > 0 {
                self.par_plan(s, cur, end, hooks);
            }
        }
        // (Parallel-run census: the run ahead of this command, once per run.)
        if (self.watch || self.queue != 0) && !self.dry && census_on() && is_command(opcode) && !(cur < self.census_end && cur >= self.census_end.saturating_sub(1 << 22)) {
            self.census_end = run_census(s, cur, end, (self.queue != 0) as usize);
        }
        // (Compute queues: the runs again with label writes passed, as if
        // they rode with a chunk's batch -- once per such run.)
        if self.queue != 0 && !self.dry && census_on() && is_command(opcode) && !(cur < self.census_end2 && cur >= self.census_end2.saturating_sub(1 << 22)) {
            self.census_end2 = run_census(s, cur, end, 2);
        }
        if self.queue != 0 && !self.dry && census_on() && is_command(opcode) && !(cur < self.census_end3 && cur >= self.census_end3.saturating_sub(1 << 22)) {
            self.census_end3 = run_census(s, cur, end, 3);
        }
        // (The graphics CP's runs with class 3's packets passed: what-if.)
        if self.watch && self.queue == 0 && !self.dry && census_on() && is_command(opcode) && !(cur < self.census_end4 && cur >= self.census_end4.saturating_sub(1 << 22)) {
            self.census_end4 = run_census(s, cur, end, 4);
        }
        // (Most packets are short: no allocation, no initialization.)
        let mut small = [const { std::mem::MaybeUninit::<u32>::uninit() }; 128];
        let big: Vec<u32>;
        let body: &[u32] = if count as usize <= small.len() {
            for (i, w) in small[..count as usize].iter_mut().enumerate() {
                w.write(s.word(cur + 4 + i as u64 * 4));
            }
            // SAFETY: the first `count` elements were just written.
            unsafe { std::slice::from_raw_parts(small.as_ptr() as *const u32, count as usize) }
        } else {
            big = (0..count).map(|i| s.word(cur + 4 + i as u64 * 4)).collect();
            &big
        };
        // Counter waits do not advance the stream when blocked.
        let blocked = match opcode {
            op::WAIT_ON_CE_COUNTER => self.ce_count <= self.de_count,
            op::WAIT_ON_DE_COUNTER_DIFF => self.ce_count.saturating_sub(self.de_count) >= (body[0] as u64).max(1),
            _ => false,
        };
        if blocked {
            let skip = if engine == Engine::Draw { &mut self.skip_de_wait } else { &mut self.skip_ce_wait };
            // (Resumable queues - the compute queues - have no constant
            // engine to wait for: passed rather than retried forever.)
            if !*skip && !self.nonblocking {
                return Step::Blocked;
            }
            *skip = false;
        }
        // (Resumable queues: a memory wait not met returns Blocked here, the
        // stream left on it; met, it is complete.)
        if self.nonblocking && !self.dry && opcode == op::WAIT_REG_MEM {
            if !self.wait_reg_mem(body, hooks, true) {
                // (`timeline`: blocked from the first try to the one met.)
                if super::timeline::on() && self.tl_blocked.is_none_or(|b| b.0 != cur) {
                    self.tl_blocked = Some((cur, super::timeline::now(), (body[1] as u64 & !3) | ((body[2] as u64 & 0xFFFF) << 32)));
                }
                return Step::Blocked;
            }
            if let Some((at, t0, addr)) = self.tl_blocked.take().filter(|b| b.0 == cur) {
                super::timeline::end(super::timeline::cp_track(self.queue), Some(t0), || format!("wait: label {addr:#x} (written by {})", super::timeline::label_writer(addr)));
                let _ = at;
            }
            s.set_cur(next);
            self.note_impure(opcode, body);
            self.stats.packets += 1;
            self.de_packets += (engine == Engine::Draw) as u64;
            count_opcode(opcode, self.watch);
            title_sync_point(self.queue as usize);
            return Step::Ok;
        }
        s.set_cur(next);
        self.stats.packets += 1;
        self.de_packets += (engine == Engine::Draw) as u64;
        self.note_impure(opcode, body);
        if self.trace {
            crate::trace!("{} {:?} op {:#04x} len {} at {:#x}", self.name, engine, opcode, count, cur);
        }
        if matches!(opcode, op::INDIRECT_BUFFER | op::INDIRECT_BUFFER_CONST) {
            let addr = (body[0] as u64 & !3) | ((body[1] as u64 & 0xFFFF) << 32);
            let size = body[2] & 0xFFFFF;
            if !(guest_ok(addr, size as u64 * 4) && size > 0) {
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                    crate::warn!("{}: indirect buffer packet {:#x} not executed: body {:08x?} at {:#x}", self.name, opcode, body, cur);
                }
            }
            if guest_ok(addr, size as u64 * 4) && size > 0 {
                if self.dry {
                    hooks.dry_commands(addr, size as u64 * 4);
                }
                if s.frames.len() > 16 {
                    crate::error!("{}: indirect buffer nesting too deep", self.name);
                } else {
                    if !self.dry {
                        super::note_exec(addr, !self.watch);
                    }
                    s.push(addr, size);
                }
            }
            return Step::Ok;
        }
        if self.dry {
            let step = if self.dry_packet(opcode, body, hooks) { Step::Ok } else { self.exec_packet(opcode, body, cur, hooks) };
            // (After its execution: a draw's prepared stages come first.)
            hooks.dry_emit(opcode, body, cur, engine == Engine::Constant);
            return step;
        }
        count_opcode(opcode, self.watch);
        let step = self.exec_packet(opcode, body, cur, hooks);
        // (`tune cs_on_gfx`: compute queues' work between our packets.)
        if self.watch {
            super::service_compute();
        }
        step
    }

    /// Executes type-3 packet `opcode` with `body` (at guest `cur`): all but
    /// indirect buffers (stream control, in `step`).
    fn exec_packet(&mut self, opcode: u32, body: &[u32], cur: u64, hooks: &mut dyn Hooks) -> Step {
        let count = body.len();
        self.sync_seen |= match opcode {
            op::EVENT_WRITE if body.first().is_some_and(|&e| e & 0x3F == 0x07) => SYNC_CS_FLUSH,
            op::EVENT_WRITE => SYNC_EVENT,
            op::ACQUIRE_MEM | op::SURFACE_SYNC => SYNC_ACQUIRE,
            op::WAIT_REG_MEM => SYNC_WAIT,
            op::RELEASE_MEM | op::EVENT_WRITE_EOP | op::EVENT_WRITE_EOS => SYNC_RELEASE,
            op::WRITE_DATA | op::COPY_DATA | op::DMA_DATA => SYNC_CP_WRITE,
            op::DRAW_INDEX_AUTO | op::DRAW_INDEX_2 | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_COUNT_MULTI => SYNC_DRAW,
            op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT => {
                self.last_sync = std::mem::take(&mut self.sync_seen);
                0
            }
            _ => 0,
        };
        // (Events and cache acquires order the work before them at once; a
        // label wait once it is met, below.)
        if matches!(opcode, op::EVENT_WRITE | op::ACQUIRE_MEM | op::SURFACE_SYNC) && !self.dry {
            title_sync_point(self.queue as usize);
        }
        match opcode {
            op::NOP => self.nop(&body),
            op::SET_CONTEXT_REG => self.set_regs(pm4::CONTEXT_REG_BASE, &body),
            op::SET_SH_REG => self.set_regs(pm4::SH_REG_BASE, &body),
            op::SET_UCONFIG_REG => self.set_regs(pm4::UCONFIG_REG_BASE, &body),
            op::SET_CONFIG_REG => self.set_regs(pm4::CONFIG_REG_BASE, &body),
            // End-of-pipe/shader writes happen once all prior work completes:
            // they are queued and performed by `commit` after the renderer has
            // finished that work (one GPU synchronization for many events).
            op::EVENT_WRITE_EOP => {
                let addr = (body[1] as u64) | ((body[2] as u64 & 0xFFFF) << 32);
                let int_sel = (body[2] >> 24) & 3;
                let data_sel = (body[2] >> 29) & 7;
                self.queue_eop(addr, data_sel, body[3], body[4], int_sel != 0);
            }
            op::RELEASE_MEM => {
                let int_sel = (body[1] >> 24) & 7;
                let data_sel = (body[1] >> 29) & 7;
                let addr = (body[2] as u64) | ((body[3] as u64) << 32);
                self.queue_eop(addr, data_sel, body[4], body[5], int_sel != 0);
            }
            op::EVENT_WRITE_EOS => {
                let addr = (body[1] as u64) | ((body[2] as u64 & 0xFFFF) << 32);
                let cmd = (body[2] >> 29) & 7;
                match cmd {
                    2 => self.queue_eop(addr, 1, body[3], 0, false),
                    1 => {
                        // Store GDS dwords [index, index+size) at the end of prior shader work.
                        let (index, size) = (body[3] & 0xFFFF, body[3] >> 16);
                        if guest_ok(addr, size as u64 * 4) {
                            self.commit(hooks);
                            hooks.gds(self, GdsOp::Store { offset: index * 4, dst: addr, bytes: size * 4 });
                        } else {
                            crate::error!("{}: EVENT_WRITE_EOS GDS store to invalid address {:#x}", self.name, addr);
                        }
                    }
                    other => crate::warn!("{}: EVENT_WRITE_EOS command {} unsupported", self.name, other),
                }
            }
            op::WRITE_DATA => {
                let dst_sel = (body[0] >> 8) & 0xF;
                let one_addr = body[0] & (1 << 16) != 0;
                let addr = (body[1] as u64) | ((body[2] as u64) << 32);
                let data = &body[3..];
                if dst_sel != 0 {
                    self.mem_log("WRITE_DATA", addr, data.len() as u64 * 4, data);
                    self.label_log(format_args!("WRITE_DATA {addr:#x} value {:#x} ({} dwords)", data.first().copied().unwrap_or(0), data.len()));
                }
                if matches!(dst_sel, 1 | 2 | 5) && self.defer_label_write(hooks, addr, data, one_addr) {
                    return Step::Ok;
                }
                if dst_sel != 0 {
                    // Keep program order with earlier end-of-pipe writes.
                    let t0 = Instant::now();
                    let (own, inflight) = if wd_trace() { (self.own_pending_value(addr), super::render::pending_label_value(addr)) } else { (None, None) };
                    self.order_write(hooks, addr, data.len() as u64 * 4);
                    if wd_trace() && t0.elapsed() > Duration::from_micros(50) {
                        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 300 {
                            crate::info!(
                                "{}: WRITE_DATA {:#x}+{:#x} = {:#x}.. waited {} us (own queued EOP value {:x?}, in-flight EOP value {:x?}) at packet {:#x}",
                                self.name,
                                addr,
                                data.len() * 4,
                                data.first().copied().unwrap_or(0),
                                t0.elapsed().as_micros(),
                                own,
                                inflight,
                                self.cur_packet.0
                            );
                        }
                    }
                }
                match dst_sel {
                    0 => {
                        for (i, &v) in data.iter().enumerate() {
                            self.write_reg(body[1] + if one_addr { 0 } else { i as u32 }, v);
                        }
                    }
                    1 | 2 | 5 => {
                        if guest_ok(addr, data.len() as u64 * 4) {
                            for (i, &v) in data.iter().enumerate() {
                                let a = if one_addr { addr } else { addr + i as u64 * 4 };
                                // (Label-sized writes, noted before: see
                                // `wait_reg_mem`.)
                                if data.len() <= 2 && !self.dry {
                                    super::render::note_own_label(a, v);
                                    super::timeline::label_written(a, Some(super::timeline::cp_track(self.queue)));
                                }
                                unsafe { std::ptr::write_volatile(a as *mut u32, v) };
                            }
                            super::render::labels_changed();
                            if !self.dry && crate::tune::get(crate::tune::LABEL_WAKE) != 0 {
                                crate::hle::kernel::sync::job_wake();
                            }
                        } else {
                            crate::error!("{}: WRITE_DATA to invalid address {:#x}", self.name, addr);
                        }
                    }
                    _ => crate::warn!("{}: WRITE_DATA dst_sel {} unsupported", self.name, dst_sel),
                }
            }
            op::WAIT_REG_MEM => {
                self.wait_reg_mem(&body, hooks, false);
                if !self.dry {
                    title_sync_point(self.queue as usize);
                }
            }
            op::DMA_DATA => {
                let src = (body[1] as u64) | ((body[2] as u64) << 32);
                let dst = (body[3] as u64) | ((body[4] as u64) << 32);
                let bytes = (body[5] & 0x1F_FFFF) as u64;
                let (src_sel, dst_sel) = ((body[0] >> 29) & 3, (body[0] >> 20) & 3);
                if (src_sel == 1 || dst_sel == 1) && body[5] & (3 << 26) == 0 {
                    self.dma_gds(&body, hooks);
                    return Step::Ok;
                }
                // (Memory to memory with both addresses incrementing, no queued
                // end-of-pipe writes of either range that would land later.)
                if src_sel == 0 && dst_sel == 0 && body[5] & (0xF << 26) == 0 && !self.pending_overlaps(src, bytes) && !self.pending_overlaps(dst, bytes) && hooks.dma_on_gpu(self, src, dst, bytes) {
                    self.stats.dma_gpu += 1;
                    self.mem_log("DMA_DATA (on the GPU)", dst, bytes, &[src as u32, (src >> 32) as u32, src_sel]);
                    return Step::Ok;
                }
                if src_sel == 0 {
                    let t0 = Instant::now();
                    self.order_access(hooks, src, bytes.max(4));
                    // (Diagnostics: what the copies that wait for GPU writes move.)
                    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if t0.elapsed() >= Duration::from_micros(10) && (super::render::trace_frame() || N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16) {
                        let head: Vec<u32> = (0..(bytes / 4).min(8)).filter(|&i| guest_ok(src + i * 4, 4)).map(|i| unsafe { rd(src + i * 4) }).collect();
                        let to = if body[5] & (1 << 27) != 0 { format!("register {:#x}", (dst as u32) >> 2) } else { format!("{dst:#x}") };
                        crate::info!("{}: DMA_DATA waited {}us for GPU writes of its source {src:#x} -> {to} ({bytes} bytes, saic {} daic {}, packet at {:#x}); data {head:x?}", self.name, t0.elapsed().as_micros(), (body[5] >> 28) & 1, (body[5] >> 29) & 1, self.cur_packet.0);
                    }
                }
                if dst_sel == 0 && body[5] & (1 << 27) == 0 {
                    self.order_write(hooks, dst, bytes.max(4));
                    self.mem_log("DMA_DATA", dst, bytes, &[src as u32, (src >> 32) as u32, src_sel]);
                }
                self.dma_data(&body);
            }
            op::COPY_DATA => {
                // Order with queued end-of-pipe writes to the same memory.
                let src = (body[1] as u64) | ((body[2] as u64) << 32);
                let dst = (body[3] as u64) | ((body[4] as u64) << 32);
                if matches!(body[0] & 0xF, 1 | 2) {
                    self.order_access(hooks, src, 8);
                }
                if matches!((body[0] >> 8) & 0xF, 1 | 2 | 5) {
                    self.order_write(hooks, dst, 8);
                }
                self.copy_data(&body);
            }
            op::WRITE_CONST_RAM => {
                let off = (body[0] & 0xFFFF) as usize / 4;
                self.ce_log("WRITE_CONST_RAM", off * 4, &body[1..]);
                for (i, &v) in body[1..].iter().enumerate() {
                    self.ce_snap = None;
                    if let Some(d) = self.ce_ram.get_mut(off + i) {
                        *d = v;
                    }
                }
            }
            op::DUMP_CONST_RAM => {
                let off = (body[0] & 0xFFFF) as usize / 4;
                let n = (body[1] & 0x7FFF) as usize;
                let addr = (body[2] as u64) | ((body[3] as u64) << 32);
                self.order_write(hooks, addr, n as u64 * 4);
                if off + n <= CE_RAM_DWORDS {
                    self.mem_log("DUMP_CONST_RAM", addr, n as u64 * 4, &self.ce_ram[off..off + n.min(8)]);
                    self.ce_log(&format!("DUMP_CONST_RAM {n} dwords to {addr:#x} from"), off * 4, &self.ce_ram[off..off + n.min(80)]);
                }
                if guest_ok(addr, n as u64 * 4) && off + n <= CE_RAM_DWORDS {
                    unsafe { std::ptr::copy_nonoverlapping(self.ce_ram[off..].as_ptr(), addr as *mut u32, n) };
                }
            }
            op::LOAD_CONST_RAM => {
                let addr = (body[0] as u64) | ((body[1] as u64) << 32);
                let n = (body[2] & 0x7FFF) as usize;
                self.order_access(hooks, addr, n as u64 * 4);
                let off = (body[3] & 0xFFFF) as usize / 4;
                self.mem_log("LOAD_CONST_RAM (source)", addr, n as u64 * 4, &[off as u32 * 4]);
                if guest_ok(addr, n as u64 * 4) {
                    let head: Vec<u32> = (0..n.min(80) as u64).map(|i| unsafe { std::ptr::read_volatile((addr + i * 4) as *const u32) }).collect();
                    self.ce_log(&format!("LOAD_CONST_RAM {n} dwords from {addr:#x} to"), off * 4, &head);
                }
                if guest_ok(addr, n as u64 * 4) && off + n <= CE_RAM_DWORDS {
                    self.ce_snap = None;
                    unsafe { std::ptr::copy_nonoverlapping(addr as *const u32, self.ce_ram[off..].as_mut_ptr(), n) };
                }
            }
            op::INCREMENT_CE_COUNTER => {
                self.ce_count += 1;
                self.cede_log("INCREMENT_CE_COUNTER", &body);
            }
            op::INCREMENT_DE_COUNTER => {
                self.de_count += 1;
                self.cede_log("INCREMENT_DE_COUNTER", &body);
            }
            op::WAIT_ON_CE_COUNTER => self.cede_log("WAIT_ON_CE_COUNTER", &body),
            op::WAIT_ON_DE_COUNTER_DIFF => self.cede_log("WAIT_ON_DE_COUNTER_DIFF", &body),
            op::INDEX_TYPE => self.index_type = body[0] & 3,
            op::INDEX_BASE => self.index_base = (body[0] as u64 & !1) | ((body[1] as u64 & 0xFFFF) << 32),
            op::INDEX_BUFFER_SIZE => self.index_size = body[0],
            op::NUM_INSTANCES => self.num_instances = body[0].max(1),
            op::SET_BASE => {
                if body[0] & 0xF == 1 {
                    self.indirect_base = (body[1] as u64 & !7) | ((body[2] as u64 & 0xFFFF) << 32);
                }
            }
            op::DRAW_INDEX_AUTO => {
                self.stats.draws += 1;
                hooks.draw(self, "auto", body[0], 0);
            }
            op::DRAW_INDEX_2 => {
                self.stats.draws += 1;
                let addr = (body[1] as u64) | ((body[2] as u64 & 0xFFFF) << 32);
                // MAX_SIZE: indices in the buffer.
                self.draw_index_valid = body[0];
                hooks.draw(self, "index2", body[3], addr);
                self.draw_index_valid = u32::MAX;
            }
            op::DRAW_INDEX_OFFSET_2 => {
                self.stats.draws += 1;
                // MAX_SIZE bounds the indices fetched for this draw, counted
                // from its start (the title's UI draws pass MAX_SIZE = count
                // with nonzero offsets).
                self.draw_index_valid = body[0];
                if body[0] < body[2] {
                    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 {
                        crate::info!("{}: DRAW_INDEX_OFFSET_2 max {} offset {} count {} (index base {:#x})", self.name, body[0], body[1], body[2], self.index_base);
                    }
                }
                hooks.draw(self, "index_offset2", body[2], self.index_base + body[1] as u64 * if self.index_type == 1 { 4 } else { 2 });
                self.draw_index_valid = u32::MAX;
            }
            op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT => {
                // [data offset, base-vertex SGPR, start-instance SGPR, draw initiator]
                self.draw_indirect(hooks, self.indirect_base + body[0] as u64, opcode == op::DRAW_INDEX_INDIRECT, body[1] & 0xFFFF, body[2] & 0xFFFF);
            }
            op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_COUNT_MULTI => {
                // [data offset, base-vertex SGPR, start-instance SGPR, draw-index SGPR [15:0]
                //  with COUNT_INDIRECT_ENABLE (bit 30) and DRAW_INDEX_ENABLE (bit 31), count (the
                //  maximum with an indirect count), count address lo/hi, stride, draw initiator]
                let indexed = opcode != op::DRAW_INDIRECT_MULTI;
                let word = |i: usize| body.get(i).copied().unwrap_or(0);
                let (flags, max) = (word(3), word(4));
                let stride = match word(7) as u64 {
                    0 if indexed => 20,
                    0 => 16,
                    s => s,
                };
                let mut n = max;
                let count_at = (flags & 1 << 30 != 0).then(|| word(5) as u64 | (word(6) as u64 & 0xFFFF) << 32);
                if let Some(ca) = count_at {
                    if !self.dry {
                        self.order_access(hooks, ca, 4);
                    }
                    n = if guest_ok(ca, 4) { self.arg_word(ca).min(max) } else { 0 };
                }
                let draw_index = (flags & 1 << 31 != 0).then_some(flags & 0xFFFF);
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let traced = super::render::trace_frame();
                if !self.dry && (traced || N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16) {
                    crate::info!(
                        "{}FRAME {} indirect multi-draw: {n} draws (count {max}{}), stride {stride}, args at {:#x}, draw index SGPR {draw_index:x?} (body {body:x?})",
                        if traced { "" } else { "(not traced) " },
                        if indexed { "indexed" } else { "auto" },
                        count_at.map_or(String::new(), |ca| format!(" as the maximum, read at {ca:#x}")),
                        self.indirect_base + word(0) as u64
                    );
                }
                // (A worker's stopped packet: its emitted draws not again.)
                let k0 = if self.multi_skip.0 != 0 && self.multi_skip.0 == self.cur_packet.0 { std::mem::replace(&mut self.multi_skip, (0, 0)).1 } else { 0 };
                for k in k0..n.min(4096) {
                    if let Some(loc) = draw_index {
                        self.write_reg(pm4::SH_REG_BASE + loc, k);
                    }
                    self.multi_k = k;
                    self.draw_indirect(hooks, self.indirect_base + word(0) as u64 + k as u64 * stride, indexed, word(1) & 0xFFFF, word(2) & 0xFFFF);
                }
                self.multi_k = 0;
            }
            op::DISPATCH_DIRECT => {
                self.stats.dispatches += 1;
                hooks.dispatch(self, body[0], body[1], body[2]);
            }
            op::DISPATCH_INDIRECT => {
                self.stats.dispatches += 1;
                // Graphics form: [offset from SET_BASE, initiator]; compute-queue form
                // (sceGnmDispatchIndirectOnMec): [address lo, address hi, initiator].
                let a = if body.len() >= 3 { body[0] as u64 | (body[1] as u64 & 0xFFFF) << 32 } else { self.indirect_base + body[0] as u64 };
                // Arguments written by earlier GPU work are read on the GPU in
                // queue order when the renderer can (no wait for that work);
                // otherwise the CP waits for them and reads them itself.
                if guest_ok(a, 12) && !self.pending_overlaps(a, 12) && hooks.dispatch_indirect(self, a) {
                    self.stats.indirect_on_gpu += 1;
                } else {
                    self.order_access(hooks, a, 12);
                    if guest_ok(a, 12) {
                        let (x, y, z) = unsafe { (rd(a), rd(a + 4), rd(a + 8)) };
                        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        let groups = x as u64 * y as u64 * z as u64;
                        if super::render::trace_frame() {
                            crate::info!("FRAME {} dispatch indirect read on the CPU: {x}x{y}x{z} (args at {a:#x})", self.name);
                        }
                        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 || groups > 1 << 22 {
                            crate::info!("{}: DISPATCH_INDIRECT {}x{}x{} (args at {:#x})", self.name, x, y, z, a);
                        }
                        if groups > 1 << 22 {
                            crate::error!("{}: DISPATCH_INDIRECT of {} groups skipped (implausible arguments)", self.name, groups);
                        } else {
                            hooks.dispatch(self, x, y, z);
                        }
                    }
                }
            }
            op::MEM_SEMAPHORE => self.mem_semaphore(&body, hooks),
            op::SET_PREDICATION => {
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 10 {
                    crate::info!("{}: SET_PREDICATION {:08x?} at {:#x} (not emulated)", self.name, body, cur);
                }
            }
            op::EVENT_WRITE => {
                let ev = body.first().copied().unwrap_or(0) & 0x3F;
                let n = EVENT_TYPES[ev as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // Counter samples other than occlusion dumps (pipeline
                // statistics, ZPASS_DONE) are not emulated: the results stay
                // unwritten (logged with the target). PIXEL_PIPE_STAT_CONTROL
                // (0x38) only configures the counters.
                let occl = crate::tune::get(crate::tune::OCCL) != 0;
                if (matches!(ev, 0x15 | 0x1E | 0x20) || (!occl && matches!(ev, 0x38 | 0x39))) && n < 24 {
                    let addr = body.get(1).map_or(0, |&lo| lo as u64 | (body.get(2).map_or(0, |&hi| hi as u64 & 0xFFFF) << 32));
                    let mut cur = [0u8; 32];
                    if addr != 0 {
                        super::resources::copy_from_guest(&mut cur, addr & !7);
                    }
                    crate::warn!("{}: EVENT_WRITE type {ev:#x} body {:08x?} (counter sample to {addr:#x}, holding {:02x?}) not emulated", self.name, body, cur);
                }
                // PIXEL_PIPE_STAT_DUMP: the occlusion counters at this point,
                // written (like an end-of-pipe write) once the work before it
                // completed. Begin samples sit at the start of a 16-byte
                // counter entry, end samples 8 bytes in.
                if ev == 0x39 && occl {
                    let addr = body.get(1).map_or(0, |&lo| (lo as u64 & !7) | (body.get(2).map_or(0, |&hi| hi as u64 & 0xFFFF) << 32));
                    if guest_ok(addr, 8 * 16) {
                        if let Some(queries) = hooks.occlusion_dump(self, addr % 16 == 0) {
                            self.stats.eops += 1;
                            if !self.dry {
                                super::replay::note_cp_write(addr, 8 * 16);
                            }
                            let gfx = self.watch;
                            self.pending.push(EopAction { addr, data_sel: OCCL_DUMP, lo: 0, hi: 0, interrupt: false, gfx, occl: Some(queries.into_boxed_slice()) });
                        }
                    }
                }
            }
            op::GET_LOD_STATS => {
                // Texture LOD statistics for the title's streaming (see
                // `lod_stats`): size - 32, address >> 6, address bits 38-39;
                // the 256 bank entries at +0x40 and, room permitting, again
                // at +0x840 (the title alternates between the two).
                if crate::tune::get(crate::tune::LOD_STATS) != 0 && body.len() >= 3 {
                    let addr = ((body[1] as u64) << 6) | (((body[2] & 3) as u64) << 38);
                    let size = body[0] as u64 + 0x20;
                    let (entries, sampled) = super::lod_stats::report();
                    let bytes: Vec<u8> = entries.iter().flat_map(|e| e.to_le_bytes()).collect();
                    let mut at = 0x40;
                    while at + 0x800 <= size && guest_ok(addr + at, 0x800) {
                        self.order_write(hooks, addr + at, 0x800);
                        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (addr + at) as *mut u8, 0x800) };
                        at += 0x800;
                    }
                    let n = super::lod_stats::REPORTS.load(std::sync::atomic::Ordering::Relaxed);
                    if n <= 3 || n.is_power_of_two() || at == 0x40 {
                        crate::info!("{}: GET_LOD_STATS #{n} to {addr:#x} ({size:#x} bytes): {sampled} banks sampled, {} tables written", self.name, (at - 0x40) / 0x800);
                    }
                }
            }
            op::CONTEXT_CONTROL | op::CLEAR_STATE | op::SURFACE_SYNC | op::ACQUIRE_MEM
            | op::PFP_SYNC_ME | op::DRAW_PREAMBLE | op::PREAMBLE_CNTL | op::PRED_EXEC
            | op::SWITCH_BUFFER | op::OCCLUSION_QUERY => {}
            other => {
                self.stats.unknown += 1;
                if self.stats.unknown <= 20 {
                    crate::warn!("{}: unhandled PM4 opcode {:#04x} ({} dwords) at {:#x}", self.name, other, count, cur);
                }
            }
        }
        Step::Ok
    }

    /// Runs a submission decoded by the prepare thread (`prepahead::Decoded`):
    /// its register writes and packets in execution order (indirect buffers
    /// followed, constant and draw engines interleaved there).
    pub fn run_decoded(&mut self, d: &super::prepahead::Decoded, hooks: &mut dyn Hooks) {
        let mut done = 0u64;
        while let Some((chunk, ops)) = d.next() {
            let mut i = 0;
            while i < chunk.len() {
                let w0 = chunk[i];
                if w0 & (1 << 31) != 0 {
                    // Registers [reg, reg+n).
                    let n = (w0 & 0x7FFF_FFFF) as usize;
                    self.write_regs(chunk[i + 1], &chunk[i + 2..i + 2 + n]);
                    self.stats.packets += 1;
                    i += 2 + n;
                } else {
                    let opcode = w0 & 0xFF;
                    let constant = w0 & 0x100 != 0;
                    let n = (w0 >> 16) as usize;
                    let addr = chunk[i + 1] as u64 | (chunk[i + 2] as u64) << 32;
                    let body = &chunk[i + 3..i + 3 + n];
                    if self.watch {
                        super::set_phase(super::phase::PACKET, addr);
                    }
                    self.cur_packet = (addr, constant);
                    self.stats.packets += 1;
                    self.de_packets += !constant as u64;
                    self.note_impure(opcode, body);
                    count_opcode(opcode, self.watch);
                    if self.trace {
                        crate::trace!("{} {} op {:#04x} len {} at {:#x} (decoded)", self.name, if constant { "CE" } else { "DE" }, opcode, n, addr);
                    }
                    let _ = self.exec_packet(opcode, body, addr, hooks);
                    // (`tune cs_on_gfx`: compute queues' work between our
                    // packets.)
                    if self.watch {
                        super::service_compute();
                    }
                    // (`tune early_release`: another queue waits for our
                    // queued writes, as in `step`.)
                    if COMMIT_REQ[self.queue & 63].load(std::sync::atomic::Ordering::Relaxed) && COMMIT_REQ[self.queue & 63].swap(false, std::sync::atomic::Ordering::Acquire) {
                        if super::render::perf_on() {
                            COMMITS_REQUESTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        self.commit(hooks);
                    }
                    i += 3 + n;
                }
                done += 1;
                d.executed_through(done);
            }
            debug_assert_eq!(done, ops);
            d.recycle(chunk);
        }
    }

    /// Dry run: packets with effects outside the register state are left
    /// out, CP memory writes go to `Hooks::dry_write`, constant RAM loads
    /// read through it (`shaders::dry_read`). False: the packet runs as usual.
    fn dry_packet(&mut self, opcode: u32, body: &[u32], hooks: &mut dyn Hooks) -> bool {
        match opcode {
            op::WRITE_DATA => {
                let dst_sel = (body[0] >> 8) & 0xF;
                let one_addr = body[0] & (1 << 16) != 0;
                let addr = (body[1] as u64) | ((body[2] as u64) << 32);
                let data = &body[3..];
                match dst_sel {
                    0 => {
                        for (i, &v) in data.iter().enumerate() {
                            self.write_reg(body[1] + if one_addr { 0 } else { i as u32 }, v);
                        }
                    }
                    1 | 2 | 5 if one_addr => {
                        if let Some(&v) = data.last() {
                            hooks.dry_write(addr, &[v]);
                        }
                    }
                    1 | 2 | 5 => hooks.dry_write(addr, data),
                    _ => {}
                }
                true
            }
            op::DUMP_CONST_RAM => {
                let off = (body[0] & 0xFFFF) as usize / 4;
                let n = (body[1] & 0x7FFF) as usize;
                let addr = (body[2] as u64) | ((body[3] as u64) << 32);
                if off + n <= CE_RAM_DWORDS {
                    hooks.dry_write(addr, &self.ce_ram[off..off + n]);
                }
                true
            }
            op::LOAD_CONST_RAM => {
                let addr = (body[0] as u64) | ((body[1] as u64) << 32);
                let n = (body[2] & 0x7FFF) as usize;
                let off = (body[3] & 0xFFFF) as usize / 4;
                if guest_ok(addr, n as u64 * 4) && off + n <= CE_RAM_DWORDS {
                    self.ce_snap = None;
                    super::shaders::dry_read(addr, &mut self.ce_ram[off..off + n]);
                }
                true
            }
            // Register destinations: loaded as the CP would (memory through
            // the overlay); other DMA and copies are left out.
            op::DMA_DATA => {
                let das = body[5] & (1 << 27) != 0;
                if das {
                    let (src_sel, sas, saic, daic) = ((body[0] >> 29) & 3, body[5] & (1 << 26) != 0, body[5] & (1 << 28) != 0, body[5] & (1 << 29) != 0);
                    let src = (body[1] as u64) | ((body[2] as u64) << 32);
                    let reg = (body[3] >> 2) as u32;
                    let bytes = (body[5] & 0x1F_FFFF) as u64;
                    for i in 0..(bytes / 4) as u32 {
                        let v = match src_sel {
                            2 => body[1],
                            0 if !sas && guest_ok(src, bytes) => {
                                let mut w = [0u32];
                                super::shaders::dry_read(src + if saic { 0 } else { i as u64 * 4 }, &mut w);
                                w[0]
                            }
                            _ => 0,
                        };
                        self.write_reg(reg + if daic { 0 } else { i }, v);
                    }
                }
                true
            }
            op::COPY_DATA => {
                let (src_sel, dst_sel) = (body[0] & 0xF, (body[0] >> 8) & 0xF);
                if dst_sel == 0 {
                    let src = (body[1] as u64) | ((body[2] as u64) << 32);
                    let v = match src_sel {
                        1 | 2 if guest_ok(src, 4) => {
                            let mut w = [0u32];
                            super::shaders::dry_read(src, &mut w);
                            Some(w[0])
                        }
                        5 => Some(body[1]),
                        _ => None,
                    };
                    if let Some(v) = v {
                        self.write_reg(body[3], v);
                    }
                }
                true
            }
            op::NOP
            | op::EVENT_WRITE_EOP
            | op::RELEASE_MEM
            | op::EVENT_WRITE_EOS
            | op::WAIT_REG_MEM
            | op::MEM_SEMAPHORE
            | op::EVENT_WRITE
            | op::GET_LOD_STATS
            | op::SET_PREDICATION => true,
            // (Otherwise indirect draws run as the graphics CP runs them when
            // it reads their arguments itself - prepared from the arguments
            // in memory now, setting the same registers -, see
            // `draw_indirect`.)
            op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_COUNT_MULTI => crate::tune::get(crate::tune::PREP_INDIRECT) == 0,
            op::DISPATCH_INDIRECT => {
                hooks.dry_dispatch_indirect(self);
                true
            }
            _ => false,
        }
    }

    fn nop(&mut self, body: &[u32]) {
        let Some(&tag) = body.first() else { return };
        match tag {
            pm4::marker::PUSH => {
                let mut s = self.spare_markers.pop().unwrap_or_default();
                pm4::decode_string_into(&body[1..], &mut s);
                if self.trace {
                    crate::debug!("{}: push marker '{}'", self.name, s);
                }
                if super::render::trace_frame() {
                    crate::info!("FRAME {} marker push '{}' (depth {})", self.name, s, self.markers.len() + 1);
                }
                self.markers.push(s);
                if super::timeline::on() {
                    super::timeline::note_markers(&self.markers);
                }
            }
            pm4::marker::POP => {
                if super::render::trace_frame() {
                    crate::info!("FRAME {} marker pop '{}'", self.name, self.markers.last().map_or("", |s| s.as_str()));
                }
                if let Some(s) = self.markers.pop() {
                    if self.spare_markers.len() < 64 {
                        self.spare_markers.push(s);
                    }
                }
                if super::timeline::on() {
                    super::timeline::note_markers(&self.markers);
                }
            }
            pm4::marker::SET => {
                if self.trace {
                    crate::debug!("{}: marker '{}'", self.name, pm4::decode_string(&body[1..]));
                }
                if super::render::trace_frame() {
                    crate::info!("FRAME {} marker '{}'", self.name, pm4::decode_string(&body[1..]));
                }
            }
            pm4::marker::WAIT_FLIP => {
                let handle = body.get(1).copied().unwrap_or(0) as i32;
                let index = body.get(2).copied().unwrap_or(0) as i32;
                crate::hle::libs::videoout::wait_flip_done(handle, index);
            }
            _ => {}
        }
    }

    /// `tune follow`: counts packets that may touch memory, wait or
    /// synchronize (`impure`) -- every one but register writes (DMA_DATA
    /// into registers too, the title's per-draw L2 prefetches), draws,
    /// indirect buffers, markers, cache events (not those storing a count or
    /// sample to an address) and acquires; a flip wait lets the title's CPU
    /// go on. Before a packet runs, in the dry run's CP as in the graphics
    /// CP's: the prepare thread follows the same draws.
    #[inline]
    fn note_impure(&mut self, opcode: u32, body: &[u32]) {
        let pure = match opcode {
            op::SET_SH_REG
            | op::SET_CONTEXT_REG
            | op::SET_UCONFIG_REG
            | op::SET_CONFIG_REG
            | op::INDEX_TYPE
            | op::INDEX_BASE
            | op::INDEX_BUFFER_SIZE
            | op::NUM_INSTANCES
            | op::SET_BASE
            | op::DRAW_INDEX_AUTO
            | op::DRAW_INDEX_2
            | op::DRAW_INDEX_OFFSET_2
            | op::DRAW_INDIRECT
            | op::DRAW_INDEX_INDIRECT
            | op::INDIRECT_BUFFER
            | op::INDIRECT_BUFFER_CONST
            | op::ACQUIRE_MEM
            | op::SURFACE_SYNC
            | op::PFP_SYNC_ME => true,
            op::NOP => body.first() != Some(&pm4::marker::WAIT_FLIP),
            op::EVENT_WRITE => body.len() == 1,
            op::DMA_DATA => body.get(5).is_some_and(|&w| w & (1 << 27) != 0),
            _ => false,
        };
        if !pure {
            self.impure += 1;
            self.last_impure = opcode;
        }
    }

    fn set_regs(&mut self, base: u32, body: &[u32]) {
        self.write_regs(base + (body[0] & 0xFFFF), &body[1..]);
    }

    /// Registers [start, start + vals.len()).
    fn write_regs(&mut self, start: u32, vals: &[u32]) {
        // Bulk copy into one register file unless writes are being watched.
        if !reg_watching() {
            let (s, e) = (start as usize, start as usize + vals.len());
            if (0xA000..0xA400).contains(&s) && e <= 0xA400 {
                let f = &mut self.regs.ctx[s - 0xA000..e - 0xA000];
                if f != vals {
                    f.copy_from_slice(vals);
                    self.regs.ctx_gen += 1;
                }
                return;
            }
            let file = match s {
                0x2C00..0x3000 if e <= 0x3000 => Some(&mut self.regs.sh[s - 0x2C00..e - 0x2C00]),
                0xC000..0xC400 if e <= 0xC400 => Some(&mut self.regs.uconfig[s - 0xC000..e - 0xC000]),
                0x2000..0x2C00 if e <= 0x2C00 => Some(&mut self.regs.config[s - 0x2000..e - 0x2000]),
                _ => None,
            };
            if let Some(f) = file {
                f.copy_from_slice(vals);
                return;
            }
        }
        for (i, &v) in vals.iter().enumerate() {
            self.write_reg(start + i as u32, v);
        }
    }

    #[inline]
    pub fn write_reg(&mut self, reg: u32, v: u32) {
        if reg_watching() {
            self.write_reg_watched(reg, v);
            return;
        }
        let r = reg as usize;
        match r {
            0xA000..0xA400 => {
                if self.regs.ctx[r - 0xA000] != v {
                    self.regs.ctx[r - 0xA000] = v;
                    self.regs.ctx_gen += 1;
                }
            }
            0x2C00..0x3000 => self.regs.sh[r - 0x2C00] = v,
            0xC000..0xC400 => self.regs.uconfig[r - 0xC000] = v,
            0x2000..0x2C00 => self.regs.config[r - 0x2000] = v,
            _ => {}
        }
    }

    #[cold]
    fn write_reg_watched(&mut self, reg: u32, v: u32) {
        // SOTC_WATCH_REG=<reg>[,<reg>...] (hex): log writes to those registers
        // (only zero values with SOTC_WATCH_ZERO=1).
        static WATCH: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
        let watch = WATCH.get_or_init(|| std::env::var("SOTC_WATCH_REG").map(|v| v.split(',').filter_map(|s| u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default());
        static ZERO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !watch.is_empty() && watch.contains(&reg) && (v == 0 || !*ZERO.get_or_init(|| std::env::var_os("SOTC_WATCH_ZERO").is_some())) {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 2000 {
                crate::info!("{}: reg {:#x} = {:#x} by packet at {:#x}{}", self.name, reg, v, self.cur_packet.0, if self.cur_packet.1 { " (CE)" } else { "" });
            }
        }
        let r = reg as usize;
        if (0xA000..0xA400).contains(&r) {
            if self.regs.ctx[r - 0xA000] != v {
                self.regs.ctx_gen += 1;
            }
            self.regs.ctx[r - 0xA000] = v;
        } else if (0x2C00..0x3000).contains(&r) {
            self.regs.sh[r - 0x2C00] = v;
        } else if (0xC000..0xC400).contains(&r) {
            self.regs.uconfig[r - 0xC000] = v;
        } else if (0x2000..0x2C00).contains(&r) {
            self.regs.config[r - 0x2000] = v;
        }
    }

    /// WRITE_DATA to memory that only end-of-pipe writes still to be
    /// performed touch: queued behind them (performed in order once the work
    /// recorded so far has completed) instead of the CP draining the GPU to
    /// keep program order. another port's compute queues signal each other this way:
    /// RELEASE_MEM label = 1, WAIT_REG_MEM label == 1 (met in GPU order), then
    /// WRITE_DATA label = 0x10 for the queues waiting on it; draining there
    /// cost up to 90 ms per write. The write becomes visible when that work is
    /// done, as on the hardware after its wait. SOTC_DEFER_LABEL_WRITES=0: drain.
    fn defer_label_write(&mut self, hooks: &mut dyn Hooks, addr: u64, data: &[u32], one_addr: bool) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let len = data.len() as u64 * 4;
        if !*ON.get_or_init(|| std::env::var("SOTC_DEFER_LABEL_WRITES").map(|v| v != "0").unwrap_or(true)) || data.is_empty() || addr % 4 != 0 || !guest_ok(addr, len) {
            return false;
        }
        if !(self.pending_overlaps(addr, len) || super::render::actions_in_flight(addr, len)) || !hooks.label_only(self, addr, len) {
            return false;
        }
        for (i, &v) in data.iter().enumerate() {
            let a = if one_addr { addr } else { addr + i as u64 * 4 };
            if !self.dry {
                super::replay::note_cp_write(a, 4);
            }
            self.pending.push(EopAction { addr: a, data_sel: 1, lo: v, hi: 0, interrupt: false, gfx: false, occl: None });
        }
        DEFERRED_WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.note_release(addr);
        self.publish_pending();
        true
    }

    /// SOTC_PERF: a label write to `addr` queued by the graphics CP that a
    /// compute queue is waiting for releases that queue (`CHAIN_GAPS`).
    /// (Committing the queued writes right after such a packet instead of at
    /// the CP's next blocking wait: Falling Bridge 44.7 vs 45.9 fps - the
    /// waits after it shrank ~0.2-0.4 ms, the extra batches cost more.)
    fn note_release(&mut self, addr: u64) {
        if self.queue != 0 || !super::render::perf_on() {
            return;
        }
        let want = ((super::phase::WAIT_REG_MEM as u64) << 56) | (addr & ((1 << 56) - 1));
        if (13..=19).any(|q| super::QPHASE[q].load(std::sync::atomic::Ordering::Relaxed) == want) {
            self.last_label_queued = Some(Instant::now());
        }
    }

    /// The end-of-pipe writes this CP queued and has not committed (a
    /// recording worker's, submitted with its chunk's batch: `tune par_eop`).
    pub fn take_pending(&mut self) -> Vec<EopAction> {
        std::mem::take(&mut self.pending)
    }

    fn queue_eop(&mut self, addr: u64, data_sel: u32, lo: u32, hi: u32, interrupt: bool) {
        self.stats.eops += 1;
        self.label_log(format_args!("end-of-pipe write {addr:#x} sel {data_sel} value {lo:#x}"));
        if !self.dry {
            match data_sel {
                1 => super::replay::note_cp_write(addr, 4),
                2..=4 => super::replay::note_cp_write(addr, 8),
                _ => {}
            }
        }
        let gfx = self.watch;
        self.pending.push(EopAction { addr, data_sel, lo, hi, interrupt, gfx, occl: None });
        // (A recording worker's or the run planner's CP: its queued writes are
        // not the graphics CP's to publish -- `tune par_eop`.)
        if matches!(data_sel, 1 | 2) && !matches!(self.name.as_str(), "gfx-par" | "gfx-plan") {
            self.note_release(addr);
            self.publish_pending();
        }
    }

    /// Makes this CP's queued writes with known data visible to the other
    /// queues' waits (`queued_label_value`, `request_commit`) and wakes
    /// waiters.
    fn publish_pending(&self) {
        if crate::tune::get(crate::tune::CROSS_WAITS) == 0 && !early_release() {
            return;
        }
        let writes = self.pending.iter().filter(|p| matches!(p.data_sel, 1 | 2)).map(|p| (p.addr, p.data_sel, p.lo, p.hi));
        let mut g = QUEUED.lock();
        match g.iter_mut().find(|(q, _)| *q == self.queue) {
            Some((_, v)) => {
                v.clear();
                v.extend(writes);
            }
            None => g.push((self.queue, writes.collect())),
        }
        drop(g);
        super::render::labels_changed();
    }

    /// Orders a direct memory access by the CP with end-of-pipe writes that
    /// are queued here or still in flight.
    #[track_caller]
    fn order_access(&mut self, hooks: &mut dyn Hooks, addr: u64, len: u64) {
        let t0 = Stamp::now();
        if self.pending_overlaps(addr, len) {
            self.commit(hooks);
        }
        hooks.sync_range(self, addr, len);
        note_sync(std::panic::Location::caller().line(), t0);
    }

    /// `order_access` for a CP write: also waits until GPU work recorded
    /// earlier no longer reads the memory in place.
    #[track_caller]
    fn order_write(&mut self, hooks: &mut dyn Hooks, addr: u64, len: u64) {
        if !self.dry {
            super::replay::note_cp_write(addr, len);
        }
        self.order_access(hooks, addr, len);
        let t0 = Stamp::now();
        hooks.sync_write(self, addr, len);
        note_sync(std::panic::Location::caller().line(), t0);
    }

    /// The value this CP's queued end-of-pipe writes leave at `addr` (the
    /// last one covering it), if any.
    fn own_pending_value(&self, addr: u64) -> Option<u32> {
        let mut val = None;
        for p in &self.pending {
            let n = match p.data_sel {
                1 => 4,
                2..=4 => 8,
                _ => continue,
            };
            if addr < p.addr || addr + 4 > p.addr + n {
                continue;
            }
            val = match p.data_sel {
                1 => Some(p.lo),
                2 => Some(if addr == p.addr { p.lo } else { p.hi }),
                _ => None,
            };
        }
        val
    }

    pub(super) fn pending_overlaps(&self, addr: u64, len: u64) -> bool {
        self.pending.iter().any(|p| p.overlaps(addr, len))
    }

    /// Hands the queued end-of-pipe events to the renderer, which performs
    /// them in order once the work recorded before them has completed.
    #[track_caller]
    pub fn commit(&mut self, hooks: &mut dyn Hooks) {
        if self.pending.is_empty() {
            return;
        }
        // (SOTC_PERF: commits - each closes the renderer's batch - by the
        // line that asked, per queue class.)
        if super::render::perf_on() {
            let line = std::panic::Location::caller().line();
            *COMMIT_SITES.lock().get_or_insert_with(std::collections::HashMap::new).entry((self.queue == 0, line)).or_default() += 1;
        }
        let actions = std::mem::take(&mut self.pending);
        hooks.commit(self, actions);
        // (In flight now: `pending_label_value` sees them.)
        if let Some((_, v)) = QUEUED.lock().iter_mut().find(|(q, _)| *q == self.queue) {
            v.clear();
        }
    }

    /// WAIT_REG_MEM; `nonblocking`: false (nothing done but committing our
    /// queued writes, the stream not to advance) when the wait would block.
    fn wait_reg_mem(&mut self, body: &[u32], hooks: &mut dyn Hooks, nonblocking: bool) -> bool {
        let func = body[0] & 7;
        let mem = body[0] & (1 << 4) != 0;
        let addr = (body[1] as u64 & !3) | ((body[2] as u64 & 0xFFFF) << 32);
        let reference = body[3];
        let mask = body[4];
        self.stats.waits += 1;
        if !mem {
            return true; // register polls: our registers never change asynchronously
        }
        if !guest_ok(addr, 4) {
            crate::error!("{}: WAIT_REG_MEM on invalid address {:#x}", self.name, addr);
            return true;
        }
        let test = |v: u32| -> bool {
            let v = v & mask;
            match func {
                0 => true,
                1 => v < reference,
                2 => v <= reference,
                3 => v == reference,
                4 => v != reference,
                5 => v >= reference,
                6 => v > reference,
                _ => true,
            }
        };
        // (Time not met at once: per queue, SOTC_PERF.)
        struct Timed(usize, Stamp);
        impl Drop for Timed {
            fn drop(&mut self) {
                super::render::QUEUE_WAIT_REG_NS[self.0 & 63].fetch_add(self.1.elapsed_ns(), std::sync::atomic::Ordering::Relaxed);
            }
        }
        let first = test(unsafe { rd(addr) });
        let _timed = (!first).then(|| Timed(self.queue, Stamp::now()));
        // (`tune spec_probe`: a blocking wait's answer and its time.)
        struct ProbeTime(u8, Stamp);
        impl Drop for ProbeTime {
            fn drop(&mut self) {
                super::spec_note(self.0, self.1.elapsed_ns());
            }
        }
        let mut _probe: Option<ProbeTime> = None;
        if !first {
            static VIRTUAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let virtual_waits = *VIRTUAL.get_or_init(|| std::env::var("SOTC_VIRTUAL_WAITS").map(|v| v != "0").unwrap_or(true));
            let inbatch = crate::tune::get(crate::tune::INBATCH_WAITS) != 0;
            // The title's "end-of-pipe label, then wait for it" drain, with
            // the label write still queued here: met in GPU order by a full
            // barrier in the current batch; the queued writes stay queued
            // (committed at the next commit point, at the latest when this
            // submission ends) instead of closing the batch per drain.
            // Every path that can block commits first, so nothing waits on
            // writes held here (SOTC_INBATCH_WAITS=0: commit at every drain).
            if virtual_waits && inbatch && self.own_pending_value(addr).is_some_and(|v| test(v)) {
                self.stats.inbatch_waits += 1;
                self.label_log(format_args!("wait {addr:#x} func {func} ref {reference:#x}: in batch (own queued write)"));
                hooks.order_barrier(self);
                return true;
            }
            // Another queue's queued writes: the same, without committing ours.
            if virtual_waits && cross_waits_for(self.queue) && queued_label_value(addr, self.queue).is_some_and(|v| test(v)) {
                self.stats.cross_waits += 1;
                self.label_log(format_args!("wait {addr:#x} func {func} ref {reference:#x}: in batch (another queue's queued write)"));
                hooks.order_barrier(self);
                return true;
            }
            // (`tune early_release`: another queue's queued writes would meet
            // it; that queue commits them at its next packet.)
            if virtual_waits && early_release() {
                request_commit(addr, self.queue, &test);
            }
            // The awaited value may come from our own queued end-of-pipe
            // writes or from shader writes not yet written back.
            self.commit(hooks);
            // When our in-flight end-of-pipe writes will produce a satisfying
            // value, the wait is met in GPU order: everything recorded after
            // it executes after them on the queue. Memory the CP itself reads
            // later is synchronized where it is read (SOTC_VIRTUAL_WAITS=0:
            // always stall until the write happened).
            if virtual_waits && super::render::pending_label_value(addr).is_some_and(|v| test(v)) {
                self.stats.virtual_waits += 1;
                self.label_log(format_args!("wait {addr:#x} func {func} ref {reference:#x}: virtual (submitted write)"));
                return true;
            }
            if self.queue == 0 && self.watch && !self.dry && crate::tune::get(crate::tune::SPEC_PROBE) != 0 {
                _probe = Some(ProbeTime(super::spec_probe(addr, func, reference, mask), Stamp::now()));
            }
            let t0 = Stamp::now();
            hooks.sync_range(self, addr, 4);
            note_sync(line!(), t0);
            // (A replayed frame: a wait on a label only the CPU writes, or
            // one blocked past the replay's limit, passes - `replay`.)
            if super::replay::replaying() && !test(unsafe { rd(addr) }) {
                let at = self.cur_packet.0;
                let passed = if nonblocking {
                    super::replay::resumable_wait(self.queue, at, addr, || format!("{} wait {addr:#x} func {func} ref {reference:#x} mask {mask:#x}, value {:#x}", self.name, unsafe { rd(addr) }))
                } else {
                    super::replay::pass_wait(at, addr)
                };
                if passed {
                    return true;
                }
            }
            // (Resumable queues: not met - tried again later, counted then.
            // The queue's phase names the wait whichever thread runs it.)
            if nonblocking && !test(unsafe { rd(addr) }) {
                self.stats.waits -= 1;
                super::set_qphase(self.queue, super::phase::WAIT_REG_MEM, addr);
                return false;
            }
        }
        if self.watch {
            super::set_phase(super::phase::WAIT_REG_MEM, addr);
        } else if self.queue != 0 {
            super::set_qphase(self.queue, super::phase::WAIT_REG_MEM, addr);
        }
        let start = Instant::now();
        // (`timeline`: the wait as a span, with the track whose batch wrote
        // the label -- or met by a write submitted or queued, not done.)
        struct TlWait(Option<i64>, &'static str, u64, std::cell::Cell<&'static str>);
        impl Drop for TlWait {
            fn drop(&mut self) {
                if self.0.is_some() {
                    let (addr, how) = (self.2, self.3.get());
                    super::timeline::end(self.1, self.0, || if how.is_empty() { format!("wait: label {addr:#x} (written by {})", super::timeline::label_writer(addr)) } else { format!("wait: label {addr:#x} ({how})") });
                }
            }
        }
        let tl_wait = TlWait(if self.dry { None } else { super::timeline::mark() }, super::timeline::cp_track(self.queue), addr, std::cell::Cell::new(""));
        let mut warned = false;
        let mut spins = 0u32;
        static VIRTUAL_POLL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let virtual_waits = *VIRTUAL_POLL.get_or_init(|| std::env::var("SOTC_VIRTUAL_WAITS").map(|v| v != "0").unwrap_or(true));
        // (SOTC_PERF: polls over 0.5 ms by queue, condition and values.)
        struct Poll {
            queue: usize,
            func: u32,
            reference: u32,
            before: u32,
            addr: u64,
            start: Instant,
            polled: std::cell::Cell<bool>,
            /// Since this CP's last queued label write.
            gap: Option<Duration>,
        }
        impl Drop for Poll {
            fn drop(&mut self) {
                let us = self.start.elapsed().as_micros() as u64;
                // (The graphics CP's waits over 0.5 ms: how long it had worked
                // since queuing its last label write - what another queue
                // released by it could have recorded alongside.)
                if self.queue == 0 && us >= 500 && super::render::perf_on() {
                    if let Some(g) = self.gap {
                        let g = g.as_micros() as u64;
                        CHAIN_GAPS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        CHAIN_GAPS[1].fetch_add(g, std::sync::atomic::Ordering::Relaxed);
                        CHAIN_GAPS[2].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
                        let b = match g { 0..100 => 3, 100..500 => 4, 500..1000 => 5, 1000..2000 => 6, _ => 7 };
                        CHAIN_GAPS[b].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                if self.polled.get() && us >= 500 && super::render::perf_on() {
                    let after = unsafe { rd(self.addr) };
                    let mut g = POLLS.lock();
                    let e = g.get_or_insert_with(Default::default).entry((self.queue, self.func, self.reference, self.before, after)).or_default();
                    e.0 += 1;
                    e.1 += us;
                }
            }
        }
        let poll = Poll { queue: self.queue, func, reference, before: unsafe { rd(addr) }, addr, start, polled: std::cell::Cell::new(false), gap: self.last_label_queued.take().map(|t| start.saturating_duration_since(t)) };
        let mut seen = super::render::label_gen();
        // (`tune cs_on_gfx`: the graphics CP goes on with the compute queues
        // that can - what it waits for is often their work - instead of
        // sleeping until they have recorded it; first right after its
        // commit.)
        // (Mode 3: the compute service thread runs them, not this one.)
        let inline = self.watch && !self.dry && !matches!(crate::tune::get(crate::tune::CS_ON_GFX), 0 | 3);
        while !test(unsafe { rd(addr) }) {
            poll.polled.set(true);
            spins += 1;
            if spins < 64 && !(inline && spins == 1) {
                std::hint::spin_loop();
            } else {
                let ran = inline && super::run_compute_inline(&mut || test(unsafe { rd(addr) }) || (virtual_waits && super::render::pending_label_value(addr).is_some_and(|v| test(v))));
                // Until a batch is submitted or completes or a CP writes
                // memory; the title's CPU writes are polled for every 100 us.
                // (The first, early inline attempt: spinning goes on after it.)
                if !ran && spins >= 64 {
                    super::render::wait_labels(seen, Duration::from_micros(100));
                }
                seen = super::render::label_gen();
                // Another queue may meanwhile have recorded the end-of-pipe
                // write that satisfies the wait: met in GPU order from then
                // on (as above), without waiting for that work to execute.
                if virtual_waits && super::render::pending_label_value(addr).is_some_and(|v| test(v)) {
                    self.stats.virtual_waits += 1;
                    self.label_log(format_args!("wait {addr:#x} func {func} ref {reference:#x}: virtual after {} us", start.elapsed().as_micros()));
                    tl_wait.3.set("met by a submitted write");
                    return true;
                }
                if virtual_waits && cross_waits_for(self.queue) && queued_label_value(addr, self.queue).is_some_and(|v| test(v)) {
                    self.stats.cross_waits += 1;
                    self.label_log(format_args!("wait {addr:#x} func {func} ref {reference:#x}: in batch after {} us (another queue's queued write)", start.elapsed().as_micros()));
                    tl_wait.3.set("met by a queued write");
                    hooks.order_barrier(self);
                    return true;
                }
                if virtual_waits && early_release() {
                    request_commit(addr, self.queue, &test);
                }
            }
            if super::replay::replaying() && super::replay::force_wait(self.cur_packet.0, start, || format!("{} wait {addr:#x} func {func} ref {reference:#x} mask {mask:#x}, value {:#x}", self.name, unsafe { rd(addr) })) {
                return true;
            }
            if !warned && start.elapsed() > Duration::from_millis(250) {
                warned = true;
                crate::warn!(
                    "{}: WAIT_REG_MEM still waiting on {:#x} (value {:#x}, func {}, ref {:#x}, mask {:#x}) markers {:?}",
                    self.name,
                    addr,
                    unsafe { rd(addr) },
                    func,
                    reference,
                    mask,
                    self.markers
                );
            }
        }
        self.label_log(format_args!("wait {addr:#x} func {func} ref {reference:#x}: met after {} us", start.elapsed().as_micros()));
        // (`tune ww_clock`: met by memory - our own queued and submitted
        // label writes return above - holding a value our writes did not
        // leave there: maybe the title's CPU release after data the
        // commands behind the wait read, so they validate again: a new CPU
        // epoch. A resumable queue's wait met at a later try comes here.)
        if func != 0 && !self.dry && crate::tune::get(crate::tune::WW_CLOCK) != 0 {
            let v = unsafe { rd(addr) };
            if !super::render::own_label_holds(addr, v) {
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                    crate::info!("{}: wait {addr:#x} func {func} ref {reference:#x} mask {mask:#x} met by {v:#x}, not our write: new CPU epoch (first {})", self.name, if first { "test" } else { "after waiting" });
                }
                hooks.cpu_released(self);
            }
        }
        true
    }

    /// MEM_SEMAPHORE: 64-bit memory semaphore. Signal increments it (or sets
    /// it to 1 for write-type signals); wait blocks until it is non-zero and
    /// then decrements it.
    fn mem_semaphore(&mut self, body: &[u32], hooks: &mut dyn Hooks) {
        use std::sync::atomic::{AtomicU64, Ordering};
        let addr = (body[0] as u64 & !7) | ((body[1] as u64 & 0xFFFF) << 32);
        let sel = body[1] >> 29;
        let write_signal = (body[1] >> 20) & 1 != 0;
        if !guest_ok(addr, 8) {
            crate::error!("{}: MEM_SEMAPHORE on invalid address {:#x}", self.name, addr);
            return;
        }
        self.order_write(hooks, addr, 8);
        let sem = unsafe { &*(addr as *const AtomicU64) };
        match sel {
            6 => {
                if write_signal {
                    sem.store(1, Ordering::SeqCst);
                } else {
                    sem.fetch_add(1, Ordering::SeqCst);
                }
                super::render::labels_changed();
            }
            7 => {
                // Our own queued end-of-pipe work may be what signals it.
                if sem.load(Ordering::SeqCst) == 0 {
                    self.commit(hooks);
                }
                let start = Instant::now();
                let mut warned = false;
                let mut seen = super::render::label_gen();
                loop {
                    let v = sem.load(Ordering::SeqCst);
                    if v != 0 && sem.compare_exchange(v, v - 1, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
                        break;
                    }
                    if v == 0 {
                        super::render::wait_labels(seen, Duration::from_micros(100));
                        seen = super::render::label_gen();
                    }
                    if !warned && start.elapsed() > Duration::from_millis(250) {
                        warned = true;
                        crate::warn!("{}: MEM_SEMAPHORE wait on {:#x} still blocked", self.name, addr);
                    }
                }
            }
            other => crate::warn!("{}: MEM_SEMAPHORE select {} unsupported", self.name, other),
        }
    }

    fn dma_data(&mut self, body: &[u32]) {
        let src_sel = (body[0] >> 29) & 3;
        let dst_sel = (body[0] >> 20) & 3;
        let src = (body[1] as u64) | ((body[2] as u64) << 32);
        let dst = (body[3] as u64) | ((body[4] as u64) << 32);
        let bytes = (body[5] & 0x1F_FFFF) as u64;
        let sas = body[5] & (1 << 26) != 0;
        let das = body[5] & (1 << 27) != 0;
        let saic = body[5] & (1 << 28) != 0;
        let daic = body[5] & (1 << 29) != 0;
        if das {
            // Destination is register space (byte offset).
            let reg = (dst as u32) >> 2;
            let words = (bytes / 4) as u32;
            // (A run of memory words into one register file: copied at once;
            // ~5% of the graphics CP went into loading them word by word.)
            if src_sel == 0 && !sas && !saic && !daic && words != 0 && guest_ok(src, bytes) && !reg_watching() && crate::tune::get(crate::tune::DMA_REG_BULK) != 0 {
                if let Some(run) = self.regs.run_mut(reg, words) {
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, run.as_mut_ptr() as *mut u8, words as usize * 4) };
                    // (Context registers written: their generation moves, as
                    // for register writes.)
                    if (0xA000..0xA400).contains(&reg) {
                        self.regs.ctx_gen += 1;
                    }
                    return;
                }
            }
            let word = |i: u32| match src_sel {
                2 => body[1],
                0 if !sas && guest_ok(src, bytes) => unsafe { rd(src + if saic { 0 } else { i as u64 * 4 }) },
                _ => 0,
            };
            // (All words into one register - the title's L2 prefetches
            // stream shader code into 0xC08B this way, up to ~1,000 words
            // per draw - leave only the last: one write. ~4.5% of the
            // graphics CP went into the word-by-word loop.)
            if daic && words > 1 && !reg_watching() && crate::tune::get(crate::tune::DMA_REG_LAST) != 0 {
                self.write_reg(reg, word(words - 1));
                return;
            }
            for i in 0..words {
                self.write_reg(reg + if daic { 0 } else { i }, word(i));
            }
            return;
        }
        if dst_sel != 0 {
            crate::warn!("{}: DMA_DATA dst_sel {} unsupported", self.name, dst_sel);
            return;
        }
        if !guest_ok(dst, bytes) {
            crate::error!("{}: DMA_DATA to invalid address {:#x}+{:#x}", self.name, dst, bytes);
            return;
        }
        match src_sel {
            0 if guest_ok(src, bytes) => unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, bytes as usize) },
            2 => {
                let words = bytes / 4;
                for i in 0..words {
                    unsafe { std::ptr::write_volatile((dst + i * 4) as *mut u32, body[1]) };
                }
            }
            _ => crate::warn!("{}: DMA_DATA src_sel {} unsupported", self.name, src_sel),
        }
    }

    /// SOTC_CEDE_LOG=<from seconds>:<n>: logs n CE/DE counter packets executed
    /// after that much process time (diagnostics).
    /// Debug: CP-side memory writes (and constant-RAM loads) overlapping
    /// SOTC_CP_WATCH=<lo>-<hi> (hex), logged while a frame is traced (all the
    /// time with SOTC_CP_WATCH_ALL=1; at most 20000 lines).
    /// Traced frames: label traffic (end-of-pipe writes, CP memory writes,
    /// WAIT_REG_MEM and how each was met), to follow cross-queue waits.
    fn label_log(&self, what: std::fmt::Arguments) {
        if super::render::trace_frame() {
            crate::info!("FRAME {} label {}", self.name, what);
        }
    }

    fn mem_log(&self, what: &str, addr: u64, len: u64, head: &[u32]) {
        static CFG: std::sync::OnceLock<Option<(u64, u64, bool)>> = std::sync::OnceLock::new();
        let Some((lo, hi, all)) = *CFG.get_or_init(|| {
            let v = std::env::var("SOTC_CP_WATCH").ok()?;
            let (a, b) = v.split_once('-')?;
            let p = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
            Some((p(a)?, p(b)?, std::env::var_os("SOTC_CP_WATCH_ALL").is_some()))
        }) else {
            return;
        };
        if addr >= hi || addr + len.max(1) <= lo || !(all || super::render::trace_frame()) {
            return;
        }
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20000 {
            crate::info!("{}: CPWATCH {} {:#x}+{:#x} at {:#x}{} [{}]", self.name, what, addr, len, self.cur_packet.0, if self.cur_packet.1 { " CE" } else { "" }, head.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" "));
        }
    }

    /// Debug (SOTC_CE_TRACE=1): constant-RAM writes, loads and dumps of the
    /// traced frame (byte offsets into CE RAM).
    fn ce_log(&self, what: &str, off: usize, data: &[u32]) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("SOTC_CE_TRACE").is_some()) || !super::render::trace_frame() {
            return;
        }
        crate::info!("{}: CE {} ram+{:#x} at {:#x} [{}]", self.name, what, off, self.cur_packet.0, data.iter().map(|w| format!("{w:x}")).collect::<Vec<_>>().join(" "));
    }

    fn cede_log(&self, what: &str, body: &[u32]) {
        static CFG: std::sync::OnceLock<Option<(f64, u32)>> = std::sync::OnceLock::new();
        let Some((from, limit)) = *CFG.get_or_init(|| {
            let v = std::env::var("SOTC_CEDE_LOG").ok()?;
            let (a, b) = v.split_once(':')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        }) else {
            return;
        };
        if crate::log::elapsed_ms() < from * 1000.0 {
            return;
        }
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < limit {
            crate::info!("{}: {} {:x?} at {:#x}{} (ce {} de {})", self.name, what, body, self.cur_packet.0, if self.cur_packet.1 { " CE" } else { "" }, self.ce_count, self.de_count);
        }
    }

    /// One indirect draw: arguments {count, instances, start (index or
    /// vertex), [base vertex,] start instance} from guest memory (possibly
    /// written by earlier GPU work). The CP passes the vertex and instance
    /// offsets to the shaders through the user-data registers at
    /// `vtx_loc` / `inst_loc` (offsets from the SH register base).
    fn draw_indirect(&mut self, hooks: &mut dyn Hooks, addr: u64, indexed: bool, vtx_loc: u32, inst_loc: u32) {
        self.stats.draws += 1;
        let len = if indexed { 20 } else { 16 };
        // (Not behind this CP's own queued end-of-pipe writes of them.)
        if crate::tune::get(crate::tune::INDIRECT_DRAW_GPU) != 0 && guest_ok(addr, len) && !self.pending_overlaps(addr, len) && hooks.draw_indirect_gpu(self, addr, indexed, vtx_loc, inst_loc) {
            self.stats.indirect_draws_gpu += 1;
            return;
        }
        // (A dry run reads the arguments as they are now: its preparations
        // hold for the graphics CP's draw when they are unchanged then.)
        if !self.dry {
            self.order_access(hooks, addr, len);
        }
        if !guest_ok(addr, len) {
            if !self.dry {
                crate::error!("{}: indirect draw arguments at invalid address {:#x}", self.name, addr);
            }
            return;
        }
        // (On the stack: a vector here was a heap allocation and free per
        // indirect draw, ~0.9% of the graphics thread in the Shrine.)
        let mut w = [0u32; 5];
        for (i, x) in w.iter_mut().take((len / 4) as usize).enumerate() {
            *x = self.arg_word(addr + i as u64 * 4);
        }
        let (count, mut instances) = (w[0], w[1]);
        if instances == 0 && count != 0 && crate::tune::get(crate::tune::INDIRECT_FORCE) != 0 {
            instances = 1;
        }
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let work = count as u64 * instances as u64;
        if !self.dry && super::render::trace_frame() {
            crate::info!(
                "FRAME {} indirect draw args {:x?} at {:#x} (index base {:#x} type {}, base vertex SGPR {vtx_loc:#x}, start instance SGPR {inst_loc:#x}){}",
                if indexed { "indexed" } else { "auto" },
                &w[..(len / 4) as usize],
                addr,
                self.index_base,
                self.index_type,
                if work == 0 { " (nothing to draw)" } else { "" }
            );
        }
        if !self.dry && (N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 || work > 1 << 26) {
            crate::info!("{}: {} indirect draw args {:x?} at {:#x}", self.name, if indexed { "indexed" } else { "auto" }, &w[..(len / 4) as usize], addr);
        }
        if work > 1 << 26 || instances > 1 << 20 {
            // (A dry run prepares it anyway: arguments the GPU has not written
            // yet are whatever the memory held - their draws found no prepared
            // result.)
            if !self.dry {
                crate::error!("{}: indirect draw of {} vertices x {} instances skipped (implausible arguments)", self.name, count, instances);
                return;
            }
            if crate::tune::get(crate::tune::PREP_LOOSE_INDIRECT) == 0 {
                return;
            }
            DRY_IMPLAUSIBLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let (start, vtx_offset, start_inst) = if indexed { (w[2], w[3], w[4]) } else { (w[2], w[2], w[3]) };
        if vtx_loc != 0 {
            self.write_reg(pm4::SH_REG_BASE + vtx_loc, vtx_offset);
        }
        if inst_loc != 0 {
            self.write_reg(pm4::SH_REG_BASE + inst_loc, start_inst);
        }
        // (A dry run prepares the draw anyway: arguments the GPU writes
        // later may draw something by the time the graphics CP reads them.)
        if (count == 0 || instances == 0) && (!self.dry || crate::tune::get(crate::tune::PREP_LOOSE_INDIRECT) == 0) {
            return;
        }
        // The instance count applies to this draw only (a lasting garbage
        // count from GPU-written arguments would multiply later draws).
        let saved = self.num_instances;
        self.num_instances = instances;
        INDIRECT_DRAW.with(|c| c.set(true));
        INDIRECT_LOCS.with(|c| c.set((vtx_loc, inst_loc)));
        if indexed {
            let isz = if self.index_type == 1 { 4 } else { 2 };
            hooks.draw(self, "index2", count, self.index_base + start as u64 * isz);
        } else {
            hooks.draw(self, "auto", count, 0);
        }
        INDIRECT_DRAW.with(|c| c.set(false));
        INDIRECT_LOCS.with(|c| c.set((0, 0)));
        self.num_instances = saved;
    }

    /// A dword of draw arguments at guest `addr` (mapped): a dry run's
    /// through its overlay of the CP's own writes.
    fn arg_word(&self, addr: u64) -> u32 {
        if self.dry {
            let mut w = [0u32];
            super::shaders::dry_read(addr, &mut w);
            w[0]
        } else {
            unsafe { rd(addr) }
        }
    }

    /// DMA_DATA with GDS as source or destination (GDS addresses are byte
    /// offsets). Recorded in order with the GPU work.
    fn dma_gds(&mut self, body: &[u32], hooks: &mut dyn Hooks) {
        let src_sel = (body[0] >> 29) & 3;
        let dst_sel = (body[0] >> 20) & 3;
        let src = (body[1] as u64) | ((body[2] as u64) << 32);
        let dst = (body[3] as u64) | ((body[4] as u64) << 32);
        let bytes = body[5] & 0x1F_FFFF;
        let op = match (src_sel, dst_sel) {
            (2, 1) => GdsOp::Fill { offset: dst as u32, bytes, value: body[1] },
            (0, 1) if guest_ok(src, bytes as u64) => {
                if !self.pending_overlaps(src, bytes as u64) && hooks.gds_load_on_gpu(self, dst as u32, src, bytes) {
                    self.stats.dma_gpu += 1;
                    return;
                }
                self.order_access(hooks, src, bytes.max(4) as u64);
                GdsOp::Load { offset: dst as u32, src, bytes }
            }
            (1, 0) if guest_ok(dst, bytes as u64) => {
                // The store is recorded in queue order and lands after earlier
                // GPU writes of the range (in place, or as a write-back after
                // theirs); the commit below orders this CP's own end-of-pipe
                // writes first (`tune dma_gpu 0`: wait for the range as before).
                if crate::tune::get(crate::tune::DMA_GPU) == 0 {
                    self.order_access(hooks, dst, bytes.max(4) as u64);
                }
                GdsOp::Store { offset: src as u32, dst, bytes }
            }
            _ => {
                crate::warn!("{}: DMA_DATA src_sel {} dst_sel {} ({:#x} -> {:#x}, {} bytes) unsupported", self.name, src_sel, dst_sel, src, dst, bytes);
                return;
            }
        };
        // Earlier end-of-pipe writes precede the transfer.
        self.commit(hooks);
        hooks.gds(self, op);
    }

    fn copy_data(&mut self, body: &[u32]) {
        let src_sel = body[0] & 0xF;
        let dst_sel = (body[0] >> 8) & 0xF;
        let count64 = body[0] & (1 << 16) != 0;
        let src = (body[1] as u64) | ((body[2] as u64) << 32);
        let dst = (body[3] as u64) | ((body[4] as u64) << 32);
        let n = if count64 { 8 } else { 4 };
        let value: u64 = match src_sel {
            1 | 2 if guest_ok(src, n) => unsafe {
                if count64 { std::ptr::read_volatile(src as *const u64) } else { rd(src) as u64 }
            },
            5 => (body[1] as u64) | if count64 { (body[2] as u64) << 32 } else { 0 },
            9 => unsafe { core::arch::x86_64::_rdtsc() },
            _ => {
                crate::warn!("{}: COPY_DATA src_sel {} unsupported", self.name, src_sel);
                return;
            }
        };
        match dst_sel {
            1 | 2 | 5 if guest_ok(dst, n) => unsafe {
                if count64 {
                    std::ptr::write_volatile(dst as *mut u64, value)
                } else {
                    std::ptr::write_volatile(dst as *mut u32, value as u32)
                }
            },
            0 => self.write_reg(body[3], value as u32),
            _ => crate::warn!("{}: COPY_DATA dst_sel {} unsupported", self.name, dst_sel),
        }
    }
}

