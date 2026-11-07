//! Compute queues' dispatches prepared ahead (`tune cs_prep_ahead`). While
//! the graphics CP runs a compute queue's work between its own packets
//! (`run_compute_inline`), the queue's thread waits; it now runs each range
//! of the queue's ring through a dry command processor of its own as soon as
//! it is rung -- the registers as the queue's CP will have them, from the
//! ring alone -- and prepares each dispatch's compute stage there. The
//! queue's CP takes a result by the packet's position and the registers'
//! key (`take`), validated as the graphics queue's prepared results are
//! (shader code and every guest dword preparation read unchanged) and
//! guarded against pending GPU writes as its own preparations are
//! (`Renderer::dispatch_inner`). The graphics CP prepared those dispatches
//! itself: ~4% of its time at Gaius (run 20261028-145105).

use super::cp::{CommandProcessor, EopAction, Engine, Hooks, Regs, Step, Stream};
use super::pm4::op;
use super::shaders::{self, Prepared, ResolvedRes, StageRegs};
use gcn::translate::{BindingKind, Stage};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Results a queue keeps at most (the oldest go first).
const MAX_RESULTS: usize = 1024;
/// Label writes and memory waits a queue keeps at most (`marks`).
const MAX_MARKS: usize = 4096;

struct Entry {
    /// `CommandProcessor::command_pos` of the dispatch packet.
    pos: u64,
    /// Its place in the queue's stream among the dry run's dispatches and
    /// marks (`promise`).
    seq: u64,
    key: u64,
    /// The CPU epoch the shader code was checked in (`take`).
    epoch: u64,
    prep: Result<Prepared, String>,
    log: shaders::DryLog,
}

/// What a dry run met besides dispatches, kept in stream order with them
/// (`promise`): writes of memory that end-of-pipe and end-of-shader events
/// and the CP perform (`sel` as an end-of-pipe write's data select: 1 the
/// dword `lo`, 2 the qword `lo`, `hi`), and memory waits.
#[derive(Clone, Copy, Debug)]
pub enum Mark {
    Write { addr: u64, sel: u32, lo: u32, hi: u32 },
    Wait { addr: u64, func: u32, reference: u32, mask: u32 },
}

/// A queue's dry run: its command processor, the ring position it reached
/// and the dwords it ran in all, and its stream count (`Entry::seq`).
struct DryRun {
    cp: CommandProcessor,
    at: u32,
    done: u64,
    seq: u64,
}

/// A compute queue's results and the dry run making them (used by the
/// queue's thread only).
#[derive(Default)]
pub struct Ahead {
    dry: Mutex<Option<DryRun>>,
    results: Mutex<VecDeque<Entry>>,
    marks: Mutex<VecDeque<(u64, Mark)>>,
    /// The dry run is stepping (`run`); whether its last run prepared, and
    /// the dwords rung in all it had run through then (SOTC_PERF: why a
    /// dispatch found no result, `MISSES`).
    running: AtomicBool,
    prepared: AtomicBool,
    covered: AtomicU64,
}

impl Ahead {
    /// Forgets the dry run and its results (a replayed frame restored the
    /// queue's command processor: the next run starts again from its
    /// registers and position).
    pub fn reset(&self) {
        *self.dry.lock() = None;
        self.results.lock().clear();
        self.marks.lock().clear();
        self.prepared.store(false, Ordering::Relaxed);
        self.covered.store(0, Ordering::Relaxed);
    }
}

/// Dispatches prepared, taken, without a result, with one that did not
/// validate; dry runs that started again from the queue CP's registers or
/// skipped ahead (lagging by half a ring), and the dry-run time (ns)
/// (SOTC_PERF).
pub static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Dispatches without a result (SOTC_PERF): the dry run under way, its
/// last run without preparing (the graphics CP was not running the
/// queues), the range not run yet (the queue's thread not back), run
/// through with none at that position.
pub static MISSES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

struct CsHooks<'a> {
    results: &'a Mutex<VecDeque<Entry>>,
    marks: &'a Mutex<VecDeque<(u64, Mark)>>,
    prepare: bool,
    seq: u64,
}

impl CsHooks<'_> {
    fn prepare(&mut self, cp: &CommandProcessor) {
        if !self.prepare {
            return;
        }
        let regs = &cp.regs;
        let key = super::prepahead::dispatch_key(regs);
        shaders::dry_begin();
        let prep = shaders::prepare(&StageRegs { stage: Stage::Compute, regs });
        let log = shaders::dry_end();
        if crate::tune::get(crate::tune::CS_PIPE_AHEAD) != 0 {
            if let Ok(c) = &prep {
                super::render::ahead_dispatch(c);
            }
        }
        let mut q = self.results.lock();
        if q.len() >= MAX_RESULTS {
            q.pop_front();
        }
        let epoch = super::REQUIRED_EPOCH.with(|r| r.get());
        self.seq += 1;
        q.push_back(Entry { pos: cp.command_pos(), seq: self.seq, key, epoch, prep, log });
        STATS[0].fetch_add(1, Ordering::Relaxed);
    }

    fn mark(&mut self, m: Mark) {
        self.seq += 1;
        let mut q = self.marks.lock();
        if q.len() >= MAX_MARKS {
            q.pop_front();
        }
        q.push_back((self.seq, m));
    }
}

impl Hooks for CsHooks<'_> {
    fn draw(&mut self, _cp: &CommandProcessor, _kind: &'static str, _count: u32, _index_addr: u64) {}
    fn dispatch(&mut self, cp: &CommandProcessor, _x: u32, _y: u32, _z: u32) {
        self.prepare(cp);
    }
    // (The queue's CP dispatches it from GPU-read arguments, or reads them
    // and dispatches: the same packet, the same result.)
    fn dry_dispatch_indirect(&mut self, cp: &CommandProcessor) {
        self.prepare(cp);
    }
    fn dry_write(&mut self, addr: u64, data: &[u32]) {
        shaders::dry_write(addr, data);
    }
    // (Label writes and memory waits, for `promise`; only while preparing.)
    fn dry_emit(&mut self, opcode: u32, body: &[u32], _addr: u64, _constant: bool) {
        if !self.prepare {
            return;
        }
        match opcode {
            op::EVENT_WRITE_EOP if body.len() >= 5 => {
                let addr = (body[1] as u64) | ((body[2] as u64 & 0xFFFF) << 32);
                self.mark(Mark::Write { addr, sel: (body[2] >> 29) & 7, lo: body[3], hi: body[4] });
            }
            op::RELEASE_MEM if body.len() >= 6 => {
                let addr = (body[2] as u64) | ((body[3] as u64) << 32);
                self.mark(Mark::Write { addr, sel: (body[1] >> 29) & 7, lo: body[4], hi: body[5] });
            }
            op::EVENT_WRITE_EOS if body.len() >= 4 && (body[2] >> 29) & 7 == 2 => {
                let addr = (body[1] as u64) | ((body[2] as u64 & 0xFFFF) << 32);
                self.mark(Mark::Write { addr, sel: 1, lo: body[3], hi: 0 });
            }
            op::WRITE_DATA if body.len() >= 4 && matches!((body[0] >> 8) & 0xF, 1 | 2 | 5) => {
                let one_addr = body[0] & (1 << 16) != 0;
                let addr = (body[1] as u64) | ((body[2] as u64) << 32);
                for (i, &v) in body[3..].iter().enumerate() {
                    let a = if one_addr { addr } else { addr + i as u64 * 4 };
                    self.mark(Mark::Write { addr: a, sel: 1, lo: v, hi: 0 });
                }
            }
            op::WAIT_REG_MEM if body.len() >= 5 && body[0] & (1 << 4) != 0 => {
                let addr = (body[1] as u64 & !3) | ((body[2] as u64 & 0xFFFF) << 32);
                self.mark(Mark::Wait { addr, func: body[0] & 7, reference: body[3], mask: body[4] });
            }
            _ => {}
        }
    }
    fn flush(&mut self, _cp: &CommandProcessor) {}
    fn commit(&mut self, _cp: &CommandProcessor, _actions: Vec<EopAction>) {}
    fn sync_range(&mut self, _cp: &CommandProcessor, _addr: u64, _len: u64) {}
}

/// Runs queue `vq`'s ring (`base`, `size` dwords) from where the dry run is
/// up to `rung_to` (`rung` dwords rung in all), preparing its dispatches
/// when `prepare` (the graphics CP runs the queue); otherwise only its
/// registers follow. On the queue's thread, before it waits or runs the
/// queue itself. Behind the queue's CP (`done` dwords executed in all: what
/// it executed may be rewritten by now -- a dry run read reused command
/// memory, run 20261028-231330), it starts again from that CP's registers
/// and read position, `resync`, taken while the CP is between ranges
/// (otherwise later).
pub fn run(ahead: &Ahead, vq: usize, base: u64, size: u32, rung_to: u32, rung: u64, done: u64, prepare: bool, resync: impl FnOnce() -> Option<(Regs, u32, u64)>) {
    let mut g = ahead.dry.lock();
    let d = g.get_or_insert_with(|| {
        let mut cp = CommandProcessor::new(&format!("acb-prep{vq}"));
        cp.dry = true;
        cp.queue = vq;
        DryRun { cp, at: 0, done: 0, seq: 0 }
    });
    if done > d.done {
        let Some((regs, at, total)) = resync() else { return };
        d.cp.regs = regs;
        (d.at, d.done) = (at, total);
        STATS[4].fetch_add(1, Ordering::Relaxed);
    }
    if d.at == rung_to {
        return;
    }
    let n = if rung_to > d.at { rung_to - d.at } else { size - d.at + rung_to } as u64;
    // (Lagging by half a ring, what it would read may be rewritten: the
    // registers go on from there as they are -- results made with stale
    // ones have other keys and go unused.)
    if rung.saturating_sub(d.done + n) > size as u64 / 2 {
        STATS[4].fetch_add(1, Ordering::Relaxed);
        d.at = rung_to;
        d.done = rung;
        ahead.prepared.store(false, Ordering::Relaxed);
        ahead.covered.store(d.done, Ordering::Relaxed);
        return;
    }
    ahead.running.store(true, Ordering::Relaxed);
    let t0 = std::time::Instant::now();
    // (Shader code checked again in this CPU epoch; the overlay holds the
    // CP's memory writes of this range for what later dispatches read.)
    super::REQUIRED_EPOCH.with(|r| r.set(super::CPU_EPOCH.load(Ordering::Acquire)));
    shaders::dry_clear();
    let mut hooks = CsHooks { results: &ahead.results, marks: &ahead.marks, prepare, seq: d.seq };
    let mut from = d.at;
    while from != rung_to {
        let end = if rung_to > from { rung_to } else { size };
        let mut s = Stream::new(base + from as u64 * 4, end - from);
        loop {
            match d.cp.step(&mut s, Engine::Compute, &mut hooks) {
                Step::Ok => {}
                // (A dry run does not wait; a counter wait would not be met.)
                Step::Blocked | Step::Done => break,
            }
        }
        from = if end == size { 0 } else { end };
    }
    d.seq = hooks.seq;
    d.at = rung_to;
    d.done += n;
    ahead.prepared.store(prepare, Ordering::Relaxed);
    ahead.covered.store(d.done, Ordering::Relaxed);
    ahead.running.store(false, Ordering::Relaxed);
    STATS[5].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// `tune cs_prep_ahead 3`: taken results compared with a preparation then
/// (SGPR data, resources, translation key): the same, differing.
pub static CHECKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Counts a taken result against a preparation then (`CHECKED`), logging the
/// first differences.
pub fn check(taken: &Result<Prepared, String>, now: &Result<Prepared, String>) {
    let same = match (taken, now) {
        (Ok(a), Ok(b)) => a.sgpr_data == b.sgpr_data && a.resources == b.resources && a.translated.key_hash == b.translated.key_hash,
        (Err(a), Err(b)) => a == b,
        _ => false,
    };
    CHECKED[!same as usize].fetch_add(1, Ordering::Relaxed);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if !same && LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
        let describe = |p: &Result<Prepared, String>| match p {
            Ok(p) => format!("cs {:#x} SGPR data {:x?}", p.addr, &p.sgpr_data[..p.sgpr_data.len().min(24)]),
            Err(e) => e.clone(),
        };
        crate::info!("compute prepared ahead differs from a preparation now: {} | now {}", describe(taken), describe(now));
    }
}

/// The prepared compute stage for queue `vq`'s dispatch at `pos` with these
/// registers, when one was made there and holds now (results before it are
/// dropped: the queue's CP is past them). `rung` (SOTC_PERF, on a miss): the
/// queue's dwords rung in all.
pub fn take(ahead: &Ahead, regs: &Regs, pos: u64, rung: impl FnOnce() -> u64) -> Option<Result<Prepared, String>> {
    let e = {
        let mut q = ahead.results.lock();
        let Some(i) = q.iter().position(|e| e.pos == pos) else {
            drop(q);
            STATS[2].fetch_add(1, Ordering::Relaxed);
            if crate::gpu::render::perf_on() {
                let why = if ahead.running.load(Ordering::Relaxed) {
                    0
                } else if !ahead.prepared.load(Ordering::Relaxed) {
                    1
                } else if ahead.covered.load(Ordering::Relaxed) < rung() {
                    2
                } else {
                    3
                };
                MISSES[why].fetch_add(1, Ordering::Relaxed);
            }
            return None;
        };
        q.drain(..i);
        q.pop_front()?
    };
    // (The marks the queue's CP has passed with it.)
    {
        let mut m = ahead.marks.lock();
        while m.front().is_some_and(|(s, _)| *s < e.seq) {
            m.pop_front();
        }
    }
    // (Code checked in a CPU epoch no older than the compute queues' now
    // holds: unchanged since - as the graphics CP's results, `prepahead`.)
    let code = match &e.prep {
        Ok(p) => e.epoch >= super::CS_EPOCH.load(Ordering::Acquire) || shaders::code_hash_now(&StageRegs { stage: Stage::Compute, regs }) == Some(p.code_hash),
        Err(_) => false,
    };
    if e.key != super::prepahead::dispatch_key(regs) || !code || !shaders::dry_valid(&e.log) {
        STATS[3].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    STATS[1].fetch_add(1, Ordering::Relaxed);
    Some(e.prep)
}

/// Whether `v` meets a memory wait's condition (`cp::wait_reg_mem`).
pub fn holds(func: u32, reference: u32, mask: u32, v: u32) -> bool {
    let v = v & mask;
    match func {
        1 => v < reference,
        2 => v <= reference,
        3 => v == reference,
        4 => v != reference,
        5 => v >= reference,
        6 => v > reference,
        _ => true,
    }
}

/// What the compute queues' dry runs say a memory wait for a label takes
/// (`tune spec_probe`): the queue whose queued write of the label meets the
/// wait (its first such in stream order), the dispatches ahead of that write
/// in its stream, and -- through the memory waits among them, not met yet
/// (`met`) -- those of the queues whose writes they wait for, transitively.
#[derive(Default, Debug)]
pub struct Promise {
    /// 0: complete; 1 no queued write meets the wait; 2 a wait ahead of it
    /// has no producer either; 3 a dispatch ahead was not prepared.
    pub why: u8,
    /// Queues (bit per virtual queue) whose work it takes.
    pub queues: u64,
    pub dispatches: u32,
    /// Buffer ranges written and read ([lo, hi)), image bases written and
    /// read (storage images: written).
    pub writes: Vec<(u64, u64)>,
    pub reads: Vec<(u64, u64)>,
    pub images_written: Vec<u64>,
    pub images_read: Vec<u64>,
}

pub fn promise(queues: &[(usize, &Ahead)], wait: (u64, u32, u32, u32), met: &dyn Fn(u64, u32, u32, u32) -> bool) -> Promise {
    let mut p = Promise::default();
    // (Per queue: its stream taken up to this place.)
    let mut upto: Vec<u64> = vec![0; queues.len()];
    let mut todo = vec![wait];
    let mut seen: Vec<(u64, u32, u32, u32)> = Vec::new();
    while let Some(w) = todo.pop() {
        if seen.contains(&w) {
            continue;
        }
        seen.push(w);
        let (addr, func, reference, mask) = w;
        let found = queues.iter().enumerate().find_map(|(k, (_, a))| {
            let marks = a.marks.lock();
            marks
                .iter()
                .find_map(|&(seq, m)| match m {
                    Mark::Write { addr: wa, sel, lo, hi } => {
                        let v = if wa == addr && matches!(sel, 1 | 2) {
                            Some(lo)
                        } else if sel == 2 && wa + 4 == addr {
                            Some(hi)
                        } else {
                            None
                        };
                        v.filter(|&v| holds(func, reference, mask, v)).map(|_| seq)
                    }
                    Mark::Wait { .. } => None,
                })
                .map(|seq| (k, seq))
        });
        let Some((k, s)) = found else {
            if p.why == 0 {
                p.why = if seen.len() == 1 { 1 } else { 2 };
            }
            continue;
        };
        if s <= upto[k] {
            continue;
        }
        let a = queues[k].1;
        p.queues |= 1 << (queues[k].0 & 63);
        for e in a.results.lock().iter().filter(|e| e.seq > upto[k] && e.seq < s) {
            p.dispatches += 1;
            match &e.prep {
                Ok(pr) => summarize(pr, &mut p),
                Err(_) => {
                    if p.why == 0 {
                        p.why = 3;
                    }
                }
            }
        }
        for &(seq, m) in a.marks.lock().iter() {
            if let Mark::Wait { addr: wa, func: f, reference: r, mask: mk } = m {
                if seq > upto[k] && seq < s && !met(wa, f, r, mk) {
                    todo.push((wa, f, r, mk));
                }
            }
        }
        upto[k] = s;
    }
    p
}

/// A prepared dispatch's buffers and images into `p`, written or read.
fn summarize(pr: &Prepared, p: &mut Promise) {
    let storage: smallvec::SmallVec<[usize; 8]> = pr
        .translated
        .out
        .bindings
        .iter()
        .filter_map(|b| match b.kind {
            BindingKind::StorageImage(i) => Some(i),
            _ => None,
        })
        .collect();
    for (i, r) in pr.resources.iter().enumerate() {
        match r {
            ResolvedRes::Buffer(v) => {
                let range = (v.base, v.base.saturating_add(v.size().max(1)));
                if pr.info.written_buffers.contains(&i) {
                    p.writes.push(range);
                } else {
                    p.reads.push(range);
                }
            }
            ResolvedRes::Image(t) => {
                if storage.contains(&i) {
                    p.images_written.push(t.base);
                } else {
                    p.images_read.push(t.base);
                }
            }
            ResolvedRes::Sampler(_) => {}
        }
    }
}
