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
use super::shaders::{self, Prepared, StageRegs};
use gcn::translate::Stage;
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Results a queue keeps at most (the oldest go first).
const MAX_RESULTS: usize = 1024;

struct Entry {
    /// `CommandProcessor::command_pos` of the dispatch packet.
    pos: u64,
    key: u64,
    /// The CPU epoch the shader code was checked in (`take`).
    epoch: u64,
    prep: Result<Prepared, String>,
    log: shaders::DryLog,
}

/// A queue's dry run: its command processor, the ring position it reached
/// and the dwords it ran in all.
struct DryRun {
    cp: CommandProcessor,
    at: u32,
    done: u64,
}

/// A compute queue's results and the dry run making them (used by the
/// queue's thread only).
#[derive(Default)]
pub struct Ahead {
    dry: Mutex<Option<DryRun>>,
    results: Mutex<VecDeque<Entry>>,
    /// The dry run is stepping (`run`); whether its last run prepared, and
    /// the dwords rung in all it had run through then (SOTC_PERF: why a
    /// dispatch found no result, `MISSES`).
    running: AtomicBool,
    prepared: AtomicBool,
    covered: AtomicU64,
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
    prepare: bool,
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
        let mut q = self.results.lock();
        if q.len() >= MAX_RESULTS {
            q.pop_front();
        }
        let epoch = super::REQUIRED_EPOCH.with(|r| r.get());
        q.push_back(Entry { pos: cp.command_pos(), key, epoch, prep, log });
        STATS[0].fetch_add(1, Ordering::Relaxed);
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
        DryRun { cp, at: 0, done: 0 }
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
    let mut hooks = CsHooks { results: &ahead.results, prepare };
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
