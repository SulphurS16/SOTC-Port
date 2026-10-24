//! Compute pipeline prefetch.
//!
//! The first dispatch of a compute shader used to compile its pipeline on the
//! spot, stalling its queue (and, holding the renderer, every queue) for the
//! driver's compile: a cold start compiled 609 compute pipelines in 792 s,
//! one in 57 s (run 20261012-204642). Now, when work is submitted (graphics
//! submissions, compute ring doorbells), its packets are scanned for compute
//! dispatches -- the shader registers the dispatch uses come from type-0 and
//! SET_SH_REG writes, as the command processor tracks them -- and the first
//! dispatch of each shader configuration becomes a job: worker threads
//! translate the shader and create its pipeline in parallel, ahead of the
//! queue that will dispatch it. Each pipeline key has one owner (`claim`):
//! a dispatch whose pipeline a worker is building waits for it instead of
//! compiling it again; workers skip keys the renderer has or someone else is
//! building. `tune cs_prefetch 0` stops new scans.

use super::cp::{self, Regs};
use super::pm4::op;
use super::render::PipeParts;
use super::shaders::{self, StageRegs};
use gcn::translate::Stage;
use parking_lot::{Condvar, Mutex};
use std::collections::{HashMap, HashSet, VecDeque};

enum Job {
    /// Command buffers to scan (DE roots; their words, captured).
    Scan { roots: Vec<(u64, u32)>, captured: cp::Captured },
    /// A dispatch's shader registers.
    Compile(Box<Regs>),
}

#[derive(Default)]
struct State {
    jobs: VecDeque<Job>,
    /// Shader configurations already queued: (program, RSRC1, RSRC2,
    /// threads per group).
    seen: HashSet<(u64, u32, u32, u32, u32, u32)>,
    /// Pipeline keys being built (by a worker or a queue), built by a worker
    /// and not yet taken, and held by the renderer.
    building: HashSet<u64>,
    done: HashMap<u64, PipeParts>,
    known: HashSet<u64>,
    workers: usize,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static JOB_CV: Condvar = Condvar::new();
static DONE_CV: Condvar = Condvar::new();

/// Prefetched pipelines and the time queues waited for them (statistics).
pub static PREFETCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static TAKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WAIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn enabled() -> bool {
    crate::tune::get(crate::tune::CS_PREFETCH) != 0
}

fn push(job: Job) {
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(State::default);
    if st.workers == 0 {
        let n = std::env::var("SOTC_PREFETCH_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(3).clamp(1, 16);
        for i in 0..n {
            let _ = std::thread::Builder::new().name(format!("prefetch-{i}")).stack_size(16 << 20).spawn(move || worker(i));
        }
        st.workers = n;
        crate::info!("compute pipeline prefetch: {n} worker threads");
    }
    st.jobs.push_back(job);
    JOB_CV.notify_one();
}

/// A graphics submission's draw-engine buffers (`captured`: their words as
/// the command processor will execute them, if fetched).
pub fn scan_submission(roots: &[(u64, u32)], captured: &cp::Captured) {
    if enabled() && !roots.is_empty() {
        push(Job::Scan { roots: roots.to_vec(), captured: captured.clone() });
    }
}

/// Compute ring dwords [from, to) of a ring at `base` of `size_dw` dwords.
pub fn scan_ring(base: u64, size_dw: u32, from: u32, to: u32) {
    if !enabled() || from == to {
        return;
    }
    let roots = if to > from { vec![(base + from as u64 * 4, to - from)] } else { vec![(base + from as u64 * 4, size_dw - from), (base, to)] };
    push(Job::Scan { roots, captured: cp::Captured::new() });
}

/// Pipeline `key` for a dispatch about to run: built by a worker (taken),
/// or the caller's to build (`None`; it reports it with `built`). Waits while
/// a worker builds it.
pub fn claim(key: u64) -> Option<PipeParts> {
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(State::default);
    if st.building.contains(&key) {
        let t0 = std::time::Instant::now();
        while g.as_ref().is_some_and(|s| s.building.contains(&key)) {
            DONE_CV.wait(&mut g);
        }
        WAIT_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    let st = g.as_mut().unwrap();
    if let Some(p) = st.done.remove(&key) {
        st.known.insert(key);
        TAKEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return Some(p);
    }
    st.building.insert(key);
    None
}

/// A pipeline a worker has finished for `key`, without waiting (and without
/// claiming the key: see `claim` for building it).
pub fn take_done(key: u64) -> Option<PipeParts> {
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(State::default);
    let p = st.done.remove(&key)?;
    st.known.insert(key);
    TAKEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(p)
}

/// The caller of `claim` built pipeline `key` itself.
pub fn built(key: u64) {
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(State::default);
    st.building.remove(&key);
    st.known.insert(key);
    DONE_CV.notify_all();
}

fn worker(i: usize) {
    crate::log::set_thread_name(&format!("prefetch-{i}"));
    // (Preparing ahead is not executing: no texture LOD statistics.)
    super::lod_stats::set_quiet(true);
    loop {
        let job = {
            let mut g = STATE.lock();
            loop {
                if let Some(j) = g.as_mut().and_then(|s| s.jobs.pop_front()) {
                    break j;
                }
                JOB_CV.wait(&mut g);
            }
        };
        match job {
            Job::Scan { roots, captured } => {
                let captured = if captured.is_empty() { cp::capture(&roots) } else { captured };
                let mut regs = Regs::new();
                let mut found = Vec::new();
                for &(a, _) in &roots {
                    if let Some(words) = captured.get(&a) {
                        scan(words, &captured, &mut regs, 0, &mut found);
                    }
                }
                if !found.is_empty() {
                    let mut g = STATE.lock();
                    let st = g.get_or_insert_with(State::default);
                    for r in found {
                        st.jobs.push_back(Job::Compile(r));
                    }
                    JOB_CV.notify_all();
                }
            }
            Job::Compile(regs) => compile(&regs),
        }
    }
}

/// Follows a command buffer's packets: shader registers, indirect buffers
/// (draw engine), dispatches of configurations not seen before.
fn scan(words: &[u32], captured: &cp::Captured, regs: &mut Regs, depth: u32, found: &mut Vec<Box<Regs>>) {
    let mut i = 0usize;
    while i < words.len() {
        let h = words[i];
        match h >> 30 {
            0 => {
                let base = h & 0xFFFF;
                let n = ((h >> 16) & 0x3FFF) as usize + 1;
                for k in 0..n {
                    if let Some(&v) = words.get(i + 1 + k) {
                        set_sh(regs, base + k as u32, v);
                    }
                }
                i += 1 + n;
            }
            2 => i += 1,
            3 => {
                let n = ((h >> 16) & 0x3FFF) as usize + 1;
                let opcode = (h >> 8) & 0xFF;
                let body = &words[(i + 1).min(words.len())..(i + 1 + n).min(words.len())];
                match opcode {
                    op::SET_SH_REG if !body.is_empty() => {
                        let start = super::pm4::SH_REG_BASE + (body[0] & 0xFFFF);
                        for (k, &v) in body[1..].iter().enumerate() {
                            set_sh(regs, start + k as u32, v);
                        }
                    }
                    op::INDIRECT_BUFFER if body.len() >= 3 && depth < 8 => {
                        let addr = (body[0] as u64 & !3) | ((body[1] as u64 & 0xFFFF) << 32);
                        if let Some(w) = captured.get(&addr) {
                            scan(w, captured, regs, depth + 1, found);
                        }
                    }
                    op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT => note_dispatch(regs, found),
                    _ => {}
                }
                i += 1 + n;
            }
            _ => break,
        }
    }
}

fn set_sh(regs: &mut Regs, reg: u32, v: u32) {
    if (0x2C00..0x3000).contains(&reg) {
        regs.sh[(reg - 0x2C00) as usize] = v;
    }
}

fn note_dispatch(regs: &Regs, found: &mut Vec<Box<Regs>>) {
    let pgm = ((regs.sh(0x2E0C) as u64) | ((regs.sh(0x2E0D) as u64) << 32)) << 8;
    if pgm == 0 {
        return;
    }
    let k = (pgm, regs.sh(0x2E12), regs.sh(0x2E13), regs.sh(0x2E07), regs.sh(0x2E08), regs.sh(0x2E09));
    let mut g = STATE.lock();
    if g.get_or_insert_with(State::default).seen.insert(k) {
        found.push(Box::new(regs.clone()));
    }
}

fn compile(regs: &Regs) {
    // (The descriptors the shader reads are read now, at submission: a table
    // the GPU writes later in the frame makes a different specialization --
    // a pipeline nothing takes; the dispatch builds its own.)
    let Ok(cs) = shaders::prepare(&StageRegs { stage: Stage::Compute, regs }) else { return };
    let key = cs.translated.key_hash ^ cs.addr;
    {
        let mut g = STATE.lock();
        let st = g.get_or_insert_with(State::default);
        if st.known.contains(&key) || st.building.contains(&key) || st.done.contains_key(&key) {
            return;
        }
        st.building.insert(key);
    }
    let made = super::render::build_compute_pipeline(&cs, true);
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(State::default);
    st.building.remove(&key);
    match made {
        Ok(p) => {
            st.done.insert(key, p);
            PREFETCHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Err(e) => crate::warn!("compute pipeline prefetch for cs {:#x}: {e}", cs.addr),
    }
    DONE_CV.notify_all();
}
