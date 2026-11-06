//! Shader preparation ahead of the graphics CP (`tune prep_ahead`): the
//! `GPU-prep` thread runs each graphics submission through a second command
//! processor in dry mode (register state, indirect buffers, constant RAM and
//! the draw/dispatch hooks only; the CP's memory writes - constant RAM dumps,
//! WRITE_DATA - go to a private overlay) and prepares every draw's and
//! dispatch's shader stages (`shaders::prepare*`) before the graphics CP gets
//! there; indirect draws with the arguments in memory at that time (they set
//! user-data registers; until 2026-10-24 none were prepared: in gameplay
//! ~5,000 draws a second, nearly all of the graphics CP's own
//! preparations). The graphics CP takes a prepared result for a command
//! when the registers preparation reads hash the same, the shader code is
//! unchanged and every guest dword preparation read still has the value it
//! read (`shaders::dry_valid`); otherwise it prepares itself as before. Shader
//! preparation was ~8% of the graphics CP (profile 2026-10-14).
//!
//! Decoded submissions (`tune decoded_cp`): the dry run also hands the
//! graphics CP its submission decoded (`Decoded`): register writes and every
//! packet with effects, in execution order - indirect buffers followed, the
//! constant and draw engines interleaved as `CommandProcessor::run` does -
//! so the graphics CP executes them without parsing PM4
//! (`CommandProcessor::run_decoded`). Command words that a CP write earlier
//! in the submission changes (none seen in the title: its CP writes into
//! command memory land in data embedded there) are decoded only once the
//! graphics CP has executed that write (`dry_sync`), as when it parses them.

use super::cp::{CommandProcessor, Captured, EopAction, Hooks, Regs, Stream};
use super::shaders::{self, Prepared, StageRegs};
use gcn::translate::Stage;
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::hash::Hasher;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub type DrawPrep = (Result<Prepared, String>, Option<Result<Prepared, String>>);

enum Prep {
    Draw(DrawPrep),
    Dispatch(Result<Prepared, String>),
}

struct Entry {
    sub: u64,
    /// The graphics epoch the shader code was checked in (`shaders::program`).
    epoch: u64,
    key: u64,
    /// `draw_parts` of a draw's registers (SOTC_PERF; zero otherwise).
    parts: [u64; 4],
    /// For an indirect draw (`take`).
    indirect: bool,
    /// An indirect draw's `key` without its argument registers
    /// (`indirect_masked`): those registers and their values in the dry run.
    locs: Option<(u32, u32, u32, u32)>,
    /// The command's position in its submission
    /// (`CommandProcessor::command_pos`).
    pos: u64,
    /// Made by a job handed over early (`tune prep_early`; diagnostics).
    early: bool,
    prep: Prep,
    log: shaders::DryLog,
}

struct Job {
    sub: u64,
    dcb: Vec<(u64, u32)>,
    ccb: Vec<(u64, u32)>,
    captured: Arc<Captured>,
    decoded: Option<Arc<Decoded>>,
    /// Handed over when the title submitted it (`tune prep_early`): may be
    /// run before the graphics CP begins it; otherwise the prepare thread
    /// waits for that (`begin`).
    early: bool,
    /// No submission: a frame replay's request (`replay`).
    ctl: Option<super::replay::CpCtl>,
}

/// A submission decoded for the graphics CP, in chunks as the prepare thread
/// produces them. Operations: `[1 << 31 | n, reg, values...]` (registers
/// [reg, reg+n)) or `[opcode | constant << 8 | n << 16, address low, address
/// high, body...]` (a type-3 packet with an n-dword body).
pub struct Decoded {
    /// Chunks with the operation count at their end; whether all are in.
    chunks: Mutex<(VecDeque<(Vec<u32>, u64)>, bool)>,
    cv: Condvar,
    /// Operations the graphics CP has executed (`dry_sync`).
    executed: AtomicU64,
    spare: Mutex<Vec<Vec<u32>>>,
    /// Chunks taken (SOTC_PERF: waits for the first one).
    taken: AtomicU64,
}

impl Decoded {
    fn new() -> Decoded {
        Decoded { chunks: Mutex::new((VecDeque::new(), false)), cv: Condvar::new(), executed: AtomicU64::new(0), spare: Mutex::new(Vec::new()), taken: AtomicU64::new(0) }
    }

    /// The next chunk and the operation count at its end; None once the
    /// submission is through.
    pub fn next(&self) -> Option<(Vec<u32>, u64)> {
        let mut g = self.chunks.lock();
        let mut waited: Option<std::time::Instant> = None;
        let c = loop {
            if let Some(c) = g.0.pop_front() {
                break Some(c);
            }
            if g.1 {
                break None;
            }
            waited.get_or_insert_with(std::time::Instant::now);
            self.cv.wait(&mut g);
        };
        drop(g);
        // (SOTC_PERF: the graphics CP waiting for the prepare thread, and
        // for the first chunk of a submission.)
        let first = self.taken.fetch_add(1, Ordering::Relaxed) == 0;
        if let Some(t) = waited {
            let ns = t.elapsed().as_nanos() as u64;
            STATS[8].fetch_add(1, Ordering::Relaxed);
            STATS[9].fetch_add(ns, Ordering::Relaxed);
            if first {
                STATS[10].fetch_add(1, Ordering::Relaxed);
                STATS[11].fetch_add(ns, Ordering::Relaxed);
            }
        }
        c
    }

    /// The graphics CP has executed the first `n` operations.
    #[inline]
    pub fn executed_through(&self, n: u64) {
        self.executed.store(n, Ordering::Release);
    }

    /// A chunk's buffer back for reuse.
    pub fn recycle(&self, mut c: Vec<u32>) {
        c.clear();
        let mut s = self.spare.lock();
        if s.len() < 4 {
            s.push(c);
        }
    }

    fn publish(&self, words: &mut Vec<u32>, ops: u64, last: bool) {
        if !words.is_empty() {
            let fresh = self.spare.lock().pop().unwrap_or_else(|| Vec::with_capacity(CHUNK_WORDS + 512));
            let c = std::mem::replace(words, fresh);
            self.chunks.lock().0.push_back((c, ops));
        }
        if last {
            self.chunks.lock().1 = true;
        }
        self.cv.notify_one();
    }
}

/// Words per published chunk at most (~100 commands); the first chunk of a
/// submission is smaller, so the graphics CP starts early.
const CHUNK_WORDS: usize = 4096;
const FIRST_CHUNK_WORDS: usize = 256;

static JOBS: Mutex<VecDeque<Job>> = Mutex::new(VecDeque::new());
static JOBS_CV: Condvar = Condvar::new();
/// The prepare thread is on a job (set and cleared under `JOBS`' lock).
static BUSY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static RESULTS: Mutex<VecDeque<Entry>> = Mutex::new(VecDeque::new());
/// The newest submission handed to the prepare thread.
static SUB: AtomicU64 = AtomicU64::new(0);
/// The submission the graphics CP executes (`begin`): results of older ones
/// are stale, those of newer ones wait for theirs.
static CUR: AtomicU64 = AtomicU64::new(0);
/// The graphics CP's progress in its submission: draw-engine packets
/// executed up to its latest draw or dispatch (`progress`).
static PROGRESS: AtomicU64 = AtomicU64::new(0);

/// The worker chunks of the parallel run the graphics CP planned last: packet
/// addresses [from, to). The workers start at once in the run's middle, where
/// the dry run gets later: 1,400 of 22,000 commands a second found a result
/// there, while the rest of that work kept the dry run from getting ahead of
/// the graphics CP, 8.6% of its time in preparations of its own (the Shrine,
/// run 20261106-155947).
static WORKER_CHUNKS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// Commands left to the workers (SOTC_PERF).
pub static LEFT_TO_WORKERS: AtomicU64 = AtomicU64::new(0);

/// The graphics CP planned a run: its workers take [from, to).
pub fn note_worker_chunks(from: u64, to: u64) {
    WORKER_CHUNKS[0].store(from, Ordering::Relaxed);
    WORKER_CHUNKS[1].store(to, Ordering::Release);
}

/// The dry run's command is a recording worker's: nothing to prepare. Not
/// while pipelines compile: starting new ones early is worth its time then
/// (`ahead_draw`: a first visit's stalls).
fn workers_take(cp: &CommandProcessor) -> bool {
    if crate::tune::get(crate::tune::PREP_SKIP_CHUNKS) == 0 || super::pcompile::busy() {
        return false;
    }
    let at = cp.command_pos() >> 12;
    let take = at < WORKER_CHUNKS[1].load(Ordering::Acquire) && at >= WORKER_CHUNKS[0].load(Ordering::Relaxed);
    if take {
        LEFT_TO_WORKERS.fetch_add(1, Ordering::Relaxed);
    }
    take
}

/// The graphics CP at a draw or dispatch, `de_packets` into its submission:
/// the dry run prepares nothing it is past (`behind`). (A recording
/// worker's count is its own, never reset: the graphics CP counts its
/// chunk's packets when it takes over the end state, `tune
/// prep_par_progress`.)
pub fn progress(de_packets: u64) {
    if crate::tune::get(crate::tune::PREP_PAR_PROGRESS) != 0 && crate::gpu::render::recording_worker() {
        return;
    }
    PROGRESS.store(de_packets, Ordering::Release);
}

/// Whether the graphics CP is past the dry run's command (`de_packets` into
/// submission `sub`), or in a later submission: a result made now would not
/// be taken -- the dry run goes on parsing (register state) and prepares
/// again once it is ahead (`tune prep_catch_up`). (Behind once, the prepare
/// thread kept preparing commands the CP had passed: 1,000-1,800 results a
/// second dropped unused, the CP preparing itself meanwhile -- the queue
/// held only results at earlier positions, run 20261028-174620.)
fn behind(sub: u64, de_packets: u64) -> bool {
    if crate::tune::get(crate::tune::PREP_CATCH_UP) == 0 {
        return false;
    }
    let cur = CUR.load(Ordering::Acquire);
    cur > sub || (cur == sub && de_packets <= PROGRESS.load(Ordering::Acquire))
}

/// Signalled when the graphics CP begins a submission (`CUR`).
static BEGUN: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());
static STARTED: std::sync::Once = std::sync::Once::new();
/// Commands served from prepared results, and declined ones (no result,
/// or it did not validate); CP writes into command memory; decoded
/// submissions: prepare-thread waits for the graphics CP (`dry_sync`),
/// graphics-CP waits for chunks and their time (ns), those for a
/// submission's first chunk; preparations over 200 us and their time (ns);
/// the prepare thread's time on submissions (ns); commands without a result
/// by kind: indirect draws with CPU-read arguments, dispatches; direct draws
/// without one: the result further on, the queue empty, the next draw
/// result's `draw_parts` differing (VS user data, PS user data, other SH
/// registers, context registers), no draw result queued; results dropped
/// unused; submissions left out, the graphics CP past them; indirect draws'
/// results declined for their argument registers, and those whose argument
/// dwords were replaced (`take_draw`), and of those checked against a
/// preparation then (`prep_loose_indirect 2`) the same and differing
/// (SOTC_PERF); indirect draws with CPU-read arguments without a result:
/// the next indirect draw result's `draw_parts` differing (VS user data, PS
/// user data, other SH registers, context registers), no indirect draw
/// result queued, argument registers outside the vertex stage's user data,
/// their result further on (past the results scanned), none at all; results
/// found at a command's position whose key differed (`tune prep_pos`);
/// commands the dry run left unprepared, the graphics CP past them.
pub static STATS: [AtomicU64; 44] = [const { AtomicU64::new(0) }; 44];

thread_local! {
    /// The next direct draw's result's `draw_parts` when a direct draw
    /// found none (SOTC_PERF, for `take_draw`).
    static NEXT_PARTS: std::cell::Cell<Option<[u64; 4]>> = const { std::cell::Cell::new(None) };
}

/// A preparation of `what` at `addr` took `t0.elapsed()` (SOTC_PERF: slow ones).
fn note_prep(t0: std::time::Instant, what: &str, addr: u64) {
    let ns = t0.elapsed().as_nanos() as u64;
    if ns >= 200_000 {
        let n = STATS[12].fetch_add(1, Ordering::Relaxed);
        STATS[13].fetch_add(ns, Ordering::Relaxed);
        if n < 24 {
            crate::info!("prepare thread: {what} {addr:#x} took {} us", ns / 1000);
        }
    }
}

/// Results kept at most (a submission has ~2,000 commands).
const MAX_RESULTS: usize = 8192;

/// Whether the prepare thread runs (it then follows every submission).
pub fn started() -> bool {
    STARTED.is_completed()
}

/// The title submitted to the graphics queue: the prepare thread runs the
/// submission too -- `early`: as soon as it can, else once the graphics CP
/// begins it (`begin`) -- and with `decoded` decodes it for the graphics CP.
/// Called in submission order (under the graphics queue's lock). Returns
/// the submission's number for `begin` and the decoded stream.
pub fn submit(dcb: &[(u64, u32)], ccb: &[(u64, u32)], captured: Arc<Captured>, decoded: bool, early: bool) -> (u64, Option<Arc<Decoded>>) {
    STARTED.call_once(|| {
        crate::thread::spawn_host("GPU-prep", 8 << 20, Box::new(run)).expect("prepare thread");
    });
    let sub = SUB.fetch_add(1, Ordering::AcqRel) + 1;
    let d = decoded.then(|| Arc::new(Decoded::new()));
    JOBS.lock().push_back(Job { sub, dcb: dcb.to_vec(), ccb: ccb.to_vec(), captured, decoded: d.clone(), early, ctl: None });
    JOBS_CV.notify_one();
    (sub, d)
}

/// A frame replay's request (`replay`), in order with the submissions'
/// jobs: the dry run's command processor state saved or restored.
pub fn ctl(c: super::replay::CpCtl) {
    if !started() {
        return;
    }
    JOBS.lock().push_back(Job { sub: 0, dcb: Vec::new(), ccb: Vec::new(), captured: Default::default(), decoded: None, early: true, ctl: Some(c) });
    JOBS_CV.notify_one();
}

/// The prepare thread has no job queued or under way (or does not run).
pub fn idle() -> bool {
    let q = JOBS.lock();
    q.is_empty() && !BUSY.load(Ordering::Acquire)
}

/// Whether the graphics CP has not gone past submission `sub` yet (a dry
/// run's stream guard, `cp::Stream::guard`).
fn alive(sub: u64) -> bool {
    CUR.load(Ordering::Acquire) <= sub
}

/// The graphics CP begins submission `sub` (after starting its graphics
/// epoch): its results are the ones taken from now on.
pub fn begin(sub: u64) {
    PROGRESS.store(0, Ordering::Release);
    CUR.store(sub, Ordering::Release);
    let _g = BEGUN.0.lock();
    BEGUN.1.notify_all();
}

fn run() {
    crate::log::set_thread_name("GPU-prep");
    let mut cp = CommandProcessor::new("gfx-prep");
    cp.dry = true;
    let mut raised = None;
    let mut fp: Option<Box<FpState>> = None;
    loop {
        let job = {
            let mut q = JOBS.lock();
            while q.is_empty() {
                BUSY.store(false, Ordering::Release);
                JOBS_CV.wait(&mut q);
            }
            BUSY.store(true, Ordering::Release);
            // (Only the newest submission matters: the CP has moved on from
            // the others. Their register writes still apply, in order.)
            q.pop_front().unwrap()
        };
        // (A frame replay's request: the dry run's state.)
        if let Some(c) = job.ctl {
            match c {
                super::replay::CpCtl::Save(i) => super::replay::SAVED_PREP.lock()[i] = Some(Box::new(cp.snapshot())),
                super::replay::CpCtl::Restore(i) => {
                    if let Some(snap) = super::replay::SAVED_PREP.lock()[i].as_ref() {
                        cp.restore(snap);
                    }
                }
                super::replay::CpCtl::Finish => {}
            }
            continue;
        }
        // (Not handed over early: as before, once the graphics CP has begun
        // it - and started its graphics epoch -, or with `tune prep_lead` 1
        // once it has begun the one before: this thread waited for the CP
        // ~41% of its time in the Shrine while the CP found ~800 commands a
        // second not prepared yet at its submissions' starts, run
        // 20261029-051629.)
        let lead = crate::tune::get(crate::tune::PREP_LEAD).clamp(0, 1) as u64;
        if !job.early {
            let mut g = BEGUN.0.lock();
            while CUR.load(Ordering::Acquire) + lead < job.sub {
                BEGUN.1.wait(&mut g);
            }
        }
        // (Without decoded output the graphics CP does not wait for this
        // thread: a submission it is past already is left out - its results
        // would be stale and the title may have freed its buffers. Its
        // register writes are lost to the dry run; results that differ by
        // them do not match `take` and go unused until the registers are
        // set again.)
        if job.decoded.is_none() && !alive(job.sub) {
            STATS[25].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        // (`tune prep_priority`: the graphics CP's priority, which waits for
        // this thread's decoding.)
        let want = crate::tune::get(crate::tune::PREP_PRIORITY) != 0;
        if raised != Some(want) {
            crate::thread::set_raised_priority(want);
            raised = Some(want);
        }
        // CP writes of the previous submission are in guest memory by now
        // (for an early job maybe not yet: what it reads of them then fails
        // its validation). Ahead of the CP (`tune prep_lead`), the overlay
        // keeps the writes of the submissions the CP has not finished - the
        // dry run of the one it executes now included: the per-frame
        // constants its packets write (prepared results reading them failed
        // validation when made before those packets ran, run
        // 20261026-052247).
        let cur = CUR.load(Ordering::Acquire);
        if job.early || cur >= job.sub {
            shaders::dry_clear();
        } else {
            shaders::dry_prune(cur);
        }
        shaders::dry_set_sub(job.sub);
        // Shader code is checked for changes once per graphics epoch, which
        // the CP started for this submission before handing it over.
        let epoch = super::GFX_EPOCH.load(Ordering::Acquire);
        super::REQUIRED_EPOCH.with(|r| r.set(epoch));
        let mut de = Stream::chained(job.captured.clone());
        let mut ce = Stream::chained(job.captured.clone());
        if job.decoded.is_none() {
            de.guard(alive, job.sub);
            ce.guard(alive, job.sub);
        }
        for (i, &(addr, dw)) in job.dcb.iter().enumerate() {
            de.chain(addr, dw);
            if let Some(&(a, n)) = job.ccb.get(i) {
                ce.chain(a, n);
            }
        }
        let mut hooks = PrepHooks {
            fp: if crate::tune::get(crate::tune::REPEAT_STAT) != 0 { Some(fp.take().unwrap_or_default()) } else { None },
            sub: job.sub,
            epoch,
            early: job.early,
            commands: job.dcb.iter().chain(job.ccb.iter()).map(|&(a, n)| (a, a + n as u64 * 4)).collect(),
            out: job.decoded.clone(),
            words: Vec::with_capacity(CHUNK_WORDS + 512),
            limit: FIRST_CHUNK_WORDS,
            ops: 0,
            written: crate::gpu::render::FastMap::default(),
            follow: None,
        };
        let t0 = std::time::Instant::now();
        cp.de_packets = 0;
        cp.run(&mut de, &mut ce, &mut hooks);
        if let Some(d) = hooks.out.take() {
            d.publish(&mut hooks.words, hooks.ops, true);
        }
        if let Some(mut s) = hooks.fp.take() {
            s.cut();
            fp = Some(s);
        }
        STATS[14].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // (Diagnostics: CP writes into command memory of the submission.)
        if !hooks.written.is_empty() {
            let mut hits = 0;
            for &(c, d) in &hooks.commands {
                for p in (c >> 12)..=((d.max(c + 1) - 1) >> 12) {
                    if let Some(ws) = hooks.written.get(&p) {
                        hits += ws.iter().filter(|&&(lo, hi, _)| lo < d && c < hi && lo.max(c) >> 12 == p).count() as u64;
                    }
                }
            }
            STATS[5].fetch_add(hits, Ordering::Relaxed);
        }
    }
}

fn hash_regs(h: &mut crate::gpu::render::FxHasher, regs: &[u32]) {
    // (Pairs of words in four independent lanes, folded in at the end: one
    // multiply chain per word was ~1% of the graphics CP's time.)
    let mut lanes = [0u64; 4];
    let mut chunks = regs.chunks_exact(8);
    for c in &mut chunks {
        for (l, lane) in lanes.iter_mut().enumerate() {
            let v = c[2 * l] as u64 | (c[2 * l + 1] as u64) << 32;
            *lane = (lane.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    for &r in chunks.remainder() {
        h.write_u32(r);
    }
    for l in lanes {
        h.write_u64(l);
    }
}

/// The SH registers an indirect draw on this thread sets from its
/// arguments (base vertex, start instance), when both are vertex-stage user
/// data (SPI_SHADER_USER_DATA_VS_0..15) or none: `draw_key_masked` leaves
/// them out and the prepared result takes their values (`take_draw`).
/// Arguments the GPU writes each frame differ between the dry run and the
/// graphics CP: ~4,300 indirect draws a second found no result at Gaius
/// and were prepared on the graphics CP (~5% of its time, run
/// 20261028-145105).
fn indirect_masked() -> Option<(u32, u32)> {
    if !super::cp::indirect_draw() || crate::tune::get(crate::tune::PREP_LOOSE_INDIRECT) == 0 {
        return None;
    }
    let locs = super::cp::indirect_locs();
    let vs_user = |l: u32| l == 0 || (0x4C..=0x5B).contains(&l);
    (vs_user(locs.0) && vs_user(locs.1)).then_some(locs)
}

/// The registers a draw's preparation reads (VS and PS stages), hashed,
/// but for the SH registers at `locs` (non-zero ones: `indirect_masked`).
fn draw_key_masked(r: &Regs, locs: (u32, u32)) -> u64 {
    let mut h = crate::gpu::render::FxHasher::default();
    if locs == (0, 0) {
        hash_regs(&mut h, &r.sh[0..0x80]);
    } else {
        let mut sh: [u32; 0x80] = r.sh[0..0x80].try_into().unwrap();
        for l in [locs.0, locs.1] {
            if l != 0 {
                sh[l as usize] = 0;
            }
        }
        hash_regs(&mut h, &sh);
    }
    hash_regs(&mut h, &r.ctx[0x191..0x1B1]);
    for reg in [0xA1B4u32, 0xA1B6, 0xA1C5, 0xA207, 0xA2A8, 0xA2A9] {
        h.write_u32(r.ctx(reg));
    }
    for m in 0..8 {
        h.write_u32(r.ctx(0xA31C + m * 0xF));
    }
    h.write_u32(r.uconfig[0x242]);
    h.finish()
}

/// `draw_key`'s registers in four groups, hashed apart (diagnostics of
/// results that do not match): VS user data, PS user data, the other SH
/// registers, the context and uconfig registers; the registers at `locs`
/// left out (`draw_key_masked`).
fn draw_parts(r: &Regs, locs: (u32, u32)) -> [u64; 4] {
    let mut sh: [u32; 0x80] = r.sh[0..0x80].try_into().unwrap();
    for l in [locs.0, locs.1] {
        if l != 0 && (l as usize) < sh.len() {
            sh[l as usize] = 0;
        }
    }
    let part = |f: &dyn Fn(&mut crate::gpu::render::FxHasher)| {
        let mut h = crate::gpu::render::FxHasher::default();
        f(&mut h);
        h.finish()
    };
    [
        part(&|h| hash_regs(h, &sh[0x4C..0x5C])),
        part(&|h| hash_regs(h, &sh[0x0C..0x1C])),
        part(&|h| {
            hash_regs(h, &sh[0..0x0C]);
            hash_regs(h, &sh[0x1C..0x4C]);
            hash_regs(h, &sh[0x5C..0x80]);
        }),
        part(&|h| {
            hash_regs(h, &r.ctx[0x191..0x1B1]);
            for reg in [0xA1B4u32, 0xA1B6, 0xA1C5, 0xA207, 0xA2A8, 0xA2A9] {
                h.write_u32(r.ctx(reg));
            }
            for m in 0..8 {
                h.write_u32(r.ctx(0xA31C + m * 0xF));
            }
            h.write_u32(r.uconfig[0x242]);
        }),
    ]
}

/// The registers a dispatch's preparation reads, hashed.
pub(super) fn dispatch_key(r: &Regs) -> u64 {
    let mut h = crate::gpu::render::FxHasher::default();
    hash_regs(&mut h, &r.sh[0x200..0x280]);
    h.finish() ^ 0x5bd1_e995
}

fn push(e: Entry) {
    let mut q = RESULTS.lock();
    // (Room for every result at once: queued entries never move, so `take`
    // reads the next one after letting go of the lock.)
    if q.capacity() < MAX_RESULTS {
        let n = q.len();
        q.reserve(MAX_RESULTS - n);
    }
    let over = if q.len() < MAX_RESULTS {
        q.push_back(e);
        None
    } else {
        Some(e)
    };
    drop(q);
    drop(over);
    // (Results the graphics CP passed over are freed here, not on its
    // thread.)
    if let Some(mut g) = UNUSED.try_lock() {
        let unused = std::mem::take(&mut *g);
        drop(g);
        drop(unused);
    }
}

/// Results the graphics CP dropped unused (`take`), for the prepare thread
/// to free.
static UNUSED: Mutex<Vec<Entry>> = Mutex::new(Vec::new());

/// Moves unused results to `UNUSED` (SOTC_PERF: counted), or frees them
/// when it holds many already.
fn discard(entries: impl Iterator<Item = Entry>) {
    let mut g = UNUSED.lock();
    let n = g.len();
    if n < 4 * MAX_RESULTS {
        g.extend(entries);
    } else {
        drop(g);
        entries.for_each(drop);
        return;
    }
    STATS[24].fetch_add((g.len() - n) as u64, Ordering::Relaxed);
}

/// The prepared result for the next command with `key`, if one was made for
/// it in the current submission (results ahead of it are kept; older ones and
/// those skipped over are dropped). `kind` (diagnostics): 1 a direct
/// draw's, 2 an indirect draw's with CPU-read arguments, 0 other.
/// First the result for the command at `pos` (`tune prep_pos`): the dry run
/// met the same commands at the same positions, so it is the one made
/// there, however many results of commands the graphics CP did not take lie
/// before it (those are dropped); its key must match too. (By key alone,
/// the scan stopped after 8 results of direct draws or dispatches: ~21
/// such untaken results ahead of an indirect draw's left 400-1,000
/// indirect draws a second without theirs, run 20261028-161913.) Then by
/// key, as before.
fn take(key: u64, pos: u64, draw: bool, kind: u8) -> Option<Entry> {
    // (Results passed over are freed and the next one prefetched after the
    // lock is let go: the prepare thread pushes every result under it.)
    TAKE_OUT.with_borrow_mut(|out| {
        let mut next: *const Entry = std::ptr::null();
        let worker = pos != 0 && crate::gpu::render::recording_worker();
        let e = if worker { take_worker(key, pos, draw, out) } else { take_locked(key, pos, draw, kind, out, &mut next) };
        if !out.is_empty() {
            discard(out.drain(..));
        }
        if !next.is_null() {
            // SAFETY: only this thread (the graphics CP) removes queued
            // entries, and they never move (`push` reserves the room).
            prefetch_entry(unsafe { &*next });
        }
        e
    })
}

thread_local! {
    /// Results `take` passed over, discarded after the lock (`take`).
    static TAKE_OUT: std::cell::RefCell<Vec<Entry>> = const { std::cell::RefCell::new(Vec::new()) };
    /// A recording worker's chunk [from, to) and the results of its commands
    /// taken out of `RESULTS` so far, in command order.
    static CHUNK: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    static CHUNK_RESULTS: std::cell::RefCell<VecDeque<Entry>> = const { std::cell::RefCell::new(VecDeque::new()) };
}

/// A recording worker starts the chunk [from, to) (`command_pos` units) of the graphics CP's
/// command buffer, or (0, 0) ended one (what is left of its results goes:
/// the graphics CP prepares a stopped chunk's rest itself).
pub fn worker_chunk(from: u64, to: u64) {
    CHUNK.with(|c| c.set((from, to)));
    CHUNK_RESULTS.with_borrow_mut(|l| {
        if !l.is_empty() {
            discard(l.drain(..));
        }
    });
}

/// SOTC_PERF: recording workers' `take_worker`: results taken, commands with
/// none, results at their command with another key.
pub static WORKER_TAKES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `take` for a recording worker: its command's result by position, nothing
/// of the shared queue passed over -- the graphics CP takes those in order.
/// Results come out of `RESULTS` many at a time: scanning past the earlier
/// chunks' and removing one from the middle for each draw, under the lock
/// every recorder and the prepare thread take, was 5% of a worker's time.
fn take_worker(key: u64, pos: u64, draw: bool, out: &mut Vec<Entry>) -> Option<Entry> {
    let (from, to) = CHUNK.with(|c| c.get());
    CHUNK_RESULTS.with_borrow_mut(|l| {
        let at = |l: &VecDeque<Entry>| l.iter().position(|e| e.pos == pos && matches!(e.prep, Prep::Draw(_)) == draw);
        let mut found = at(l);
        // (Results past it here: every one before them came out too, this
        // command has none.)
        if found.is_none() && !l.back().is_some_and(|e| e.pos > pos) {
            let sub = CUR.load(Ordering::Acquire);
            let mut q = RESULTS.lock();
            let start = q.iter().take(16384).take_while(|e| e.sub <= sub).position(|e| e.pos >= from && e.pos < to && e.pos >= pos.min(to));
            if let Some(i) = start {
                let n = q.iter().skip(i).take(512).take_while(|e| e.sub <= sub && e.pos >= from && e.pos < to).count();
                l.extend(q.drain(i..i + n));
                drop(q);
                found = at(l);
            }
        }
        let Some(i) = found else {
            WORKER_TAKES[1].fetch_add(1, Ordering::Relaxed);
            return None;
        };
        if l[i].key != key {
            WORKER_TAKES[2].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        WORKER_TAKES[0].fetch_add(1, Ordering::Relaxed);
        // (Commands passed over: indirect draws the GPU reads the arguments of.)
        out.extend(l.drain(..i));
        l.pop_front()
    })
}

fn take_locked(key: u64, pos: u64, draw: bool, kind: u8, out: &mut Vec<Entry>, next: &mut *const Entry) -> Option<Entry> {
    let sub = CUR.load(Ordering::Acquire);
    let mut q = RESULTS.lock();
    let stale = q.iter().take_while(|e| e.sub < sub).count();
    if stale > 0 {
        out.extend(q.drain(..stale));
    }
    if pos != 0 && crate::tune::get(crate::tune::PREP_POS) != 0 {
        // (Else, by key below: a result made for another command with the
        // same key serves as well -- an indirect draw whose arguments the
        // GPU wrote after the dry run read them takes one of an equal draw,
        // its arguments replaced; and the prepare thread may be behind.)
        if let Some(i) = q.iter().take(4096).take_while(|e| e.sub <= sub).position(|e| e.pos == pos && matches!(e.prep, Prep::Draw(_)) == draw) {
            if i > 0 {
                out.extend(q.drain(..i));
            }
            let e = q.pop_front()?;
            if e.key == key {
                if crate::tune::get(crate::tune::PREFETCH_NEXT) != 0 {
                    if let Some(n) = q.front() {
                        *next = n;
                    }
                }
                return Some(e);
            }
            // (The registers differ from the dry run's there.)
            STATS[38].fetch_add(1, Ordering::Relaxed);
            out.push(e);
        }
    }
    // Among the next 8 results, those of indirect draws not counted (up to
    // 512 in all): the graphics CP draws some indirect draws without taking
    // theirs (arguments read on the GPU, `draw_indirect_gpu`, or changed
    // since the dry run read them); they are dropped with the others before
    // the next result taken.
    let (mut found, mut scanned, mut direct) = (None, 0, 0);
    for (i, e) in q.iter().enumerate().take(512) {
        // (A later submission's results: not for this command.)
        if e.sub > sub {
            break;
        }
        scanned = i + 1;
        if e.key == key && matches!(e.prep, Prep::Draw(_)) == draw {
            found = Some(i);
            break;
        }
        if !e.indirect {
            direct += 1;
            if direct == 8 {
                break;
            }
        }
    }
    // (SOTC_PERF: no result yet - the prepare thread behind -, or none
    // matching among the next ones.)
    let Some(i) = found else {
        // (This submission's results only.)
        let none_yet = q.front().is_none_or(|e| e.sub > sub);
        STATS[if none_yet { 3 } else { 4 }].fetch_add(1, Ordering::Relaxed);
        // (Diagnostics: why a direct draw found none, see `STATS`.)
        if kind == 1 && crate::gpu::render::perf_on() {
            if none_yet {
                STATS[18].fetch_add(1, Ordering::Relaxed);
            } else if q.iter().skip(scanned).take_while(|e| e.sub <= sub).any(|e| e.key == key && matches!(e.prep, Prep::Draw(_))) {
                STATS[17].fetch_add(1, Ordering::Relaxed);
            } else {
                match q.iter().take_while(|e| e.sub <= sub).find(|e| matches!(e.prep, Prep::Draw(_)) && !e.indirect) {
                    Some(e) => NEXT_PARTS.with(|p| p.set(Some(e.parts))),
                    None => {
                        STATS[23].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
        // (And an indirect draw's: its result further on, past the
        // results scanned, or none at all; else the next indirect draw's.)
        if kind == 2 && crate::gpu::render::perf_on() {
            let further = q.iter().skip(scanned).take_while(|e| e.sub <= sub).position(|e| e.key == key && matches!(e.prep, Prep::Draw(_)));
            if let Some(at) = further {
                STATS[36].fetch_add(1, Ordering::Relaxed);
                // (The first ones: where it was and what came before it.)
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, Ordering::Relaxed) < 12 {
                    let before = q.iter().take(scanned + at);
                    let (mut ind, mut dir, mut dis) = (0, 0, 0);
                    for e in before {
                        match (&e.prep, e.indirect) {
                            (Prep::Dispatch(_), _) => dis += 1,
                            (Prep::Draw(_), true) => ind += 1,
                            (Prep::Draw(_), false) => dir += 1,
                        }
                    }
                    crate::info!("prepared ahead: an indirect draw's result {} results in (scanned {scanned}; before it {ind} indirect draws', {dir} direct draws', {dis} dispatches' results; queue {})", scanned + at, q.len());
                }
            } else if !q.iter().take_while(|e| e.sub <= sub).any(|e| e.key == key && matches!(e.prep, Prep::Draw(_))) {
                STATS[37].fetch_add(1, Ordering::Relaxed);
            }
            match q.iter().take_while(|e| e.sub <= sub).find(|e| matches!(e.prep, Prep::Draw(_)) && e.indirect) {
                Some(e) => NEXT_PARTS.with(|p| p.set(Some(e.parts))),
                None => {
                    STATS[34].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        return None;
    };
    if i > 0 {
        out.extend(q.drain(..i));
    }
    let e = q.pop_front();
    // (`tune prefetch_next`: what the CP touches first of the next result -
    // made on the prepare thread's core, cold here.)
    if crate::tune::get(crate::tune::PREFETCH_NEXT) != 0 {
        if let Some(n) = q.front() {
            *next = n;
        }
    }
    e
}

/// Prefetches a queued result's prepared stages (resources, SGPR data) and
/// what its validation reads.
fn prefetch_entry(e: &Entry) {
    let stage = |p: &Result<Prepared, String>| {
        if let Ok(p) = p {
            shaders::prefetch_bytes(p.resources.as_ptr() as *const u8, std::mem::size_of_val(&p.resources[..]));
            shaders::prefetch_bytes(p.sgpr_data.as_ptr() as *const u8, p.sgpr_data.len() * 4);
        }
    };
    match &e.prep {
        Prep::Draw((vs, ps)) => {
            stage(vs);
            if let Some(ps) = ps {
                stage(ps);
            }
        }
        Prep::Dispatch(cs) => stage(cs),
    }
    e.log.prefetch();
}

/// The stage's code is unchanged: checked in the current graphics epoch
/// (code changes only between epochs), else compared now.
fn code_ok(p: &Result<Prepared, String>, epoch: u64, stage: Stage, regs: &Regs) -> bool {
    match p {
        Ok(_) if epoch == super::GFX_EPOCH.load(Ordering::Acquire) => true,
        Ok(p) => shaders::code_hash_now(&StageRegs { stage, regs }) == Some(p.code_hash),
        Err(_) => false,
    }
}

/// A draw's prepared shader stages (VS, PS), when valid for these registers
/// and the memory as it is now.
pub fn take_draw(regs: &Regs, pos: u64) -> Option<DrawPrep> {
    take_draw_as(regs, pos, indirect_masked(), true)
}

/// `take_draw` for an indirect draw whose arguments the GPU reads
/// (`Renderer::draw_indirect_gpu`): the graphics CP leaves the argument
/// registers as they were and the GPU writes the arguments into the vertex
/// stage's user dwords, so a result is taken as it is when nothing else it
/// resolved depends on them. (Those draws were prepared on the graphics
/// CP: ~1.6% of its time at Gaius, run 20261028-145105.)
pub fn take_draw_gpu_args(regs: &Regs, pos: u64, vtx_loc: u32, inst_loc: u32) -> Option<DrawPrep> {
    let vs_user = |l: u32| l == 0 || (0x4C..=0x5B).contains(&l);
    if crate::tune::get(crate::tune::PREP_LOOSE_INDIRECT) == 0 || !vs_user(vtx_loc) || !vs_user(inst_loc) {
        return None;
    }
    take_draw_as(regs, pos, Some((vtx_loc, inst_loc)), false)
}

/// `take_draw` with the key `masked` leaves out (`indirect_masked`); with
/// `patch`, the argument registers' values go into the result.
fn take_draw_as(regs: &Regs, pos: u64, masked: Option<(u32, u32)>, patch: bool) -> Option<DrawPrep> {
    let kind = if !super::cp::indirect_draw() { (masked.is_none()) as u8 } else { 2 };
    let Some(e) = take(draw_key_masked(regs, masked.unwrap_or((0, 0))), pos, true, kind) else {
        STATS[1].fetch_add(1, Ordering::Relaxed);
        if super::cp::indirect_draw() {
            STATS[15].fetch_add(1, Ordering::Relaxed);
            // (Argument registers outside the vertex stage's user data:
            // the whole key.)
            if masked.is_none() && crate::gpu::render::perf_on() {
                STATS[35].fetch_add(1, Ordering::Relaxed);
            }
        }
        // (Diagnostics: the register groups that differ from the next
        // direct draw's result, or for an indirect draw the next indirect
        // draw's.)
        if let Some(next) = NEXT_PARTS.with(|p| p.take()) {
            let now = draw_parts(regs, masked.unwrap_or((0, 0)));
            let at = if kind == 2 { 30 } else { 19 };
            for k in 0..4 {
                if now[k] != next[k] {
                    STATS[at + k].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        return None;
    };
    let (epoch, locs) = (e.epoch, e.locs);
    let Prep::Draw((mut vs, ps)) = e.prep else { return None };
    let code = code_ok(&vs, epoch, Stage::Vertex, regs) && ps.as_ref().is_none_or(|ps| code_ok(ps, epoch, Stage::Fragment, regs));
    let why = if code { shaders::dry_check(&e.log) } else { 3 };
    if why != 0 {
        STATS[2].fetch_add(1, Ordering::Relaxed);
        // (Why: a read unmapped, a word changed, the code check.)
        STATS[39 + why as usize].fetch_add(1, Ordering::Relaxed);
        if code {
            note_stale(&e.log, e.early);
        }
        return None;
    }
    // An indirect draw's arguments as the graphics CP read them: into the
    // vertex stage's user dwords, when nothing else it resolved depends on
    // them (else only the same values do). (Without `patch` the GPU writes
    // them: nothing else may depend on them.)
    if masked.is_some() != locs.is_some() || locs.is_some_and(|(vl, il, _, _)| masked != Some((vl, il))) {
        // (Keys that left out other registers matched by chance.)
        STATS[26].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if let (Some((vl, il, vv, iv)), Ok(p)) = (locs, vs.as_mut()) {
        let mut patched = false;
        for (loc, then) in [(vl, vv), (il, iv)] {
            let now = regs.sh[loc as usize];
            if loc == 0 || (patch && now == then) {
                continue;
            }
            let k = (loc - 0x4C) as usize;
            if p.user_refs >> k & 1 != 0 || k >= p.sgpr_data.len() {
                STATS[26].fetch_add(1, Ordering::Relaxed);
                return None;
            }
            if patch {
                p.sgpr_data[k] = now;
                patched = true;
            }
        }
        STATS[27].fetch_add(patched as u64, Ordering::Relaxed);
        // (`prep_loose_indirect 2`: checked against a preparation now.)
        if patched && crate::tune::get(crate::tune::PREP_LOOSE_INDIRECT) == 2 {
            if let Ok(f) = shaders::prepare_tess(&StageRegs { stage: Stage::Vertex, regs }, Default::default()) {
                let same = f.sgpr_data == p.sgpr_data && f.resources == p.resources && f.translated.key_hash == p.translated.key_hash;
                STATS[if same { 28 } else { 29 }].fetch_add(1, Ordering::Relaxed);
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if !same && LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
                    let diff: Vec<usize> = (0..f.sgpr_data.len().max(p.sgpr_data.len())).filter(|&i| f.sgpr_data.get(i) != p.sgpr_data.get(i)).take(8).collect();
                    crate::info!(
                        "prepared ahead: vs {:#x} indirect draw (argument registers {vl:#x} {vv:#x} -> {:#x}, {il:#x} {iv:#x} -> {:#x}) differs from a preparation now: SGPR data dwords {diff:?}, resources {}, translation {}",
                        p.addr,
                        regs.sh[vl as usize],
                        regs.sh[il as usize],
                        if f.resources == p.resources { "same" } else { "differ" },
                        if f.translated.key_hash == p.translated.key_hash { "same" } else { "differs" }
                    );
                }
            }
        }
    }
    STATS[0].fetch_add(1, Ordering::Relaxed);
    Some((vs, ps))
}

/// A dispatch's prepared compute stage (`take_draw`).
pub fn take_dispatch(regs: &Regs, pos: u64) -> Option<Result<Prepared, String>> {
    let Some(e) = take(dispatch_key(regs), pos, false, 0) else {
        STATS[1].fetch_add(1, Ordering::Relaxed);
        STATS[16].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let epoch = e.epoch;
    let Prep::Dispatch(cs) = e.prep else { return None };
    let code = code_ok(&cs, epoch, Stage::Compute, regs);
    let why = if code { shaders::dry_check(&e.log) } else { 3 };
    if why != 0 {
        STATS[2].fetch_add(1, Ordering::Relaxed);
        STATS[39 + why as usize].fetch_add(1, Ordering::Relaxed);
        if code {
            note_stale(&e.log, e.early);
        }
        return None;
    }
    STATS[0].fetch_add(1, Ordering::Relaxed);
    Some(cs)
}

/// Results whose data had changed, diagnosed so far (`tune stale_diag`).
static STALE_SEEN: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The last stale result's first changed word, for the graphics CP to
    /// classify under the renderer lock (`take_stale`): address, the word
    /// then and now, the write tracker's stamp and TSC at its preparation,
    /// whether it was made early.
    static STALE: std::cell::Cell<Option<(u64, u32, u32, (u64, u64), bool)>> = const { std::cell::Cell::new(None) };
}

/// A result that failed validation with its shader code unchanged: its
/// first changed word, for `take_stale` (`tune stale_diag` N: the next N).
fn note_stale(log: &shaders::DryLog, early: bool) {
    if (STALE_SEEN.load(Ordering::Relaxed) as i64) >= crate::tune::get(crate::tune::STALE_DIAG) {
        return;
    }
    if let Some((addr, then, now, seq0)) = shaders::dry_first_change(log) {
        STALE_SEEN.fetch_add(1, Ordering::Relaxed);
        STALE.with(|s| s.set(Some((addr, then, now, seq0, early))));
    }
}

/// The stale result noted on this thread since the last call (`note_stale`).
pub fn take_stale() -> Option<(u64, u32, u32, (u64, u64), bool)> {
    STALE.with(|s| s.take())
}

thread_local! {
    /// Indirect dispatches' shader addresses whose pipelines the prepare
    /// thread considered (`PrepHooks::dry_dispatch_indirect`).
    static INDIRECT_SEEN: std::cell::RefCell<crate::gpu::render::FastSet<u64>> = Default::default();
}

/// `tune repeat_stat` (SOTC_PERF): how much of the draws the dry run sees repeat
/// by what they would record: a draw's fingerprint is its context registers,
/// the stages' programs, its parameters and its resources (read-only buffers
/// under 16 KiB by size alone: their bases move each frame); chunks are cut by
/// the fingerprints (1 in 2^k draws for k = 2, 3, 4, 5), at each new set of
/// render targets and at anything else than a draw. 0 draws, 1 fingerprints
/// seen 1-2 frames ago, then per cut rate: draws in chunks seen 1-2 frames ago,
/// chunks.
pub static FP_STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

#[derive(Default)]
struct FpState {
    ctx_gen: u64,
    ctx_hash: u64,
    scope: u64,
    res: u64,
    /// Per cut rate: the open chunk's hash and draws.
    open: [(u64, u64); 4],
    seen: std::collections::HashMap<u64, (u64, u64)>,
}

impl FpState {
    fn seen(&mut self, k: u64, frame: u64) -> bool {
        if self.seen.len() > 1 << 22 {
            self.seen.clear();
        }
        let e = self.seen.entry(k).or_insert((0, 0));
        if e.0 != frame {
            *e = (frame, e.0);
        }
        e.1 != 0 && frame - e.1 <= 3
    }
    fn close(&mut self, i: usize, frame: u64) {
        let (h, n) = self.open[i];
        if n != 0 {
            FP_STATS[6 + i].fetch_add(1, Ordering::Relaxed);
            if self.seen(h ^ (i as u64 + 1) << 56, frame) {
                FP_STATS[2 + i].fetch_add(n, Ordering::Relaxed);
            }
        }
        self.open[i] = (0, 0);
    }
    fn cut(&mut self) {
        let frame = crate::gpu::FRAMES.load(Ordering::Relaxed) as u64;
        for i in 0..4 {
            self.close(i, frame);
        }
    }
    fn note(&mut self, cp: &CommandProcessor, count: u32, index_addr: u64, res: Option<u64>) {
        let r = &cp.regs;
        let frame = crate::gpu::FRAMES.load(Ordering::Relaxed) as u64;
        if self.ctx_gen != r.ctx_gen {
            self.ctx_gen = r.ctx_gen;
            let mut h = crate::gpu::render::FxHasher::default();
            hash_regs(&mut h, &r.ctx);
            self.ctx_hash = h.finish();
            let mut s = crate::gpu::render::FxHasher::default();
            for m in 0..8 {
                s.write_u32(r.ctx(0xA318 + m * 0xF));
                s.write_u32(r.ctx(0xA31C + m * 0xF));
            }
            for reg in [0xA010u32, 0xA011, 0xA012, 0xA013, 0xA014, 0xA015] {
                s.write_u32(r.ctx(reg));
            }
            let scope = s.finish();
            if scope != self.scope {
                self.scope = scope;
                self.cut();
            }
        }
        if let Some(x) = res {
            self.res = x;
        }
        let mut h = crate::gpu::render::FxHasher::default();
        h.write_u64(self.ctx_hash);
        h.write_u64(self.res);
        h.write_u64(index_addr);
        h.write_u32(count);
        h.write_u32(cp.num_instances);
        for reg in [0x2C08u32, 0x2C09, 0x2C0A, 0x2C0B, 0x2C48, 0x2C49, 0x2C4A, 0x2C4B] {
            h.write_u32(r.sh(reg));
        }
        h.write_u32(r.uconfig[0x242]);
        let f = h.finish();
        FP_STATS[0].fetch_add(1, Ordering::Relaxed);
        if self.seen(f, frame) {
            FP_STATS[1].fetch_add(1, Ordering::Relaxed);
        }
        for i in 0..4 {
            let o = &mut self.open[i];
            o.0 = o.0.rotate_left(7) ^ f;
            o.1 += 1;
            if f >> (62 - i) == 0 || o.1 >= 64 {
                self.close(i, frame);
            }
        }
    }
}

fn fp_res(p: &Prepared, h: &mut crate::gpu::render::FxHasher) {
    use std::hash::Hash;
    p.addr.hash(h);
    p.translated.key_hash.hash(h);
    for (i, r) in p.resources.iter().enumerate() {
        match r {
            shaders::ResolvedRes::Buffer(v) => {
                if v.size() < 16 << 10 && !p.info.written_buffers.contains(&i) {
                    (v.size(), v.stride, v.dst_sel, v.nfmt, v.dfmt).hash(h);
                } else {
                    v.hash(h);
                }
            }
            shaders::ResolvedRes::Image(t) => t.hash(h),
            shaders::ResolvedRes::Sampler(s) => s.hash(h),
        }
    }
}

/// The dry-run CP's hooks: preparation of every draw and dispatch.
struct PrepHooks {
    fp: Option<Box<FpState>>,
    sub: u64,
    epoch: u64,
    early: bool,
    /// Command memory of the submission (DCBs, CCBs, indirect buffers;
    /// diagnostics).
    commands: Vec<(u64, u64)>,
    /// Decoded submission under way: the chunk being filled (published at
    /// `limit` words), operations so far, and the guest memory the CP writes
    /// among them change (by 4 KiB page: [lo, hi) with the operation count
    /// through the write; kept without decoding too, for diagnostics).
    out: Option<Arc<Decoded>>,
    words: Vec<u32>,
    limit: usize,
    ops: u64,
    written: crate::gpu::render::FastMap<u64, Vec<(u64, u64, u64)>>,
    /// The previous draw's registers (`tune follow_prep`): a draw the
    /// graphics CP takes that draw's stages for is not prepared.
    follow: Option<Box<crate::gpu::render::FollowSnap>>,
}

impl PrepHooks {
    fn op_done(&mut self) {
        self.ops += 1;
        if self.words.len() >= self.limit {
            if let Some(d) = &self.out {
                d.publish(&mut self.words, self.ops, false);
            }
            self.limit = (self.limit * 2).min(CHUNK_WORDS);
        }
    }

    /// The operations so far end with a CP write of guest [a, a+n).
    fn note_write(&mut self, a: u64, n: u64) {
        let (ops, end) = (self.ops, a.saturating_add(n.max(1)));
        for p in (a >> 12)..=((end - 1) >> 12) {
            self.written.entry(p).or_default().push((a, end, ops));
        }
    }
}

/// Packets the graphics CP has nothing to do for in a decoded submission:
/// counter waits (resolved by the dry run's engine interleaving), packets it
/// ignores, NOPs other than the runtime's markers.
fn decoded_skips(opcode: u32, body: &[u32]) -> bool {
    use super::pm4::{marker, op};
    match opcode {
        op::WAIT_ON_CE_COUNTER | op::WAIT_ON_DE_COUNTER_DIFF => true,
        // (SURFACE_SYNC and ACQUIRE_MEM stay: the CP counts them, SOTC_PERF.)
        op::CONTEXT_CONTROL | op::CLEAR_STATE | op::PFP_SYNC_ME | op::DRAW_PREAMBLE | op::PREAMBLE_CNTL | op::PRED_EXEC | op::SWITCH_BUFFER | op::OCCLUSION_QUERY => true,
        op::NOP => !matches!(body.first(), Some(&(marker::PUSH | marker::POP | marker::SET | marker::WAIT_FLIP))),
        _ => false,
    }
}

impl Hooks for PrepHooks {
    fn draw(&mut self, cp: &CommandProcessor, _kind: &'static str, _count: u32, _index_addr: u64) {
        let regs = &cp.regs;
        // (Patches: their stages are prepared under the lock, see `VkHooks::draw`.)
        if regs.uconfig[0x242] == 9 {
            if let Some(s) = &mut self.fp {
                s.cut();
            }
            return;
        }
        if behind(self.sub, cp.de_packets) {
            STATS[39].fetch_add(1, Ordering::Relaxed);
            if let Some(s) = &mut self.fp {
                s.cut();
                FP_STATS[0].fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        if workers_take(cp) {
            return;
        }
        // (`tune follow_prep`: the graphics CP takes the previous draw's
        // stages for this one - `render::follow_regs` there too.)
        let follow = crate::tune::get(crate::tune::FOLLOW) == 1 && crate::tune::get(crate::tune::FOLLOW_PREP) != 0;
        if follow && crate::gpu::render::follow_regs(self.follow.as_deref(), cp, regs.uconfig[0x242]).is_ok() {
            STATS[43].fetch_add(1, Ordering::Relaxed);
            let refs = self.follow.as_ref().map(|s| s.refs());
            crate::gpu::render::follow_snap(&mut self.follow, cp, regs.uconfig[0x242], refs);
            if let Some(s) = &mut self.fp {
                s.note(cp, _count, _index_addr, None);
            }
            return;
        }
        let masked = indirect_masked();
        let key = draw_key_masked(regs, masked.unwrap_or((0, 0)));
        let locs = masked.map(|(v, i)| (v, i, regs.sh[v as usize], regs.sh[i as usize]));
        let ps_addr = ((regs.sh(0x2C08) as u64) | ((regs.sh(0x2C09) as u64) << 32)) << 8;
        let t0 = std::time::Instant::now();
        shaders::dry_begin();
        let vs = shaders::prepare_tess(&StageRegs { stage: Stage::Vertex, regs }, Default::default());
        let ps = (ps_addr != 0).then(|| shaders::prepare(&StageRegs { stage: Stage::Fragment, regs }));
        let log = shaders::dry_end();
        note_prep(t0, "draw with pixel shader", ps_addr);
        // (`tune pipe_ahead`: its pipeline's compile starts here.)
        match (&vs, &ps) {
            (Ok(v), None) => crate::gpu::render::ahead_draw(regs, v, None),
            (Ok(v), Some(Ok(p))) => crate::gpu::render::ahead_draw(regs, v, Some(p)),
            _ => {}
        }
        if let Some(s) = &mut self.fp {
            let mut h = crate::gpu::render::FxHasher::default();
            if let Ok(v) = &vs {
                fp_res(v, &mut h);
            }
            if let Some(Ok(p)) = &ps {
                fp_res(p, &mut h);
            }
            s.note(cp, _count, _index_addr, Some(h.finish()));
        }
        let parts = if crate::gpu::render::perf_on() { draw_parts(regs, masked.unwrap_or((0, 0))) } else { [0; 4] };
        if follow {
            // (As the renderer keeps them: stages that write no buffers.)
            let keep = |p: &Prepared| p.info.written_buffers.is_empty();
            let refs = match (&vs, &ps) {
                (Ok(v), None) if keep(v) => Some((v.user_refs, None)),
                (Ok(v), Some(Ok(p))) if keep(v) && keep(p) => Some((v.user_refs, Some(p.user_refs))),
                _ => None,
            };
            crate::gpu::render::follow_snap(&mut self.follow, cp, regs.uconfig[0x242], refs);
        }
        push(Entry { sub: self.sub, epoch: self.epoch, key, parts, indirect: super::cp::indirect_draw(), locs, pos: cp.command_pos(), early: self.early, prep: Prep::Draw((vs, ps)), log });
    }
    fn dispatch(&mut self, cp: &CommandProcessor, _x: u32, _y: u32, _z: u32) {
        if let Some(s) = &mut self.fp {
            s.cut();
        }
        if behind(self.sub, cp.de_packets) {
            STATS[39].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let regs = &cp.regs;
        let key = dispatch_key(regs);
        let t0 = std::time::Instant::now();
        shaders::dry_begin();
        let cs = shaders::prepare(&StageRegs { stage: Stage::Compute, regs });
        let log = shaders::dry_end();
        note_prep(t0, "dispatch of compute shader", ((regs.sh(0x2E0C) as u64) | ((regs.sh(0x2E0D) as u64) << 32)) << 8);
        if let Ok(c) = &cs {
            crate::gpu::render::ahead_dispatch(c);
        }
        push(Entry { sub: self.sub, epoch: self.epoch, key, parts: [0; 4], indirect: false, locs: None, pos: cp.command_pos(), early: self.early, prep: Prep::Dispatch(cs), log });
    }
    fn dry_dispatch_indirect(&mut self, cp: &CommandProcessor) {
        // (`tune pipe_ahead`: the pipeline of an indirect dispatch, whose
        // stage the graphics CP prepares itself; once per shader address.)
        let regs = &cp.regs;
        let addr = ((regs.sh(0x2E0C) as u64) | ((regs.sh(0x2E0D) as u64) << 32)) << 8;
        if !crate::gpu::render::ahead_on() || !INDIRECT_SEEN.with(|s| s.borrow_mut().insert(addr)) {
            return;
        }
        shaders::dry_begin();
        let cs = shaders::prepare(&StageRegs { stage: Stage::Compute, regs });
        let _ = shaders::dry_end();
        if let Ok(c) = &cs {
            crate::gpu::render::ahead_dispatch(c);
        }
    }
    fn dry_write(&mut self, addr: u64, data: &[u32]) {
        shaders::dry_write(addr, data);
    }
    fn dry_sync(&mut self, addr: u64, len: u64) {
        if self.written.is_empty() {
            return;
        }
        let end = addr.saturating_add(len.max(1));
        let mut need = None;
        for p in (addr >> 12)..=((end - 1) >> 12) {
            if let Some(ws) = self.written.get(&p) {
                for &(lo, hi, n) in ws {
                    if lo < end && addr < hi {
                        need = Some(need.map_or(n, |m: u64| m.max(n)));
                    }
                }
            }
        }
        let Some(need) = need else { return };
        // (Diagnostics: command words read after a CP write into them.)
        let k = STATS[6].fetch_add(1, Ordering::Relaxed);
        if k < 16 {
            crate::info!("prepare thread: command words at {addr:#x}+{len:#x} read after a CP write into them");
        }
        let Some(d) = self.out.clone() else { return };
        if d.executed.load(Ordering::Acquire) >= need {
            return;
        }
        // The graphics CP gets everything decoded so far, then performs the
        // write before these words are read.
        STATS[7].fetch_add(1, Ordering::Relaxed);
        d.publish(&mut self.words, self.ops, false);
        let mut spins = 0u32;
        while d.executed.load(Ordering::Acquire) < need {
            spins += 1;
            if spins < 64 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
        }
    }
    fn dry_emit(&mut self, opcode: u32, body: &[u32], addr: u64, constant: bool) {
        use super::pm4::op;
        if self.out.is_some() && !decoded_skips(opcode, body) {
            self.words.push(opcode | (constant as u32) << 8 | (body.len() as u32) << 16);
            self.words.push(addr as u32);
            self.words.push((addr >> 32) as u32);
            self.words.extend_from_slice(body);
            self.op_done();
        }
        // CP memory writes (what they change is decoded after they ran;
        // end-of-pipe writes land later in any case).
        let at = |lo: usize| (body[lo] as u64) | ((body[lo + 1] as u64) << 32);
        match opcode {
            op::WRITE_DATA if matches!((body[0] >> 8) & 0xF, 1 | 2 | 5) => {
                let n = if body[0] & (1 << 16) != 0 { 4 } else { 4 * (body.len() as u64).saturating_sub(3) };
                self.note_write(at(1), n);
            }
            op::DMA_DATA if body[5] & (1 << 27) == 0 && (body[0] >> 20) & 3 == 0 => self.note_write(at(3), (body[5] & 0x1F_FFFF) as u64),
            op::COPY_DATA if matches!((body[0] >> 8) & 0xF, 1 | 2 | 5) => self.note_write(at(3), 8),
            op::DUMP_CONST_RAM => self.note_write(at(2), 4 * (body[1] & 0x7FFF) as u64),
            _ => {}
        }
    }
    fn dry_emit_regs(&mut self, reg: u32, vals: &[u32]) {
        if self.out.is_none() {
            return;
        }
        self.words.push(1 << 31 | vals.len() as u32);
        self.words.push(reg);
        self.words.extend_from_slice(vals);
        self.op_done();
    }
    fn dry_commands(&mut self, addr: u64, len: u64) {
        self.commands.push((addr, addr + len));
    }
    fn flush(&mut self, _cp: &CommandProcessor) {}
    fn commit(&mut self, _cp: &CommandProcessor, _actions: Vec<EopAction>) {}
    fn sync_range(&mut self, _cp: &CommandProcessor, _addr: u64, _len: u64) {}
}
