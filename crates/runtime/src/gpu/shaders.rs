//! Shader front end: program decoding/caching, fetch-shader inlining,
//! descriptor resolution against live guest state, specialization and
//! translation to SPIR-V.

use super::cp::Regs;
use super::desc::{self, Ssharp, Tsharp, Vsharp};
use gcn::analysis::{self, Plan, Prov, Ptr, ResKind};
use gcn::translate::{self, ImageDim, MrtSpec, Output, PsInput, ResSpec, Spec, Stage, TessRole, TessSpec};
use parking_lot::Mutex;
use super::render::FastMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

pub const PS_BINDING_BASE: u32 = 32;

struct Program {
    len_words: usize,
    hash: u64,
    insts: Arc<Vec<gcn::Inst>>,
    /// SGPR holding the fetch subroutine's address (the first S_SWAPPC_B64's
    /// source), found once at decode instead of per draw.
    fetch_sgpr: Option<u16>,
    /// CPU epoch in which the code was last checked against `hash`.
    checked: u64,
}

static PROGRAMS: Mutex<Option<FastMap<u64, Program>>> = Mutex::new(None);

/// A translation's SPIR-V: the plain words, or packed (`spvpack`, `tune
/// spirv_pack`) -- the pipeline manifest's replays of earlier sessions'
/// pipelines (`insert_translation`) and the translation cache's (`tcache`):
/// 546 MiB of words in 106 MiB in one session. A packed one is inflated
/// once (0.9 ms a module; packing 1.3 ms), for all its clones, by the first
/// thread that needs its words: at preparation, the prepare thread ahead of
/// the graphics CP for most (`tune spirv_lazy`). (Each preparing thread made
/// its own plain copy before, one module sometimes inflated by two threads:
/// on the graphics thread, when the prepare thread lagged, 14.5-17.8% of the
/// loads' heaviest submissions, runs 20261031-162402, -165036; with one
/// inflate per module 15-44 a load, 6-17 ms, at ~2.0 GHz, run -174715.)
/// (The translation's `Output::spirv` is empty either way.)
#[derive(Clone)]
pub enum Spirv {
    Plain(Arc<Vec<u32>>),
    Packed(Arc<Packed>),
}

/// Packed SPIR-V and, once inflated, its words.
pub struct Packed {
    pub bytes: Arc<[u8]>,
    pub words: usize,
    plain: std::sync::OnceLock<Arc<Vec<u32>>>,
}

/// Packed modules inflated: on the graphics thread (count, ns), elsewhere
/// (count, ns) -- SOTC_PERF's "shader preparation/s".
pub static INFLATES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

impl Packed {
    pub fn new(bytes: Arc<[u8]>, words: usize) -> Packed {
        Packed { bytes, words, plain: std::sync::OnceLock::new() }
    }

    /// The words, inflated by the first caller.
    fn plain(&self) -> &Arc<Vec<u32>> {
        self.plain.get_or_init(|| {
            // (Counted always: once per translation and session.)
            let t = std::time::Instant::now();
            let w = Arc::new(super::spvpack::unpack(&self.bytes, self.words));
            let i = if crate::log::thread_name() == "GPU-gfx" { 0 } else { 2 };
            INFLATES[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            INFLATES[i + 1].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            w
        })
    }

    fn inflated(&self) -> bool {
        self.plain.get().is_some()
    }
}

impl Spirv {
    /// `words` kept as `tune spirv_pack` says. (The first 256 packed modules
    /// of a session -- every one with SOTC_SPIRV_PACK_VERIFY=1 -- are
    /// unpacked again and compared: a mismatch is logged and the module
    /// kept plain.)
    pub fn new(words: Vec<u32>) -> Spirv {
        if crate::tune::get(crate::tune::SPIRV_PACK) == 0 || words.is_empty() {
            return Spirv::Plain(Arc::new(words));
        }
        let bytes = super::spvpack::pack(&words);
        static CHECKED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ALL.get_or_init(|| std::env::var("SOTC_SPIRV_PACK_VERIFY").is_ok_and(|v| v == "1")) || CHECKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 256 {
            if super::spvpack::unpack(&bytes, words.len()) != words {
                crate::error!("packed SPIR-V of {} words does not unpack to itself: kept plain", words.len());
                return Spirv::Plain(Arc::new(words));
            }
        }
        Spirv::Packed(Arc::new(Packed::new(bytes.into(), words.len())))
    }

    /// Its length in words.
    pub fn words(&self) -> usize {
        match self {
            Spirv::Plain(w) => w.len(),
            Spirv::Packed(p) => p.words,
        }
    }

    /// The words (a packed module inflated at the first call, for every
    /// clone).
    pub fn unpack(&self) -> std::borrow::Cow<'_, [u32]> {
        match self {
            Spirv::Plain(w) => std::borrow::Cow::Borrowed(&w[..]),
            Spirv::Packed(p) => std::borrow::Cow::Borrowed(&p.plain()[..]),
        }
    }

    /// Packed and not inflated yet.
    pub fn packed(&self) -> bool {
        matches!(self, Spirv::Packed(p) if !p.inflated())
    }

    /// The bytes it holds.
    pub fn held(&self) -> u64 {
        match self {
            Spirv::Plain(w) => 4 * w.len() as u64,
            Spirv::Packed(p) => p.bytes.len() as u64 + if p.inflated() { 4 * p.words as u64 } else { 0 },
        }
    }
}

#[derive(Clone)]
pub struct Translated {
    /// (Its `spirv` moved to `spirv`.)
    pub out: Arc<Output>,
    pub spirv: Spirv,
    pub key_hash: u64,
    /// `SOTC_COMPILE_PROBE`: the same translation without page marks, and
    /// with plain per-lane atomics as the marks.
    pub probe: [Option<Arc<Output>>; 2],
    /// How its buffer stores mark their pages (`Spec::page_marks`; 3: a word
    /// map, see `Renderer::mirror_write_back`).
    pub page_marks: u8,
}

/// Pipeline compile-time measurements (`SOTC_COMPILE_PROBE=1`): each shader
/// with written buffers is also translated without the stores' page marks,
/// and each pipeline the CPs create is created a second time from those
/// (timed, then destroyed). Use with `SOTC_PIPELINE_CACHE=0` and
/// `SOTC_SPIRV_NONCE`, so both compile afresh.
pub fn compile_probe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_COMPILE_PROBE").is_ok_and(|v| v == "1" || v == "map" || v == "regcache"))
}

/// `SOTC_COMPILE_PROBE=regcache`: every shader's probe variant is its
/// translation without block-local register values (`translate::REG_CACHE`).
pub fn compile_probe_regcache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_COMPILE_PROBE").is_ok_and(|v| v == "regcache"))
}

/// `SOTC_COMPILE_PROBE=map`: the probe variants are the shader with page
/// marks as a word per page set by plain stores, and without page marks.
pub fn compile_probe_map() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_COMPILE_PROBE").is_ok_and(|v| v == "map"))
}

/// What the two probe variants are, for the reports.
pub fn probe_labels() -> (&'static str, &'static str) {
    if compile_probe_regcache() {
        ("without block-local register values", "-")
    } else if compile_probe_map() {
        ("with word-map marks", "without page marks")
    } else {
        ("without page marks", "with plain atomics")
    }
}

static CACHE: Mutex<Option<FastMap<(u64, u64), Translated>>> = Mutex::new(None);

/// Translations being made now (`prepare`): a thread missing a key another
/// thread is translating waits for that one instead of translating it too.
static INFLIGHT: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);
static INFLIGHT_CV: parking_lot::Condvar = parking_lot::Condvar::new();

/// A thread's claim to translate a key (released, waiters woken, on drop).
struct Claim((u64, u64));

impl Drop for Claim {
    fn drop(&mut self) {
        if let Some(s) = INFLIGHT.lock().as_mut() {
            s.remove(&self.0);
        }
        INFLIGHT_CV.notify_all();
    }
}

/// This session's translation of a key (a packed one -- the pipeline
/// manifest's, the translation cache's -- as it is), else a claim to make it. The
/// cache's lock is held only for lookups and inserts: a translation held it
/// throughout, and every other thread's lookup, cached shaders too, waited
/// behind it -- ~12% of the graphics thread in the loads' long submissions
/// (run 20261031-003108).
fn cached_or_claim(code_hash: u64, key_hash: u64) -> Result<Translated, Claim> {
    let key = (code_hash, key_hash);
    loop {
        let tl = perf_t0();
        let g = CACHE.lock();
        if let Some(t) = tl {
            PREP_STATS[PREP_LOCK_WAIT].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let found = g.as_ref().and_then(|m| m.get(&key).cloned());
        drop(g);
        if let Some(t) = found {
            // (`tune spirv_lazy`: inflated here unless the caller is the
            // graphics thread -- 2 --, never -- 1 --, always -- 0.)
            if t.spirv.packed() {
                let lazy = crate::tune::get(crate::tune::SPIRV_LAZY);
                if lazy == 0 || (lazy == 2 && !on_gfx_thread()) {
                    let _ = t.spirv.unpack();
                }
            }
            return Ok(t);
        }
        let mut f = INFLIGHT.lock();
        if f.as_ref().is_some_and(|s| s.contains(&key)) {
            INFLIGHT_CV.wait(&mut f);
            continue;
        }
        // (Made between the lookup and the claim: looked up again.)
        if CACHE.lock().as_ref().is_some_and(|m| m.contains_key(&key)) {
            continue;
        }
        f.get_or_insert_with(Default::default).insert(key);
        return Err(Claim(key));
    }
}

/// Whether the calling thread is the graphics CP's (`GPU-gfx`).
fn on_gfx_thread() -> bool {
    thread_local! {
        static ON: std::cell::OnceCell<bool> = const { std::cell::OnceCell::new() };
    }
    ON.with(|o| *o.get_or_init(|| crate::log::thread_name() == "GPU-gfx"))
}

/// The translation key of a specialization (`prepare`).
pub fn spec_key(spec: &Spec) -> u64 {
    let mut h = super::render::FxHasher::default();
    spec.hash(&mut h);
    h.finish()
}

/// The translations kept (`CACHE`): count, the bytes their SPIR-V holds
/// (with their probe variants) and its size as plain words, for `memmap`.
pub fn translation_bytes() -> (usize, u64, u64) {
    let g = CACHE.lock();
    let Some(m) = g.as_ref() else { return (0, 0, 0) };
    let probes = |t: &Translated| 4 * t.probe.iter().flatten().map(|p| p.spirv.len()).sum::<usize>() as u64;
    let held = m.values().map(|t| t.spirv.held() + probes(t)).sum();
    let plain = m.values().map(|t| 4 * t.spirv.words() as u64 + probes(t)).sum();
    (m.len(), held, plain)
}

/// This session's translation of program `code_hash` with key `key_hash`.
pub fn cached_translation(code_hash: u64, key_hash: u64) -> Option<Translated> {
    CACHE.lock().as_ref()?.get(&(code_hash, key_hash)).cloned()
}

/// Keeps a translation made outside `prepare` (the pipeline manifest's) for
/// it, packed; returns the one kept (an earlier one made meanwhile wins)
/// with the plain words, for the caller's compile.
pub fn insert_translation(code_hash: u64, key_hash: u64, mut out: Output, page_marks: u8) -> Translated {
    let words = Arc::new(std::mem::take(&mut out.spirv));
    // (Packed before the lock: other threads translate meanwhile.)
    let packed = Spirv::new((*words).clone());
    let mut g = CACHE.lock();
    let map = g.get_or_insert_with(FastMap::default);
    let t = map.entry((code_hash, key_hash)).or_insert_with(|| Translated { out: Arc::new(out), spirv: packed, key_hash, probe: [None, None], page_marks }).clone();
    drop(g);
    super::tcache::note(code_hash, key_hash, page_marks, &t.out, &t.spirv);
    Translated { spirv: Spirv::Plain(words), ..t }
}

/// Keeps a translation of an earlier session (`tcache`) unless this
/// session has made it already.
pub(super) fn insert_loaded(code_hash: u64, key_hash: u64, out: Output, spirv: Spirv, page_marks: u8) {
    let mut g = CACHE.lock();
    g.get_or_insert_with(FastMap::default).entry((code_hash, key_hash)).or_insert_with(|| Translated { out: Arc::new(out), spirv, key_hash, probe: [None, None], page_marks });
}

/// The dwords of the decoded program at `addr` (`program`), for the
/// pipeline manifest.
fn program_words(addr: u64) -> Option<Vec<u32>> {
    let len = PROGRAMS.lock().as_ref()?.get(&addr)?.len_words;
    Some(super::shader_dump::code_slice(addr)?.get(..len)?.to_vec())
}

/// A program's code words and its fetch subroutine's SGPR, for the shader
/// dump: as `program` decoded them, else decoded now.
pub(super) fn program_dump_words(addr: u64) -> Option<(Vec<u32>, Option<u16>)> {
    let known = PROGRAMS.lock().as_ref().and_then(|m| m.get(&addr).map(|p| (p.len_words, p.fetch_sgpr)));
    let code = super::shader_dump::code_slice(addr)?;
    let (len, fetch_sgpr) = match known {
        Some(k) => k,
        None => {
            let insts = gcn::decode_program(code).ok()?;
            let last = insts.last()?;
            ((last.pc / 4 + last.len as u32) as usize, insts.iter().find(|i| i.enc == gcn::Enc::Sop1 && i.op == 33).map(|i| i.ssrc0()))
        }
    };
    Some((code.get(..len)?.to_vec(), fetch_sgpr))
}

/// Content hash of shader code (checked on every use of a cached program).
fn hash_words(w: &[u32]) -> u64 {
    let bytes = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4) };
    super::resources::hash_slice(w.len() as u64, bytes)
}

/// Vectors of finished `Prepared`s and specializations, kept for the next
/// `prepare` (heap allocations and frees of them per stage and draw were
/// ~4% of the graphics CP). One pool for all threads: the prepare thread
/// makes most `Prepared`s and the CP threads drop them (a pool per thread
/// freed ~2.7% of the graphics CP's time while the prepare thread allocated).
/// Each thread keeps a stash of each kind and trades with the shared pool
/// `POOL_BATCH` vectors at a time (`tune pool_local`): taking the shared
/// pool's lock for every vector - ~8 times per draw between the prepare
/// thread and the graphics CP - had them contend for it.
struct VecPool {
    res: Vec<Vec<ResolvedRes>>,
    specs: Vec<Vec<ResSpec>>,
    u32s: Vec<Vec<u32>>,
    u64s: Vec<Vec<u64>>,
    inputs: Vec<Vec<PsInput>>,
    logs: Vec<Vec<(u64, u32, u64)>>,
}

impl VecPool {
    const fn new() -> VecPool {
        VecPool { res: Vec::new(), specs: Vec::new(), u32s: Vec::new(), u64s: Vec::new(), inputs: Vec::new(), logs: Vec::new() }
    }
}

static POOL: parking_lot::Mutex<VecPool> = parking_lot::Mutex::new(VecPool::new());

thread_local! {
    /// This thread's stash (`VecPool`).
    static LOCAL_POOL: std::cell::RefCell<VecPool> = const { std::cell::RefCell::new(VecPool::new()) };
}

/// Vectors a thread's stash trades with the shared pool at a time.
const POOL_BATCH: usize = 32;

/// A pooled vector of the kind `kind` picks (empty, maybe with capacity).
fn pool_take<T>(kind: fn(&mut VecPool) -> &mut Vec<Vec<T>>) -> Vec<T> {
    if crate::tune::get(crate::tune::POOL_LOCAL) == 0 {
        return kind(&mut POOL.lock()).pop().unwrap_or_default();
    }
    LOCAL_POOL
        .try_with(|l| {
            let mut l = l.borrow_mut();
            let local = kind(&mut l);
            if local.is_empty() {
                let mut g = POOL.lock();
                let shared = kind(&mut g);
                let n = shared.len().min(POOL_BATCH);
                local.extend(shared.drain(shared.len() - n..));
            }
            local.pop().unwrap_or_default()
        })
        .unwrap_or_default()
}

/// A vector back to the pool of its kind.
fn pool_give<T>(kind: fn(&mut VecPool) -> &mut Vec<Vec<T>>, mut x: Vec<T>) {
    // (The prepare thread runs up to a submission ahead: hundreds of stages
    // in flight, returned in bursts. A pool of 32 freed most of them; 2048
    // freed some in the later areas - ~2,500 draws per frame with three
    // word vectors each - which the prepare thread then allocated again.)
    let cap = crate::tune::get(crate::tune::POOL_CAP).max(0) as usize;
    if x.capacity() == 0 || x.capacity() > 4096 {
        return;
    }
    x.clear();
    if crate::tune::get(crate::tune::POOL_LOCAL) == 0 {
        let mut g = POOL.lock();
        let shared = kind(&mut g);
        if shared.len() < cap {
            shared.push(x);
        }
        return;
    }
    let _ = LOCAL_POOL.try_with(|l| {
        let mut l = l.borrow_mut();
        let local = kind(&mut l);
        local.push(x);
        if local.len() >= 2 * POOL_BATCH {
            let mut g = POOL.lock();
            let shared = kind(&mut g);
            let n = POOL_BATCH.min(cap.saturating_sub(shared.len()));
            shared.extend(local.drain(local.len() - n..));
            // (The shared pool full: freed.)
            local.truncate(POOL_BATCH);
        }
    });
}

impl Drop for Prepared {
    fn drop(&mut self) {
        pool_give(|p| &mut p.res, std::mem::take(&mut self.resources));
        pool_give(|p| &mut p.u32s, std::mem::take(&mut self.sgpr_data));
        pool_give(|p| &mut p.u64s, std::mem::take(&mut self.mem_reads));
    }
}

thread_local! {
    /// Guest addresses read while preparing a shader (see `Prepared::mem_reads`).
    static READS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Mappings reads were validated against: (start, end) each, valid
    /// while MAP_GEN equals the second field; the third is the slot the next
    /// lookup replaces (round robin), the fourth the slot that answered last.
    /// (Looked at in place, the last answer first; the cost per call stayed
    /// about the same: ~2% of the graphics thread went to these checks,
    /// mostly `dry_valid`'s, which now skips them while the mappings are
    /// unchanged -- runs 20261026-004357, -011609.)
    static VMAS: std::cell::RefCell<([(u64, u64); VMA_SLOTS], u64, usize, usize)> = const { std::cell::RefCell::new(([(0, 0); VMA_SLOTS], u64::MAX, 0, 0)) };
    /// Start of the mapping the last successful `mapped` check found.
    static LAST_VMA_LO: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

// Dry preparation (`prepahead`): on the prepare thread, guest reads see the
// overlay of the dry-run CP's memory writes and are logged (address, dwords,
// and the words read - or their hash, `tune dry_words 0`) for the graphics
// CP to validate the result against memory.
thread_local! {
    static DRY_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static DRY_OVERLAY: std::cell::RefCell<Overlay> = std::cell::RefCell::new(Overlay::default());
    static DRY_LOG: std::cell::RefCell<Vec<(u64, u32, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The words of this preparation's reads (`tune dry_words`), and whether
    /// it logs them.
    static DRY_WORDS: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
    static DRY_WORDS_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `mem::MAP_GEN` when this preparation began (`DryLog::map_gen`).
    static DRY_GEN: std::cell::Cell<u64> = const { std::cell::Cell::new(u64::MAX) };
    /// The write tracker's stamp and the TSC when it began (`DryLog::seq0`).
    static DRY_SEQ: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// The dry-run CP's memory writes (dword-aligned ones; others are never read
/// back): by 4 KiB page, the dwords and which of them were written.
#[derive(Default)]
struct Overlay {
    pages: FastMap<u64, Box<OverlayPage>>,
    free: Vec<Box<OverlayPage>>,
}

struct OverlayPage {
    words: [u32; 1024],
    valid: [u64; 16],
    /// The submission whose dry run wrote the page last (`dry_set_sub`,
    /// `dry_prune`).
    sub: u64,
}

impl Overlay {
    fn write(&mut self, addr: u64, data: &[u32]) {
        if addr % 4 != 0 {
            return;
        }
        let mut i = 0;
        while i < data.len() {
            let a = addr + 4 * i as u64;
            let idx = ((a & 0xFFF) >> 2) as usize;
            let n = (1024 - idx).min(data.len() - i);
            let free = &mut self.free;
            let p = self.pages.entry(a >> 12).or_insert_with(|| {
                let mut p = free.pop().unwrap_or_else(|| Box::new(OverlayPage { words: [0; 1024], valid: [0; 16], sub: 0 }));
                p.valid = [0; 16];
                p
            });
            p.sub = DRY_SUB.get();
            p.words[idx..idx + n].copy_from_slice(&data[i..i + n]);
            for j in idx..idx + n {
                p.valid[j >> 6] |= 1 << (j & 63);
            }
            i += n;
        }
    }

    fn read(&self, addr: u64, words: &mut [u32]) {
        if self.pages.is_empty() || addr % 4 != 0 {
            return;
        }
        let mut i = 0;
        while i < words.len() {
            let a = addr + 4 * i as u64;
            let idx = ((a & 0xFFF) >> 2) as usize;
            let n = (1024 - idx).min(words.len() - i);
            if let Some(p) = self.pages.get(&(a >> 12)) {
                for k in 0..n {
                    let j = idx + k;
                    if p.valid[j >> 6] >> (j & 63) & 1 != 0 {
                        words[i + k] = p.words[j];
                    }
                }
            }
            i += n;
        }
    }

    fn clear(&mut self) {
        let free = &mut self.free;
        free.extend(self.pages.drain().map(|(_, p)| p));
    }

    /// Forgets the pages last written by submissions before `sub`.
    fn prune(&mut self, sub: u64) {
        let old: smallvec::SmallVec<[u64; 16]> = self.pages.iter().filter(|(_, p)| p.sub < sub).map(|(&k, _)| k).collect();
        for k in old {
            if let Some(p) = self.pages.remove(&k) {
                self.free.push(p);
            }
        }
    }
}

/// Dwords hashed in four independent lanes (pairs of words), folded in at
/// the end: one multiply chain per word was most of the graphics CP's check
/// of a prepared result (`dry_valid`).
#[derive(Default)]
struct WordHash {
    lanes: [u64; 4],
    tail: super::render::FxHasher,
    n: u64,
}

impl WordHash {
    /// Words in order; every call but the last must pass a multiple of 8.
    fn add(&mut self, w: &[u32]) {
        let mut chunks = w.chunks_exact(8);
        for c in &mut chunks {
            for (l, lane) in self.lanes.iter_mut().enumerate() {
                let v = c[2 * l] as u64 | (c[2 * l + 1] as u64) << 32;
                *lane = (lane.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
            }
        }
        for &r in chunks.remainder() {
            self.tail.write_u32(r);
        }
        self.n += w.len() as u64;
    }

    fn finish(mut self) -> u64 {
        for l in self.lanes {
            self.tail.write_u64(l);
        }
        self.tail.write_u64(self.n);
        self.tail.finish()
    }
}

fn hash_dwords(w: &[u32]) -> u64 {
    let mut h = WordHash::default();
    h.add(w);
    h.finish()
}

/// Starts logging this thread's guest reads (one preparation).
pub fn dry_begin() {
    DRY_LOG.with(|l| l.borrow_mut().clear());
    DRY_WORDS.with(|w| w.borrow_mut().clear());
    DRY_WORDS_ON.set(crate::tune::get(crate::tune::DRY_WORDS) != 0);
    DRY_GEN.set(crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire));
    DRY_SEQ.set((super::writes::SEQ_NOW.load(std::sync::atomic::Ordering::Acquire), unsafe { core::arch::x86_64::_rdtsc() }));
    DRY_ON.set(true);
}

/// A dry preparation's reads (`dry_end`), checked by `dry_valid`: (address,
/// dwords, the words' offset in `words`) - without `words`, (address,
/// dwords, hash). The vectors go back to the pool when dropped (on the CP
/// thread that took the result).
pub struct DryLog {
    reads: Vec<(u64, u32, u64)>,
    words: Option<Vec<u32>>,
    /// The mapping generation every read was checked under (`mapped`), or
    /// u64::MAX when the mappings changed while it ran: while `mem::MAP_GEN`
    /// still has it, the reads need no mapping check again (`dry_valid`;
    /// those checks were ~3% of the graphics thread, run 20261026-011609;
    /// without them the Shrine's frame median 345.6 vs 363.1 ms, faster in
    /// four rounds of four, run -013326).
    map_gen: u64,
    /// The write tracker's stamp and the TSC when the preparation began
    /// (`dry_first_change`, `tune stale_diag`).
    seq0: (u64, u64),
}

impl DryLog {
    /// Prefetches what `dry_valid` will read: the log and the guest words it
    /// compares (the first 16 reads; prefetches never fault).
    pub fn prefetch(&self) {
        prefetch_bytes(self.reads.as_ptr() as *const u8, std::mem::size_of_val(&self.reads[..]));
        if let Some(w) = &self.words {
            prefetch_bytes(w.as_ptr() as *const u8, w.len() * 4);
        }
        for &(addr, n, _) in self.reads.iter().take(16) {
            prefetch_bytes(addr as *const u8, n as usize * 4);
        }
    }
}

/// Prefetches up to 512 bytes from `p` into the caches.
pub fn prefetch_bytes(p: *const u8, bytes: usize) {
    let mut o = 0;
    while o < bytes.min(512) {
        unsafe { core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(p.wrapping_add(o) as *const i8) };
        o += 64;
    }
}

impl Drop for DryLog {
    fn drop(&mut self) {
        pool_give(|p| &mut p.logs, std::mem::take(&mut self.reads));
        if let Some(w) = self.words.take() {
            pool_give(|p| &mut p.u32s, w);
        }
    }
}

/// Ends the log started by `dry_begin` and returns it.
pub fn dry_end() -> DryLog {
    DRY_ON.set(false);
    // (Copied into pooled vectors: the thread's log keeps its capacity.)
    let mut reads = pool_take(|p| &mut p.logs);
    DRY_LOG.with(|l| reads.extend_from_slice(&l.borrow()));
    let words = DRY_WORDS_ON.get().then(|| {
        let mut v = pool_take(|p| &mut p.u32s);
        DRY_WORDS.with(|w| v.extend_from_slice(&w.borrow()));
        v
    });
    let g = DRY_GEN.get();
    let map_gen = if crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire) == g { g } else { u64::MAX };
    DryLog { reads, words, map_gen, seq0: DRY_SEQ.get() }
}

/// Diagnostics (`tune stale_diag`): the first guest word a dry preparation
/// read that holds another value now -- (address, then, now, the write
/// tracker's stamp and the TSC when it began) -- for logs with the words.
pub fn dry_first_change(log: &DryLog) -> Option<(u64, u32, u32, (u64, u64))> {
    let words = log.words.as_ref()?;
    for &(addr, n, off) in &log.reads {
        let (n, off) = (n as usize, off as usize);
        if !mapped(addr, addr + 4 * n as u64) {
            continue;
        }
        let then = words.get(off..off + n)?;
        let now = unsafe { std::slice::from_raw_parts(addr as *const u32, n) };
        if let Some(k) = (0..n).find(|&k| then[k] != now[k]) {
            return Some((addr + 4 * k as u64, then[k], now[k], log.seq0));
        }
    }
    None
}

/// The dry-run CP wrote guest [addr, addr+4*len): later reads see it.
pub fn dry_write(addr: u64, data: &[u32]) {
    DRY_OVERLAY.with(|o| o.borrow_mut().write(addr, data));
}

/// Forgets the overlay (the real writes are in guest memory now).
pub fn dry_clear() {
    DRY_OVERLAY.with(|o| o.borrow_mut().clear());
}

thread_local! {
    /// The submission this thread's dry run is in (`dry_set_sub`).
    static DRY_SUB: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The dry run's writes from now on are submission `sub`'s (`dry_prune`).
pub fn dry_set_sub(sub: u64) {
    DRY_SUB.set(sub);
}

/// Forgets the overlay's pages last written by submissions before `sub`
/// (the CP has executed those: their writes are in guest memory), keeping
/// the later ones (`tune prep_lead`: a dry run ahead of the CP).
pub fn dry_prune(sub: u64) {
    DRY_OVERLAY.with(|o| o.borrow_mut().prune(sub));
}

/// Guest dwords at `addr` as the dry-run CP sees them (constant RAM loads).
pub fn dry_read(addr: u64, out: &mut [u32]) {
    for (k, w) in out.iter_mut().enumerate() {
        *w = unsafe { std::ptr::read_volatile((addr + 4 * k as u64) as *const u32) };
    }
    dry_overlay(addr, out);
}

fn dry_overlay(addr: u64, words: &mut [u32]) {
    DRY_OVERLAY.with(|o| o.borrow().read(addr, words));
}

/// A dry preparation read `words` at `addr` (after `dry_overlay`): logged.
fn dry_seen(addr: u64, words: &mut [u32]) {
    dry_overlay(addr, words);
    if !DRY_WORDS_ON.get() {
        DRY_LOG.with(|l| l.borrow_mut().push((addr, words.len() as u32, hash_dwords(words))));
        return;
    }
    // (A read continuing the previous one in the same mapping - the one the
    // read was just checked against - extends it: one check for both.)
    let vlo = LAST_VMA_LO.get();
    DRY_WORDS.with(|w| {
        let mut w = w.borrow_mut();
        DRY_LOG.with(|l| {
            let mut l = l.borrow_mut();
            match l.last_mut() {
                Some(e) if e.0 + 4 * e.1 as u64 == addr && e.0 >= vlo => e.1 += words.len() as u32,
                _ => l.push((addr, words.len() as u32, w.len() as u64)),
            }
        });
        w.extend_from_slice(words);
    });
}

/// Whether guest memory still holds what a dry preparation read.
pub fn dry_valid(log: &DryLog) -> bool {
    dry_check(log) == 0
}

/// `dry_valid` with the reason (SOTC_PERF: `prepahead::STATS`): 0 valid, 1
/// a read no longer mapped, 2 a word changed.
pub fn dry_check(log: &DryLog) -> u8 {
    // (Mappings unchanged since the preparation checked its reads: still
    // mapped; `tune dry_map_check` 1 checks every read anyway.)
    let same_maps = log.map_gen != u64::MAX && crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire) == log.map_gen && crate::tune::get(crate::tune::DRY_MAP_CHECK) == 0;
    if let Some(words) = &log.words {
        for &(addr, n, off) in &log.reads {
            let (n, off) = (n as usize, off as usize);
            if !(same_maps || mapped(addr, addr + 4 * n as u64)) {
                return 1;
            }
            if !words.get(off..off + n).is_some_and(|w| unsafe { std::slice::from_raw_parts(addr as *const u32, n) } == w) {
                return 2;
            }
        }
        return 0;
    }
    let mut buf = [0u32; 64];
    for &(addr, n, h) in &log.reads {
        let end = addr + 4 * n as u64;
        if !same_maps && !mapped(addr, end) {
            return 1;
        }
        // (Chunks of 64 words: a multiple of 8, as `WordHash::add` needs.)
        let mut hs = WordHash::default();
        let mut a = addr;
        while a < end {
            let k = (((end - a) / 4) as usize).min(buf.len());
            // (One copy of the chunk: the words as the CP would read them now.)
            unsafe { std::ptr::copy_nonoverlapping(a as *const u32, buf.as_mut_ptr(), k) };
            hs.add(&buf[..k]);
            a += 4 * k as u64;
        }
        if hs.finish() != h {
            return 2;
        }
    }
    0
}

/// Records a guest read [lo, hi) for `Prepared::mem_reads` (bounds pairs,
/// flattened): a read overlapping the previous one or within 64 bytes of it
/// widens that one (descriptor tables are read in runs).
fn note_read(lo: u64, hi: u64) {
    READS.with(|r| {
        let mut r = r.borrow_mut();
        let n = r.len();
        if n >= 2 && lo <= r[n - 1] + 64 && hi + 64 >= r[n - 2] {
            r[n - 2] = r[n - 2].min(lo);
            r[n - 1] = r[n - 1].max(hi);
        } else {
            r.push(lo);
            r.push(hi);
        }
    });
}

/// Mappings `mapped` remembers (a draw reads descriptor tables, constant
/// buffers and scalar-load data from several mappings, alternately: with one
/// remembered mapping, locked lookups of the memory map were ~3-4% of the
/// GPU thread's time, run 20261012-182332).
const VMA_SLOTS: usize = 8;

/// Whether guest [lo, hi) lies in one committed mapping. Descriptor tables of
/// consecutive draws sit in the same mappings: the lookup is skipped while
/// the mappings are unchanged.
fn mapped(lo: u64, hi: u64) -> bool {
    if lo >= hi || !crate::mem::is_guest(lo, hi - lo) {
        return false;
    }
    let generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let found = VMAS.with_borrow_mut(|(slots, g, next, last)| {
        if *g != generation {
            *slots = [(0, 0); VMA_SLOTS];
            (*g, *next, *last) = (generation, 0, 0);
            return None;
        }
        // (The slot that answered last first: consecutive reads mostly hit it.)
        let (s, e) = slots[*last];
        if lo >= s && hi <= e {
            return Some(s);
        }
        let i = slots.iter().position(|&(s, e)| lo >= s && hi <= e)?;
        *last = i;
        Some(slots[i].0)
    });
    if let Some(s) = found {
        LAST_VMA_LO.set(s);
        return true;
    }
    let (start, end) = {
        let st = crate::mem::map_read();
        let Some(v) = st.find(lo) else { return false };
        if v.kind == crate::mem::VmaKind::Reserved || hi > v.end() {
            return false;
        }
        (v.start, v.end())
    };
    LAST_VMA_LO.set(start);
    VMAS.with_borrow_mut(|(slots, g, next, last)| {
        if *g == generation {
            slots[*next] = (start, end);
            *last = *next;
            *next = (*next + 1) % VMA_SLOTS;
        }
    });
    true
}

fn guest_u32(addr: u64) -> Option<u32> {
    if addr % 4 != 0 || !mapped(addr, addr + 4) {
        return None;
    }
    note_read(addr, addr + 4);
    let mut v = [unsafe { std::ptr::read_volatile(addr as *const u32) }];
    if DRY_ON.get() {
        dry_seen(addr, &mut v);
    }
    Some(v[0])
}

/// Reads `out.len()` consecutive guest dwords at `addr` with one mapping
/// check; false when unaligned or not mapped.
fn guest_read_words(addr: u64, out: &mut [u32]) -> bool {
    let end = addr + 4 * out.len() as u64;
    if addr % 4 != 0 || out.is_empty() || !mapped(addr, end) {
        return false;
    }
    note_read(addr, end);
    for (k, w) in out.iter_mut().enumerate() {
        *w = unsafe { std::ptr::read_volatile((addr + 4 * k as u64) as *const u32) };
    }
    if DRY_ON.get() {
        dry_seen(addr, out);
    }
    true
}

/// Appends `n` guest dwords from `addr` to `out` (0 for unreadable ones).
fn guest_read_into(addr: Option<u64>, n: u32, out: &mut Vec<u32>) {
    match addr {
        Some(a) if a % 4 == 0 && mapped(a, a + 4 * n as u64) => {
            note_read(a, a + 4 * n.max(1) as u64);
            let start = out.len();
            out.extend((0..n as u64).map(|k| unsafe { std::ptr::read_volatile((a + 4 * k) as *const u32) }));
            if DRY_ON.get() && n > 0 {
                dry_seen(a, &mut out[start..]);
            }
        }
        Some(a) => out.extend((0..n as u64).map(|k| guest_u32(a + 4 * k).unwrap_or(0))),
        None => out.extend(std::iter::repeat_n(0, n as usize)),
    }
}

/// Decodes (and caches) the program at `addr`: instructions, code hash and
/// the fetch-call SGPR (see `Program::fetch_sgpr`).
fn program(addr: u64) -> Result<(Arc<Vec<gcn::Inst>>, u64, Option<u16>), String> {
    // Code changes only through CPU writes (new CPU epoch) or the CP's
    // direct memory accesses (which start one too): checked once per epoch
    // that applies to the command (see `super::CPU_EPOCH`).
    let epoch = super::CPU_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
    let required = super::REQUIRED_EPOCH.with(|r| r.get());
    if let Some(p) = PROGRAMS.lock().as_ref().and_then(|m| m.get(&addr)).filter(|p| p.checked >= required) {
        return Ok((p.insts.clone(), p.hash, p.fetch_sgpr));
    }
    let code = super::shader_dump::code_slice(addr).ok_or_else(|| format!("shader {addr:#x} not mapped"))?;
    let mut g = PROGRAMS.lock();
    let map = g.get_or_insert_with(FastMap::default);
    if let Some(p) = map.get_mut(&addr) {
        if p.len_words <= code.len() && hash_words(&code[..p.len_words]) == p.hash {
            p.checked = epoch;
            return Ok((p.insts.clone(), p.hash, p.fetch_sgpr));
        }
    }
    let insts = gcn::decode_program(code).map_err(|e| format!("decode {addr:#x}: {}", e.0))?;
    let last = insts.last().unwrap();
    let len = (last.pc / 4 + last.len as u32) as usize;
    let hash = hash_words(&code[..len]);
    let fetch_sgpr = insts.iter().find(|i| i.enc == gcn::Enc::Sop1 && i.op == 33).map(|i| i.ssrc0());
    let insts = Arc::new(insts);
    map.insert(addr, Program { len_words: len, hash, insts: insts.clone(), checked: epoch, fetch_sgpr });
    Ok((insts, hash, fetch_sgpr))
}

fn eval_ptr<'a>(p: &'a Ptr, user: &[u32], memo: &mut PtrMemo<'a>) -> Option<u64> {
    match p {
        Ptr::User(i) => Some((*user.get(*i as usize)? as u64) | ((*user.get(*i as usize + 1)? as u64) << 32)),
        Ptr::Mem(inner, off) => {
            let base = eval_ptr_m(inner, user, memo)? + *off as u64;
            Some((guest_u32(base)? as u64) | ((guest_u32(base + 4)? as u64) << 32))
        }
        Ptr::Abs(a) => Some(*a),
        Ptr::Pair(lh) => Some(eval(&lh.0, user, memo)? as u64 | (eval(&lh.1, user, memo)? as u64) << 32),
    }
}

/// Pointers evaluated during one preparation: the dwords of a descriptor
/// (and scalar loads) share their table pointer, which would otherwise be
/// read from guest memory again for every dword.
type PtrMemo<'a> = smallvec::SmallVec<[(&'a Ptr, Option<u64>); 8]>;

fn eval_ptr_m<'a>(p: &'a Ptr, user: &[u32], memo: &mut PtrMemo<'a>) -> Option<u64> {
    if !matches!(p, Ptr::Mem(..) | Ptr::Pair(..)) {
        return eval_ptr(p, user, memo);
    }
    if let Some((_, v)) = memo.iter().find(|(q, _)| *q == p) {
        return *v;
    }
    let v = eval_ptr(p, user, memo);
    memo.push((p, v));
    v
}

/// Descriptor of a 1x1 opaque white RGBA8 texture in runtime-owned guest
/// memory (linear), standing in for image descriptors shaders load at run
/// time (see `prepare_tess`).
fn placeholder_tsharp() -> [u32; 8] {
    static T: std::sync::OnceLock<[u32; 8]> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        let a = crate::mem::arena_alloc(4096, 256);
        super::resources::copy_to_guest(&[0xFF; 4096], a);
        // DATA_FORMAT 8_8_8_8 UNORM; DST_SEL xyzw, TILING_INDEX 8 (linear), TYPE 2D.
        [(a >> 8) as u32, ((a >> 40) & 0xFF) as u32 | (10 << 20), 0, 0xFAC | (8 << 20) | ((desc::T_2D as u32) << 28), 0, 0, 0, 0]
    })
}

fn eval<'a>(p: &'a Prov, user: &[u32], memo: &mut PtrMemo<'a>) -> Option<u32> {
    match p {
        Prov::User(i) => user.get(*i as usize).copied(),
        Prov::Const(c) => Some(*c),
        Prov::Mem(ptr, off) => guest_u32(eval_ptr_m(ptr, user, memo)? + *off as u64),
        Prov::PtrLo(ptr, b) => Some((eval_ptr_m(ptr, user, memo)? + *b as u64) as u32),
        Prov::PtrHi(ptr, b) => Some(((eval_ptr_m(ptr, user, memo)? + *b as u64) >> 32) as u32),
        Prov::Op(o, ab) => Some(o.apply(eval(&ab.0, user, memo)?, eval(&ab.1, user, memo)?)),
        // (Run-time values: the shader computes them.)
        Prov::DynLo(_) | Prov::DynHi(_) | Prov::Unknown => None,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ResolvedRes {
    Buffer(Vsharp),
    Image(Tsharp),
    Sampler(Ssharp),
}

/// Everything needed to bind one shader stage for a draw/dispatch.
pub struct Prepared {
    pub stage: Stage,
    pub addr: u64,
    pub translated: Translated,
    pub resources: Vec<ResolvedRes>,
    pub sgpr_data: Vec<u32>,
    /// The program's resource usage (`StageInfo`): one shared block per
    /// program - four reference counts per preparation were ~0.6% of the
    /// graphics thread in drops alone (their counts moved between the
    /// prepare thread's and the CP's cores), run 20261029-051629.
    pub info: Arc<StageInfo>,
    /// Guest memory read while resolving descriptors and scalar loads
    /// (record time), as [lo, hi) bounds pairs, flattened: it must not have
    /// pending GPU writes (`Renderer::guard_read_ranges`).
    pub mem_reads: Vec<u64>,
    /// Hash of the program's code (with its fetch subroutine), see
    /// `code_hash_now`.
    pub code_hash: u64,
    /// The engine's scatter kernel: (records resource, destination resource).
    pub scatter: Option<(usize, usize)>,
    /// Destination dwords the scatter records write, as byte ranges (set by
    /// the renderer from the records before the dispatch is recorded).
    pub sparse_writes: Option<Vec<(u64, u64)>>,
    /// The engine's buffer copy / fill kernels (see `Utility`).
    pub utility: Option<Utility>,
    /// Role in a tessellated draw (LS/HS: compute, DS: evaluation stage).
    pub tess: TessRole,
    /// Ring bytes its buffer bindings may need (host, device), as the
    /// renderer's `binding_bytes` counts them without zero-copy: computed
    /// here, on the prepare thread for most commands.
    pub ring_bytes: (u64, u64),
    /// The user SGPRs (bit per index) its resolution depends on beyond their
    /// own `sgpr_data` dwords: descriptors, scalar loads, values, the fetch
    /// subroutine (`Plan::user_refs`). A result prepared with other values
    /// in the rest holds once those dwords are replaced (`prepahead`'s
    /// indirect draws).
    pub user_refs: u32,
    /// The title's temporal AA (its program's marker `s_mov_b32 m0,
    /// 0xa402ddac`): replaced by an upscaler when one is chosen (`upscale`).
    pub taa: bool,
    /// The title's HUD composite (R::HudResolve): the picture's resource
    /// index. Its pixel shader at the render size (marker `s_mov_b32 m0,
    /// 0x1adda495`; the HUD's image_sample at 0x54, the picture's at 0x64),
    /// or below the output size (marker 0x9e6767fc: the picture scaled up
    /// by a 5-tap Catmull-Rom filter with a luma clamp -- image_sample_lz at
    /// 0x1b4.. -- the HUD's sample at 0x1f4). With upscaling the picture
    /// sample takes the chosen upscaler's output-size picture
    /// (`upscale::record_hud`).
    pub hud: Option<usize>,
    /// The scaling composite's picture size constants (s16..s19: width,
    /// height, 1/width, 1/height, a scalar load at 0x24): their index in
    /// `sgpr_data`. Set to the output size with an upscaler's picture, the
    /// filter's taps fall on its texels and it copies them 1:1.
    pub hud_sizes: Option<usize>,
    /// `Spec::sgpr_stride`.
    pub sgpr_stride: u32,
}

/// Engine utility kernels the renderer can perform as image operations when
/// they cover a whole render-target surface.
#[derive(Clone, Copy, Debug)]
pub enum Utility {
    /// Thread t (64 per workgroup) copies dword t of `src` to `dst`
    /// (bounded by the destination's records).
    Copy { src: usize, dst: usize },
    /// Every element of `dst` covered by the dispatch (`per_group` elements
    /// per workgroup) gets the 4-dword value read from `value` (offset 0),
    /// stored through the destination's format.
    Fill { value: usize, dst: usize, per_group: u64 },
    /// SOTC's pattern copy: thread t (64 per workgroup) below `count` and the
    /// destination's records stores element `t & m` (`modulo`: `t % m`) of
    /// `src` to element t of `dst` (format x loads and stores); count and m
    /// are dwords 0 and 1 of `params`. m = 0 (1) is a fill, a period at
    /// least as long as the dispatch a copy.
    Pattern { src: usize, dst: usize, params: usize, modulo: bool },
    /// SOTC's "prep indirect compute": one thread stores the next indirect
    /// dispatch's arguments {max(1, ceil(n / 64)), 1, 1, n, ..} to `dst`, n
    /// bounded by the title's own limit. Run as the kernel it is; what it
    /// stores needs no validation (`Renderer::indirect_args`).
    ArgsPrep { dst: usize },
}

fn match_utility(code: &[gcn::Inst], plan: &Plan) -> Option<Utility> {
    let insts: Vec<&gcn::Inst> = code.iter().filter(|i| i.name() != "s_waitcnt").collect();
    let names: Vec<String> = insts.iter().map(|i| i.name()).collect();
    let is = |p: &[&str]| names.len() == p.len() && names.iter().zip(p).all(|(a, b)| a == b);
    let res = |k: usize| plan.inst_res.get(&insts[k].pc).map(|r| r.0);
    // Pattern copy: count check, m, (t & m | t % m), load, bound check, store.
    // Heads: SOTC's (with trace markers) and another port's; the params loads (count at
    // offset 0, m at 4) and the group-size multiply by their position.
    const PATTERN_HEADS: [(&[&str], usize, usize, usize); 2] = [
        (&["s_mov_b32", "s_mov_b32", "s_ttracedata", "s_mul_i32", "s_buffer_load_dword", "v_add_i32", "v_cmpx_gt_u32", "s_cbranch_execz", "s_buffer_load_dword"], 4, 8, 3),
        (&["s_mov_b32", "s_mul_i32", "s_buffer_load_dword", "v_add_i32", "v_cmpx_gt_u32", "s_cbranch_execz", "s_buffer_load_dword"], 2, 6, 1),
    ];
    const PATTERN_TAIL: [&str; 4] = ["buffer_load_format_x", "v_cmpx_gt_u32", "buffer_store_format_x", "s_endpgm"];
    let n = names.len();
    for (head, i0, i1, mul) in PATTERN_HEADS {
        let h = head.len();
        if n <= h + 4 || !names[..h].iter().zip(head).all(|(a, b)| a == b) || !names[n - 4..].iter().zip(PATTERN_TAIL).all(|(a, b)| a == b) {
            continue;
        }
        // (64 threads per group: inline constant 192.)
        if insts[mul].ssrc0() != 192 && insts[mul].ssrc1() != 192 {
            continue;
        }
        let mid = &names[h..n - 4];
        // (The modulo by an unsigned division: 24 instructions in another port's
        // build of the kernel, 25 in SOTC's - SetViewParams' copies.)
        let modulo = match mid.len() {
            1 if mid[0] == "v_and_b32" => Some(false),
            24 | 25 if mid.iter().any(|m| m == "v_rcp_iflag_f32") && mid.iter().filter(|m| *m == "v_mul_hi_u32").count() == 2 => Some(true),
            _ => None,
        };
        let offs = (insts[i0].smrd_const_offset(), insts[i1].smrd_const_offset());
        if let (Some(modulo), (Some(0), Some(4))) = (modulo, offs) {
            let params = res(i0)?;
            if res(i1)? == params {
                return Some(Utility::Pattern { src: res(n - 4)?, dst: res(n - 2)?, params, modulo });
            }
        }
    }
    const ARGS_PREP: [&str; 59] = ["s_mov_b32", "s_mov_b32", "s_ttracedata", "s_load_dwordx2", "s_mov_b32", "s_load_dword", "s_cmp_lg_u32", "s_cbranch_scc0", "s_load_dword", "s_load_dwordx4", "s_mul_i32", "s_buffer_load_dword", "s_min_u32", "s_load_dword", "s_load_dwordx4", "s_load_dword", "s_mul_i32", "s_buffer_load_dword", "s_mul_i32", "s_cmp_eq_u32", "s_cselect_b64", "s_cmp_lg_u32", "s_cselect_b64", "s_and_b64", "s_cbranch_vccz", "s_trap", "v_mov_b32", "s_load_dword", "s_load_dwordx4", "v_mov_b32", "s_min_u32", "s_add_i32", "s_lshr_b32", "s_max_u32", "v_mov_b32", "v_mov_b32", "v_mov_b32", "v_mov_b32", "v_mov_b32", "s_mov_b64", "v_cmpx_gt_u32", "buffer_store_format_x", "s_mov_b64", "s_mov_b64", "v_cmpx_gt_u32", "buffer_store_format_x", "s_mov_b64", "s_mov_b64", "v_cmpx_gt_u32", "buffer_store_format_x", "s_mov_b64", "v_mov_b32", "s_mov_b64", "v_cmpx_gt_u32", "buffer_store_format_x", "s_mov_b64", "v_cmpx_gt_u32", "buffer_store_format_x", "s_endpgm"];
    if is(&ARGS_PREP) {
        return Some(Utility::ArgsPrep { dst: res(41)? });
    }
    const COPY: [&str; 8] = ["s_mov_b32", "s_lshl_b32", "v_add_i32", "buffer_load_format_x", "v_cmp_gt_u32", "s_and_saveexec_b64", "buffer_store_format_x", "s_endpgm"];
    const FILL1: [&str; 10] = ["s_mov_b32", "s_lshl_b32", "v_add_i32", "s_buffer_load_dwordx4", "v_mov_b32", "v_mov_b32", "v_mov_b32", "v_mov_b32", "buffer_store_format_xyzw", "s_endpgm"];
    const FILL2: [&str; 22] = [
        "s_mov_b32",
        "s_lshl_b32",
        "v_add_i32",
        "s_buffer_load_dwordx4",
        "v_lshrrev_b32",
        "v_sub_i32",
        "v_lshlrev_b32",
        "v_add_i32",
        "v_lshlrev_b32",
        "v_add_i32",
        "v_mov_b32",
        "v_mov_b32",
        "v_mov_b32",
        "v_mov_b32",
        "v_add_i32",
        "v_mov_b32",
        "v_mov_b32",
        "v_mov_b32",
        "v_mov_b32",
        "buffer_store_format_xyzw",
        "buffer_store_format_xyzw",
        "s_endpgm",
    ];
    if is(&COPY) {
        return Some(Utility::Copy { src: res(3)?, dst: res(6)? });
    }
    // another port's copy kernel: thread id = group * 64 (inline constant 192) + lane
    // through v_sad_u32, then the same load, bounds test and store.
    const COPY_TLG: [&str; 7] = ["s_mov_b32", "s_mul_i32", "v_sad_u32", "buffer_load_format_x", "v_cmpx_gt_u32", "buffer_store_format_x", "s_endpgm"];
    if is(&COPY_TLG) && insts[1].ssrc1() == 192 {
        return Some(Utility::Copy { src: res(3)?, dst: res(5)? });
    }
    if is(&FILL1) {
        return Some(Utility::Fill { value: res(3)?, dst: res(8)?, per_group: 64 });
    }
    if is(&FILL2) {
        return Some(Utility::Fill { value: res(3)?, dst: res(19)?, per_group: 128 });
    }
    None
}

/// A program's resource usage, shared by its preparations
/// (`Prepared::info`).
#[derive(Default)]
pub struct StageInfo {
    /// Buffer resources written by the shader (need write-back to guest memory).
    pub written_buffers: Vec<usize>,
    /// Buffer resources read by the shader (need current guest contents).
    pub read_buffers: Vec<usize>,
    /// Debug: instruction pcs using each resource (frame traces).
    pub res_pcs: Vec<Vec<u32>>,
    /// Per resource: images used only by image_load / image_load_mip
    /// (integer texel coordinates, no sampler or size query).
    pub load_only: Vec<bool>,
}

/// Per-program analysis (independent of user-data values), cached by
/// (code hash, address, user SGPR count).
struct Analyzed {
    code: Arc<Vec<gcn::Inst>>,
    plan: Plan,
    info: Arc<StageInfo>,
    scatter: Option<(usize, usize)>,
    utility: Option<Utility>,
    /// Exports to pos1..3 (vertex shaders): their use depends on
    /// PA_CL_VS_OUT_CNTL, which then becomes part of the translation key.
    extra_pos: bool,
    /// Per resource: its descriptor is consecutive dwords behind one pointer.
    res_block: Vec<bool>,
    /// `Prepared::user_refs`.
    user_refs: u32,
}

static ANALYZED: Mutex<Option<FastMap<(u64, u64, u16), Arc<Analyzed>>>> = Mutex::new(None);

/// Programs (code hashes) whose preparation waited for a GPU write overlapping
/// what it read (`render::guard_read_ranges`): prepared with their data-only
/// scalar loads read by the shader (`tune gpu_sloads` 1).
static GPU_LOADS: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
static GPU_LOADS_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Program `code_hash` from now on reads its data-only scalar loads itself
/// (`tune gpu_sloads` 1; logged once per program).
pub fn note_gpu_loads(code_hash: u64) {
    if crate::tune::get(crate::tune::GPU_SLOADS) != 1 {
        return;
    }
    if GPU_LOADS.lock().get_or_insert_with(Default::default).insert(code_hash) {
        let n = GPU_LOADS_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 32 {
            crate::info!("shader {code_hash:#x}: its preparation waited for a GPU write it read; its data-only scalar loads are read by the shader from now on ({n} programs)");
        }
    }
}

/// Whether program `code_hash` is prepared with `analysis::analyze_ex(.., true)`
/// (`tune gpu_sloads`: 0 never, 1 programs `note_gpu_loads` named, 2 all).
fn gpu_loads_for(code_hash: u64) -> bool {
    match crate::tune::get(crate::tune::GPU_SLOADS) {
        0 => false,
        1 => GPU_LOADS_N.load(std::sync::atomic::Ordering::Relaxed) > 0 && GPU_LOADS.lock().as_ref().is_some_and(|s| s.contains(&code_hash)),
        _ => true,
    }
}

/// Recognizes the engine's scatter kernel: per workgroup a record {dst dword
/// index, src dword index, count - 1} is loaded from buffer R; lanes
/// 0..=count copy src[src + lane] to dst[dst + lane] (bounded by the
/// destination size). Its destination binding spans gigabytes while each
/// dispatch writes a few kilobytes; the records say which.
fn match_scatter(code: &[gcn::Inst], plan: &Plan) -> Option<(usize, usize)> {
    const PATTERN: [&str; 13] = [
        "s_mov_b32",
        "v_mov_b32",
        "buffer_load_format_xyz",
        "v_cmp_ge_u32",
        "s_and_saveexec_b64",
        "v_add_i32",
        "s_cbranch_execz",
        "buffer_load_format_x",
        "v_add_i32",
        "v_cmp_gt_u32",
        "s_and_saveexec_b64",
        "buffer_store_format_x",
        "s_endpgm",
    ];
    let insts: Vec<&gcn::Inst> = code.iter().filter(|i| i.name() != "s_waitcnt").collect();
    if insts.len() != PATTERN.len() || insts.iter().zip(PATTERN).any(|(i, p)| i.name() != p) {
        return None;
    }
    let records = plan.inst_res.get(&insts[2].pc)?.0;
    let dst = plan.inst_res.get(&insts[11].pc)?.0;
    (records != dst).then_some((records, dst))
}

/// Register state for a stage, captured at draw time.
pub struct StageRegs<'a> {
    pub stage: Stage,
    pub regs: &'a Regs,
}

const VS_PGM_LO: u32 = 0x2C48;
const LS_PGM_LO: u32 = 0x2D48;
const HS_PGM_LO: u32 = 0x2D08;
const PS_PGM_LO: u32 = 0x2C08;
const CS_PGM_LO: u32 = 0x2E0C;

fn image_dim(t: &Tsharp) -> ImageDim {
    match t.ty {
        desc::T_1D => ImageDim::D1,
        desc::T_3D => ImageDim::D3,
        desc::T_CUBE => {
            if t.last_array > t.base_array { ImageDim::CubeArray } else { ImageDim::Cube }
        }
        desc::T_1D_ARRAY => ImageDim::D1Array,
        desc::T_2D_ARRAY | desc::T_2D_MSAA_ARRAY => ImageDim::D2Array,
        _ => ImageDim::D2,
    }
}

/// Shader debug captures by shader address (see `debug_capture`).
type CaptureSpecs = Vec<(u64, Vec<(u32, u32, bool)>)>;

/// Parses `<shader addr>:<pc>:v<N>[:<pc2>:v<M>][;<addr>:...]` (`u<N>`: an
/// unsigned integer converted to float).
pub fn parse_debug_capture(v: &str) -> CaptureSpecs {
    v.split(';')
        .filter_map(|e| {
            let mut it = e.trim().split(':');
            let a = u64::from_str_radix(it.next()?.trim_start_matches("0x"), 16).ok()?;
            let mut caps = Vec::new();
            while let (Some(pc), Some(r)) = (it.next(), it.next()) {
                // vN: raw bits; uN: unsigned integer converted to float.
                let int = r.starts_with('u');
                caps.push((u32::from_str_radix(pc.trim_start_matches("0x"), 16).ok()?, r.trim_start_matches(['v', 'u']).parse().ok()?, int));
            }
            Some((a, caps))
        })
        .collect()
}

/// The captures in effect: `SOTC_PS_DEBUG` at start, replaced by the control
/// command `psdebug` (the spec is part of the translation key, so the next
/// draw with that shader retranslates it).
pub static DEBUG_CAPTURES: Mutex<Option<CaptureSpecs>> = Mutex::new(None);

/// Debug (`SOTC_PS_DEBUG` / `psdebug`, syntax of `parse_debug_capture`):
/// export v[N..N+2] captured after the instruction at `pc` instead of the
/// shader's outputs (first capture to MRT0, second to MRT1 and beyond). The
/// shader is named by its address or by its key without captures (the hash
/// in its dump's .spv name, stable across runs).
fn debug_capture(addr: u64, base_key: u64) -> Vec<(u32, u32, bool)> {
    if !shader_debug() {
        return Vec::new();
    }
    let mut g = DEBUG_CAPTURES.lock();
    let specs = g.get_or_insert_with(|| std::env::var("SOTC_PS_DEBUG").map(|v| parse_debug_capture(&v)).unwrap_or_default());
    specs.iter().find(|(a, _)| *a == addr || *a == base_key).map(|(_, c)| c.clone()).unwrap_or_default()
}

/// Inverted compares (the `cmpinvert` control command):
/// `<shader addr>:<pc>[:<pc>...][;...]`, "-" clears.
pub static CMP_INVERT: parking_lot::Mutex<Vec<(u64, Vec<u32>)>> = parking_lot::Mutex::new(Vec::new());

pub fn parse_cmp_invert(v: &str) -> Vec<(u64, Vec<u32>)> {
    v.split(';')
        .filter_map(|e| {
            let mut it = e.trim().split(':');
            let a = u64::from_str_radix(it.next()?.trim_start_matches("0x"), 16).ok()?;
            Some((a, it.filter_map(|pc| u32::from_str_radix(pc.trim_start_matches("0x"), 16).ok()).collect()))
        })
        .collect()
}

fn debug_invert(addr: u64) -> Vec<u32> {
    if !shader_debug() {
        return Vec::new();
    }
    CMP_INVERT.lock().iter().find(|(a, _)| *a == addr).map(|(_, p)| p.clone()).unwrap_or_default()
}

/// Vertex shader debugging: the shaders that store their position export
/// (and `captures`) in the DebugOut buffer, checked in traced frames
/// (`render::check_vs_positions`); `instanced`: slots by instance and
/// vertex, and each traced draw's buffer written to `<run>\vsdebug\`.
/// From SOTC_VS_POS=<vs addr>[,..] and SOTC_VS_CAPTURE=<pc>:v<N>,.. at
/// start, or the `vsdebug` control command.
#[derive(Clone, Default)]
pub struct VsDebug {
    pub addrs: Vec<u64>,
    pub captures: Vec<(u32, u32, bool)>,
    pub instanced: bool,
}

pub static VS_DEBUG: Mutex<Option<VsDebug>> = Mutex::new(None);

/// `<pc>:v<N>,...` (up to 12 captures).
pub fn parse_vs_captures(v: &str) -> Vec<(u32, u32, bool)> {
    v.split(',')
        .filter_map(|e| {
            let (pc, r) = e.trim().split_once(':')?;
            Some((u32::from_str_radix(pc.trim_start_matches("0x"), 16).ok()?, r.trim_start_matches('v').parse().ok()?, false))
        })
        .take(12)
        .collect()
}

/// Whether any shader debugging is configured (`debug_vs_pos`,
/// `debug_invert`, `debug_capture`): 0 not looked at yet, 1 none, 2 some.
/// Their lookups (locks, a clone of `VsDebug`) ran for every stage a
/// preparation specializes (~0.4% of the graphics thread, run
/// 20261027-074731) with nothing configured.
static SHADER_DEBUG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn shader_debug() -> bool {
    match SHADER_DEBUG.load(std::sync::atomic::Ordering::Relaxed) {
        0 => {
            let some = ["SOTC_VS_POS", "SOTC_VS_CAPTURE", "SOTC_PS_DEBUG"].iter().any(|v| std::env::var_os(v).is_some()) || VS_DEBUG.lock().as_ref().is_some_and(|d| !d.addrs.is_empty()) || !CMP_INVERT.lock().is_empty() || DEBUG_CAPTURES.lock().as_ref().is_some_and(|c| !c.is_empty());
            SHADER_DEBUG.store(if some { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            some
        }
        v => v == 2,
    }
}

/// A control command configured shader debugging (`vsdebug`, `cmpinvert`,
/// `psdebug`): the lookups run from now on.
pub fn note_shader_debug() {
    SHADER_DEBUG.store(2, std::sync::atomic::Ordering::Relaxed);
}

pub fn vs_debug() -> VsDebug {
    VS_DEBUG
        .lock()
        .get_or_insert_with(|| VsDebug {
            addrs: std::env::var("SOTC_VS_POS").map(|v| v.split(',').filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default(),
            captures: std::env::var("SOTC_VS_CAPTURE").map(|v| parse_vs_captures(&v)).unwrap_or_default(),
            instanced: false,
        })
        .clone()
}

/// Registers of the debugged vertex shaders captured after those
/// instructions (`VsDebug::captures`).
pub fn debug_vs_capture() -> Vec<(u32, u32, bool)> {
    vs_debug().captures
}

/// Whether the vertex shader at `addr` is debugged (`VsDebug::addrs`).
pub fn debug_vs_pos(addr: u64) -> bool {
    shader_debug() && vs_debug().addrs.contains(&addr)
}

/// Translations by how their control flow was emitted (`ControlFlow`:
/// straight-line, structured, dispatcher).
pub static CONTROL_FLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// SOTC_PERF: the first-use work of shader preparation (`prepare_tess`):
/// analyses (a program at an address it was not analyzed at) and their time,
/// translations (a specialization not translated this session) and their
/// time, by kind (utility kernels -- engine copies/fills, mostly performed
/// without running them --, other compute, graphics stages), the shader
/// dump's time, and the time spent waiting for the translation cache's lock
/// (held while a translation is made).
pub static PREP_STATS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];
pub const PREP_ANALYSES: usize = 0;
pub const PREP_TRANSLATIONS: usize = 2;
pub const PREP_UTILITY: usize = 4;
pub const PREP_COMPUTE: usize = 5;
pub const PREP_GRAPHICS: usize = 6;
pub const PREP_DUMP: usize = 7;
pub const PREP_LOCK_WAIT: usize = 8;

fn perf_t0() -> Option<std::time::Instant> {
    super::render::perf_on().then(std::time::Instant::now)
}

/// Counts one `PREP_STATS` event `i` and adds its time at `i + 1`.
fn prep_stat(i: usize, t0: Option<std::time::Instant>) {
    if let Some(t) = t0 {
        PREP_STATS[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        PREP_STATS[i + 1].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// `shader_dump::dump`, timed (`PREP_STATS`).
fn dump_timed(stage: &str, addr: u64, user: &[u32]) {
    let t = perf_t0();
    super::shader_dump::dump(stage, addr, user);
    if let Some(t) = t {
        PREP_STATS[PREP_DUMP].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// SOTC_SALT_ADDRS=<hex,...> (debug): the salt only for shaders at those
/// addresses (the rest stays cached: their cold compiles measured alone).
/// SOTC_SALT_MIN_INSTS=<n> (debug): the salt only for programs of at least
/// n instructions (the large ones whose compiles stall: their cold compile
/// times measured without salting everything).
fn salt_applies(addr: u64, insts: usize) -> bool {
    static A: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let a = A.get_or_init(|| std::env::var("SOTC_SALT_ADDRS").map(|v| v.split(',').filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default());
    let min = *MIN.get_or_init(|| std::env::var("SOTC_SALT_MIN_INSTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    (a.is_empty() || a.contains(&addr)) && insts >= min
}

/// SOTC_SPIRV_SALT=<n> or `tune salt <n>` (debug): see `Spec::salt`.
/// Whether this session's shaders are salted from its start (`Spec::salt`):
/// nothing recorded fits them.
pub fn salted_at_start() -> bool {
    crate::tune::get(crate::tune::SALT) != 0
}

fn spirv_salt() -> u32 {
    let s = crate::tune::get(crate::tune::SALT) as u32;
    if s != 0 {
        super::render::SALTED.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    s
}

pub fn prepare(sr: &StageRegs) -> Result<Prepared, String> {
    prepare_tess(sr, TessSpec::default())
}

/// The code hash `prepare` would give the stage's program now (VS, PS, CS;
/// `Prepared::code_hash`).
pub fn code_hash_now(sr: &StageRegs) -> Option<u64> {
    let r = sr.regs;
    let (pgm_lo, user_base) = match sr.stage {
        Stage::Vertex => (VS_PGM_LO, 0x2C4C),
        Stage::Fragment => (PS_PGM_LO, 0x2C0C),
        Stage::Compute => (CS_PGM_LO, 0x2E40),
    };
    let addr = ((r.sh(pgm_lo) as u64) | ((r.sh(pgm_lo + 1) as u64) << 32)) << 8;
    let (_, main_hash, fetch_sgpr) = program(addr).ok()?;
    match fetch_sgpr {
        Some(s) if sr.stage == Stage::Vertex => {
            let ub = (user_base - 0x2C00) as usize + s as usize;
            let faddr = (*r.sh.get(ub)? as u64) | ((*r.sh.get(ub + 1)? as u64) << 32);
            let (_, fh, _) = program(faddr).ok()?;
            Some(main_hash ^ fh.rotate_left(17))
        }
        _ => Some(main_hash),
    }
}

/// `prepare` for a stage of a tessellated draw: `tess.role` LS or HS (with
/// `Stage::Compute`) takes that stage's program and user data, DS (with
/// `Stage::Vertex`) the VS stage's (see `TessRole`).
pub fn prepare_tess(sr: &StageRegs, mut tess: TessSpec) -> Result<Prepared, String> {
    let r = sr.regs;
    let (pgm_lo, user_base, rsrc1, rsrc2) = match (sr.stage, tess.role) {
        (Stage::Compute, TessRole::Ls) => (LS_PGM_LO, 0x2D4C, r.sh(0x2D4A), r.sh(0x2D4B)),
        (Stage::Compute, TessRole::Hs) => (HS_PGM_LO, 0x2D0C, r.sh(0x2D0A), r.sh(0x2D0B)),
        (Stage::Vertex, _) => (VS_PGM_LO, 0x2C4C, r.sh(0x2C4A), r.sh(0x2C4B)),
        (Stage::Fragment, _) => (PS_PGM_LO, 0x2C0C, r.sh(0x2C0A), r.sh(0x2C0B)),
        (Stage::Compute, _) => (CS_PGM_LO, 0x2E40, r.sh(0x2E12), r.sh(0x2E13)),
    };
    tess.rsrc2 = rsrc2;
    let addr = ((r.sh(pgm_lo) as u64) | ((r.sh(pgm_lo + 1) as u64) << 32)) << 8;
    let ub = (user_base - 0x2C00) as usize;
    let user: [u32; 16] = r.sh[ub..ub + 16].try_into().unwrap();
    let user_sgprs = ((rsrc2 >> 1) & 0x1F) as u16;
    let (main, main_hash, fetch_sgpr) = program(addr)?;
    // The fetch subroutine (VS) is inlined.
    let fetch = match fetch_sgpr {
        Some(s) if sr.stage == Stage::Vertex || tess.role == TessRole::Ls => {
            let s = s as usize;
            let faddr = (*user.get(s).ok_or("fetch pointer outside user data")? as u64) | ((*user.get(s + 1).ok_or("fetch pointer outside user data")? as u64) << 32);
            let (f, fh, _) = program(faddr)?;
            Some((f, fh, faddr))
        }
        _ => None,
    };
    let code_hash = match &fetch {
        Some((_, fh, _)) => main_hash ^ fh.rotate_left(17),
        None => main_hash,
    };
    let stage_name = match (sr.stage, tess.role) {
        (_, TessRole::Ls) => "ls",
        (_, TessRole::Hs) => "hs",
        (_, TessRole::Ds) => "ds",
        (Stage::Vertex, _) => "vs",
        (Stage::Fragment, _) => "ps",
        (Stage::Compute, _) => "cs",
    };
    let gpu_loads = gpu_loads_for(code_hash);
    // (The data-only-loads variant has its own plan: a key of its own.)
    let akey = (code_hash ^ if gpu_loads { 0x9e37_79b9_7f4a_7c15 } else { 0 }, addr, user_sgprs);
    let cached = ANALYZED.lock().as_ref().and_then(|m| m.get(&akey).cloned());
    let analyzed = match cached {
        Some(a) => a,
        None => {
            // (Diagnostics, once per shader: the RSRC1 FLOAT_MODE [19:12],
            // DX10_CLAMP [21] and IEEE_MODE [23] combinations in use.)
            static SEEN: Mutex<Option<std::collections::HashSet<(u8, u32)>>> = Mutex::new(None);
            let mode = (rsrc1 >> 12) & 0xAFF;
            if SEEN.lock().get_or_insert_with(Default::default).insert((sr.stage as u8, mode)) {
                crate::info!("shader float mode: {:?} FLOAT_MODE {:#04x} DX10_CLAMP {} IEEE_MODE {} (first at {addr:#x})", sr.stage, mode & 0xFF, (rsrc1 >> 21) & 1, (rsrc1 >> 23) & 1);
            }
            // (Each address into the run's shader dump: a translation cached
            // for the same code at another address would not write it.)
            dump_timed(stage_name, addr, &user);
            let ta = perf_t0();
            let code = match &fetch {
                Some((f, _, _)) => Arc::new(translate::inline_fetch(&main, f)),
                None => main.clone(),
            };
            // (An earlier session's plan if this build has one: `acache`.)
            let pkey = (akey.0, user_sgprs);
            let plan = match super::acache::plan(pkey) {
                // (`tune ana_cache 2`: analyzed anyway and compared.)
                Some(p) if crate::tune::get(crate::tune::ANA_CACHE) == 2 => {
                    let fresh = analysis::analyze_ex(&code, user_sgprs, addr, gpu_loads);
                    super::acache::check(pkey, addr, &p, &fresh);
                    fresh
                }
                Some(p) => (*p).clone(),
                None => {
                    let p = analysis::analyze_ex(&code, user_sgprs, addr, gpu_loads);
                    super::acache::note(pkey, &p);
                    p
                }
            };
            let mut res_pcs = vec![Vec::new(); plan.resources.len()];
            for (&pc, &(r, s)) in &plan.inst_res {
                if let Some(v) = res_pcs.get_mut(r) {
                    v.push(pc);
                }
                if let Some(v) = s.and_then(|s| res_pcs.get_mut(s)) {
                    v.push(pc);
                }
            }
            for v in &mut res_pcs {
                v.sort_unstable();
            }
            let load_only: Vec<bool> = {
                // (FxHash: a SipHash map of every instruction was ~4% of the
                // loads' heaviest submissions in a build's first session.)
                let at: FastMap<u32, &gcn::Inst> = code.iter().map(|i| (i.pc, i)).collect();
                plan.resources
                    .iter()
                    .zip(&res_pcs)
                    .map(|(r, pcs)| r.kind == ResKind::Image && !pcs.is_empty() && pcs.iter().all(|pc| at.get(pc).is_some_and(|i| i.enc == gcn::Enc::Mimg && matches!(i.op, 0 | 1))))
                    .collect()
            };
            let written_buffers: Vec<usize> = plan.resources.iter().enumerate().filter(|(_, r)| r.kind == ResKind::Buffer && r.written).map(|(i, _)| i).collect();
            let read_buffers: Vec<usize> = plan.resources.iter().enumerate().filter(|(_, r)| r.kind == ResKind::Buffer && r.read).map(|(i, _)| i).collect();
            let scatter = if sr.stage == Stage::Compute { match_scatter(&code, &plan) } else { None };
            let utility = if sr.stage == Stage::Compute { match_utility(&code, &plan) } else { None };
            let extra_pos = code.iter().any(|i| i.enc == gcn::Enc::Exp && (13..=15).contains(&i.exp_target()));
            // Descriptors whose dwords are consecutive dwords behind one
            // pointer (the usual table entry) are read as a block.
            let res_block = plan
                .resources
                .iter()
                .map(|r| match r.dwords.first() {
                    Some(Prov::Mem(p0, o0)) => r.dwords.len() <= 8 && r.dwords.iter().enumerate().all(|(k, d)| matches!(d, Prov::Mem(p, o) if p == p0 && *o == o0 + 4 * k as u32)),
                    _ => false,
                })
                .collect();
            // (The fetch subroutine's pointer selects code.)
            let user_refs = plan.user_refs() | fetch_sgpr.map_or(0, |s| 3u32 << s.min(30));
            let a = Arc::new(Analyzed { code, plan, info: Arc::new(StageInfo { written_buffers, read_buffers, res_pcs, load_only }), scatter, utility, extra_pos, res_block, user_refs });
            ANALYZED.lock().get_or_insert_with(FastMap::default).insert(akey, a.clone());
            prep_stat(PREP_ANALYSES, ta);
            a
        }
    };
    let code = &analyzed.code;
    let plan = &analyzed.plan;
    READS.with(|r| r.borrow_mut().clear());
    if !plan.errors.is_empty() {
        super::shader_dump::dump(stage_name, addr, &user);
        return Err(format!("{:?} shader {addr:#x}: {}", sr.stage, plan.errors.join("; ")));
    }
    if !plan.inst_dyn.is_empty() && crate::tune::get(crate::tune::DYN_LOADS) == 0 {
        return Err(format!("{:?} shader {addr:#x}: scalar loads through run-time addresses disabled (tune dyn_loads)", sr.stage));
    }
    // Resolve descriptors.
    let mut memo = PtrMemo::new();
    let (mut resources, mut specs, mut strides, mut ps_inputs, mut sgpr_data, mut mem_reads) =
        (pool_take(|p| &mut p.res), pool_take(|p| &mut p.specs), pool_take(|p| &mut p.u32s), pool_take(|p| &mut p.inputs), pool_take(|p| &mut p.u32s), pool_take(|p| &mut p.u64s));
    resources.reserve(plan.resources.len());
    specs.reserve(plan.resources.len());
    strides.reserve(plan.resources.len());
    for (i, res) in plan.resources.iter().enumerate() {
        let mut w = [0u32; 8];
        let block = analyzed.res_block[i]
            && match &res.dwords[0] {
                Prov::Mem(ptr, off) => eval_ptr_m(ptr, &user, &mut memo).is_some_and(|b| guest_read_words(b + *off as u64, &mut w[..res.dwords.len()])),
                _ => false,
            };
        for (k, p) in res.dwords.iter().enumerate().filter(|_| !block) {
            w[k] = match eval(p, &user, &mut memo) {
                Some(v) => v,
                // Sampled images and samplers the shader loads at run time
                // from memory the CPU cannot resolve (e.g. per-light textures
                // in the tiled lighting pass's light loop): stand-ins, so the
                // rest of the shader runs.
                None if matches!(res.kind, ResKind::Image | ResKind::Sampler) && !res.written => {
                    static LOGGED: Mutex<Option<std::collections::HashSet<(u64, usize)>>> = Mutex::new(None);
                    if LOGGED.lock().get_or_insert_with(Default::default).insert((addr, i)) {
                        crate::info!("{:?} shader {addr:#x}: {:?} resource {i} loaded at run time: bound to a stand-in ({p:?})", sr.stage, res.kind);
                    }
                    w = if res.kind == ResKind::Image { placeholder_tsharp() } else { [0; 8] };
                    break;
                }
                None => {
                    super::shader_dump::dump(stage_name, addr, &user);
                    static LOGGED: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
                    if LOGGED.lock().get_or_insert_with(Default::default).insert(addr) {
                        crate::info!("{:?} shader {addr:#x}: resource {i} dword {k} ({p:?}) unresolvable with user data {:x?}", sr.stage, &user[..(user_sgprs as usize).min(16)]);
                    }
                    return Err(format!("{:?} shader {addr:#x}: resource {i} dword {k} unresolvable ({p:?})", sr.stage));
                }
            };
        }
        match res.kind {
            ResKind::Buffer => {
                let v = Vsharp::decode(&w);
                specs.push(ResSpec::Buffer { dfmt: v.dfmt, nfmt: v.nfmt, dst_sel: v.dst_sel });
                strides.push(v.stride);
                resources.push(ResolvedRes::Buffer(v));
            }
            ResKind::Image => {
                super::lod_stats::note_tsharp(&w);
                let t = Tsharp::decode(&w);
                specs.push(ResSpec::Image { dim: image_dim(&t), class: desc::num_class(t.nfmt) });
                strides.push(0);
                resources.push(ResolvedRes::Image(t));
            }
            ResKind::Sampler => {
                specs.push(ResSpec::Sampler);
                strides.push(0);
                resources.push(ResolvedRes::Sampler(Ssharp([w[0], w[1], w[2], w[3]])));
            }
        }
    }
    // Stage specialization.
    let mut spec = Spec {
        stage: sr.stage,
        user_sgprs,
        vs_vgpr_comp_cnt: (rsrc1 >> 24) & 3,
        vs_step_rates: if sr.stage == Stage::Vertex { [r.ctx(0xA2A8).max(1), r.ctx(0xA2A9).max(1)] } else { [1, 1] },
        vs_out_cntl: 0,
        // RSRC1 FLOAT_MODE [17:16]: FP32 denormal mode (0 = flush input and
        // output; 1 and 2 flush one side: also flushed here).
        denorm_flush32: (rsrc1 >> 16) & 3 != 3 && super::vk::ctx().denorm_flush32 && crate::tune::get(crate::tune::FTZ) != 0,
        // SOTC_VS_POS=<vs addr>: that vertex shader also stores its position
        // exports (traced frames analyse them, see `render::check_vs_positions`).
        debug_pos_store: sr.stage == Stage::Vertex && tess.role == TessRole::None && debug_vs_pos(addr),
        loop_mark: if crate::tune::get(crate::tune::LOOP_MARK) != 0 { code_hash as u32 | 1 } else { 0 },
        debug_vs_instanced: sr.stage == Stage::Vertex && tess.role == TessRole::None && debug_vs_pos(addr) && vs_debug().instanced,
        tess,
        ps_input_addr: 0,
        ps_inputs: std::mem::take(&mut ps_inputs),
        barycentric: sr.stage == Stage::Fragment && super::vk::ctx().barycentric && crate::tune::get(crate::tune::BARYCENTRIC) != 0,
        pos_w_clip: sr.stage == Stage::Fragment && crate::tune::get(crate::tune::POS_W_CLIP) != 0,
        wave_mode: if sr.stage == Stage::Compute { crate::tune::get(crate::tune::WAVE_MODE).clamp(0, 2) as u8 } else { 0 },
        wave_ballot: false,
        subgroup_size: super::vk::ctx().subgroup_size,
        max_reconverge: super::vk::ctx().max_reconverge && crate::tune::get(crate::tune::RECONVERGE) != 0,
        early_tests: false,
        mrt: [MrtSpec::default(); 8],
        cs_local_size: [1, 1, 1],
        cs_rsrc2: 0,
        resources: specs,
        buffer_strides: strides,
        binding_base: if sr.stage == Stage::Fragment { PS_BINDING_BASE } else { 0 },
        debug_invert: debug_invert(addr),
        // (Set below, once the rest of the key is known.)
        debug_capture: Vec::new(),
        wave_mbcnt: crate::tune::get(crate::tune::WAVE_MBCNT) != 0,
        structured: crate::tune::get(crate::tune::STRUCTURED) != 0,
        lds_lockstep: crate::tune::get(crate::tune::LDS_LOCKSTEP) != 0,
        salt: if salt_applies(addr, analyzed.code.len()) { spirv_salt() } else { 0 },
        wave_loops: crate::tune::get(crate::tune::WAVE_LOOPS) != 0,
        reg_cache: crate::tune::get(crate::tune::REG_CACHE) != 0,
        gpu_data_loads: gpu_loads,
        uniform_lanes: crate::tune::get(crate::tune::UNIFORM_LANES) != 0,
        sgpr_stride: if sr.stage == Stage::Vertex && tess.role == TessRole::None && super::render::multi_draw_on() {
            // (As the ring allocates them, one after the other.)
            let unit = (super::vk::ctx().limits.min_storage_buffer_offset_alignment.max(16) / 4) as u32;
            gcn::translate::sgpr_data_dwords(&plan).next_multiple_of(unit)
        } else {
            0
        },
        page_marks: crate::tune::get(crate::tune::PAGE_MARKS).clamp(0, 3) as u8,
        uv_remap: None,
        store_changed: matches!(analyzed.utility, Some(Utility::Pattern { .. })) && crate::tune::get(crate::tune::STORE_CHANGED) != 0,
        lod_bias: 0,
    };
    match sr.stage {
        Stage::Fragment => {
            // (Only programs with implicit-LOD texture reads that are no
            // depth compares -- image_sample, _cl, _b, _b_cl and their _o
            // forms -- take upscaling's bias: the others keep their keys.)
            let implicit = code.iter().any(|i| {
                matches!(i.enc, gcn::Enc::Mimg) && (32..64).contains(&i.op) && {
                    let b = (i.op - 32) & 15;
                    b < 8 && matches!(b & 7, 0 | 1 | 5 | 6)
                }
            });
            if implicit {
                spec.lod_bias = super::upscale::lod_bias_bits();
            }
            spec.ps_input_addr = r.ctx(0xA1B4);
            let num_interp = r.ctx(0xA1B6) & 0x3F;
            spec.ps_inputs.reserve_exact(num_interp.min(32) as usize);
            for n in 0..num_interp.min(32) {
                let c = r.ctx(0xA191 + n);
                let off = c & 0x3F;
                // OFFSET bit 5: a DEFAULT_VAL constant -- unless FLAT_SHADE
                // is set too, which passes the parameter's raw per-vertex
                // values (`PsInput::passthrough`).
                let flat = (c >> 10) & 1 != 0;
                let bit5 = off & 0x20 != 0;
                spec.ps_inputs.push(PsInput {
                    param: (off & 0x1F) as u8,
                    flat,
                    default: if bit5 && !flat { Some(((c >> 8) & 3) as u8) } else { None },
                    passthrough: bit5 && flat,
                });
            }
            // DB_SHADER_CONTROL: Z_ORDER [5:4] early Z (1: EARLY_Z_THEN_LATE_Z,
            // 3: EARLY_Z_THEN_RE_Z) or DEPTH_BEFORE_SHADER [12], without
            // Z_EXPORT_ENABLE [0] and KILL_ENABLE [6].
            let dsc = r.ctx(0xA203);
            let z_order = (dsc >> 4) & 3;
            spec.early_tests = crate::tune::get(crate::tune::EARLY_Z) != 0 && (z_order == 1 || z_order == 3 || dsc & (1 << 12) != 0) && dsc & 1 == 0 && dsc & (1 << 6) == 0;
            let col = r.ctx(0xA1C5);
            for m in 0..8 {
                let info = r.ctx(0xA31C + m * 0xF);
                let nt = (info >> 8) & 7;
                spec.mrt[m as usize] = MrtSpec { export_format: ((col >> (m * 4)) & 0xF) as u8, class: match nt { 4 => 2, 5 => 1, _ => 0 } };
            }
            // The title's HUD composite (R::HudResolve: its program's marker
            // `s_mov_b32 m0, 0x1adda495`, the HUD's image_sample at 0x54, the
            // frame's at 0x64): the HUD kept 16:9 on a frame of another
            // shape (`title_patches::hud_scale`).
            let marker = code.get(1).is_some_and(|i| i.w0 == 0xBEFC_03FF && i.lit == Some(0x1ADD_A495));
            if marker && code.iter().any(|i| i.pc == 0x54 && matches!(i.enc, gcn::Enc::Mimg)) {
                let (ku, kv) = crate::title_patches::hud_scale();
                if (ku, kv) != (1.0, 1.0) {
                    spec.uv_remap = Some((0x54, [ku.to_bits(), kv.to_bits()]));
                }
            }
        }
        Stage::Compute => match tess.role {
            // LS: one invocation per control point; HS: a workgroup per
            // threadgroup (see `TessRole`).
            TessRole::Ls => spec.cs_local_size = [64, 1, 1],
            TessRole::Hs => spec.cs_local_size = [(tess.patches * tess.out_cp).max(1), 1, 1],
            _ => {
                spec.cs_local_size = [r.sh(0x2E07) & 0xFFFF, r.sh(0x2E08) & 0xFFFF, r.sh(0x2E09) & 0xFFFF];
                spec.cs_rsrc2 = rsrc2;
                // Workgroups of one wave: compare masks read as data are real
                // ballots (subgroup ballots within one subgroup of the host
                // GPU -- 32 lanes on NVIDIA --, workgroup ballots beyond).
                let n: u32 = spec.cs_local_size.iter().map(|&d| d.max(1)).product();
                spec.wave_ballot = n <= 64 && crate::tune::get(crate::tune::WAVE_BALLOT) != 0;
            }
        },
        Stage::Vertex => {
            if analyzed.extra_pos && crate::tune::get(crate::tune::CLIP_DIST) != 0 {
                // PA_CL_VS_OUT_CNTL: CLIP/CULL_DIST_ENA_0..7 and the MISC /
                // CCDIST0 / CCDIST1 vector enables (distances the device
                // cannot honour are dropped).
                let (clip, cull) = super::vk::ctx().clip_cull;
                let mut m = 0x00E0_0000;
                if clip {
                    m |= 0xFF;
                }
                if cull {
                    m |= 0xFF00;
                }
                spec.vs_out_cntl = r.ctx(0xA207) & m;
            }
        }
    }
    let hash_spec = spec_key;
    // The key without debug captures names the translation in shader dumps
    // (`<stage>_<addr>_<key>.spv`): the same in every run, while the address
    // may differ, so captures can name a shader by it.
    let base_key = hash_spec(&spec);
    spec.debug_capture = if sr.stage == Stage::Vertex && debug_vs_pos(addr) { debug_vs_capture() } else { debug_capture(addr, base_key) };
    let key_hash = if spec.debug_capture.is_empty() && spec.loop_mark == 0 { base_key } else { hash_spec(&spec) };
    // (Its inputs, for the pipeline manifest.)
    let note_inputs = |spec: &Spec| {
        if super::manifest::on() && !super::manifest::stage_known(code_hash, key_hash) {
            if let Some(main_words) = program_words(addr) {
                let fetch_words = match &fetch {
                    Some((_, _, fa)) => program_words(*fa),
                    None => Some(Vec::new()),
                };
                if let Some(fw) = fetch_words {
                    super::manifest::note_stage(code_hash, key_hash, addr, user_sgprs, main_words, fw, spec);
                }
            }
        }
    };
    let translated = {
        match cached_or_claim(code_hash, key_hash) {
            // (From the manifest's replay or the translation cache: not
            // noted when it was made, in an earlier session perhaps.)
            Ok(t) => {
                note_inputs(&spec);
                t
            }
            // (Translated without the cache's lock: `cached_or_claim`.)
            Err(claim) => {
                dump_timed(stage_name, addr, &user);
                let tt = perf_t0();
                let mut out = translate::translate(code, plan, &spec).map_err(|e| format!("{:?} shader {addr:#x}: {e}", sr.stage))?;
                prep_stat(PREP_TRANSLATIONS, tt);
                if tt.is_some() {
                    let kind = if analyzed.utility.is_some() { PREP_UTILITY } else if sr.stage == Stage::Compute { PREP_COMPUTE } else { PREP_GRAPHICS };
                    PREP_STATS[kind].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                note_inputs(&spec);
                if !spec.debug_capture.is_empty() {
                    crate::info!("{:?} shader {addr:#x} (key {base_key:016x}): translated with debug captures {:x?}", sr.stage, spec.debug_capture);
                }
                // Pixel shaders with the clip-space w as an input (POS_W_FLOAT).
                if sr.stage == Stage::Fragment && spec.ps_input_addr & 0x800 != 0 {
                    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                        crate::info!("Fragment shader {addr:#x} (key {base_key:016x}): input POS_W_FLOAT (ps input addr {:#x})", spec.ps_input_addr);
                    }
                }
                for w in &out.warnings {
                    crate::warn!("{:?} shader {addr:#x}: {w}", sr.stage);
                }
                CONTROL_FLOW[out.control_flow as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if super::shader_dump::programs_on() {
                    let bytes: Vec<u8> = out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                    super::shader_dump::write_file(format!("{stage_name}_{addr:x}_{key_hash:016x}.spv"), bytes);
                    // Pixel shaders: how each attribute is delivered
                    // (SPI_PS_INPUT_CNTL: VS parameter, FLAT_SHADE, default).
                    if sr.stage == Stage::Fragment {
                        let text = format!("SPI_PS_INPUT_ADDR {:#x}\n{:#?}\n", spec.ps_input_addr, spec.ps_inputs);
                        super::shader_dump::write_file(format!("{stage_name}_{addr:x}_{key_hash:016x}.inputs.txt"), text.into_bytes());
                    }
                }
                // (`SOTC_COMPILE_PROBE`: also without page marks, for the
                // pipeline compile-time comparison - never used.)
                let probe = if compile_probe_regcache() {
                    translate::REG_CACHE.with(|s| s.set(false));
                    let p = translate::translate(code, plan, &spec);
                    translate::REG_CACHE.with(|s| s.set(true));
                    [p.ok().map(Arc::new), None]
                } else if compile_probe() && out.bindings.iter().any(|b| b.kind == translate::BindingKind::DirtyBits) {
                    let variant = |mode: u8| {
                        translate::PROBE_MARKS.with(|s| s.set(mode));
                        let p = translate::translate(code, plan, &spec);
                        translate::PROBE_MARKS.with(|s| s.set(0));
                        p.ok().map(Arc::new)
                    };
                    if compile_probe_map() { [variant(3), variant(1)] } else { [variant(1), variant(2)] }
                } else {
                    [None, None]
                };
                let spirv = Spirv::Plain(Arc::new(std::mem::take(&mut out.spirv)));
                let t = Translated { out: Arc::new(out), spirv, key_hash, probe, page_marks: spec.page_marks };
                CACHE.lock().get_or_insert_with(FastMap::default).insert((code_hash, key_hash), t.clone());
                drop(claim);
                if t.out.bindings.iter().any(|b| b.kind == translate::BindingKind::LoopMark) {
                    crate::info!("loop mark {:#x}: {:?} shader {addr:#x}", spec.loop_mark, sr.stage);
                }
                // (For later sessions; not with debug captures.)
                if spec.debug_capture.is_empty() && !spec.debug_pos_store && spec.loop_mark == 0 {
                    super::tcache::note(code_hash, key_hash, spec.page_marks, &t.out, &t.spirv);
                }
                t
            }
        }
    };
    let spec_stride = spec.sgpr_stride;
    // Scalar-load data (resolved now, per draw).
    sgpr_data.reserve(translate::SGPR_DATA_USER as usize + plan.loads.iter().map(|l| l.dwords as usize).sum::<usize>() + resources.len());
    sgpr_data.extend_from_slice(&user);
    sgpr_data.resize(translate::SGPR_DATA_USER as usize, 0);
    for l in &plan.loads {
        let base = eval_ptr_m(&l.ptr, &user, &mut memo);
        guest_read_into(base.map(|b| b + l.offset as u64), l.dwords, &mut sgpr_data);
    }
    // Per-resource binding biases (see translate::bias_offset): read-only
    // buffers are bound at their 16-byte-aligned address.
    for (i, res) in resources.iter().enumerate() {
        let written = plan.resources[i].written;
        sgpr_data.push(match res {
            ResolvedRes::Buffer(v) if !written => (v.base & 15) as u32,
            _ => 0,
        });
    }
    // Values the shader needs (see translate::values_offset).
    for v in &plan.values {
        sgpr_data.push(eval(v, &user, &mut memo).unwrap_or(0));
    }
    let info = analyzed.info.clone();
    let scatter = analyzed.scatter;
    let utility = analyzed.utility;
    // (A pooled vector takes the reads' place in READS.)
    READS.with(|r| std::mem::swap(&mut *r.borrow_mut(), &mut mem_reads));
    pool_give(|p| &mut p.specs, std::mem::take(&mut spec.resources));
    pool_give(|p| &mut p.u32s, std::mem::take(&mut spec.buffer_strides));
    pool_give(|p| &mut p.inputs, std::mem::take(&mut spec.ps_inputs));
    let mut ring_bytes = (0u64, 0u64);
    for b in &translated.out.bindings {
        if let translate::BindingKind::Buffer(i) = b.kind {
            if let Some(ResolvedRes::Buffer(v)) = resources.get(i) {
                if super::render::tess_ring_offset(v.base).is_some() {
                    continue;
                }
                let (h, d) = super::render::binding_ring_bytes(v.base, v.size(), info.written_buffers.contains(&i), scatter.is_some_and(|(_, d)| d == i));
                ring_bytes.0 += h;
                ring_bytes.1 += d;
            }
        }
    }
    let taa = sr.stage == Stage::Compute && code.get(1).is_some_and(|i| i.w0 == 0xBEFC_03FF && i.lit == Some(0xA402_DDAC));
    // (The HUD composites: the picture's sample, and the scaling one's size
    // constants -- their scalar load's dwords in `sgpr_data`.)
    let marker = (sr.stage == Stage::Fragment).then(|| code.get(1).filter(|i| i.w0 == 0xBEFC_03FF).and_then(|i| i.lit)).flatten();
    let image_at = |pc: u32| plan.inst_res.get(&pc).map(|r| r.0).filter(|&r| matches!(resources.get(r), Some(ResolvedRes::Image(_))));
    let (hud, hud_sizes) = match marker {
        Some(0x1ADD_A495) => (image_at(0x64), None),
        Some(0x9E67_67FC) => {
            let sizes = plan.inst_load.get(&0x24).copied().filter(|&k| plan.loads.get(k).is_some_and(|l| l.dwords == 4)).map(|k| translate::SGPR_DATA_USER as usize + plan.loads[..k].iter().map(|l| l.dwords as usize).sum::<usize>());
            (image_at(0x1b4), sizes)
        }
        _ => (None, None),
    };
    if marker.is_some_and(|m| m == 0x1ADD_A495 || m == 0x9E67_67FC) {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            crate::info!("ps {addr:#x}: the HUD composite ({:#x}); its picture's resource {hud:?}, size constants at {hud_sizes:?}", marker.unwrap_or(0));
        }
    }
    let sgpr_stride = spec_stride;
    Ok(Prepared { stage: sr.stage, addr, translated, resources, sgpr_data, info, mem_reads, code_hash, scatter, sparse_writes: None, utility, tess: tess.role, ring_bytes, user_refs: analyzed.user_refs, taa, hud, hud_sizes, sgpr_stride })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Preparation reads are recorded as [lo, hi) pairs: a read overlapping
    /// the previous one or within 64 bytes of it widens it, others start a
    /// new pair.
    #[test]
    fn reads_merge_into_ranges() {
        READS.with(|r| r.borrow_mut().clear());
        note_read(0x1000, 0x1020);
        note_read(0x1020, 0x1040);
        note_read(0x1080, 0x1090);
        note_read(0x2000, 0x2004);
        note_read(0x1ff0, 0x1ff8);
        let got = READS.with(|r| r.borrow().clone());
        assert_eq!(got, vec![0x1000, 0x1090, 0x1ff0, 0x2004]);
        READS.with(|r| r.borrow_mut().clear());
    }
}
