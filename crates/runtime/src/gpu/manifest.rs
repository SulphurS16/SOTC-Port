//! The pipeline manifest (`tune pipe_manifest`): what a session translates and
//! compiles, for later sessions to compile again before the game needs it.
//!
//! Each new pipeline's stages - their translation inputs: the program's code
//! and its fetch subroutine's, where it was, the user SGPR count, the
//! specialization - and its render state are appended to
//! `pipeline-manifest.bin` beside the pipeline cache. At the start of a
//! session the recorded pipelines are translated and compiled again on the
//! compile workers, behind the session's own compiles
//! (`pcompile::spawn_low`), and kept (`tune pipe_ready`): when the game first
//! needs one, every renderer finds it made (`ready_gfx`, `ready_cs`). From
//! the pipeline cache a pipeline takes milliseconds, but the recorder waits
//! for it and the GPU runs dry behind it: hundreds came at first use in each
//! area, the most frequent cause of frames over 70 ms in play (run
//! 20261106-215036). After an update that changes the translator - which
//! makes every pipeline new - the places the player has been then do not
//! stall on first sight again. (Nothing is gained on a first run.) The
//! replayed translations stay in the translation cache, so the prepare
//! thread does not make them again. With `pipe_ready` 0 the replay runs once
//! per build of sotc (and translation settings) - another build may
//! translate differently - or when the pipeline cache starts empty, a replay
//! cut short by the session's end again, and drops the pipelines.

use super::render::FastMap;
use gcn::translate::Spec;
use gcn::translate::spec_io::{Reader, SPEC_IO_VERSION, Writer};
use parking_lot::Mutex;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use super::render::ReadyPipe;

const MAGIC: &[u8; 8] = b"SOTCPMN1";
/// Record kinds: a translation's inputs, a graphics pipeline (its stages'
/// translations and render state), a compute pipeline.
const STAGE: u8 = 1;
const GFX: u8 = 2;
const CS: u8 = 3;
/// The largest program kept (dwords).
const MAX_CODE: usize = 1 << 16;

/// The inputs of one translation (`shaders::prepare`).
pub struct StageRec {
    pub code_hash: u64,
    pub key_hash: u64,
    pub addr: u64,
    pub user_sgprs: u16,
    pub main: Vec<u32>,
    pub fetch: Vec<u32>,
    pub spec: Spec,
}

impl StageRec {
    fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(64 + 4 * (self.main.len() + self.fetch.len()));
        let mut w = Writer(&mut b);
        w.u64(self.code_hash);
        w.u64(self.key_hash);
        w.u64(self.addr);
        w.u16(self.user_sgprs);
        w.words(&self.main);
        w.words(&self.fetch);
        self.spec.encode(&mut b);
        b
    }

    fn decode(b: &[u8]) -> Option<StageRec> {
        let mut r = Reader(b);
        let (code_hash, key_hash, addr, user_sgprs) = (r.u64()?, r.u64()?, r.u64()?, r.u16()?);
        let main = r.words(MAX_CODE)?;
        let fetch = r.words(MAX_CODE)?;
        let spec = Spec::decode(&mut r)?;
        r.0.is_empty().then_some(StageRec { code_hash, key_hash, addr, user_sgprs, main, fetch, spec })
    }
}

struct State {
    path: std::path::PathBuf,
    /// Translations and pipelines in the file or appended this session.
    stages_known: HashSet<(u64, u64)>,
    pipes_known: HashSet<Vec<u8>>,
    /// This session's translations not in the file (until a pipeline uses
    /// them).
    stages: FastMap<(u64, u64), Vec<u8>>,
    /// Records to append.
    pending: Vec<u8>,
    /// The file is missing or of another layout: written anew.
    fresh: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static ON: AtomicBool = AtomicBool::new(false);
/// Replay: pipelines queued, done, compiled, skipped (not replayable), failed;
/// the workers' time on them, and when it started.
static REPLAY: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];
static REPLAY_NS: AtomicU64 = AtomicU64::new(0);
static REPLAY_T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
/// Where a finished replay notes the build it was for, and that build.
static REPLAYED: std::sync::OnceLock<(std::path::PathBuf, String)> = std::sync::OnceLock::new();

/// The pipelines kept (`tune pipe_ready`), by `pipe_payload` of the stages'
/// translations as this session made them, and the push mode's byte behind
/// compute records' (`ready_key`).
static READY: parking_lot::RwLock<Option<FastMap<Vec<u8>, ReadyPipe>>> = parking_lot::RwLock::new(None);
static READY_ANY: AtomicBool = AtomicBool::new(false);
/// This session keeps what it replays.
static KEEP: AtomicBool = AtomicBool::new(false);
/// Pipelines renderers found made (SOTC_PERF).
pub static READY_TAKEN: AtomicU64 = AtomicU64::new(0);

/// Whether any pipeline has been kept (asked at each new pipeline).
pub fn ready_any() -> bool {
    READY_ANY.load(Ordering::Relaxed)
}

fn ready_take(key: &[u8]) -> Option<ReadyPipe> {
    let r = READY.read().as_ref()?.get(key).copied();
    if r.is_some() {
        READY_TAKEN.fetch_add(1, Ordering::Relaxed);
    }
    r
}

/// The graphics pipeline of these stages' translations (vertex, pixel) and
/// render state (as `note_gfx`), if made.
pub fn ready_gfx(key: &[u8], vs: (u64, u64), ps: Option<(u64, u64)>) -> Option<ReadyPipe> {
    let stages: smallvec::SmallVec<[(u64, u64); 2]> = std::iter::once(vs).chain(ps).collect();
    ready_take(&pipe_payload(&stages, key))
}

/// The compute pipeline of this translation, with push descriptors or not.
pub fn ready_cs(cs: (u64, u64), push: bool) -> Option<ReadyPipe> {
    ready_take(&pipe_payload(&[cs], &[push as u8]))
}

/// This build of sotc and the settings its translations depend on: the
/// executable's size and time, the page marks, `SOTC_SPIRV_NONCE`.
pub(super) fn build_identity() -> String {
    let exe = std::env::current_exe().ok().and_then(|p| std::fs::metadata(p).ok()).map(|m| {
        let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
        format!("{} {t}", m.len())
    });
    let Some(exe) = exe else { return String::new() };
    format!("{exe} marks {} nonce {}", crate::tune::get(crate::tune::PAGE_MARKS), std::env::var("SOTC_SPIRV_NONCE").unwrap_or_default())
}

/// Notes that this build's replay is complete.
fn replay_complete() {
    if let Some((side, id)) = REPLAYED.get() {
        let _ = std::fs::write(side, id);
    }
}

/// Whether translations and pipelines are recorded this session (not once
/// its shaders are salted: no later session meets those).
pub fn on() -> bool {
    ON.load(Ordering::Relaxed) && !super::render::SALTED.load(Ordering::Relaxed)
}

fn record(out: &mut Vec<u8>, kind: u8, payload: &[u8]) {
    out.push(kind);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
}

/// The file's records: translations by key, pipelines in order; None when it
/// is not a manifest of this layout.
#[allow(clippy::type_complexity)]
fn parse(data: &[u8]) -> Option<(FastMap<(u64, u64), Vec<u8>>, Vec<(u8, Vec<u8>)>)> {
    let mut r = Reader(data);
    if r.bytes(8)? != MAGIC || r.u32()? != SPEC_IO_VERSION {
        return None;
    }
    let mut stages = FastMap::default();
    let mut pipes = Vec::new();
    // (A record cut short at the end - a session that ended while writing -
    // ends the list.)
    while let (Some(kind), Some(len)) = (r.u8(), r.u32()) {
        let Some(p) = r.bytes(len as usize) else { break };
        match kind {
            STAGE if p.len() >= 16 => {
                let k = (u64::from_le_bytes(p[..8].try_into().unwrap()), u64::from_le_bytes(p[8..16].try_into().unwrap()));
                stages.insert(k, p.to_vec());
            }
            GFX | CS => pipes.push((kind, p.to_vec())),
            _ => {}
        }
    }
    Some((stages, pipes))
}

/// A pipeline record's stages: (code hash, translation key) pairs, then the
/// render state (graphics).
fn pipe_payload(stages: &[(u64, u64)], key: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(1 + 16 * stages.len() + key.len());
    let mut w = Writer(&mut b);
    w.u8(stages.len() as u8);
    for &(c, k) in stages {
        w.u64(c);
        w.u64(k);
    }
    b.extend_from_slice(key);
    b
}

fn pipe_stages(p: &[u8]) -> Option<(Vec<(u64, u64)>, &[u8])> {
    let mut r = Reader(p);
    let n = r.u8()? as usize;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push((r.u64()?, r.u64()?));
    }
    Some((v, r.0))
}

/// Starts the manifest at `path` (with the pipeline cache): reads it and
/// queues the recorded pipelines' compiles behind the session's own.
pub fn init(path: std::path::PathBuf) {
    if crate::tune::get(crate::tune::PIPE_MANIFEST) == 0 {
        return;
    }
    let data = std::fs::read(&path).unwrap_or_default();
    let parsed = parse(&data);
    let fresh = parsed.is_none();
    if fresh && !data.is_empty() {
        crate::info!("pipeline manifest {}: another layout, started anew", path.display());
    }
    let (stages, pipes) = parsed.unwrap_or_default();
    drop(data);
    // (Not again for the build that replayed last, unless the pipeline
    // cache lost its pipelines.)
    let side = path.with_extension("built");
    let id = build_identity();
    let empty = super::render::pipeline_cache_started_empty();
    let keep = crate::tune::get(crate::tune::PIPE_READY) != 0 && !super::shaders::salted_at_start() && !super::shaders::compile_probe();
    KEEP.store(keep, Ordering::Relaxed);
    let replay = keep || id.is_empty() || std::fs::read_to_string(&side).map_or(true, |last| last != id) || empty;
    if !id.is_empty() {
        let _ = REPLAYED.set((side, id));
    }
    // Each translation under the key this build gives its inputs: a change
    // to `Spec` changes every key, and the session's translations and
    // pipelines then matched nothing recorded. (Pipelines stopped being
    // recorded with it: the replay had made their translations, so no stage
    // was noted for them. Of 11,797 translations 11,613 had an old key, and
    // of the pipelines a survey needed 72% were not recorded; run
    // 20261106-224820.)
    let marks = crate::tune::get(crate::tune::PAGE_MARKS).clamp(0, 3) as u8;
    let mut recs: FastMap<(u64, u64), Arc<StageRec>> = FastMap::default();
    let mut by_file: FastMap<(u64, u64), (u64, u64)> = FastMap::default();
    let mut rekeyed = 0;
    for (k, b) in &stages {
        let Some(mut r) = StageRec::decode(b) else { continue };
        r.spec.page_marks = marks;
        let key = super::shaders::spec_key(&r.spec);
        if key != r.key_hash {
            r.key_hash = key;
            rekeyed += 1;
        }
        by_file.insert(*k, (r.code_hash, key));
        recs.entry((r.code_hash, key)).or_insert_with(|| Arc::new(r));
    }
    drop(stages);
    let mut state = State { path, stages_known: recs.keys().copied().collect(), pipes_known: HashSet::new(), stages: FastMap::default(), pending: Vec::new(), fresh };
    let mut jobs = Vec::new();
    let mut kept: Vec<(u8, Vec<u8>)> = Vec::new();
    // (Pixel stages translated for another upscaling mode -- their texture
    // LOD bias is not this session's, `Spec::lod_bias` -- are kept for a
    // session in that mode but not made now.)
    let bias = super::upscale::lod_bias_bits();
    let mut other_mode = 0;
    for (kind, p) in pipes {
        let Some((keys, key)) = pipe_stages(&p) else { continue };
        let Some(keys) = keys.iter().map(|k| by_file.get(k).copied()).collect::<Option<Vec<_>>>() else { continue };
        // (Known even when it cannot be replayed: not recorded twice.)
        let payload = pipe_payload(&keys, key);
        if !state.pipes_known.insert(payload.clone()) {
            continue;
        }
        if replay {
            let stage_recs: Vec<Arc<StageRec>> = keys.iter().map(|k| recs[k].clone()).collect();
            if stage_recs.iter().any(|r| r.spec.lod_bias != 0 && r.spec.lod_bias != bias) {
                other_mode += 1;
            } else if !stage_recs.is_empty() {
                jobs.push((kind, stage_recs, key.to_vec()));
            }
        }
        kept.push((kind, payload));
    }
    // (Written anew at the first flush.)
    if rekeyed > 0 {
        crate::info!("pipeline manifest: {rekeyed} of {} translations under this build's keys, {} pipelines", recs.len(), kept.len());
        state.fresh = true;
        for r in recs.values() {
            record(&mut state.pending, STAGE, &r.encode());
        }
        for (kind, p) in &kept {
            record(&mut state.pending, *kind, p);
        }
    }
    let queued = jobs.len();
    if other_mode > 0 {
        crate::info!("pipeline manifest: {other_mode} pipelines of another upscaling mode's texture bias kept, not made now");
    }
    REPLAY[0].store(queued, Ordering::Relaxed);
    let _ = REPLAY_T0.set(std::time::Instant::now());
    for (kind, recs, key) in jobs {
        super::pcompile::spawn_low(Box::new(move || replay_one(kind, &recs, &key)));
    }
    if queued > 0 {
        crate::info!("pipeline manifest: {queued} pipelines of earlier sessions ({} translations) queued to make again behind this session's{}", recs.len(), if empty { " (the pipeline cache started empty)" } else { "" });
    } else {
        if !replay {
            crate::info!("pipeline manifest: {} pipelines of earlier sessions, compiled before by this build", state.pipes_known.len());
        }
        replay_complete();
    }
    *STATE.lock() = Some(state);
    ON.store(true, Ordering::Relaxed);
}

/// Translates a recorded stage now (or takes this session's translation of
/// it): with this session's page marks.
fn translated(rec: &StageRec) -> Result<super::shaders::Translated, String> {
    let mut spec = rec.spec.clone();
    spec.page_marks = crate::tune::get(crate::tune::PAGE_MARKS).clamp(0, 3) as u8;
    let key_hash = super::shaders::spec_key(&spec);
    if let Some(out) = super::shaders::cached_translation(rec.code_hash, key_hash) {
        return Ok(out);
    }
    let main = gcn::decode_program(&rec.main).map_err(|e| e.0)?;
    let code = if rec.fetch.is_empty() { main } else { gcn::translate::inline_fetch(&main, &gcn::decode_program(&rec.fetch).map_err(|e| e.0)?) };
    let plan = gcn::analysis::analyze_ex(&code, rec.user_sgprs, rec.addr, rec.spec.gpu_data_loads);
    if !plan.errors.is_empty() {
        return Err(plan.errors.join("; "));
    }
    let out = gcn::translate::translate(&code, &plan, &spec)?;
    Ok(super::shaders::insert_translation(rec.code_hash, key_hash, out, spec.page_marks))
}

/// One recorded pipeline: translated, made through the pipeline cache, and
/// kept (`KEEP`) by what this session's translations are.
fn replay_one(kind: u8, recs: &[Arc<StageRec>], key: &[u8]) {
    let t0 = std::time::Instant::now();
    let r = (|| -> Result<bool, String> {
        let outs: Vec<super::shaders::Translated> = recs.iter().map(|r| translated(r)).collect::<Result<_, _>>()?;
        let made = match kind {
            GFX => super::render::replay_gfx(key, &outs[0], recs[0].spec.tess.role, outs.get(1)),
            _ => super::render::replay_cs(&outs[0], recs[0].spec.tess.role),
        }?;
        let Some(p) = made else { return Ok(false) };
        if !KEEP.load(Ordering::Relaxed) {
            p.drop_pipeline();
            return Ok(true);
        }
        let stages: smallvec::SmallVec<[(u64, u64); 2]> = recs.iter().zip(&outs).map(|(r, o)| (r.code_hash, o.key_hash)).collect();
        let push = crate::tune::get(crate::tune::PUSH_DESC) != 0;
        let k = if kind == GFX { pipe_payload(&stages, key) } else { pipe_payload(&stages, &[push as u8]) };
        READY.write().get_or_insert_with(FastMap::default).insert(k, p);
        READY_ANY.store(true, Ordering::Relaxed);
        Ok(true)
    })();
    REPLAY_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    match r {
        Ok(true) => REPLAY[2].fetch_add(1, Ordering::Relaxed),
        Ok(false) => REPLAY[3].fetch_add(1, Ordering::Relaxed),
        Err(e) => {
            static LOGGED: AtomicUsize = AtomicUsize::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::info!("pipeline manifest: a recorded pipeline could not be made again: {e}");
            }
            REPLAY[4].fetch_add(1, Ordering::Relaxed)
        }
    };
    let done = REPLAY[1].fetch_add(1, Ordering::Relaxed) + 1;
    if done == REPLAY[0].load(Ordering::Relaxed) {
        replay_complete();
        let wall = REPLAY_T0.get().map_or(0.0, |t| t.elapsed().as_secs_f64());
        crate::info!(
            "pipeline manifest: {done} pipelines of earlier sessions done in {wall:.1} s ({:.1} s of worker time): {} compiled, {} skipped (tessellation), {} failed",
            REPLAY_NS.load(Ordering::Relaxed) as f64 / 1e9,
            REPLAY[2].load(Ordering::Relaxed),
            REPLAY[3].load(Ordering::Relaxed),
            REPLAY[4].load(Ordering::Relaxed)
        );
    }
}

/// Whether translation (`code_hash`, `key_hash`) is recorded or noted.
pub fn stage_known(code_hash: u64, key_hash: u64) -> bool {
    let k = (code_hash, key_hash);
    STATE.lock().as_ref().is_none_or(|s| s.stages_known.contains(&k) || s.stages.contains_key(&k))
}

/// A translation made or found this session (`shaders::prepare`): kept until
/// a pipeline uses it. Translations with debug captures are not recorded.
#[allow(clippy::too_many_arguments)]
pub fn note_stage(code_hash: u64, key_hash: u64, addr: u64, user_sgprs: u16, main: Vec<u32>, fetch: Vec<u32>, spec: &Spec) {
    if !on() || !spec.debug_capture.is_empty() || spec.debug_pos_store || spec.loop_mark != 0 || main.len() > MAX_CODE || fetch.len() > MAX_CODE {
        return;
    }
    let mut g = STATE.lock();
    let Some(s) = g.as_mut() else { return };
    let k = (code_hash, key_hash);
    if s.stages_known.contains(&k) || s.stages.contains_key(&k) {
        return;
    }
    let rec = StageRec { code_hash, key_hash, addr, user_sgprs, main, fetch, spec: spec.clone() };
    s.stages.insert(k, rec.encode());
}

/// A pipeline the renderer makes for the first time this session: recorded
/// with its stages' translations (once).
fn note_pipeline(kind: u8, stages: &[(u64, u64)], key: &[u8]) {
    if !on() {
        return;
    }
    let payload = pipe_payload(stages, key);
    let mut g = STATE.lock();
    let Some(s) = g.as_mut() else { return };
    if s.pipes_known.contains(&payload) {
        return;
    }
    // (Stages first: the file is read in order. A stage this session did not
    // record - debug captures - leaves the pipeline out.)
    if stages.iter().any(|k| !s.stages_known.contains(k) && !s.stages.contains_key(k)) {
        return;
    }
    for k in stages {
        if s.stages_known.insert(*k) {
            if let Some(b) = s.stages.remove(k) {
                record(&mut s.pending, STAGE, &b);
            }
        }
    }
    record(&mut s.pending, kind, &payload);
    s.pipes_known.insert(payload);
}

/// A new graphics pipeline: its stages' translations (vertex, pixel) and its
/// render state (`render::GfxKey::encode`).
pub fn note_gfx(key: &[u8], vs: (u64, u64), ps: Option<(u64, u64)>) {
    let stages: smallvec::SmallVec<[(u64, u64); 2]> = std::iter::once(vs).chain(ps).collect();
    note_pipeline(GFX, &stages, key);
}

/// A new compute pipeline: its translation.
pub fn note_cs(cs: (u64, u64)) {
    note_pipeline(CS, &[cs], &[]);
}

/// Records to write, on a thread of its own: called at each flip, and a
/// write there held up the graphics thread.
pub fn flush_soon() {
    static WRITING: AtomicBool = AtomicBool::new(false);
    if STATE.lock().as_ref().is_none_or(|s| s.pending.is_empty()) || WRITING.swap(true, Ordering::AcqRel) {
        return;
    }
    let spawned = std::thread::Builder::new().name("pipeline-manifest".into()).spawn(|| {
        flush();
        WRITING.store(false, Ordering::Release);
    });
    if spawned.is_err() {
        WRITING.store(false, Ordering::Release);
    }
}

/// Appends the records made since the last call to the file (at exit, and
/// from `flush_soon`).
pub fn flush() {
    static WRITE: Mutex<()> = Mutex::new(());
    let _w = WRITE.lock();
    let (path, data, fresh) = {
        let mut g = STATE.lock();
        let Some(s) = g.as_mut() else { return };
        if s.pending.is_empty() {
            return;
        }
        let fresh = std::mem::replace(&mut s.fresh, false);
        (s.path.clone(), std::mem::take(&mut s.pending), fresh)
    };
    use std::io::Write;
    let r = if fresh {
        let mut all = Vec::with_capacity(12 + data.len());
        all.extend_from_slice(MAGIC);
        all.extend_from_slice(&SPEC_IO_VERSION.to_le_bytes());
        all.extend_from_slice(&data);
        std::fs::write(&path, all)
    } else {
        std::fs::OpenOptions::new().append(true).open(&path).and_then(|mut f| f.write_all(&data))
    };
    if let Err(e) = r {
        crate::warn!("pipeline manifest {}: {e}", path.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_round_trip() {
        let spec = Spec {
            stage: gcn::translate::Stage::Compute,
            user_sgprs: 4,
            vs_vgpr_comp_cnt: 0,
            vs_step_rates: [1, 1],
            vs_out_cntl: 0,
            denorm_flush32: false,
            debug_pos_store: false,
            loop_mark: 0,
            tess: Default::default(),
            ps_input_addr: 0,
            ps_inputs: Vec::new(),
            mrt: Default::default(),
            cs_local_size: [64, 1, 1],
            cs_rsrc2: 0x8C,
            resources: vec![gcn::translate::ResSpec::Sampler],
            buffer_strides: vec![0],
            binding_base: 0,
            debug_capture: Vec::new(),
            page_marks: 3,
            debug_vs_instanced: false,
            barycentric: false,
            pos_w_clip: true,
            wave_mode: 1,
            wave_ballot: true,
            subgroup_size: 32,
            max_reconverge: true,
            early_tests: false,
            debug_invert: Vec::new(),
            wave_mbcnt: true,
            structured: true,
            lds_lockstep: true,
            salt: 0,
            wave_loops: true,
            reg_cache: true,
            gpu_data_loads: false,
        uniform_lanes: true,
        sgpr_stride: 0,
        uv_remap: None,
        store_changed: false,
        lod_bias: 0,
        };
        let rec = StageRec { code_hash: 7, key_hash: 9, addr: 0x1130_0000, user_sgprs: 4, main: vec![0xBF81_0000], fetch: Vec::new(), spec: spec.clone() };
        let mut file = Vec::new();
        file.extend_from_slice(MAGIC);
        file.extend_from_slice(&SPEC_IO_VERSION.to_le_bytes());
        record(&mut file, STAGE, &rec.encode());
        record(&mut file, CS, &pipe_payload(&[(7, 9)], &[]));
        record(&mut file, GFX, &pipe_payload(&[(7, 9), (7, 9)], &[1, 2, 3]));
        // (A record cut short at the end is left out.)
        file.extend_from_slice(&[CS, 40, 0, 0, 0, 1]);
        let (stages, pipes) = parse(&file).unwrap();
        let back = StageRec::decode(&stages[&(7, 9)]).unwrap();
        assert_eq!((back.code_hash, back.key_hash, back.addr, back.user_sgprs), (7, 9, 0x1130_0000, 4));
        assert_eq!((back.main.as_slice(), back.fetch.len()), (&[0xBF81_0000u32][..], 0));
        assert_eq!(back.spec, spec);
        assert_eq!(pipes.len(), 2);
        let (keys, key) = pipe_stages(&pipes[1].1).unwrap();
        assert_eq!((pipes[1].0, keys.as_slice(), key), (GFX, &[(7, 9), (7, 9)][..], &[1u8, 2, 3][..]));
        assert!(parse(b"TLGPMAN0\x01\x00\x00\x00").is_none());
    }
}
