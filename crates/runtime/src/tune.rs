//! Run-time tunables for A/B measurements within one session: initial values
//! come from `BB_*` environment variables, `tune <name> <value>` on the
//! control channel changes them while the title runs.

use std::sync::atomic::{AtomicI64, Ordering};

/// Memory waits met by the CP's own queued end-of-pipe writes become barriers
/// in the current batch (`SOTC_INBATCH_WAITS`, 1).
pub const INBATCH_WAITS: usize = 0;
/// Commands after which a batch is submitted (`SOTC_BATCH_MAX`, 128). Old
/// Yharnam, in-session A/B: 32/16 27.0 fps, 64/32 28.3; once CP copies of
/// GPU-written data no longer drained the GPU, 64/32 29.35, 128/64 29.9 (the
/// title's cap), 128/32 29.65. Deeper batches let the GPU thread run ahead
/// through GPU-heavy passes (6 batch slots in flight).
pub const BATCH_MAX: usize = 1;
/// Commands after which a batch is submitted while the GPU has no submitted
/// work left (`SOTC_BATCH_IDLE`, 64; 4 submitted ~2,400 small batches/s, each
/// vkQueueSubmit costing tens of microseconds).
pub const BATCH_IDLE: usize = 2;

/// Draws fetch read-only vertex/index data from VRAM copies (`SOTC_VCACHE`, 1).
pub const VCACHE: usize = 3;
/// Textures read from guest memory are detiled on the GPU where possible
/// (`SOTC_GPU_TEXTURES`, 1).
pub const GPU_TEXTURES: usize = 4;

/// Engine fill/copy kernels done in guest memory in place on the GPU
/// instead of running them (bit mask, `SOTC_ELIDE_EXT`, 15): 1 = fills of a
/// render target that are not clears (unorm8), 2 = fills of other memory,
/// 4 = copies that are not whole-surface image copies; 8 = array layer 0
/// fills as layer clears.
pub const ELIDE_EXT: usize = 5;

/// Images unused for a while are evicted from VRAM (`SOTC_EVICT`, 1; 0 keeps
/// everything, as before eviction existed).
pub const EVICT: usize = 6;

/// Vertex shaders' extra position exports become clip/cull distances per
/// PA_CL_VS_OUT_CNTL (`SOTC_CLIP_DIST`, 1; 0 drops them as before).
pub const CLIP_DIST: usize = 7;

/// Occlusion query results (PIXEL_PIPE_STAT_DUMP) from Vulkan occlusion
/// queries (`SOTC_OCCL`, 1; 0 leaves the result memory unwritten as before).
pub const OCCL: usize = 8;

/// FP32 denormals flushed as the shaders' FLOAT_MODE asks (`SOTC_FTZ`, 1;
/// 0 leaves the driver's default).
pub const FTZ: usize = 9;

/// Tessellated draws emulated (`SOTC_TESS`, 1; 0 skips them as before).
pub const TESS: usize = 10;

/// Guest-memory textures overlapping this batch's GPU writes are validated
/// before descriptors are allocated instead of flushing (`SOTC_EARLY_TEX`, 1).
pub const EARLY_TEX: usize = 11;

/// CP memory-to-memory DMA of data this batch's shaders wrote is copied on
/// the GPU in queue order instead of draining the GPU (`SOTC_DMA_GPU`, 1).
pub const DMA_GPU: usize = 12;

/// Per-draw SGPR data (user data, scalar-load results) is written to a
/// device-local ring through the BAR window instead of host memory the GPU
/// reads over PCIe (`SOTC_BAR_SGPR`, 0: in Old Yharnam GPU busy -15 ms/s but
/// 29.1 vs 29.3 fps, in-session A/B).
pub const BAR_SGPR: usize = 13;

/// When more title submissions are already queued, a submission's
/// end-of-pipe actions stay pending in the command processor and its batch
/// continues into the next submission instead of being submitted at its end
/// (`SOTC_COALESCE`, 0; flips always submit, memory waits commit as before).
/// About 300 of ~690 batches per second came from these commits in combat.
pub const COALESCE: usize = 14;

/// Write-watch queries for texture and VRAM-mirror validation cover whole
/// 64 KiB blocks, each queried at most once per CPU epoch; later checks in
/// a block read the page stamps (`SOTC_WW_BLOCKS`, 1; 0 queries each range).
pub const WW_BLOCKS: usize = 15;

/// DISPATCH_INDIRECT reads its GPU-written arguments on the GPU (validated
/// by a kernel) instead of the CP waiting for the work that wrote them
/// (`SOTC_GPU_INDIRECT`, 1).
pub const GPU_INDIRECT: usize = 16;

/// Fast-clear metadata (HTILE/CMASK) written by GPU work not yet complete is
/// sampled on the GPU and gates the clears through conditional rendering,
/// instead of draining the GPU to read it (`SOTC_META_GPU`, 1).
pub const META_GPU: usize = 17;

/// Diagnostic, unsafe: 0 skips the full barrier at render-pass changes
/// (dependencies through sampled render targets break) to measure what those
/// barriers cost on the GPU (`SOTC_PASS_BARRIER`, 1).
pub const PASS_BARRIER: usize = 18;

/// Diagnostic: VRAM mirror pages count registered GPU writes (which the
/// mirror itself holds) as changes and copy them in again from guest memory
/// once written back (`SOTC_MIRROR_GPU_STAMPS`, 0; 1 = the behaviour before
/// the tracker separated CPU writes).
pub const MIRROR_GPU_STAMPS: usize = 19;

/// Shaders whose scalar loads use addresses computed at run time (vector
/// pointer arithmetic + v_readfirstlane) run, reading through a window at
/// the pointer (`SOTC_DYN_LOADS`, 1; 0 skips them as before).
pub const DYN_LOADS: usize = 20;

/// Pixel shaders get barycentrics (I/J input VGPRs, per-vertex attribute
/// reads) where the device supports them (`SOTC_BARYCENTRIC`, 1; 0 = I/J
/// zero and v_interp_mov_f32 read the interpolated value, as before).
pub const BARYCENTRIC: usize = 21;

/// Pixel shader POS_W_FLOAT inputs hold the clip-space w (`SOTC_POS_W_CLIP`,
/// 1; 0 = FragCoord.w = 1/w, the behaviour before).
pub const POS_W_CLIP: usize = 22;

/// Single-wave compute workgroups that share data between lanes run in wave
/// mode (workgroup-uniform branches, barriers around LDS and lane exchanges;
/// `SOTC_WAVE_MODE`, 0 = off: every lane an independent invocation; 1 = only
/// programs without loops or s_barrier, which cannot stall; 2 = all). Default
/// 1: with all of them three runs lost the device or stalled the GPU for
/// 10 s (20261011-104447, -110038, -112512; the stalled frame ran looping
/// programs in wave mode). The AO pass needs it (all-zero AO otherwise).
pub const WAVE_MODE: usize = 23;

/// Contended guest mutexes spin this many pause instructions
/// (`SOTC_MUTEX_SPINS`, 4000), then yield the host thread up to
/// `SOTC_MUTEX_YIELDS` times (0), then park. The title's job workers poll
/// one queue lock: on the throttled host their spinning held every core.
pub const MUTEX_SPINS: usize = 24;
pub const MUTEX_YIELDS: usize = 25;

/// Debugging: depth tests with compare EQUAL use this GCN compare function
/// instead (`SOTC_DEPTH_EQUAL`, 0 = keep EQUAL; e.g. 6 = GEQUAL for the
/// title's reversed depth), to see what a pass drawn against its depth
/// prepass would render if the depths matched exactly.
pub const DEPTH_EQUAL: usize = 26;

/// Compute workgroups within one host subgroup keep compare masks read as
/// data as subgroup ballots (`SOTC_WAVE_BALLOT`, 1; see
/// `gcn::translate::Spec::wave_ballot`).
pub const WAVE_BALLOT: usize = 27;

/// Debugging: indirect draws whose arguments have indices but 0 instances
/// (GPU-culled) draw one instance (`SOTC_INDIRECT_FORCE`, 0 = off).
pub const INDIRECT_FORCE: usize = 28;

/// Debugging: filtering of depth-compare samplers (`SOTC_CMP_FILTER`, 0 = as
/// the S# says, 1 = nearest, 2 = linear), to A/B shadow-map filtering.
pub const CMP_FILTER: usize = 29;

/// WAIT_REG_MEM sleeps until a label changes (`gpu::wait_labels`, 1) instead
/// of polling in 100 us `thread::sleep` naps (`SOTC_LABEL_WAIT`, 0; A/B).
pub const LABEL_WAIT: usize = 30;

/// Memory waits met by another queue's queued (not yet committed)
/// end-of-pipe writes become barriers in the current batch, like
/// `INBATCH_WAITS` for a CP's own (`SOTC_XQUEUE_WAITS`, 0).
pub const XQUEUE_WAITS: usize = 31;

/// Pending GPU writes forwarded into an upload are copied as the disjoint
/// pieces the newest writes leave, after one barrier (`render::newest_pieces`,
/// 1), instead of each region after its own barrier (`SOTC_FWD_PIECES`, 0;
/// A/B).
pub const FWD_PIECES: usize = 32;

/// Draws that cannot write depth or stencil leave their depth target's
/// sampled copies valid, and stencil-only writes its depth copies
/// (`render::depth_stencil_writes`, `depth_aspect_writes`; 1); 0 counts every
/// draw with a depth target as a write of both (`SOTC_DEPTH_RO`; A/B).
pub const DEPTH_RO: usize = 33;

/// VRAM mirror windows created from now on are sparse, memory bound in
/// granules of this many KiB where used (`SOTC_VSPARSE`, 2048; 0 = buffers of
/// the whole span, as without sparse residency support).
pub const VSPARSE: usize = 34;

/// Translated shaders keep each GCN register in its own Function variable
/// instead of register-file arrays (`SOTC_REG_VARS`, 0); part of the shader
/// key, so a change retranslates (and recompiles) shaders as they are next
/// used. Inside the loop + switch dispatcher this made the driver's
/// pipeline compiles explode (frames of 64 s and 193 s, ~200 s of CPU per
/// frame, run 20261012-141446): only useful with structured control flow.
pub const REG_VARS: usize = 35;

/// Render targets made stale by buffer stores are all reloaded when their
/// address is sampled, including variants a larger compatible image
/// supersedes (`SOTC_RELOAD_ALL`, 0: only those bindings can use; A/B).
pub const RELOAD_ALL: usize = 36;

/// Smallest read-only / written buffer bindings served from VRAM mirror
/// windows, in bytes (`SOTC_VC_MIN_READ`, `SOTC_VC_MIN_WRITE`, 65536 each;
/// below 64 KiB only with sparse windows; A/B).
pub const VC_MIN_READ: usize = 37;
pub const VC_MIN_WRITE: usize = 38;

/// Sparse VRAM mirror windows are made at any VRAM pressure (they hold no
/// memory until bindings use them; `SOTC_VC_PRESSURE`, 1; 0: none from
/// pressure level 2 on, as dense windows -- those bindings are then copied
/// through the upload ring).
pub const VC_PRESSURE: usize = 39;

/// Compute programs whose only lane-mask instruction is `v_mbcnt` of an
/// all-ones mask (the lane index) may run in wave mode (`SOTC_WAVE_MBCNT`,
/// 1; 0: they stay per-lane, as before -- the temporal resolve's LDS race).
pub const WAVE_MBCNT: usize = 40;

/// Branchy shaders as SPIR-V selections and loops where they can be
/// structured, registers as one variable each in those and straight-line
/// shaders (`SOTC_STRUCTURED`, 1; 0: the loop + switch dispatcher and
/// register-file arrays for every shader, as before; see `Spec::structured`).
pub const STRUCTURED: usize = 41;

/// Lockstep LDS barriers in compute shaders outside wave mode with structured
/// control flow (`SOTC_LDS_LOCKSTEP`, 1; 0: none, as before; see
/// `Spec::lds_lockstep`).
pub const LDS_LOCKSTEP: usize = 42;

/// Compute pipeline prefetch: scan submitted work for new compute shaders
/// and build their pipelines on worker threads (`SOTC_CS_PREFETCH`, 1; 0:
/// no new scans; see `gpu::prefetch`).
pub const CS_PREFETCH: usize = 43;

/// How shaders mark the pages of written buffers dirty (`SOTC_DIRTY_MODE`,
/// see `Spec::dirty_mode`): 0, per store with subgroup operations; 1, per
/// invocation when the page changes -- drivers compile it much faster than
/// 0 (cs 0x105fcef600: 20 s vs 178 s, run 20261012-221148); 2 (the
/// default), the range of the pages noted in registers at the stores and
/// marked when the invocation ends -- cold compiles of the 174 large
/// store programs of run 20261024-060424 0.82x of mode 1's (cs
/// 0x10484ef000: 7.6 -> 2.2 s), in-game write-back volume and frame times
/// unchanged (run 20261024-083301).
pub const DIRTY_MODE: usize = 44;

/// One-wave compute programs that rely on their wave's lockstep for LDS
/// inside control flow run in wave mode, loops included (`SOTC_WAVE_LOOPS`,
/// 1; see `Spec::wave_loops`; affects shaders translated afterwards).
pub const WAVE_LOOPS: usize = 45;

/// Texture LOD statistics for the title's streaming (`gpu::lod_stats`):
/// GET_LOD_STATS writes the counter banks of the T#s bound since the last
/// report (`SOTC_LOD_STATS`, 1; 0 leaves the title's buffer untouched, as
/// before: streamed textures then stay at their base mips).
pub const LOD_STATS: usize = 46;
/// The finest mip a sampled bank reports (`SOTC_LOD_LEVEL`, 2: 512x512 for
/// the 2048x2048 textures; 0 asks for full resolution everywhere).
pub const LOD_LEVEL: usize = 47;

/// A draw's/dispatch's ring reservation leaves out read-only buffers bound
/// from VRAM mirror windows (`SOTC_RING_EST`, 2; 0 counts every buffer's
/// size, which submitted batches early: "ring full" closes after ~5 commands)
/// and, from 2, counts written buffers that work on their mirror by their
/// write-back reservation: none when the batch registered the range already
/// (1 counted their whole size, 64 MiB and the margin, before every command
/// writing them: XPR's 56 MiB buffer ended a batch per dispatch).
pub const RING_EST: usize = 48;
/// Read-only buffers copied to the ring once per batch and CPU epoch: later
/// bindings of the same range reuse the copy unless GPU writes reached it
/// (`SOTC_UPLOAD_MEMO`, 1; one 32 KiB constant buffer was copied ~900 times
/// a frame in the Shrine).
pub const UPLOAD_MEMO: usize = 49;
/// Overlap checks against pending write-backs (this batch's and those of
/// batches in flight) first consult a 64 KiB block index (`SOTC_WB_INDEX`,
/// 1; 0 scans the ranges every time, as before).
pub const WB_INDEX: usize = 50;
/// Debugging: draws from indirect draw packets first submit and wait for all
/// GPU work, write-backs included, so their index data is read from guest
/// memory that holds every earlier GPU write (`SOTC_IDX_SYNC`, 0 = off; very
/// slow).
pub const IDX_SYNC: usize = 51;
/// Debugging: every dispatch first submits and waits for all GPU work,
/// write-backs included, so the descriptors and scalar data read for it on
/// the CPU hold every earlier GPU write (`SOTC_CS_SYNC`, 0 = off; very slow).
pub const CS_SYNC: usize = 52;
/// Programs with subgroup operations declare MaximallyReconvergesKHR when
/// the device has maximal reconvergence (`SOTC_RECONVERGE`, 1; see
/// `gcn::translate::Spec::max_reconverge`; affects programs translated
/// afterwards).
pub const RECONVERGE: usize = 53;
/// Pixel shaders with side effects (stores) run after the depth/stencil
/// test when DB_SHADER_CONTROL asks for early Z (`SOTC_EARLY_Z`, 1; see
/// `gcn::translate::Spec::early_tests`; affects shaders translated
/// afterwards).
pub const EARLY_Z: usize = 54;
/// Pipelines a draw or dispatch lacks are compiled by its queue thread
/// without the renderer lock, then the command is recorded again
/// (`SOTC_PIPE_UNLOCKED`, 1; 0: compiled under the lock, which held every
/// other queue -- the graphics queue for up to 11 s at a time while a
/// compute queue compiled, run 20261024-060424).
pub const PIPE_UNLOCKED: usize = 55;
/// Register reads reuse the value a block last loaded or stored, bitcasts
/// are made once per block (`SOTC_REG_CACHE`, 1; `gcn::translate::Spec::
/// reg_cache`; part of the translation key: switching it retranslates).
pub const REG_CACHE: usize = 56;

const TABLE: [(&str, &str, i64); 57] = [
    ("inbatch", "SOTC_INBATCH_WAITS", 1),
    ("batch_max", "SOTC_BATCH_MAX", 128),
    ("batch_idle", "SOTC_BATCH_IDLE", 64),
    ("vcache", "SOTC_VCACHE", 1),
    ("gpu_textures", "SOTC_GPU_TEXTURES", 1),
    ("elide_ext", "SOTC_ELIDE_EXT", 15),
    ("evict", "SOTC_EVICT", 1),
    ("clipdist", "SOTC_CLIP_DIST", 1),
    ("occl", "SOTC_OCCL", 1),
    ("ftz", "SOTC_FTZ", 1),
    ("tess", "SOTC_TESS", 1),
    ("early_tex", "SOTC_EARLY_TEX", 1),
    ("dma_gpu", "SOTC_DMA_GPU", 1),
    ("bar_sgpr", "SOTC_BAR_SGPR", 0),
    ("coalesce", "SOTC_COALESCE", 0),
    ("ww_blocks", "SOTC_WW_BLOCKS", 1),
    ("gpu_indirect", "SOTC_GPU_INDIRECT", 1),
    ("meta_gpu", "SOTC_META_GPU", 1),
    ("pass_barrier", "SOTC_PASS_BARRIER", 1),
    ("mirror_gpu_stamps", "SOTC_MIRROR_GPU_STAMPS", 0),
    ("dyn_loads", "SOTC_DYN_LOADS", 1),
    ("barycentric", "SOTC_BARYCENTRIC", 1),
    ("pos_w_clip", "SOTC_POS_W_CLIP", 1),
    ("wave_mode", "SOTC_WAVE_MODE", 1),
    ("mutex_spins", "SOTC_MUTEX_SPINS", 4000),
    ("mutex_yields", "SOTC_MUTEX_YIELDS", 0),
    ("depth_equal", "SOTC_DEPTH_EQUAL", 0),
    ("wave_ballot", "SOTC_WAVE_BALLOT", 1),
    ("indirect_force", "SOTC_INDIRECT_FORCE", 0),
    ("cmp_filter", "SOTC_CMP_FILTER", 0),
    ("label_wait", "SOTC_LABEL_WAIT", 1),
    ("xqueue_waits", "SOTC_XQUEUE_WAITS", 0),
    ("fwd_pieces", "SOTC_FWD_PIECES", 1),
    ("depth_ro", "SOTC_DEPTH_RO", 1),
    ("vsparse", "SOTC_VSPARSE", 2048),
    ("reg_vars", "SOTC_REG_VARS", 0),
    ("reload_all", "SOTC_RELOAD_ALL", 0),
    ("vc_min_read", "SOTC_VC_MIN_READ", 65536),
    ("vc_min_write", "SOTC_VC_MIN_WRITE", 65536),
    ("vc_pressure", "SOTC_VC_PRESSURE", 1),
    ("wave_mbcnt", "SOTC_WAVE_MBCNT", 1),
    ("structured", "SOTC_STRUCTURED", 1),
    ("lds_lockstep", "SOTC_LDS_LOCKSTEP", 1),
    ("cs_prefetch", "SOTC_CS_PREFETCH", 1),
    ("dirty_mode", "SOTC_DIRTY_MODE", 2),
    ("wave_loops", "SOTC_WAVE_LOOPS", 1),
    ("lod_stats", "SOTC_LOD_STATS", 1),
    ("lod_level", "SOTC_LOD_LEVEL", 2),
    ("ring_est", "SOTC_RING_EST", 2),
    ("upload_memo", "SOTC_UPLOAD_MEMO", 1),
    ("wb_index", "SOTC_WB_INDEX", 1),
    ("idx_sync", "SOTC_IDX_SYNC", 0),
    ("cs_sync", "SOTC_CS_SYNC", 0),
    ("reconverge", "SOTC_RECONVERGE", 1),
    ("early_z", "SOTC_EARLY_Z", 1),
    ("pipe_unlocked", "SOTC_PIPE_UNLOCKED", 1),
    ("reg_cache", "SOTC_REG_CACHE", 1),
];
const UNSET: i64 = i64::MIN;
static VALUES: [AtomicI64; TABLE.len()] = [const { AtomicI64::new(UNSET) }; TABLE.len()];

pub fn get(i: usize) -> i64 {
    let v = VALUES[i].load(Ordering::Relaxed);
    if v != UNSET {
        return v;
    }
    let (_, env, default) = TABLE[i];
    let v = std::env::var(env).ok().and_then(|s| s.parse().ok()).unwrap_or(default);
    VALUES[i].store(v, Ordering::Relaxed);
    v
}

pub fn set(name: &str, value: &str) -> Result<(), String> {
    let i = TABLE.iter().position(|t| t.0 == name).ok_or_else(|| format!("unknown tunable '{name}' (known: {})", TABLE.map(|t| t.0).join(", ")))?;
    let v: i64 = value.parse().map_err(|_| format!("tune {name}: '{value}' is not an integer"))?;
    VALUES[i].store(v, Ordering::Relaxed);
    Ok(())
}
