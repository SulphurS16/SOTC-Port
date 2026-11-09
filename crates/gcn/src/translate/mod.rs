//! GCN -> SPIR-V translation.
//!
//! Execution model: each SPIR-V invocation emulates one GCN lane as a wave of
//! one. Scalar registers are per-invocation copies (all inputs are uniform, so
//! values agree across lanes); EXEC/VCC masks keep this lane's bit in bit 0.
//! VALU results are written only when the lane is active. Branchy programs are
//! structured with a loop + switch dispatcher over basic blocks.

mod alu;
mod cfg;
pub mod gs;
pub mod kernels;
mod mem;
pub mod uniform;
pub mod spec_io;
pub mod tess;

use crate::analysis::{Plan, ResKind};
use crate::{Enc, Inst};
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{self, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, StorageClass, Word};
use crate::DetMap as HashMap;
use std::collections::BTreeSet;

/// The device's workgroup memory per compute workgroup in bytes
/// (maxComputeSharedMemorySize; the runtime sets it at start): LDS beyond it
/// is clamped. 48 KiB until set.
pub static LDS_MAX_BYTES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(49152);

thread_local! {
    /// Measurements only (the runtime's `SOTC_COMPILE_PROBE`): 1 = buffer
    /// stores leave out their page marks (`mem::mark_dirty`; the bindings
    /// stay); 2 = they mark with a plain atomic per active lane (no subgroup
    /// operations); 3 = they set a word per page with a plain store (a page
    /// word map), so the driver's compile time can be compared. Such
    /// shaders are never used.
    pub static PROBE_MARKS: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    /// Measurements only (`SOTC_COMPILE_PROBE=regcache`): false = every
    /// register read loads its variable again, every cast is made again and
    /// VALU writes select on the lane's EXEC bit even when nothing writes
    /// EXEC (the translation before the block-local values, `T::cached`).
    pub static REG_CACHE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    Vertex,
    Fragment,
    Compute,
}

/// A program's role in a tessellated draw (VGT_SHADER_STAGES_EN: LS and HS
/// on, the VS stage running the domain shader). LS and HS programs run as
/// compute (`Stage::Compute`, one dispatch each), the DS as a tessellation
/// evaluation shader (`Stage::Vertex`). The LDS the three share is a storage
/// buffer (`BindingKind::Lds`) with one `lds_dwords` region per threadgroup
/// of `patches` patches, as the hardware allocates it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TessRole {
    #[default]
    None,
    Ls,
    Hs,
    Ds,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TessSpec {
    pub role: TessRole,
    /// VGT_LS_HS_CONFIG: patches per threadgroup, input and output control
    /// points per patch.
    pub patches: u32,
    pub in_cp: u32,
    pub out_cp: u32,
    /// LDS dwords per threadgroup (SPI_SHADER_PGM_RSRC2_LS.LDS_SIZE).
    pub lds_dwords: u32,
    /// VGT_TF_PARAM: domain [1:0], partitioning [4:2], output topology [7:5].
    pub tf_param: u32,
    /// The program's SPI_SHADER_PGM_RSRC2 (HS: OC_LDS_EN [7] and TG_SIZE_EN
    /// [8] add system SGPRs after the user SGPRs).
    pub rsrc2: u32,
}

/// Tessellation factors per patch in the factor ring by VGT_TF_PARAM's
/// domain: isoline 2 outer; triangle 3 outer, 1 inner; quad 4 outer, 2 inner.
pub fn tf_dwords(tf_param: u32) -> u32 {
    match tf_param & 3 {
        0 => 2,
        1 => 4,
        _ => 6,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageDim {
    D1,
    D2,
    D3,
    Cube,
    D1Array,
    D2Array,
    CubeArray,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NumClass {
    Float,
    Sint,
    Uint,
}

/// Fragment output / export conversion for one MRT.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct MrtSpec {
    /// SPI_SHADER_COL_FORMAT value for this target (0 = none).
    pub export_format: u8,
    /// 0 float, 1 sint, 2 uint (render target number type).
    pub class: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PsInput {
    /// VS parameter index feeding this attribute (SPI_PS_INPUT_CNTL.OFFSET
    /// [4:0]).
    pub param: u8,
    pub flat: bool,
    /// A constant default instead of a VS output (0..3 per DEFAULT_VAL):
    /// OFFSET bit 5 without FLAT_SHADE.
    pub default: Option<u8>,
    /// OFFSET bit 5 with FLAT_SHADE: the VS parameter's raw per-vertex
    /// values, v_interp_mov_f32 P10/P20 reading vertices 1 and 2 themselves
    /// (not their differences to P0). The title passes its packed 16-bit
    /// attributes (normals, tangent frames) this way and interpolates them
    /// in the shader.
    pub passthrough: bool,
}

/// Per-resource specialization resolved from descriptors at draw time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResSpec {
    Buffer { dfmt: u8, nfmt: u8, dst_sel: u16 },
    Image { dim: ImageDim, class: NumClass },
    Sampler,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Spec {
    pub stage: Stage,
    pub user_sgprs: u16,
    pub vs_vgpr_comp_cnt: u32,
    /// VGT_INSTANCE_STEP_RATE_0/1: VS input v1/v2 = instance id / rate.
    pub vs_step_rates: [u32; 2],
    /// PA_CL_VS_OUT_CNTL for vertex shaders exporting pos1..3 (else 0):
    /// which of those exports carry clip/cull distances and which distances
    /// clip or cull (see `dist_layout`).
    pub vs_out_cntl: u32,
    /// 32-bit float denormals are flushed to zero (RSRC1 FLOAT_MODE FP32
    /// denorm mode 0, which the title's shaders use; needs the device's
    /// shaderDenormFlushToZeroFloat32).
    pub denorm_flush32: bool,
    /// Debug (vertex shaders): also store each vertex's position export in
    /// a `DebugOut` buffer.
    pub debug_pos_store: bool,
    /// Debug (`tune loop_mark`, nonzero: this program's tag): an invocation
    /// leaving its loops past `LOOP_CAP` counts itself and leaves the tag in
    /// the `LoopMark` buffer.
    pub loop_mark: u32,
    /// Debug (with `debug_pos_store`): `DebugOut` slots by instance and
    /// vertex (instance * 64 + vertex index & 63, the instance from v3)
    /// instead of by vertex index: instanced draws keep every instance's
    /// values apart.
    pub debug_vs_instanced: bool,
    /// Tessellation role and configuration (`TessRole::None` otherwise).
    pub tess: TessSpec,
    pub ps_input_addr: u32,
    pub ps_inputs: Vec<PsInput>,
    /// Pixel shaders: the device has fragment shader barycentrics
    /// (VK_KHR_fragment_shader_barycentric): the I/J input VGPRs and
    /// per-vertex attribute reads (`v_interp_mov_f32` P10/P20) are exact.
    pub barycentric: bool,
    /// POS_W_FLOAT input VGPRs hold the clip-space w (1 / FragCoord.w), as
    /// on the hardware; false gives FragCoord.w itself (the old behaviour).
    pub pos_w_clip: bool,
    /// Compute shaders whose workgroup is one wave (<= 64 invocations) and
    /// that share data between lanes (LDS, ds_swizzle, v_readlane,
    /// v_readfirstlane) run in wave mode: their branches are decided for the
    /// whole workgroup, and those accesses are separated by workgroup
    /// barriers -- the order the hardware's lockstep wave gives them (an AO
    /// pass wrote its tile to LDS and read neighbours without a barrier:
    /// every pixel came out fully occluded, interiors black). 0: none; 1:
    /// programs without loops or s_barrier (they cannot stall: every branch
    /// is workgroup-uniform and taken once); 2: all of them (a frame with
    /// looping ones in wave mode stalled the GPU for 10 s, run
    /// 20261011-112512).
    pub wave_mode: u8,
    /// Compute workgroups of at most one wave (64 invocations): lane masks
    /// that compares write to SGPRs the program later reads as data
    /// (`v_mov_b32` / `v_bcnt_u32_b32` / `v_mbcnt_*_u32_b32 vN, sM`, see
    /// `mask_data_regs`) are also kept as wave ballots, which those reads
    /// return: subgroup ballots when the workgroup fits in one host subgroup
    /// (`subgroup_size`), otherwise workgroup ballots in wave mode. The
    /// title's culling kernels store a per-workgroup visibility mask that
    /// way (lane 0 writes the ballot of its 32 objects), and its triangle
    /// compaction kernels (64 lanes) append the surviving triangles with one
    /// atomic per wave (lane 0 adds 3 x the ballot's popcount to the draw's
    /// index count, v_readlane broadcasts the old count, each lane stores at
    /// 3 x its v_mbcnt above it). Per-lane masks hold only the lane's own bit.
    pub wave_ballot: bool,
    /// Lanes per subgroup of the host GPU's compute shaders when they
    /// support subgroup ballots (0 otherwise).
    pub subgroup_size: u32,
    /// The device has maximal reconvergence (SPV_KHR_maximal_reconvergence):
    /// programs that use subgroup operations declare MaximallyReconvergesKHR,
    /// so invocations that diverged at per-lane branches reconverge at the
    /// structured merges, as a GCN wave reconverges when exec is restored,
    /// and programs that read compare masks as data (ballots) are structured
    /// too. In the dispatcher loop a culling kernel's lane 0 stored the
    /// ballot of only the lanes that had taken its path (its fragments'
    /// visibility masks came out empty whenever lane 0 had been culled
    /// early, and the title then drew nothing of those XPR sections).
    pub max_reconverge: bool,
    /// Pixel shaders: DB_SHADER_CONTROL asks for the depth/stencil test
    /// before the shader (Z_ORDER early Z, or DEPTH_BEFORE_SHADER) without
    /// kill or depth export. Programs with side effects (stores) then
    /// declare EarlyFragmentTests: Vulkan otherwise runs a shader that
    /// stores before the tests, for every rasterized fragment (a deferred
    /// decal box -- no color targets, image stores into the G-buffer --
    /// darkened the ground behind it, outside its volume: the far-ground
    /// crosses).
    pub early_tests: bool,
    pub mrt: [MrtSpec; 8],
    pub cs_local_size: [u32; 3],
    /// COMPUTE_PGM_RSRC2 (TGID enables, TG size, TIDIG count, LDS size).
    pub cs_rsrc2: u32,
    pub resources: Vec<ResSpec>,
    /// Buffer stride (V# word1 [29:16]) per resource index (0 for non-buffers).
    pub buffer_strides: Vec<u32>,
    /// Binding index of the first binding (stages share one descriptor set).
    pub binding_base: u32,
    /// Debug: after the instruction at pc, capture v[N..N+3] and export them
    /// (as floats, alpha 1) instead of the shader's values. Capture k goes to
    /// MRT k (the last capture to any further MRTs). The flag converts the
    /// captured registers from unsigned integers to floats.
    pub debug_capture: Vec<(u32, u32, bool)>,
    /// Debug: compares (VOPC / VOP3 v_cmp*) at these pcs produce the
    /// opposite result, to find which test of a culling kernel drops work.
    pub debug_invert: Vec<u32>,
    /// `v_mbcnt_*` of an all-ones mask (the lane index) does not keep a
    /// program out of wave mode (see `wave_mode_needed`).
    pub wave_mbcnt: bool,
    /// Branchy programs as SPIR-V selections and loops where `cfg` can
    /// structure them, and registers as one Function variable each in those
    /// and in straight-line programs (drivers promote them to SSA values;
    /// inside the dispatcher such variables made compiles explode, so it
    /// keeps the register-file arrays). Off: the dispatcher and arrays for
    /// every program, as before.
    pub structured: bool,
    /// Lockstep LDS barriers (`T::lockstep`) in compute programs outside
    /// wave mode with structured control flow (or none).
    pub lds_lockstep: bool,
    /// Debug: a nonzero value goes into every module as an unused constant,
    /// so it misses every SPIR-V-keyed cache (the driver's included):
    /// compile times measured cold.
    pub salt: u32,
    /// A compute program of one wave (<= 64 lanes) whose per-lane
    /// translation leaves LDS read/write switches inside control flow
    /// without a barrier (`T::lds_hazards_nested`: it relies on its wave's
    /// lockstep, e.g. a tiled light list one lane resets, every lane appends
    /// to and reads back, between two host subgroups a race) or reads other
    /// lanes with v_readlane (`T::cross_lane_reads`: e.g. a tile's depth
    /// bounds reduced per 32-lane half with ds_swizzle, then combined from
    /// lanes 0 and 32) is translated again in wave mode, loops and s_barrier
    /// included (`translate`).
    pub wave_loops: bool,
    /// Register reads in a block reuse the value last loaded from or stored
    /// to that register in the block, and repeated u32/f32 bitcasts of one
    /// value there are made once (`T::cached`): smaller modules, shorter
    /// driver compiles (the largest compute shaders had ~2.8 loads and ~2.5
    /// bitcasts per GCN instruction).
    pub reg_cache: bool,
    /// The plan was made with `analysis::analyze_ex(.., true)`: scalar loads
    /// of data only are read through windows at run time. Part of the key
    /// (the plan's resources differ); the manifest's replay analyzes alike.
    pub gpu_data_loads: bool,
    /// Wave mode: first-lane reads of values every lane holds take the
    /// invocation's own (`uniform.rs`) instead of the lane-exchange scratch
    /// and its workgroup barrier.
    pub uniform_lanes: bool,
    /// Vertex stages (nonzero): dwords between the SGPR data of the draws of
    /// a multi-draw; the program reads its own at `DrawIndex` times this
    /// (`Renderer::try_multi`). 0 for a program drawn one draw at a time.
    pub sgpr_stride: u32,
    /// The sample at this pc reads its u and v coordinates scaled about the
    /// centre by these factors (f32 bits) and clamped to 0..1: the title's
    /// HUD composite when the frame is not 16:9 like its HUD
    /// (`title_patches::hud_scale`), the HUD then pillarboxed or letterboxed
    /// instead of stretched.
    pub uv_remap: Option<(u32, [u32; 2])>,
    /// How buffer stores mark their pages (`mem::mark_dirty`): 1 = kept per
    /// invocation and flushed when a store moves on to another bitmap word
    /// and before the program ends; 0 = one subgroup-coalesced mark per store
    /// (its subgroup operations made such shaders compile ~1.8x slower);
    /// 2 = a plain atomic per lane and store; 3 = a word per page set by a
    /// plain store (the binding's `DirtyInfo` names a word map; the
    /// write-back's copy turns it into the bitmap): no atomic and no branch
    /// of its own, ~1.2x the unmarked shaders' compile time against ~2x
    /// with 1.
    pub page_marks: u8,
    /// `buffer_store_format_x` loads what is there first and stores, and marks
    /// its page, only when the value differs: the engine's pattern copy
    /// (`shaders::Utility::Pattern`) rewrites a 4 MiB descriptor table every
    /// frame in which a few dozen dwords change, and every marked page goes
    /// back over the bus.
    pub store_changed: bool,
    /// Fragment stages: a bias added to the LOD of implicit-LOD samples that
    /// are no depth compares (f32 bits; 0 none) -- upscaling's negative
    /// bias, log2(render / output), so textures keep the output size's
    /// detail; explicit-LOD reads (render targets' mip chains) unchanged.
    pub lod_bias: u32,
}

/// Clip/cull distances of a vertex shader's extra position exports
/// (PA_CL_VS_OUT_CNTL): after pos0 come, in this order and only when
/// enabled, the misc vector (VS_OUT_MISC_VEC_ENA: point size, edge flag,
/// layer, viewport index), distances 0-3 (VS_OUT_CCDIST0_VEC_ENA) and 4-7
/// (VS_OUT_CCDIST1_VEC_ENA). Distance d clips with CLIP_DIST_ENA_d and culls
/// with CULL_DIST_ENA_d; enabled ones get consecutive ClipDistance /
/// CullDistance array elements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DistLayout {
    /// Export targets (13..=15) carrying distances 0-3 and 4-7.
    pub vec_target: [Option<u32>; 2],
    pub misc_target: Option<u32>,
    /// Per distance: its ClipDistance / CullDistance element.
    pub clip: [Option<u32>; 8],
    pub cull: [Option<u32>; 8],
    pub clip_count: u32,
    pub cull_count: u32,
}

pub fn dist_layout(cntl: u32) -> DistLayout {
    let mut next = 13;
    let mut slot = |on: bool| {
        on.then(|| {
            next += 1;
            next - 1
        })
    };
    let misc_target = slot(cntl & (1 << 21) != 0);
    let vec_target = [slot(cntl & (1 << 22) != 0), slot(cntl & (1 << 23) != 0)];
    let mut l = DistLayout { vec_target, misc_target, ..Default::default() };
    for d in 0..8 {
        if vec_target[d / 4].is_none() {
            continue;
        }
        if cntl & (1 << d) != 0 {
            l.clip[d] = Some(l.clip_count);
            l.clip_count += 1;
        }
        if cntl & (1 << (8 + d)) != 0 {
            l.cull[d] = Some(l.cull_count);
            l.cull_count += 1;
        }
    }
    l
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingKind {
    /// u32 array: user data (16 dwords) followed by resolved scalar loads.
    SgprData,
    Buffer(usize),
    Image(usize),
    StorageImage(usize),
    Sampler(usize),
    /// u32 array: the global data share (GDS_BYTES), shared by all shaders.
    Gds,
    /// u32 array (debug, `Spec::debug_pos_store`): per vertex index 16
    /// dwords, its pos0 export and up to 12 captured registers (the first
    /// register of each `Spec::debug_capture`).
    DebugOut,
    /// u32 array (tessellation stages): the LDS of every threadgroup of the
    /// draw, `TessSpec::lds_dwords` each.
    Lds,
    /// u32 array (debug, `Spec::loop_mark`): invocations past `LOOP_CAP`, the
    /// tag of the last program.
    LoopMark,
    /// u32 array, 3 dwords per plan resource (written buffers): the dword
    /// index in `DirtyBits` of the bitmap of the pages the shader writes, the
    /// binding's byte offset within its first page, and the highest bitmap
    /// dword (page indices beyond it mark that dword).
    DirtyInfo,
    /// u32 array: page bitmaps (`DirtyInfo`); stores to written buffers set
    /// the bit of every 4 KiB page they touch.
    DirtyBits,
}

/// Vertices `DebugOut` holds (indices are clamped below it) and dwords per vertex.
pub const DEBUG_OUT_VERTICES: u32 = 1 << 18;
pub const DEBUG_OUT_STRIDE: u32 = 16;

/// Size of the global data share.
pub const GDS_BYTES: u32 = 64 << 10;

#[derive(Clone, Debug)]
pub struct Binding {
    pub binding: u32,
    pub kind: BindingKind,
}

pub struct Output {
    pub spirv: Vec<u32>,
    pub bindings: Vec<Binding>,
    /// Number of VS parameters exported (VS) / highest attribute read (PS).
    pub params: u32,
    /// Bit mask of MRTs written (PS).
    pub mrt_mask: u32,
    pub writes_depth: bool,
    /// Bit mask of position exports (VS): bit k = pos k; and of those whose
    /// contents are dropped (the misc vector, or no use per the spec).
    pub pos_exports: u8,
    pub pos_ignored: u8,
    pub warnings: Vec<String>,
    pub control_flow: ControlFlow,
    /// Translated in wave mode (`Spec::wave_mode`, `Spec::wave_loops`).
    pub wave: bool,
    /// Compute: LDS shared between lanes inside per-lane control flow kept
    /// no barrier, or subgroup ballots of a workgroup wider than 32 lanes -
    /// correct while each 64 invocations run as one wave, as on the console
    /// (the runtime asks for 64-wide subgroups where the device offers them).
    pub wave64: bool,
}

/// How a program's control flow was emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlFlow {
    /// No branches.
    Straight,
    /// SPIR-V selections and loops (`cfg`).
    Structured,
    /// The loop + switch dispatcher: control flow `cfg` cannot structure,
    /// compare masks read as data, or `Spec::structured` off.
    Dispatcher,
}

pub const SGPR_DATA_USER: u32 = 16;

/// Dword index in the SGPR data buffer of the first per-resource byte bias:
/// after the user data and the resolved scalar loads, one dword per plan
/// resource holds the distance (0..15 bytes) from the 16-byte-aligned address
/// the host binds a read-only buffer at to the V# base; shaders add it to
/// their buffer byte offsets (0 for other resources).
pub fn bias_offset(plan: &Plan) -> u32 {
    SGPR_DATA_USER + plan.loads.iter().map(|l| l.dwords).sum::<u32>()
}

/// SGPR data index of the plan's CPU-evaluated values (`Plan::values`),
/// after the biases.
pub fn values_offset(plan: &Plan) -> u32 {
    bias_offset(plan) + plan.resources.len() as u32
}

/// Dwords of a stage's SGPR data.
pub fn sgpr_data_dwords(plan: &Plan) -> u32 {
    values_offset(plan) + plan.values.len() as u32
}

/// SGPR data index of the per-draw values the renderer appends for LS and
/// HS programs (after the plan's values): LS `[vertex count, vertex id per
/// control point...]`, HS `[patch count]`.
pub fn tess_info_offset(plan: &Plan) -> u32 {
    values_offset(plan) + plan.values.len() as u32
}

/// Offsets (in dwords) of each scalar load in the SGPR data buffer.
pub fn load_offsets(plan: &Plan) -> Vec<u32> {
    let mut v = Vec::with_capacity(plan.loads.len());
    let mut off = SGPR_DATA_USER;
    for l in &plan.loads {
        v.push(off);
        off += l.dwords;
    }
    v
}

pub(crate) struct Types {
    pub void: Word,
    pub bool_: Word,
    pub u32: Word,
    pub i32: Word,
    pub f32: Word,
    pub u64: Word,
    pub v2f: Word,
    pub v3f: Word,
    pub v4f: Word,
    pub v2u: Word,
    pub v3u: Word,
    pub v4u: Word,
    pub v4i: Word,
    pub v2i: Word,
    pub v3i: Word,
    pub fn_u32: Word,
    pub fn_bool: Word,
    pub sb_u32: Word,
    pub in_u32: Word,
    pub in_f32: Word,
    pub in_v4f: Word,
    pub in_v3u: Word,
    pub in_bool: Word,
    pub out_v4f: Word,
    pub out_f32: Word,
}

pub(crate) struct ImageRes {
    pub var: Word,
    pub img_ty: Word,
    pub dim: ImageDim,
    pub class: NumClass,
    pub storage: bool,
}

pub(crate) struct T<'a> {
    pub b: Builder,
    pub t: Types,
    pub glsl: Word,
    pub spec: &'a Spec,
    pub plan: &'a Plan,
    /// One Function variable per scalar / vector register (no register-file
    /// arrays: access chains into function-local arrays inside the dispatcher
    /// loop kept drivers from promoting registers to SSA values).
    pub sgpr: Vec<Word>,
    pub vgpr: Vec<Word>,
    pub scc: Word,
    pub consts: HashMap<(Word, u32), Word>,
    pub interface: Vec<Word>,
    pub sgpr_data: Word,
    /// Where this draw's SGPR data starts (`Spec::sgpr_stride`).
    pub sgpr_base: Option<Word>,
    pub load_offsets: Vec<u32>,
    pub buffers: HashMap<usize, Word>,
    pub images: HashMap<usize, ImageRes>,
    pub samplers: HashMap<usize, Word>,
    pub sampler_ty: Word,
    pub bindings: Vec<Binding>,
    pub next_binding: u32,
    // stage interface
    pub out_pos: Option<Word>,
    pub out_params: HashMap<u32, Word>,
    pub out_mrt: HashMap<u32, (Word, Word)>,
    pub out_depth: Option<Word>,
    pub in_attrs: HashMap<u32, Word>,
    /// Attributes read per vertex (`mem::interp`): inputs of three vec4s
    /// decorated PerVertexKHR, and the BaryCoordKHR input.
    pub pervertex: BTreeSet<u32>,
    /// BaryCoordNoPerspKHR / BaryCoordKHR input variables.
    pub bary: [Option<Word>; 2],
    pub frag_coord: Option<Word>,
    pub lds: Option<Word>,
    /// Compute workgroup LDS: dwords, and the invocation's index in the
    /// workgroup (for zeroing it at entry, `zero_lds`).
    pub lds_len: u32,
    pub local_index: Option<Word>,
    /// Compute: the WorkgroupId vector (loaded at entry).
    pub wg_id: Option<Word>,
    /// Compute captures: the flat workgroup index and the local invocation
    /// index stored ahead of the captured registers (`store_cs_captures`).
    pub dbg_header: Option<(Word, Word)>,
    /// Wave mode (`Spec::wave_mode`, decided by `wave_mode_needed`): the
    /// lane-exchange scratch (64 lane slots, an any flag, a first-lane slot)
    /// and the LDS accesses (reads, writes, atomics) since the last barrier.
    pub wave: bool,
    /// Wave mode with fewer than 64 invocations: padded to a full wave, the
    /// extra lanes starting inactive (as the hardware launches them).
    pub wave_pad: bool,
    /// Wave mode: the `v_readfirstlane_b32` whose source every lane holds
    /// (`Spec::uniform_lanes`, `uniform.rs`): each invocation takes its own.
    pub uniform_rfl: std::collections::BTreeSet<u32>,
    pub wave_scratch: Option<Word>,
    /// Wave-mode call counters (function variables, see `wave_slots`).
    pub wave_seq: Option<Word>,
    pub wave_lane_seq: Option<Word>,
    pub lds_since: [bool; 3],
    /// Lockstep LDS (`Spec::lds_lockstep`; compute programs outside wave
    /// mode, structured or straight-line): workgroup LDS accesses since the
    /// last barrier (bit 0 reads, bit 1 writes) and the nesting depth of the
    /// structured construct being emitted. GCN lanes of a wave run in
    /// lockstep, so code may exchange LDS data within a wave without
    /// s_barrier (the last steps of tree reductions in multi-wave
    /// workgroups); lanes are invocations here, so a barrier goes where
    /// accesses switch between reads and writes -- at depth 0 only, where
    /// control flow is uniform (see `lds_access`, `cfg::emit`).
    pub lockstep: bool,
    pub lds_phase: u8,
    pub cf_depth: u32,
    /// Lockstep hazards found inside control flow (left without a barrier).
    pub lds_hazards_nested: u32,
    /// The `LoopMark` buffer (`Spec::loop_mark`).
    pub loop_mark_var: Option<Word>,
    /// Wave mode: loop iterations of this invocation so far (`LOOP_CAP`).
    pub loop_ctr: Option<Word>,
    /// Outside wave mode: v_readlane of another lane's value (not an SGPR
    /// spill slot), translated as this lane's own value (see
    /// `Spec::wave_loops`).
    pub cross_lane_reads: u32,
    /// Ballot mode (`Spec::wave_ballot`): SGPRs (pair bases) whose compare
    /// masks are read as data, the variables holding their ballots (low 32
    /// bits; the high 32 bits for workgroup ballots, otherwise 0), whether
    /// that ballot is current at this point of the program, and whether a
    /// compare is writing (`write_mask`). `ballot_wg`: workgroup ballots
    /// (wave mode), else subgroup ballots.
    pub ballot_regs: BTreeSet<u32>,
    pub ballot_vars: HashMap<u32, Word>,
    pub ballot_hi_vars: HashMap<u32, Word>,
    pub ballot_wg: bool,
    pub ballot_valid: BTreeSet<u32>,
    pub in_write_mask: bool,
    /// Per-invocation LDS stand-in of graphics stages (`mem::lane_lds_index`).
    pub lane_lds: Option<Word>,
    /// Tessellation stages: `lds` is the `Lds` storage buffer and this is
    /// the dword index of this invocation's threadgroup region in it.
    pub lds_base: Option<Word>,
    /// GDS storage buffer (when the program uses GDS instructions).
    pub gds: Option<Word>,
    /// Page tracking of buffer writes: (`DirtyInfo`, `DirtyBits`) variables.
    pub dirty: Option<(Word, Word)>,
    /// Per written buffer: its DirtyInfo (bitmap base, head, limit).
    pub dirty_res: HashMap<usize, (Word, Word, Word)>,
    /// Per written buffer (`Spec::page_marks` 1): function variables holding
    /// this invocation's pending bitmap word and its bits (`mem::mark_dirty`,
    /// `mem::flush_dirty`).
    pub dirty_pend: HashMap<usize, (Word, Word)>,
    pub lane_id: Option<Word>,
    /// SubgroupLocalInvocationId input (created on first use).
    pub sg_lane_var: Option<Word>,
    /// (vgpr, lane) slots written by v_writelane with constant lanes (SGPR
    /// spills): per-invocation copies of those lanes' values.
    pub lane_slots: HashMap<(u32, u32), Word>,
    /// `active()` computed in the current block (block index, value):
    /// reused until EXEC is written or another block is selected.
    active_cache: Option<(usize, Word)>,
    /// Block-local values (`cached`): what each register variable holds in
    /// the block being emitted, the casts made there (by value and type) and
    /// the types known of values (register loads, casts) - a cast back is
    /// the value itself. Cleared when emission moves to another block
    /// (`sync_cache`): a value is known only where it was loaded or made.
    reg_cache: HashMap<Word, Word>,
    cast_cache: HashMap<(Word, Word), Word>,
    known_ty: HashMap<Word, Word>,
    cache_blk: Option<usize>,
    /// The block-local values are used (`REG_CACHE`). They cut the SPIR-V's
    /// loads, casts and selects, which the driver's compile time follows in
    /// part.
    cached: bool,
    /// Per buffer resource: byte bias of its binding (see `bias_offset`).
    pub buf_bias: HashMap<usize, Word>,
    pub warnings: Vec<String>,
    pub params: u32,
    pub mrt_mask: u32,
    pub pos_exports: u8,
    pub pos_ignored: u8,
    /// Clip/cull distance layout (vertex shaders) and the ClipDistance /
    /// CullDistance outputs (declared when an export carries enabled ones).
    pub dist: DistLayout,
    pub out_clip: Option<Word>,
    pub out_cull: Option<Word>,
    /// `Spec::debug_pos_store`: the DebugOut buffer and this vertex's index.
    pub dbg_out: Option<(Word, Word)>,
    pub pc_var: Word,
    pub exit_block: Option<Word>,
    pub kill_used: bool,
    /// Whether any instruction of the program may write EXEC (`may_write_exec`):
    /// without one every lane stays active, and valid-mask exports kill none.
    pub exec_written: bool,
    /// Wave-synchronous translation (`wave`): VCCZ/EXECZ branches vote
    /// across the workgroup, LDS barriers also inside control flow.
    pub wave_sync: bool,
    pub sb_struct: Option<Word>,
    /// Function variables holding the debug capture (see Spec::debug_capture).
    pub dbg_vars: Vec<Word>,
}

pub type R<T> = Result<T, String>;

pub(crate) fn e<E: std::fmt::Debug>(r: Result<Word, E>) -> R<Word> {
    r.map_err(|x| format!("spirv builder: {x:?}"))
}

impl<'a> T<'a> {
    pub fn u(&mut self, v: u32) -> Word {
        let ty = self.t.u32;
        *self.consts.entry((ty, v)).or_insert_with(|| self.b.constant_bit32(ty, v))
    }
    pub fn i(&mut self, v: i32) -> Word {
        let ty = self.t.i32;
        *self.consts.entry((ty, v as u32)).or_insert_with(|| self.b.constant_bit32(ty, v as u32))
    }
    pub fn f(&mut self, v: f32) -> Word {
        let ty = self.t.f32;
        *self.consts.entry((ty, v.to_bits())).or_insert_with(|| self.b.constant_bit32(ty, v.to_bits()))
    }
    pub fn bool_c(&mut self, v: bool) -> Word {
        let ty = self.t.bool_;
        *self.consts.entry((ty, v as u32)).or_insert_with(|| if v { self.b.constant_true(ty) } else { self.b.constant_false(ty) })
    }

    /// Clears the block-local values when emission has moved to another
    /// block.
    fn sync_cache(&mut self) {
        let blk = self.b.selected_block();
        if blk != self.cache_blk {
            self.reg_cache.clear();
            self.cast_cache.clear();
            self.known_ty.clear();
            self.cache_blk = blk;
        }
    }

    /// A register variable's value: what this block stored or loaded there
    /// last, else a load.
    fn load_reg(&mut self, p: Word, ty: Word) -> R<Word> {
        if !self.cached {
            return e(self.b.load(ty, None, p, None, []));
        }
        self.sync_cache();
        if let Some(&v) = self.reg_cache.get(&p) {
            return Ok(v);
        }
        let v = e(self.b.load(ty, None, p, None, []))?;
        self.reg_cache.insert(p, v);
        self.known_ty.insert(v, ty);
        Ok(v)
    }

    /// Stores a register variable (the block's later reads take `v`).
    fn store_reg(&mut self, p: Word, v: Word) -> R<()> {
        self.b.store(p, v, None, []).map_err(|x| format!("{x:?}"))?;
        if self.cached {
            self.sync_cache();
            self.reg_cache.insert(p, v);
        }
        Ok(())
    }

    /// `v` cast to type `ty`: once per block, and a cast back is the value
    /// that was cast.
    fn cast(&mut self, ty: Word, v: Word) -> R<Word> {
        if !self.cached {
            return e(self.b.bitcast(ty, None, v));
        }
        self.sync_cache();
        if self.known_ty.get(&v) == Some(&ty) {
            return Ok(v);
        }
        if let Some(&r) = self.cast_cache.get(&(v, ty)) {
            return Ok(r);
        }
        let r = e(self.b.bitcast(ty, None, v))?;
        self.cast_cache.insert((v, ty), r);
        if let Some(&from) = self.known_ty.get(&v) {
            self.cast_cache.insert((r, from), v);
        }
        self.known_ty.insert(r, ty);
        Ok(r)
    }

    /// Every lane stays active: no instruction writes EXEC and no stage
    /// input sets it (tessellation's LS and HS do), so EXEC keeps its
    /// initial 1.
    fn all_active(&self) -> bool {
        self.cached && !self.exec_written && self.spec.tess.role == TessRole::None
    }

    /// Raw 32-bit value of a scalar register slot (0..127).
    pub fn sreg(&mut self, idx: u32) -> R<Word> {
        let p = self.sgpr[(idx & 127) as usize];
        self.load_reg(p, self.t.u32)
    }
    pub fn set_sreg(&mut self, idx: u32, v: Word) -> R<()> {
        if idx >= 128 {
            return Ok(()); // writes to constants / null are ignored
        }
        if idx == crate::OP_EXEC_LO as u32 || idx == crate::OP_EXEC_LO as u32 + 1 {
            self.active_cache = None;
        }
        if !self.in_write_mask && !self.ballot_valid.is_empty() {
            // (Any other write to either half: the ballot no longer applies.)
            self.ballot_valid.remove(&idx);
            self.ballot_valid.remove(&idx.wrapping_sub(1));
        }
        let p = self.sgpr[idx as usize];
        self.store_reg(p, v)
    }
    pub fn vreg(&mut self, idx: u32) -> R<Word> {
        let p = self.vgpr[(idx & 255) as usize];
        self.load_reg(p, self.t.u32)
    }
    /// Unconditional VGPR write (used for initialization).
    pub fn set_vreg_raw(&mut self, idx: u32, v: Word) -> R<()> {
        let p = self.vgpr[(idx & 255) as usize];
        self.store_reg(p, v)
    }
    /// VGPR write predicated on this lane being active.
    pub fn set_vreg(&mut self, idx: u32, v: Word) -> R<()> {
        if self.all_active() {
            return self.set_vreg_raw(idx, v);
        }
        let act = self.active()?;
        let old = self.vreg(idx)?;
        let nv = e(self.b.select(self.t.u32, None, act, v, old))?;
        self.set_vreg_raw(idx, nv)
    }
    /// Whether this lane is active (EXEC bit 0). The value is reused within
    /// a block until EXEC is written: most instructions write a VGPR under it
    /// (thousands of recomputations made the largest shaders take ~35 s to
    /// compile).
    pub fn active(&mut self) -> R<Word> {
        if self.all_active() {
            return Ok(self.bool_c(true));
        }
        let blk = self.b.selected_block();
        if let (Some((cb, w)), Some(b)) = (self.active_cache, blk) {
            if cb == b {
                return Ok(w);
            }
        }
        let ex = self.sreg(crate::OP_EXEC_LO as u32)?;
        let one = self.u(1);
        let zero = self.u(0);
        let b = e(self.b.bitwise_and(self.t.u32, None, ex, one))?;
        let w = e(self.b.i_not_equal(self.t.bool_, None, b, zero))?;
        self.active_cache = blk.map(|b| (b, w));
        Ok(w)
    }
    /// OpControlBarrier at workgroup scope ordering workgroup memory (LDS,
    /// wave scratch) and, when the LDS lives in a storage buffer
    /// (`lds_base`), that buffer too.
    pub fn workgroup_barrier(&mut self) -> R<()> {
        let wg = self.u(spirv::Scope::Workgroup as u32);
        let mut mem = spirv::MemorySemantics::WORKGROUP_MEMORY;
        if self.lds_base.is_some() {
            mem |= spirv::MemorySemantics::UNIFORM_MEMORY;
        }
        let sem = self.u((spirv::MemorySemantics::ACQUIRE_RELEASE | mem).bits());
        self.b.control_barrier(wg, wg, sem).map_err(|x| format!("{x:?}"))?;
        self.lds_since = [false; 3];
        self.lds_phase = 0;
        Ok(())
    }

    /// Lockstep LDS (`T::lockstep`): before an LDS access that reads and/or
    /// writes, a workgroup barrier when accesses of the other kind happened
    /// since the last one -- at depth 0 (uniform control flow); deeper
    /// hazards are counted.
    pub fn lds_access(&mut self, read: bool, write: bool) -> R<()> {
        if !self.lockstep || self.lds.is_none() || self.lds_base.is_some() {
            return Ok(());
        }
        let hazard = (read && self.lds_phase & 2 != 0) || (write && self.lds_phase & 1 != 0);
        if hazard {
            if self.cf_depth == 0 || self.wave_sync {
                self.workgroup_barrier()?;
            } else {
                self.lds_hazards_nested += 1;
            }
        }
        self.lds_phase |= read as u8 | ((write as u8) << 1);
        Ok(())
    }
    pub fn get_scc(&mut self) -> R<Word> {
        self.load_reg(self.scc, self.t.bool_)
    }
    pub fn set_scc(&mut self, v: Word) -> R<()> {
        self.store_reg(self.scc, v)
    }

    /// 32-bit value of an operand (SGPR, VGPR, inline constant, literal, special).
    pub fn operand(&mut self, ins: &Inst, op: u16) -> R<Word> {
        Ok(match op {
            0..=127 => self.sreg(op as u32)?,
            128..=192 => self.u((op - 128) as u32),
            193..=208 => self.u((-((op - 192) as i32)) as u32),
            240 => self.u(0.5f32.to_bits()),
            241 => self.u((-0.5f32).to_bits()),
            242 => self.u(1.0f32.to_bits()),
            243 => self.u((-1.0f32).to_bits()),
            244 => self.u(2.0f32.to_bits()),
            245 => self.u((-2.0f32).to_bits()),
            246 => self.u(4.0f32.to_bits()),
            247 => self.u((-4.0f32).to_bits()),
            crate::OP_VCCZ => {
                let lo = self.sreg(crate::OP_VCC_LO as u32)?;
                let hi = self.sreg(crate::OP_VCC_HI as u32)?;
                let o = e(self.b.bitwise_or(self.t.u32, None, lo, hi))?;
                let z = self.u(0);
                let c = e(self.b.i_equal(self.t.bool_, None, o, z))?;
                let one = self.u(1);
                e(self.b.select(self.t.u32, None, c, one, z))?
            }
            crate::OP_EXECZ => {
                let lo = self.sreg(crate::OP_EXEC_LO as u32)?;
                let hi = self.sreg(crate::OP_EXEC_HI as u32)?;
                let o = e(self.b.bitwise_or(self.t.u32, None, lo, hi))?;
                let z = self.u(0);
                let c = e(self.b.i_equal(self.t.bool_, None, o, z))?;
                let one = self.u(1);
                e(self.b.select(self.t.u32, None, c, one, z))?
            }
            crate::OP_SCC => {
                let s = self.get_scc()?;
                let one = self.u(1);
                let z = self.u(0);
                e(self.b.select(self.t.u32, None, s, one, z))?
            }
            crate::OP_LITERAL => self.u(ins.lit.unwrap_or(0)),
            256..=511 => self.vreg((op - 256) as u32)?,
            _ => {
                self.warn(format!("{:#x}: unsupported operand {op}", ins.pc));
                self.u(0)
            }
        })
    }

    /// f32 view of the u32 value `v` (made once per block with
    /// `Spec::reg_cache`).
    pub fn to_f(&mut self, v: Word) -> R<Word> {
        self.cast(self.t.f32, v)
    }
    /// u32 bits of the 32-bit value `v` (f32 or i32; made once per block
    /// with `Spec::reg_cache`).
    pub fn to_u(&mut self, v: Word) -> R<Word> {
        self.cast(self.t.u32, v)
    }
    pub fn to_i(&mut self, v: Word) -> R<Word> {
        self.cast(self.t.i32, v)
    }
    pub fn glsl1(&mut self, ty: Word, op: spirv::GlslStd450Op, a: Word) -> R<Word> {
        e(self.b.ext_inst(ty, None, self.glsl, op as u32, [Operand::IdRef(a)]))
    }
    pub fn glsl2(&mut self, ty: Word, op: spirv::GlslStd450Op, a: Word, c: Word) -> R<Word> {
        e(self.b.ext_inst(ty, None, self.glsl, op as u32, [Operand::IdRef(a), Operand::IdRef(c)]))
    }
    pub fn glsl3(&mut self, ty: Word, op: spirv::GlslStd450Op, a: Word, c: Word, d: Word) -> R<Word> {
        e(self.b.ext_inst(ty, None, self.glsl, op as u32, [Operand::IdRef(a), Operand::IdRef(c), Operand::IdRef(d)]))
    }
    pub fn bool_to_u(&mut self, c: Word) -> R<Word> {
        let one = self.u(1);
        let z = self.u(0);
        e(self.b.select(self.t.u32, None, c, one, z))
    }
    pub fn warn(&mut self, s: String) {
        if !self.warnings.contains(&s) {
            self.warnings.push(s);
        }
    }

    /// Reads dword `idx` of the SGPR data buffer.
    pub fn sgpr_data(&mut self, idx: u32) -> R<Word> {
        let z = self.u(0);
        let mut i = self.u(idx);
        if let Some(b) = self.sgpr_base {
            i = e(self.b.i_add(self.t.u32, None, b, i))?;
        }
        let p = e(self.b.access_chain(self.t.sb_u32, None, self.sgpr_data, [z, i]))?;
        e(self.b.load(self.t.u32, None, p, None, []))
    }

    /// Creates a module-scope OpVariable (never inside the current block).
    /// The per-invocation LDS stand-in of graphics stages (created on first use).
    pub fn lane_lds_var(&mut self) -> Word {
        if let Some(v) = self.lane_lds {
            return v;
        }
        let len = self.u(mem::LANE_LDS_DWORDS);
        let arr = self.b.type_array(self.t.u32, len);
        let pt = self.b.type_pointer(None, StorageClass::Private, arr);
        let v = self.global_var(pt, StorageClass::Private);
        self.lane_lds = Some(v);
        v
    }

    pub fn global_var(&mut self, ptr_ty: Word, sc: StorageClass) -> Word {
        let id = self.b.id();
        let inst = rspirv::dr::Instruction::new(spirv::Op::Variable, Some(ptr_ty), Some(id), vec![Operand::StorageClass(sc)]);
        self.b.module_mut().types_global_values.push(inst);
        id
    }

    fn alloc_binding(&mut self, kind: BindingKind) -> u32 {
        let n = self.spec.binding_base + self.next_binding;
        self.next_binding += 1;
        self.bindings.push(Binding { binding: n, kind });
        n
    }

    fn decorate_binding(&mut self, var: Word, binding: u32) {
        self.b.decorate(var, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
        self.b.decorate(var, Decoration::Binding, [Operand::LiteralBit32(binding)]);
    }

    /// Storage buffer `struct { uint data[]; }` variable.
    fn sb_var(&mut self, _readonly: bool) -> Word {
        // rspirv deduplicates identical types: create and decorate the block type once.
        let st = match self.sb_struct {
            Some(s) => s,
            None => {
                let rta = self.b.type_runtime_array(self.t.u32);
                self.b.decorate(rta, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
                let st = self.b.type_struct([rta]);
                self.b.decorate(st, Decoration::Block, []);
                self.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
                self.sb_struct = Some(st);
                st
            }
        };
        let pt = self.b.type_pointer(None, StorageClass::StorageBuffer, st);
        self.global_var(pt, StorageClass::StorageBuffer)
    }

    fn scratch_ptr(&mut self, i: Word) -> R<Word> {
        let var = self.wave_scratch.ok_or("wave scratch missing")?;
        let p = self.b.type_pointer(None, StorageClass::Workgroup, self.t.u32);
        e(self.b.access_chain(p, None, var, [i]))
    }

    /// Wave scratch layout (u32 slots): two 64-lane exchange buffers, then
    /// three any() flags, three first-lane slots and three ballots (low and
    /// high words), used in rotation so that every exchange needs a single
    /// barrier: a slot is reset (by every invocation, before the barrier)
    /// one call ahead of its use and was last read two calls -- two
    /// barriers -- earlier.
    const SCRATCH_FLAGS: u32 = 128;
    const SCRATCH_FIRST: u32 = 131;
    const SCRATCH_BALLOT_LO: u32 = 134;
    const SCRATCH_BALLOT_HI: u32 = 137;
    pub const SCRATCH_DWORDS: u32 = 140;

    /// Advances a wave-mode call counter (`wave_seq` modulo 3 for the flag
    /// slots, `wave_lane_seq` modulo 2 for the lane buffers); returns its value.
    fn wave_counter(&mut self, var: Word, modulo: u32) -> R<Word> {
        let u = self.t.u32;
        let v = e(self.b.load(u, None, var, None, []))?;
        let one = self.u(1);
        let n = e(self.b.i_add(u, None, v, one))?;
        let m = self.u(modulo);
        let wrap = e(self.b.i_equal(self.t.bool_, None, n, m))?;
        let zero = self.u(0);
        let n = e(self.b.select(u, None, wrap, zero, n))?;
        self.b.store(var, n, None, []).map_err(|x| format!("{x:?}"))?;
        Ok(v)
    }

    /// The flag, first-lane and ballot (low, high) slots of this call;
    /// resets the next call's.
    fn wave_slots(&mut self) -> R<[Word; 4]> {
        let u = self.t.u32;
        let seq = self.wave_seq.ok_or("wave counter missing")?;
        let p = self.wave_counter(seq, 3)?;
        let two = self.u(2);
        let last = e(self.b.i_equal(self.t.bool_, None, p, two))?;
        let one = self.u(1);
        let p1 = e(self.b.i_add(u, None, p, one))?;
        let zero = self.u(0);
        let np = e(self.b.select(u, None, last, zero, p1))?;
        let k64 = self.u(64);
        let mut slots = [0; 4];
        for (i, (base, reset)) in [(Self::SCRATCH_FLAGS, zero), (Self::SCRATCH_FIRST, k64), (Self::SCRATCH_BALLOT_LO, zero), (Self::SCRATCH_BALLOT_HI, zero)].into_iter().enumerate() {
            let k = self.u(base);
            let n = e(self.b.i_add(u, None, k, np))?;
            let n = self.scratch_ptr(n)?;
            self.b.store(n, reset, None, []).map_err(|x| format!("{x:?}"))?;
            let s = e(self.b.i_add(u, None, k, p))?;
            slots[i] = self.scratch_ptr(s)?;
        }
        Ok(slots)
    }

    /// This call's lane buffer base (0 or 64).
    fn wave_lane_base(&mut self) -> R<Word> {
        let u = self.t.u32;
        let seq = self.wave_lane_seq.ok_or("wave counter missing")?;
        let b = self.wave_counter(seq, 2)?;
        let k6 = self.u(6);
        e(self.b.shift_left_logical(u, None, b, k6))
    }

    /// Wave mode, at entry: the counters and the first slots, then a barrier.
    pub fn wave_init(&mut self) -> R<()> {
        let zero = self.u(0);
        for v in [self.wave_seq, self.wave_lane_seq].into_iter().flatten() {
            self.b.store(v, zero, None, []).map_err(|x| format!("{x:?}"))?;
        }
        let k64 = self.u(64);
        for (base, init) in [(Self::SCRATCH_FLAGS, zero), (Self::SCRATCH_FIRST, k64), (Self::SCRATCH_BALLOT_LO, zero), (Self::SCRATCH_BALLOT_HI, zero)] {
            let k = self.u(base);
            let p = self.scratch_ptr(k)?;
            self.b.store(p, init, None, []).map_err(|x| format!("{x:?}"))?;
        }
        self.workgroup_barrier()
    }

    /// Wave mode: the wave's mask of `c` (bit = lane, the invocation's index
    /// in the workgroup) as its low and high words.
    pub fn wave_ballot(&mut self, c: Word) -> R<(Word, Word)> {
        let u = self.t.u32;
        let idx = self.local_index.ok_or("local index missing")?;
        let [_, _, lo, hi] = self.wave_slots()?;
        let (one, zero, k31, k32) = (self.u(1), self.u(0), self.u(31), self.u(32));
        let sh = e(self.b.bitwise_and(u, None, idx, k31))?;
        let bit = e(self.b.shift_left_logical(u, None, one, sh))?;
        let bit = e(self.b.select(u, None, c, bit, zero))?;
        let upper = e(self.b.u_greater_than_equal(self.t.bool_, None, idx, k32))?;
        let bl = e(self.b.select(u, None, upper, zero, bit))?;
        let bh = e(self.b.select(u, None, upper, bit, zero))?;
        let scope = self.u(spirv::Scope::Workgroup as u32);
        let relaxed = self.u(0);
        e(self.b.atomic_or(u, None, lo, scope, relaxed, bl))?;
        e(self.b.atomic_or(u, None, hi, scope, relaxed, bh))?;
        self.workgroup_barrier()?;
        let l = e(self.b.load(u, None, lo, None, []))?;
        let h = e(self.b.load(u, None, hi, None, []))?;
        Ok((l, h))
    }

    /// Wave mode: whether `c` holds in any invocation of the workgroup.
    pub fn wave_any(&mut self, c: Word) -> R<Word> {
        let u = self.t.u32;
        let [flag, ..] = self.wave_slots()?;
        let zero = self.u(0);
        let one = self.u(1);
        let v = e(self.b.select(u, None, c, one, zero))?;
        let scope = self.u(spirv::Scope::Workgroup as u32);
        let relaxed = self.u(0);
        e(self.b.atomic_or(u, None, flag, scope, relaxed, v))?;
        self.workgroup_barrier()?;
        let r = e(self.b.load(u, None, flag, None, []))?;
        e(self.b.i_not_equal(self.t.bool_, None, r, zero))
    }

    /// Wave mode: `v` as invocation `lane` (modulo 64) of the workgroup has it.
    pub fn wave_read_lane(&mut self, v: Word, lane: Word) -> R<Word> {
        let u = self.t.u32;
        let idx = self.local_index.ok_or("local index missing")?;
        let base = self.wave_lane_base()?;
        let i = e(self.b.i_add(u, None, base, idx))?;
        let mine = self.scratch_ptr(i)?;
        self.b.store(mine, v, None, []).map_err(|x| format!("{x:?}"))?;
        self.workgroup_barrier()?;
        let k63 = self.u(63);
        let l = e(self.b.bitwise_and(u, None, lane, k63))?;
        let l = e(self.b.i_add(u, None, base, l))?;
        let p = self.scratch_ptr(l)?;
        e(self.b.load(u, None, p, None, []))
    }

    /// Wave mode: `v` of the first active invocation (lane 0's if none is).
    pub fn wave_read_first(&mut self, v: Word) -> R<Word> {
        let u = self.t.u32;
        let idx = self.local_index.ok_or("local index missing")?;
        let act = self.active()?;
        let [_, first, ..] = self.wave_slots()?;
        let base = self.wave_lane_base()?;
        let i = e(self.b.i_add(u, None, base, idx))?;
        let mine = self.scratch_ptr(i)?;
        self.b.store(mine, v, None, []).map_err(|x| format!("{x:?}"))?;
        let k64 = self.u(64);
        let cand = e(self.b.select(u, None, act, idx, k64))?;
        let scope = self.u(spirv::Scope::Workgroup as u32);
        let relaxed = self.u(0);
        e(self.b.atomic_u_min(u, None, first, scope, relaxed, cand))?;
        self.workgroup_barrier()?;
        let f = e(self.b.load(u, None, first, None, []))?;
        let none = e(self.b.i_equal(self.t.bool_, None, f, k64))?;
        let zero = self.u(0);
        let f = e(self.b.select(u, None, none, zero, f))?;
        let f = e(self.b.i_add(u, None, base, f))?;
        let p = self.scratch_ptr(f)?;
        e(self.b.load(u, None, p, None, []))
    }

    /// Wave mode: a workgroup barrier before an LDS access (`kind` 0 read,
    /// 1 write, 2 atomic) that conflicts with one since the last barrier.
    pub fn lds_sync(&mut self, kind: usize) -> R<()> {
        if !self.wave {
            return Ok(());
        }
        let [r, w, a] = self.lds_since;
        let conflict = match kind {
            0 => w || a,
            1 => r || w || a,
            _ => r || w,
        };
        if conflict {
            self.workgroup_barrier()?;
        }
        self.lds_since[kind.min(2)] = true;
        Ok(())
    }

    /// This invocation's index in its subgroup (for cross-lane operations).
    pub fn subgroup_lane(&mut self) -> R<Word> {
        self.b.capability(Capability::GroupNonUniform);
        let var = match self.sg_lane_var {
            Some(v) => v,
            None => {
                let v = self.input(self.t.u32, Some(BuiltIn::SubgroupLocalInvocationId), None);
                if self.spec.stage == Stage::Fragment {
                    self.b.decorate(v, Decoration::Flat, []);
                }
                self.sg_lane_var = Some(v);
                v
            }
        };
        e(self.b.load(self.t.u32, None, var, None, []))
    }

    fn input(&mut self, ty: Word, builtin: Option<BuiltIn>, location: Option<u32>) -> Word {
        let pt = self.b.type_pointer(None, StorageClass::Input, ty);
        let v = self.global_var(pt, StorageClass::Input);
        if let Some(bi) = builtin {
            self.b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(bi)]);
        }
        if let Some(l) = location {
            self.b.decorate(v, Decoration::Location, [Operand::LiteralBit32(l)]);
        }
        self.interface.push(v);
        v
    }

    /// A float[n] output decorated `bi`, every element set to 1.0 (inside):
    /// a distance export that is not reached must not clip.
    fn dist_array(&mut self, n: u32, bi: BuiltIn) -> R<Word> {
        let len = self.u(n);
        let arr = self.b.type_array(self.t.f32, len);
        let v = self.output(arr, Some(bi), None);
        let one = self.f(1.0);
        for i in 0..n {
            let idx = self.u(i);
            let p = e(self.b.access_chain(self.t.out_f32, None, v, [idx]))?;
            self.b.store(p, one, None, []).map_err(|x| format!("{x:?}"))?;
        }
        Ok(v)
    }

    fn output(&mut self, ty: Word, builtin: Option<BuiltIn>, location: Option<u32>) -> Word {
        let pt = self.b.type_pointer(None, StorageClass::Output, ty);
        let v = self.global_var(pt, StorageClass::Output);
        if let Some(bi) = builtin {
            self.b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(bi)]);
        }
        if let Some(l) = location {
            self.b.decorate(v, Decoration::Location, [Operand::LiteralBit32(l)]);
        }
        self.interface.push(v);
        v
    }
}

/// Inlines a fetch subroutine at the `s_swappc_b64` of a vertex shader.
pub fn inline_fetch(main: &[Inst], fetch: &[Inst]) -> Vec<Inst> {
    let mut out = Vec::with_capacity(main.len() + fetch.len());
    for ins in main {
        if ins.enc == Enc::Sop1 && ins.op == 33 {
            for f in fetch {
                if f.enc == Enc::Sop1 && f.op == 32 {
                    continue; // s_setpc_b64 return
                }
                let mut g = *f;
                g.pc = f.pc + 0x10_0000; // separate pc space for fetch code
                out.push(g);
            }
        } else {
            out.push(*ins);
        }
    }
    out
}

/// Splits the program into basic blocks: returns block start pcs.
fn block_starts(code: &[Inst]) -> BTreeSet<u32> {
    let mut s = BTreeSet::new();
    s.insert(code[0].pc);
    for (i, ins) in code.iter().enumerate() {
        if let Some(t) = ins.branch_target() {
            s.insert(t);
            if let Some(n) = code.get(i + 1) {
                s.insert(n.pc);
            }
        }
        if ins.is_endpgm() {
            if let Some(n) = code.get(i + 1) {
                s.insert(n.pc);
            }
        }
    }
    s
}

/// The instructions (indices into `code`) of each block in `starts` order: a
/// block runs in program order from its start to the next start, so an
/// inlined fetch subroutine, which keeps its own pc space (`inline_fetch`),
/// belongs to the block holding its call site.
fn block_ranges(code: &[Inst], starts: &BTreeSet<u32>) -> Vec<std::ops::Range<usize>> {
    let index: HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.pc, k)).collect();
    starts
        .iter()
        .map(|s| {
            let first = index.get(s).copied().unwrap_or(code.len());
            let end = (first + 1..code.len()).find(|&k| starts.contains(&code[k].pc)).unwrap_or(code.len());
            first..end.max(first)
        })
        .collect()
}

/// Pixel shader attributes that must be read per vertex (with barycentrics):
/// `v_interp_mov_f32` of P10/P20, or of P0 for an interpolated attribute
/// (P0 is vertex 0's value, not the interpolated one). Their `v_interp_p1/p2`
/// interpolate from the vertices with the I/J the shader passes.
fn pervertex_attrs(code: &[Inst], spec: &Spec) -> BTreeSet<u32> {
    if spec.stage != Stage::Fragment || !spec.barycentric {
        return BTreeSet::new();
    }
    code.iter()
        .filter(|i| i.enc == Enc::Vintrp && i.op == 2)
        .filter(|i| {
            let pi = spec.ps_inputs.get(i.interp_attr() as usize);
            pi.is_some_and(|pi| pi.default.is_none()) && (i.interp_vsrc() != 2 || pi.is_some_and(|pi| !pi.flat))
        })
        .map(|i| i.interp_attr())
        .collect()
}

/// Whether the program runs in wave mode (see `Spec::wave_mode`): a compute
/// workgroup of at most one wave whose lanes share data. Programs that walk
/// lane masks (s_ff1 over a v_cmp ballot, s_bcnt, v_mbcnt, ...) stay per-lane:
/// masks hold only each invocation's own bit, and a workgroup-uniform loop
/// over such a mask ran with garbage items until the GPU timed out
/// (cs 0x105fd07700, run 20261011-105139).
/// Whether wave mode can run `code`: a compute program of one wave (<= 64
/// lanes) without lane masks walked by scalar instructions or read as data
/// (`v_mbcnt` of an all-ones mask, the lane index, aside: see below).
fn wave_capable(code: &[Inst], spec: &Spec) -> bool {
    let [x, y, z] = spec.cs_local_size;
    if !(spec.stage == Stage::Compute && spec.tess.role == TessRole::None && x.max(1) * y.max(1) * z.max(1) <= 64) {
        return false;
    }
    code.iter().filter(|i| i.enc != Enc::Ds).all(|i| {
        let n = i.name();
        // v_mbcnt of an all-ones mask (inline -1 or literal) is the lane
        // index, the same in both modes (`lane_masks`). The temporal
        // resolve (cs 0x105fca2900 in run 20261012-060312: 8x8 groups, a
        // 10x10 tile in LDS, the last 36 pixels written by lanes 0-35 in a
        // second step, no barrier) uses it for per-lane scratch slots; kept
        // per-lane for that, lanes 43-63 read their own pixel before it was
        // written (dark dashes in the last 21 pixels of tiles).
        let lane_id = spec.wave_mbcnt && n.starts_with("v_mbcnt") && (i.src(0) == 193 || (i.src(0) == 255 && i.lit == Some(u32::MAX)));
        lane_id || !["s_ff0", "s_ff1", "s_flbit", "s_bcnt", "s_bitset", "v_mbcnt", "s_quadmask", "s_wqm"].iter().any(|p| n.starts_with(p))
    })
}

fn wave_mode_needed(code: &[Inst], spec: &Spec) -> bool {
    let [x, y, z] = spec.cs_local_size;
    if !(spec.stage == Stage::Compute && spec.tess.role == TessRole::None && x.max(1) * y.max(1) * z.max(1) <= 64) {
        return false;
    }
    if workgroup_ballots(code, spec) {
        return true;
    }
    if spec.wave_mode == 0 {
        return false;
    }
    let mut shares = false;
    for i in code {
        if i.enc == Enc::Ds && !i.ds_gds() {
            shares = true;
            continue;
        }
        if spec.wave_mode < 2 && (i.name() == "s_barrier" || i.branch_target().is_some_and(|t| t <= i.pc)) {
            return false;
        }
        // (v_readlane / v_readfirstlane alone do not select wave mode: five
        // shaders that only scalarized a value with v_readfirstlane were
        // followed by a lost device in run 20261011-110038; per-lane they
        // worked. In wave mode they still go through the scratch.)
    }
    shares && wave_capable(code, spec)
}

/// VALU opcodes (VOP3 numbering) whose first source reads a lane mask as
/// data: v_mov_b32, v_bcnt_u32_b32, v_mbcnt_lo/hi_u32_b32.
const MASK_DATA_READERS: [u16; 4] = [0x181, 0x122, 0x123, 0x124];

/// SGPR pairs (bases) written by compares (VCC for VOPC, SDST for VOP3
/// compares) and read as data by `MASK_DATA_READERS` (either half) while
/// they hold the compare's mask, in program order (the translation itself
/// tracks this exactly per path: `T::ballot_valid`).
fn mask_data_regs(code: &[Inst]) -> BTreeSet<u32> {
    let mut live = BTreeSet::new();
    let mut regs = BTreeSet::new();
    let kill = |live: &mut BTreeSet<u32>, first: u32, n: u32| {
        for r in first..first + n {
            live.remove(&r);
            live.remove(&r.wrapping_sub(1));
        }
    };
    for ins in code {
        if matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3) && ins.vop3_equiv().is_some_and(|o| MASK_DATA_READERS.contains(&o)) {
            let s = ins.src(0) as u32;
            if live.contains(&s) {
                regs.insert(s);
            }
            if s > 0 && live.contains(&(s - 1)) {
                regs.insert(s - 1);
            }
        }
        let cmp = match ins.enc {
            Enc::Vopc => Some(crate::OP_VCC_LO as u32),
            Enc::Vop3 if ins.op < 0x100 => Some(ins.vdst() as u32),
            _ => None,
        };
        if let Some(d) = cmp {
            kill(&mut live, d, 2);
            live.insert(d);
        } else if let Some((first, n)) = sgpr_writes(ins) {
            kill(&mut live, first, n);
        }
    }
    regs
}

/// SGPRs an instruction other than a compare writes (first, count): scalar
/// destinations, scalar loads, VALU carry-outs and lane reads (an
/// approximation for `mask_data_regs`: 64-bit sources count as 64-bit
/// destinations).
fn sgpr_writes(ins: &Inst) -> Option<(u32, u32)> {
    let d = ins.sdst() as u32;
    match ins.enc {
        Enc::Sop1 | Enc::Sop2 => Some((d, if crate::sop_is_64(ins.enc, ins.op) { 2 } else { 1 })),
        // (s_movk, s_cmovk, s_addk, s_mulk, s_getreg; s_cmpk / s_setreg write none)
        Enc::Sopk if matches!(ins.op, 0 | 2 | 14 | 15 | 17) => Some((d, 1)),
        Enc::Smrd => Some((d, match ins.op & 7 {
            0 => 1,
            1 => 2,
            2 => 4,
            3 => 8,
            4 => 16,
            _ => 2,
        })),
        // VOP2 carry ops write VCC, VOP3b ones their SDST.
        Enc::Vop2 if (0x25..=0x2A).contains(&ins.op) => Some((crate::OP_VCC_LO as u32, 2)),
        Enc::Vop3 if ins.is_vop3b() => Some((d, 2)),
        // v_readlane_b32 / v_readfirstlane_b32: an SGPR in the VDST field.
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 if matches!(ins.vop3_equiv(), Some(0x101 | 0x182)) => Some((ins.vdst() as u32, 1)),
        _ => None,
    }
}

/// Whether the program keeps compare masks read as data as workgroup
/// ballots in wave mode (`Spec::wave_ballot`): a one-wave workgroup wider
/// than a host subgroup, reading such masks, and not walking masks with
/// scalar instructions or reading EXEC as data (those still see per-lane
/// masks, which a workgroup-uniform program would misread).
fn workgroup_ballots(code: &[Inst], spec: &Spec) -> bool {
    let n: u32 = spec.cs_local_size.iter().map(|&d| d.max(1)).product();
    if !(spec.wave_ballot && spec.stage == Stage::Compute && spec.tess.role == TessRole::None && n <= 64 && n > spec.subgroup_size) {
        return false;
    }
    let exec = [crate::OP_EXEC_LO as u16, crate::OP_EXEC_LO as u16 + 1];
    let walks = code.iter().any(|i| {
        let n = i.name();
        ["s_ff0", "s_ff1", "s_flbit", "s_bcnt", "s_bitset", "s_quadmask", "s_wqm"].iter().any(|p| n.starts_with(p))
            || (matches!(i.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3) && i.vop3_equiv().is_some_and(|o| MASK_DATA_READERS.contains(&o)) && exec.contains(&i.src(0)))
    });
    !walks && !mask_data_regs(code).is_empty()
}

/// The control flow `translate` would give `code` with structured control
/// flow on, for offline surveys of dumped programs (`examples/cfgsurvey.rs`):
/// "straight", "structured ..." or "ballots" (a compute program reading
/// compare masks as data keeps the dispatcher when it runs as a wave), else
/// the planner's refusal.
pub fn plan_survey(code: &[Inst]) -> Result<String, String> {
    let starts = block_starts(code);
    if starts.len() <= 1 {
        return Ok("straight".into());
    }
    let ranges = block_ranges(code, &starts);
    let p = cfg::plan(code, &starts, &ranges)?;
    let ballots = if mask_data_regs(code).is_empty() { "" } else { ", ballots" };
    Ok(format!("structured: {} blocks, {} loops, {} ifs{ballots}", p.blocks, p.loops, p.ifs))
}

/// Loop iterations an invocation may run before its loops are left (a safety
/// net: a branch decided wrongly for a whole workgroup in wave mode, or a loop
/// bound or list read from data the title has not written yet, must not hold
/// the GPU until the driver resets it; legitimate loops run far fewer: none
/// reached it in a survey of every area with `tune loop_mark`). At ~300 ns an
/// iteration with a dependent load, ~2 us with atomics: 20-130 ms. It bounds one
/// invocation, and a dispatch's waves run in turns: a big dispatch whose waves
/// all run to it takes many times that: short of the driver's two seconds only
/// with a cap this low (2^20 with atomics: ~2 s for a single wave).
pub const LOOP_CAP: u32 = 1 << 16;
/// Whether `ins` may write EXEC (conservatively: any scalar destination
/// field naming exec_lo/exec_hi counts, also where the encoding has none).
pub fn may_write_exec(ins: &Inst) -> bool {
    let exec_dst = |r: u16| r == crate::OP_EXEC_LO || r == crate::OP_EXEC_LO + 1;
    match ins.enc {
        // (SOP1 36..=43: s_*_saveexec_b64.)
        Enc::Sop1 => (36..=43).contains(&ins.op) || exec_dst(ins.sdst()),
        Enc::Sop2 | Enc::Sopk | Enc::Smrd => exec_dst(ins.sdst()),
        // v_cmpx_* (odd high nibble).
        Enc::Vopc => (ins.op >> 4) & 1 == 1,
        // VOPC in VOP3 form, VOP3b carry-outs, v_readlane into exec.
        Enc::Vop3 => (ins.op < 0x100 && (ins.op >> 4) & 1 == 1) || exec_dst(ins.sdst()) || exec_dst(ins.vdst()),
        // v_readfirstlane / v_readlane name an SGPR destination.
        Enc::Vop1 | Enc::Vop2 => exec_dst(ins.vdst()),
        _ => false,
    }
}

pub fn translate(code: &[Inst], plan: &Plan, spec: &Spec) -> R<Output> {
    let (out, want) = translate_as(code, plan, spec, false)?;
    if !(want.wanted && spec.wave_loops) {
        return Ok(out);
    }
    match translate_as(code, plan, spec, true) {
        Ok((mut w, _)) => {
            let lds = out.warnings.iter().find(|w| w.contains("LDS read/write switch")).cloned();
            let why = lds.unwrap_or_else(|| format!("{} v_readlane of other lanes", want.cross_lane_reads));
            w.warnings.push(format!("in wave mode (per-lane: {why})"));
            Ok(w)
        }
        Err(e) => {
            let mut out = out;
            out.warnings.push(format!("wave mode failed, kept per-lane: {e}"));
            Ok(out)
        }
    }
}

/// `translate`, in wave mode when `force_wave` or `wave_mode_needed`; also
/// whether wave mode is wanted (see `Spec::wave_loops`).
fn translate_as(code: &[Inst], plan: &Plan, spec: &Spec, force_wave: bool) -> R<(Output, WaveWant)> {
    if code.is_empty() {
        return Err("empty program".into());
    }
    let wave = force_wave || wave_mode_needed(code, spec);
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    // SOTC_SPIRV_NONCE=<text> (measurements): every module differs from the
    // driver's cached ones, so pipelines compile afresh.
    if let Ok(n) = std::env::var("SOTC_SPIRV_NONCE") {
        b.source_extension(format!("sotc-nonce-{n}"));
    }
    b.capability(Capability::ImageQuery);
    b.capability(Capability::StorageImageWriteWithoutFormat);
    b.capability(Capability::StorageImageReadWithoutFormat);
    b.capability(Capability::Int64);
    b.capability(Capability::Sampled1D);
    b.capability(Capability::Image1D);
    b.capability(Capability::SampledCubeArray);
    b.capability(Capability::ImageCubeArray);
    // Texel offsets are register values (not constants) in GCN sample instructions.
    b.capability(Capability::ImageGatherExtended);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let u64t = b.type_int(64, 0);
    let v2f = b.type_vector(f32t, 2);
    let v3f = b.type_vector(f32t, 3);
    let v4f = b.type_vector(f32t, 4);
    let v2u = b.type_vector(u32t, 2);
    let v3u = b.type_vector(u32t, 3);
    let v4u = b.type_vector(u32t, 4);
    let v2i = b.type_vector(i32t, 2);
    let v3i = b.type_vector(i32t, 3);
    let v4i = b.type_vector(i32t, 4);
    let t = Types {
        void,
        bool_,
        u32: u32t,
        i32: i32t,
        f32: f32t,
        u64: u64t,
        v2f,
        v3f,
        v4f,
        v2u,
        v3u,
        v4u,
        v2i,
        v3i,
        v4i,
        fn_u32: b.type_pointer(None, StorageClass::Function, u32t),
        fn_bool: b.type_pointer(None, StorageClass::Function, bool_),
        sb_u32: b.type_pointer(None, StorageClass::StorageBuffer, u32t),
        in_u32: b.type_pointer(None, StorageClass::Input, u32t),
        in_f32: b.type_pointer(None, StorageClass::Input, f32t),
        in_v4f: b.type_pointer(None, StorageClass::Input, v4f),
        in_v3u: b.type_pointer(None, StorageClass::Input, v3u),
        in_bool: b.type_pointer(None, StorageClass::Input, bool_),
        out_v4f: b.type_pointer(None, StorageClass::Output, v4f),
        out_f32: b.type_pointer(None, StorageClass::Output, f32t),
    };
    let sampler_ty = b.type_sampler();
    let mut tr = T {
        b,
        t,
        glsl,
        spec,
        plan,
        sgpr: Vec::new(),
        vgpr: Vec::new(),
        scc: 0,
        consts: HashMap::default(),
        interface: Vec::new(),
        sgpr_data: 0,
        sgpr_base: None,
        load_offsets: load_offsets(plan),
        buffers: HashMap::default(),
        images: HashMap::default(),
        samplers: HashMap::default(),
        sampler_ty,
        bindings: Vec::new(),
        next_binding: 0,
        out_pos: None,
        out_params: HashMap::default(),
        out_mrt: HashMap::default(),
        out_depth: None,
        in_attrs: HashMap::default(),
        pervertex: pervertex_attrs(code, spec),
        bary: [None, None],
        frag_coord: None,
        lds: None,
        loop_mark_var: None,
        lds_len: 0,
        local_index: None,
        wg_id: None,
        dbg_header: None,
        wave,
        wave_pad: wave && spec.cs_local_size.iter().map(|&d| d.max(1)).product::<u32>() < 64,
        // (Whole 64-invocation waves only: padded ones start with lanes off.)
        uniform_rfl: if wave && spec.uniform_lanes && spec.cs_local_size.iter().map(|&d| d.max(1)).product::<u32>() == 64 { uniform::uniform_readfirstlanes(code) } else { Default::default() },
        wave_scratch: None,
        wave_seq: None,
        wave_lane_seq: None,
        lds_since: [true; 3],
        lockstep: false,
        lds_phase: 0,
        cf_depth: 0,
        lds_hazards_nested: 0,
        loop_ctr: None,
        cross_lane_reads: 0,
        ballot_regs: BTreeSet::new(),
        ballot_vars: HashMap::default(),
        ballot_hi_vars: HashMap::default(),
        ballot_wg: false,
        ballot_valid: BTreeSet::new(),
        in_write_mask: false,
        lane_lds: None,
        lds_base: None,
        gds: None,
        dirty: None,
        dirty_res: HashMap::default(),
        dirty_pend: HashMap::default(),
        lane_id: None,
        sg_lane_var: None,
        lane_slots: HashMap::default(),
        active_cache: None,
        reg_cache: HashMap::default(),
        cast_cache: HashMap::default(),
        known_ty: HashMap::default(),
        cache_blk: None,
        cached: spec.reg_cache,
        buf_bias: HashMap::default(),
        warnings: Vec::new(),
        params: 0,
        mrt_mask: 0,
        pos_exports: 0,
        pos_ignored: 0,
        dist: if spec.stage == Stage::Vertex { dist_layout(spec.vs_out_cntl) } else { DistLayout::default() },
        out_clip: None,
        out_cull: None,
        dbg_out: None,
        pc_var: 0,
        exit_block: None,
        kill_used: false,
        exec_written: code.iter().any(may_write_exec),
        // (another port's wave-synchronous translation is not used here: our wave
        // mode covers those programs.)
        wave_sync: false,
        sb_struct: None,
        dbg_vars: Vec::new(),
    };
    if tr.wave {
        tr.warn(if workgroup_ballots(code, spec) { "wave mode (one-wave workgroup reading lane masks as data)" } else { "wave mode (one-wave workgroup sharing data between lanes)" }.into());
    }
    if spec.barycentric && spec.stage == Stage::Fragment && (!tr.pervertex.is_empty() || spec.ps_input_addr & 0x77 != 0) {
        tr.b.capability(Capability::FragmentBarycentricKHR);
        tr.b.extension("SPV_KHR_fragment_shader_barycentric");
    }
    // SGPR data buffer (binding base + 0).
    let sd = tr.sb_var(true);
    let bnd = tr.alloc_binding(BindingKind::SgprData);
    tr.decorate_binding(sd, bnd);
    tr.sgpr_data = sd;
    if code.iter().any(|i| i.enc == Enc::Ds && i.ds_gds()) {
        let v = tr.sb_var(false);
        let bnd = tr.alloc_binding(BindingKind::Gds);
        tr.decorate_binding(v, bnd);
        tr.gds = Some(v);
    }
    // Resource bindings in plan order.
    for (i, r) in plan.resources.iter().enumerate() {
        match (r.kind, spec.resources.get(i)) {
            (ResKind::Buffer, _) => {
                let v = tr.sb_var(!r.written);
                let bnd = tr.alloc_binding(BindingKind::Buffer(i));
                tr.decorate_binding(v, bnd);
                tr.buffers.insert(i, v);
            }
            (ResKind::Image, Some(ResSpec::Image { dim, class })) => {
                let (dim, class) = (*dim, *class);
                let sampled_ty = match class {
                    NumClass::Float => tr.t.f32,
                    NumClass::Sint => tr.t.i32,
                    NumClass::Uint => tr.t.u32,
                };
                // 1D images are 2D images of height 1 on the host (so they can
                // alias other images); coordinates get a zero y component.
                let (sd, arrayed) = match dim {
                    ImageDim::D1 => (spirv::Dim::Dim2D, 0),
                    ImageDim::D2 => (spirv::Dim::Dim2D, 0),
                    ImageDim::D3 => (spirv::Dim::Dim3D, 0),
                    ImageDim::Cube => (spirv::Dim::DimCube, 0),
                    ImageDim::D1Array => (spirv::Dim::Dim2D, 1),
                    ImageDim::D2Array => (spirv::Dim::Dim2D, 1),
                    ImageDim::CubeArray => (spirv::Dim::DimCube, 1),
                };
                let storage = r.written;
                let img_ty = tr.b.type_image(sampled_ty, sd, 0, arrayed, 0, if storage { 2 } else { 1 }, spirv::ImageFormat::Unknown, None);
                let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, img_ty);
                let v = tr.global_var(pt, StorageClass::UniformConstant);
                let bnd = tr.alloc_binding(if storage { BindingKind::StorageImage(i) } else { BindingKind::Image(i) });
                tr.decorate_binding(v, bnd);
                tr.images.insert(i, ImageRes { var: v, img_ty, dim, class, storage });
            }
            (ResKind::Sampler, _) => {
                let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, tr.sampler_ty);
                let v = tr.global_var(pt, StorageClass::UniformConstant);
                let bnd = tr.alloc_binding(BindingKind::Sampler(i));
                tr.decorate_binding(v, bnd);
                tr.samplers.insert(i, v);
            }
            (ResKind::Image, _) => return Err(format!("image resource {i} has no specialization")),
        }
    }
    // Page tracking of buffer writes (see `BindingKind::DirtyInfo`).
    if plan.resources.iter().any(|r| r.kind == ResKind::Buffer && r.written) {
        let info = tr.sb_var(true);
        let bnd = tr.alloc_binding(BindingKind::DirtyInfo);
        tr.decorate_binding(info, bnd);
        let bits = tr.sb_var(false);
        let bnd = tr.alloc_binding(BindingKind::DirtyBits);
        tr.decorate_binding(bits, bnd);
        tr.dirty = Some((info, bits));
    }
    if spec.salt != 0 {
        let _ = tr.u(spec.salt);
    }
    // Control flow (planned here: it decides how registers are held).
    let starts = block_starts(code);
    let ranges = block_ranges(code, &starts);
    let n_local: u32 = spec.cs_local_size.iter().map(|&d| d.max(1)).product();
    // (Programs reading compare masks as data track their ballots in program
    // order -- `T::ballot_valid` -- in which both translations visit blocks.
    // Structured, they need maximal reconvergence: the lanes that branched
    // past a construct rejoin the others at its merge, and a ballot there
    // sees every lane. The dispatcher never rejoins them: lanes that skipped
    // ahead reach a ballot in an earlier iteration than the others, so a
    // culling kernel's lane 0 stored only the lanes of its own path.)
    let ballots = spec.wave_ballot && spec.stage == Stage::Compute && (n_local <= spec.subgroup_size || tr.wave) && !mask_data_regs(code).is_empty();
    let cf_plan = (starts.len() > 1 && spec.structured && (!ballots || spec.max_reconverge)).then(|| cfg::plan(code, &starts, &ranges));
    let control_flow = match &cf_plan {
        _ if starts.len() == 1 => ControlFlow::Straight,
        Some(Ok(_)) => ControlFlow::Structured,
        _ => ControlFlow::Dispatcher,
    };
    if let Some(Err(why)) = &cf_plan {
        tr.warn(format!("control flow kept as a dispatcher loop: {why}"));
    }
    tr.lockstep = spec.lds_lockstep && spec.stage == Stage::Compute && spec.tess.role == TessRole::None && !tr.wave && control_flow != ControlFlow::Dispatcher;
    // Function.
    let fn_ty = tr.b.type_function(void, []);
    let func = e(tr.b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty))?;
    e(tr.b.begin_block(None))?;
    for _ in 0..128 {
        let v = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None);
        tr.sgpr.push(v);
    }
    for _ in 0..256 {
        let v = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None);
        tr.vgpr.push(v);
    }
    tr.scc = tr.b.variable(tr.t.fn_bool, None, StorageClass::Function, None);
    tr.pc_var = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None);
    let lds_i = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None);
    // (Function variables belong in the first block: rspirv places them in
    // the current one, and `zero_lds` below opens new blocks.)
    if tr.wave {
        tr.wave_seq = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None));
        tr.wave_lane_seq = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None));
    }
    let zero = tr.u(0);
    tr.loop_ctr = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(zero)));
    if spec.wave_ballot && spec.stage == Stage::Compute && (n_local <= spec.subgroup_size || tr.wave) {
        // Subgroup ballots within one host subgroup, workgroup ballots (wave
        // mode) beyond it.
        tr.ballot_wg = n_local > spec.subgroup_size;
        for r in mask_data_regs(code) {
            tr.ballot_regs.insert(r);
            let v = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None);
            tr.ballot_vars.insert(r, v);
            // (The high word: lanes 32-63, a workgroup ballot's or -- one
            // 64-wide host subgroup, AMD's -- the subgroup ballot's second
            // word.)
            if tr.ballot_wg || n_local > 32 {
                let h = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None);
                tr.ballot_hi_vars.insert(r, h);
            }
        }
        if !tr.ballot_regs.is_empty() {
            let regs: Vec<u32> = tr.ballot_regs.iter().copied().collect();
            tr.warn(if tr.ballot_wg {
                format!("lane masks of s{regs:?} read as data: kept as workgroup ballots (wave mode, {n_local} invocations)")
            } else {
                format!("lane masks of s{regs:?} read as data: kept as subgroup ballots (workgroup in one subgroup)")
            });
        }
    }
    for ins in code {
        if let Some((true, vgpr, lane)) = ins.const_lane_op() {
            if !tr.lane_slots.contains_key(&(vgpr as u32, lane)) {
                let v = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None);
                tr.lane_slots.insert((vgpr as u32, lane), v);
            }
        }
    }
    // (A quiet NaN until the capturing instruction runs with this lane
    // active: pixels that never reach it stand out in the dumps. Nothing is
    // emitted without captures: an extra constant would change every
    // shader's SPIR-V and miss the pipeline cache.)
    if !spec.debug_capture.is_empty() {
        let nan = tr.u(0x7FC0_0000);
        // (The variables first: OpVariable must precede every other
        // instruction of the first block.)
        for _ in 0..spec.debug_capture.len() * 3 {
            let v = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None);
            tr.dbg_vars.push(v);
        }
        for k in 0..tr.dbg_vars.len() {
            let v = tr.dbg_vars[k];
            tr.b.store(v, nan, None, []).map_err(|x| format!("{x:?}"))?;
        }
    }
    // Page marks of written buffers pending in this invocation (word, bits).
    if tr.dirty.is_some() && spec.page_marks == 1 && PROBE_MARKS.with(|s| s.get()) == 0 {
        for (i, r) in plan.resources.iter().enumerate() {
            if r.kind == ResKind::Buffer && r.written {
                let w = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None);
                let b = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None);
                tr.dirty_pend.insert(i, (w, b));
            }
        }
    }
    // Initial state.
    let f = tr.bool_c(false);
    tr.set_scc(f)?;
    let one = tr.u(1);
    let zero = tr.u(0);
    let pend: Vec<(Word, Word)> = tr.dirty_pend.values().copied().collect();
    if !pend.is_empty() {
        let none = tr.u(u32::MAX);
        for (w, b) in pend {
            tr.b.store(w, none, None, []).map_err(|x| format!("{x:?}"))?;
            tr.b.store(b, zero, None, []).map_err(|x| format!("{x:?}"))?;
        }
    }
    tr.set_sreg(crate::OP_EXEC_LO as u32, one)?;
    tr.set_sreg(crate::OP_EXEC_HI as u32, zero)?;
    tr.set_sreg(crate::OP_VCC_LO as u32, zero)?;
    tr.set_sreg(crate::OP_VCC_HI as u32, zero)?;
    tr.set_sreg(crate::OP_M0 as u32, zero)?;
    if spec.sgpr_stride != 0 && spec.stage == Stage::Vertex && spec.tess.role == TessRole::None {
        tr.b.capability(Capability::DrawParameters);
        let id = tr.input(tr.t.i32, Some(BuiltIn::DrawIndex), None);
        let v = e(tr.b.load(tr.t.i32, None, id, None, []))?;
        let v = tr.to_u(v)?;
        let stride = tr.u(spec.sgpr_stride);
        tr.sgpr_base = Some(e(tr.b.i_mul(tr.t.u32, None, v, stride))?);
    }
    for i in 0..spec.user_sgprs.min(16) as u32 {
        let v = tr.sgpr_data(i)?;
        tr.set_sreg(i, v)?;
    }
    mem::stage_inputs(&mut tr)?;
    if tr.wave {
        let n = tr.u(T::SCRATCH_DWORDS);
        let arr = tr.b.type_array(tr.t.u32, n);
        let pt = tr.b.type_pointer(None, StorageClass::Workgroup, arr);
        tr.wave_scratch = Some(tr.global_var(pt, StorageClass::Workgroup));
    }
    zero_lds(&mut tr, lds_i)?;
    if tr.wave {
        tr.wave_init()?;
    }
    if spec.debug_pos_store && spec.stage == Stage::Vertex && spec.tess.role == TessRole::None {
        let v = tr.sb_var(false);
        let bnd = tr.alloc_binding(BindingKind::DebugOut);
        tr.decorate_binding(v, bnd);
        // v0 holds the vertex index at entry, v3 the instance index.
        let mut vid = tr.vreg(0)?;
        if spec.debug_vs_instanced {
            let u = tr.t.u32;
            let iid = tr.vreg(3)?;
            let (k63, k6) = (tr.u(63), tr.u(6));
            let lo = e(tr.b.bitwise_and(u, None, vid, k63))?;
            let hi = e(tr.b.shift_left_logical(u, None, iid, k6))?;
            vid = e(tr.b.bitwise_or(u, None, hi, lo))?;
        }
        let max = tr.u(DEBUG_OUT_VERTICES - 1);
        let glsl = tr.glsl;
        let idx = e(tr.b.ext_inst(tr.t.u32, None, glsl, spirv::GlslStd450Op::UMin as u32, [Operand::IdRef(vid), Operand::IdRef(max)]))?;
        tr.dbg_out = Some((v, idx));
    }
    // Compute with captures (`Spec::debug_capture`): DebugOut gets, per
    // invocation (flat global index), its workgroup and local index and the
    // captured registers, stored at exit (`store_cs_captures`).
    if !spec.debug_capture.is_empty() && spec.stage == Stage::Compute && spec.tess.role == TessRole::None {
        if let (Some(w), Some(li)) = (tr.wg_id, tr.local_index) {
            let v = tr.sb_var(false);
            let bnd = tr.alloc_binding(BindingKind::DebugOut);
            tr.decorate_binding(v, bnd);
            let nwg = tr.input(tr.t.v3u, Some(BuiltIn::NumWorkgroups), None);
            let n = e(tr.b.load(tr.t.v3u, None, nwg, None, []))?;
            let u = tr.t.u32;
            let c = |tr: &mut T, x: Word, k: u32| e(tr.b.composite_extract(u, None, x, [k]));
            let (wx, wy, wz) = (c(&mut tr, w, 0)?, c(&mut tr, w, 1)?, c(&mut tr, w, 2)?);
            let (nx, ny) = (c(&mut tr, n, 0)?, c(&mut tr, n, 1)?);
            let zy = e(tr.b.i_mul(u, None, wz, ny))?;
            let zy = e(tr.b.i_add(u, None, zy, wy))?;
            let flat = e(tr.b.i_mul(u, None, zy, nx))?;
            let flat = e(tr.b.i_add(u, None, flat, wx))?;
            let local = if tr.wave_pad { 64 } else { spec.cs_local_size.iter().map(|&d| d.max(1)).product::<u32>() };
            let kl = tr.u(local);
            let gi = e(tr.b.i_mul(u, None, flat, kl))?;
            let gi = e(tr.b.i_add(u, None, gi, li))?;
            let max = tr.u(DEBUG_OUT_VERTICES - 1);
            let glsl = tr.glsl;
            let idx = e(tr.b.ext_inst(u, None, glsl, spirv::GlslStd450Op::UMin as u32, [Operand::IdRef(gi), Operand::IdRef(max)]))?;
            tr.dbg_out = Some((v, idx));
            tr.dbg_header = Some((flat, li));
        }
    }
    if spec.stage == Stage::Vertex {
        let exported = code.iter().filter(|i| i.enc == Enc::Exp).fold(0u64, |m, i| m | 1 << i.exp_target().min(63));
        if tr.dist.vec_target.iter().flatten().any(|&t| exported & (1 << t) != 0) {
            if tr.dist.clip_count > 0 {
                tr.b.capability(Capability::ClipDistance);
                let n = tr.dist.clip_count;
                tr.out_clip = Some(tr.dist_array(n, BuiltIn::ClipDistance)?);
            }
            if tr.dist.cull_count > 0 {
                tr.b.capability(Capability::CullDistance);
                let n = tr.dist.cull_count;
                tr.out_cull = Some(tr.dist_array(n, BuiltIn::CullDistance)?);
            }
        }
    }
    // Page bitmaps of written buffers (`DirtyInfo`), loaded once in the entry block.
    if let Some((info, _)) = tr.dirty {
        let written: Vec<usize> = plan.resources.iter().enumerate().filter(|(_, r)| r.kind == ResKind::Buffer && r.written).map(|(i, _)| i).collect();
        for r in written {
            let mut v = [0; 3];
            for (k, slot) in v.iter_mut().enumerate() {
                let z = tr.u(0);
                let i = tr.u(3 * r as u32 + k as u32);
                let p = e(tr.b.access_chain(tr.t.sb_u32, None, info, [z, i]))?;
                *slot = e(tr.b.load(tr.t.u32, None, p, None, []))?;
            }
            tr.dirty_res.insert(r, (v[0], v[1], v[2]));
        }
    }
    // Buffer binding biases, loaded once in the entry block.
    let bias_base = bias_offset(plan);
    let buffer_res: Vec<usize> = tr.buffers.keys().copied().collect();
    for r in buffer_res {
        let v = tr.sgpr_data(bias_base + r as u32)?;
        tr.buf_bias.insert(r, v);
    }

    // Body.
    match &cf_plan {
        _ if starts.len() == 1 => {
            for ins in code {
                if ins.is_endpgm() {
                    break;
                }
                translate_inst(&mut tr, ins)?;
            }
            program_end(&mut tr)?;
            tr.b.ret().map_err(|x| format!("{x:?}"))?;
        }
        Some(Ok(p)) => cfg::emit(&mut tr, code, &ranges, &p.nodes, None, None)?,
        _ => emit_dispatch_loop(&mut tr, code, &starts)?,
    }
    if tr.lds_hazards_nested > 0 {
        let n = tr.lds_hazards_nested;
        tr.warn(format!("{n} LDS read/write switch(es) inside control flow left without a barrier (wave lockstep assumed)"));
    }
    tr.b.end_function().map_err(|x| format!("{x:?}"))?;

    let model = match spec.stage {
        Stage::Vertex if spec.tess.role == TessRole::Ds => ExecutionModel::TessellationEvaluation,
        Stage::Vertex => ExecutionModel::Vertex,
        Stage::Fragment => ExecutionModel::Fragment,
        Stage::Compute => ExecutionModel::GLCompute,
    };
    let iface = tr.interface.clone();
    tr.b.entry_point(model, func, "main", iface);
    match spec.stage {
        Stage::Fragment => {
            tr.b.execution_mode(func, ExecutionMode::OriginUpperLeft, []);
            if tr.out_depth.is_some() {
                tr.b.execution_mode(func, ExecutionMode::DepthReplacing, []);
            } else if spec.early_tests && plan.resources.iter().any(|r| r.written) {
                // (Only with side effects: without them the tests' order
                // is not observable, and the modules stay as they were.)
                tr.b.execution_mode(func, ExecutionMode::EarlyFragmentTests, []);
            }
        }
        Stage::Compute => {
            let l = spec.cs_local_size;
            if tr.wave_pad {
                tr.b.execution_mode(func, ExecutionMode::LocalSize, [64, 1, 1]);
            } else {
                tr.b.execution_mode(func, ExecutionMode::LocalSize, [l[0].max(1), l[1].max(1), l[2].max(1)]);
            }
        }
        Stage::Vertex if spec.tess.role == TessRole::Ds => {
            // VGT_TF_PARAM: domain, partitioning, output topology.
            let p = spec.tess.tf_param;
            let domain = match p & 3 {
                0 => ExecutionMode::Isolines,
                1 => ExecutionMode::Triangles,
                _ => ExecutionMode::Quads,
            };
            let spacing = match (p >> 2) & 7 {
                2 => ExecutionMode::SpacingFractionalOdd,
                3 => ExecutionMode::SpacingFractionalEven,
                _ => ExecutionMode::SpacingEqual, // integer (and pow2)
            };
            tr.b.execution_mode(func, domain, []);
            tr.b.execution_mode(func, spacing, []);
            match (p >> 5) & 7 {
                0 => tr.b.execution_mode(func, ExecutionMode::PointMode, []),
                3 => tr.b.execution_mode(func, ExecutionMode::VertexOrderCcw, []),
                _ => tr.b.execution_mode(func, ExecutionMode::VertexOrderCw, []),
            }
        }
        Stage::Vertex => {}
    }
    if spec.denorm_flush32 {
        tr.b.extension("SPV_KHR_float_controls");
        tr.b.capability(Capability::DenormFlushToZero);
        tr.b.execution_mode(func, ExecutionMode::DenormFlushToZero, [32]);
    }
    // (Only programs with subgroup operations: the others' results do not
    // depend on convergence, and their modules stay as they were.)
    if spec.max_reconverge && uses_subgroup_ops(tr.b.module_ref()) {
        tr.b.extension("SPV_KHR_maximal_reconvergence");
        tr.b.execution_mode(func, ExecutionMode::MaximallyReconvergesKHR, []);
    }
    let mut module = tr.b.module();
    if spec.stage == Stage::Vertex {
        no_contraction(&mut module);
    }
    let spirv = module.assemble();
    let wave_wanted = !tr.wave && (tr.lds_hazards_nested > 0 || tr.cross_lane_reads > 0) && wave_capable(code, spec);
    let out = Output {
        spirv,
        bindings: tr.bindings,
        params: tr.params,
        mrt_mask: tr.mrt_mask,
        writes_depth: tr.out_depth.is_some(),
        pos_exports: tr.pos_exports,
        pos_ignored: tr.pos_ignored,
        warnings: tr.warnings,
        control_flow,
        wave: tr.wave,
        // (Also subgroup ballots of more than 32 lanes: they hold the whole
        // workgroup only in one 64-wide subgroup.)
        wave64: (tr.lds_hazards_nested > 0 || (!tr.ballot_vars.is_empty() && !tr.ballot_wg && n_local > 32)) && !tr.wave,
    };
    Ok((out, WaveWant { wanted: wave_wanted, cross_lane_reads: tr.cross_lane_reads }))
}

/// Whether a per-lane translation wants wave mode (`translate_as`), and its
/// v_readlane of other lanes (for the log).
struct WaveWant {
    wanted: bool,
    cross_lane_reads: u32,
}

const PC_EXIT: u32 = 0xFFFF_FFFF;

/// Whether the module declares a subgroup (GroupNonUniform*) capability.
fn uses_subgroup_ops(m: &rspirv::dr::Module) -> bool {
    m.capabilities.iter().any(|i| {
        matches!(
            i.operands.first(),
            Some(Operand::Capability(
                Capability::GroupNonUniform
                    | Capability::GroupNonUniformVote
                    | Capability::GroupNonUniformArithmetic
                    | Capability::GroupNonUniformBallot
                    | Capability::GroupNonUniformShuffle
                    | Capability::GroupNonUniformShuffleRelative
                    | Capability::GroupNonUniformClustered
                    | Capability::GroupNonUniformQuad
            ))
        )
    })
}

/// Decorates every float multiply, add and subtract NoContraction: GCN
/// rounds each of v_mul / v_add / v_mad / v_mac (only v_fma fuses), and a
/// driver fusing them differently in two vertex shaders that compute the
/// same position gives depths an ULP apart -- the title's G-buffer pass
/// draws with depth EQUAL against its depth-only pass, so its fragments
/// (G-buffer, material stencil) were lost and nearly nothing got lit.
fn no_contraction(m: &mut rspirv::dr::Module) {
    let mut ids = Vec::new();
    for f in &m.functions {
        for b in &f.blocks {
            for i in &b.instructions {
                if matches!(i.class.opcode, spirv::Op::FMul | spirv::Op::FAdd | spirv::Op::FSub) {
                    ids.extend(i.result_id);
                }
            }
        }
    }
    for id in ids {
        m.annotations.push(rspirv::dr::Instruction::new(spirv::Op::Decorate, None, None, vec![Operand::IdRef(id), Operand::Decoration(Decoration::NoContraction)]));
    }
}

/// Zeroes a compute shader's workgroup LDS at entry (the invocations share
/// the dwords; then a workgroup barrier, in the entry block's uniform control
/// flow). Vulkan workgroup memory starts undefined, and lanes of a GCN wave
/// run here as independent invocations: a lane can read LDS before another
/// lane's initializing write that the hardware's lockstep would have ordered
/// first (cs 0x105fcedd00 reads a light count lane 0 resets; a stale count as
/// the loop bound hung the GPU).
fn zero_lds(tr: &mut T, var: Word) -> R<()> {
    let (Some(lds), None, Some(idx)) = (tr.lds, tr.lds_base, tr.local_index) else { return Ok(()) };
    if tr.lds_len == 0 {
        return Ok(());
    }
    let u = tr.t.u32;
    let [x, y, z] = tr.spec.cs_local_size;
    let stride = tr.u(if tr.wave_pad { 64 } else { (x.max(1) * y.max(1) * z.max(1)).max(1) });
    let n = tr.u(tr.lds_len);
    let zero = tr.u(0);
    tr.b.store(var, idx, None, []).map_err(|x| format!("{x:?}"))?;
    let (header, check, body, cont, merge) = (tr.b.id(), tr.b.id(), tr.b.id(), tr.b.id(), tr.b.id());
    tr.b.branch(header).map_err(|x| format!("{x:?}"))?;
    e(tr.b.begin_block(Some(header)))?;
    tr.b.loop_merge(merge, cont, spirv::LoopControl::NONE, []).map_err(|x| format!("{x:?}"))?;
    tr.b.branch(check).map_err(|x| format!("{x:?}"))?;
    e(tr.b.begin_block(Some(check)))?;
    let i = e(tr.b.load(u, None, var, None, []))?;
    let c = e(tr.b.u_less_than(tr.t.bool_, None, i, n))?;
    tr.b.branch_conditional(c, body, merge, []).map_err(|x| format!("{x:?}"))?;
    e(tr.b.begin_block(Some(body)))?;
    let p_wg = tr.b.type_pointer(None, StorageClass::Workgroup, u);
    let p = e(tr.b.access_chain(p_wg, None, lds, [i]))?;
    tr.b.store(p, zero, None, []).map_err(|x| format!("{x:?}"))?;
    tr.b.branch(cont).map_err(|x| format!("{x:?}"))?;
    e(tr.b.begin_block(Some(cont)))?;
    let i2 = e(tr.b.i_add(u, None, i, stride))?;
    tr.b.store(var, i2, None, []).map_err(|x| format!("{x:?}"))?;
    tr.b.branch(header).map_err(|x| format!("{x:?}"))?;
    e(tr.b.begin_block(Some(merge)))?;
    let wg = tr.u(spirv::Scope::Workgroup as u32);
    let sem = tr.u((spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::WORKGROUP_MEMORY).bits());
    tr.b.control_barrier(wg, wg, sem).map_err(|x| format!("{x:?}"))?;
    Ok(())
}


fn emit_dispatch_loop(tr: &mut T, code: &[Inst], starts: &BTreeSet<u32>) -> R<()> {
    let first = code[0].pc;
    let s0 = tr.u(first);
    tr.b.store(tr.pc_var, s0, None, []).map_err(|x| format!("{x:?}"))?;
    let header = tr.b.id();
    let dispatch = tr.b.id();
    let sw_merge = tr.b.id();
    let cont = tr.b.id();
    let exit = tr.b.id();
    tr.exit_block = Some(exit);
    tr.b.branch(header).map_err(|x| format!("{x:?}"))?;
    e(tr.b.begin_block(Some(header)))?;
    tr.b.loop_merge(exit, cont, spirv::LoopControl::NONE, []).map_err(|x| format!("{x:?}"))?;
    tr.b.branch(dispatch).map_err(|x| format!("{x:?}"))?;
    e(tr.b.begin_block(Some(dispatch)))?;
    let pc = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
    let block_ids: Vec<(u32, Word)> = starts.iter().map(|&s| (s, tr.b.id())).collect();
    tr.b.selection_merge(sw_merge, spirv::SelectionControl::NONE).map_err(|x| format!("{x:?}"))?;
    let targets: Vec<(Operand, Word)> = block_ids.iter().map(|&(s, id)| (Operand::LiteralBit32(s), id)).collect();
    tr.b.switch(pc, sw_merge, targets).map_err(|x| format!("{x:?}"))?;
    for (&(_, id), range) in block_ids.iter().zip(block_ranges(code, starts)) {
        e(tr.b.begin_block(Some(id)))?;
        // (Wave mode: whatever ran before this block may have touched LDS.)
        tr.lds_since = [true; 3];
        let mut next_pc = PC_EXIT;
        let mut terminated = false;
        for k in range {
            let ins = &code[k];
            next_pc = code.get(k + 1).map(|n| n.pc).unwrap_or(PC_EXIT);
            if ins.is_endpgm() {
                let x = tr.u(PC_EXIT);
                tr.b.store(tr.pc_var, x, None, []).map_err(|x| format!("{x:?}"))?;
                terminated = true;
                break;
            }
            if let Some(target) = ins.branch_target() {
                let fall = next_pc;
                let cond = branch_condition(tr, ins.op)?;
                let tv = tr.u(target);
                let val = match cond {
                    None => tv,
                    Some(c) => {
                        let fv = tr.u(fall);
                        e(tr.b.select(tr.t.u32, None, c, tv, fv))?
                    }
                };
                tr.b.store(tr.pc_var, val, None, []).map_err(|x| format!("{x:?}"))?;
                terminated = true;
                break;
            }
            translate_inst(tr, ins)?;
        }
        if !terminated {
            let x = tr.u(next_pc);
            tr.b.store(tr.pc_var, x, None, []).map_err(|x| format!("{x:?}"))?;
        }
        tr.b.branch(sw_merge).map_err(|x| format!("{x:?}"))?;
    }
    e(tr.b.begin_block(Some(sw_merge)))?;
    tr.b.branch(cont).map_err(|x| format!("{x:?}"))?;
    e(tr.b.begin_block(Some(cont)))?;
    let pc2 = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
    let ex = tr.u(PC_EXIT);
    let mut done = e(tr.b.i_equal(tr.t.bool_, None, pc2, ex))?;
    if let Some(over) = loop_cap_reached(tr)? {
        done = e(tr.b.logical_or(tr.t.bool_, None, done, over))?;
    }
    tr.b.branch_conditional(done, exit, header, []).map_err(|x| format!("{x:?}"))?;
    e(tr.b.begin_block(Some(exit)))?;
    loop_cap_note(tr)?;
    program_end(tr)?;
    tr.b.ret().map_err(|x| format!("{x:?}"))?;
    Ok(())
}

/// Counts a loop iteration of this invocation; true once `LOOP_CAP` is
/// passed (in wave mode the same in every invocation: its branches are decided
/// for the workgroup).
pub(crate) fn loop_cap_reached(tr: &mut T) -> R<Option<Word>> {
    let Some(ctr) = tr.loop_ctr else { return Ok(None) };
    let u = tr.t.u32;
    let n = e(tr.b.load(u, None, ctr, None, []))?;
    let one = tr.u(1);
    let n1 = e(tr.b.i_add(u, None, n, one))?;
    tr.b.store(ctr, n1, None, []).map_err(|x| format!("{x:?}"))?;
    let cap = tr.u(LOOP_CAP);
    Ok(Some(e(tr.b.u_greater_than(tr.t.bool_, None, n1, cap))?))
}

/// `Spec::loop_mark`: past the iteration cap, this invocation counts itself
/// and leaves the program's tag (at a loop's exit: its header cannot hold the
/// branch).
pub(crate) fn loop_cap_note(tr: &mut T) -> R<()> {
    let tag = tr.spec.loop_mark;
    let Some(ctr) = tr.loop_ctr.filter(|_| tag != 0) else { return Ok(()) };
    let var = match tr.loop_mark_var {
        Some(v) => v,
        None => {
            let v = tr.sb_var(false);
            let bnd = tr.alloc_binding(BindingKind::LoopMark);
            tr.decorate_binding(v, bnd);
            tr.loop_mark_var = Some(v);
            v
        }
    };
    let u = tr.t.u32;
    let n = e(tr.b.load(u, None, ctr, None, []))?;
    let cap = tr.u(LOOP_CAP);
    let over = e(tr.b.u_greater_than(tr.t.bool_, None, n, cap))?;
    mem::guarded(tr, over, &mut |tr| {
        let (z, one) = (tr.u(0), tr.u(1));
        let scope = tr.u(spirv::Scope::Device as u32);
        let p = e(tr.b.access_chain(tr.t.sb_u32, None, var, [z, z]))?;
        e(tr.b.atomic_i_add(tr.t.u32, None, p, scope, z, one))?;
        let p = e(tr.b.access_chain(tr.t.sb_u32, None, var, [z, one]))?;
        let t = tr.u(tag);
        tr.b.store(p, t, None, []).map_err(|x| format!("{x:?}"))?;
        Ok(())
    })
}

/// The condition under which `s_branch` / `s_cbranch_*` (SOPP `op`) is taken;
/// None when it always is (or the op is unknown).
fn branch_condition(tr: &mut T, op: u16) -> R<Option<Word>> {
    let cond = match op {
        4 => {
            let s = tr.get_scc()?;
            Some(e(tr.b.logical_not(tr.t.bool_, None, s))?)
        }
        5 => Some(tr.get_scc()?),
        6..=9 => {
            let src = if op <= 7 { crate::OP_VCC_LO } else { crate::OP_EXEC_LO };
            let lo = tr.sreg(src as u32)?;
            let hi = tr.sreg(src as u32 + 1)?;
            let o = e(tr.b.bitwise_or(tr.t.u32, None, lo, hi))?;
            let z = tr.u(0);
            let zero = e(tr.b.i_equal(tr.t.bool_, None, o, z))?;
            Some(if op == 6 || op == 8 { zero } else { e(tr.b.logical_not(tr.t.bool_, None, zero))? })
        }
        _ => None,
    };
    // Wave mode: the wave branches as a whole -- on "any lane" for the
    // nonzero conditions, "no lane" for the zero ones; each invocation adds
    // its own lane bit of VCC / EXEC (bit 0 here), not the other bits of its
    // copy of the mask.
    Ok(match cond {
        Some(_) if tr.wave && (6..=9).contains(&op) => {
            let src = if op <= 7 { crate::OP_VCC_LO } else { crate::OP_EXEC_LO };
            let lo = tr.sreg(src as u32)?;
            let one = tr.u(1);
            let bit = e(tr.b.bitwise_and(tr.t.u32, None, lo, one))?;
            let z = tr.u(0);
            let mine = e(tr.b.i_not_equal(tr.t.bool_, None, bit, z))?;
            let a = tr.wave_any(mine)?;
            Some(if op == 6 || op == 8 { e(tr.b.logical_not(tr.t.bool_, None, a))? } else { a })
        }
        Some(c) if tr.wave => {
            if matches!(op, 4 | 6 | 8) {
                let nc = e(tr.b.logical_not(tr.t.bool_, None, c))?;
                let a = tr.wave_any(nc)?;
                Some(e(tr.b.logical_not(tr.t.bool_, None, a))?)
            } else {
                Some(tr.wave_any(c)?)
            }
        }
        other => other,
    })
}

/// Before each return of the program: the page marks still pending
/// (`Spec::page_marks` 1), then compute captures.
fn program_end(tr: &mut T) -> R<()> {
    mem::flush_dirty(tr)?;
    store_cs_captures(tr)
}

/// Compute captures: this invocation's DebugOut entry -- its flat workgroup
/// index, local index and up to four captures of three registers each.
fn store_cs_captures(tr: &mut T) -> R<()> {
    let (Some((buf, idx)), Some((flat, li))) = (tr.dbg_out, tr.dbg_header) else { return Ok(()) };
    let u = tr.t.u32;
    let stride = tr.u(DEBUG_OUT_STRIDE);
    let base = e(tr.b.i_mul(u, None, idx, stride))?;
    let zero = tr.u(0);
    let mut vals = vec![flat, li];
    for c in 0..tr.spec.debug_capture.len().min(4) {
        for k in 0..3 {
            let var = tr.dbg_vars[c * 3 + k];
            vals.push(e(tr.b.load(u, None, var, None, []))?);
        }
    }
    let ptr_ty = tr.b.type_pointer(None, StorageClass::StorageBuffer, u);
    for (k, bits) in vals.into_iter().enumerate() {
        let off = tr.u(k as u32);
        let at = e(tr.b.i_add(u, None, base, off))?;
        let ptr = e(tr.b.access_chain(ptr_ty, None, buf, [zero, at]))?;
        tr.b.store(ptr, bits, None, []).map_err(|x| format!("{x:?}"))?;
    }
    Ok(())
}

fn translate_inst(tr: &mut T, ins: &Inst) -> R<()> {
    translate_inst_inner(tr, ins)?;
    for c in 0..tr.spec.debug_capture.len() {
        let (pc, v, int) = tr.spec.debug_capture[c];
        if ins.pc == pc {
            // Only while this lane is active (EXEC): the value it computes.
            let on = tr.active()?;
            for k in 0..3 {
                let mut x = tr.vreg(v + k)?;
                if int && tr.spec.stage == Stage::Fragment {
                    // Scaled by 1/255: on UNORM8 targets the stored byte equals the integer.
                    let f = e(tr.b.convert_u_to_f(tr.t.f32, None, x))?;
                    let k = tr.f(1.0 / 255.0);
                    let f = e(tr.b.f_mul(tr.t.f32, None, f, k))?;
                    x = e(tr.b.bitcast(tr.t.u32, None, f))?;
                }
                let var = tr.dbg_vars[c * 3 + k as usize];
                let old = e(tr.b.load(tr.t.u32, None, var, None, []))?;
                let x = e(tr.b.select(tr.t.u32, None, on, x, old))?;
                tr.b.store(var, x, None, []).map_err(|x| format!("{x:?}"))?;
            }
        }
    }
    Ok(())
}

fn translate_inst_inner(tr: &mut T, ins: &Inst) -> R<()> {
    match ins.enc {
        Enc::Sop2 | Enc::Sop1 | Enc::Sopc | Enc::Sopk | Enc::Sopp => alu::scalar(tr, ins),
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 => alu::vector(tr, ins),
        Enc::Smrd => mem::smrd(tr, ins),
        Enc::Vintrp => mem::interp(tr, ins),
        Enc::Mubuf | Enc::Mtbuf => mem::buffer(tr, ins),
        Enc::Mimg => mem::image(tr, ins),
        Enc::Exp => mem::export(tr, ins),
        Enc::Ds => mem::ds(tr, ins),
        Enc::Flat => {
            tr.warn(format!("{:#x}: FLAT instructions unsupported", ins.pc));
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_distance_layout() {
        // another port's vertex shaders: CCDIST0 vector, clip distances 0 and 1.
        let l = dist_layout(0x0040_0003);
        assert_eq!(l.vec_target, [Some(13), None]);
        assert_eq!((l.clip[0], l.clip[1], l.clip[2]), (Some(0), Some(1), None));
        assert_eq!((l.clip_count, l.cull_count, l.misc_target), (2, 0, None));
        // Misc vector first, then both distance vectors; clip 0 and 5, cull 6.
        let l = dist_layout((1 << 21) | (1 << 22) | (1 << 23) | 0x21 | (0x40 << 8));
        assert_eq!((l.misc_target, l.vec_target), (Some(13), [Some(14), Some(15)]));
        assert_eq!((l.clip[0], l.clip[5], l.cull[6]), (Some(0), Some(1), Some(0)));
        assert_eq!((l.clip_count, l.cull_count), (2, 1));
        // Enables without their vector have no source.
        assert_eq!(dist_layout(0x3).clip_count, 0);
    }

    fn vertex_spec(vs_out_cntl: u32) -> Spec {
        Spec {
            stage: Stage::Vertex,
            user_sgprs: 0,
            vs_vgpr_comp_cnt: 0,
            vs_step_rates: [1, 1],
            vs_out_cntl,
            denorm_flush32: false,
            debug_pos_store: false,
            loop_mark: 0,
            debug_vs_instanced: false,
            tess: TessSpec::default(),
            ps_input_addr: 0,
            ps_inputs: Vec::new(),
            barycentric: false,
            pos_w_clip: true,
            wave_mode: 0,
            wave_ballot: false,
            subgroup_size: 0,
            max_reconverge: false,
            early_tests: false,
            mrt: [MrtSpec::default(); 8],
            cs_local_size: [1, 1, 1],
            cs_rsrc2: 0,
            resources: Vec::new(),
            buffer_strides: Vec::new(),
            binding_base: 0,
            debug_capture: Vec::new(),
            debug_invert: Vec::new(),
            wave_mbcnt: true,
            structured: true,
            lds_lockstep: true,
            salt: 0,
            wave_loops: false,
            reg_cache: true,
            gpu_data_loads: false,
            uniform_lanes: true,
            sgpr_stride: 0,
            uv_remap: None,
            page_marks: 1,
            store_changed: false,
            lod_bias: 0,
        }
    }

    #[test]
    fn vertex_shader_exports_clip_distances() {
        // exp pos0 v0..v3; exp pos1 v4 v5 v4 v4 done; s_endpgm
        let exp = |tgt: u32, done: bool, v: [u32; 4]| [0xF800_000F | (u32::from(done) << 11) | (tgt << 4), v[0] | v[1] << 8 | v[2] << 16 | v[3] << 24];
        let mut words = Vec::new();
        words.extend(exp(12, false, [0, 1, 2, 3]));
        words.extend(exp(13, true, [4, 5, 4, 4]));
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let builtins = |spirv: &[u32]| -> Vec<BuiltIn> {
            let m = rspirv::dr::load_words(spirv).unwrap();
            m.annotations.iter().filter_map(|i| match i.operands.as_slice() {
                [_, Operand::Decoration(Decoration::BuiltIn), Operand::BuiltIn(b)] => Some(*b),
                _ => None,
            }).collect()
        };
        let out = translate(&code, &plan, &vertex_spec(0x0040_0003)).unwrap();
        assert!(builtins(&out.spirv).contains(&BuiltIn::ClipDistance));
        assert_eq!(out.pos_ignored, 0, "{:?}", out.warnings);
        // Without the vector enable the export has no use: no ClipDistance,
        // the export is reported.
        let out = translate(&code, &plan, &vertex_spec(0x3)).unwrap();
        assert!(!builtins(&out.spirv).contains(&BuiltIn::ClipDistance));
        assert_eq!(out.pos_ignored, 0b10);
    }

    #[test]
    fn branchy_program_is_structured() {
        // s_cbranch_scc1 over an s_nop; s_endpgm
        let code = crate::decode_program(&[0xBF85_0001, 0xBF80_0000, 0xBF81_0000]).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let spec = Spec { stage: Stage::Compute, cs_local_size: [64, 1, 1], ..vertex_spec(0) };
        let ops = |out: &Output| -> Vec<spirv::Op> {
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).map(|i| i.class.opcode).collect()
        };
        let out = translate(&code, &plan, &spec).unwrap();
        assert_eq!(out.control_flow, ControlFlow::Structured);
        let o = ops(&out);
        assert!(o.contains(&spirv::Op::SelectionMerge) && !o.contains(&spirv::Op::Switch));
        // Off: the dispatcher, as before.
        let out = translate(&code, &plan, &Spec { structured: false, ..spec.clone() }).unwrap();
        assert_eq!(out.control_flow, ControlFlow::Dispatcher);
        assert!(ops(&out).contains(&spirv::Op::Switch));
    }

    #[test]
    fn lockstep_lds_barrier_before_a_construct() {
        // ds_write_b32 v1, v0; s_cbranch_scc1 over { ds_read_b32 v2, v1;
        // ds_write_b32 v1, v2 }; s_endpgm -- 256 lanes (no wave mode), LDS.
        let code = crate::decode_program(&[0xD834_0000, 0x0000_0001, 0xBF85_0004, 0xD8D8_0000, 0x0200_0001, 0xD834_0000, 0x0000_0201, 0xBF81_0000]).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let spec = |lds_lockstep: bool| Spec { stage: Stage::Compute, cs_local_size: [256, 1, 1], cs_rsrc2: 1 << 15, lds_lockstep, ..vertex_spec(0) };
        let run = |s: &Spec| {
            let out = translate(&code, &plan, s).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let n = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).filter(|i| i.class.opcode == spirv::Op::ControlBarrier).count();
            (n, out.warnings)
        };
        let (on, warn_on) = run(&spec(true));
        let (off, _) = run(&spec(false));
        // The write before the construct is ordered against its accesses by
        // one barrier; the switch inside it is reported, not barriered.
        assert_eq!(on, off + 1);
        assert!(warn_on.iter().any(|w| w.contains("1 LDS read/write switch")), "{warn_on:?}");
    }

    #[test]
    fn lockstep_program_with_a_loop_runs_in_wave_mode() {
        // ds_write_b32 v1, v0; loop: s_cbranch_scc1 over { ds_read_b32 v2,
        // v1; ds_write_b32 v1, v2 }; s_cbranch_scc0 loop; s_endpgm -- 64
        // lanes: a write/read switch inside the loop's branch.
        let code = crate::decode_program(&[0xD834_0000, 0x0000_0001, 0xBF85_0004, 0xD8D8_0000, 0x0200_0001, 0xD834_0000, 0x0000_0201, 0xBF84_FFFA, 0xBF81_0000]).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let spec = |wave_loops: bool| Spec { stage: Stage::Compute, cs_local_size: [64, 1, 1], cs_rsrc2: 1 << 15, wave_mode: 1, lds_lockstep: true, wave_loops, ..vertex_spec(0) };
        let per_lane = translate(&code, &plan, &spec(false)).unwrap();
        assert!(!per_lane.wave);
        assert!(per_lane.warnings.iter().any(|w| w.contains("LDS read/write switch")), "{:?}", per_lane.warnings);
        let out = translate(&code, &plan, &spec(true)).unwrap();
        assert!(out.wave, "{:?}", out.warnings);
        assert!(out.warnings.iter().any(|w| w.starts_with("in wave mode")), "{:?}", out.warnings);
        // The loop counts its iterations against LOOP_CAP.
        let m = rspirv::dr::load_words(&out.spirv).unwrap();
        let ops: Vec<spirv::Op> = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).map(|i| i.class.opcode).collect();
        assert!(ops.contains(&spirv::Op::LoopMerge) && ops.contains(&spirv::Op::UGreaterThan));
    }

    #[test]
    fn readlane_of_the_other_half_runs_in_wave_mode() {
        // loop: v_readlane_b32 s0, v1, 32; s_cbranch_scc0 loop; s_endpgm --
        // 64 lanes, no LDS: lane 32's value is in the other host subgroup.
        let code = crate::decode_program(&[0x0201_4101, 0xBF84_FFFE, 0xBF81_0000]).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let spec = |wave_loops: bool| Spec { stage: Stage::Compute, cs_local_size: [64, 1, 1], cs_rsrc2: 1 << 15, wave_mode: 1, wave_loops, ..vertex_spec(0) };
        assert!(!translate(&code, &plan, &spec(false)).unwrap().wave);
        let out = translate(&code, &plan, &spec(true)).unwrap();
        assert!(out.wave && out.warnings.iter().any(|w| w.contains("1 v_readlane of other lanes")), "{:?}", out.warnings);
    }

    #[test]
    fn lane_index_mbcnt_keeps_wave_mode() {
        // v_mbcnt_lo_u32_b32 v1, <mask>, v0; ds_write_b32 v1, v0; s_endpgm
        let prog = |mask: u32| crate::decode_program(&[(35 << 25) | (1 << 17) | mask, 0xD834_0000, 0x0000_0001, 0xBF81_0000]).unwrap();
        let spec = |wave_mbcnt: bool| Spec { stage: Stage::Compute, cs_local_size: [64, 1, 1], wave_mode: 1, wave_mbcnt, ..vertex_spec(0) };
        // All-ones mask (inline -1): the lane index.
        assert!(wave_mode_needed(&prog(193), &spec(true)));
        assert!(!wave_mode_needed(&prog(193), &spec(false)));
        // A lane mask in s0 read as data stays per-lane.
        assert!(!wave_mode_needed(&prog(0), &spec(true)));
    }

    #[test]
    fn ballots_declare_maximal_reconvergence() {
        // v_cmp_ne_u32 s[0:1], 0, v0; v_mov_b32 v1, s0; s_endpgm -- 32 lanes:
        // the compare's mask is read as data (a subgroup ballot).
        let ballot = crate::decode_program(&[0xD18A_0000, 0x0002_0080, 0x7E02_0200, 0xBF81_0000]).unwrap();
        let plain = crate::decode_program(&[0xBF80_0000, 0xBF81_0000]).unwrap();
        let spec = |max_reconverge: bool| Spec { stage: Stage::Compute, cs_local_size: [32, 1, 1], wave_ballot: true, subgroup_size: 32, max_reconverge, ..vertex_spec(0) };
        let declared = |code: &[Inst], s: &Spec| -> (bool, bool) {
            let plan = crate::analysis::analyze(code, 0, 0);
            let out = translate(code, &plan, s).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let mode = m.execution_modes.iter().any(|i| i.operands.get(1) == Some(&Operand::ExecutionMode(ExecutionMode::MaximallyReconvergesKHR)));
            let ext = m.extensions.iter().any(|i| i.operands.first() == Some(&Operand::LiteralString("SPV_KHR_maximal_reconvergence".into())));
            (mode, ext)
        };
        assert_eq!(declared(&ballot, &spec(true)), (true, true));
        assert_eq!(declared(&ballot, &spec(false)), (false, false));
        // Without subgroup operations the module stays as it was.
        assert_eq!(declared(&plain, &spec(true)), (false, false));
        // s_cbranch_execz over v_mov_b32 v2, v0; then the ballot as above:
        // structured with maximal reconvergence, else the dispatcher.
        let branchy = crate::decode_program(&[0xBF88_0001, 0x7E04_0300, 0xD18A_0000, 0x0002_0080, 0x7E02_0200, 0xBF81_0000]).unwrap();
        let plan = crate::analysis::analyze(&branchy, 0, 0);
        assert_eq!(translate(&branchy, &plan, &spec(true)).unwrap().control_flow, ControlFlow::Structured);
        assert_eq!(translate(&branchy, &plan, &spec(false)).unwrap().control_flow, ControlFlow::Dispatcher);
        assert_eq!(declared(&branchy, &spec(true)), (true, true));
    }

    #[test]
    fn wide_subgroup_ballots_keep_the_high_lanes() {
        // v_cmp_ne_u32 s[0:1], 0, v0; v_mov_b32 v1, s1; s_endpgm -- the
        // compare's high word read as data. In one 64-wide host subgroup
        // (AMD's) it is the ballot's second word: kept as 0, the title's
        // triangle compaction counted only lanes 0-31.
        let code = crate::decode_program(&[0xD18A_0000, 0x0002_0080, 0x7E02_0201, 0xBF81_0000]).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let spec = |lanes: u32, sg: u32| Spec { stage: Stage::Compute, cs_local_size: [lanes, 1, 1], wave_ballot: true, subgroup_size: sg, max_reconverge: true, ..vertex_spec(0) };
        // (A 64-lane subgroup ballot asks for 64-wide subgroups.)
        assert!(translate(&code, &plan, &spec(64, 64)).unwrap().wave64);
        assert!(!translate(&code, &plan, &spec(32, 64)).unwrap().wave64);
        let extracts = |lanes: u32, sg: u32| -> Vec<u32> {
            let out = translate(&code, &plan, &spec(lanes, sg)).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let insts: Vec<&rspirv::dr::Instruction> = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).collect();
            let ballots: Vec<Word> = insts.iter().filter(|i| i.class.opcode == spirv::Op::GroupNonUniformBallot).filter_map(|i| i.result_id).collect();
            let mut words: Vec<u32> = insts
                .iter()
                .filter(|i| i.class.opcode == spirv::Op::CompositeExtract && matches!(i.operands.first(), Some(Operand::IdRef(w)) if ballots.contains(w)))
                .filter_map(|i| match i.operands.get(1) {
                    Some(Operand::LiteralBit32(k)) => Some(*k),
                    _ => None,
                })
                .collect();
            words.sort_unstable();
            words
        };
        assert_eq!(extracts(64, 64), vec![0, 1]);
        // 32 lanes: no lane above 31, the low word only.
        assert_eq!(extracts(32, 32), vec![0]);
        assert_eq!(extracts(32, 64), vec![0]);
        // 64 lanes over 32-wide subgroups (NVIDIA's): workgroup ballots.
        assert_eq!(extracts(64, 32), Vec::<u32>::new());
    }

    #[test]
    fn swizzle_moves_the_addr_vgpr() {
        // v_mov_b32 v5, 7; ds_swizzle_b32 v6, v5, v0, v0 off:0x41f (xor 1);
        // s_endpgm -- the shuffled value is v5 (ADDR), not v0 (DATA0, the
        // thread id: shuffling it turned the title's min/sum reductions
        // into lane indices).
        let code = crate::decode_program(&[0x7E0A_0287, 0xD8D4_041F, 0x0600_0005, 0xBF81_0000]).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let spec = Spec { stage: Stage::Compute, cs_local_size: [32, 1, 1], subgroup_size: 32, ..vertex_spec(0) };
        let out = translate(&code, &plan, &spec).unwrap();
        let m = rspirv::dr::load_words(&out.spirv).unwrap();
        let seven: Vec<Word> = m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::Constant && i.operands.first() == Some(&Operand::LiteralBit32(7))).filter_map(|i| i.result_id).collect();
        let insts: Vec<&rspirv::dr::Instruction> = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).collect();
        let id = |o: Option<&Operand>| match o {
            Some(Operand::IdRef(w)) => Some(*w),
            _ => None,
        };
        // v5's register variable: where the v_mov's result (7 itself -- no
        // instruction writes EXEC, every lane is active -- or a select of 7
        // for the active lanes) is stored.
        let movs: Vec<Word> = insts.iter().filter(|i| i.class.opcode == spirv::Op::Select && i.operands[1..].iter().any(|o| matches!(o, Operand::IdRef(w) if seven.contains(w)))).filter_map(|i| i.result_id).chain(seven.iter().copied()).collect();
        let v5: Vec<Word> = insts.iter().filter(|i| i.class.opcode == spirv::Op::Store && id(i.operands.get(1)).is_some_and(|w| movs.contains(&w))).filter_map(|i| id(i.operands.first())).collect();
        let loads_of_v5: Vec<Word> = insts.iter().filter(|i| i.class.opcode == spirv::Op::Load && id(i.operands.first()).is_some_and(|p| v5.contains(&p))).filter_map(|i| i.result_id).collect();
        let shuffled: Vec<Word> = insts.iter().filter(|i| i.class.opcode == spirv::Op::GroupNonUniformShuffle).filter_map(|i| id(i.operands.get(1))).collect();
        assert_eq!(shuffled.len(), 1, "{shuffled:?}");
        // (A load of v5's variable, or -- `Spec::reg_cache` -- the value the
        // v_mov stored there, forwarded within the block.)
        assert!(loads_of_v5.contains(&shuffled[0]) || movs.contains(&shuffled[0]), "shuffled {shuffled:?}, v5 {v5:?}, its loads {loads_of_v5:?}, sevens {movs:?}");
    }

    #[test]
    fn storing_pixel_shader_tests_early() {
        // buffer_store_dword v0, v1, s[0:3], 0 idxen; s_endpgm -- a pixel
        // shader with a side effect (its V# in user SGPRs 0-3).
        let store = crate::decode_program(&[0xE070_2000, 0x8000_0001, 0xBF81_0000]).unwrap();
        let plain = crate::decode_program(&[0xBF81_0000]).unwrap();
        let spec = |early_tests: bool| Spec { stage: Stage::Fragment, user_sgprs: 4, early_tests, resources: vec![ResSpec::Buffer { dfmt: 4, nfmt: 4, dst_sel: 0 }], buffer_strides: vec![4], ..vertex_spec(0) };
        let early = |code: &[Inst], s: &Spec| -> bool {
            let plan = crate::analysis::analyze(code, s.user_sgprs, 0);
            let out = translate(code, &plan, s).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            m.execution_modes.iter().any(|i| i.operands.get(1) == Some(&Operand::ExecutionMode(ExecutionMode::EarlyFragmentTests)))
        };
        assert!(early(&store, &spec(true)));
        assert!(!early(&store, &spec(false)));
        // Without side effects the module stays as it was.
        assert!(!early(&plain, &Spec { resources: Vec::new(), buffer_strides: Vec::new(), ..spec(true) }));
    }

    #[test]
    fn cndmask_applies_source_negation() {
        // v_cndmask_b32 v1, -v3, -v1, vcc (VOP3, PreRenderFur's barycentric
        // fold); s_endpgm -- both selected values have their sign flipped.
        let code = crate::decode_program(&[0xD200_0001, 0x61AA_0303, 0xBF81_0000]).unwrap();
        assert_eq!(code[0].name(), "v_cndmask_b32");
        let plan = crate::analysis::analyze(&code, 0, 0);
        let spec = Spec { stage: Stage::Compute, cs_local_size: [64, 1, 1], ..vertex_spec(0) };
        let out = translate(&code, &plan, &spec).unwrap();
        let m = rspirv::dr::load_words(&out.spirv).unwrap();
        let sign: Vec<Word> = m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::Constant && i.operands.first() == Some(&Operand::LiteralBit32(0x8000_0000))).filter_map(|i| i.result_id).collect();
        let insts: Vec<&rspirv::dr::Instruction> = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).collect();
        let flips: Vec<Word> = insts.iter().filter(|i| i.class.opcode == spirv::Op::BitwiseXor && i.operands.iter().any(|o| matches!(o, Operand::IdRef(w) if sign.contains(w)))).filter_map(|i| i.result_id).collect();
        assert_eq!(flips.len(), 2, "sign flips {flips:?}");
        // The select picks between the two flipped values.
        assert!(insts.iter().any(|i| i.class.opcode == spirv::Op::Select && flips.iter().all(|f| i.operands.contains(&Operand::IdRef(*f)))));
    }

    #[test]
    fn killed_fragments_flush_their_page_marks() {
        // buffer_store_dword v0, v1, s[0:3], 0 offen (three times);
        // v_cmpx_gt_u32 vcc, v0, v1 (lanes may die); exp mrt0 v0, v0, v0,
        // v0 done vm; s_endpgm
        let store = [0xE070_1000, 0x8000_0001];
        let words: Vec<u32> = store.iter().cycle().take(6).copied().chain([0x7DA8_0300, 0xF800_180F, 0, 0xBF81_0000]).collect();
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[4].name(), "exp");
        let spec = Spec { stage: Stage::Fragment, user_sgprs: 4, resources: vec![ResSpec::Buffer { dfmt: 4, nfmt: 4, dst_sel: 0 }], buffer_strides: vec![4], page_marks: 1, ..vertex_spec(0) };
        let plan = crate::analysis::analyze(&code, 4, 0);
        let out = translate(&code, &plan, &spec).unwrap();
        let m = rspirv::dr::load_words(&out.spirv).unwrap();
        let ops: Vec<spirv::Op> = m.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.instructions).map(|i| i.class.opcode).collect();
        // The pending marks go into the bitmap (the flush's subgroup vote)
        // before a fragment is killed: its stores happened.
        let kill = ops.iter().position(|&o| o == spirv::Op::Kill).expect("kill");
        assert!(ops[..kill].contains(&spirv::Op::GroupNonUniformAllEqual));
        assert_eq!(ops.iter().filter(|&&o| o == spirv::Op::Kill).count(), 1);
    }

    #[test]
    fn inlined_fetch_runs_at_its_call_site() {
        // main: s_mov_b32 s0, 0; s_swappc_b64 s[0:1], s[0:1];
        //       s_cbranch_scc0 0x10; v_mov_b32 v1, v0; 0x10: s_endpgm
        let main = crate::decode_program(&[0xBE80_0380, 0xBE80_2100, 0xBF84_0001, 0x7E02_0300, 0xBF81_0000]).unwrap();
        // fetch: v_mov_b32 v2, v0; s_setpc_b64 s[0:1]
        let fetch = crate::decode_program(&[0x7E04_0300, 0xBE80_2000]).unwrap();
        let code = inline_fetch(&main, &fetch);
        assert_eq!(code.iter().map(|i| i.pc).collect::<Vec<_>>(), [0x0, 0x10_0000, 0x8, 0xc, 0x10]);
        let starts = block_starts(&code);
        assert_eq!(starts.iter().copied().collect::<Vec<_>>(), [0x0, 0xc, 0x10]);
        // The fetch code belongs to the entry block (a pc-range split put it
        // in the last block, after the code using its results).
        assert_eq!(block_ranges(&code, &starts), [0..3, 3..4, 4..5]);
        let plan = crate::analysis::analyze(&code, 0, 0);
        translate(&code, &plan, &vertex_spec(0)).unwrap();
    }

    #[test]
    fn valid_mask_export_kills_only_after_exec_writes() {
        let kills = |words: &[u32]| -> usize {
            let code = crate::decode_program(words).unwrap();
            let plan = crate::analysis::analyze(&code, 0, 0);
            let spec = Spec { stage: Stage::Fragment, ..vertex_spec(0) };
            let out = translate(&code, &plan, &spec).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            m.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.instructions).filter(|i| i.class.opcode == spirv::Op::Kill).count()
        };
        // another port's depth-only ps 0x1130fedf00: s_mov_b32 vcc_hi, 3;
        // exp null done vm; s_endpgm. Every lane stays active.
        assert_eq!(kills(&[0xBEEB_0383, 0xF800_1890, 0, 0xBF81_0000]), 0);
        // v_cmpx_gt_u32 vcc, v0, v1 first (an alpha test): lanes may die.
        assert_eq!(kills(&[0x7DA8_0300, 0xF800_1890, 0, 0xBF81_0000]), 1);
    }

    #[test]
    fn page_marks_are_flushed_once_at_the_end() {
        // buffer_store_dword v0, v1, s[0:3], 0 offen; buffer_store_dwordx2
        // v[2:3], v1, s[0:3], 0 offen; s_endpgm
        let code = crate::decode_program(&[0xE070_1000, 0x8000_0001, 0xE074_1000, 0x8000_0201, 0xBF81_0000]).unwrap();
        let plan = crate::analysis::analyze(&code, 4, 0);
        assert!(plan.resources.iter().any(|r| r.kind == ResKind::Buffer && r.written));
        let spec = Spec { stage: Stage::Compute, user_sgprs: 4, resources: vec![ResSpec::Buffer { dfmt: 4, nfmt: 4, dst_sel: 0 }], buffer_strides: vec![0], ..vertex_spec(0) };
        let ops_of = |page_marks: u8| -> Vec<spirv::Op> {
            let out = translate(&code, &plan, &Spec { page_marks, ..spec.clone() }).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            m.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.instructions).map(|i| i.class.opcode).collect()
        };
        let ops = ops_of(1);
        let count = |ops: &[spirv::Op], op: spirv::Op| ops.iter().filter(|&&o| o == op).count();
        // Per store an atomic for the word left behind (the dword store's
        // bytes share a page; the dwordx2's last byte may be in another
        // word: one more), one subgroup-coalesced atomic at the end.
        assert_eq!(count(&ops, spirv::Op::GroupNonUniformAllEqual), 1);
        assert_eq!(count(&ops, spirv::Op::GroupNonUniformElect), 1);
        assert_eq!(count(&ops, spirv::Op::AtomicOr), 1 + 2 + 1);
        // The flush comes before the return.
        let last_atomic = ops.iter().rposition(|&o| o == spirv::Op::AtomicOr).unwrap();
        assert!(ops[last_atomic..].contains(&spirv::Op::Return));
        // The per-store marks: a subgroup reduction per page (1 + 2); plain
        // atomics: one per page, no subgroup operation.
        let old = ops_of(0);
        assert_eq!(count(&old, spirv::Op::GroupNonUniformAllEqual), 3);
        let plain = ops_of(2);
        assert_eq!(count(&plain, spirv::Op::GroupNonUniformAllEqual), 0);
        assert_eq!(count(&plain, spirv::Op::AtomicOr), 3);
        // A word per page (3): a plain store per page (1 + 2), no atomic,
        // no subgroup operation, nothing pending to flush.
        let map = ops_of(3);
        assert_eq!(count(&map, spirv::Op::AtomicOr), 0);
        assert_eq!(count(&map, spirv::Op::GroupNonUniformAllEqual), 0);
        PROBE_MARKS.with(|s| s.set(1));
        let none = ops_of(1);
        PROBE_MARKS.with(|s| s.set(0));
        assert_eq!(count(&map, spirv::Op::Store), count(&none, spirv::Op::Store) + 3);
    }

    #[test]
    fn typed_buffer_loads_ignore_the_channel_selects() {
        // tbuffer_load_format_xyz v[0:2], v3, s[0:3], 0 offen dfmt:13 nfmt:7
        // (the title's embedded tables, read through V#s with selects
        // X,0,0,0) and buffer_load_format_xyz with the same operands.
        let (mtbuf, mubuf) = (0xEBEA_1000, 0xE008_1000);
        let constant_stores = |w0: u32, dst_sel: u16| -> usize {
            let code = crate::decode_program(&[w0, 0x8000_0003, 0xBF81_0000]).unwrap();
            let plan = crate::analysis::analyze(&code, 4, 0);
            let spec = Spec { stage: Stage::Compute, user_sgprs: 4, resources: vec![ResSpec::Buffer { dfmt: 13, nfmt: 7, dst_sel }], buffer_strides: vec![0], ..vertex_spec(0) };
            let out = translate(&code, &plan, &spec).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let consts: std::collections::HashSet<Word> = m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::Constant).filter_map(|i| i.result_id).collect();
            m.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.instructions).filter(|i| i.class.opcode == spirv::Op::Store && matches!(i.operands.get(1), Some(Operand::IdRef(id)) if consts.contains(id))).count()
        };
        assert_eq!(constant_stores(mtbuf, 0x004), constant_stores(mtbuf, 0xFAC));
        // Format loads apply them: y and z are zeros.
        assert_eq!(constant_stores(mubuf, 0x004), constant_stores(mubuf, 0xFAC) + 2);
    }

    #[test]
    fn bit_moves_apply_vop3_sign_modifiers() {
        // VOP3 v_cndmask_b32 v0, v1, -v1, vcc; VOP3 v_mov_b32 v2, |v3|; s_endpgm
        let vop3 = |op: u32, vdst: u32, abs: u32, src: [u32; 3], neg: u32| [0xD000_0000 | (op << 17) | (abs << 8) | vdst, src[0] | (src[1] << 9) | (src[2] << 18) | (neg << 29)];
        let mut words = Vec::new();
        words.extend(vop3(0x100, 0, 0, [257, 257, 106], 0b010));
        words.extend(vop3(0x181, 2, 0b001, [259, 0, 0], 0));
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &vertex_spec(0)).unwrap();
        let m = rspirv::dr::load_words(&out.spirv).unwrap();
        let consts: HashMap<Word, u32> = m.types_global_values.iter().filter_map(|i| match (i.class.opcode, i.result_id, i.operands.as_slice()) {
            (spirv::Op::Constant, Some(id), [Operand::LiteralBit32(v)]) => Some((id, *v)),
            _ => None,
        }).collect();
        let uses = |op: spirv::Op, k: u32| {
            m.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.instructions).any(|i| i.class.opcode == op && i.operands.iter().any(|o| matches!(o, Operand::IdRef(id) if consts.get(id) == Some(&k))))
        };
        assert!(uses(spirv::Op::BitwiseXor, 0x8000_0000), "the negation of v_cndmask's src1");
        assert!(uses(spirv::Op::BitwiseAnd, 0x7FFF_FFFF), "the abs of v_mov's src0");
    }
}
