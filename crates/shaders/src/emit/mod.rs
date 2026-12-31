//! One program to SPIR-V.
//!
//! Each invocation is one GCN lane as a wave of one. Scalar registers are per-invocation copies (all inputs are uniform, so
//! the lanes agree); EXEC and VCC keep this lane's bit in bit 0. Vector results are written only when the lane is active.
//! Compute programs of one wave whose lanes look at each other run in wave mode (`T::wave`). The arithmetic, the control flow
//! and the lane rules come from this port's first translator (crates/gcn), proven on this game; the memory part is new: the
//! program's own pointers are followed on the card (`memory`), textures are numbers in one table (`images`).

pub mod handed;
mod alu;
mod cfg;
pub mod corners;
mod formats;
mod images;
mod inside;
mod lanes;
mod memory;
pub mod moves;
mod reach;
mod shapes;
mod slots;
mod sources;
mod stage;
mod uniform;

pub use formats::{ANY_FORMAT, FORMAT_BITS, Formats, MOST_FORMATS};
pub use reach::{ANY, How, Reach, Touch};
pub use shapes::{Class, ImageUse, Shape};
pub use sources::{Look, Named, Source};

use crate::program::{Parameter, Program, Stage};
use crate::{Movers, Moves, Options, Shader, Variant};
use gcn::analysis::Plan;
use gcn::{Enc, Inst};
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{self, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, StorageClass, Word};
use gcn::DetMap as HashMap;
use std::collections::{BTreeMap, BTreeSet};

/// A run of lane reads under way (`T::run_member`): its first-lane slot, which of the two sets of buffers it takes, and
/// for each read so far the register it writes and, for `v_readlane_b32`, the variable holding the lane.
struct Run {
    first: Word,
    set: Word,
    reads: Vec<(u32, Option<Word>)>,
}

/// Fragment output conversion for one target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct MrtSpec {
    /// SPI_SHADER_COL_FORMAT of this target (0: none).
    pub export_format: u8,
    /// 0 float, 2 whole numbers.
    pub class: u8,
}

/// What the translation goes by: the program's own registers and the card.
pub(crate) struct Spec {
    pub stage: Stage,
    pub user_sgprs: u16,
    /// PA_CL_VS_OUT_CNTL: which extra position exports carry clip or cull distances.
    pub vs_out_cntl: u32,
    pub ps_input_addr: u32,
    /// The side of the surface comes in every bit of its register, not in the sign alone.
    pub side_in_all_bits: bool,
    pub barycentric: bool,
    /// `Options::corner_stage`.
    pub corner_stage: bool,
    pub subgroup_size: u32,
    pub max_reconverge: bool,
    /// `Options::quads`.
    pub quads: bool,
    pub denorm_flush32: bool,
    pub keep_nan: bool,
    /// The depth test before the program (DB_SHADER_CONTROL asks for it, and the program neither kills nor exports depth).
    pub early_tests: bool,
    pub mrt: [MrtSpec; 8],
    pub cs_local_size: [u32; 3],
    pub cs_rsrc2: u32,
    /// Compute programs of one wave that share data between lanes run as a wave: 1 those without loops or s_barrier, 2 all.
    pub wave_mode: u8,
    /// Lane masks read as data are real ballots (workgroups of at most one wave).
    pub wave_ballot: bool,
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

pub(crate) struct Types {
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
    pub v2i: Word,
    pub v3i: Word,
    pub v4i: Word,
    pub fn_u32: Word,
    pub fn_bool: Word,
    pub in_v4f: Word,
    pub out_f32: Word,
}

pub(crate) struct T<'a> {
    /// This program writes down which levels of textures it would like (`images::wish`), and which of its pixels or lanes do.
    pub wishes: bool,
    pub chosen: Option<Word>,
    /// What the reads of this block will ask at its end (`images::ask`).
    pub wished: Vec<images::Wish>,
    /// The program looks up where meshes lie (`Options::heat`); says which it reads; and those of this block, by their number.
    pub pages: bool,
    pub heat: bool,
    pub touched: Vec<Word>,
    pub b: Builder,
    pub t: Types,
    pub glsl: Word,
    pub spec: &'a Spec,
    pub plan: &'a Plan,
    pub program: &'a Program,
    pub variant: &'a Variant,
    pub options: &'a Options,
    /// One Function variable per scalar / vector register (register-file arrays kept drivers from promoting registers).
    pub sgpr: Vec<Word>,
    pub vgpr: Vec<Word>,
    pub scc: Word,
    pub consts: HashMap<(Word, u32), Word>,
    /// Scalar registers some lane-reading instruction writes.
    pub lane_written: Vec<bool>,
    pub sampler_ty: Word,
    // stage interface
    pub out_pos: Option<Word>,
    pub out_params: HashMap<u32, Word>,
    pub out_mrt: HashMap<u32, (Word, Word)>,
    pub out_depth: Option<Word>,
    pub in_attrs: HashMap<u32, Word>,
    /// Attributes read at the triangle's corners: inputs of three vec4s, or where `corners` says.
    pub pervertex: BTreeSet<u32>,
    /// Where the stage before a pixel program puts the corners' values and the weights, and the inputs for the second and third (attribute, corner).
    pub corners: Option<corners::Corners>,
    pub corner_vars: HashMap<(u32, u32), Word>,
    /// Conversions to whole numbers of a number just interpolated, by their places (`whole_numbers`).
    pub whole: BTreeSet<u32>,
    /// Which group of its dispatch this is, where that isn't what the card says (`Variant::many`).
    pub group: Option<Word>,
    /// BaryCoordNoPerspKHR / BaryCoordKHR input variables.
    pub bary: [Option<Word>; 2],
    pub lds: Option<Word>,
    pub lds_len: u32,
    pub local_index: Option<Word>,
    /// Wave mode: the lane-exchange scratch and the LDS accesses (reads, writes, atomics) since the last barrier.
    pub wave: bool,
    /// Wave mode with fewer than 64 invocations: padded to a full wave, the extra lanes starting inactive.
    pub wave_pad: bool,
    /// Wave mode: the `v_readfirstlane_b32` whose source every lane holds: each invocation takes its own.
    pub uniform_rfl: BTreeSet<u32>,
    /// Wave mode: the `s_cbranch_scc*` whose SCC is the same in every invocation (`uniform::uniform_scc_branches`): taken
    /// without a vote; and the branch whose condition comes next (its pc).
    pub uniform_scc: BTreeSet<u32>,
    pub branch_pc: u32,
    /// Wave mode: runs of lane reads sharing one exchange (`uniform::lane_read_runs`, by pc: length, place), the longest,
    /// the counter that picks their buffers and the run under way.
    pub lane_runs: HashMap<u32, (u16, u16)>,
    pub run_most: u32,
    pub run_seq: Option<Word>,
    run: Option<Run>,
    /// The variables holding the lanes of the `v_readlane_b32` in runs, by pc (made with the function's other variables).
    pub run_lanes: HashMap<u32, Word>,
    pub wave_scratch: Option<Word>,
    pub wave_seq: Option<Word>,
    pub wave_lane_seq: Option<Word>,
    pub lds_since: [bool; 3],
    /// Outside wave mode: a barrier where group memory accesses switch between reads and writes, at depth 0 only.
    pub lockstep: bool,
    pub lds_phase: u8,
    pub cf_depth: u32,
    /// EXEC was written since the program began, in what is emitted so far.
    pub exec_set: bool,
    pub lds_hazards_nested: u32,
    pub loop_ctr: Option<Word>,
    pub cross_lane_reads: u32,
    /// SGPR pairs whose compare masks are read as data, the variables holding their ballots, whether each is current here.
    pub ballot_regs: BTreeSet<u32>,
    pub ballot_vars: HashMap<u32, Word>,
    pub ballot_hi_vars: HashMap<u32, Word>,
    pub ballot_wg: bool,
    pub ballot_valid: BTreeSet<u32>,
    pub in_write_mask: bool,
    /// The compares whose registers hold all lanes' answers (`walked`), and whether the one being translated is one of them.
    pub walked: BTreeSet<u32>,
    pub at_walked: bool,
    /// Per-invocation stand-in for the group memory of graphics stages (the compiler's register spills).
    pub lane_lds: Option<Word>,
    /// A graphics program that only puts registers aside there (`lanes::aside`): a variable for each place, by its row.
    pub aside: bool,
    pub slots: BTreeMap<u32, Word>,
    pub lane_id: Option<Word>,
    pub sg_lane_var: Option<Word>,
    /// (vgpr, lane) slots written by v_writelane with constant lanes (SGPR spills).
    pub lane_slots: HashMap<(u32, u32), Word>,
    active_cache: Option<(usize, Word)>,
    reg_cache: HashMap<Word, Word>,
    cast_cache: HashMap<(Word, Word), Word>,
    known_ty: HashMap<Word, Word>,
    cache_blk: Option<usize>,
    cached: bool,
    pub warnings: Vec<String>,
    pub mrt_mask: u32,
    pub dist: DistLayout,
    pub out_clip: Option<Word>,
    pub out_cull: Option<Word>,
    pub pc_var: Word,
    pub exit_block: Option<Word>,
    pub exec_written: bool,
    /// Never set here: kept for the shared control-flow code.
    pub wave_sync: bool,
    pub mem: memory::Memory,
    pub img: images::Images,
    pub shapes: shapes::Shapes,
    /// What a program that moves things keeps of each (`Variant::moves`).
    pub moves: Option<moves::Vars>,
}

pub type R<T> = Result<T, String>;

pub(crate) fn e<E: std::fmt::Debug>(r: Result<Word, E>) -> R<Word> {
    r.map_err(|x| format!("spirv builder: {x:?}"))
}
pub(crate) fn ok<E: std::fmt::Debug>(r: Result<(), E>) -> R<()> {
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
    /// Raw 32-bit value of a scalar register slot (0..127).
    pub fn sreg(&mut self, idx: u32) -> R<Word> {
        let p = self.sgpr[(idx & 127) as usize];
        self.load_reg(p, self.t.u32)
    }
    pub fn set_sreg(&mut self, idx: u32, v: Word) -> R<()> {
        if idx >= 128 {
            return Ok(()); // writes to constants / null are ignored
        }
        if idx == gcn::OP_EXEC_LO as u32 || idx == gcn::OP_EXEC_LO as u32 + 1 {
            self.active_cache = None;
            self.exec_set = true;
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
        let ex = self.sreg(gcn::OP_EXEC_LO as u32)?;
        let one = self.u(1);
        let zero = self.u(0);
        let b = e(self.b.bitwise_and(self.t.u32, None, ex, one))?;
        let w = e(self.b.i_not_equal(self.t.bool_, None, b, zero))?;
        self.active_cache = blk.map(|b| (b, w));
        Ok(w)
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
            gcn::OP_VCCZ => {
                let lo = self.sreg(gcn::OP_VCC_LO as u32)?;
                let hi = self.sreg(gcn::OP_VCC_HI as u32)?;
                let o = e(self.b.bitwise_or(self.t.u32, None, lo, hi))?;
                let z = self.u(0);
                let c = e(self.b.i_equal(self.t.bool_, None, o, z))?;
                let one = self.u(1);
                e(self.b.select(self.t.u32, None, c, one, z))?
            }
            gcn::OP_EXECZ => {
                let lo = self.sreg(gcn::OP_EXEC_LO as u32)?;
                let hi = self.sreg(gcn::OP_EXEC_HI as u32)?;
                let o = e(self.b.bitwise_or(self.t.u32, None, lo, hi))?;
                let z = self.u(0);
                let c = e(self.b.i_equal(self.t.bool_, None, o, z))?;
                let one = self.u(1);
                e(self.b.select(self.t.u32, None, c, one, z))?
            }
            gcn::OP_SCC => {
                let s = self.get_scc()?;
                let one = self.u(1);
                let z = self.u(0);
                e(self.b.select(self.t.u32, None, s, one, z))?
            }
            gcn::OP_LITERAL => self.u(ins.lit.unwrap_or(0)),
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
    /// Creates a module-scope OpVariable (never inside the current block).
    /// The per-invocation LDS stand-in of graphics stages (created on first use).
    pub fn lane_lds_var(&mut self) -> Word {
        if let Some(v) = self.lane_lds {
            return v;
        }
        let len = self.u(lanes::LANE_LDS_DWORDS);
        let arr = self.b.type_array(self.t.u32, len);
        let pt = self.b.type_pointer(None, StorageClass::Private, arr);
        let v = self.global_var(pt, StorageClass::Private);
        self.lane_lds = Some(v);
        v
    }
    /// The variable for a register put aside in a row of the group's memory (`aside`), zero at first.
    pub fn slot(&mut self, row: u32) -> Word {
        if let Some(v) = self.slots.get(&row) {
            return *v;
        }
        let (pt, zero) = (self.b.type_pointer(None, StorageClass::Private, self.t.u32), self.u(0));
        let id = self.b.id();
        let inst = rspirv::dr::Instruction::new(spirv::Op::Variable, Some(pt), Some(id), vec![Operand::StorageClass(StorageClass::Private), Operand::IdRef(zero)]);
        self.b.module_mut().types_global_values.push(inst);
        self.slots.insert(row, id);
        id
    }
    pub fn global_var(&mut self, ptr_ty: Word, sc: StorageClass) -> Word {
        let id = self.b.id();
        let inst = rspirv::dr::Instruction::new(spirv::Op::Variable, Some(ptr_ty), Some(id), vec![Operand::StorageClass(sc)]);
        self.b.module_mut().types_global_values.push(inst);
        id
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
        for v in [self.wave_seq, self.wave_lane_seq, self.run_seq].into_iter().flatten() {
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
    /// The mask of `c` over the lanes of the group (bit = lane, the invocation's index in it), its low and high words: across the group in wave mode, else
    /// across the card's subgroup, which holds the whole group then.
    pub fn group_mask(&mut self, c: Word) -> R<(Word, Word)> {
        if self.wave {
            return self.wave_ballot(c);
        }
        let u = self.t.u32;
        self.b.capability(Capability::GroupNonUniform);
        self.b.capability(Capability::GroupNonUniformArithmetic);
        let idx = self.local_index.ok_or("local index missing")?;
        let sg = self.u(spirv::Scope::Subgroup as u32);
        let (one, zero, k31, k5) = (self.u(1), self.u(0), self.u(31), self.u(5));
        let sh = e(self.b.bitwise_and(u, None, idx, k31))?;
        let bit = e(self.b.shift_left_logical(u, None, one, sh))?;
        let bit = e(self.b.select(u, None, c, bit, zero))?;
        let half = e(self.b.shift_right_logical(u, None, idx, k5))?;
        let mut out = [zero; 2];
        let halves = if self.spec.cs_local_size.iter().product::<u32>() > 32 { 2 } else { 1 };
        for (k, o) in out.iter_mut().enumerate().take(halves) {
            let kk = self.u(k as u32);
            let mine = e(self.b.i_equal(self.t.bool_, None, half, kk))?;
            let b = e(self.b.select(u, None, mine, bit, zero))?;
            *o = e(self.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, b, None))?;
        }
        Ok((out[0], out[1]))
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
    /// Wave mode: read `k` of a run of `n` lane reads (`lane_runs`) that share one exchange: each publishes its value at its
    /// own place, and the last one waits once and hands every read its result -- the first active lane's (lane 0's if none
    /// is), or for `v_readlane_b32` that of the lane `lane` holds. Nothing between them reads or writes the registers they
    /// write or changes EXEC (`uniform::lane_read_runs`). A run found broken off is finished first.
    pub fn run_member(&mut self, pc: u32, k: u16, n: u16, v: Word, lane: Option<Word>, dst: u32) -> R<()> {
        let u = self.t.u32;
        let idx = self.local_index.ok_or("local index missing")?;
        if self.run.as_ref().is_some_and(|r| r.reads.len() != k as usize) || (k > 0 && self.run.is_none()) {
            self.run_finish()?;
            // (Out of step: this read alone.)
            let r = match lane {
                Some(l) => self.wave_read_lane(v, l)?,
                None => self.wave_read_first(v)?,
            };
            return self.set_sreg(dst, r);
        }
        if k == 0 {
            let [_, first, ..] = self.wave_slots()?;
            let seq = self.run_seq.ok_or("wave counter missing")?;
            let set = self.wave_counter(seq, 2)?;
            let act = self.active()?;
            let k64 = self.u(64);
            let cand = e(self.b.select(u, None, act, idx, k64))?;
            let scope = self.u(spirv::Scope::Workgroup as u32);
            let relaxed = self.u(0);
            e(self.b.atomic_u_min(u, None, first, scope, relaxed, cand))?;
            self.run = Some(Run { first, set, reads: Vec::new() });
        }
        let set = self.run.as_ref().map(|r| r.set).ok_or("no run")?;
        let base = self.run_base(set, k as u32)?;
        let i = e(self.b.i_add(u, None, base, idx))?;
        let mine = self.scratch_ptr(i)?;
        self.b.store(mine, v, None, []).map_err(|x| format!("{x:?}"))?;
        let lane_var = match lane {
            Some(l) => {
                let var = *self.run_lanes.get(&pc).ok_or("no variable for a run's lane")?;
                self.b.store(var, l, None, []).map_err(|x| format!("{x:?}"))?;
                Some(var)
            }
            None => None,
        };
        self.run.as_mut().ok_or("no run")?.reads.push((dst, lane_var));
        if k + 1 == n {
            self.run_finish()?;
        }
        Ok(())
    }
    /// The first word of buffer `k` of the run buffers' set `set` (a value) in the scratch.
    fn run_base(&mut self, set: Word, k: u32) -> R<Word> {
        let u = self.t.u32;
        let per_set = self.u(self.run_most * 64);
        let s = e(self.b.i_mul(u, None, set, per_set))?;
        let fixed = self.u(Self::SCRATCH_DWORDS + k * 64);
        e(self.b.i_add(u, None, s, fixed))
    }
    /// The run under way, if any: one barrier, then every read's result.
    fn run_finish(&mut self) -> R<()> {
        let Some(run) = self.run.take() else { return Ok(()) };
        let u = self.t.u32;
        self.workgroup_barrier()?;
        let k64 = self.u(64);
        let f = e(self.b.load(u, None, run.first, None, []))?;
        let none = e(self.b.i_equal(self.t.bool_, None, f, k64))?;
        let zero = self.u(0);
        let f = e(self.b.select(u, None, none, zero, f))?;
        let k63 = self.u(63);
        for (j, (dst, lane)) in run.reads.iter().enumerate() {
            let l = match lane {
                Some(var) => {
                    let l = e(self.b.load(u, None, *var, None, []))?;
                    e(self.b.bitwise_and(u, None, l, k63))?
                }
                None => f,
            };
            let base = self.run_base(run.set, j as u32)?;
            let at = e(self.b.i_add(u, None, base, l))?;
            let p = self.scratch_ptr(at)?;
            let val = e(self.b.load(u, None, p, None, []))?;
            self.set_sreg(*dst, val)?;
        }
        Ok(())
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
                if self.spec.stage == Stage::Pixel {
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
        v
    }

    /// Every lane stays active: no instruction writes EXEC, so it keeps its initial 1.
    pub fn all_active(&self) -> bool {
        self.cached && !self.exec_written && !self.wave_pad
    }

    /// The block being emitted (block-local values hold only there).
    pub fn block(&self) -> Option<usize> {
        self.b.selected_block()
    }

    pub fn workgroup_barrier(&mut self) -> R<()> {
        let wg = self.u(spirv::Scope::Workgroup as u32);
        let sem = self.u((spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::WORKGROUP_MEMORY).bits());
        ok(self.b.control_barrier(wg, wg, sem))?;
        self.lds_since = [false; 3];
        self.lds_phase = 0;
        Ok(())
    }

    /// Lockstep group memory (`T::lockstep`): before an access, a barrier when accesses of the other kind happened since the
    /// last one, at depth 0 (uniform control flow); deeper ones are counted.
    pub fn lds_access(&mut self, read: bool, write: bool) -> R<()> {
        if !self.lockstep || self.lds.is_none() {
            return Ok(());
        }
        let hazard = (read && self.lds_phase & 2 != 0) || (write && self.lds_phase & 1 != 0);
        if hazard {
            if self.cf_depth == 0 {
                self.workgroup_barrier()?;
            } else {
                self.lds_hazards_nested += 1;
            }
        }
        self.lds_phase |= read as u8 | ((write as u8) << 1);
        Ok(())
    }
}

/// Pixel inputs read at the triangle's corners (where they can be): `v_interp_mov_f32` of P10/P20, or of P0 for an input
/// that isn't flat. Their `v_interp_p1/p2` interpolate from the corners with the I/J the program passes.
fn pervertex_attrs(code: &[Inst], spec: &Spec, inputs: &[Parameter]) -> BTreeSet<u32> {
    if spec.stage != Stage::Pixel || !(spec.barycentric || spec.corner_stage) {
        return BTreeSet::new();
    }
    code.iter()
        .filter(|i| i.enc == Enc::Vintrp && i.op == 2)
        .filter(|i| inputs.get(i.interp_attr() as usize).is_some_and(|p| i.interp_vsrc() != 2 || !p.flat))
        .map(|i| i.interp_attr())
        .collect()
}

/// Where a pixel program cuts an interpolated number to a whole one just as it came (`v_cvt_u32_f32`, `v_cvt_i32_f32`): it was a whole one, the same at all
/// three corners (the number of a particle's picture; 2 of the game's 8,135 pixel programs). The console interpolates such a number exactly, a PC's card may
/// miss it by the last bit, and cut it would be the one below, in some points of a triangle and not in others: what little it is off is made good before.
/// (From another port, `whole_numbers` there.)
fn whole_numbers(code: &[Inst], spec: &Spec, inputs: &[Parameter]) -> BTreeSet<u32> {
    if spec.stage != Stage::Pixel {
        return BTreeSet::new();
    }
    let cuts = |i: &Inst| matches!((i.enc, i.op), (Enc::Vop1, 7 | 8) | (Enc::Vop3, 0x187 | 0x188)) && i.src(0) >= gcn::OP_VGPR0;
    code.iter()
        .enumerate()
        .filter(|(_, i)| cuts(i))
        .filter(|(k, i)| {
            let from = shapes::writer(code, *k, i.src(0)).map(|w| &code[w]);
            from.is_some_and(|w| w.enc == Enc::Vintrp && w.op == 1 && inputs.get(w.interp_attr() as usize).is_some_and(|p| !p.flat))
        })
        .map(|(_, i)| i.pc)
        .collect()
}

/// Loop iterations an invocation may run before its loops are left: a loop bound read from data the game hasn't written yet
/// must not hold the card until the driver resets it. Legitimate loops run far fewer (surveyed in every area).
pub const LOOP_CAP: u32 = 1 << 16;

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

/// What a scalar instruction does with the pair of registers at `d`: nothing, reads it as a number (all lanes' answers together: `s_ff1_i32_b32`,
/// `s_cmp_lg_u32`, any 32-bit arithmetic), or as each lane's own answer (`s_and_saveexec_b64`, `s_and_b64`).
fn mask_read(i: &Inst, d: u32) -> Option<bool> {
    let at = |s: u16| s as u32 == d || s as u32 == d + 1;
    let n = i.name();
    let counts = ["s_ff0", "s_ff1", "s_flbit", "s_bcnt", "s_brev"].iter().any(|p| n.starts_with(p));
    match i.enc {
        Enc::Sop1 if at(i.ssrc0()) => Some(counts || !gcn::sop_is_64(i.enc, i.op)),
        Enc::Sop2 if at(i.ssrc0()) || at(i.ssrc1()) => Some(!gcn::sop_is_64(i.enc, i.op)),
        Enc::Sopc if at(i.ssrc0()) || at(i.ssrc1()) => Some(true),
        _ => None,
    }
}

/// The compares (by pc) whose mask scalar instructions walk: every lane looks at a thing of its own, and then all go together through those that were
/// found, one bit after the other (`v_cmp_ne_u32 s14, 0, v6`, `s_cmp_lg_u32 s14, 0`, `s_ff1_i32_b32`). Their registers hold the wave's whole
/// mask. A mask of one's own bit alone made every lane look at the first thing instead of its own: the light of everything that moves (`cs_dynamicprobeupdate`)
/// came from the wrong light points until 2026-12-25, black where none of those was near.
fn walked(code: &[Inst]) -> BTreeSet<u32> {
    let mut found = BTreeSet::new();
    for (k, c) in code.iter().enumerate() {
        let d = match c.enc {
            Enc::Vopc => gcn::OP_VCC_LO as u32,
            Enc::Vop3 if c.op < 0x100 => c.vdst() as u32,
            _ => continue,
        };
        if d == gcn::OP_EXEC_LO as u32 || (c.op >> 4) & 1 == 1 {
            continue;
        }
        for i in &code[k + 1..] {
            match mask_read(i, d) {
                Some(true) => {
                    found.insert(c.pc);
                    break;
                }
                Some(false) => break,
                None => {}
            }
            let compares = matches!(i.enc, Enc::Vopc if d == gcn::OP_VCC_LO as u32) || matches!(i.enc, Enc::Vop3 if i.op < 0x100 && i.vdst() as u32 == d);
            if compares || sgpr_writes(i).is_some_and(|(first, n)| first <= d + 1 && d < first + n) {
                break;
            }
        }
    }
    found
}

/// Whether wave mode can run `code`: a compute program of one wave (<= 64
/// lanes) without lane masks walked by scalar instructions or read as data
/// (`v_mbcnt` of an all-ones mask, the lane index, aside: see below).
fn wave_capable(code: &[Inst], spec: &Spec) -> bool {
    let [x, y, z] = spec.cs_local_size;
    if !(spec.stage == Stage::Compute && x.max(1) * y.max(1) * z.max(1) <= 64) {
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
        let lane_id = n.starts_with("v_mbcnt") && (i.src(0) == 193 || (i.src(0) == 255 && i.lit == Some(u32::MAX)));
        lane_id || !["s_ff0", "s_ff1", "s_flbit", "s_bcnt", "s_bitset", "v_mbcnt", "s_quadmask", "s_wqm"].iter().any(|p| n.starts_with(p))
    })
}

fn wave_mode_needed(code: &[Inst], spec: &Spec) -> bool {
    let [x, y, z] = spec.cs_local_size;
    if !(spec.stage == Stage::Compute && x.max(1) * y.max(1) * z.max(1) <= 64) {
        return false;
    }
    if workgroup_ballots(code, spec) {
        return true;
    }
    // (Lanes that walk a mask together, on a card whose subgroups are smaller than the group.)
    if x.max(1) * y.max(1) * z.max(1) > spec.subgroup_size && !walked(code).is_empty() {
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
            Enc::Vopc => Some(gcn::OP_VCC_LO as u32),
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
        Enc::Sop1 | Enc::Sop2 => Some((d, if gcn::sop_is_64(ins.enc, ins.op) { 2 } else { 1 })),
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
        Enc::Vop2 if (0x25..=0x2A).contains(&ins.op) => Some((gcn::OP_VCC_LO as u32, 2)),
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
    if !(spec.wave_ballot && spec.stage == Stage::Compute && n <= 64 && n > spec.subgroup_size) {
        return false;
    }
    let exec = [gcn::OP_EXEC_LO as u16, gcn::OP_EXEC_LO as u16 + 1];
    let walks = code.iter().any(|i| {
        let n = i.name();
        ["s_ff0", "s_ff1", "s_flbit", "s_bcnt", "s_bitset", "s_quadmask", "s_wqm"].iter().any(|p| n.starts_with(p))
            || (matches!(i.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3) && i.vop3_equiv().is_some_and(|o| MASK_DATA_READERS.contains(&o)) && exec.contains(&i.src(0)))
    });
    !walks && !mask_data_regs(code).is_empty()
}

/// Whether `ins` may write EXEC (conservatively: any scalar destination
/// field naming exec_lo/exec_hi counts, also where the encoding has none).
pub fn may_write_exec(ins: &Inst) -> bool {
    let exec_dst = |r: u16| r == gcn::OP_EXEC_LO || r == gcn::OP_EXEC_LO + 1;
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
    let (Some(lds), Some(idx)) = (tr.lds, tr.local_index) else { return Ok(()) };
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
                tr.branch_pc = ins.pc;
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
        images::ask(tr)?;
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
            let src = if op <= 7 { gcn::OP_VCC_LO } else { gcn::OP_EXEC_LO };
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
            let src = if op <= 7 { gcn::OP_VCC_LO } else { gcn::OP_EXEC_LO };
            let lo = tr.sreg(src as u32)?;
            let one = tr.u(1);
            let bit = e(tr.b.bitwise_and(tr.t.u32, None, lo, one))?;
            let z = tr.u(0);
            let mine = e(tr.b.i_not_equal(tr.t.bool_, None, bit, z))?;
            let a = tr.wave_any(mine)?;
            Some(if op == 6 || op == 8 { e(tr.b.logical_not(tr.t.bool_, None, a))? } else { a })
        }
        // (An SCC the same in every invocation: as it is.)
        Some(c) if tr.wave && matches!(op, 4 | 5) && tr.uniform_scc.contains(&tr.branch_pc) => Some(c),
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

/// Scalar registers written by `v_readlane` and `v_readfirstlane`, and those copied from them.
fn lane_written(code: &[Inst]) -> Vec<bool> {
    let mut v = vec![false; 128];
    for _ in 0..2 {
        for i in code {
            match i.enc {
                Enc::Vop1 | Enc::Vop2 | Enc::Vop3 if matches!(i.vop3_equiv(), Some(0x101 | 0x182)) => v[(i.vdst() & 127) as usize] = true,
                Enc::Sop1 | Enc::Sop2 if [i.ssrc0(), i.ssrc1()].iter().take(if i.enc == Enc::Sop1 { 1 } else { 2 }).any(|&r| r < 104 && v[r as usize]) => {
                    v[(i.sdst() & 127) as usize] = true;
                    if gcn::sop_is_64(i.enc, i.op) {
                        v[(i.sdst() as usize + 1) & 127] = true;
                    }
                }
                // A table entry found through such a register.
                Enc::Smrd if i.op < 13 && (v[i.smrd_sbase() as usize] || (i.smrd_const_offset().is_none() && v[(i.smrd_offset() & 127) as usize])) => {
                    for k in 0..1usize << (i.op & 7).min(4) {
                        v[(i.sdst() as usize + k) & 127] = true;
                    }
                }
                _ => {}
            }
        }
    }
    v
}

/// The settings a program's own registers give.
fn spec_of(p: &Program, o: &Options, v: &Variant) -> Spec {
    let r = |i: usize| p.registers.get(i).copied().unwrap_or(0);
    let rsrc1 = r(2);
    let mut s = Spec {
        stage: p.stage,
        user_sgprs: p.user_registers(),
        vs_out_cntl: 0,
        ps_input_addr: 0,
        side_in_all_bits: false,
        barycentric: o.barycentric,
        corner_stage: o.corner_stage && !o.barycentric,
        subgroup_size: o.subgroup_size,
        max_reconverge: o.max_reconverge,
        quads: o.quads,
        denorm_flush32: (rsrc1 >> 16) & 3 != 3 && o.denorm_flush32,
        keep_nan: o.keep_nan,
        early_tests: false,
        mrt: [MrtSpec::default(); 8],
        cs_local_size: [1; 3],
        cs_rsrc2: 0,
        wave_mode: 1,
        wave_ballot: false,
    };
    match p.stage {
        Stage::Vertex => s.vs_out_cntl = r(6) & 0x00E0_FFFF,
        Stage::Pixel => {
            s.ps_input_addr = r(7);
            s.side_in_all_bits = r(9) >> 24 & 1 != 0;
            let control = r(10);
            let z = (control >> 4) & 3;
            s.early_tests = (z == 1 || z == 3 || control & (1 << 12) != 0) && control & 1 == 0 && control & (1 << 6) == 0;
            for m in 0..8 {
                let f = ((r(5) >> (m * 4)) & 0xF) as u8;
                // 32_R, 32_GR, 32_AR and the 16-bit whole-number exports feed whole-number targets, the others floats: so in
                // all but 5 of the 13,500 cases recorded in play; `Variant::flip_targets` turns the others round.
                let whole = matches!(f, 1 | 2 | 3 | 7 | 8) != (v.flip_targets >> m & 1 != 0);
                s.mrt[m as usize] = MrtSpec { export_format: f, class: if whole { 2 } else { 0 } };
            }
        }
        Stage::Compute => {
            s.cs_local_size = p.threads();
            s.cs_rsrc2 = p.rsrc2();
            s.wave_ballot = s.cs_local_size.iter().product::<u32>() <= 64;
        }
    }
    s
}

/// Whether a program moves things the way `m` says.
pub fn moves_things(p: &Program, m: &Moves) -> Option<Movers> {
    if p.stage != Stage::Compute {
        return None;
    }
    let code = gcn::decode_program(&p.code).ok()?;
    let plan = gcn::analysis::analyze_ex(&code, p.user_registers(), memory::CODE_BASE, true);
    moves::find(&code, &plan, m).map(|f| Movers::Sprites(f.table)).or_else(|| moves::models(&code, &plan, m).map(Movers::Models))
}

pub fn translate(p: &Program, o: &Options, v: &Variant) -> R<Shader> {
    let code = gcn::decode_program(&p.code).map_err(|x| x.0)?;
    if code.is_empty() {
        return Err("empty program".into());
    }
    let spec = spec_of(p, o, v);
    let plan = gcn::analysis::analyze_ex(&code, spec.user_sgprs, memory::CODE_BASE, true);
    let (out, want) = translate_as(p, o, v, &code, &plan, &spec, false)?;
    if !want.wanted {
        return Ok(out);
    }
    match translate_as(p, o, v, &code, &plan, &spec, true) {
        Ok((mut w, _)) => {
            w.warnings.push(format!("in wave mode ({} reads of other lanes)", want.cross_lane_reads));
            Ok(w)
        }
        Err(x) => {
            let mut out = out;
            out.warnings.push(format!("wave mode failed, kept per lane: {x}"));
            Ok(out)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn translate_as(program: &Program, options: &Options, variant: &Variant, code: &[Inst], plan: &Plan, spec: &Spec, force_wave: bool) -> R<(Shader, WaveWant)> {
    let wave = force_wave || wave_mode_needed(code, spec);
    let mut b = Builder::new();
    b.set_version(1, 5);
    for c in [Capability::Shader, Capability::Int64, Capability::PhysicalStorageBufferAddresses, Capability::RuntimeDescriptorArray, Capability::ImageQuery, Capability::StorageImageWriteWithoutFormat, Capability::StorageImageReadWithoutFormat, Capability::ImageGatherExtended] {
        b.capability(c);
    }
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spirv::AddressingModel::PhysicalStorageBuffer64, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let u64t = b.type_int(64, 0);
    let v4f = b.type_vector(f32t, 4);
    let t = Types {
        bool_,
        u32: u32t,
        i32: i32t,
        f32: f32t,
        u64: u64t,
        v2f: b.type_vector(f32t, 2),
        v3f: b.type_vector(f32t, 3),
        v4f,
        v2u: b.type_vector(u32t, 2),
        v3u: b.type_vector(u32t, 3),
        v4u: b.type_vector(u32t, 4),
        v2i: b.type_vector(i32t, 2),
        v3i: b.type_vector(i32t, 3),
        v4i: b.type_vector(i32t, 4),
        fn_u32: b.type_pointer(None, StorageClass::Function, u32t),
        fn_bool: b.type_pointer(None, StorageClass::Function, bool_),
        in_v4f: b.type_pointer(None, StorageClass::Input, v4f),
        out_f32: b.type_pointer(None, StorageClass::Output, f32t),
    };
    let sampler_ty = b.type_sampler();
    let n_local: u32 = spec.cs_local_size.iter().product();
    let uniform_rfl = if wave && n_local == 64 { uniform::uniform_readfirstlanes(code) } else { BTreeSet::new() };
    let lane_runs = if wave && n_local == 64 && !options.wave_votes { uniform::lane_read_runs(code, &uniform_rfl, &mask_data_regs(code)).into_iter().collect() } else { HashMap::default() };
    let mut pervertex = pervertex_attrs(code, spec, &program.pixel_inputs);
    let corners = if spec.corner_stage { corners::Corners::of(program, if spec.ps_input_addr == 0 { 2 } else { spec.ps_input_addr }, &pervertex) } else { None };
    if corners.is_none() && !spec.barycentric {
        pervertex.clear();
    }
    let mut tr = T {
        b,
        t,
        glsl,
        spec,
        plan,
        program,
        variant,
        options,
        // (Not where one program's lanes run as one: they are few, and what they read isn't files' textures.)
        wishes: options.wishes && !variant.unasked && !wave && (spec.stage != Stage::Pixel || spec.early_tests) && code.iter().any(|i| i.enc == gcn::Enc::Mimg && (32..64).contains(&i.op)),
        chosen: None,
        wished: Vec::new(),
        pages: options.heat && (spec.stage != Stage::Pixel || heat_others()),
        heat: options.heat && heat_others() == (wave || spec.stage == Stage::Pixel) && code.iter().any(|i| matches!(i.enc, gcn::Enc::Mubuf | gcn::Enc::Mtbuf)),
        touched: Vec::new(),
        sgpr: Vec::new(),
        vgpr: Vec::new(),
        scc: 0,
        consts: HashMap::default(),
        lane_written: lane_written(code),
        sampler_ty,
        out_pos: None,
        out_params: HashMap::default(),
        out_mrt: HashMap::default(),
        out_depth: None,
        in_attrs: HashMap::default(),
        pervertex,
        corners,
        corner_vars: HashMap::default(),
        whole: whole_numbers(code, spec, &program.pixel_inputs),
        group: None,
        bary: [None, None],
        lds: None,
        lds_len: 0,
        local_index: None,
        wave,
        wave_pad: wave && n_local < 64,
        uniform_rfl: uniform_rfl.clone(),
        uniform_scc: if wave && !options.wave_votes { uniform::uniform_scc_branches(code) } else { Default::default() },
        branch_pc: u32::MAX,
        lane_runs: lane_runs.clone(),
        run_most: lane_runs.values().map(|x| x.0 as u32).max().unwrap_or(0),
        run_seq: None,
        run: None,
        run_lanes: HashMap::default(),
        wave_scratch: None,
        wave_seq: None,
        wave_lane_seq: None,
        lds_since: [true; 3],
        lockstep: false,
        lds_phase: 0,
        cf_depth: 0,
        exec_set: false,
        lds_hazards_nested: 0,
        loop_ctr: None,
        cross_lane_reads: 0,
        ballot_regs: BTreeSet::new(),
        ballot_vars: HashMap::default(),
        ballot_hi_vars: HashMap::default(),
        ballot_wg: false,
        ballot_valid: BTreeSet::new(),
        in_write_mask: false,
        walked: if spec.stage == Stage::Compute && n_local <= 64 { walked(code) } else { BTreeSet::new() },
        at_walked: false,
        lane_lds: None,
        aside: spec.stage != Stage::Compute && lanes::aside(code),
        slots: BTreeMap::new(),
        lane_id: None,
        sg_lane_var: None,
        lane_slots: HashMap::default(),
        active_cache: None,
        reg_cache: HashMap::default(),
        cast_cache: HashMap::default(),
        known_ty: HashMap::default(),
        cache_blk: None,
        cached: true,
        warnings: Vec::new(),
        mrt_mask: 0,
        dist: if spec.stage == Stage::Vertex { dist_layout(spec.vs_out_cntl) } else { DistLayout::default() },
        out_clip: None,
        out_cull: None,
        pc_var: 0,
        exit_block: None,
        exec_written: code.iter().any(may_write_exec),
        wave_sync: false,
        mem: memory::Memory::of(program),
        img: images::Images::default(),
        shapes: shapes::Shapes::of(code, plan, variant, Some(spec.stage)),
        moves: None,
    };
    if spec.barycentric && spec.stage == Stage::Pixel && (!tr.pervertex.is_empty() || spec.ps_input_addr & 0x77 != 0) {
        tr.b.capability(Capability::FragmentBarycentricKHR);
        tr.b.extension("SPV_KHR_fragment_shader_barycentric");
    }
    memory::declare(&mut tr)?;
    // Control flow (planned here: it decides how ballots are kept).
    let starts = block_starts(code);
    let ranges = block_ranges(code, &starts);
    // (Programs reading compare masks as data need the lanes that branched past a construct to rejoin the others at its merge: maximal reconvergence, where the card's driver has it. Without it
    // they are built the same: drivers bring lanes together there by themselves, and always have, only nobody promises it. Until 2026-12-26 such cards got the loop over all blocks instead, where
    // lanes come to a block in different turns: `xprindexculling` then left out triangles of the static world, whole walls of it.)
    let ballots = spec.wave_ballot && spec.stage == Stage::Compute && (n_local <= spec.subgroup_size || tr.wave) && !mask_data_regs(code).is_empty();
    let cf_plan = (starts.len() > 1).then(|| cfg::plan(code, &starts, &ranges));
    let structured = starts.len() == 1 || matches!(&cf_plan, Some(Ok(_)));
    if let Some(Err(why)) = &cf_plan {
        tr.warn(format!("control flow kept as a dispatcher loop: {why}"));
    }
    tr.lockstep = spec.stage == Stage::Compute && !tr.wave && structured;
    let fn_ty = tr.b.type_function(void, []);
    // (Helper functions come before the entry point: memory's format reader.)
    memory::functions(&mut tr, code)?;
    let func = e(tr.b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty))?;
    e(tr.b.begin_block(None))?;
    let (fu, fb) = (tr.t.fn_u32, tr.t.fn_bool);
    let var = |tr: &mut T, ty: Word| tr.b.variable(ty, None, StorageClass::Function, None);
    for _ in 0..128 {
        let v = var(&mut tr, fu);
        tr.sgpr.push(v);
    }
    for _ in 0..256 {
        let v = var(&mut tr, fu);
        tr.vgpr.push(v);
    }
    tr.scc = var(&mut tr, fb);
    tr.pc_var = var(&mut tr, fu);
    let lds_i = var(&mut tr, fu);
    if tr.wave {
        tr.wave_seq = Some(var(&mut tr, fu));
        tr.wave_lane_seq = Some(var(&mut tr, fu));
        tr.run_seq = Some(var(&mut tr, fu));
        let pcs: Vec<u32> = code.iter().filter(|i| i.vop3_equiv() == Some(0x101) && tr.lane_runs.contains_key(&i.pc)).map(|i| i.pc).collect();
        for pc in pcs {
            let v = var(&mut tr, fu);
            tr.run_lanes.insert(pc, v);
        }
    }
    let zero = tr.u(0);
    tr.loop_ctr = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(zero)));
    if let Some(m) = &variant.moves {
        let f = moves::find(code, plan, m).ok_or("it moves nothing")?;
        moves::declare(&mut tr, f);
    }
    if ballots {
        // Subgroup ballots within one subgroup of the card, workgroup ballots (wave mode) beyond it.
        tr.ballot_wg = n_local > spec.subgroup_size;
        for r in mask_data_regs(code) {
            tr.ballot_regs.insert(r);
            let v = var(&mut tr, fu);
            tr.ballot_vars.insert(r, v);
            if tr.ballot_wg || n_local > 32 {
                let h = var(&mut tr, fu);
                tr.ballot_hi_vars.insert(r, h);
            }
        }
    }
    for ins in code {
        if let Some((true, vgpr, lane)) = ins.const_lane_op() {
            if !tr.lane_slots.contains_key(&(vgpr as u32, lane)) {
                let v = var(&mut tr, fu);
                tr.lane_slots.insert((vgpr as u32, lane), v);
            }
        }
    }
    // Initial state.
    let f = tr.bool_c(false);
    tr.set_scc(f)?;
    let (one, zero) = (tr.u(1), tr.u(0));
    tr.set_sreg(gcn::OP_EXEC_LO as u32, one)?;
    for r in [gcn::OP_EXEC_HI, gcn::OP_VCC_LO, gcn::OP_VCC_HI, gcn::OP_M0] {
        tr.set_sreg(r as u32, zero)?;
    }
    tr.exec_set = false;
    let many = if variant.many && spec.stage == Stage::Compute { Some(memory::many(&mut tr)?) } else { None };
    for i in 0..spec.user_sgprs.min(16) as u32 {
        let v = match &many {
            Some(m) => m.0[i as usize],
            None => memory::user_register(&mut tr, i)?,
        };
        tr.set_sreg(i, v)?;
    }
    tr.group = many.map(|m| m.1);
    stage::inputs(&mut tr)?;
    if let Some(r) = variant.record {
        stage::record(&mut tr, r as u32)?;
        if variant.inside && spec.stage == Stage::Pixel {
            inside::drop_outside(&mut tr, r as u32)?;
        }
    }
    if tr.wave {
        // (Behind the exchange buffers of single reads, two sets of buffers for the longest run of reads.)
        let n = tr.u(T::SCRATCH_DWORDS + 2 * tr.run_most * 64);
        let arr = tr.b.type_array(tr.t.u32, n);
        let pt = tr.b.type_pointer(None, StorageClass::Workgroup, arr);
        tr.wave_scratch = Some(tr.global_var(pt, StorageClass::Workgroup));
    }
    zero_lds(&mut tr, lds_i)?;
    if tr.wave {
        tr.wave_init()?;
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
    // (Only what the position needs, where that is all that counts.)
    let only = if variant.position { Some(crate::sameness::of(program)?.needs) } else { None };
    if only.as_ref().is_some_and(|l| l.is_empty() || starts.len() != 1) {
        return Err("a position that isn't understood".into());
    }
    // Body.
    match &cf_plan {
        _ if starts.len() == 1 => {
            for ins in code {
                if ins.is_endpgm() {
                    break;
                }
                if only.as_ref().is_some_and(|l| l.binary_search(&ins.pc).is_err()) {
                    continue;
                }
                translate_inst(&mut tr, ins)?;
            }
            images::ask(&mut tr)?;
            ok(tr.b.ret())?;
        }
        Some(Ok(p)) => cfg::emit(&mut tr, code, &ranges, &p.nodes, None, None)?,
        _ => emit_dispatch_loop(&mut tr, code, &starts)?,
    }
    ok(tr.b.end_function())?;

    let model = match spec.stage {
        Stage::Vertex => ExecutionModel::Vertex,
        Stage::Pixel => ExecutionModel::Fragment,
        Stage::Compute => ExecutionModel::GLCompute,
    };
    let writes = tr.mem.writes || tr.img.writes;
    // (Every variable of the module belongs to the interface from SPIR-V 1.4 on.)
    let iface: Vec<Word> = tr.b.module_ref().types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::Variable).filter_map(|i| i.result_id).collect();
    tr.b.entry_point(model, func, "main", iface);
    match spec.stage {
        Stage::Pixel => {
            tr.b.execution_mode(func, ExecutionMode::OriginUpperLeft, []);
            if tr.out_depth.is_some() {
                tr.b.execution_mode(func, ExecutionMode::DepthReplacing, []);
            } else if spec.early_tests && (writes || tr.wishes) {
                // (Only with side effects: without them the order of the tests can't be seen.)
                tr.b.execution_mode(func, ExecutionMode::EarlyFragmentTests, []);
            }
        }
        Stage::Compute => {
            let l = if tr.wave_pad { [64, 1, 1] } else { spec.cs_local_size };
            tr.b.execution_mode(func, ExecutionMode::LocalSize, l);
        }
        Stage::Vertex => {}
    }
    if spec.denorm_flush32 {
        tr.b.capability(Capability::DenormFlushToZero);
        tr.b.execution_mode(func, ExecutionMode::DenormFlushToZero, [32]);
    }
    if spec.keep_nan {
        tr.b.capability(Capability::SignedZeroInfNanPreserve);
        tr.b.execution_mode(func, ExecutionMode::SignedZeroInfNanPreserve, [32]);
    }
    let subgroups = uses_subgroup_ops(tr.b.module_ref());
    if spec.max_reconverge && subgroups {
        tr.b.extension("SPV_KHR_maximal_reconvergence");
        tr.b.execution_mode(func, ExecutionMode::MaximallyReconvergesKHR, []);
    }
    let wanted = !tr.wave && (tr.lds_hazards_nested > 0 || tr.cross_lane_reads > 0) && wave_capable(code, spec);
    let cross_lane_reads = tr.cross_lane_reads;
    if tr.lds_hazards_nested > 0 {
        let n = tr.lds_hazards_nested;
        tr.warn(format!("{n} switches between reading and writing group memory inside control flow left without a barrier"));
    }
    let wave64 = (tr.lds_hazards_nested > 0 || (!tr.ballot_vars.is_empty() && !tr.ballot_wg && n_local > 32)) && !tr.wave;
    let mut module = tr.b.module();
    if spec.stage == Stage::Vertex {
        no_contraction(&mut module);
    }
    let out = Shader {
        spirv: module.assemble(),
        stage: spec.stage,
        targets: tr.mrt_mask as u8,
        whole_targets: (0..8).filter(|&m| spec.mrt[m].class == 2).fold(0, |a, m| a | 1 << m),
        writes_depth: tr.out_depth.is_some(),
        writes_memory: writes,
        outputs: program.exports.iter().filter(|p| tr.out_params.contains_key(&(p.semantic as u32))).fold(0, |a, p| a | 1 << p.semantic),
        inputs: tr.in_attrs.keys().fold(0, |a, &i| a | 1u32 << program.pixel_inputs[i as usize].semantic),
        corners: tr.corners,
        wave: tr.wave,
        wave64,
        subgroups,
        structured,
        images: tr.shapes.list(),
        sources: sources::of(plan, &tr.shapes.list()),
        reach: reach::of(plan, code),
        formats: Formats::of(tr.mem.formats.into_iter().map(|x| x.0).collect()),
        warnings: tr.warnings,
    };
    Ok((out, WaveWant { wanted, cross_lane_reads }))
}

/// A test (`SOTC_HEAT=others`): only pixel programs and those whose lanes run as one say what they read.
fn heat_others() -> bool {
    static OTHERS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OTHERS.get_or_init(|| std::env::var("SOTC_HEAT").is_ok_and(|v| v == "others"))
}

fn translate_inst(tr: &mut T, ins: &Inst) -> R<()> {
    tr.mem.pc = ins.pc;
    for (i, &(pc, reg)) in tr.variant.probes.iter().enumerate() {
        if pc == ins.pc {
            memory::probe(tr, i as u32, reg)?;
        }
    }
    for (pc, reg, v) in tr.variant.probe_sets.clone() {
        if pc == ins.pc {
            let k = tr.u(v);
            if reg >= 256 { tr.set_vreg(reg as u32 - 256, k)? } else { tr.set_sreg(reg as u32, k)? }
        }
    }
    tr.at_walked = tr.walked.contains(&ins.pc);
    match ins.enc {
        Enc::Sop2 | Enc::Sop1 | Enc::Sopc | Enc::Sopk | Enc::Sopp => alu::scalar(tr, ins),
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 => alu::vector(tr, ins),
        Enc::Smrd => memory::scalar(tr, ins),
        Enc::Vintrp => stage::interp(tr, ins),
        Enc::Mubuf | Enc::Mtbuf => memory::buffer(tr, ins),
        Enc::Mimg => images::image(tr, ins),
        Enc::Exp => stage::export(tr, ins),
        Enc::Ds => lanes::ds(tr, ins),
        Enc::Flat => Err(format!("{:#x}: FLAT instructions", ins.pc)),
    }
}

/// The vector registers an image instruction takes its address from, for an image of that shape.
pub fn image_address(i: &Inst, s: Shape) -> u16 {
    shapes::address_words(i, images::coord_count(s) as u16)
}

/// Which buffers its lanes hand something through (`handed`).
pub fn handed_of(code: &[u32], user_registers: u16) -> R<handed::Handed> {
    let code = gcn::decode_program(code).map_err(|x| x.0)?;
    let plan = gcn::analysis::analyze_ex(&code, user_registers, memory::CODE_BASE, true);
    Ok(handed::find(&plan, &code))
}

pub fn image_uses(code: &[u32], user_registers: u16) -> R<Vec<(u32, ImageUse)>> {
    let code = gcn::decode_program(code).map_err(|x| x.0)?;
    let plan = gcn::analysis::analyze_ex(&code, user_registers, memory::CODE_BASE, true);
    let s = shapes::Shapes::of(&code, &plan, &Variant::default(), None);
    Ok(code.iter().filter(|i| i.enc == Enc::Mimg).filter_map(|i| Some((i.pc, s.get(plan.inst_res.get(&i.pc)?.0)?))).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENDPGM: u32 = 0xBF81_0000;
    /// `v_cmp_ne_u32 s[d:d+1], 0, v6`
    fn compare(d: u32) -> [u32; 2] {
        [0xD000_0000 | 0xC5 << 17 | d, 128 | 262 << 9]
    }
    fn sop1(op: u32, d: u32, s: u32) -> u32 {
        0xBE80_0000 | d << 16 | op << 8 | s
    }

    /// Registers put aside in the group's memory: each lane at four times its number, the row in the instruction.
    #[test]
    fn registers_put_aside_are_known() {
        let vop3 = |op: u32, d: u32, a: u32, b: u32| [0xD000_0000 | op << 17 | d, a | b << 9];
        let (hi, lo) = (vop3(0x124, 5, 193, 128), 35 << 25 | 5 << 17 | 5 << 9 | 193u32);
        let shift = |n: u32| 26 << 25 | 5 << 17 | 5 << 9 | n;
        let ds = |op: u32, row: u32, d: u32| [0xD800_0000 | op << 18 | row << 8, 5 | 6 << 8 | d << 24];
        let (w, r) = (ds(13, 0, 0), ds(54, 1, 7));
        let code = gcn::decode_program(&[hi[0], hi[1], lo, shift(130), w[0], w[1], r[0], r[1], ENDPGM]).unwrap();
        assert_eq!(code.iter().map(|i| i.name()).collect::<Vec<_>>()[..6], ["v_mbcnt_hi_u32_b32", "v_mbcnt_lo_u32_b32", "v_lshlrev_b32", "ds_write_b32", "ds_read_b32", "s_endpgm"]);
        assert!(lanes::aside(&code));
        // Another address, or none of it at all.
        assert!(!lanes::aside(&gcn::decode_program(&[hi[0], hi[1], lo, shift(131), w[0], w[1], ENDPGM]).unwrap()));
        assert!(!lanes::aside(&gcn::decode_program(&[lo, shift(130), w[0], w[1], ENDPGM]).unwrap()));
        assert!(!lanes::aside(&gcn::decode_program(&[hi[0], hi[1], lo, shift(130), ENDPGM]).unwrap()));
    }

    #[test]
    fn masks_that_are_walked_are_known() {
        // Every lane looks at a thing of its own; then all go through what was found: v_cmp_ne_u32 s[14:15], 0, v6; s_cmp_lg_u32 s14, 0; s_ff1_i32_b32 s3, s14.
        let [a, b] = compare(14);
        let code = gcn::decode_program(&[a, b, 0xBF07_800E, sop1(19, 3, 14), ENDPGM]).unwrap();
        assert_eq!(code[0].name(), "v_cmp_ne_u32");
        assert_eq!(code[1].name(), "s_cmp_lg_u32");
        assert_eq!(code[2].name(), "s_ff1_i32_b32");
        assert_eq!(walked(&code).into_iter().collect::<Vec<_>>(), [code[0].pc]);
        // Each lane goes by its own answer: s_and_saveexec_b64 s[2:3], s[14:15].
        let code = gcn::decode_program(&[a, b, sop1(36, 2, 14), sop1(19, 3, 14), ENDPGM]).unwrap();
        assert_eq!(code[1].name(), "s_and_saveexec_b64");
        assert!(walked(&code).is_empty());
        // Something else lies in the register by then: s_mov_b32 s14, s1.
        let code = gcn::decode_program(&[a, b, sop1(3, 14, 1), sop1(19, 3, 14), ENDPGM]).unwrap();
        assert_eq!(code[1].name(), "s_mov_b32");
        assert!(walked(&code).is_empty());
    }
}
