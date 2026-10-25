//! Which `v_readfirstlane_b32` read a value every lane of the wave holds
//! (`Spec::uniform_lanes`): in wave mode a first-lane read goes through the
//! lane-exchange scratch with a workgroup barrier (`wave_read_first`); of a
//! uniform value each invocation can take its own. A pass over a tiled
//! ambient-shadow kernel's item list read twelve such values per item: 12
//! barriers per item and tile, 9.6 ms of GPU time a frame, 1.7 ms without
//! them (cs 0x105fcedd00, run 20261025-224823 / -230232).
//!
//! A forward dataflow over the program's blocks, conservative everywhere:
//! - EXEC is known full at entry (a whole 64-invocation workgroup; the
//!   caller does not ask for padded ones) and through the save/restore
//!   idioms (`s_*_saveexec_b64` saving a full mask, `s_mov_b64 exec, sN` of
//!   one, `-1`); any other EXEC write makes it unknown.
//! - A VGPR is uniform when it was written while EXEC was full, by an
//!   operation computing the same in every lane from uniform inputs: SGPRs,
//!   constants, uniform VGPRs (the multiply-accumulates' destination too),
//!   lane masks that are uniform (all ones or all zeros: compares and carries
//!   of uniform inputs under full EXEC, saved full masks), or an LDS read at
//!   a uniform address (wave mode separates LDS accesses by barriers: every
//!   lane reads the same contents). Writes under partial EXEC leave the
//!   inactive lanes' old values: not uniform. Lane-dependent sources -- the
//!   initial thread ids, `v_mbcnt`, `v_writelane`, `v_movrel*`, memory loads,
//!   returning atomics, swizzles and permutes, GDS -- are not uniform.
//! - At joins only what holds on every incoming path holds.
//!
//! SGPRs are uniform by construction (scalar results are the same in every
//! invocation), so a first-lane read of a uniform VGPR is that VGPR.

use crate::{Enc, Inst, OP_VGPR0};
use std::collections::{BTreeSet, HashMap, VecDeque};

/// VCC's operand code (its low half), the index masks are tracked under.
const VCC: u16 = 106;
const EXEC: u16 = 126;
/// Inline constants 0 and -1 (all-zeros and all-ones masks).
const ZERO: u16 = 128;
const ALL_ONES: u16 = 193;

#[derive(Clone, PartialEq)]
struct Facts {
    exec_full: bool,
    /// By SGPR pair base (bit n: s[n:n+1]; bit 106: VCC): holds a saved full
    /// EXEC, and holds a uniform lane mask.
    full: u128,
    umask: u128,
    /// Uniform VGPRs.
    v: [u64; 4],
}

impl Facts {
    fn meet(&mut self, o: &Facts) -> bool {
        let before = self.clone();
        self.exec_full &= o.exec_full;
        self.full &= o.full;
        self.umask &= o.umask;
        for (a, b) in self.v.iter_mut().zip(o.v) {
            *a &= b;
        }
        *self != before
    }
    fn vu(&self, r: u16) -> bool {
        r < 256 && self.v[r as usize >> 6] >> (r & 63) & 1 != 0
    }
    fn set_v(&mut self, r: u16, u: bool) {
        if r < 256 {
            let (w, b) = (r as usize >> 6, r & 63);
            if u {
                self.v[w] |= 1 << b;
            } else {
                self.v[w] &= !(1 << b);
            }
        }
    }
    /// A source operand as data: SGPRs, VCC, EXEC, M0, constants and
    /// literals are the same in every lane; VGPRs as tracked.
    fn src_u(&self, op: u16) -> bool {
        op < OP_VGPR0 || self.vu(op - OP_VGPR0)
    }
    fn pair_bit(op: u16) -> Option<u32> {
        (op < 104 || op == VCC).then_some((op & !1) as u32)
    }
    fn is_full(&self, op: u16) -> bool {
        op == ALL_ONES || (op == EXEC && self.exec_full) || Self::pair_bit(op).is_some_and(|b| self.full >> b & 1 != 0)
    }
    fn is_umask(&self, op: u16) -> bool {
        op == ZERO || self.is_full(op) || Self::pair_bit(op).is_some_and(|b| self.umask >> b & 1 != 0)
    }
    /// SGPR `op` (a 32-bit half or a pair) written with no mask facts.
    fn clear_s(&mut self, op: u16) {
        if let Some(b) = Self::pair_bit(op) {
            self.full &= !(1 << b);
            self.umask &= !(1 << b);
        }
    }
    fn set_mask(&mut self, op: u16, uniform: bool, full: bool) {
        self.clear_s(op);
        if let Some(b) = Self::pair_bit(op) {
            if uniform {
                self.umask |= 1 << b;
            }
            if full {
                self.full |= 1 << b;
            }
        }
    }
}

/// VGPRs a VALU result covers beyond the first (64-bit results and the like),
/// as `analysis::step` counts them.
fn valu_width(ins: &Inst, op: u16) -> u16 {
    match ins.enc {
        Enc::Vop1 => {
            if matches!(ins.op, 4 | 16 | 22..=26 | 37..=41 | 47 | 48 | 61..=63) {
                2
            } else {
                1
            }
        }
        Enc::Vop3 => match op {
            0x175 => 4,
            0x14C | 0x15F..=0x168 | 0x16E | 0x170 | 0x172..=0x177 => 2,
            o if o >= 0x180 && matches!(o - 0x180, 4 | 16 | 22..=26 | 37..=41 | 47 | 48 | 61..=63) => 2,
            _ => 1,
        },
        _ => 1,
    }
}

/// Updates `f` across `ins`; `rfl` gets the pc of a first-lane read of a
/// uniform value.
fn step(f: &mut Facts, ins: &Inst, rfl: &mut Option<&mut BTreeSet<u32>>) -> Result<(), ()> {
    let full = f.exec_full;
    match ins.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => {
            let d = ins.sdst();
            let name = ins.name();
            let (a, b) = (ins.ssrc0(), if ins.enc == Enc::Sop2 { ins.ssrc1() } else { 0 });
            if name.ends_with("_saveexec_b64") {
                // (sdst gets the old EXEC; EXEC is combined with ssrc0.)
                let src_full = f.is_full(a);
                f.set_mask(d, full, full);
                f.exec_full = match name.as_str() {
                    "s_and_saveexec_b64" => full && src_full,
                    "s_or_saveexec_b64" => full || src_full,
                    "s_orn2_saveexec_b64" => full && src_full,
                    _ => false,
                };
                return Ok(());
            }
            if matches!(name.as_str(), "s_setpc_b64" | "s_swappc_b64" | "s_cbranch_join" | "s_movreld_b32" | "s_movreld_b64") {
                // (Indirect control flow or SGPR-indexed writes: no facts.)
                return Err(());
            }
            let (u, fl) = match name.as_str() {
                "s_mov_b64" => (f.is_umask(a), f.is_full(a)),
                "s_not_b64" => (f.is_umask(a), false),
                "s_and_b64" => (f.is_umask(a) && f.is_umask(b), f.is_full(a) && f.is_full(b)),
                "s_or_b64" => (f.is_umask(a) && f.is_umask(b), f.is_full(a) || f.is_full(b)),
                "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64" | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" => (f.is_umask(a) && f.is_umask(b), false),
                _ => (false, false),
            };
            if d == EXEC || d == EXEC + 1 {
                f.exec_full = d == EXEC && name.ends_with("_b64") && fl;
            } else {
                f.set_mask(d, u, fl);
            }
        }
        Enc::Smrd => {
            for k in 0..16 {
                f.clear_s(ins.sdst() + k);
            }
        }
        Enc::Sopc | Enc::Sopp | Enc::Exp => {}
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc => {
            let Some(op) = ins.vop3_equiv() else { return Err(()) };
            let vop3 = ins.enc == Enc::Vop3;
            let nsrc = match ins.enc {
                Enc::Vop1 => 1,
                Enc::Vop3 => 3,
                _ => 2,
            };
            let srcs_u = (0..nsrc).all(|i| f.src_u(ins.src(i)));
            if op <= 0xFF {
                // Compares: a lane mask in VCC (VOPC) or sdst (VOP3); the x
                // forms write EXEC too.
                let u = full && f.src_u(ins.src(0)) && f.src_u(ins.src(1));
                f.set_mask(if vop3 { ins.sdst() } else { VCC }, u, false);
                if ins.name().starts_with("v_cmpx") || ins.name().starts_with("v_cmpsx") {
                    f.exec_full = false;
                }
                return Ok(());
            }
            match op {
                0x180 => {}
                // v_readfirstlane_b32 / v_readlane_b32: an SGPR destination.
                0x182 | 0x101 => {
                    if op == 0x182 && f.src_u(ins.src(0)) {
                        if let Some(set) = rfl.as_mut() {
                            set.insert(ins.pc);
                        }
                    }
                    f.clear_s(ins.vdst());
                }
                // v_writelane_b32, v_mbcnt_lo/hi, v_movrels: lane-dependent.
                0x102 | 0x123 | 0x124 | 0x1C3 => f.set_v(ins.vdst(), false),
                // v_movreld / v_movrelsd: an M0-indexed destination.
                0x1C2 | 0x1C4 => f.v = [0; 4],
                _ => {
                    // (Masks read per lane, and destinations read as an
                    // accumulator.)
                    let mask = match op {
                        0x100 | 0x128..=0x12A => Some(if vop3 { ins.src(2) } else { VCC }),
                        0x16F | 0x170 => Some(VCC),
                        _ => None,
                    };
                    let acc = matches!(op, 0x106 | 0x11F | 0x12C);
                    let mut u = full && srcs_u && mask.is_none_or(|m| f.is_umask(m)) && (!acc || f.vu(ins.vdst()));
                    // (VOP2 forms of the mask readers and carries name VCC;
                    // their VOP3 src2 is the mask, not a value.)
                    if vop3 && mask.is_some() {
                        u = full && f.src_u(ins.src(0)) && f.src_u(ins.src(1)) && mask.is_some_and(|m| f.is_umask(m)) && (!acc || f.vu(ins.vdst()));
                    }
                    let d = ins.vdst();
                    for k in 0..valu_width(ins, op) {
                        f.set_v(d + k, u);
                    }
                    // Carry and scale outputs: VCC (VOP2) or sdst (VOP3b).
                    if matches!(op, 0x125..=0x12A) || (vop3 && ins.is_vop3b()) {
                        f.set_mask(if vop3 { ins.sdst() } else { VCC }, u, false);
                    }
                }
            }
        }
        Enc::Ds => {
            let name = ins.name();
            let d = ins.vdst();
            if ins.ds_gds() {
                for k in 0..4 {
                    f.set_v(d + k, false);
                }
            } else if name.starts_with("ds_read") {
                let n = if name.contains("b128") || name.starts_with("ds_read2_b64") || name.starts_with("ds_read2st64_b64") {
                    4
                } else if name.contains("b96") {
                    3
                } else if name.contains("b64") || name.starts_with("ds_read2") {
                    2
                } else {
                    1
                };
                let u = full && f.vu(ins.ds_addr());
                for k in 0..n {
                    f.set_v(d + k, u);
                }
            } else if name.contains("_rtn") || ["ds_swizzle", "ds_permute", "ds_bpermute", "ds_consume", "ds_append", "ds_ordered", "ds_condxchg"].iter().any(|p| name.starts_with(p)) {
                for k in 0..4 {
                    f.set_v(d + k, false);
                }
            }
        }
        Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat => {
            let name = ins.name();
            if ins.enc == Enc::Flat || ["load", "atomic", "sample", "gather", "resinfo", "lod"].iter().any(|p| name.contains(p)) {
                let d = ins.mem_vdata();
                for k in 0..5 {
                    f.set_v(d + k, false);
                }
            }
        }
        Enc::Vintrp => f.set_v(ins.vdst(), false),
    }
    Ok(())
}

/// The pcs of the `v_readfirstlane_b32` in `code` whose source every lane
/// of a whole 64-invocation wave holds (empty when the program has indirect
/// control flow or instructions the pass cannot follow).
pub fn uniform_readfirstlanes(code: &[Inst]) -> BTreeSet<u32> {
    let n = code.len();
    if n == 0 {
        return BTreeSet::new();
    }
    // Basic blocks (as `analysis::analyze_with` builds them).
    let index: HashMap<u32, usize> = code.iter().enumerate().map(|(i, ins)| (ins.pc, i)).collect();
    let mut starts = BTreeSet::new();
    starts.insert(0usize);
    for (i, ins) in code.iter().enumerate() {
        if let Some(t) = ins.branch_target() {
            match index.get(&t) {
                Some(&j) => {
                    starts.insert(j);
                }
                None => return BTreeSet::new(),
            }
            if i + 1 < n {
                starts.insert(i + 1);
            }
        }
        if ins.is_endpgm() && i + 1 < n {
            starts.insert(i + 1);
        }
    }
    let starts: Vec<usize> = starts.into_iter().collect();
    let block_at: HashMap<usize, usize> = starts.iter().enumerate().map(|(b, &s)| (s, b)).collect();
    let end = |b: usize| starts.get(b + 1).copied().unwrap_or(n);
    let succ: Vec<Vec<usize>> = (0..starts.len())
        .map(|b| {
            let e = end(b);
            let last = &code[e - 1];
            let mut v = Vec::new();
            if last.is_endpgm() {
                return v;
            }
            match last.branch_target() {
                Some(t) => {
                    v.push(block_at[&index[&t]]);
                    if last.op != 2 && e < n {
                        v.push(block_at[&e]);
                    }
                }
                None if e < n => v.push(b + 1),
                None => {}
            }
            v
        })
        .collect();
    let init = Facts { exec_full: true, full: 0, umask: 0, v: [0; 4] };
    let mut entry: Vec<Option<Facts>> = vec![None; starts.len()];
    entry[0] = Some(init);
    let mut work: VecDeque<usize> = VecDeque::from([0]);
    let mut queued = vec![false; starts.len()];
    queued[0] = true;
    while let Some(b) = work.pop_front() {
        queued[b] = false;
        let mut f = entry[b].clone().unwrap();
        for ins in &code[starts[b]..end(b)] {
            if step(&mut f, ins, &mut None).is_err() {
                return BTreeSet::new();
            }
        }
        for &s in &succ[b] {
            let changed = match &mut entry[s] {
                None => {
                    entry[s] = Some(f.clone());
                    true
                }
                Some(old) => old.meet(&f),
            };
            if changed && !queued[s] {
                queued[s] = true;
                work.push_back(s);
            }
        }
    }
    // The converged facts at each first-lane read.
    let mut out = BTreeSet::new();
    for b in 0..starts.len() {
        let Some(mut f) = entry[b].clone() else { continue };
        let mut rfl = Some(&mut out);
        for ins in &code[starts[b]..end(b)] {
            if step(&mut f, ins, &mut rfl).is_err() {
                return BTreeSet::new();
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
    }
    fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | (vdst << 17) | (op << 9) | src0
    }
    fn vop2(op: u32, vdst: u32, vsrc1: u32, src0: u32) -> u32 {
        (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
    }
    fn vopc(op: u32, vsrc1: u32, src0: u32) -> u32 {
        0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
    }
    /// A DS instruction: two words.
    fn ds(op: u32, vdst: u32, addr: u32) -> [u32; 2] {
        [0xD800_0000 | (op << 18), (vdst << 24) | addr]
    }
    const V: u32 = 256;
    const ENDPGM: u32 = 0xBF81_0000;

    fn run(words: &[u32], names: &[&str]) -> (Vec<Inst>, BTreeSet<u32>) {
        let code = crate::decode_program(words).unwrap();
        let got: Vec<String> = code.iter().map(|i| i.name()).collect();
        assert_eq!(got, names, "the encodings decode as intended");
        let set = uniform_readfirstlanes(&code);
        (code, set)
    }

    #[test]
    fn scalar_values_are_uniform_lane_ids_are_not() {
        // v_mov_b32 v1, s0; v_readfirstlane s1, v1; v_readfirstlane s2, v0
        let (code, set) = run(&[vop1(1, 1, 0), vop1(2, 1, V + 1), vop1(2, 2, V), ENDPGM], &["v_mov_b32", "v_readfirstlane_b32", "v_readfirstlane_b32", "s_endpgm"]);
        assert!(set.contains(&code[1].pc));
        assert!(!set.contains(&code[2].pc));
    }

    #[test]
    fn partial_exec_writes_are_not_uniform_until_exec_is_restored() {
        // v_cmp_lt_u32 vcc, s0, v0 (per lane); s_and_saveexec_b64 s[2:3], vcc;
        // v_mov_b32 v1, s0 (partial EXEC); v_readfirstlane s4, v1;
        // s_mov_b64 exec, s[2:3] (the saved full EXEC); v_mov_b32 v1, s0;
        // v_readfirstlane s4, v1
        let words = [vopc(0xC1, 0, 0), sop1(36, 2, 106), vop1(1, 1, 0), vop1(2, 4, V + 1), sop1(4, 126, 2), vop1(1, 1, 0), vop1(2, 4, V + 1), ENDPGM];
        let (code, set) = run(&words, &["v_cmp_lt_u32", "s_and_saveexec_b64", "v_mov_b32", "v_readfirstlane_b32", "s_mov_b64", "v_mov_b32", "v_readfirstlane_b32", "s_endpgm"]);
        assert!(!set.contains(&code[3].pc));
        assert!(set.contains(&code[6].pc));
    }

    #[test]
    fn lds_reads_at_uniform_addresses_and_carries_stay_uniform() {
        // v_mov_b32 v1, s0; ds_read_b32 v2, v1; v_readfirstlane s1, v2;
        // ds_read_b32 v3, v0 (per-lane address); v_readfirstlane s2, v3;
        // v_add_i32 v4, vcc, s1, v2; v_mov_b32 v5, s2;
        // v_addc_u32 v6, vcc, 0, v5, vcc; v_readfirstlane s3, v6
        let mut words = vec![vop1(1, 1, 0)];
        words.extend(ds(54, 2, 1));
        words.push(vop1(2, 1, V + 2));
        words.extend(ds(54, 3, 0));
        words.push(vop1(2, 2, V + 3));
        words.extend([vop2(37, 4, 2, 1), vop1(1, 5, 2), vop2(40, 6, 5, 128), vop1(2, 3, V + 6), ENDPGM]);
        let (code, set) = run(&words, &["v_mov_b32", "ds_read_b32", "v_readfirstlane_b32", "ds_read_b32", "v_readfirstlane_b32", "v_add_i32", "v_mov_b32", "v_addc_u32", "v_readfirstlane_b32", "s_endpgm"]);
        assert!(set.contains(&code[2].pc));
        assert!(!set.contains(&code[4].pc));
        assert!(set.contains(&code[8].pc));
    }

    #[test]
    fn lane_dependent_ops_and_accumulators_are_not_uniform() {
        // v_mbcnt_lo_u32_b32 v1, -1, v? ; v_readfirstlane s1, v1;
        // v_mov_b32 v2, v0; v_mac_f32 v2, s0, v(s1 as v3: uniform v3 first)
        let words = [vop2(35, 1, 0, 193), vop1(2, 1, V + 1), vop1(1, 3, 0), vop1(1, 2, V), vop2(31, 2, 3, 0), vop1(2, 2, V + 2), ENDPGM];
        let (code, set) = run(&words, &["v_mbcnt_lo_u32_b32", "v_readfirstlane_b32", "v_mov_b32", "v_mov_b32", "v_mac_f32", "v_readfirstlane_b32", "s_endpgm"]);
        assert!(!set.contains(&code[1].pc));
        // (v_mac_f32 v2 += s0 * v3: v3 uniform, but v2 held a lane id.)
        assert!(!set.contains(&code[5].pc));
    }

    #[test]
    fn a_loop_that_makes_a_value_lane_dependent_is_followed() {
        // v_mov_b32 v1, s0
        // loop: v_readfirstlane s1, v1; v_mov_b32 v1, v0; s_cbranch_scc1 loop
        let words = [vop1(1, 1, 0), vop1(2, 1, V + 1), vop1(1, 1, V), 0xBF85_FFFD, ENDPGM];
        let (code, set) = run(&words, &["v_mov_b32", "v_readfirstlane_b32", "v_mov_b32", "s_cbranch_scc1", "s_endpgm"]);
        assert!(!set.contains(&code[1].pc), "the back edge brings a lane id");
    }
}
