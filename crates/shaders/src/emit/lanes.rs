//! Group memory (LDS) and values passed between lanes.

use super::{R, Stage, T, e};
use gcn::Inst;
use rspirv::spirv::{self, Capability, StorageClass, Word};

/// Words of the stand-in for a graphics program's group memory, for each invocation.
pub const LANE_LDS_DWORDS: u32 = 256;

/// Emits `f` in a block executed only when `act` holds.
pub(super) fn guarded(tr: &mut T, act: Word, f: &mut dyn FnMut(&mut T) -> R<()>) -> R<()> {
    let merge = tr.b.id();
    let body = tr.b.id();
    tr.b.selection_merge(merge, spirv::SelectionControl::NONE).map_err(|x| format!("{x:?}"))?;
    tr.b.branch_conditional(act, body, merge, []).map_err(|x| format!("{x:?}"))?;
    e(tr.b.begin_block(Some(body)))?;
    f(tr)?;
    tr.b.branch(merge).map_err(|x| format!("{x:?}"))?;
    e(tr.b.begin_block(Some(merge)))?;
    Ok(())
}

/// DS atomic `base` (0 add, 1 sub, 5..11 min/max/and/or/xor) on `p`;
/// returns the pre-op value, or None for unsupported operations.
fn ds_atomic(tr: &mut T, base: u16, p: Word, scope: spirv::Scope, v: Word) -> R<Option<Word>> {
    let u = tr.t.u32;
    let scope = tr.u(scope as u32);
    let sem = tr.u(0);
    Ok(Some(match base {
        0 => e(tr.b.atomic_i_add(u, None, p, scope, sem, v))?,
        1 => e(tr.b.atomic_i_sub(u, None, p, scope, sem, v))?,
        5 => e(tr.b.atomic_s_min(u, None, p, scope, sem, v))?,
        6 => e(tr.b.atomic_s_max(u, None, p, scope, sem, v))?,
        7 => e(tr.b.atomic_u_min(u, None, p, scope, sem, v))?,
        8 => e(tr.b.atomic_u_max(u, None, p, scope, sem, v))?,
        9 => e(tr.b.atomic_and(u, None, p, scope, sem, v))?,
        10 => e(tr.b.atomic_or(u, None, p, scope, sem, v))?,
        11 => e(tr.b.atomic_xor(u, None, p, scope, sem, v))?,
        _ => return Ok(None),
    }))
}

/// ds_swizzle_b32 (reads no LDS memory): offset bit 15 selects quad
/// permute mode (lane i of each quad reads lane offset[2i+1:2i]); otherwise
/// lanes read lane ((id & and) | or) ^ xor within groups of 32. The value
/// moved is the ADDR VGPR (DATA0 is unused: the title's compiler leaves it
/// v0, e.g. `ds_swizzle_b32 v6, v5, v0, v0` reduces v5).
fn swizzle(tr: &mut T, ins: &Inst) -> R<()> {
    let u = tr.t.u32;
    let off = ins.ds_offset0() | (ins.ds_offset1() << 8);
    let v = tr.vreg(ins.ds_addr() as u32)?;
    if tr.wave {
        // Through the wave scratch: every lane of the 64, inactive ones
        // reading as 0.
        let idx = tr.local_index.ok_or("local index missing")?;
        let k63 = tr.u(63);
        let lane = e(tr.b.bitwise_and(u, None, idx, k63))?;
        let src = if off & 0x8000 != 0 {
            let k3 = tr.u(3);
            let q = e(tr.b.bitwise_and(u, None, lane, k3))?;
            let nk3 = tr.u(!3);
            let base = e(tr.b.bitwise_and(u, None, lane, nk3))?;
            let mut s = tr.u((off >> 6) & 3);
            for i in (0..3).rev() {
                let ki = tr.u(i as u32);
                let c = e(tr.b.i_equal(tr.t.bool_, None, q, ki))?;
                let si = tr.u((off >> (2 * i)) & 3);
                s = e(tr.b.select(u, None, c, si, s))?;
            }
            e(tr.b.bitwise_or(u, None, base, s))?
        } else {
            let (and, or, xor) = (off & 0x1F, (off >> 5) & 0x1F, (off >> 10) & 0x1F);
            let m31 = tr.u(31);
            let l = e(tr.b.bitwise_and(u, None, lane, m31))?;
            let hi_mask = tr.u(!31);
            let hi = e(tr.b.bitwise_and(u, None, lane, hi_mask))?;
            let (ka, ko, kx) = (tr.u(and), tr.u(or), tr.u(xor));
            let s = e(tr.b.bitwise_and(u, None, l, ka))?;
            let s = e(tr.b.bitwise_or(u, None, s, ko))?;
            let s = e(tr.b.bitwise_xor(u, None, s, kx))?;
            e(tr.b.bitwise_or(u, None, hi, s))?
        };
        let act = tr.active()?;
        let zero = tr.u(0);
        let vv = e(tr.b.select(u, None, act, v, zero))?;
        let r = tr.wave_read_lane(vv, src)?;
        return tr.set_vreg(ins.vdst() as u32, r);
    }
    let sg = tr.u(spirv::Scope::Subgroup as u32);
    tr.b.capability(Capability::GroupNonUniform);
    let r = if off & 0x8000 != 0 {
        tr.b.capability(Capability::GroupNonUniformQuad);
        let sel: [u32; 4] = std::array::from_fn(|i| (off >> (2 * i)) & 3);
        let mut bc: [Option<Word>; 4] = [None; 4];
        for &s in &sel {
            if bc[s as usize].is_none() {
                let idx = tr.u(s);
                bc[s as usize] = Some(e(tr.b.group_non_uniform_quad_broadcast(u, None, sg, v, idx))?);
            }
        }
        if sel.iter().all(|&s| s == sel[0]) {
            bc[sel[0] as usize].unwrap()
        } else {
            let lane = tr.subgroup_lane()?;
            let three = tr.u(3);
            let q = e(tr.b.bitwise_and(u, None, lane, three))?;
            let mut r = bc[sel[3] as usize].unwrap();
            for i in (0..3).rev() {
                let ki = tr.u(i as u32);
                let c = e(tr.b.i_equal(tr.t.bool_, None, q, ki))?;
                r = e(tr.b.select(u, None, c, bc[sel[i] as usize].unwrap(), r))?;
            }
            r
        }
    } else {
        tr.b.capability(Capability::GroupNonUniformShuffle);
        let (and, or, xor) = (off & 0x1F, (off >> 5) & 0x1F, (off >> 10) & 0x1F);
        let lane = tr.subgroup_lane()?;
        let m31 = tr.u(31);
        let l = e(tr.b.bitwise_and(u, None, lane, m31))?;
        let hi_mask = tr.u(!31);
        let hi = e(tr.b.bitwise_and(u, None, lane, hi_mask))?;
        let ka = tr.u(and);
        let ko = tr.u(or);
        let kx = tr.u(xor);
        let s = e(tr.b.bitwise_and(u, None, l, ka))?;
        let s = e(tr.b.bitwise_or(u, None, s, ko))?;
        let s = e(tr.b.bitwise_xor(u, None, s, kx))?;
        let src = e(tr.b.bitwise_or(u, None, hi, s))?;
        e(tr.b.group_non_uniform_shuffle(u, None, sg, v, src))?
    };
    tr.set_vreg(ins.vdst() as u32, r)
}

/// Whether all that a graphics program does with the group's memory is to put registers aside there: Sony's compiler has no other place for those it runs out of. Each lane has a word of its
/// own in each row of 256 bytes, at four times its number, and the row stands in the instruction. Then such a place is as good as a register. (Until 2026-12-25 each lane had an array of 256
/// words for them, in 143 pixel programs, people's and beasts' among them: NVIDIA's driver set 195 MiB of the card's memory aside for it on a 4090, and every access went there.)
pub fn aside(code: &[Inst]) -> bool {
    let made = |at: usize, reg: u16, name: &str, first: u16| super::shapes::writer(code, at, reg).filter(|&k| code[k].name() == name && code[k].src(0) == first);
    // (By their encoding: 130 is the number two, 193 minus one, 128 zero.)
    let own = |at: usize, reg: u16| {
        let Some(k) = made(at, reg, "v_lshlrev_b32", 130) else { return false };
        let Some(l) = made(k, code[k].src(1), "v_mbcnt_lo_u32_b32", 193) else { return false };
        code[l].src(1) == 128 || made(l, code[l].src(1), "v_mbcnt_hi_u32_b32", 193).is_some_and(|h| code[h].src(1) == 128)
    };
    let l: Vec<usize> = (0..code.len()).filter(|&k| code[k].enc == gcn::Enc::Ds && code[k].op != 53).collect();
    !l.is_empty() && l.iter().all(|&k| matches!(code[k].op, 13 | 54) && code[k].ds_offset0() == 0 && own(k, code[k].ds_addr() + 256))
}

/// Private-array index of LDS byte address `byte` for one lane: 256-byte
/// rows (one dword per lane of a 64-lane wave) map to two entries each, the
/// second for the odd dword (64-bit spills: slot k at k*512 + l*8). Distinct
/// for the addresses a single lane uses in these layouts.
fn lane_lds_index(tr: &mut T, byte: Word) -> R<Word> {
    let u = tr.t.u32;
    let (k8, k2, k1, mask) = (tr.u(8), tr.u(2), tr.u(1), tr.u(LANE_LDS_DWORDS - 1));
    let row = e(tr.b.shift_right_logical(u, None, byte, k8))?;
    let row2 = e(tr.b.shift_left_logical(u, None, row, k1))?;
    let dw = e(tr.b.shift_right_logical(u, None, byte, k2))?;
    let odd = e(tr.b.bitwise_and(u, None, dw, k1))?;
    let i = e(tr.b.bitwise_or(u, None, row2, odd))?;
    e(tr.b.bitwise_and(u, None, i, mask))
}

/// Whether a DS opcode reads and/or writes LDS memory (atomics, exchanges,
/// append/consume: both; ds_swizzle: neither, it moves VGPRs).
pub fn ds_access_kind(op: u16) -> (bool, bool) {
    match op {
        13 | 14 | 15 | 30 | 31 | 77 | 78 | 79 | 222 | 223 => (false, true),
        54..=60 | 118..=120 | 254 | 255 => (true, false),
        53 => (false, false),
        _ => (true, true),
    }
}

pub fn ds(tr: &mut T, ins: &Inst) -> R<()> {
    if ins.ds_gds() {
        return Err(format!("{:#x}: {} of the global data share", ins.pc, ins.name()));
    }
    if ins.op == 53 {
        return swizzle(tr, ins);
    }
    if tr.wave {
        let kind = match ins.op {
            54..=60 | 118..=120 | 254 | 255 => 0,
            13 | 14 | 15 | 30 | 31 | 77 | 78 | 79 | 222 | 223 => 1,
            _ => 2,
        };
        tr.lds_sync(kind)?;
    }
    let (r, w) = ds_access_kind(ins.op);
    tr.lds_access(r, w)?;
    let u = tr.t.u32;
    if tr.aside {
        let var = tr.slot(ins.ds_offset1());
        let there = e(tr.b.load(u, None, var, None, []))?;
        if ins.op == 54 {
            return tr.set_vreg(ins.vdst() as u32, there);
        }
        let v = tr.vreg(ins.ds_data0() as u32)?;
        let act = tr.active()?;
        let v = e(tr.b.select(u, None, act, v, there))?;
        return tr.b.store(var, v, None, []).map_err(|x| format!("{x:?}"));
    }
    // Graphics stages use their LDS as per-lane scratch (the shader
    // compiler's VGPR spills: slot k of lane l at k*256 + l*4): a private
    // array per invocation, indexed by slot (see `lane_lds_index`).
    let lane_lds = tr.lds.is_none() && tr.spec.stage != Stage::Compute && matches!(ins.op, 13 | 14 | 15 | 54..=56 | 77..=79 | 118..=120 | 222 | 223 | 254 | 255);
    let lds = match tr.lds {
        Some(l) => l,
        None if lane_lds => tr.lane_lds_var(),
        None => {
            tr.warn(format!("{:#x}: {} without LDS", ins.pc, ins.name()));
            return Ok(());
        }
    };
    let p_wg = tr.b.type_pointer(None, StorageClass::Workgroup, u);
    let p_priv = tr.b.type_pointer(None, StorageClass::Private, u);
    let addr = tr.vreg(ins.ds_addr() as u32)?;
    let off16 = ins.ds_offset0() | (ins.ds_offset1() << 8);
    let two = tr.u(2);
    let elem = |tr: &mut T, byte: Word| -> R<Word> {
        if lane_lds {
            let i = lane_lds_index(tr, byte)?;
            return e(tr.b.access_chain(p_priv, None, lds, [i]));
        }
        let i = e(tr.b.shift_right_logical(u, None, byte, two))?;
        e(tr.b.access_chain(p_wg, None, lds, [i]))
    };
    let atomic_scope = spirv::Scope::Workgroup;
    let add = |tr: &mut T, a: Word, k: u32| -> R<Word> {
        let kk = tr.u(k);
        e(tr.b.i_add(u, None, a, kk))
    };
    let vd = ins.vdst() as u32;
    let d0 = ins.ds_data0() as u32;
    let d1 = ins.ds_data1() as u32;
    let act = tr.active()?;
    match ins.op {
        13 | 77 | 223 | 222 => {
            let n = match ins.op {
                13 => 1,
                77 => 2,
                222 => 3,
                _ => 4,
            };
            guarded(tr, act, &mut |tr| {
                let a = add(tr, addr, off16)?;
                for k in 0..n {
                    let ak = add(tr, a, k * 4)?;
                    let p = elem(tr, ak)?;
                    let v = tr.vreg(d0 + k)?;
                    tr.b.store(p, v, None, []).map_err(|x| format!("{x:?}"))?;
                }
                Ok(())
            })?;
        }
        14 | 15 | 78 | 79 => {
            let st = if ins.op == 15 || ins.op == 79 { 64 } else { 1 };
            let wide = ins.op >= 78;
            let esz = if wide { 8 } else { 4 };
            guarded(tr, act, &mut |tr| {
                for (k, (off, src)) in [(ins.ds_offset0(), d0), (ins.ds_offset1(), d1)].into_iter().enumerate() {
                    let _ = k;
                    let a = add(tr, addr, off * esz * st)?;
                    for w in 0..(esz / 4) {
                        let aw = add(tr, a, w * 4)?;
                        let p = elem(tr, aw)?;
                        let v = tr.vreg(src + w)?;
                        tr.b.store(p, v, None, []).map_err(|x| format!("{x:?}"))?;
                    }
                }
                Ok(())
            })?;
        }
        54 | 118 | 254 | 255 => {
            let n = match ins.op {
                54 => 1,
                118 => 2,
                254 => 3,
                _ => 4,
            };
            let a = add(tr, addr, off16)?;
            for k in 0..n {
                let ak = add(tr, a, k * 4)?;
                let p = elem(tr, ak)?;
                let v = e(tr.b.load(u, None, p, None, []))?;
                tr.set_vreg(vd + k, v)?;
            }
        }
        55 | 56 | 119 | 120 => {
            let st = if ins.op == 56 || ins.op == 120 { 64 } else { 1 };
            let wide = ins.op >= 119;
            let esz = if wide { 8 } else { 4 };
            let mut dst = vd;
            for off in [ins.ds_offset0(), ins.ds_offset1()] {
                let a = add(tr, addr, off * esz * st)?;
                for w in 0..(esz / 4) {
                    let aw = add(tr, a, w * 4)?;
                    let p = elem(tr, aw)?;
                    let v = e(tr.b.load(u, None, p, None, []))?;
                    tr.set_vreg(dst, v)?;
                    dst += 1;
                }
            }
        }
        0..=12 | 32..=44 => {
            // Only active lanes perform the atomic.
            let rtn = ins.op >= 32;
            let base = if rtn { ins.op - 32 } else { ins.op };
            let mut unsupported = false;
            guarded(tr, act, &mut |tr| {
                let a = add(tr, addr, off16)?;
                let p = elem(tr, a)?;
                let v = tr.vreg(d0)?;
                match ds_atomic(tr, base, p, atomic_scope, v)? {
                    Some(old) if rtn => tr.set_vreg_raw(vd, old)?,
                    Some(_) => {}
                    None => unsupported = true,
                }
                Ok(())
            })?;
            if unsupported {
                return Err(format!("{:#x}: {}", ins.pc, ins.name()));
            }
        }
        _ => return Err(format!("{:#x}: {}", ins.pc, ins.name())),
    }
    Ok(())
}

/// Whether `c` holds for any of the four pixels of the block of 2x2 this one belongs to. (Those outside the triangle take part. One that isn't running any more gives anything; its own answer
/// counts in any case.)
pub fn any_of_quad(tr: &mut T, c: Word) -> R<Word> {
    for x in [Capability::GroupNonUniform, Capability::GroupNonUniformQuad] {
        tr.b.capability(x);
    }
    let (u, sg) = (tr.t.u32, tr.u(spirv::Scope::Subgroup as u32));
    let (zero, one) = (tr.u(0), tr.u(1));
    let mine = e(tr.b.select(u, None, c, one, zero))?;
    let mut any = mine;
    for way in 0..3 {
        let way = tr.u(way);
        let other = e(tr.b.group_non_uniform_quad_swap(u, None, sg, mine, way))?;
        any = e(tr.b.bitwise_or(u, None, any, other))?;
    }
    e(tr.b.i_not_equal(tr.t.bool_, None, any, zero))
}
