//! What a stage is given and what it gives: system values, inputs between the stages, exports.

use super::{R, T, e, ok};
use crate::program::Stage;
use gcn::Inst;
use rspirv::spirv::{self, BuiltIn, Decoration, GlslStd450Op as GLOp, StorageClass, Word};

/// Vector registers each bit of SPI_PS_INPUT_ADDR takes.
const PS_INPUT_VGPRS: [u32; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];

pub fn inputs(tr: &mut T) -> R<()> {
    match tr.spec.stage {
        Stage::Vertex => {
            // v0 the vertex, v1 to v3 the instance (the game never divides it by a step rate). Both count from zero: where a
            // draw's arguments say to begin goes into a register if the program names one (the first instance; none names one
            // for the first vertex), and nowhere else.
            tr.b.capability(spirv::Capability::DrawParameters);
            let load = |tr: &mut T, what: BuiltIn| -> R<Word> {
                let var = tr.input(tr.t.i32, Some(what), None);
                let v = e(tr.b.load(tr.t.i32, None, var, None, []))?;
                tr.to_u(v)
            };
            let mut which = Vec::new();
            for (what, first, regs) in [(BuiltIn::VertexIndex, BuiltIn::BaseVertex, 0..1u32), (BuiltIn::InstanceIndex, BuiltIn::BaseInstance, 1..4)] {
                let (v, f) = (load(tr, what)?, load(tr, first)?);
                let n = e(tr.b.i_sub(tr.t.u32, None, v, f))?;
                which.push(n);
                for r in regs {
                    tr.set_vreg_raw(r, n)?;
                }
                if first == BuiltIn::BaseInstance {
                    if let Some(r) = tr.program.instance_register() {
                        tr.set_sreg(r as u32, f)?;
                    }
                }
            }
            if tr.wishes || tr.heat {
                tr.chosen = Some(super::images::chosen(tr, which[0], which[1])?);
            }
        }
        Stage::Pixel => {
            let fc = tr.input(tr.t.v4f, Some(BuiltIn::FragCoord), None);
            let mut fcv = e(tr.b.load(tr.t.v4f, None, fc, None, []))?;
            if tr.variant.last.is_some() {
                let row = super::memory::global(tr, crate::ROW_LAST)?;
                for k in 0..2 {
                    let x = e(tr.b.composite_extract(tr.t.u32, None, row, [k]))?;
                    let x = e(tr.b.bitcast(tr.t.f32, None, x))?;
                    let p = e(tr.b.composite_extract(tr.t.f32, None, fcv, [k]))?;
                    let p = e(tr.b.f_mul(tr.t.f32, None, p, x))?;
                    fcv = e(tr.b.composite_insert(tr.t.v4f, None, p, fcv, [k]))?;
                }
            }
            if tr.wishes || tr.heat {
                // (By squares of four: the card works out the slopes of coordinates from all of them.)
                let (one, mut at) = (tr.u(1), [0; 2]);
                for (k, a) in at.iter_mut().enumerate() {
                    let x = e(tr.b.composite_extract(tr.t.f32, None, fcv, [k as u32]))?;
                    let x = e(tr.b.convert_f_to_u(tr.t.u32, None, x))?;
                    *a = e(tr.b.shift_right_logical(tr.t.u32, None, x, one))?;
                }
                tr.chosen = Some(super::images::chosen(tr, at[0], at[1])?);
            }
            let addr = if tr.spec.ps_input_addr == 0 { 0x2 } else { tr.spec.ps_input_addr };
            let mut vg = 0u32;
            for bit in 0..16 {
                if addr & (1 << bit) == 0 {
                    continue;
                }
                for k in 0..PS_INPUT_VGPRS[bit] {
                    let val = match bit {
                        // I and J, perspective (0-2) or linear (4-6): the weights of the second and third corner (those of
                        // samples and centroids taken at the centre: there is one sample).
                        0..=2 | 4..=6 if tr.spec.barycentric || tr.corners.is_some() => {
                            let c = weight(tr, bit < 4, k)?;
                            tr.to_u(c)?
                        }
                        8..=11 => {
                            let c = e(tr.b.composite_extract(tr.t.f32, None, fcv, [bit as u32 - 8]))?;
                            // (The console hands over w itself, Vulkan 1 / w.)
                            let c = if bit == 11 {
                                let one = tr.f(1.0);
                                e(tr.b.f_div(tr.t.f32, None, one, c))?
                            } else {
                                c
                            };
                            tr.to_u(c)?
                        }
                        12 => {
                            let ff = tr.input(tr.t.bool_, Some(BuiltIn::FrontFacing), None);
                            let f = e(tr.b.load(tr.t.bool_, None, ff, None, []))?;
                            // In all bits (SPI_BARYC_CNTL, FRONT_FACE_ALL_BITS): the front all ones, the back 0. So the console tells every program of this game's that asks (75, in 296
                            // files: `examples/inputs.rs`), and each compares it with 0 as a whole number and turns the normal round for a back. As 1.0 and -1.0, which it was until
                            // 2026-12-23, no program ever saw a back. In the sign alone otherwise.
                            let (front, back) = if tr.spec.side_in_all_bits { (tr.u(u32::MAX), tr.u(0)) } else { (tr.u(1f32.to_bits()), tr.u((-1f32).to_bits())) };
                            e(tr.b.select(tr.t.u32, None, f, front, back))?
                        }
                        _ => tr.u(0),
                    };
                    tr.set_vreg_raw(vg + k, val)?;
                }
                vg += PS_INPUT_VGPRS[bit];
            }
        }
        Stage::Compute => {
            let u = tr.t.u32;
            let lid = tr.input(tr.t.v3u, Some(BuiltIn::LocalInvocationId), None);
            let lidx = tr.input(u, Some(BuiltIn::LocalInvocationIndex), None);
            let r2 = tr.spec.cs_rsrc2;
            let ids = ((r2 >> 11) & 3).min(2);
            let idx = e(tr.b.load(u, None, lidx, None, []))?;
            if tr.wave_pad {
                // Padded to 64 lanes: their numbers from the index in the program's own shape; lanes past it are off.
                let [x, y, z] = tr.spec.cs_local_size;
                let (kx, ky, kxy, kn) = (tr.u(x), tr.u(y), tr.u(x * y), tr.u(x * y * z));
                let tx = e(tr.b.u_mod(u, None, idx, kx))?;
                let iy = e(tr.b.u_div(u, None, idx, kx))?;
                let ty = e(tr.b.u_mod(u, None, iy, ky))?;
                let tz = e(tr.b.u_div(u, None, idx, kxy))?;
                for (k, c) in [tx, ty, tz].into_iter().enumerate().take(ids as usize + 1) {
                    tr.set_vreg_raw(k as u32, c)?;
                }
                let live = e(tr.b.u_less_than(tr.t.bool_, None, idx, kn))?;
                let ex = tr.bool_to_u(live)?;
                tr.set_sreg(gcn::OP_EXEC_LO as u32, ex)?;
            } else {
                let l = e(tr.b.load(tr.t.v3u, None, lid, None, []))?;
                for k in 0..=ids {
                    let c = e(tr.b.composite_extract(u, None, l, [k]))?;
                    tr.set_vreg_raw(k, c)?;
                }
            }
            let w = match tr.group {
                Some(g) => g,
                None => {
                    let wid = tr.input(tr.t.v3u, Some(BuiltIn::WorkgroupId), None);
                    e(tr.b.load(tr.t.v3u, None, wid, None, []))?
                }
            };
            let mut s = tr.spec.user_sgprs as u32;
            for k in 0..3 {
                if r2 & (1 << (7 + k)) != 0 {
                    let c = e(tr.b.composite_extract(u, None, w, [k]))?;
                    tr.set_sreg(s, c)?;
                    s += 1;
                }
            }
            if r2 & (1 << 10) != 0 {
                // The wave's number in its group, and how many there are (waves of one lane here: one).
                let v = tr.u(1 << 6);
                tr.set_sreg(s, v)?;
            }
            tr.local_index = Some(idx);
            if tr.wishes || tr.heat {
                let (x, y) = (e(tr.b.composite_extract(u, None, w, [0]))?, e(tr.b.composite_extract(u, None, w, [1]))?);
                let seven = tr.u(7);
                let x = e(tr.b.i_mul(u, None, x, seven))?;
                let x = e(tr.b.i_add(u, None, x, idx))?;
                tr.chosen = Some(super::images::chosen(tr, x, y)?);
            }
            let k63 = tr.u(63);
            tr.lane_id = Some(e(tr.b.bitwise_and(u, None, idx, k63))?);
            let words = ((r2 >> 15) & 0x1FF) * 128;
            if words > 0 {
                let n = words.min(tr.options.group_memory / 4);
                if n < words {
                    tr.warn(format!("group memory of {words} words cut to {n}"));
                }
                let len = tr.u(n);
                let arr = tr.b.type_array(u, len);
                let pt = tr.b.type_pointer(None, StorageClass::Workgroup, arr);
                tr.lds = Some(tr.global_var(pt, StorageClass::Workgroup));
                tr.lds_len = n;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Between the stages: a value's semantic is its location, so any vertex program fits any pixel program

/// The weight of a triangle's second (`k` 0) or third corner, in perspective or linear: the card's own, or what the stage before hands on (`corners`).
fn weight(tr: &mut T, persp: bool, k: u32) -> R<Word> {
    let place = tr.corners.as_ref().map(|c| c.weights[persp as usize]);
    let (ty, k) = if place.is_some() { (tr.t.v2f, k) } else { (tr.t.v3f, k + 1) };
    let var = match (tr.bary[persp as usize], place) {
        (Some(v), _) => v,
        (_, Some(None)) => return Ok(tr.f(0.0)),
        (_, Some(Some(l))) => {
            let v = tr.input(ty, None, Some(l as u32));
            if !persp {
                tr.b.decorate(v, Decoration::NoPerspective, []);
            }
            v
        }
        _ => tr.input(ty, Some(if persp { BuiltIn::BaryCoordKHR } else { BuiltIn::BaryCoordNoPerspKHR }), None),
    };
    tr.bary[persp as usize] = Some(var);
    let v = e(tr.b.load(ty, None, var, None, []))?;
    e(tr.b.composite_extract(tr.t.f32, None, v, [k]))
}

pub fn interp(tr: &mut T, ins: &Inst) -> R<()> {
    let f = tr.t.f32;
    let (attr, chan) = (ins.interp_attr(), ins.interp_chan());
    let p = *tr.program.pixel_inputs.get(attr as usize).ok_or_else(|| format!("{:#x}: input {attr} isn't declared", ins.pc))?;
    if tr.variant.missing_inputs >> p.semantic & 1 != 0 {
        // Nothing feeds it: the constant the program names for that.
        let c = [[0.0; 4], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0], [1.0; 4]][p.default as usize & 3][chan as usize];
        let v = tr.f(c);
        let v = tr.to_u(v)?;
        return tr.set_vreg(ins.vdst() as u32, v);
    }
    let corners = tr.pervertex.contains(&attr);
    let var = match tr.in_attrs.get(&attr) {
        Some(&v) => v,
        None => {
            let ty = if corners && tr.corners.is_none() {
                let three = tr.u(3);
                tr.b.type_array(tr.t.v4f, three)
            } else {
                tr.t.v4f
            };
            let v = tr.input(ty, None, Some(p.semantic as u32));
            if corners && tr.corners.is_none() {
                tr.b.decorate(v, Decoration::PerVertexKHR, []);
            } else if corners || p.flat {
                tr.b.decorate(v, Decoration::Flat, []);
            } else if p.linear {
                tr.b.decorate(v, Decoration::NoPerspective, []);
            }
            tr.in_attrs.insert(attr, v);
            v
        }
    };
    let val = if corners {
        // As the console interpolates: P0 + I * (P1 - P0) + J * (P2 - P0), with the I and J the program passes. Reads of the
        // second and third corner give their own values for inputs handed over raw, else their distance from the first.
        let corner = |tr: &mut T, k: u32| -> R<Word> {
            let place = tr.corners.as_ref().map(|c| if k == 0 { None } else { c.place(p.semantic, k) });
            let q = match place {
                None => {
                    let kk = tr.u(k);
                    e(tr.b.access_chain(tr.t.in_v4f, None, var, [kk]))?
                }
                Some(None) => var,
                Some(Some(l)) => match tr.corner_vars.get(&(attr, k)) {
                    Some(&v) => v,
                    None => {
                        let v = tr.input(tr.t.v4f, None, Some(l));
                        tr.b.decorate(v, Decoration::Flat, []);
                        tr.corner_vars.insert((attr, k), v);
                        v
                    }
                },
            };
            let v = e(tr.b.load(tr.t.v4f, None, q, None, []))?;
            e(tr.b.composite_extract(f, None, v, [chan]))
        };
        let p0 = corner(tr, 0)?;
        match ins.op {
            0 | 1 => {
                let pk = corner(tr, ins.op as u32 + 1)?;
                let d = e(tr.b.f_sub(f, None, pk, p0))?;
                let w = tr.vreg(ins.interp_vsrc() as u32)?;
                let w = tr.to_f(w)?;
                let m = e(tr.b.f_mul(f, None, d, w))?;
                let base = if ins.op == 0 {
                    p0
                } else {
                    let acc = tr.vreg(ins.vdst() as u32)?;
                    tr.to_f(acc)?
                };
                e(tr.b.f_add(f, None, m, base))?
            }
            _ => match ins.interp_vsrc() {
                2 => p0,
                k => {
                    let pk = corner(tr, k as u32 + 1)?;
                    if p.custom { pk } else { e(tr.b.f_sub(f, None, pk, p0))? }
                }
            },
        }
    } else {
        let v = e(tr.b.load(tr.t.v4f, None, var, None, []))?;
        e(tr.b.composite_extract(f, None, v, [chan]))?
    };
    let v = tr.to_u(val)?;
    tr.set_vreg(ins.vdst() as u32, v)
}

/// The draw's own pointer into user registers `r` and `r + 1` (`Variant::record`).
pub fn record(tr: &mut T, r: u32) -> R<()> {
    let v2 = tr.t.v2u;
    let at = Some(crate::RECORD_LOCATION);
    let v = if tr.spec.stage == Stage::Vertex {
        tr.b.capability(spirv::Capability::DrawParameters);
        let var = tr.input(tr.t.i32, Some(BuiltIn::DrawIndex), None);
        let n = e(tr.b.load(tr.t.i32, None, var, None, []))?;
        let n = tr.to_u(n)?;
        let v = super::memory::record(tr, r, n)?;
        let out = tr.output(v2, None, at);
        tr.b.decorate(out, Decoration::Flat, []);
        ok(tr.b.store(out, v, None, []))?;
        v
    } else {
        let var = tr.input(v2, None, at);
        tr.b.decorate(var, Decoration::Flat, []);
        e(tr.b.load(v2, None, var, None, []))?
    };
    for k in 0..2 {
        let w = e(tr.b.composite_extract(tr.t.u32, None, v, [k]))?;
        tr.set_sreg(r + k, w)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Exports

pub fn export(tr: &mut T, ins: &Inst) -> R<()> {
    let (tgt, en) = (ins.exp_target(), ins.exp_en());
    let f = tr.t.f32;
    let vals: Vec<Word> = (0..4).map(|k| tr.vreg(ins.exp_vsrc(k) as u32)).collect::<R<_>>()?;
    // Fragments switched off end at the export that carries the valid mask. (A program that never writes EXEC has none: a
    // discard would cost depth-only draws their early tests.)
    // (Tests: `SOTC_NO_KILL=1`, no fragment is discarded, to see what alpha-tested things cover; the native renderer then keeps no
    // translations.)
    static NO_KILL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_kill = *NO_KILL.get_or_init(|| std::env::var("SOTC_NO_KILL").is_ok_and(|v| v == "1"));
    if tr.spec.stage == Stage::Pixel && ins.exp_vm() && tr.exec_written && !no_kill {
        let act = tr.active()?;
        let (merge, kill) = (tr.b.id(), tr.b.id());
        ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(tr.b.branch_conditional(act, merge, kill, []))?;
        e(tr.b.begin_block(Some(kill)))?;
        ok(tr.b.kill())?;
        e(tr.b.begin_block(Some(merge)))?;
    }
    match tgt {
        0..=7 => {
            let mrt = tr.spec.mrt[tgt as usize];
            if mrt.export_format == 0 {
                return Ok(());
            }
            let mut c = Vec::new();
            if ins.exp_compr() {
                for &w in &vals[..2] {
                    let unpack = match mrt.export_format {
                        5 => Some(GLOp::UnpackUnorm2x16),
                        6 => Some(GLOp::UnpackSnorm2x16),
                        7 | 8 => None,
                        _ => Some(GLOp::UnpackHalf2x16),
                    };
                    match unpack {
                        Some(op) => {
                            let v = tr.glsl1(tr.t.v2f, op, w)?;
                            for k in 0..2 {
                                let x = e(tr.b.composite_extract(f, None, v, [k]))?;
                                c.push(tr.to_u(x)?);
                            }
                        }
                        None => {
                            let u = tr.t.u32;
                            let (z, k16) = (tr.u(0), tr.u(16));
                            for at in [z, k16] {
                                c.push(if mrt.export_format == 8 { e(tr.b.bit_field_s_extract(u, None, w, at, k16))? } else { e(tr.b.bit_field_u_extract(u, None, w, at, k16))? });
                            }
                        }
                    }
                }
            } else {
                // (32_AR: red and alpha, in the first two.)
                c.extend_from_slice(&vals);
                if mrt.export_format == 3 {
                    c.swap(1, 3);
                }
            }
            let whole = mrt.class == 2;
            let (_, var) = match tr.out_mrt.get(&tgt) {
                Some(&x) => x,
                None => {
                    let ty = if whole { tr.t.v4u } else { tr.t.v4f };
                    let v = tr.output(ty, None, Some(tgt));
                    tr.out_mrt.insert(tgt, (ty, v));
                    (ty, v)
                }
            };
            tr.mrt_mask |= 1 << tgt;
            if !whole {
                for x in &mut c {
                    *x = tr.to_f(*x)?;
                }
            }
            let v = e(tr.b.composite_construct(if whole { tr.t.v4u } else { tr.t.v4f }, None, c))?;
            ok(tr.b.store(var, v, None, []))
        }
        8 => {
            if en & 1 != 0 {
                let var = match tr.out_depth {
                    Some(v) => v,
                    None => {
                        let v = tr.output(f, Some(BuiltIn::FragDepth), None);
                        tr.out_depth = Some(v);
                        v
                    }
                };
                let d = tr.to_f(vals[0])?;
                ok(tr.b.store(var, d, None, []))?;
            }
            Ok(())
        }
        9 => Ok(()),
        12 => {
            let var = match tr.out_pos {
                Some(v) => v,
                None => {
                    let v = tr.output(tr.t.v4f, Some(BuiltIn::Position), None);
                    // (The same position from every program computing it the same way: passes that test for equal depth.)
                    tr.b.decorate(v, Decoration::Invariant, []);
                    tr.out_pos = Some(v);
                    v
                }
            };
            let c: Vec<Word> = vals.iter().map(|&v| tr.to_f(v)).collect::<R<_>>()?;
            let p = e(tr.b.composite_construct(tr.t.v4f, None, c))?;
            ok(tr.b.store(var, p, None, []))
        }
        13..=15 => {
            if let Some(v) = tr.dist.vec_target.iter().position(|t| *t == Some(tgt)) {
                for k in (0..4).filter(|k| en & (1 << k) != 0) {
                    let d = v * 4 + k;
                    let x = tr.to_f(vals[k])?;
                    for (slot, var) in [(tr.dist.clip[d], tr.out_clip), (tr.dist.cull[d], tr.out_cull)] {
                        if let (Some(i), Some(var)) = (slot, var) {
                            let idx = tr.u(i);
                            let p = e(tr.b.access_chain(tr.t.out_f32, None, var, [idx]))?;
                            ok(tr.b.store(p, x, None, []))?;
                        }
                    }
                }
            } else if tr.dist.misc_target == Some(tgt) {
                // Point size, edge flag, layer, viewport.
                if en & 4 != 0 {
                    tr.b.capability(spirv::Capability::ShaderLayer);
                    let v = tr.output(tr.t.i32, Some(BuiltIn::Layer), None);
                    let x = tr.to_i(vals[2])?;
                    ok(tr.b.store(v, x, None, []))?;
                }
                if en & !4 != 0 {
                    tr.warn(format!("{:#x}: point size, edge flag or viewport number not handed on (mask {en:#x})", ins.pc));
                }
            }
            Ok(())
        }
        32..=63 => {
            // (Depth-only programs export a parameter their header doesn't declare: nothing reads it.)
            let Some(loc) = tr.program.exports.iter().find(|p| p.index as u32 == tgt - 32).map(|p| p.semantic as u32) else { return Ok(()) };
            let var = match tr.out_params.get(&loc) {
                Some(&v) => v,
                None => {
                    let v = tr.output(tr.t.v4f, None, Some(loc));
                    tr.out_params.insert(loc, v);
                    v
                }
            };
            let c: Vec<Word> = vals.iter().map(|&v| tr.to_f(v)).collect::<R<_>>()?;
            let v = e(tr.b.composite_construct(tr.t.v4f, None, c))?;
            ok(tr.b.store(var, v, None, []))
        }
        _ => {
            tr.warn(format!("{:#x}: export to {tgt} left out", ins.pc));
            Ok(())
        }
    }
}
