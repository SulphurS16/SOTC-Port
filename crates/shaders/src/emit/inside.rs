//! Decals drawn many with one command: a decal's pixels are those whose surface lies in its box.
//!
//! The engine draws a box twice for that: a mark in the stencil for the pixels whose surface lies in front of the box's front, then the colours on its back faces,
//! which leave those out and what lies behind. Two states that change from one to the other can't be in one command. But every one of the colours' programs (all 84 of
//! the game's, `examples/boxes.rs`) works out where its pixel's surface lies in the box anyway, from the same constants; only what is beyond the edges it leaves to the mark,
//! unless the decal fades towards them. So for the draws of many (`Variant::inside`) the same is worked out in front of the program, and the mark is not needed.

use super::shapes::{Class, Shape};
use super::{R, T, e, ok};
use rspirv::dr::{InsertPoint, Instruction, Operand};
use rspirv::spirv::{self, BuiltIn, Capability, ImageOperands, Word};

/// Where a decal's table (its register's pointer) leads: the view's constants, a buffer's description with the decal's own.
const VIEW: u32 = 8;
const OWN: u32 = 0x10;
/// Of the view's: from the picture to the camera's space (four rows of four), the anti-aliasing's shift, from there to the world (three rows), one over the picture's
/// size, the depth's description.
const BACK: u32 = 0x40;
const SHIFT: u32 = 0x140;
const WORLD: u32 = 0x1D0;
const SIZE: u32 = 0x208;
const DEPTH: u32 = 0x860;
/// Of the decal's: from the world into its box, by columns x, y, z and what to divide by; in it x and y go from -1 to 1, z from 0 to 1.
const INTO: u32 = 0x30;

/// Drops the pixels whose surface lies outside the box of the decal whose table the registers from `r` on point to.
pub fn drop_outside(tr: &mut T, r: u32) -> R<()> {
    let (f, bt) = (tr.t.f32, tr.t.bool_);
    let table = [tr.sreg(r)?, tr.sreg(r + 1)?];
    let words = |tr: &mut T, p: [Word; 2], at: u32, n: u32| super::memory::words_at(tr, p, at, n);
    let floats = |tr: &mut T, p: [Word; 2], at: u32, n: u32| -> R<Vec<Word>> { words(tr, p, at, n)?.into_iter().map(|w| e(tr.b.bitcast(f, None, w))).collect() };
    let view = words(tr, table, VIEW, 2)?;
    let view = [view[0], view[1]];
    let own = words(tr, table, OWN, 2)?;
    let own = words(tr, [own[0], own[1]], 0, 2)?;
    let own = [own[0], own[1]];
    // (The depth's description where the program will put others: nothing is in those registers yet.)
    const SPARE: u32 = 16;
    for (k, w) in words(tr, view, DEPTH, 8)?.into_iter().enumerate() {
        tr.set_sreg(SPARE + k as u32, w)?;
    }
    let (image, _, _) = super::images::image_at(tr, SPARE, Shape::D2, Class::Float, false)?;
    let at = tr.input(tr.t.v4f, Some(BuiltIn::FragCoord), None);
    let at = e(tr.b.load(tr.t.v4f, None, at, None, []))?;
    let at = [e(tr.b.composite_extract(f, None, at, [0]))?, e(tr.b.composite_extract(f, None, at, [1]))?];
    let texel = [e(tr.b.convert_f_to_s(tr.t.i32, None, at[0]))?, e(tr.b.convert_f_to_s(tr.t.i32, None, at[1]))?];
    let texel = e(tr.b.composite_construct(tr.t.v2i, None, texel))?;
    let zero = tr.i(0);
    let depth = e(tr.b.image_fetch(tr.t.v4f, None, image, texel, Some(ImageOperands::LOD), [Operand::IdRef(zero)]))?;
    let depth = e(tr.b.composite_extract(f, None, depth, [0]))?;
    // The place in the picture from -1 to 1, as the programs have it.
    let (size, shift) = (floats(tr, view, SIZE, 2)?, floats(tr, view, SHIFT, 2)?);
    let (two, one, m1, none) = (tr.f(2.0), tr.f(1.0), tr.f(-1.0), tr.f(0.0));
    let mut p = [depth; 3];
    for k in 0..2 {
        let x = e(tr.b.f_mul(f, None, at[k], size[k]))?;
        let x = e(tr.b.f_mul(f, None, x, two))?;
        p[k] = if k == 0 {
            let x = e(tr.b.f_sub(f, None, x, shift[0]))?;
            e(tr.b.f_add(f, None, x, m1))?
        } else {
            let x = e(tr.b.f_sub(f, None, one, x))?;
            e(tr.b.f_sub(f, None, x, shift[1]))?
        };
    }
    let row = |tr: &mut T, m: &[Word], p: &[Word; 3]| -> R<Word> {
        let mut s = m[3];
        for k in 0..3 {
            let x = e(tr.b.f_mul(f, None, m[k], p[k]))?;
            s = e(tr.b.f_add(f, None, s, x))?;
        }
        Ok(s)
    };
    let m = floats(tr, view, BACK, 16)?;
    let w = row(tr, &m[12..], &p)?;
    let mut c = [none; 3];
    for k in 0..3 {
        let x = row(tr, &m[4 * k..], &p)?;
        c[k] = e(tr.b.f_div(f, None, x, w))?;
    }
    let m = floats(tr, view, WORLD, 12)?;
    let mut q = [none; 3];
    for k in 0..3 {
        q[k] = row(tr, &m[4 * k..], &c)?;
    }
    let m = floats(tr, own, INTO, 16)?;
    let (x, y, z, w) = (row(tr, &m[0..], &q)?, row(tr, &m[4..], &q)?, row(tr, &m[8..], &q)?, row(tr, &m[12..], &q)?);
    let mut inside = e(tr.b.f_ord_less_than_equal(bt, None, none, z))?;
    let (x, y) = (tr.glsl1(f, spirv::GlslStd450Op::FAbs, x)?, tr.glsl1(f, spirv::GlslStd450Op::FAbs, y)?);
    for v in [x, y, z] {
        let c = e(tr.b.f_ord_less_than_equal(bt, None, v, w))?;
        inside = e(tr.b.logical_and(bt, None, inside, c))?;
    }
    // (A square of four with none inside ends here; one with some goes on whole, for the slopes of the textures' places.)
    let u = tr.t.u32;
    for c in [Capability::GroupNonUniform, Capability::GroupNonUniformQuad, Capability::DemoteToHelperInvocation] {
        tr.b.capability(c);
    }
    tr.b.extension("SPV_EXT_demote_to_helper_invocation");
    let (k1, k0) = (tr.u(1), tr.u(0));
    let mine = e(tr.b.select(u, None, inside, k1, k0))?;
    let scope = tr.u(spirv::Scope::Subgroup as u32);
    let mut any = mine;
    for k in 0..4 {
        let i = tr.u(k);
        let v = e(tr.b.group_non_uniform_quad_broadcast(u, None, scope, mine, i))?;
        any = e(tr.b.bitwise_or(u, None, any, v))?;
    }
    let some = e(tr.b.i_not_equal(bt, None, any, k0))?;
    let (on, end) = (tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(on, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(some, on, end, []))?;
    e(tr.b.begin_block(Some(end)))?;
    ok(tr.b.kill())?;
    e(tr.b.begin_block(Some(on)))?;
    let (on, out) = (tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(on, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(inside, on, out, []))?;
    e(tr.b.begin_block(Some(out)))?;
    ok(tr.b.insert_into_block(InsertPoint::End, Instruction::new(spirv::Op::DemoteToHelperInvocation, None, None, vec![])))?;
    ok(tr.b.branch(on))?;
    e(tr.b.begin_block(Some(on)))?;
    Ok(())
}
