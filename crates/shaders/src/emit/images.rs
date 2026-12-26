//! Images: the number of a texture in the card's one large table stands in its T#, that of a sampler in its S#; the program
//! reads both from memory like everything else. One table holds textures of every shape: it is declared once for each shape
//! and kind of number a program uses.

use super::shapes::{Class, Shape};
use super::{HashMap, R, T, e, ok};
use crate::program::Stage;
use crate::{IMAGES_ARRAYS_BINDING, IMAGES_BINDING, ROW_IMAGES, SAMPLERS_BINDING, SAMPLER_MASK, SAMPLER_SHIFT, STORAGE_ARRAYS_BINDING, STORAGE_BINDING, TEXTURE_WORD};
use gcn::Inst;
use rspirv::dr::Operand;
use rspirv::spirv::{self, Capability, Decoration, GlslStd450Op as GLOp, ImageOperands, StorageClass, Word};

#[derive(Default)]
pub struct Images {
    /// The tables, by shape, kind of number and whether they are written: variable and image type.
    tables: HashMap<(Shape, Class, bool), (Word, Word)>,
    samplers: Option<Word>,
    /// Block-local: a T#'s registers -> the image loaded from the table.
    pub writes: bool,
}

fn array_of(tr: &mut T, ty: Word, binding: u32) -> Word {
    let arr = tr.b.type_runtime_array(ty);
    let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, arr);
    let v = tr.global_var(pt, StorageClass::UniformConstant);
    tr.b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
    tr.b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(binding)]);
    v
}

fn table(tr: &mut T, shape: Shape, class: Class, storage: bool) -> (Word, Word) {
    if let Some(&x) = tr.img.tables.get(&(shape, class, storage)) {
        return x;
    }
    let sampled = match class {
        Class::Float => tr.t.f32,
        Class::Int => tr.t.i32,
        Class::Uint => tr.t.u32,
    };
    // (1D images are 2D images of height 1 here.)
    let (dim, arrayed) = match shape {
        Shape::D1 | Shape::D2 => (spirv::Dim::Dim2D, 0),
        Shape::D3 => (spirv::Dim::Dim3D, 0),
        Shape::Cube => (spirv::Dim::DimCube, 0),
        Shape::D1Array | Shape::D2Array => (spirv::Dim::Dim2D, 1),
        Shape::CubeArray => (spirv::Dim::DimCube, 1),
    };
    if shape == Shape::CubeArray {
        tr.b.capability(if storage { Capability::ImageCubeArray } else { Capability::SampledCubeArray });
    }
    let ty = tr.b.type_image(sampled, dim, 0, arrayed, 0, if storage { 2 } else { 1 }, spirv::ImageFormat::Unknown, None);
    let v = array_of(tr, ty, match (storage, arrayed == 1) {
        (false, false) => IMAGES_BINDING,
        (false, true) => IMAGES_ARRAYS_BINDING,
        (true, false) => STORAGE_BINDING,
        (true, true) => STORAGE_ARRAYS_BINDING,
    });
    tr.img.tables.insert((shape, class, storage), (v, ty));
    (v, ty)
}

/// An entry of a table; `same`: every lane asks for the same one.
fn entry(tr: &mut T, var: Word, ty: Word, index: Word, same: bool) -> R<Word> {
    let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, ty);
    if !same {
        tr.b.capability(Capability::ShaderNonUniform);
        tr.b.capability(Capability::SampledImageArrayNonUniformIndexing);
        tr.b.capability(Capability::StorageImageArrayNonUniformIndexing);
        tr.b.decorate(index, Decoration::NonUniform, []);
    }
    let p = e(tr.b.access_chain(pt, None, var, [index]))?;
    let v = e(tr.b.load(ty, None, p, None, []))?;
    if !same {
        tr.b.decorate(p, Decoration::NonUniform, []);
        tr.b.decorate(v, Decoration::NonUniform, []);
    }
    Ok(v)
}

/// The number of the large picture where `n` is that of the picture as drawn: one of two that take turns (`Variant::last`).
fn large(tr: &mut T, n: Word) -> R<Word> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let (to, from) = (super::memory::global(tr, crate::ROW_LAST)?, super::memory::global(tr, crate::ROW_LAST + 1)?);
    let to = e(tr.b.composite_extract(u, None, to, [2]))?;
    let (x, y) = (e(tr.b.composite_extract(u, None, from, [0]))?, e(tr.b.composite_extract(u, None, from, [1]))?);
    let (p, q) = (e(tr.b.i_equal(b, None, n, x))?, e(tr.b.i_equal(b, None, n, y))?);
    let one = e(tr.b.logical_or(b, None, p, q))?;
    e(tr.b.select(u, None, one, to, n))
}

/// The image of the T# in the registers from `s` on: its number, plus the first level the T# names (a texture has an entry
/// for each of its levels).
pub(super) fn image_at(tr: &mut T, s: u32, shape: Shape, class: Class, storage: bool) -> R<(Word, Word, Word)> {
    let u = tr.t.u32;
    let (var, ty) = table(tr, shape, class, storage);
    let mut n = tr.sreg(s + TEXTURE_WORD)?;
    if tr.variant.last == Some(true) && !storage {
        n = large(tr, n)?;
    }
    let w3 = tr.sreg(s + 3)?;
    let (k12, k4) = (tr.u(12), tr.u(4));
    let level = e(tr.b.bit_field_u_extract(u, None, w3, k12, k4))?;
    let i = e(tr.b.i_add(u, None, n, level))?;
    // (A number past the table, from a T# never made by our hooks: the last entry, an image of nothing.)
    let g = super::memory::global(tr, ROW_IMAGES)?;
    let last = e(tr.b.composite_extract(u, None, g, [0]))?;
    let i = tr.glsl2(u, GLOp::UMin, i, last)?;
    let same = !tr.lane_registers(s, 8);
    Ok((entry(tr, var, ty, i, same)?, ty, i))
}

/// Which pixels, vertices or lanes write their wishes down this time: one square of four pixels in 64, others from frame to frame (`x`, `y`: its place; a vertex by its number and its
/// instance's).
pub fn chosen(tr: &mut T, x: Word, y: Word) -> R<Word> {
    let u = tr.t.u32;
    let row = super::memory::global(tr, crate::ROW_WISHES)?;
    let turn = e(tr.b.composite_extract(u, None, row, [2]))?;
    let (k, m, z) = (tr.u(23), tr.u(63), tr.u(0));
    let y = e(tr.b.i_mul(u, None, y, k))?;
    let n = e(tr.b.i_add(u, None, x, y))?;
    let n = e(tr.b.i_add(u, None, n, turn))?;
    let n = e(tr.b.bitwise_and(u, None, n, m))?;
    e(tr.b.i_equal(tr.t.bool_, None, n, z))
}

/// How a program reads a texture: by the slopes of its coordinates (and what is added to the level), by slopes it says itself, at a level it says, or the largest there is.
#[derive(Clone, Copy)]
enum By {
    Card(Option<Word>),
    Slopes(Word, Word),
    Level(Word),
    Whole,
}
/// What a read of a texture would like to be asked, kept until the end of its block (`ask`): the entry `index` of the table, the image, how both together are made of it and the sampler.
#[derive(Clone, Copy)]
pub struct Wish {
    index: Word,
    image: Word,
    together: Together,
    coord: Word,
    by: By,
}
/// An image with a sampler: made where it is used, which must be in one block.
#[derive(Clone, Copy)]
struct Together {
    ty: Word,
    image: Word,
    sampler: Word,
    lanes: bool,
}
impl Together {
    fn make(&self, tr: &mut T) -> R<Word> {
        let s = e(tr.b.sampled_image(self.ty, None, self.image, self.sampler))?;
        if self.lanes {
            tr.b.decorate(s, Decoration::NonUniform, []);
        }
        Ok(s)
    }
}

/// At the end of a block: writes down which levels its reads take, behind one branch for all of them. (Behind each read, it kept the card from reading several textures at a time: steps
/// over the whole screen that read a lot took up to four times as long, the main picture's materials a tenth, 2026-12-24.)
pub fn ask(tr: &mut T) -> R<()> {
    let (l, read) = (std::mem::take(&mut tr.wished), std::mem::take(&mut tr.touched));
    let Some(on) = tr.chosen.filter(|_| !l.is_empty() || !read.is_empty()) else { return Ok(()) };
    super::lanes::guarded(tr, on, &mut |tr| {
        l.iter().try_for_each(|w| wish(tr, w))?;
        super::memory::marks(tr, &read)
    })
}

/// Writes down which level a read takes, for its entry of the table: the lowest of all wishes stays (`ROW_WISHES`). A face with one point of the texture all over it (some
/// walls' backs) has no slopes, whatever the texture's size: endlessly fine by its number, and no wish.
fn wish(tr: &mut T, w: &Wish) -> R<()> {
    let f = tr.t.f32;
    let whole = matches!(w.by, By::Whole);
    let level = match w.by {
        By::Card(more) => {
            // (The second number: as the slopes have it, whether there is such a level or not.)
            let simg = w.together.make(tr)?;
            let l = e(tr.b.image_query_lod(tr.t.v2f, None, simg, w.coord))?;
            let l = e(tr.b.composite_extract(f, None, l, [1]))?;
            match more {
                Some(m) => e(tr.b.f_add(f, None, l, m))?,
                None => l,
            }
        }
        By::Slopes(dx, dy) => {
            let z = tr.i(0);
            let size = e(tr.b.image_query_size_lod(tr.t.v2i, None, w.image, z))?;
            let size = e(tr.b.convert_s_to_f(tr.t.v2f, None, size))?;
            let mut most = None;
            for d in [dx, dy] {
                let d = e(tr.b.f_mul(tr.t.v2f, None, d, size))?;
                let d = e(tr.b.dot(f, None, d, d))?;
                most = Some(match most {
                    Some(m) => tr.glsl2(f, GLOp::FMax, m, d)?,
                    None => d,
                });
            }
            let least = tr.f(1e-12);
            let d = tr.glsl2(f, GLOp::FMax, most.unwrap(), least)?;
            let d = tr.glsl1(f, GLOp::Log2, d)?;
            let half = tr.f(0.5);
            e(tr.b.f_mul(f, None, d, half))?
        }
        By::Level(l) => l,
        By::Whole => tr.f(-crate::WISH_ABOVE),
    };
    let (above, steps, most, z) = (tr.f(crate::WISH_ABOVE), tr.f(crate::WISH_STEPS), tr.f(255.0), tr.f(0.0));
    let l = e(tr.b.f_add(f, None, level, above))?;
    let l = e(tr.b.f_mul(f, None, l, steps))?;
    let l = tr.glsl2(f, GLOp::NMax, l, z)?;
    let l = tr.glsl2(f, GLOp::NMin, l, most)?;
    let mut l = e(tr.b.convert_f_to_u(tr.t.u32, None, l))?;
    if !whole {
        let (least, none) = (tr.f(-crate::WISH_ABOVE), tr.u(u32::MAX));
        let some = e(tr.b.f_ord_greater_than(tr.t.bool_, None, level, least))?;
        l = e(tr.b.select(tr.t.u32, None, some, l, none))?;
    }
    let row = super::memory::global(tr, crate::ROW_WISHES)?;
    super::memory::lower(tr, row, w.index, l)
}

fn sampler_at(tr: &mut T, s: u32) -> R<Word> {
    let var = match tr.img.samplers {
        Some(v) => v,
        None => {
            let v = array_of(tr, tr.sampler_ty, SAMPLERS_BINDING);
            tr.img.samplers = Some(v);
            v
        }
    };
    let u = tr.t.u32;
    let w3 = tr.sreg(s + 3)?;
    let (k, m) = (tr.u(SAMPLER_SHIFT), tr.u(SAMPLER_MASK));
    let i = e(tr.b.shift_right_logical(u, None, w3, k))?;
    let i = e(tr.b.bitwise_and(u, None, i, m))?;
    let same = !tr.lane_registers(s, 4);
    entry(tr, var, tr.sampler_ty, i, same)
}

impl T<'_> {
    /// Whether scalar registers may differ between lanes here: some `v_readfirstlane` or `v_readlane` writes one of them (a
    /// loop over the different values the lanes hold).
    pub fn lane_registers(&self, first: u32, n: u32) -> bool {
        (first..first + n).any(|r| self.img_lane_written(r))
    }
    fn img_lane_written(&self, r: u32) -> bool {
        self.lane_written[(r & 127) as usize]
    }
}

pub(crate) fn coord_count(s: Shape) -> u32 {
    match s {
        Shape::D1 => 1,
        Shape::D2 | Shape::D1Array => 2,
        Shape::D3 | Shape::Cube | Shape::D2Array => 3,
        Shape::CubeArray => 3,
    }
}

/// An integer coordinate from the program's (1D images are 2D here: y = 0 after x).
fn int_coord(tr: &mut T, shape: Shape, mut cs: Vec<Word>) -> R<Word> {
    if matches!(shape, Shape::D1 | Shape::D1Array) {
        let z = tr.i(0);
        cs.insert(1, z);
    }
    let ty = if cs.len() == 2 { tr.t.v2i } else { tr.t.v3i };
    e(tr.b.composite_construct(ty, None, cs))
}

/// The console's cube coordinates (s + 1.5, t + 1.5, face) as a direction.
fn cube_dir(tr: &mut T, s: Word, t: Word, face: Word) -> R<Word> {
    let (f, bt) = (tr.t.f32, tr.t.bool_);
    let (k15, two, one, m1) = (tr.f(1.5), tr.f(2.0), tr.f(1.0), tr.f(-1.0));
    let sc = e(tr.b.f_sub(f, None, s, k15))?;
    let tc = e(tr.b.f_sub(f, None, t, k15))?;
    let sc = e(tr.b.f_mul(f, None, sc, two))?;
    let tc = e(tr.b.f_mul(f, None, tc, two))?;
    let nsc = e(tr.b.f_negate(f, None, sc))?;
    let ntc = e(tr.b.f_negate(f, None, tc))?;
    let fr = tr.glsl1(f, GLOp::RoundEven, face)?;
    // Faces: +X, -X, +Y, -Y, +Z, -Z.
    let faces = [[one, ntc, nsc], [m1, ntc, sc], [sc, one, tc], [sc, m1, ntc], [sc, ntc, one], [nsc, ntc, m1]];
    let mut out = faces[5];
    for k in (0..5).rev() {
        let kf = tr.f(k as f32);
        let is = e(tr.b.f_ord_equal(bt, None, fr, kf))?;
        for c in 0..3 {
            out[c] = e(tr.b.select(f, None, is, faces[k][c], out[c]))?;
        }
    }
    e(tr.b.composite_construct(tr.t.v3f, None, out))
}

pub fn image(tr: &mut T, ins: &Inst) -> R<()> {
    let u = tr.t.u32;
    let (r, _) = *tr.plan.inst_res.get(&ins.pc).ok_or_else(|| format!("{:#x}: {} of an unknown image", ins.pc, ins.name()))?;
    let use_ = tr.shapes.get(r).ok_or_else(|| format!("{:#x}: {} of an image without a shape", ins.pc, ins.name()))?;
    let (shape, class, storage) = (use_.shape, use_.class, use_.storage);
    let op = ins.op;
    let vaddr = ins.mem_vaddr() as u32;
    let vd = ins.mem_vdata() as u32;
    let dmask = ins.mimg_dmask();
    let n = coord_count(shape);
    let (res_ty, comp_ty) = match class {
        Class::Float => (tr.t.v4f, tr.t.f32),
        Class::Int => (tr.t.v4i, tr.t.i32),
        Class::Uint => (tr.t.v4u, u),
    };
    let (image, img_ty, index) = image_at(tr, ins.mem_srsrc() as u32, shape, class, storage)?;
    // The components `mask` names, to registers in a row.
    let write = |tr: &mut T, res: Word, mask: u32| -> R<()> {
        for (k, c) in (0..4).filter(|c| mask & (1 << c) != 0).enumerate() {
            let x = e(tr.b.composite_extract(comp_ty, None, res, [c]))?;
            let x = tr.to_u(x)?;
            tr.set_vreg(vd + k as u32, x)?;
        }
        Ok(())
    };
    match op {
        0 | 1 => {
            let mut cs = Vec::new();
            for k in 0..n {
                let v = tr.vreg(vaddr + k)?;
                cs.push(tr.to_i(v)?);
            }
            let at = int_coord(tr, shape, cs)?;
            let res = if storage {
                e(tr.b.image_read(res_ty, None, image, at, None, []))?
            } else {
                let lod = if op == 1 {
                    let v = tr.vreg(vaddr + n)?;
                    tr.to_i(v)?
                } else {
                    tr.i(0)
                };
                e(tr.b.image_fetch(res_ty, None, image, at, Some(ImageOperands::LOD), [Operand::IdRef(lod)]))?
            };
            write(tr, res, dmask)
        }
        8 | 9 => {
            tr.img.writes = true;
            let mut cs = Vec::new();
            for k in 0..n {
                let v = tr.vreg(vaddr + k)?;
                cs.push(tr.to_i(v)?);
            }
            let at = int_coord(tr, shape, cs)?;
            let mut comps = Vec::new();
            let mut k = 0;
            for c in 0..4 {
                let v = if dmask & (1 << c) != 0 {
                    k += 1;
                    tr.vreg(vd + k - 1)?
                } else {
                    tr.u(0)
                };
                comps.push(match class {
                    Class::Float => tr.to_f(v)?,
                    Class::Int => tr.to_i(v)?,
                    Class::Uint => v,
                });
            }
            let texel = e(tr.b.composite_construct(res_ty, None, comps))?;
            let act = tr.active()?;
            super::lanes::guarded(tr, act, &mut |tr| ok(tr.b.image_write(image, at, texel, None, [])))
        }
        14 => {
            // Width, height, depth or layers, levels.
            let v = tr.vreg(vaddr)?;
            let lod = tr.to_i(v)?;
            let (n, ty) = if matches!(shape, Shape::D1 | Shape::D2 | Shape::Cube) { (2, tr.t.v2i) } else { (3, tr.t.v3i) };
            let size = if storage { e(tr.b.image_query_size(ty, None, image))? } else { e(tr.b.image_query_size_lod(ty, None, image, lod))? };
            let levels = if storage { tr.i(1) } else { e(tr.b.image_query_levels(tr.t.i32, None, image))? };
            let order: [u32; 3] = if shape == Shape::D1Array { [0, 2, 3] } else { [0, 1, 2] };
            let mut vals = Vec::new();
            for c in order {
                vals.push(if c < n { e(tr.b.composite_extract(tr.t.i32, None, size, [c]))? } else { tr.i(1) });
            }
            vals.push(levels);
            for (k, c) in (0..4).filter(|c| dmask & (1 << c) != 0).enumerate() {
                let x = tr.to_u(vals[c])?;
                tr.set_vreg(vd + k as u32, x)?;
            }
            Ok(())
        }
        32..=95 => {
            let res = sample(tr, ins, image, img_ty, index, shape, res_ty)?;
            // (A gather's mask names the component; its four texels always fill four registers.)
            write(tr, res, if op >= 64 { 0xF } else { dmask })
        }
        96 => {
            // image_get_lod: the level the sampler would take (clamped) and the raw one.
            let s = sampler_at(tr, ins.mimg_ssamp() as u32)?;
            let st = tr.b.type_sampled_image(img_ty);
            let si = e(tr.b.sampled_image(st, None, image, s))?;
            let (x, y) = (tr.vreg(vaddr)?, tr.vreg(vaddr + 1)?);
            let (x, y) = (tr.to_f(x)?, tr.to_f(y)?);
            let at = e(tr.b.composite_construct(tr.t.v2f, None, [x, y]))?;
            if tr.spec.stage != Stage::Pixel || shape != Shape::D2 {
                return Err(format!("{:#x}: image_get_lod of {shape:?} outside a pixel program", ins.pc));
            }
            let l = e(tr.b.image_query_lod(tr.t.v2f, None, si, at))?;
            for (k, c) in (0..2).filter(|c| dmask & (1 << c) != 0).enumerate() {
                let v = e(tr.b.composite_extract(tr.t.f32, None, l, [c]))?;
                let v = tr.to_u(v)?;
                tr.set_vreg(vd + k as u32, v)?;
            }
            Ok(())
        }
        _ => Err(format!("{:#x}: {}", ins.pc, ins.name())),
    }
}

/// Whether an instruction of a pixel program needs the other pixels of its block of 2x2: the card finds a texture's level by how the coordinates differ among them, and programs ask for each
/// other's registers (`ds_swizzle_b32` with its highest bit) to work out slopes themselves.
pub fn by_neighbours(ins: &Inst) -> bool {
    // (Not with derivatives or a level of the program's own, nor from the first level.)
    let sampled = ins.enc == gcn::Enc::Mimg && (ins.op == 96 || (32..64).contains(&ins.op) && !matches!(ins.op & 7, 2 | 3 | 4 | 7));
    sampled || ins.enc == gcn::Enc::Ds && ins.op == 53 && ins.ds_offset1() & 0x80 != 0
}

fn sample(tr: &mut T, ins: &Inst, image: Word, img_ty: Word, index: Word, shape: Shape, res_ty: Word) -> R<Word> {
    let f = tr.t.f32;
    let gather = ins.op >= 64;
    let base = if gather { ins.op - 64 } else { ins.op - 32 };
    let (has_o, b) = (base >= 16, base & 15);
    let (has_c, k) = (b >= 8, b & 7);
    // 0 plain, 1 cl, 2 d, 3 d_cl, 4 l, 5 b, 6 b_cl, 7 lz
    let (has_d, has_l, has_b, has_cl, has_lz) = (matches!(k, 2 | 3), k == 4, matches!(k, 5 | 6), matches!(k, 1 | 3 | 6), k == 7);
    let sampler = sampler_at(tr, ins.mimg_ssamp() as u32)?;
    let st = tr.b.type_sampled_image(img_ty);
    // (Both together only where they are used: that must be in one block.)
    let lanes = tr.lane_registers(ins.mem_srsrc() as u32, 8) || tr.lane_registers(ins.mimg_ssamp() as u32, 4);
    let together = Together { ty: st, image, sampler, lanes };
    let mut a = ins.mem_vaddr() as u32;
    let mut next = |tr: &mut T| -> R<Word> {
        a += 1;
        tr.vreg(a - 1)
    };
    let offset = if has_o { Some(next(tr)?) } else { None };
    let bias = if has_b { Some(next(tr)?) } else { None };
    let zcmp = if has_c { Some(next(tr)?) } else { None };
    let gdims = match shape {
        Shape::D1 | Shape::D1Array => 1,
        Shape::D3 | Shape::Cube | Shape::CubeArray => 3,
        _ => 2,
    };
    let derivs = if has_d {
        let mut d = Vec::new();
        for _ in 0..2 * gdims {
            let v = next(tr)?;
            d.push(tr.to_f(v)?);
        }
        let dy = d.split_off(gdims);
        Some((d, dy))
    } else {
        None
    };
    let mut cs = Vec::new();
    for _ in 0..coord_count(shape) {
        let v = next(tr)?;
        cs.push(tr.to_f(v)?);
    }
    let last = if has_l || has_cl { Some(next(tr)?) } else { None };
    let flat = matches!(shape, Shape::D2 | Shape::D2Array);
    if let (Some(ov), false, true) = (offset, gather, flat) {
        // Vulkan takes an offset from a register only on gathers: the coordinates move by that many texels of the level
        // read (exact for _lz; _l takes the level below, the rest level 0).
        let (u, i) = (tr.t.u32, tr.t.i32);
        let (z, six, k8) = (tr.u(0), tr.u(6), tr.u(8));
        let ox = e(tr.b.bit_field_s_extract(u, None, ov, z, six))?;
        let oy = e(tr.b.bit_field_s_extract(u, None, ov, k8, six))?;
        let zero_i = tr.i(0);
        let level = match last.filter(|_| has_l) {
            Some(l) => {
                let l = tr.to_f(l)?;
                let l = tr.glsl1(f, GLOp::Floor, l)?;
                let l = e(tr.b.convert_f_to_s(i, None, l))?;
                tr.glsl2(i, GLOp::SMax, l, zero_i)?
            }
            None => zero_i,
        };
        let ty = if shape == Shape::D2 { tr.t.v2i } else { tr.t.v3i };
        let size = e(tr.b.image_query_size_lod(ty, None, image, level))?;
        for (c, o) in [(0usize, ox), (1, oy)] {
            let n = e(tr.b.composite_extract(i, None, size, [c as u32]))?;
            let n = e(tr.b.convert_s_to_f(f, None, n))?;
            let o = tr.to_i(o)?;
            let o = e(tr.b.convert_s_to_f(f, None, o))?;
            let d = e(tr.b.f_div(f, None, o, n))?;
            cs[c] = e(tr.b.f_add(f, None, cs[c], d))?;
        }
    }
    let coord = match shape {
        Shape::Cube => cube_dir(tr, cs[0], cs[1], cs[2])?,
        Shape::CubeArray => {
            // The third holds element * 8 + face.
            let k8 = tr.f(8.0);
            let q = e(tr.b.f_div(f, None, cs[2], k8))?;
            let slice = tr.glsl1(f, GLOp::Floor, q)?;
            let s8 = e(tr.b.f_mul(f, None, slice, k8))?;
            let face = e(tr.b.f_sub(f, None, cs[2], s8))?;
            let d = cube_dir(tr, cs[0], cs[1], face)?;
            let c: Vec<Word> = (0..3).map(|k| e(tr.b.composite_extract(f, None, d, [k]))).collect::<R<_>>()?;
            e(tr.b.composite_construct(tr.t.v4f, None, [c[0], c[1], c[2], slice]))?
        }
        _ => {
            if matches!(shape, Shape::D1 | Shape::D1Array) {
                let half = tr.f(0.5);
                cs.insert(1, half);
            }
            let ty = if cs.len() == 2 { tr.t.v2f } else { tr.t.v3f };
            e(tr.b.composite_construct(ty, None, cs))?
        }
    };
    let mut mask = ImageOperands::NONE;
    let mut operands: Vec<Operand> = Vec::new();
    let mut explicit = true;
    // (Files' textures are flat, or cubes. What compares with a depth is a shadow map.)
    let asks = tr.chosen.is_some() && !gather && zcmp.is_none() && matches!(shape, Shape::D2 | Shape::Cube);
    let like = |tr: &mut T, by: By| {
        if asks {
            tr.wished.push(Wish { index, image, together, coord, by });
        }
    };
    if gather {
        // (Gathers read the first level; those with a level of their own don't occur.)
        if has_l || has_d {
            return Err(format!("{:#x}: {}", ins.pc, ins.name()));
        }
        if let Some(ov) = offset {
            if !flat {
                return Err(format!("{:#x}: {} of {shape:?}", ins.pc, ins.name()));
            }
            let u = tr.t.u32;
            let (z, six, k8) = (tr.u(0), tr.u(6), tr.u(8));
            let x = e(tr.b.bit_field_s_extract(u, None, ov, z, six))?;
            let y = e(tr.b.bit_field_s_extract(u, None, ov, k8, six))?;
            let (x, y) = (tr.to_i(x)?, tr.to_i(y)?);
            let o = e(tr.b.composite_construct(tr.t.v2i, None, [x, y]))?;
            mask |= ImageOperands::OFFSET;
            operands.push(Operand::IdRef(o));
        }
    } else if let Some((dx, dy)) = derivs {
        let (mut dx, mut dy) = (dx, dy);
        if gdims == 1 {
            let z = tr.f(0.0);
            dx.push(z);
            dy.push(z);
        }
        let ty = if dx.len() == 2 { tr.t.v2f } else { tr.t.v3f };
        let gx = e(tr.b.composite_construct(ty, None, dx))?;
        let gy = e(tr.b.composite_construct(ty, None, dy))?;
        // (A cube's slopes are of a direction: whole.)
        like(tr, if shape == Shape::D2 { By::Slopes(gx, gy) } else { By::Whole });
        mask |= ImageOperands::GRAD;
        operands.extend([Operand::IdRef(gx), Operand::IdRef(gy)]);
    } else if has_l || has_lz || tr.spec.stage != Stage::Pixel {
        let lod = match last.filter(|_| has_l) {
            Some(v) => tr.to_f(v)?,
            None => tr.f(0.0),
        };
        like(tr, if has_l { By::Level(lod) } else { By::Whole });
        mask |= ImageOperands::LOD;
        operands.push(Operand::IdRef(lod));
    } else {
        explicit = false;
        // The level the card picks: the program's own bias, and the one that keeps textures sharp under an upscaler.
        let mut bf = match bias {
            Some(v) => Some(tr.to_f(v)?),
            None => None,
        };
        if zcmp.is_none() {
            let g = super::memory::global(tr, ROW_IMAGES)?;
            let x = e(tr.b.composite_extract(tr.t.u32, None, g, [1]))?;
            let x = e(tr.b.bitcast(f, None, x))?;
            bf = Some(match bf {
                Some(v) => e(tr.b.f_add(f, None, v, x))?,
                None => x,
            });
        }
        like(tr, By::Card(bf));
        if let Some(v) = bf {
            mask |= ImageOperands::BIAS;
            operands.push(Operand::IdRef(v));
        }
        if has_cl {
            tr.warn(format!("{:#x}: the lowest level of {} is left out", ins.pc, ins.name()));
        }
    }
    let m = (mask != ImageOperands::NONE).then_some(mask);
    if offset.is_some() && !flat {
        return Err(format!("{:#x}: {} of {shape:?}", ins.pc, ins.name()));
    }
    let simg = together.make(tr)?;
    if gather {
        return match zcmp {
            Some(z) => {
                let z = tr.to_f(z)?;
                e(tr.b.image_dref_gather(res_ty, None, simg, coord, z, m, operands))
            }
            None => {
                let c = tr.u(ins.mimg_dmask().trailing_zeros().min(3));
                e(tr.b.image_gather(res_ty, None, simg, coord, c, m, operands))
            }
        };
    }
    if let Some(z) = zcmp {
        let z = tr.to_f(z)?;
        let r = if explicit { e(tr.b.image_sample_dref_explicit_lod(f, None, simg, coord, z, mask, operands))? } else { e(tr.b.image_sample_dref_implicit_lod(f, None, simg, coord, z, m, operands))? };
        let (z, one) = (tr.f(0.0), tr.f(1.0));
        return e(tr.b.composite_construct(tr.t.v4f, None, [r, z, z, one]));
    }
    if explicit { e(tr.b.image_sample_explicit_lod(res_ty, None, simg, coord, mask, operands)) } else { e(tr.b.image_sample_implicit_lod(res_ty, None, simg, coord, m, operands)) }
}
