//! What an image is (flat, deep, cube, array; numbers as fractions or whole) isn't said in the program's file: the console
//! reads it from the T# while running. Here it has to be known when the program is translated, so it is worked out from how
//! the program uses the image; `Variant::images` puts right what the runtime finds different in a T#.

use crate::{Stage, Variant};
use gcn::analysis::{Plan, Prov, Ptr, ResKind};
use gcn::{Enc, Inst};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Shape {
    D1,
    D2,
    D3,
    Cube,
    D1Array,
    D2Array,
    CubeArray,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Class {
    Float,
    Int,
    Uint,
}

/// One image of the program: where its T# comes from (the analysis' number) and what it is taken for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageUse {
    pub resource: u32,
    pub shape: Shape,
    pub class: Class,
    pub storage: bool,
}

/// Places in the engine's tables (the program's stage, the table's place among the program's own words, the image's in the table) whose images aren't what their use
/// looks like. Of 611 images whose kind was met in play, a place had one kind in all but four of 121 places, and at these it was never the guessed one
/// (2026-12-24): a program met for the first time isn't made twice, which held a frame up for a tenth of a second. (The first: what the lighting reads of the
/// surfaces, 32 programs met, 44 not yet.) A place told wrong costs what a wrong guess always did.
const PLACES: &[(Stage, u32, u32, (Shape, Class), (Shape, Class))] = &[
    (Stage::Pixel, 8, 2304, (Shape::D2, Class::Float), (Shape::D2, Class::Uint)),
    (Stage::Pixel, 40, 176, (Shape::D2, Class::Uint), (Shape::D3, Class::Uint)),
    (Stage::Pixel, 48, 176, (Shape::D2, Class::Uint), (Shape::D3, Class::Uint)),
    (Stage::Pixel, 0, 2432, (Shape::D2, Class::Float), (Shape::D3, Class::Float)),
    (Stage::Pixel, 0, 2720, (Shape::D3, Class::Float), (Shape::D2, Class::Float)),
    (Stage::Vertex, 24, 64, (Shape::D3, Class::Float), (Shape::D2, Class::Float)),
    (Stage::Vertex, 24, 80, (Shape::D3, Class::Float), (Shape::D2, Class::Float)),
    (Stage::Vertex, 32, 192, (Shape::D3, Class::Float), (Shape::D2, Class::Float)),
    (Stage::Compute, 0, 48, (Shape::D2, Class::Float), (Shape::D2, Class::Uint)),
    (Stage::Compute, 8, 272, (Shape::D2, Class::Float), (Shape::D3, Class::Float)),
    (Stage::Compute, 8, 312, (Shape::D2, Class::Float), (Shape::D3, Class::Float)),
    (Stage::Compute, 8, 336, (Shape::D2, Class::Uint), (Shape::D3, Class::Uint)),
    (Stage::Compute, 8, 464, (Shape::D2, Class::Float), (Shape::D3, Class::Float)),
    (Stage::Compute, 8, 512, (Shape::D2, Class::Float), (Shape::D3, Class::Float)),
];
fn by_place(stage: Option<Stage>, first: Option<&Prov>, guess: (Shape, Class)) -> (Shape, Class) {
    let Some(Prov::Mem(Ptr::Mem(table, a), b)) = first else { return guess };
    if **table != Ptr::User(0) {
        return guess;
    }
    PLACES.iter().find(|p| Some(p.0) == stage && (p.1, p.2) == (*a, *b) && p.3 == guess).map_or(guess, |p| p.4)
}

pub struct Shapes {
    by_resource: BTreeMap<usize, ImageUse>,
}

impl Shapes {
    pub fn of(code: &[Inst], plan: &Plan, v: &Variant, stage: Option<Stage>) -> Shapes {
        let mut uses: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (k, i) in code.iter().enumerate() {
            if i.enc == Enc::Mimg {
                if let Some(&(r, _)) = plan.inst_res.get(&i.pc) {
                    uses.entry(r).or_default().push(k);
                }
            }
        }
        let cubes = cube_registers(code);
        let by_resource = uses
            .into_iter()
            .filter(|(r, _)| plan.resources[*r].kind == ResKind::Image)
            .map(|(r, at)| {
                let known = v.images.iter().find(|x| x.0 == r as u32);
                let (shape, class) = known.map_or_else(|| by_place(stage, plan.resources[r].dwords.first(), (shape(code, &at, &cubes), class(code, &at))), |x| (x.1, x.2));
                (r, ImageUse { resource: r as u32, shape, class, storage: plan.resources[r].written })
            })
            .collect();
        Shapes { by_resource }
    }
    pub fn get(&self, resource: usize) -> Option<ImageUse> {
        self.by_resource.get(&resource).copied()
    }
    pub fn list(&self) -> Vec<ImageUse> {
        self.by_resource.values().copied().collect()
    }
}

/// Vector registers an instruction reads and writes (first, count), as far as these rules need them.
fn reads(i: &Inst) -> Vec<(u16, u16)> {
    let mut v = Vec::new();
    match i.enc {
        Enc::Vop1 => v.push((i.src(0), 1)),
        Enc::Vop2 | Enc::Vopc => {
            v.push((i.src(0), 1));
            v.push((i.src(1), 1));
            // (v_mac, v_madmk, v_madak's accumulator.)
            if i.enc == Enc::Vop2 && matches!(i.op, 0x1F) {
                v.push((i.vdst() + 256, 1));
            }
        }
        Enc::Vop3 => {
            for k in 0..3 {
                v.push((i.src(k), 1));
            }
            if i.op == 0x11F {
                v.push((i.vdst() + 256, 1));
            }
        }
        Enc::Exp => {
            for k in 0..4 {
                v.push((i.exp_vsrc(k) + 256, 1));
            }
        }
        Enc::Mimg => {
            // (Only the coordinates it has in any case: two, or three of an array or cube.)
            v.push((i.mem_vaddr() + 256, address_words(i, if i.mimg_da() { 3 } else { 2 })));
            if matches!(i.op, 8 | 9) {
                v.push((i.mem_vdata() + 256, 4));
            }
        }
        Enc::Mubuf | Enc::Mtbuf => {
            v.push((i.mem_vaddr() + 256, i.buf_idxen() as u16 + i.buf_offen() as u16));
            if matches!(i.op, 4..=7 | 24..=31 | 48..=61) {
                v.push((i.mem_vdata() + 256, 4));
            }
        }
        Enc::Ds => {
            v.push((i.ds_addr() + 256, 1));
            v.push((i.ds_data0() + 256, 2));
            v.push((i.ds_data1() + 256, 2));
        }
        _ => {}
    }
    v.retain(|x| x.0 >= 256);
    v
}
fn writes(i: &Inst) -> Option<(u16, u16)> {
    let v = i.vdst() + 256;
    match i.enc {
        Enc::Vop1 if i.op == 2 => None, // v_readfirstlane
        Enc::Vop1 => Some((v, 1)),
        Enc::Vop2 if i.op == 1 => None, // v_readlane
        Enc::Vop2 => Some((v, 1)),
        Enc::Vop3 if i.op < 0x100 || matches!(i.op, 0x101 | 0x182) => None,
        Enc::Vop3 => Some((v, 1)),
        Enc::Vintrp => Some((v, 1)),
        Enc::Mimg if !matches!(i.op, 8 | 9) => Some((i.mem_vdata() + 256, if i.op >= 64 { 4 } else { i.mimg_dmask().count_ones() as u16 })),
        Enc::Mubuf | Enc::Mtbuf if i.op <= 3 => Some((i.mem_vdata() + 256, i.op + 1)),
        Enc::Mubuf if (8..=11).contains(&i.op) => Some((i.mem_vdata() + 256, 1)),
        Enc::Mubuf if (12..=15).contains(&i.op) => Some((i.mem_vdata() + 256, [1, 2, 4, 3][i.op as usize - 12])),
        Enc::Ds if i.op >= 32 => Some((v, 1)),
        _ => None,
    }
}

/// Registers before the coordinates (offset, bias, compare value), and how many words the address has in all with `coords`
/// coordinates.
fn lead(i: &Inst) -> u16 {
    if i.op < 32 {
        return 0;
    }
    let base = if i.op >= 64 { i.op - 64 } else { i.op - 32 };
    let b = base & 15;
    let k = b & 7;
    (base >= 16) as u16 + matches!(k, 5 | 6) as u16 + (b >= 8) as u16
}
pub(crate) fn address_words(i: &Inst, coords: u16) -> u16 {
    if i.op == 14 {
        return 1;
    }
    let k = if i.op >= 32 { (i.op - if i.op >= 64 { 64 } else { 32 }) & 7 } else { 0 };
    lead(i) + coords + if matches!(k, 2 | 3) { 2 * coords } else { 0 } + (matches!(k, 1 | 3 | 4 | 6) || matches!(i.op, 1 | 9)) as u16
}

/// Where each value made by v_cubeid lives: the instruction's place and its register.
fn cube_registers(code: &[Inst]) -> Vec<(usize, u16)> {
    code.iter().enumerate().filter(|(_, i)| i.enc == Enc::Vop3 && i.op == 0x144).map(|(k, i)| (k, i.vdst() + 256)).collect()
}

/// The instruction that last wrote `reg` before `at`, in program order.
pub(super) fn writer(code: &[Inst], at: usize, reg: u16) -> Option<usize> {
    (0..at).rev().find(|&k| writes(&code[k]).is_some_and(|(a, n)| (a..a + n).contains(&reg)))
}

/// The next instructions after each one (the end of the program has none).
fn followers(code: &[Inst]) -> Vec<[Option<usize>; 2]> {
    let place: std::collections::HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.pc, k)).collect();
    code.iter()
        .enumerate()
        .map(|(k, i)| {
            let next = (k + 1 < code.len()).then_some(k + 1);
            match i.branch_target() {
                _ if i.is_endpgm() => [None, None],
                Some(t) => [place.get(&t).copied(), if i.op == 2 { None } else { next }],
                None => [next, None],
            }
        })
        .collect()
}

/// Whether the value `reg` holds at `at` was made for nothing but this address: written before, and read by nothing that
/// surely reads it on any way on from there. (A compiler leaves no value without a use: then it is the third coordinate.)
fn made_for_address(code: &[Inst], next: &[[Option<usize>; 2]], at: usize, reg: u16) -> bool {
    let hit = |v: (u16, u16)| (v.0..v.0 + v.1).contains(&reg);
    let Some(w) = writer(code, at, reg) else { return false };
    // (A write by fewer lanes leaves the others' value standing: it ends the search only where nothing changed the lanes at
    // work since the value was made.)
    let mut seen = vec![false; code.len()];
    let mut todo: Vec<(usize, bool)> = next[w].iter().flatten().map(|&k| (k, true)).collect();
    while let Some((k, same)) = todo.pop() {
        if std::mem::replace(&mut seen[k], true) {
            continue;
        }
        let i = &code[k];
        if reads(i).into_iter().any(hit) {
            return false;
        }
        if same && writes(i).is_some_and(hit) {
            continue;
        }
        let same = same && !super::may_write_exec(i);
        todo.extend(next[k].iter().flatten().map(|&k| (k, same)));
    }
    true
}

fn shape(code: &[Inst], at: &[usize], cubes: &[(usize, u16)]) -> Shape {
    // A cube's face comes from v_cubeid, straight or (an array of cubes) with the element's number added. (Not every compiler
    // marks a cube's read as one of an array: RenderSpecularIBL's probes, whose description is picked while running, aren't.)
    for &k in at {
        let i = &code[k];
        if i.op < 32 {
            continue;
        }
        let face = i.mem_vaddr() + 256 + lead(i) + 2;
        if let Some(w) = writer(code, k, face) {
            let from_cube = |reg: u16, before: usize| cubes.iter().any(|&(c, r)| r == reg && c < before && writer(code, before, reg) == Some(c));
            if code[w].enc == Enc::Vop3 && code[w].op == 0x144 {
                return Shape::Cube;
            }
            let srcs = reads(&code[w]);
            if srcs.iter().any(|s| from_cube(s.0, w)) {
                return if matches!(code[w].enc, Enc::Vop1) { Shape::Cube } else { Shape::CubeArray };
            }
        }
    }
    if at.iter().any(|&k| code[k].mimg_da()) {
        return Shape::D2Array;
    }
    // Two or three coordinates: the third is there if the register after the second was made for it, in most of the uses.
    let next = followers(code);
    let mut votes = 0i32;
    for &k in at {
        let i = &code[k];
        if i.op == 14 {
            continue;
        }
        if i.op >= 32 && (i.op - 32) & 16 != 0 {
            return Shape::D2; // (read with an offset in texels)
        }
        let words = address_words(i, 2);
        // (With a level of detail behind the coordinates one more register belongs to the address either way.)
        let third = i.mem_vaddr() + 256 + words;
        votes += if made_for_address(code, &next, k, third) { 1 } else { -1 };
    }
    if votes > 0 { Shape::D3 } else { Shape::D2 }
}

/// Whether an instruction takes a source as a whole number, as a float, or says nothing.
fn taken_as(i: &Inst, reg: u16) -> Option<Class> {
    let name = i.name();
    let n = name.as_str();
    if matches!(i.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3) && reads(i).iter().any(|r| r.0 == reg) {
        if n.starts_with("v_mov") || n.starts_with("v_cndmask") {
            return None;
        }
        if n.starts_with("v_cvt_f32_u32") || n.starts_with("v_cvt_f32_i32") || n.starts_with("v_cvt_f32_ubyte") || n.starts_with("v_cvt_f32_f16") || n.starts_with("v_readfirstlane") {
            return Some(Class::Uint);
        }
        if n.starts_with("v_cvt_") || n.contains("_f32") || n.contains("_f16") {
            return Some(Class::Float);
        }
        return Some(Class::Uint);
    }
    None
}

fn class(code: &[Inst], at: &[usize]) -> Class {
    let mut votes = 0i32;
    for &k in at {
        let i = &code[k];
        if matches!(i.op, 8 | 9) {
            // Stored values: what made them.
            for c in 0..i.mimg_dmask().count_ones() as u16 {
                let reg = i.mem_vdata() + 256 + c;
                if let Some(w) = writer(code, k, reg) {
                    let n = code[w].name();
                    if n.contains("_f32") && !n.starts_with("v_cmp") && !n.starts_with("v_cvt_u32_f32") && !n.starts_with("v_cvt_i32_f32") {
                        votes -= 1;
                    } else if n.contains("_u32") || n.contains("_b32") && !n.starts_with("v_mov") && !n.starts_with("v_cndmask") || n.contains("_i32") {
                        votes += 1;
                    }
                }
            }
            continue;
        }
        if i.op == 14 || i.op >= 32 && i.mimg_da() && (i.op - 32) & 8 != 0 {
            continue;
        }
        let Some((first, n)) = writes(i) else { continue };
        for reg in first..first + n {
            for j in &code[k + 1..] {
                if let Some(c) = taken_as(j, reg) {
                    votes += if c == Class::Float { -1 } else { 1 };
                }
                if writes(j).is_some_and(|(a, n)| (a..a + n).contains(&reg)) {
                    break;
                }
            }
        }
    }
    if votes > 0 { Class::Uint } else { Class::Float }
}
