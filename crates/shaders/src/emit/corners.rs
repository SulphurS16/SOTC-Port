//! For cards whose pixel programs can't read a triangle's three corners (`VK_KHR_fragment_shader_barycentric` is missing on NVIDIA's before the GTX 16, AMD's before the RX 6000 and Intel's Arc A):
//! a stage of our own between vertex and pixel program hands them on. It passes each triangle as it is, with the three corners' values, which are the same all over it, and with the weights of the
//! second and third corner, which the card interpolates.
//!
//! 7,082 of the game's 8,135 pixel programs read them (`examples/corners.rs`): vertex programs pack what they hand on, so pixel programs take it raw, unpack it and interpolate for themselves.
//! None needs more than 14 places here, and no vertex program hands on anything but its position and such values.
//! (After another port, `rdna/src/translate/gs.rs`, 2026-12-26.)

use crate::RECORD_LOCATION;
use crate::program::Program;
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{self, BuiltIn, Decoration, ExecutionMode, ExecutionModel, StorageClass, Word};
use std::collections::{BTreeMap, BTreeSet};

/// Places every card takes from the stage before the pixel program: Intel's 116 numbers, four in each.
const PLACES: u32 = 29;

/// Where a pixel program finds what it reads of the corners.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Corners {
    /// Each value read there: its own place holds the first corner's, these two the second's and the third's.
    pub values: Vec<(u8, [u8; 2])>,
    /// The places of the weights I and J: those interpolated linearly, those in perspective.
    pub weights: [Option<u8>; 2],
    /// The other places it takes, a bit each.
    pub others: u32,
}

impl Corners {
    /// `read`: the attributes read at the corners; `addr`: which weights the program is handed (SPI_PS_INPUT_ADDR). None: nothing is read there, or too few places are left.
    pub(super) fn of(p: &Program, addr: u32, read: &BTreeSet<u32>) -> Option<Corners> {
        if read.is_empty() {
            return None;
        }
        let all = p.pixel_inputs.iter().fold(0u32, |m, i| m | 1 << i.semantic);
        let mut free = (0..PLACES).filter(|l| (all | 1 << RECORD_LOCATION) >> l & 1 == 0).map(|l| l as u8);
        let mut values = BTreeMap::new();
        for s in read.iter().map(|a| p.pixel_inputs[*a as usize].semantic) {
            if let std::collections::btree_map::Entry::Vacant(e) = values.entry(s) {
                e.insert([free.next()?, free.next()?]);
            }
        }
        let mut weights = [None; 2];
        for (w, bits) in weights.iter_mut().zip([0x70, 0x07]) {
            if addr & bits != 0 {
                *w = Some(free.next()?);
            }
        }
        let others = values.keys().fold(all, |m, s| m & !(1 << s));
        Some(Corners { values: values.into_iter().collect(), weights, others })
    }

    /// The place of a value's second (1) or third (2) corner.
    pub(super) fn place(&self, semantic: u8, corner: u32) -> Option<u32> {
        self.values.iter().find(|v| v.0 == semantic).map(|v| v.1[corner as usize - 1] as u32)
    }

    /// The stage for this pixel program and a vertex program that hands on values at the places `handed` (a bit each); `record`: and a draw's own pointer (`RECORD_LOCATION`).
    pub fn stage(&self, handed: u32, record: bool) -> Vec<u32> {
        let mut b = Builder::new();
        b.set_version(1, 5);
        b.capability(spirv::Capability::Shader);
        b.capability(spirv::Capability::Geometry);
        b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
        let (void, f32t, u32t) = (b.type_void(), b.type_float(32, None), b.type_int(32, 0));
        let (v2, v4, u2) = (b.type_vector(f32t, 2), b.type_vector(f32t, 4), b.type_vector(u32t, 2));
        let k: Vec<Word> = (0..4).map(|n| b.constant_bit32(u32t, n)).collect();
        let vertex = b.type_struct([v4]);
        b.decorate(vertex, Decoration::Block, []);
        b.member_decorate(vertex, 0, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
        // (Passes that test for the same depth are drawn without this stage.)
        b.member_decorate(vertex, 0, Decoration::Invariant, []);
        let mut all: Vec<Word> = Vec::new();
        let mut global = |b: &mut Builder, ty: Word, class: StorageClass, place: Option<u32>| {
            let ty = b.type_pointer(None, class, ty);
            let id = b.id();
            b.module_mut().types_global_values.push(rspirv::dr::Instruction::new(spirv::Op::Variable, Some(ty), Some(id), vec![Operand::StorageClass(class)]));
            if let Some(l) = place {
                b.decorate(id, Decoration::Location, [Operand::LiteralBit32(l)]);
            }
            all.push(id);
            id
        };
        let three = |b: &mut Builder, ty: Word| b.type_array(ty, k[3]);
        let (vertices, values, pointers) = (three(&mut b, vertex), three(&mut b, v4), three(&mut b, u2));
        let from = global(&mut b, vertices, StorageClass::Input, None);
        let to = global(&mut b, vertex, StorageClass::Output, None);
        let corners = self.values.iter().fold(0, |m, v| m | 1u32 << v.0);
        let ins: BTreeMap<u32, Word> = (0..32).filter(|l| (handed & (corners | self.others)) >> l & 1 != 0).map(|l| (l, global(&mut b, values, StorageClass::Input, Some(l)))).collect();
        // Each output: the place of the value, and of which corner always; None: of the corner handed on.
        let mut outs: Vec<(Word, u32, Option<usize>)> = Vec::new();
        for l in (0..32).filter(|l| self.others >> l & 1 != 0) {
            outs.push((global(&mut b, v4, StorageClass::Output, Some(l)), l, None));
        }
        for (s, more) in &self.values {
            for (corner, l) in [*s, more[0], more[1]].into_iter().enumerate() {
                let v = global(&mut b, v4, StorageClass::Output, Some(l as u32));
                b.decorate(v, Decoration::Flat, []);
                outs.push((v, *s as u32, Some(corner)));
            }
        }
        let weights: Vec<Word> = self
            .weights
            .iter()
            .enumerate()
            .filter_map(|(perspective, l)| {
                let v = global(&mut b, v2, StorageClass::Output, Some((*l)? as u32));
                if perspective == 0 {
                    b.decorate(v, Decoration::NoPerspective, []);
                }
                Some(v)
            })
            .collect();
        let pointer = record.then(|| {
            let i = global(&mut b, pointers, StorageClass::Input, Some(RECORD_LOCATION));
            let o = global(&mut b, u2, StorageClass::Output, Some(RECORD_LOCATION));
            b.decorate(o, Decoration::Flat, []);
            (i, o)
        });
        let (f0, f1) = (b.constant_bit32(f32t, 0f32.to_bits()), b.constant_bit32(f32t, 1f32.to_bits()));
        let nothing = b.constant_composite(v4, [f0; 4]);
        let weight = [b.constant_composite(v2, [f0, f0]), b.constant_composite(v2, [f1, f0]), b.constant_composite(v2, [f0, f1])];
        let (in4, in2, out4) = (b.type_pointer(None, StorageClass::Input, v4), b.type_pointer(None, StorageClass::Input, u2), b.type_pointer(None, StorageClass::Output, v4));
        let ty = b.type_function(void, []);
        let build = "a module of the port's own";
        let f = b.begin_function(void, None, spirv::FunctionControl::NONE, ty).expect(build);
        b.begin_block(None).expect(build);
        let load = |b: &mut Builder, ptr: Word, ty: Word, v: Word, at: &[Word]| {
            let p = b.access_chain(ptr, None, v, at.iter().copied()).expect(build);
            b.load(ty, None, p, None, []).expect(build)
        };
        let places: Vec<Word> = (0..3).map(|c| load(&mut b, in4, v4, from, &[k[c], k[0]])).collect();
        let read: BTreeMap<u32, Vec<Word>> = ins.iter().map(|(l, v)| (*l, (0..3).map(|c| load(&mut b, in4, v4, *v, &[k[c]])).collect())).collect();
        let pointer = pointer.map(|(i, o)| (load(&mut b, in2, u2, i, &[k[0]]), o));
        let place = b.access_chain(out4, None, to, [k[0]]).expect(build);
        for c in 0..3 {
            b.store(place, places[c], None, []).expect(build);
            for (v, l, of) in &outs {
                b.store(*v, read.get(l).map_or(nothing, |r| r[of.unwrap_or(c)]), None, []).expect(build);
            }
            for v in &weights {
                b.store(*v, weight[c], None, []).expect(build);
            }
            if let Some((v, o)) = pointer {
                b.store(o, v, None, []).expect(build);
            }
            b.emit_vertex().expect(build);
        }
        b.end_primitive().expect(build);
        b.ret().expect(build);
        b.end_function().expect(build);
        b.entry_point(ExecutionModel::Geometry, f, "main", all);
        b.execution_mode(f, ExecutionMode::Triangles, []);
        b.execution_mode(f, ExecutionMode::Invocations, [1]);
        b.execution_mode(f, ExecutionMode::OutputTriangleStrip, []);
        b.execution_mode(f, ExecutionMode::OutputVertices, [3]);
        b.module().assemble()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stage_hands_all_three_corners_on() {
        // The value at place 1 is read at the corners, 0 and 3 are taken as they come; the vertex program hands on 0 and 1.
        let c = Corners { values: vec![(1, [2, 4])], weights: [None, Some(5)], others: 0b1001 };
        assert_eq!((c.place(1, 1), c.place(1, 2), c.place(3, 1)), (Some(2), Some(4), None));
        let of = |w: &[u32]| rspirv::dr::load_words(w).expect("reads").entry_points[0].operands.len() - 3;
        // In: the vertices, 0, 1. Out: the vertex, 0, 3, the value three times, the weights. With the pointer one of each more.
        assert_eq!((of(&c.stage(0b0011, false)), of(&c.stage(0b0011, true))), (10, 12));
        assert_ne!(c.stage(0b0011, false), c.stage(0b1011, false));
    }
}
