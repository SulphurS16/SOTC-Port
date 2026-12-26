//! Translations kept between runs: a translated program as bytes and back, and what a translation depends on.
//! (Translating is most of what the first frames of a place wait for; the driver keeps what it compiled, this keeps what we did.)

use crate::emit::{Class, How, ImageUse, Shape};
use crate::program::Stage;
use crate::{Program, Shader, Variant};
use gcn::analysis::{Prov, Ptr, SOp};
use std::sync::Arc;

/// The translator's own version: a hash of its source and the analysis', made when it is built. Kept translations of another
/// version are thrown away.
pub const VERSION: u64 = include!(concat!(env!("OUT_DIR"), "/version.rs"));

/// Bytes written in order.
#[derive(Default)]
pub struct W(pub Vec<u8>);

impl W {
    pub fn u8(&mut self, x: u8) {
        self.0.push(x);
    }
    pub fn u32(&mut self, x: u32) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    pub fn u64(&mut self, x: u64) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    pub fn len(&mut self, n: usize) {
        self.u32(n as u32);
    }
    pub fn str(&mut self, s: &str) {
        self.len(s.len());
        self.0.extend_from_slice(s.as_bytes());
    }
}

/// Bytes read in order; None once they run out or make no sense.
pub struct R<'a> {
    d: &'a [u8],
    at: usize,
}

impl<'a> R<'a> {
    pub fn new(d: &'a [u8]) -> Self {
        R { d, at: 0 }
    }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let x = self.d.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(x)
    }
    pub fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    pub fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    pub fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    pub fn bool(&mut self) -> Option<bool> {
        Some(self.u8()? != 0)
    }
    /// A count, no larger than the bytes left could hold.
    pub fn len(&mut self) -> Option<usize> {
        let n = self.u32()? as usize;
        (n <= self.d.len() - self.at).then_some(n)
    }
    pub fn str(&mut self) -> Option<String> {
        let n = self.len()?;
        String::from_utf8(self.take(n)?.to_vec()).ok()
    }
    pub fn done(&self) -> bool {
        self.at == self.d.len()
    }
}

const SOPS: [SOp; 23] = [
    SOp::Add,
    SOp::Sub,
    SOp::Mul,
    SOp::And,
    SOp::Or,
    SOp::Xor,
    SOp::AndN2,
    SOp::OrN2,
    SOp::Nand,
    SOp::Nor,
    SOp::Xnor,
    SOp::Shl,
    SOp::Shr,
    SOp::Ashr,
    SOp::BfeU,
    SOp::BfeI,
    SOp::Bfm,
    SOp::MinI,
    SOp::MinU,
    SOp::MaxI,
    SOp::MaxU,
    SOp::Carry,
    SOp::Borrow,
];
const SHAPES: [Shape; 7] = [Shape::D1, Shape::D2, Shape::D3, Shape::Cube, Shape::D1Array, Shape::D2Array, Shape::CubeArray];
const CLASSES: [Class; 3] = [Class::Float, Class::Int, Class::Uint];
const HOWS: [How; 4] = [How::Read, How::Added, How::Appended, How::Written];
const STAGES: [Stage; 3] = [Stage::Vertex, Stage::Pixel, Stage::Compute];

fn index<T: PartialEq>(all: &[T], x: &T) -> u8 {
    all.iter().position(|a| a == x).expect("listed") as u8
}

pub fn put_how(w: &mut W, h: How) {
    w.u8(index(&HOWS, &h));
}
pub fn get_how(r: &mut R) -> Option<How> {
    HOWS.get(r.u8()? as usize).copied()
}

pub fn put_ptr(w: &mut W, p: &Ptr) {
    match p {
        Ptr::User(i) => {
            w.u8(0);
            w.u32(*i as u32);
        }
        Ptr::Mem(p, at) => {
            w.u8(1);
            put_ptr(w, p);
            w.u32(*at);
        }
        Ptr::Abs(a) => {
            w.u8(2);
            w.u64(*a);
        }
        Ptr::Pair(ab) => {
            w.u8(3);
            put_prov(w, &ab.0);
            put_prov(w, &ab.1);
        }
    }
}

/// (Deeper than this is no program's: a guard against bytes that make no sense.)
const DEEPEST: u32 = 64;

pub fn get_ptr(r: &mut R, deep: u32) -> Option<Ptr> {
    if deep > DEEPEST {
        return None;
    }
    Some(match r.u8()? {
        0 => Ptr::User(r.u32()? as u16),
        1 => {
            let p = get_ptr(r, deep + 1)?;
            Ptr::Mem(Arc::new(p), r.u32()?)
        }
        2 => Ptr::Abs(r.u64()?),
        3 => Ptr::Pair(Arc::new((get_prov(r, deep + 1)?, get_prov(r, deep + 1)?))),
        _ => return None,
    })
}

pub fn put_prov(w: &mut W, p: &Prov) {
    match p {
        Prov::Unknown => w.u8(0),
        Prov::User(i) => {
            w.u8(1);
            w.u32(*i as u32);
        }
        Prov::Const(c) => {
            w.u8(2);
            w.u32(*c);
        }
        Prov::Mem(q, at) => {
            w.u8(3);
            put_ptr(w, q);
            w.u32(*at);
        }
        Prov::PtrLo(q, at) => {
            w.u8(4);
            put_ptr(w, q);
            w.u32(*at);
        }
        Prov::PtrHi(q, at) => {
            w.u8(5);
            put_ptr(w, q);
            w.u32(*at);
        }
        Prov::Op(op, ab) => {
            w.u8(6);
            w.u8(index(&SOPS, op));
            put_prov(w, &ab.0);
            put_prov(w, &ab.1);
        }
        Prov::DynLo(l) => {
            w.u8(7);
            put_prov(w, l);
        }
        Prov::DynHi(lh) => {
            w.u8(8);
            put_prov(w, &lh.0);
            put_prov(w, &lh.1);
        }
    }
}

pub fn get_prov(r: &mut R, deep: u32) -> Option<Prov> {
    if deep > DEEPEST {
        return None;
    }
    let d = deep + 1;
    Some(match r.u8()? {
        0 => Prov::Unknown,
        1 => Prov::User(r.u32()? as u16),
        2 => Prov::Const(r.u32()?),
        3 => Prov::Mem(get_ptr(r, d)?, r.u32()?),
        4 => Prov::PtrLo(get_ptr(r, d)?, r.u32()?),
        5 => Prov::PtrHi(get_ptr(r, d)?, r.u32()?),
        6 => {
            let op = *SOPS.get(r.u8()? as usize)?;
            Prov::Op(op, Arc::new((get_prov(r, d)?, get_prov(r, d)?)))
        }
        7 => Prov::DynLo(Arc::new(get_prov(r, d)?)),
        8 => Prov::DynHi(Arc::new((get_prov(r, d)?, get_prov(r, d)?))),
        _ => return None,
    })
}

pub fn put_image(w: &mut W, i: &ImageUse) {
    w.u32(i.resource);
    w.u8(index(&SHAPES, &i.shape));
    w.u8(index(&CLASSES, &i.class));
    w.u8(i.storage as u8);
}
pub fn get_image(r: &mut R) -> Option<ImageUse> {
    Some(ImageUse { resource: r.u32()?, shape: *SHAPES.get(r.u8()? as usize)?, class: *CLASSES.get(r.u8()? as usize)?, storage: r.bool()? })
}

impl Shader {
    /// The translation as bytes, its words included.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = W::default();
        w.u8(index(&STAGES, &self.stage));
        for x in [self.targets, self.whole_targets] {
            w.u8(x);
        }
        for x in [self.writes_depth, self.writes_memory, self.wave, self.wave64, self.subgroups, self.structured] {
            w.u8(x as u8);
        }
        w.u32(self.outputs);
        w.u32(self.inputs);
        w.u8(self.corners.is_some() as u8);
        if let Some(c) = &self.corners {
            w.len(c.values.len());
            c.values.iter().for_each(|(s, more)| [*s, more[0], more[1]].into_iter().for_each(|x| w.u8(x)));
            c.weights.iter().for_each(|x| w.u8(x.unwrap_or(u8::MAX)));
            w.u32(c.others);
        }
        w.len(self.images.len());
        for i in &self.images {
            put_image(&mut w, i);
        }
        w.len(self.sources.len());
        for s in &self.sources {
            s.put(&mut w);
        }
        self.reach.put(&mut w);
        self.formats.put(&mut w);
        w.len(self.warnings.len());
        for x in &self.warnings {
            w.str(x);
        }
        w.len(self.spirv.len());
        for x in &self.spirv {
            w.u32(*x);
        }
        w.0
    }

    /// A translation from `to_bytes`; None if the bytes aren't one.
    pub fn from_bytes(d: &[u8]) -> Option<Shader> {
        let mut r = R::new(d);
        let stage = *STAGES.get(r.u8()? as usize)?;
        let (targets, whole_targets) = (r.u8()?, r.u8()?);
        let (writes_depth, writes_memory, wave, wave64, subgroups, structured) = (r.bool()?, r.bool()?, r.bool()?, r.bool()?, r.bool()?, r.bool()?);
        let (outputs, inputs) = (r.u32()?, r.u32()?);
        let corners = if r.bool()? {
            let values = (0..r.len()?).map(|_| Some((r.u8()?, [r.u8()?, r.u8()?]))).collect::<Option<Vec<_>>>()?;
            let mut weight = || r.u8().map(|x| (x != u8::MAX).then_some(x));
            Some(crate::Corners { values, weights: [weight()?, weight()?], others: r.u32()? })
        } else {
            None
        };
        let images = (0..r.len()?).map(|_| get_image(&mut r)).collect::<Option<Vec<_>>>()?;
        let sources = (0..r.len()?).map(|_| crate::Source::get(&mut r)).collect::<Option<Vec<_>>>()?;
        let reach = crate::Reach::get(&mut r)?;
        let formats = crate::Formats::get(&mut r)?;
        let warnings = (0..r.len()?).map(|_| r.str()).collect::<Option<Vec<_>>>()?;
        let n = r.u32()? as usize;
        let spirv = (0..n).map(|_| r.u32()).collect::<Option<Vec<_>>>()?;
        r.done().then_some(Shader { spirv, stage, targets, whole_targets, writes_depth, writes_memory, outputs, inputs, corners, wave, wave64, subgroups, structured, images, sources, reach, formats, warnings })
    }
}

impl Program {
    /// A hash of all a translation of the program depends on (but the variant and the options).
    pub fn fingerprint(&self) -> u64 {
        let mut h = Fnv::default();
        h.word(index(&STAGES, &self.stage) as u32);
        // (The first two registers say where the program was loaded: another place in every run.)
        for x in [&self.code[..], self.registers.get(2..).unwrap_or_default(), &self.embedded, &self.image] {
            h.word(x.len() as u32);
            h.words(x);
        }
        h.bytes(format!("{:?}{:?}{:?}{:?}", self.usage, self.vertex_inputs, self.exports, self.pixel_inputs).as_bytes());
        h.0
    }
}

impl Variant {
    /// A hash of what makes the variant (None: one with probes, which isn't kept).
    pub fn fingerprint(&self) -> Option<u64> {
        if !self.probes.is_empty() || !self.probe_sets.is_empty() {
            return None;
        }
        let mut h = Fnv::default();
        h.words(&[self.missing_inputs, self.flip_targets as u32, self.record.map_or(u32::MAX, |r| r as u32), self.images.len() as u32]);
        for (n, s, c) in &self.images {
            h.words(&[*n, index(&SHAPES, s) as u32, index(&CLASSES, c) as u32]);
        }
        // (Only where it is set: what was kept before there were any stays good.)
        if let Some(l) = self.last {
            h.words(&[0x4C41_5354, l as u32]);
        }
        if self.unasked {
            h.words(&[0x554E_4153]);
        }
        if self.position {
            h.words(&[0x504F_5349]);
        }
        if self.inside {
            h.words(&[0x494E_5344]);
        }
        if self.many {
            h.words(&[0x4D41_4E59]);
        }
        if let Some(m) = &self.moves {
            h.words(&[0x4D4F_5645, m.tables[0], m.tables[1], m.before, m.record, m.after, m.models]);
        }
        Some(h.0)
    }
}

impl crate::Options {
    pub fn fingerprint(&self) -> u64 {
        let mut h = Fnv::default();
        h.bytes(format!("{self:?}").as_bytes());
        h.0
    }
}

pub struct Fnv(pub u64);
impl Default for Fnv {
    fn default() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
}
impl Fnv {
    pub fn bytes(&mut self, d: &[u8]) {
        for b in d {
            self.0 = (self.0 ^ *b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    pub fn word(&mut self, x: u32) {
        self.bytes(&x.to_le_bytes());
    }
    pub fn words(&mut self, x: &[u32]) {
        for w in x {
            self.word(*w);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provenances_come_back() {
        let p = Ptr::Mem(Arc::new(Ptr::User(2)), 0x30);
        let list = [
            Prov::Unknown,
            Prov::User(7),
            Prov::Const(0xdead_beef),
            Prov::Mem(p.clone(), 0x10),
            Prov::PtrLo(Ptr::Abs(0x1234_5678_9abc), 4),
            Prov::PtrHi(Ptr::Pair(Arc::new((Prov::User(4), Prov::Const(5)))), 8),
            Prov::Op(SOp::BfeU, Arc::new((Prov::Mem(p.clone(), 0), Prov::Const(0x40010)))),
            Prov::DynLo(Arc::new(Prov::User(1))),
            Prov::DynHi(Arc::new((Prov::User(1), Prov::Mem(p, 4)))),
        ];
        let mut w = W::default();
        for x in &list {
            put_prov(&mut w, x);
        }
        let mut r = R::new(&w.0);
        for x in &list {
            assert_eq!(get_prov(&mut r, 0).as_ref(), Some(x));
        }
        assert!(r.done());
    }

    #[test]
    fn nonsense_is_refused() {
        // (A count larger than the bytes left, a kind that doesn't exist, bytes cut short.)
        assert!(Shader::from_bytes(&[0xff; 7]).is_none());
        assert!(get_prov(&mut R::new(&[9]), 0).is_none());
        assert!(get_prov(&mut R::new(&[3, 1]), 0).is_none());
        let mut deep = vec![];
        for _ in 0..200 {
            deep.extend_from_slice(&[7]);
        }
        assert!(get_prov(&mut R::new(&deep), 0).is_none());
    }
}
