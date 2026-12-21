//! What a program's images really are, read from their T#s on the processor: the analysis knows from which registers and which
//! pointers each T# comes, so a draw's own registers lead to it.

use super::shapes::{Class, ImageUse, Shape};
use gcn::analysis::{Plan, Prov, Ptr};

/// Where the two words of an image's T# come from that say its format and its kind.
#[derive(Clone, Debug)]
pub struct Source {
    pub image: ImageUse,
    words: [Prov; 2],
}

pub(super) fn of(plan: &Plan, images: &[ImageUse]) -> Vec<Source> {
    images.iter().filter_map(|i| plan.resources.get(i.resource as usize).filter(|r| r.dwords.len() == 8).map(|r| Source { image: *i, words: [r.dwords[1].clone(), r.dwords[3].clone()] })).collect()
}

pub(super) type Read<'a> = &'a dyn Fn(u64) -> Option<u32>;

pub(super) fn pointer(p: &Ptr, user: &[u32], read: Read) -> Option<u64> {
    let two = |a: u32, b: u32| a as u64 | ((b & 0xFFFF) as u64) << 32;
    Some(match p {
        Ptr::User(i) => two(*user.get(*i as usize)?, *user.get(*i as usize + 1)?),
        Ptr::Mem(p, at) => {
            let a = pointer(p, user, read)? + *at as u64;
            two(read(a)?, read(a + 4)?)
        }
        Ptr::Abs(_) => return None,
        Ptr::Pair(ab) => two(value(&ab.0, user, read)?, value(&ab.1, user, read)?),
    })
}

pub(super) fn value(p: &Prov, user: &[u32], read: Read) -> Option<u32> {
    Some(match p {
        Prov::Unknown | Prov::DynLo(_) | Prov::DynHi(_) => return None,
        Prov::User(i) => *user.get(*i as usize)?,
        Prov::Const(c) => *c,
        Prov::Mem(p, at) => read(pointer(p, user, read)? + *at as u64)?,
        Prov::PtrLo(p, by) => (pointer(p, user, read)? + *by as u64) as u32,
        Prov::PtrHi(p, by) => ((pointer(p, user, read)? + *by as u64) >> 32) as u32,
        Prov::Op(o, ab) => o.apply(value(&ab.0, user, read)?, value(&ab.1, user, read)?),
    })
}

impl Source {
    /// What the image is with a draw's registers: Ok as the program takes it or as it should; Err: its T# can't be read (it
    /// depends on the lane) or is empty.
    pub fn look(&self, user: &[u32], read: Read) -> Result<(Shape, Class), bool> {
        let (Some(w1), Some(w3)) = (value(&self.words[0], user, read), value(&self.words[1], user, read)) else { return Err(false) };
        if w1 >> 20 & 0x3F == 0 || w3 >> 28 < 8 {
            return Err(true);
        }
        let class = match w1 >> 26 & 15 {
            4 => Class::Uint,
            5 => Class::Int,
            _ => Class::Float,
        };
        // (Whether an instruction names a layer stands in the code, so "array" stays as it is; a T# of an array read without one
        // gives its first layer.)
        let i = &self.image;
        let layered = matches!(i.shape, Shape::D2Array | Shape::Cube | Shape::CubeArray | Shape::D1Array);
        let shape = match w3 >> 28 {
            10 => Shape::D3,
            8 | 12 => i.shape,
            11 => match i.shape {
                Shape::D3 if i.storage => Shape::D2Array,
                Shape::D3 => Shape::Cube,
                Shape::D2Array if !i.storage => Shape::Cube,
                s => s,
            },
            _ if layered => Shape::D2Array,
            _ => Shape::D2,
        };
        Ok((shape, class))
    }
}

impl Source {
    pub(crate) fn put(&self, w: &mut crate::keep::W) {
        crate::keep::put_image(w, &self.image);
        for p in &self.words {
            crate::keep::put_prov(w, p);
        }
    }
    pub(crate) fn get(r: &mut crate::keep::R) -> Option<Source> {
        use crate::keep::*;
        Some(Source { image: get_image(r)?, words: [get_prov(r, 0)?, get_prov(r, 0)?] })
    }
}
