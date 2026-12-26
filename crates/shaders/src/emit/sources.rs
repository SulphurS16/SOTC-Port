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

/// Which texture an image is, for lists of what a frame's steps read (tests): the last word of its T#, where the renderer puts its
/// texture's number, as a draw's registers lead to it.
pub struct Named {
    pub image: ImageUse,
    word: Prov,
}

impl Named {
    pub fn number(&self, user: &[u32], read: &dyn Fn(u64) -> Option<u32>) -> Option<u32> {
        value(&self.word, user, read)
    }
    /// A program's images, analysed anew: the kept translations don't say it.
    pub fn of(p: &crate::Program, images: &[ImageUse]) -> Vec<Named> {
        let Ok(code) = gcn::decode_program(&p.code) else { return Vec::new() };
        let plan = gcn::analysis::analyze_ex(&code, p.user_registers(), super::memory::CODE_BASE, true);
        images.iter().filter_map(|i| plan.resources.get(i.resource as usize).filter(|r| r.dwords.len() == 8).map(|r| Named { image: *i, word: r.dwords[7].clone() })).collect()
    }
}

/// What a look at an image's T# finds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Look {
    /// What the image is.
    Is(Shape, Class),
    /// Nothing stands there yet.
    Empty,
    /// Its table can't be read at this moment.
    Unread,
    /// It depends on what the lanes work out: nothing the processor could follow.
    Never,
}

/// Whether the processor can follow a word to where it comes from.
pub(super) fn followed(p: &Prov) -> bool {
    match p {
        Prov::Unknown | Prov::DynLo(_) | Prov::DynHi(_) => false,
        Prov::User(_) | Prov::Const(_) => true,
        Prov::Mem(p, _) | Prov::PtrLo(p, _) | Prov::PtrHi(p, _) => followed_to(p),
        Prov::Op(_, ab) => followed(&ab.0) && followed(&ab.1),
    }
}
fn followed_to(p: &Ptr) -> bool {
    match p {
        Ptr::User(_) => true,
        Ptr::Mem(p, _) => followed_to(p),
        Ptr::Abs(_) => false,
        Ptr::Pair(ab) => followed(&ab.0) && followed(&ab.1),
    }
}

impl Source {
    /// Where its description lies, if that is in a table the first registers' table names: where in this one the other's address is, where in that one the description.
    pub fn place(&self) -> Option<(u32, u32)> {
        match &self.words[0] {
            // (The description's second word.)
            Prov::Mem(Ptr::Mem(p, table), at) if matches!(**p, Ptr::User(0)) => Some((*table, at.checked_sub(4)?)),
            _ => None,
        }
    }
    /// What the image is with a draw's registers.
    pub fn look(&self, user: &[u32], read: Read) -> Look {
        let (Some(w1), Some(w3)) = (value(&self.words[0], user, read), value(&self.words[1], user, read)) else {
            return if self.words.iter().all(followed) { Look::Unread } else { Look::Never };
        };
        if w1 >> 20 & 0x3F == 0 || w3 >> 28 < 8 {
            return Look::Empty;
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
        Look::Is(shape, class)
    }
}

impl Source {
    /// Where the second of the T#'s eight words lies with a draw's registers, that word and the fourth (tests).
    pub fn at(&self, user: &[u32], read: Read) -> (Option<u64>, Option<u32>, Option<u32>) {
        let at = match &self.words[0] {
            Prov::Mem(p, at) => pointer(p, user, read).map(|a| a + *at as u64),
            _ => None,
        };
        (at, value(&self.words[0], user, read), value(&self.words[1], user, read))
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A T# reached from the registers by one table: its words are read at 0x1000 + 0x40 + 4 and + 12.
    fn source() -> Source {
        let table = || Ptr::User(0);
        let word = |at: u32| Prov::Mem(table(), at);
        Source { image: ImageUse { resource: 5, shape: Shape::D2, class: Class::Float, storage: false }, words: [word(0x44), word(0x4C)] }
    }

    #[test]
    fn a_look_tells_nothing_yet_from_cannot_be_read() {
        let (s, user) = (source(), [0x1000u32, 0]);
        // A volume of floats: format 12, numbers 7; type 10.
        let volume = |a: u64| match a {
            0x1044 => Some(12 << 20 | 7 << 26),
            0x104C => Some(10u32 << 28),
            _ => None,
        };
        assert_eq!(s.look(&user, &volume), Look::Is(Shape::D3, Class::Float));
        // Zeros: the table isn't filled yet. No answer: its memory can't be read now. Neither says what the image is.
        assert_eq!(s.look(&user, &|_| Some(0)), Look::Empty);
        assert_eq!(s.look(&user, &|_| None), Look::Unread);
        // What the lanes work out can't be followed at all.
        let lanes = Source { words: [Prov::Unknown, Prov::Unknown], ..source() };
        assert_eq!(lanes.look(&user, &volume), Look::Never);
    }
}
