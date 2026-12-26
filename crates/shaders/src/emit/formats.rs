//! Vertex programs made for the formats a draw's buffers really have.
//!
//! The game's vertex programs fetch their vertices by formatted loads, five to eight each, and each load's format stands in the buffer's
//! description, which the program reads while running. Written out for every format there is, the decoding was most of a program: some 150
//! instructions a load, for every vertex. The descriptions lie in tables the processor can follow from a draw's registers (all 21,600 of the
//! game's vertex programs, `examples/formats.rs`), so a draw's formats are known when its pipeline is chosen: they are handed to the driver as
//! specialization constants, one for each description, and it keeps only the way those formats are read. A constant left at `ANY_FORMAT`
//! has the program read the format while running, as before.
//!
//! (After another port, its `emit/memory.rs`, 196615b, where the machine code went from 30.7 to 10.8 KB at the median.)

use super::sources::{self, Read};
use gcn::analysis::{Prov, Ptr};

/// What no format is: a constant left so has the program read the format while running.
pub const ANY_FORMAT: u32 = u32::MAX;
/// The bits of a description's last word that say how an element is read: the channels' order, the kind of number, their widths.
pub const FORMAT_BITS: u32 = 0x7FFFF;
/// So many of a program's descriptions get a constant; the formats of others are read while running.
pub const MOST_FORMATS: usize = 12;

/// Where the formats a program's constants stand for lie: the last word of each buffer's description, in the constants' order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Formats {
    words: Vec<Prov>,
    /// The same where all of them stand in tables a table of the registers' names: the register, where in the first table the second's address lies, where
    /// in that one the word is. (Every vertex program's but a dozen's.)
    quick: Vec<(u8, u32, u32)>,
}

impl Formats {
    pub(super) fn of(words: Vec<Prov>) -> Formats {
        let two = |p: &Prov| match p {
            Prov::Mem(Ptr::Mem(a, at), by) => match **a {
                Ptr::User(r) => Some((r as u8, *at, *by)),
                _ => None,
            },
            _ => None,
        };
        let quick: Option<Vec<_>> = words.iter().map(two).collect();
        Formats { quick: quick.unwrap_or_default(), words }
    }
    pub fn len(&self) -> usize {
        self.words.len()
    }
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
    /// Where they lie, in the constants' order: the register that names the first table, where in it the second's address is, where in that one the word. None where one lies otherwise.
    pub fn places(&self) -> Option<&[(u8, u32, u32)]> {
        (self.quick.len() == self.words.len()).then_some(&self.quick)
    }

    /// The formats as a draw's registers lead to them; `ANY_FORMAT` for one that can't be read or that says nothing (yet).
    #[inline]
    pub fn read(&self, user: &[u32], read: Read) -> [u32; MOST_FORMATS] {
        let mut out = [ANY_FORMAT; MOST_FORMATS];
        let known = |w: Option<u32>| w.map(|w| w & FORMAT_BITS).filter(|w| *w != 0).unwrap_or(ANY_FORMAT);
        if self.quick.len() == self.words.len() {
            let mut table = (u8::MAX, 0, None);
            for (o, &(r, at, by)) in out.iter_mut().zip(&self.quick) {
                if (table.0, table.1) != (r, at) {
                    let two = |a: u32, b: u32| a as u64 | ((b & 0xFFFF) as u64) << 32;
                    let first = user.get(r as usize).zip(user.get(r as usize + 1)).map(|(a, b)| two(*a, *b) + at as u64);
                    table = (r, at, first.and_then(|a| Some(two(read(a)?, read(a + 4)?))));
                }
                *o = known(table.2.and_then(|t| read(t + by as u64)));
            }
        } else {
            for (o, p) in out.iter_mut().zip(&self.words) {
                *o = known(sources::value(p, user, read));
            }
        }
        out
    }

    pub(crate) fn put(&self, w: &mut crate::keep::W) {
        w.len(self.words.len());
        for p in &self.words {
            crate::keep::put_prov(w, p);
        }
    }
    pub(crate) fn get(r: &mut crate::keep::R) -> Option<Formats> {
        let n = r.len()?;
        Some(Formats::of((0..n).map(|_| crate::keep::get_prov(r, 0)).collect::<Option<Vec<_>>>()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draws_formats_are_found_behind_its_registers() {
        // Two descriptions in the table the first word of the registers' table names, one straight behind the registers' own pointer.
        let word = |at: u32, by: u32| Prov::Mem(Ptr::Mem(std::sync::Arc::new(Ptr::User(0)), at), by);
        let l = Formats::of(vec![word(0, 28), word(0, 76), word(32, 28)]);
        assert_eq!(l.quick.len(), 3);
        let memory = |a: u64| match a {
            0x1000 => Some(0x2000),
            0x1004 => Some(0),
            0x1020 => Some(0x3000),
            0x1024 => Some(0),
            0x201C => Some(0xFFF8_0000 | 13 << 15 | 7 << 12 | 0xFAC),
            // (The table is there, this description isn't yet.)
            0x204C => Some(0),
            _ => None,
        };
        let w = l.read(&[0x1000, 0], &memory);
        assert_eq!(w[..3], [13 << 15 | 7 << 12 | 0xFAC, ANY_FORMAT, ANY_FORMAT]);
        // The long way finds the same.
        let mut slow = l.clone();
        slow.quick.clear();
        assert_eq!(slow.read(&[0x1000, 0], &memory), w);
        assert_eq!(l.read(&[], &memory), [ANY_FORMAT; MOST_FORMATS]);
    }
}
