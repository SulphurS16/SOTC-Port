//! Buffers a program only appends to: every store goes to a place that comes from a counter's answer (buffer_atomic_add that
//! returns the old value), so no two lanes of any step ever write the same one. Several such steps need no order among
//! themselves.
//!
//! A forward pass over the program's blocks: which vector registers may hold a number made from such an answer. Where it can't
//! follow, nothing counts as appended.

use gcn::analysis::{Plan, ResKind};
use gcn::{Enc, Inst, OP_VGPR0};
use std::collections::{BTreeSet, HashMap, VecDeque};

/// Vector registers, a bit each.
#[derive(Clone, Copy, Default, PartialEq)]
struct Set([u64; 4]);
impl Set {
    fn has(&self, r: u16) -> bool {
        r < 256 && self.0[r as usize >> 6] >> (r & 63) & 1 != 0
    }
    fn put(&mut self, r: u16, n: u16, on: bool) {
        for r in r..(r + n).min(256) {
            let bit = 1 << (r & 63);
            let w = &mut self.0[r as usize >> 6];
            *w = if on { *w | bit } else { *w & !bit };
        }
    }
    /// True: something was new.
    fn join(&mut self, o: &Set) -> bool {
        let before = *self;
        self.0.iter_mut().zip(o.0).for_each(|(a, b)| *a |= b);
        *self != before
    }
}

const ADD: u16 = 50;

/// Registers a memory instruction gives back.
fn loaded(i: &Inst) -> u16 {
    match (i.enc, i.op) {
        (Enc::Mubuf | Enc::Mtbuf, 0..=3) => i.op + 1,
        (Enc::Mubuf, 8..=12) => 1,
        (Enc::Mubuf, 13) => 2,
        (Enc::Mubuf, 14) => 4,
        (Enc::Mubuf, 15) => 3,
        (Enc::Mubuf, 48..) if i.buf_glc() => 2,
        (Enc::Mubuf | Enc::Mtbuf, _) => 0,
        _ => 4,
    }
}
/// Whether it is a plain store into a buffer.
fn stores(i: &Inst) -> bool {
    matches!((i.enc, i.op), (Enc::Mubuf | Enc::Mtbuf, 4..=7) | (Enc::Mubuf, 24 | 26 | 28..=31))
}

fn step(s: &mut Set, i: &Inst) {
    match i.enc {
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 => {
            let sources = match i.enc {
                Enc::Vop1 => 1,
                Enc::Vop3 => 3,
                _ => 2,
            };
            let from = (0..sources).any(|k| i.src(k) >= OP_VGPR0 && s.has(i.src(k) - OP_VGPR0));
            // (Compares and reads of one lane give scalars; those aren't followed.)
            match i.vop3_equiv() {
                Some(0..=0xFF | 0x180 | 0x182 | 0x101) => {}
                _ => s.put(i.vdst(), 1, from),
            }
        }
        Enc::Mubuf if i.op == ADD && i.buf_glc() => s.put(i.mem_vdata(), 1, true),
        Enc::Mubuf | Enc::Mtbuf | Enc::Mimg => s.put(i.mem_vdata(), loaded(i), false),
        Enc::Ds => s.put(i.vdst(), 2, false),
        Enc::Vintrp => s.put(i.vdst(), 1, false),
        _ => {}
    }
}

/// The resources that are only appended to.
pub(super) fn appended(plan: &Plan, code: &[Inst]) -> BTreeSet<usize> {
    let of = |i: &Inst| plan.inst_res.get(&i.pc).map(|r| r.0);
    // Written by stores alone, and there is a counter at all.
    let mut l: BTreeSet<usize> = plan.resources.iter().enumerate().filter(|(_, r)| r.kind == ResKind::Buffer && r.written && !r.read).map(|(i, _)| i).collect();
    if l.is_empty() || !code.iter().any(|i| i.enc == Enc::Mubuf && i.op == ADD && i.buf_glc()) {
        return BTreeSet::new();
    }
    // Basic blocks.
    let index: HashMap<u32, usize> = code.iter().enumerate().map(|(i, x)| (x.pc, i)).collect();
    let mut starts = BTreeSet::from([0usize]);
    for (i, x) in code.iter().enumerate() {
        if let Some(t) = x.branch_target() {
            let Some(&j) = index.get(&t) else { return BTreeSet::new() };
            starts.extend([j, i + 1]);
        } else if x.is_endpgm() {
            starts.insert(i + 1);
        }
    }
    let starts: Vec<usize> = starts.into_iter().filter(|s| *s < code.len()).collect();
    let end = |b: usize| starts.get(b + 1).copied().unwrap_or(code.len());
    let mut entry: Vec<Option<Set>> = vec![None; starts.len()];
    entry[0] = Some(Set::default());
    let mut work = VecDeque::from([0usize]);
    while let Some(b) = work.pop_front() {
        let mut s = entry[b].unwrap();
        code[starts[b]..end(b)].iter().for_each(|i| step(&mut s, i));
        let last = &code[end(b) - 1];
        let mut next = vec![];
        if !last.is_endpgm() {
            if let Some(t) = last.branch_target() {
                next.push(index[&t]);
            }
            // (2: s_branch, which always goes there.)
            if last.branch_target().is_none() || last.op != 2 {
                next.push(end(b));
            }
        }
        for n in next {
            let Ok(n) = starts.binary_search(&n) else { continue };
            let new = match &mut entry[n] {
                Some(e) => e.join(&s),
                e => {
                    *e = Some(s);
                    true
                }
            };
            if new && !work.contains(&n) {
                work.push_back(n);
            }
        }
    }
    for b in 0..starts.len() {
        let Some(mut s) = entry[b] else { continue };
        for i in &code[starts[b]..end(b)] {
            if stores(i) && !(i.buf_idxen() && s.has(i.mem_vaddr())) {
                of(i).map(|r| l.remove(&r));
            }
            step(&mut s, i);
        }
    }
    l
}
