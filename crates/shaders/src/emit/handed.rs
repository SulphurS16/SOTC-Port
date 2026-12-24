//! Buffers through which the lanes of a group hand something to each other: written and read back within one run of the program, with nothing in the program that
//! orders the two. On the console that is right: the 64 lanes of a wave run in step, so what one instruction wrote is there for the next one of every lane. Here
//! they are lanes of their own.
//!
//! Told by the program's blocks: a loop that both writes and reads such a buffer (a sort that merges ever longer runs from one list into another and back). Where a
//! read only comes behind a write it may be of something else: such places are only counted. (From another port, its `emit/handed.rs`, 6966a06.)

use gcn::analysis::Plan;
use gcn::{Enc, Inst};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Default, Debug, PartialEq)]
pub struct Handed {
    /// The instructions that read or write such a buffer.
    pub at: BTreeSet<u32>,
    /// Buffers read behind a write without a loop around both.
    pub behind: usize,
}

pub fn find(plan: &Plan, code: &[Inst]) -> Handed {
    // For each written buffer the blocks and places of its plain stores and loads. (What atomics give back is in order by itself.)
    let starts = super::block_starts(code);
    let ranges = super::block_ranges(code, &starts);
    let starts: Vec<u32> = starts.into_iter().collect();
    let mut uses: BTreeMap<usize, Vec<(usize, usize, bool)>> = BTreeMap::new();
    for (b, r) in ranges.iter().enumerate() {
        for k in r.clone() {
            let i = &code[k];
            // (An element's place that differs from lane to lane; a word every lane reads alike is nobody's.)
            if !matches!(i.enc, Enc::Mubuf | Enc::Mtbuf) || !(i.buf_idxen() || i.buf_offen()) {
                continue;
            }
            let store = matches!(i.op, 4..=7) || i.enc == Enc::Mubuf && matches!(i.op, 24 | 26 | 28..=31);
            let load = matches!(i.op, 0..=3) || i.enc == Enc::Mubuf && matches!(i.op, 8..=15);
            if store || load {
                if let Some(r) = plan.inst_res.get(&i.pc) {
                    uses.entry(r.0).or_default().push((b, k, store));
                }
            }
        }
    }
    uses.retain(|_, l| l.iter().any(|x| x.2) && l.iter().any(|x| !x.2));
    let mut out = Handed::default();
    if uses.is_empty() {
        return out;
    }
    // Which block leads to which.
    let n = starts.len();
    let of = |pc: u32| starts.binary_search(&pc).ok();
    let mut leads = vec![vec![false; n]; n];
    for (b, r) in ranges.iter().enumerate() {
        let Some(last) = r.clone().next_back().map(|k| &code[k]) else { continue };
        if last.is_endpgm() {
            continue;
        }
        if let Some(t) = last.branch_target().and_then(of) {
            leads[b][t] = true;
        }
        // (2: s_branch, which always goes there.)
        if (last.branch_target().is_none() || last.op != 2) && b + 1 < n {
            leads[b][b + 1] = true;
        }
    }
    for k in 0..n {
        for a in 0..n {
            if leads[a][k] {
                let row = leads[k].clone();
                leads[a].iter_mut().zip(row).for_each(|(x, y)| *x |= y);
            }
        }
    }
    for l in uses.values() {
        let pairs = || l.iter().filter(|x| x.2).flat_map(|w| l.iter().filter(|x| !x.2).map(move |r| (w, r)));
        if pairs().any(|(w, r)| leads[w.0][r.0] && leads[r.0][w.0]) {
            out.at.extend(l.iter().map(|x| code[x.1].pc));
        } else if pairs().any(|(w, r)| w.0 == r.0 && w.1 < r.1 || w.0 != r.0 && leads[w.0][r.0]) {
            out.behind += 1;
        }
    }
    out
}
