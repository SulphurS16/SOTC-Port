//! What the programs that move particles read and write of a particle's place: moves <pack> [text of the name] [all]
//! For every `_update` program: which table of its registers (the pointer at +0x10) each buffer comes from, and which plain loads and stores of three or more words begin at an element's
//! first word. Counted by that shape, with one program's name for each; `all`: a line for each program.
use gcn::Enc;
use gcn::analysis::{Prov, Ptr};
use std::collections::BTreeMap;
#[path = "pack.rs"]
mod pack;

/// A V#'s place as the program finds it: the way through the tables, in words.
fn way(p: &Prov) -> String {
    fn ptr(p: &Ptr) -> String {
        match p {
            Ptr::User(i) => format!("s{i}"),
            Ptr::Mem(p, at) => format!("[{}+{at:#x}]", ptr(p)),
            _ => "?".into(),
        }
    }
    match p {
        Prov::Mem(p, at) => format!("{}+{at:#x}", ptr(p)),
        _ => "?".into(),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let text = a.get(1).filter(|x| *x != "all").cloned().unwrap_or("_update_".into());
    let all = a.iter().any(|x| x == "all");
    let mut by: BTreeMap<String, (u32, String)> = BTreeMap::new();
    let mut n = 0;
    for (name, h, p) in pack::programs(&a[0], None) {
        if !name.contains(&text) {
            continue;
        }
        n += 1;
        let code = gcn::decode_program(&p.code).expect("decodes");
        let plan = gcn::analysis::analyze_ex(&code, p.user_registers(), 0x6C00_0000_0000, true);
        let mut said = Vec::new();
        for i in &code {
            if i.enc != Enc::Mubuf || i.buf_offset() >= 12 {
                continue;
            }
            let words = match i.op { 12..=15 => [1, 2, 4, 3][i.op as usize - 12], 28..=31 => [1, 2, 4, 3][i.op as usize - 28], _ => continue };
            let from = plan.inst_res.get(&i.pc).map_or("?".into(), |r| way(&plan.resources[r.0].dwords[0]));
            if words >= 3 || i.buf_offset() > 0 {
                said.push(format!("{}{}@{}{} {from}", if i.op < 28 { "read" } else { "write" }, words, i.buf_offset(), if i.buf_idxen() { "" } else { " (no index)" }));
            }
        }
        // How many times a record is written, and whether that lies within a loop (between a branch back and where it leads).
        let loops: Vec<(u32, u32)> = code.iter().filter(|i| i.enc == Enc::Sopp && (2..=9).contains(&i.op)).filter_map(|i| i.branch_target().filter(|t| *t <= i.pc).map(|t| (t, i.pc))).collect();
        let at = |i: &gcn::Inst, off: &str| i.enc == Enc::Mubuf && i.buf_offset() == 0 && plan.inst_res.get(&i.pc).is_some_and(|r| way(&plan.resources[r.0].dwords[0]).ends_with(off));
        let records: Vec<&gcn::Inst> = code.iter().filter(|i| i.op == 30 && (at(i, "]+0xc0") || at(i, "]+0xd0"))).collect();
        let after: Vec<&gcn::Inst> = code.iter().filter(|i| i.op == 30 && (at(i, "]+0x100") || at(i, "]+0xf0"))).collect();
        let before: Vec<&gcn::Inst> = code.iter().filter(|i| (12..=15).contains(&i.op) && at(i, "]+0x50") && matches!(i.op, 14 | 15)).collect();
        let looped = |i: &gcn::Inst| loops.iter().any(|l| (l.0..=l.1).contains(&i.pc));
        said.push(format!("| {} records{}, {} after{}, {} before{}", records.len(), if records.iter().any(|i| looped(i)) { " looped" } else { "" }, after.len(), if after.iter().any(|i| records.iter().any(|r| i.pc < r.pc)) { " (one ahead of a record)" } else { "" }, before.len(), if before.iter().any(|i| records.iter().chain(&after).any(|r| i.pc > r.pc)) { " late" } else { "" }));
        // (The same ones together, in order.)
        let mut l: Vec<(String, u32)> = Vec::new();
        for s in said {
            match l.iter_mut().find(|x| x.0 == s) {
                Some(x) => x.1 += 1,
                None => l.push((s, 1)),
            }
        }
        l.sort();
        let s = l.iter().map(|(s, _)| s.clone()).collect::<Vec<_>>().join("; ");
        if all {
            println!("{h:016x} {name}: {s}");
        }
        let e = by.entry(s).or_default();
        *e = (e.0 + 1, name.clone());
    }
    println!("{n} programs");
    let mut l: Vec<_> = by.into_iter().collect();
    l.sort_by_key(|x| std::cmp::Reverse(x.1.0));
    for (s, (k, name)) in l.iter().take(40) {
        println!("{k:5} {s}   ({name})");
    }
}
