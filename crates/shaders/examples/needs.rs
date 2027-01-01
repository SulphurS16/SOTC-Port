//! What a program's translation asks of a card: needs <pack> HASH...   its capabilities, extensions, execution modes, kinds of instructions, and the sizes of its group's memory.
use shaders::{Options, Variant};
use std::collections::BTreeMap;
#[path = "pack.rs"]
mod pack;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let old = a.iter().any(|x| x == "--gtx10");
    let o = if old { Options { max_reconverge: false, barycentric: false, corner_stage: true, ..Options::default() } } else { Options::default() };
    let want: Vec<u64> = a[1..].iter().filter_map(|x| u64::from_str_radix(x, 16).ok()).collect();
    let (mut caps, mut ops): (BTreeMap<String, usize>, BTreeMap<String, usize>) = Default::default();
    let mut n = 0;
    for (name, h, p) in pack::programs(&a[0], None) {
        if !want.is_empty() && !want.contains(&h) { continue; }
        let Ok(x) = p.translate(&o, &Variant::default()) else { continue };
        let m = rspirv::dr::load_words(&x.spirv).expect("a module");
        n += 1;
        for c in &m.capabilities { *caps.entry(format!("{:?}", c.operands[0])).or_default() += 1; }
        for c in &m.extensions { *caps.entry(format!("{:?}", c.operands[0])).or_default() += 1; }
        for c in &m.execution_modes { *caps.entry(format!("mode {:?}", c.operands[1])).or_default() += 1; }
        for i in m.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.instructions) { *ops.entry(format!("{:?}", i.class.opcode)).or_default() += 1; }
        if want.len() == 1 { println!("{name}"); }
    }
    println!("{n} programs");
    for (k, v) in caps { println!("  {v:6} {k}"); }
    println!("{}", ops.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "));
}
