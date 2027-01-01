//! By which samplers a pack's programs look textures up, those that compare depths and those that don't: compares <pack>
//! Each sampler by where its S# comes from (the engine keeps fifteen of them in one table, 16 bytes each, whose address stands at +0x10 of most programs' own table); how many programs look up so, with an example.
//! A PC's card may compare in every lookup through a sampler that compares, whatever the program says (NVIDIA's before the GTX 16 do, for depths and single floats): none that compares may be used without.
use gcn::Enc;
use gcn::analysis::{Prov, Ptr};
use std::collections::BTreeMap;
#[path = "pack.rs"]
mod pack;
fn place(p: &Ptr) -> String {
    match p {
        Ptr::User(i) => format!("user{i}"),
        Ptr::Mem(p, at) => format!("[{}+{at:x}]", place(p)),
        Ptr::Abs(a) => format!("abs {a:x}"),
        Ptr::Pair(_) => "pair".into(),
    }
}
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut all: BTreeMap<(String, &str), (usize, String)> = BTreeMap::new();
    for (name, h, p) in pack::programs(&a[0], None) {
        let Ok(code) = gcn::decode_program(&p.code) else { continue };
        let plan = gcn::analysis::analyze_ex(&code, p.user_registers(), 0x6C00_0000_0000, true);
        let mut seen = std::collections::BTreeSet::new();
        for i in code.iter().filter(|i| i.enc == Enc::Mimg) {
            let Some((_, Some(s))) = plan.inst_res.get(&i.pc) else { continue };
            let n = i.name();
            let compares = n.split('_').any(|x| x == "c");
            let from = match &plan.resources[*s].dwords[0] {
                Prov::Mem(p, at) => format!("{}+{at:x}", place(p)),
                Prov::User(r) => format!("register {r}"),
                x => format!("{x:?}"),
            };
            seen.insert((from, if compares { "compares" } else { "plain" }));
        }
        for k in seen {
            let e = all.entry(k).or_insert_with(|| (0, format!("{h:016x} {name}")));
            e.0 += 1;
        }
    }
    for ((from, how), (n, example)) in all { println!("{how:9} {n:6}  {from:40} {example}"); }
}
