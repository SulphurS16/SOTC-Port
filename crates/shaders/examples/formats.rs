//! How the vertex programs of a pack read their vertices: formats <pack> [list]
//! For each: how many formatted loads (`buffer_load_format_*`, whose format the buffer's description names while running) it has, how many descriptions they
//! use, and whether the processor can follow the description's last word (the format) from a draw's registers. With `list`: a line for each program.
use gcn::Enc;
use gcn::analysis::{Prov, Ptr};
use shaders::Stage;
use std::collections::BTreeMap;
#[path = "pack.rs"]
mod pack;

fn followed(p: &Prov) -> bool {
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

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let list = a.get(1).is_some_and(|x| x == "list");
    let mut loads: BTreeMap<(Stage2, usize), usize> = BTreeMap::new();
    let mut descs: BTreeMap<(Stage2, usize), usize> = BTreeMap::new();
    let (mut never, mut all) = (0, 0);
    let mut words: BTreeMap<String, usize> = BTreeMap::new();
    for (name, h, p) in pack::programs(&a[0], None) {
        let st = match p.stage {
            Stage::Vertex => 0,
            Stage::Pixel => 1,
            _ => 2,
        };
        let Ok(code) = gcn::decode_program(&p.code) else { continue };
        let plan = gcn::analysis::analyze_ex(&code, p.user_registers(), 0x1_0000_0000, true);
        let l: Vec<_> = code.iter().filter(|i| i.enc == Enc::Mubuf && i.op <= 3).collect();
        *loads.entry((st, l.len())).or_default() += 1;
        let mut res: Vec<usize> = l.iter().filter_map(|i| plan.inst_res.get(&i.pc).map(|r| r.0)).collect();
        res.sort();
        res.dedup();
        *descs.entry((st, res.len())).or_default() += 1;
        if st == 0 {
            for r in &res {
                all += 1;
                let d = &plan.resources[*r].dwords;
                if d.len() < 4 || !followed(&d[3]) {
                    never += 1;
                } else {
                    *words.entry(format!("{:?}", d[3])).or_default() += 1;
                }
            }
        }
        if list && st == 0 {
            println!("{h:016x} {name}: {} loads of {} descriptions, {} instructions", l.len(), res.len(), code.len());
        }
    }
    for (n, m) in [("formatted loads a program", &loads), ("descriptions they use", &descs)] {
        for s in 0..3 {
            let v: Vec<String> = m.iter().filter(|x| x.0.0 == s).map(|x| format!("{}: {}", x.0.1, x.1)).collect();
            println!("{n}, {}: {}", ["vertex", "pixel", "compute"][s as usize], v.join(", "));
        }
    }
    println!("vertex programs' descriptions: {all}, {never} of them the processor can't follow");
    let mut w: Vec<_> = words.into_iter().collect();
    w.sort_by_key(|x| std::cmp::Reverse(x.1));
    for (p, n) in w.iter().take(24) {
        println!("  {n} {p}");
    }
}
type Stage2 = u8;
