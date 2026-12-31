//! Programs carry tables of constants behind their code and find them by their own address (`s_getpc_b64`). Which ones there are, and whether the translation finds each table: one it doesn't is read
//! at an address where nothing is, as zeros.    tables <pack> [--all]
use gcn::analysis::{Prov, Ptr};
use shaders::{Options, Program, Variant};
use std::collections::{BTreeMap, HashSet};
#[path = "pack.rs"]
mod pack;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let most = if a.iter().any(|x| x == "--all") { usize::MAX } else { 5 };
    let (mut seen, mut all, mut n) = (HashSet::new(), 0, 0);
    let mut by: BTreeMap<String, Vec<String>> = BTreeMap::new();
    pack::each(&a[0], |name, d| {
        if !name.ends_with("_shipping.csdr") {
            return;
        }
        for p in Program::all(d).into_iter().flatten() {
            let h = pack::hash(&p.code);
            if !seen.insert(h) {
                continue;
            }
            all += 1;
            let Ok(code) = gcn::decode_program(&p.code) else { continue };
            let asks = code.iter().filter(|i| i.enc == gcn::Enc::Sop1 && i.op == 31).count();
            if asks == 0 {
                continue;
            }
            n += 1;
            let plan = gcn::analysis::analyze_ex(&code, p.user_registers(), 0x6C00_0000_0000, true);
            let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
            for i in &code {
                let Some(&(r, _)) = plan.inst_res.get(&i.pc) else { continue };
                let w = &plan.resources[r].dwords;
                let how = match (w.first(), w.get(1)) {
                    (Some(Prov::Const(_)), Some(Prov::Const(0x6C00))) => "plain numbers",
                    (Some(Prov::PtrLo(Ptr::Abs(_), _)), Some(Prov::PtrHi(Ptr::Abs(_), _))) => "as pointers",
                    (Some(Prov::PtrLo(Ptr::Abs(_), _)), _) | (_, Some(Prov::PtrHi(Ptr::Abs(_), _))) => "half pointers",
                    _ => continue,
                };
                *kinds.entry(how).or_default() += 1;
            }
            let ok = match p.translate(&Options::default(), &Variant::default()) { Ok(x) => format!("{} words", if x.spirv.len() > 1 { "translated" } else { "none" }), Err(e) => e };
            by.entry(format!("{:?}, asked {asks} times, reads {kinds:?}, {ok}", p.stage)).or_default().push(format!("{h:016x} {}", name.rsplit('/').next().unwrap_or(name)));
        }
    });
    println!("{all} programs, {n} ask for their own address");
    for (k, v) in by {
        println!("{:5} {k}: {}", v.len(), v.iter().take(most).cloned().collect::<Vec<_>>().join(", "));
    }
}
