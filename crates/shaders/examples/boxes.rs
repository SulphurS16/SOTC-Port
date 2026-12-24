//! How the decals' pixel programs find their point and their box: boxes <pack>
use shaders::Stage;
use std::collections::BTreeMap;
#[path = "pack.rs"]
mod pack;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut by: BTreeMap<String, usize> = BTreeMap::new();
    let mut n = 0;
    for (name, h, p) in pack::programs(&a[0], None) {
        if !name.contains("projecteddecal/") || !name.contains("/decal_") || p.stage != Stage::Pixel {
            continue;
        }
        n += 1;
        let Ok(code) = gcn::decode_program(&p.code) else { continue };
        let plan = gcn::analysis::analyze_ex(&code, p.user_registers(), 0x6C00_0000_0000, true);
        let mut l: Vec<String> = plan.loads.iter().map(|l| format!("{:?}+{:#x} x{}", l.ptr, l.offset, l.dwords)).filter(|s| s.contains("User(0), 8)") || s.contains("User(0)+")).collect();
        for i in &code {
            if let (gcn::Enc::Smrd, 8..=12) = (i.enc, i.op) {
                if let Some(r) = plan.inst_res.get(&i.pc) {
                    l.push(format!("buffer {:?} +{:#x} x{}", plan.resources[r.0].dwords[0], i.smrd_const_offset().unwrap_or(0xFFFF), 1 << (i.op - 8)));
                }
            }
            if i.enc == gcn::Enc::Mimg && i.op == 1 {
                if let Some(r) = plan.inst_res.get(&i.pc) {
                    l.push(format!("image_load_mip {:?}", plan.resources[r.0].dwords[0]));
                }
            }
        }
        l.sort();
        l.dedup();
        for x in l {
            *by.entry(x).or_default() += 1;
        }
        let _ = h;
    }
    println!("{n} decals' pixel programs");
    for (k, v) in by {
        println!("{v:5} {k}");
    }
}
