//! Compute programs of one wave whose lanes work together through their masks: which registers a compare fills and a scalar instruction then reads as
//! a number (`s_ff1`, `s_bcnt`, `s_cmp`, ...), and how each is translated now.
//!   walks <pack>
use shaders::{Options, Program, Stage, Variant};
#[path = "pack.rs"]
mod pack;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut seen = std::collections::HashSet::new();
    pack::each(&a[0], |name, d| {
        if !name.ends_with("_shipping.csdr") {
            return;
        }
        for p in Program::all(d).into_iter().flatten() {
            if p.stage != Stage::Compute || !seen.insert(pack::hash(&p.code)) {
                continue;
            }
            let Ok(code) = gcn::decode_program(&p.code) else { continue };
            let text = gcn::listing(&code);
            let find = |w: &str| text.matches(w).count();
            let l: Vec<String> = ["s_ff1", "s_ff0", "s_flbit", "s_bcnt", "s_bitset", "v_mbcnt", "s_quadmask", "s_wqm", "v_readlane", "v_readfirstlane", "v_writelane", "ds_swizzle", "ds_append", "ds_consume", "s_barrier"]
                .iter()
                .filter_map(|w| Some(format!("{w} {}", Some(find(w)).filter(|n| *n > 0)?)))
                .collect();
            if ["s_ff", "s_flbit", "s_bcnt", "s_bitset", "v_mbcnt", "v_readlane", "ds_swizzle", "s_quadmask"].iter().all(|w| find(w) == 0) {
                continue;
            }
            let wave = match p.translate(&Options::default(), &Variant::default()) {
                Ok(x) => format!("wave {} warnings {:?}", x.wave, x.warnings),
                Err(e) => e,
            };
            println!("{:016x} {:?} {} | {} | {wave}", pack::hash(&p.code), p.registers.get(4..7).unwrap_or(&[]), name.rsplit("_ps4/").next().unwrap_or(name).trim_end_matches("_shipping.csdr"), l.join(", "));
        }
    });
}
