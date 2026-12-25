//! Compute programs whose lanes hand things through group memory where our translation has no barrier (`lds_hazards_nested`), or that are right only on a card that runs 64 lanes together:
//!   hazards <pack>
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
            if let Ok(x) = p.translate(&Options::default(), &Variant::default())
                && (x.wave64 || x.warnings.iter().any(|w| w.contains("without a barrier")))
            {
                println!("{:016x} {:?} {} | wave {} wave64 {} structured {} | {:?}", pack::hash(&p.code), p.registers.get(4..7).unwrap_or(&[]), name.rsplit("_ps4/").next().unwrap_or(name).trim_end_matches("_shipping.csdr"), x.wave, x.wave64, x.structured, x.warnings);
            }
        }
    });
}
