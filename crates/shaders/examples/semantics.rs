//! How many programs hand on or take each semantic (parameter number): semantics <pack>
use shaders::{Program, Stage};
#[path = "pack.rs"]
mod pack;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mut out, mut inp) = ([0u32; 64], [0u32; 64]);
    let mut seen = std::collections::HashSet::new();
    pack::each(&a[0], |name, d| {
        if !name.ends_with("_shipping.csdr") {
            return;
        }
        for p in Program::all(d).into_iter().flatten() {
            if !seen.insert(pack::hash(&p.code)) {
                continue;
            }
            match p.stage {
                Stage::Vertex => p.exports.iter().for_each(|x| out[(x.semantic as usize).min(63)] += 1),
                Stage::Pixel => p.pixel_inputs.iter().for_each(|x| inp[(x.semantic as usize).min(63)] += 1),
                _ => {}
            }
        }
    });
    for i in 0..64 {
        if out[i] + inp[i] > 0 {
            println!("semantic {i}: handed on by {} vertex programs, taken by {} pixel programs", out[i], inp[i]);
        }
    }
}
