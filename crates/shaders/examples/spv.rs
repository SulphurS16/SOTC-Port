//! Writes the translation of one program of a pack (tools/unpack: `pack`) as SPIR-V, to check it with the SPIR-V tools:
//!   spv <pack> <hash> <out.spv>    (the translator's default options, the native renderer's on a card with barycentrics)
use shaders::{Options, Program, Variant};
#[path = "pack.rs"]
mod pack;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let want = u64::from_str_radix(&a[1], 16).expect("a hash");
    let mut done = false;
    pack::each(&a[0], |name, d| {
        if done || !name.ends_with("_shipping.csdr") {
            return;
        }
        for p in Program::all(d).into_iter().flatten() {
            if pack::hash(&p.code) != want && pack::head(&p.code) != want {
                continue;
            }
            match p.translate(&Options::default(), &Variant::default()) {
                Ok(x) => {
                    let bytes: Vec<u8> = x.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                    std::fs::write(&a[2], bytes).expect("written");
                    println!("{name}: {} words, warnings {:?}", x.spirv.len(), x.warnings);
                }
                Err(e) => println!("{name}: {e}"),
            }
            done = true;
            return;
        }
    });
    if !done {
        println!("no program {want:016x}");
    }
}
