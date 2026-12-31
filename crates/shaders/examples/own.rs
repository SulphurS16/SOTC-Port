//! The bytes behind a program's code as numbers (its tables): own <pack> HASH
#[path = "pack.rs"]
mod pack;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let h = u64::from_str_radix(&a[1], 16).unwrap();
    let mut done = false;
    pack::each(&a[0], |name, d| {
        if done || !name.ends_with("_shipping.csdr") { return; }
        for p in shaders::Program::all(d).into_iter().flatten() {
            if pack::hash(&p.code) != h || done { continue; }
            done = true;
            println!("{name}: {} words of code, {} in the image", p.code.len(), p.image.len());
            for (i, w) in p.image.iter().enumerate().skip(p.code.len()) { println!("  {:#06x}: {w:08x} {}", i * 4, f32::from_bits(*w)); }
        }
    });
}
