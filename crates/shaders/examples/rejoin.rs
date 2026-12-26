//! Which programs of a pack are translated otherwise for a card without `VK_KHR_shader_maximal_reconvergence`: rejoin <pack>
//! Each with whether it is a wave, its control flow both ways and what the translator says of it.
use shaders::{Options, Variant};
#[path = "pack.rs"]
mod pack;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (with, without) = (Options::default(), Options { max_reconverge: false, ..Options::default() });
    let mut n = 0;
    for (name, h, p) in pack::programs(&a[0], None) {
        let (Ok(x), Ok(y)) = (p.translate(&with, &Variant::default()), p.translate(&without, &Variant::default())) else { continue };
        // (All that name the capability differ in it: what counts is another control flow.)
        if x.structured != y.structured || x.wave != y.wave || x.warnings != y.warnings {
            n += 1;
            println!("{h:016x} {:?} wave {} -> {}, structured {} -> {}, {} -> {} words {name} {:?}", p.stage, x.wave, y.wave, x.structured, y.structured, x.spirv.len(), y.spirv.len(), y.warnings);
        }
    }
    println!("{n} programs");
}
