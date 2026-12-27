//! Programs whose lanes or groups add to one place in turns: a compare-and-swap in a loop (how the console adds floats): contended <pack>
//! (`VirtualGeometryAmbientSound` had thousands of groups fight over one number to add nothing to it, 14 to 26 ms of an RTX 4090 at once, 2026-12-27.)
#[path = "pack.rs"]
mod pack;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut n = 0;
    for (name, code, p) in pack::programs(&a[0], None) {
        let Ok(l) = gcn::decode_program(&p.code) else { continue };
        let text = gcn::listing(&l);
        let swaps: Vec<&str> = text.lines().filter(|l| l.contains("cmpswap") || l.contains("cmpst")).collect();
        if swaps.is_empty() { continue }
        n += 1;
        println!("{code:016x} {} swaps, {} words, {name}\n      {}", swaps.len(), p.code.len(), swaps[0].trim());
    }
    println!("{n} programs");
}
