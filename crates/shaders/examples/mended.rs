//! One word of a program's code changed, to look at what it says then: mended <pack> <hash> <offset in bytes, hex> <word, hex>
#[path = "pack.rs"]
mod pack;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let hex = |i: usize| u64::from_str_radix(&a[i], 16).expect("a number");
    for (name, code, mut p) in pack::programs(&a[0], None) {
        if code != hex(1) { continue }
        let at = hex(2) as usize;
        println!("{name}: {:08x} was there", p.code[at / 4]);
        p.code[at / 4] = hex(3) as u32;
        let l = gcn::listing(&gcn::decode_program(&p.code).expect("decodes"));
        l.lines().filter(|l| usize::from_str_radix(l.trim_start().split(':').next().unwrap_or(""), 16).is_ok_and(|o| o + 16 >= at && o <= at + 24)).for_each(|l| println!("{l}"));
        let x = p.translate(&shaders::Options::default(), &shaders::Variant::default()).expect("translates");
        println!("{} words, {:?}", x.spirv.len(), x.warnings);
        if let Some(f) = a.get(4) { std::fs::write(f, x.spirv.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).unwrap(); }
    }
}
