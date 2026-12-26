//! Each program of a pack: its number as `gnm::programs` has it, its code's, its stage, the register of its table of resources (- where it has none below 15), its name: named <pack> [formats].
#[path = "pack.rs"]
mod pack;
/// (As `gnm::programs` names a program.)
fn fnv(h: u64, w: &[u32]) -> u64 {
    w.iter().fold(h, |h, w| (h ^ *w as u64).wrapping_mul(0x100_0000_01b3).rotate_left(23))
}
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    for (name, _, p) in pack::programs(&a[0], None) {
        let mut h = fnv(0xcbf2_9ce4_8422_2325, &p.code);
        h = fnv(h, &p.registers[2..]);
        for i in p.pixel_inputs.iter().chain(&p.exports) {
            h = fnv(h, &[i.semantic as u32 | (i.index as u32) << 8 | (i.flat as u32) << 16 | (i.custom as u32) << 17 | (i.linear as u32) << 18 | (i.default as u32) << 20]);
        }
        let t = p.usage.iter().find(|u| u.kind == shaders::program::usage::TABLE_OF_RESOURCES && u.register < 15).map_or("-".into(), |u| u.register.to_string());
        if a.len() > 1 {
            // (`formats`: where a vertex program's buffers have their descriptions.)
            if p.stage == shaders::Stage::Vertex && let Ok(x) = p.translate(&shaders::Options { subgroup_size: 32, formats_called_from: shaders::FORMATS_CALLED_FROM, ..Default::default() }, &shaders::Variant::default()) {
                println!("{h:016x} {} {name}", x.formats.places().map_or("?".into(), |l| l.iter().map(|q| format!("{},{},{}", q.0, q.1, q.2)).collect::<Vec<_>>().join(" ")));
            }
            continue;
        }
        println!("{h:016x} {:016x} {:?} {t} {name}", shaders::program::hash(&p.code), p.stage);
    }
}
