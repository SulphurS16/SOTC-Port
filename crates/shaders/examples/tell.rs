//! The instructions of programs of a pack by the number the renderer keeps pipelines under, or by their code's hash: tell <pack> <number>...
#[path = "pack.rs"]
mod pack;
fn fnv(h: u64, w: &[u32]) -> u64 {
    w.iter().fold(h, |h, w| (h ^ *w as u64).wrapping_mul(0x100_0000_01b3).rotate_left(23))
}
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let want: Vec<u64> = a[1..].iter().map(|x| u64::from_str_radix(x, 16).unwrap()).collect();
    let mut done = vec![];
    pack::each(&a[0], |name, d| {
        for p in shaders::Program::all(d).into_iter().flatten() {
            let mut h = fnv(fnv(0xcbf2_9ce4_8422_2325, &p.code), &p.registers[2..]);
            for p in p.pixel_inputs.iter().chain(&p.exports) {
                h = fnv(h, &[p.semantic as u32 | (p.index as u32) << 8 | (p.flat as u32) << 16 | (p.custom as u32) << 17 | (p.linear as u32) << 18 | (p.default as u32) << 20]);
            }
            let code = pack::hash(&p.code);
            if want.iter().any(|w| *w == h || *w == code) && !done.contains(&h) {
                done.push(h);
                println!("== {name}: number {h:016x}, code {code:016x}, registers {:x?}\ninputs {:?}\nexports {:?}\n{}", p.registers, p.pixel_inputs, p.exports, gcn::listing(&gcn::decode_program(&p.code).unwrap()));
            }
        }
    });
}
