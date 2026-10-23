//! `spvdis <module.spv>`: SPIR-V assembly of a translated program (the
//! `<stage>_<addr>_<hash>.spv` files a run dumps), to follow how a GCN value
//! is computed in what the GPU executes.

use rspirv::binary::Disassemble;

fn main() {
    let path = std::env::args().nth(1).expect("usage: spvdis <module.spv>");
    let bytes = std::fs::read(&path).expect("read the module");
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let module = rspirv::dr::load_words(&words).expect("parse SPIR-V");
    println!("{}", module.disassemble());
}
