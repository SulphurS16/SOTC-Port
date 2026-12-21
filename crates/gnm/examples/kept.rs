//! Times reading the kept translations (`native-translations.bin`): the file, inflating, taking them apart.
//!   cargo run --release -p gnm --example kept -- <file>
use std::io::Read;
fn main() {
    let path = std::env::args().nth(1).expect("file");
    let mut d = Vec::new();
    let t = std::time::Instant::now();
    std::fs::File::open(&path).unwrap().read_to_end(&mut d).unwrap();
    println!("read {} MiB in {} ms", d.len() >> 20, t.elapsed().as_millis());
    let (mut at, mut n, mut raw) = (24usize, 0, 0usize);
    let (mut inflate, mut parse) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
    while at + 12 <= d.len() {
        let len = u32::from_le_bytes(d[at + 8..at + 12].try_into().unwrap()) as usize;
        let rec = &d[at + 12..at + 12 + len];
        let t = std::time::Instant::now();
        let b = miniz_oxide::inflate::decompress_to_vec_zlib(rec).unwrap();
        inflate += t.elapsed();
        let t = std::time::Instant::now();
        let s = shaders::Shader::from_bytes(&b).expect("a translation");
        parse += t.elapsed();
        raw += b.len();
        assert!(!s.spirv.is_empty());
        n += 1;
        at += 12 + len;
    }
    println!("{n} translations, {} MiB inflated: inflating {} ms ({:.3} ms each), taking apart {} ms", raw >> 20, inflate.as_millis(), inflate.as_secs_f64() * 1e3 / n as f64, parse.as_millis());
}
