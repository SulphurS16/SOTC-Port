//! How long finding every kept translation in the file takes with buffers of different sizes: `index FILE`.
use std::io::Read;
fn main() {
    let path = std::env::args().nth(1).expect("the file");
    for cap in [64 << 10, 4 << 10, 512, 64 << 10, 4 << 10, 512] {
        let t = std::time::Instant::now();
        let mut f = std::fs::File::open(&path).unwrap();
        let size = f.metadata().unwrap().len();
        let mut h = [0u8; 24];
        f.read_exact(&mut h).unwrap();
        let mut r = std::io::BufReader::with_capacity(cap, &mut f);
        let (mut pos, mut rec, mut n) = (24u64, [0u8; 12], 0);
        while pos + 12 <= size && r.read_exact(&mut rec).is_ok() {
            let l = u32::from_le_bytes(rec[8..].try_into().unwrap());
            if r.seek_relative(l as i64).is_err() {
                break;
            }
            n += 1;
            pos += 12 + l as u64;
        }
        println!("buffer {cap}: {n} found in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    }
}
