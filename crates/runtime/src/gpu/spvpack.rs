//! Compact in-memory SPIR-V (`shaders::Spirv`, `tune spirv_pack`). Each word
//! is stored as a zigzag LEB128 varint of its difference to the word in the
//! same operand slot (1..7; later operands share slot 7) of the instruction
//! before -- result and operand IDs grow along a module, so those
//! differences are small -- the 5-word header and the opcode words as plain
//! varints; the bytes are then deflated (`miniz_oxide`, level 1). On a run's
//! dumped modules: 5.4x smaller than the words (varints alone 2.4x, deflate
//! alone 3.3x).

fn varint(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push((v as u8 & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// The words of a module, packed (`unpack` with their count restores them).
pub fn pack(words: &[u32]) -> Vec<u8> {
    let mut v = Vec::with_capacity(words.len() * 2);
    let hdr = words.len().min(5);
    for &w in &words[..hdr] {
        varint(&mut v, w);
    }
    let mut prev = [0u32; 8];
    let mut i = hdr;
    while i < words.len() {
        let op = words[i];
        varint(&mut v, op);
        // (A word count of 0, or past the end: the opcode word alone, the
        // rest as further instructions -- as `unpack` reads it.)
        let n = ((op >> 16) as usize).clamp(1, words.len() - i);
        for k in 1..n {
            let w = words[i + k];
            let s = k.min(7);
            let d = w.wrapping_sub(prev[s]) as i32;
            varint(&mut v, ((d << 1) ^ (d >> 31)) as u32);
            prev[s] = w;
        }
        i += n;
    }
    miniz_oxide::deflate::compress_to_vec(&v, 1)
}

/// `words` words packed by `pack`.
pub fn unpack(bytes: &[u8], words: usize) -> Vec<u32> {
    let v = miniz_oxide::inflate::decompress_to_vec(bytes).unwrap_or_default();
    let mut pos = 0usize;
    let mut next = || -> u32 {
        let (mut x, mut shift) = (0u32, 0u32);
        while let Some(&b) = v.get(pos) {
            pos += 1;
            x |= ((b & 0x7F) as u32) << shift;
            if b & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        x
    };
    let mut out = Vec::with_capacity(words);
    for _ in 0..words.min(5) {
        out.push(next());
    }
    let mut prev = [0u32; 8];
    while out.len() < words {
        let op = next();
        let n = ((op >> 16) as usize).clamp(1, words - out.len());
        out.push(op);
        for k in 1..n {
            let z = next();
            let d = ((z >> 1) as i32) ^ -((z & 1) as i32);
            let s = k.min(7);
            let w = prev[s].wrapping_add(d as u32);
            out.push(w);
            prev[s] = w;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round(words: &[u32]) {
        assert_eq!(unpack(&pack(words), words.len()), words);
    }

    /// SOTC_SPV_DIR=<run>\shaders: every dumped module packed and unpacked,
    /// compared, the time of each step (`cargo test --release -p sotc --bin
    /// sotc spvpack -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn dumped_modules() {
        let Ok(dir) = std::env::var("SOTC_SPV_DIR") else { return };
        let (mut n, mut raw, mut packed) = (0usize, 0u64, 0u64);
        let (mut tp, mut tu) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().extension().is_none_or(|x| x != "spv") {
                continue;
            }
            let b = std::fs::read(e.path()).unwrap();
            let words: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let t0 = std::time::Instant::now();
            let p = pack(&words);
            let t1 = std::time::Instant::now();
            let u = unpack(&p, words.len());
            tu += t1.elapsed();
            tp += t1 - t0;
            assert_eq!(u, words, "{}", e.path().display());
            n += 1;
            raw += b.len() as u64;
            packed += p.len() as u64;
        }
        println!("{n} modules, {:.1} MiB -> {:.1} MiB ({:.2}x); pack {:.0} us, unpack {:.0} us a module", raw as f64 / 1048576.0, packed as f64 / 1048576.0, raw as f64 / packed.max(1) as f64, tp.as_micros() as f64 / n.max(1) as f64, tu.as_micros() as f64 / n.max(1) as f64);
        // (The inflate step alone, over the same modules.)
        let mut ti = std::time::Duration::ZERO;
        for e in std::fs::read_dir(std::env::var("SOTC_SPV_DIR").unwrap()).unwrap().flatten() {
            if e.path().extension().is_none_or(|x| x != "spv") {
                continue;
            }
            let b = std::fs::read(e.path()).unwrap();
            let words: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let p = pack(&words);
            let t = std::time::Instant::now();
            let v = miniz_oxide::inflate::decompress_to_vec(&p).unwrap();
            ti += t.elapsed();
            std::hint::black_box(v);
        }
        println!("inflate alone {:.0} us a module", ti.as_micros() as f64 / n.max(1) as f64);
    }

    #[test]
    fn modules_round_trip() {
        round(&[]);
        round(&[0x0723_0203]);
        round(&[0x0723_0203, 0x0001_0600, 0x0008_0001, 100, 0]);
        // A header, instructions of several lengths, IDs growing, large and
        // negative-looking literals, a word count of 0 and one running past
        // the end.
        let mut m = vec![0x0723_0203, 0x0001_0600, 0x0008_0001, 0x1000, 0];
        for id in 1..300u32 {
            m.extend_from_slice(&[(4 << 16) | 0x80, id, id + 1, id.wrapping_mul(0x9E37_79B9)]);
            m.extend_from_slice(&[(2 << 16) | 0x3B, 0xFFFF_FFF0 ^ id]);
        }
        m.push(0x0000_0011);
        m.extend_from_slice(&[(9 << 16) | 0x41, 7, 8]);
        round(&m);
    }
}
