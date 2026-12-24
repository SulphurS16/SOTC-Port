//! PNG files: read (8 bits a channel, not interlaced, as the game's and this port's own are) and written.

use crate::Canvas;

fn crc(parts: [&[u8]; 2]) -> u32 {
    let mut c = !0u32;
    for b in parts.into_iter().flatten() {
        c ^= *b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

/// The picture as a file.
pub fn encode(c: &Canvas) -> Vec<u8> {
    let mut raw = Vec::with_capacity((c.w * 3 + 1) * c.h);
    for row in c.px.chunks_exact(c.w.max(1)) {
        raw.push(0);
        raw.extend(row.iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8]));
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |name: &[u8; 4], data: &[u8]| {
        out.extend((data.len() as u32).to_be_bytes());
        out.extend(name);
        out.extend(data);
        out.extend(crc([name, data]).to_be_bytes());
    };
    let mut head = Vec::new();
    head.extend((c.w as u32).to_be_bytes());
    head.extend((c.h as u32).to_be_bytes());
    head.extend([8, 2, 0, 0, 0]);
    chunk(b"IHDR", &head);
    chunk(b"IDAT", &miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6));
    chunk(b"IEND", &[]);
    out
}

/// A file as a picture; what is not solid lies on black. None: not one of the kinds above, or broken.
pub fn decode(d: &[u8]) -> Option<Canvas> {
    let word = |o: usize| Some(u32::from_be_bytes(d.get(o..o + 4)?.try_into().ok()?) as usize);
    if d.get(..8)? != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let (w, h) = (word(16)?, word(20)?);
    let (bits, kind, laced) = (*d.get(24)?, *d.get(25)?, *d.get(28)?);
    let channels = match kind { 0 => 1, 2 => 3, 3 => 1, 4 => 2, 6 => 4, _ => return None };
    if bits != 8 || laced != 0 || w == 0 || h == 0 || w > 16384 || h > 16384 {
        return None;
    }
    let (mut o, mut packed, mut colours) = (8, Vec::new(), Vec::new());
    while let Some(n) = word(o) {
        let data = d.get(o + 8..o + 8 + n)?;
        match d.get(o + 4..o + 8)? {
            b"IDAT" => packed.extend_from_slice(data),
            b"PLTE" => colours = data.to_vec(),
            b"IEND" => break,
            _ => {}
        }
        o += n + 12;
    }
    let line = w * channels;
    let mut raw = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&packed, (line + 1) * h).ok()?;
    if raw.len() < (line + 1) * h {
        return None;
    }
    let mut c = Canvas::new(w, h);
    let mut above = vec![0u8; line];
    for y in 0..h {
        let r = &mut raw[y * (line + 1)..][..line + 1];
        let how = r[0];
        let r = &mut r[1..];
        for i in 0..line {
            let left = if i >= channels { r[i - channels] } else { 0 } as i32;
            let up = above[i] as i32;
            let both = if i >= channels { above[i - channels] } else { 0 } as i32;
            let guess = match how {
                0 => 0,
                1 => left,
                2 => up,
                3 => (left + up) / 2,
                4 => {
                    let p = left + up - both;
                    let (a, b, c) = ((p - left).abs(), (p - up).abs(), (p - both).abs());
                    if a <= b && a <= c { left } else if b <= c { up } else { both }
                }
                _ => return None,
            };
            r[i] = r[i].wrapping_add(guess as u8);
        }
        above.copy_from_slice(r);
        for x in 0..w {
            let p = &r[x * channels..][..channels];
            let (rgb, a) = match kind {
                0 => ([p[0]; 3], 255),
                2 => ([p[0], p[1], p[2]], 255),
                3 => (colours.get(p[0] as usize * 3..)?.get(..3)?.try_into().ok()?, 255),
                4 => ([p[0]; 3], p[1]),
                _ => ([p[0], p[1], p[2]], p[3]),
            };
            let of = |v: u8| v as u32 * a as u32 / 255;
            c.px[y * w + x] = 0xFF00_0000 | of(rgb[0]) << 16 | of(rgb[1]) << 8 | of(rgb[2]);
        }
    }
    Some(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_comes_back_as_it_was() {
        let mut c = Canvas::new(5, 3);
        c.px.iter_mut().enumerate().for_each(|(i, p)| *p = 0xFF00_0000 | (i as u32 * 0x0F_1D_07) & 0xFF_FFFF);
        assert_eq!(decode(&encode(&c)), Some(c));
        assert_eq!(decode(b"no picture"), None);
    }
}
