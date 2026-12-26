//! PSARC v1.4 tables as the title's archives hold them (pak0..pakN, cachedfiles):
//! a 32-byte big-endian header, one 30-byte entry per file (MD5 of the path, first
//! block, size, offset; entry 0 is the manifest of paths), then each block's stored
//! size (0: a full block). The title's archives store their blocks as they are; the
//! title's own resource compression (`resource`) is inside an entry's bytes.
//!
//! `Toc::rebuild` gives an archive with some entries' contents replaced: the
//! replacements' blocks are appended after the original data, the table grows by
//! their block sizes and every other entry's offset moves by that growth -- the
//! original data stays where it was relative to the table's end, so an archive can be
//! served as [new table][original data][appended data] without copying it.

pub const HEADER: usize = 32;

#[derive(Clone, Debug)]
pub struct Toc {
    pub header: [u8; HEADER],
    pub toc_len: u64,
    pub entry_size: usize,
    pub block_size: usize,
    /// Each entry's bytes as stored (`entry_size` each).
    pub entries: Vec<Vec<u8>>,
    pub zsizes: Vec<u32>,
    width: usize,
    /// Table bytes after the block sizes (none in the title's archives).
    trailing: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub block: u32,
    pub size: u64,
    pub offset: u64,
}

fn be(b: &[u8]) -> u64 {
    b.iter().fold(0u64, |a, &x| a << 8 | x as u64)
}

fn put_be(out: &mut [u8], v: u64) {
    let n = out.len();
    for (i, b) in out.iter_mut().enumerate() {
        *b = (v >> (8 * (n - 1 - i))) as u8;
    }
}

/// An archive with entries replaced (`Toc::rebuild`).
pub struct Rebuilt {
    /// The new header and table.
    pub head: Vec<u8>,
    /// How far the original data moves: the table's growth.
    pub shift: u64,
    /// The replacements' blocks, served after the original data.
    pub tail: Vec<u8>,
}

impl Toc {
    /// Parses the header; `table_len` says how many bytes `parse` needs.
    pub fn table_len(header: &[u8]) -> Result<u64, String> {
        if header.len() < HEADER || &header[0..4] != b"PSAR" {
            return Err("not a PSARC archive".into());
        }
        Ok(be(&header[12..16]))
    }

    /// Parses the header and table (the archive's first `table_len` bytes).
    pub fn parse(d: &[u8]) -> Result<Toc, String> {
        let toc_len = Self::table_len(d)?;
        if (d[4..6] != [0, 1]) || d[6..8] != [0, 4] {
            return Err(format!("PSARC version {}.{} (1.4 expected)", be(&d[4..6]), be(&d[6..8])));
        }
        if (d.len() as u64) < toc_len {
            return Err("table cut short".into());
        }
        let entry_size = be(&d[16..20]) as usize;
        let count = be(&d[20..24]) as usize;
        let block_size = be(&d[24..28]) as usize;
        if entry_size < 30 || block_size == 0 || HEADER + count * entry_size > toc_len as usize {
            return Err(format!("bad table: {count} entries of {entry_size} bytes in {toc_len}"));
        }
        let width = if block_size <= 0x10000 {
            2
        } else if block_size <= 0x100_0000 {
            3
        } else {
            4
        };
        let mut header = [0u8; HEADER];
        header.copy_from_slice(&d[..HEADER]);
        let ents = &d[HEADER..HEADER + count * entry_size];
        let entries = ents.chunks(entry_size).map(|e| e.to_vec()).collect();
        let rest = &d[HEADER + count * entry_size..toc_len as usize];
        let nz = rest.len() / width;
        let zsizes = rest[..nz * width].chunks(width).map(|z| be(z) as u32).collect();
        Ok(Toc { header, toc_len, entry_size, block_size, entries, zsizes, width, trailing: rest[nz * width..].to_vec() })
    }

    pub fn entry(&self, i: usize) -> Entry {
        let e = &self.entries[i];
        Entry { block: be(&e[16..20]) as u32, size: be(&e[20..25]), offset: be(&e[25..30]) }
    }

    /// The MD5 of entry i's path.
    pub fn md5(&self, i: usize) -> [u8; 16] {
        self.entries[i][..16].try_into().unwrap()
    }

    /// Whether every block of entry i is stored as it is: then the entry is one piece of the archive.
    pub fn as_it_is(&self, i: usize) -> bool {
        let e = self.entry(i);
        (0..e.size.div_ceil(self.block_size as u64)).all(|k| {
            let long = (e.size - k * self.block_size as u64).min(self.block_size as u64);
            self.zsizes.get(e.block as usize + k as usize).is_some_and(|&z| z as u64 == long || (z == 0 && long == self.block_size as u64))
        })
    }

    /// How long the archive is by its own table: where the last of its blocks ends. None: the table doesn't hold together.
    pub fn length(&self) -> Option<u64> {
        let mut end = self.toc_len;
        for i in 0..self.entries.len() {
            let e = self.entry(i);
            let (mut left, mut to) = (e.size, e.offset);
            for k in 0..e.size.div_ceil(self.block_size as u64) {
                let open = left.min(self.block_size as u64);
                to += match *self.zsizes.get(e.block as usize + k as usize)? {
                    0 => open,
                    z => z as u64,
                };
                left -= open;
            }
            end = end.max(to);
        }
        Some(end)
    }

    /// The entry stored under this MD5 (of its path), if any.
    pub fn find(&self, md5: &[u8; 16]) -> Option<usize> {
        self.entries.iter().position(|e| e[..16] == md5[..])
    }

    /// Entry i's contents; `read(offset, len)` reads the archive.
    pub fn read_entry(&self, i: usize, read: &mut dyn FnMut(u64, usize) -> std::io::Result<Vec<u8>>) -> Result<Vec<u8>, String> {
        let e = self.entry(i);
        let size = e.size as usize;
        let mut out = Vec::with_capacity(size);
        let (mut off, mut blk) = (e.offset, e.block as usize);
        while out.len() < size {
            let expect = (size - out.len()).min(self.block_size);
            let z = *self.zsizes.get(blk).ok_or_else(|| format!("entry {i}: block {blk} past the table"))? as usize;
            let z = if z == 0 { self.block_size } else { z };
            let data = read(off, z).map_err(|err| format!("entry {i}: {err}"))?;
            if data.len() != z {
                return Err(format!("entry {i}: block {blk} cut short"));
            }
            if z == expect || z == self.block_size {
                out.extend_from_slice(&data[..expect]);
            } else {
                let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&data).map_err(|err| format!("entry {i}: block {blk}: {err:?}"))?;
                if raw.len() != expect {
                    return Err(format!("entry {i}: block {blk} inflates to {} bytes, {expect} expected", raw.len()));
                }
                out.extend_from_slice(&raw);
            }
            off += z as u64;
            blk += 1;
        }
        Ok(out)
    }

    /// Reads entry i and unpacks its packed blocks, keeping nothing: Err: one can't be read, or isn't what its own sum says.
    pub fn checks(&self, i: usize, read: &mut dyn FnMut(u64, usize) -> std::io::Result<Vec<u8>>) -> Result<(), String> {
        let e = self.entry(i);
        let (mut at, block) = (e.offset, self.block_size as u64);
        for k in 0..e.size.div_ceil(block) {
            let open = (e.size - k * block).min(block) as usize;
            let z = *self.zsizes.get(e.block as usize + k as usize).ok_or("past the table")? as usize;
            let z = if z == 0 { self.block_size } else { z };
            let d = read(at, z).map_err(|e| e.to_string())?;
            if z != open && z != self.block_size {
                let n = miniz_oxide::inflate::decompress_to_vec_zlib(&d).map_err(|e| format!("block {k}: {e:?}"))?.len();
                if n != open {
                    return Err(format!("block {k} unpacks to {n} bytes, not {open}"));
                }
            }
            at += z as u64;
        }
        Ok(())
    }

    /// The archive with entries replaced (index, new contents), for an archive of
    /// `file_len` bytes. The new blocks are stored as they are: a full block as 0,
    /// the last one by its length (how the title's archives store theirs).
    pub fn rebuild(&self, file_len: u64, replace: &[(usize, Vec<u8>)]) -> Rebuilt {
        let mut zsizes = self.zsizes.clone();
        let mut entries = self.entries.clone();
        let mut tail = Vec::new();
        let mut placed = Vec::new();
        for (i, data) in replace {
            let first = zsizes.len() as u64;
            for c in data.chunks(self.block_size) {
                zsizes.push(if c.len() == self.block_size { 0 } else { c.len() as u32 });
            }
            put_be(&mut entries[*i][16..20], first);
            put_be(&mut entries[*i][20..25], data.len() as u64);
            placed.push((*i, tail.len() as u64));
            tail.extend_from_slice(data);
        }
        let table = HEADER + entries.len() * self.entry_size + zsizes.len() * self.width + self.trailing.len();
        let shift = table as u64 - self.toc_len;
        for (i, e) in entries.iter_mut().enumerate() {
            match placed.iter().find(|p| p.0 == i) {
                Some(&(_, at)) => put_be(&mut e[25..30], file_len + shift + at),
                None => {
                    let off = be(&e[25..30]);
                    put_be(&mut e[25..30], off + shift);
                }
            }
        }
        let mut head = Vec::with_capacity(table);
        head.extend_from_slice(&self.header);
        put_be(&mut head[12..16], table as u64);
        for e in &entries {
            head.extend_from_slice(e);
        }
        for z in &zsizes {
            let mut b = [0u8; 4];
            put_be(&mut b[..self.width], *z as u64);
            head.extend_from_slice(&b[..self.width]);
        }
        head.extend_from_slice(&self.trailing);
        Rebuilt { head, shift, tail }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::md5::md5;

    /// A small archive: the manifest and the given files, stored as the title's are.
    fn archive(files: &[(&str, Vec<u8>)], block_size: usize) -> Vec<u8> {
        let manifest = files.iter().map(|f| f.0).collect::<Vec<_>>().join("\n").into_bytes();
        let mut all: Vec<(Vec<u8>, [u8; 16])> = vec![(manifest, [0; 16])];
        all.extend(files.iter().map(|(n, d)| (d.clone(), md5(n.as_bytes()))));
        let mut zsizes = Vec::new();
        let mut blocks = Vec::new();
        let mut layout = Vec::new();
        for (d, _) in &all {
            layout.push((zsizes.len() as u64, blocks.len() as u64));
            for c in d.chunks(block_size) {
                zsizes.push(if c.len() == block_size { 0u64 } else { c.len() as u64 });
            }
            blocks.extend_from_slice(d);
        }
        let table = HEADER + all.len() * 30 + zsizes.len() * 2;
        let mut out = vec![0u8; table];
        out[0..4].copy_from_slice(b"PSAR");
        put_be(&mut out[4..6], 1);
        put_be(&mut out[6..8], 4);
        out[8..12].copy_from_slice(b"zlib");
        put_be(&mut out[12..16], table as u64);
        put_be(&mut out[16..20], 30);
        put_be(&mut out[20..24], all.len() as u64);
        put_be(&mut out[24..28], block_size as u64);
        for (i, ((d, h), (b, o))) in all.iter().zip(&layout).enumerate() {
            let e = &mut out[HEADER + i * 30..HEADER + i * 30 + 30];
            e[..16].copy_from_slice(h);
            put_be(&mut e[16..20], *b);
            put_be(&mut e[20..25], d.len() as u64);
            put_be(&mut e[25..30], table as u64 + o);
        }
        for (i, z) in zsizes.iter().enumerate() {
            put_be(&mut out[HEADER + all.len() * 30 + i * 2..][..2], *z);
        }
        out.extend_from_slice(&blocks);
        out
    }

    fn read_all(toc: &Toc, file: &[u8], i: usize) -> Vec<u8> {
        toc.read_entry(i, &mut |o, n| Ok(file[o as usize..o as usize + n].to_vec())).unwrap()
    }

    #[test]
    fn replace_entries() {
        let a: Vec<u8> = (0..300u32).map(|x| x as u8).collect();
        let b = b"short".to_vec();
        let c: Vec<u8> = (0..64u32).map(|x| (x * 7) as u8).collect();
        let file = archive(&[("a/one.bin", a.clone()), ("b/two.txt", b.clone()), ("c/three", c.clone())], 64);
        let toc = Toc::parse(&file[..Toc::table_len(&file).unwrap() as usize]).unwrap();
        let ib = toc.find(&md5(b"b/two.txt")).unwrap();
        assert_eq!(read_all(&toc, &file, ib), b);
        let new_b: Vec<u8> = (0..150u32).map(|x| (x ^ 0x5a) as u8).collect();
        let r = toc.rebuild(file.len() as u64, &[(ib, new_b.clone())]);
        // The served archive: [new table][original data][appended blocks].
        let mut served = r.head.clone();
        served.extend_from_slice(&file[toc.toc_len as usize..]);
        served.extend_from_slice(&r.tail);
        assert_eq!(r.shift, 3 * 2);
        let toc2 = Toc::parse(&served[..Toc::table_len(&served).unwrap() as usize]).unwrap();
        assert_eq!(read_all(&toc2, &served, toc2.find(&md5(b"b/two.txt")).unwrap()), new_b);
        assert_eq!(read_all(&toc2, &served, toc2.find(&md5(b"a/one.bin")).unwrap()), a);
        assert_eq!(read_all(&toc2, &served, toc2.find(&md5(b"c/three")).unwrap()), c);
        assert_eq!(read_all(&toc2, &served, 0), b"a/one.bin\nb/two.txt\nc/three");
    }
}
