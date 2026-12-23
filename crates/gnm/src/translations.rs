//! Translations kept between runs (`native-translations.bin` beside the pipeline cache). With the driver's pipelines kept too, a
//! place seen before is drawn without translating or compiling anything: before, its first frames waited for the translations.
//! A record is the key (program, variant, options), its length and the translation from `Shader::to_bytes`, deflated. New ones
//! are added at the end when the game stops; a file of another translator version or other options is begun again.

use parking_lot::Mutex;
use shaders::keep::{Fnv, VERSION};
use shaders::{Options, Program, Shader, Variant};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const MAGIC: &[u8; 8] = b"SOTCTR01";
const HEAD: u64 = 24;

pub struct Translations {
    path: PathBuf,
    head: [u8; HEAD as usize],
    file: Option<std::fs::File>,
    /// Where each kept translation lies in the file: its record's bytes after the key and the length.
    at: HashMap<u64, (u64, u32)>,
    /// The file holds another version's: it is begun again when new ones are written.
    stale: bool,
    new: Mutex<HashMap<u64, Vec<u8>>>,
    options: u64,
    /// Found, translated, and the microseconds spent reading.
    pub counts: [AtomicU64; 3],
}

/// The translator's version: with another one the driver compiles every program again.
pub fn version() -> u64 {
    VERSION as u64
}

/// Whether the file holds this translator's translations (whatever the options): with another's, every program's words are other
/// ones, and what the pipeline caches hold of the old ones is no use.
pub fn current(path: &std::path::Path) -> bool {
    let mut h = [0u8; 16];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut h)).is_ok() && &h[..8] == MAGIC && h[8..16] == VERSION.to_le_bytes()
}

impl Translations {
    pub fn open(path: PathBuf, o: &Options) -> Translations {
        let mut head = [0u8; HEAD as usize];
        head[..8].copy_from_slice(MAGIC);
        head[8..16].copy_from_slice(&VERSION.to_le_bytes());
        head[16..24].copy_from_slice(&o.fingerprint().to_le_bytes());
        let mut t = Translations { path, head, file: None, at: HashMap::new(), stale: true, new: Mutex::default(), options: o.fingerprint(), counts: Default::default() };
        let Ok(mut f) = std::fs::File::open(&t.path) else { return t };
        let mut h = [0u8; HEAD as usize];
        if f.read_exact(&mut h).is_err() || h != head {
            return t;
        }
        // The index: keys and lengths, read in large pieces.
        let size = f.metadata().map_or(0, |m| m.len());
        let mut r = std::io::BufReader::with_capacity(1 << 16, &mut f);
        let mut pos = HEAD;
        let mut rec = [0u8; 12];
        while pos + 12 <= size && r.read_exact(&mut rec).is_ok() {
            let key = u64::from_le_bytes(rec[..8].try_into().unwrap());
            let n = u32::from_le_bytes(rec[8..].try_into().unwrap());
            if pos + 12 + n as u64 > size || r.seek_relative(n as i64).is_err() {
                break;
            }
            t.at.insert(key, (pos + 12, n));
            pos += 12 + n as u64;
        }
        drop(r);
        t.stale = false;
        t.file = Some(f);
        t
    }

    pub fn len(&self) -> usize {
        self.at.len()
    }

    /// The key of a translation; None for one that isn't kept.
    pub fn key(&self, p: &Program, v: &Variant) -> Option<u64> {
        let mut h = Fnv(p.fingerprint());
        h.bytes(&v.fingerprint()?.to_le_bytes());
        h.bytes(&self.options.to_le_bytes());
        Some(h.0)
    }

    /// A kept translation, this run's own among them (a program's words are asked for again when a part of a pipeline is made late).
    pub fn get(&self, key: u64) -> Option<Shader> {
        let t = std::time::Instant::now();
        let d = match self.at.get(&key) {
            Some(&(at, n)) => {
                let mut d = vec![0u8; n as usize];
                read_at(self.file.as_ref()?, &mut d, at).ok()?;
                d
            }
            None => self.new.lock().get(&key)?.clone(),
        };
        let s = miniz_oxide::inflate::decompress_to_vec_zlib(&d).ok().and_then(|b| Shader::from_bytes(&b));
        if s.is_some() {
            self.counts[0].fetch_add(1, Relaxed);
            self.counts[2].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        }
        s
    }

    /// A new translation, to be kept when the game stops.
    pub fn put(&self, key: u64, s: &Shader) {
        self.counts[1].fetch_add(1, Relaxed);
        let d = miniz_oxide::deflate::compress_to_vec_zlib(&s.to_bytes(), 1);
        self.new.lock().insert(key, d);
    }

    /// Adds the new translations to the file; returns how many and its size.
    pub fn save(&self) -> std::io::Result<(usize, u64)> {
        let new = std::mem::take(&mut *self.new.lock());
        if new.is_empty() {
            return Ok((0, std::fs::metadata(&self.path).map_or(0, |m| m.len())));
        }
        let mut f = if self.stale {
            let mut f = std::fs::File::create(&self.path)?;
            f.write_all(&self.head)?;
            f
        } else {
            let mut f = std::fs::OpenOptions::new().append(true).open(&self.path)?;
            // (Anything torn off at the end of an earlier run is cut away first.)
            let good = self.at.values().map(|&(at, n)| at + n as u64).max().unwrap_or(HEAD);
            if f.metadata()?.len() != good {
                f.set_len(good)?;
            }
            f.seek(SeekFrom::End(0))?;
            f
        };
        let mut w = std::io::BufWriter::with_capacity(1 << 20, &mut f);
        for (k, d) in &new {
            w.write_all(&k.to_le_bytes())?;
            w.write_all(&(d.len() as u32).to_le_bytes())?;
            w.write_all(d)?;
        }
        w.flush()?;
        drop(w);
        Ok((new.len(), f.metadata()?.len()))
    }
}

#[cfg(windows)]
fn read_at(f: &std::fs::File, d: &mut [u8], at: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0;
    while done < d.len() {
        let n = f.seek_read(&mut d[done..], at + done as u64)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        done += n;
    }
    Ok(())
}

#[cfg(unix)]
fn read_at(f: &std::fs::File, d: &mut [u8], at: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(f, d, at)
}
