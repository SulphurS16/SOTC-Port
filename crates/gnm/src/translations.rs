//! Translations kept between runs (`native-translations.bin` beside the pipeline cache). With the driver's pipelines kept too, a
//! place seen before is drawn without translating or compiling anything: before, its first frames waited for the translations.
//! A record is the key (program, variant, options), its length and the translation from `Shader::to_bytes`, deflated. New ones
//! are added at the end now and then while the game runs (`save`: a first start's come to half a gigabyte, and a game that stops
//! badly mustn't lose them); a file of another translator version or other options is begun again.

use parking_lot::{Mutex, RwLock};
use shaders::keep::{Fnv, VERSION};
use shaders::{Options, Program, Shader, Variant};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const MAGIC: &[u8; 8] = b"SOTCTR01";
const HEAD: u64 = 24;

pub struct Translations {
    path: PathBuf,
    head: [u8; HEAD as usize],
    kept: RwLock<Kept>,
    /// Those that aren't in the file yet, deflated.
    new: Mutex<HashMap<u64, Arc<Vec<u8>>>>,
    /// One at a time adds to the file.
    saving: Mutex<()>,
    options: u64,
    /// Found, translated, and the microseconds spent reading.
    pub counts: [AtomicU64; 3],
}

/// What is in the file.
#[derive(Default)]
struct Kept {
    file: Option<std::fs::File>,
    /// Where each kept translation lies in the file: its record's bytes after the key and the length.
    at: HashMap<u64, (u64, u32)>,
    /// There is no file, or it holds another version's: it is begun again when new ones are written.
    stale: bool,
    /// It couldn't be read (the system had no memory left, or something else had it): before anything is written it is tried again, and never begun again for that. (On 2026-12-24 two
    /// starts on a PC without free memory took a file they couldn't read for none, and 330 MB were made anew.)
    unread: bool,
}
impl Kept {
    /// What is in the file; `Err`: it is there and can't be read now.
    fn read(path: &std::path::Path, head: &[u8; HEAD as usize]) -> std::io::Result<Kept> {
        use std::io::ErrorKind::{NotFound, UnexpectedEof};
        let mut k = Kept { stale: true, ..Kept::default() };
        let mut f = match std::fs::File::open(path) {
            Err(e) if e.kind() == NotFound => return Ok(k),
            f => f?,
        };
        let mut h = [0u8; HEAD as usize];
        match f.read_exact(&mut h) {
            Err(e) if e.kind() == UnexpectedEof => return Ok(k),
            r => r?,
        }
        if h != *head {
            return Ok(k);
        }
        // The index: keys and lengths, a few bytes in every 24 KB of the file, so a small buffer: with one of 64 KB the 22,246 of this PC took 1.5 s, all of the file being read
        // twice over; with this 0.2 (examples/index.rs, 2026-12-24).
        let size = f.metadata()?.len();
        let mut r = std::io::BufReader::with_capacity(512, &mut f);
        let mut pos = HEAD;
        let mut rec = [0u8; 12];
        while pos + 12 <= size {
            r.read_exact(&mut rec)?;
            let key = u64::from_le_bytes(rec[..8].try_into().unwrap());
            let n = u32::from_le_bytes(rec[8..].try_into().unwrap());
            if pos + 12 + n as u64 > size {
                break;
            }
            r.seek_relative(n as i64)?;
            k.at.insert(key, (pos + 12, n));
            pos += 12 + n as u64;
        }
        drop(r);
        (k.stale, k.file) = (false, Some(f));
        Ok(k)
    }
}

/// The translator's version: with another one the driver compiles every program again.
pub fn version() -> u64 {
    VERSION as u64
}

/// `f`, again for a third of a second while the system refuses (no memory left, or something else has the file).
fn again<T>(mut f: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    use std::io::ErrorKind::{NotFound, UnexpectedEof};
    for _ in 0..10 {
        match f() {
            Err(e) if !matches!(e.kind(), NotFound | UnexpectedEof) => std::thread::sleep(std::time::Duration::from_millis(30)),
            r => return r,
        }
    }
    f()
}

/// Whether the file holds this translator's translations (whatever the options): with another's, every program's words are other
/// ones, and what the pipeline caches hold of the old ones is no use. `Err`: there is one, and it can't be read now.
pub fn current(path: &std::path::Path) -> std::io::Result<bool> {
    let mut h = [0u8; 16];
    match again(|| std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut h))) {
        Ok(()) => Ok(&h[..8] == MAGIC && h[8..16] == VERSION.to_le_bytes()),
        Err(e) if matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::UnexpectedEof) => Ok(false),
        Err(e) => Err(e),
    }
}

impl Translations {
    pub fn open(path: PathBuf, o: &Options) -> Translations {
        // (Most of the file is wanted within seconds, in no order, by sixteen threads: on a disk that has other work, or one that turns, that takes a minute, front to back a few seconds.
        // So it is read once like that, for the system to keep.)
        if current(&path).is_ok_and(|c| c) {
            let path = path.clone();
            let ahead = move || {
                let Ok(mut f) = std::fs::File::open(&path) else { return };
                let mut d = vec![0u8; 4 << 20];
                while f.read(&mut d).is_ok_and(|n| n > 0) {}
            };
            std::thread::Builder::new().name("translations".into()).spawn(ahead).ok();
        }
        let mut head = [0u8; HEAD as usize];
        head[..8].copy_from_slice(MAGIC);
        head[8..16].copy_from_slice(&VERSION.to_le_bytes());
        head[16..24].copy_from_slice(&o.fingerprint().to_le_bytes());
        let kept = again(|| Kept::read(&path, &head)).unwrap_or_else(|e| {
            gpu::say(1, &format!("the kept translations can't be read now ({e}): they are made anew, the file stays"));
            Kept { unread: true, ..Kept::default() }
        });
        Translations { path, head, kept: RwLock::new(kept), new: Mutex::default(), saving: Mutex::default(), options: o.fingerprint(), counts: Default::default() }
    }

    pub fn len(&self) -> usize {
        self.kept.read().at.len()
    }
    /// How many aren't in the file yet.
    pub fn unsaved(&self) -> usize {
        self.new.lock().len()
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
        // (First among the new ones: they leave there only once they are in the file.)
        let new = self.new.lock().get(&key).cloned();
        let d = match new {
            Some(d) => d,
            None => {
                let k = self.kept.read();
                let &(at, n) = k.at.get(&key)?;
                let mut d = vec![0u8; n as usize];
                read_at(k.file.as_ref()?, &mut d, at).ok()?;
                Arc::new(d)
            }
        };
        let s = miniz_oxide::inflate::decompress_to_vec_zlib(&d).ok().and_then(|b| Shader::from_bytes(&b));
        if s.is_some() {
            self.counts[0].fetch_add(1, Relaxed);
            self.counts[2].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        }
        s
    }

    /// A new translation, to be kept at the next `save`.
    pub fn put(&self, key: u64, s: &Shader) {
        self.counts[1].fetch_add(1, Relaxed);
        let d = miniz_oxide::deflate::compress_to_vec_zlib(&s.to_bytes(), 1);
        self.new.lock().insert(key, Arc::new(d));
    }

    /// Adds the new translations to the file; returns how many and its size.
    pub fn save(&self) -> std::io::Result<(usize, u64)> {
        let _one = self.saving.lock();
        let new: Vec<_> = self.new.lock().iter().map(|(k, d)| (*k, d.clone())).collect();
        if new.is_empty() {
            return Ok((0, std::fs::metadata(&self.path).map_or(0, |m| m.len())));
        }
        if self.kept.read().unread {
            let k = Kept::read(&self.path, &self.head)?;
            *self.kept.write() = k;
        }
        let (stale, good) = {
            let k = self.kept.read();
            (k.stale, k.at.values().map(|&(at, n)| at + n as u64).max().unwrap_or(HEAD))
        };
        let (mut f, mut pos) = if stale {
            let mut f = std::fs::File::create(&self.path)?;
            f.write_all(&self.head)?;
            (f, HEAD)
        } else {
            let mut f = std::fs::OpenOptions::new().write(true).open(&self.path)?;
            // (Anything torn off at the end of an earlier run is cut away first.)
            if f.metadata()?.len() != good {
                f.set_len(good)?;
            }
            f.seek(SeekFrom::Start(good))?;
            (f, good)
        };
        let mut lie = Vec::with_capacity(new.len());
        let mut w = std::io::BufWriter::with_capacity(1 << 20, &mut f);
        for (k, d) in &new {
            w.write_all(&k.to_le_bytes())?;
            w.write_all(&(d.len() as u32).to_le_bytes())?;
            w.write_all(d)?;
            lie.push((*k, (pos + 12, d.len() as u32)));
            pos += 12 + d.len() as u64;
        }
        w.flush()?;
        drop(w);
        let size = f.metadata()?.len();
        {
            let mut k = self.kept.write();
            k.stale = false;
            k.file = Some(std::fs::File::open(&self.path)?);
            k.at.extend(lie);
        }
        let mut n = self.new.lock();
        new.iter().for_each(|(k, _)| drop(n.remove(k)));
        n.shrink_to_fit();
        Ok((new.len(), size))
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Saved in two pieces while they are read, begun again for other options, and what a torn end leaves is cut away.
    #[test]
    fn saved_piece_by_piece() {
        let path = std::env::temp_dir().join(format!("sotc-translations-{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let o = Options::default();
        let t = Translations::open(path.clone(), &o);
        let put = |t: &Translations, key: u64| {
            t.new.lock().insert(key, Arc::new(vec![key as u8; 100 + key as usize]));
        };
        let raw = |t: &Translations, key: u64| {
            let k = t.kept.read();
            let &(at, n) = k.at.get(&key)?;
            let mut d = vec![0u8; n as usize];
            read_at(k.file.as_ref()?, &mut d, at).ok()?;
            Some(d)
        };
        (1..=3).for_each(|k| put(&t, k));
        assert_eq!((t.unsaved(), t.save().unwrap().0, t.unsaved(), t.len()), (3, 3, 0, 3));
        put(&t, 9);
        let size = t.save().unwrap().1;
        assert_eq!((t.len(), raw(&t, 2), raw(&t, 9)), (4, Some(vec![2; 102]), Some(vec![9; 109])));
        assert_eq!(t.save().unwrap(), (0, size));
        // Another start, whose file was cut off in the middle of its last piece.
        std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(size - 5).unwrap();
        drop(t);
        let t = Translations::open(path.clone(), &o);
        assert_eq!((t.len(), raw(&t, 9)), (3, None));
        put(&t, 9);
        assert_eq!(t.save().unwrap(), (1, size));
        assert_eq!((raw(&t, 1), raw(&t, 9)), (Some(vec![1; 101]), Some(vec![9; 109])));
        drop(t);
        assert_eq!(Translations::open(path.clone(), &o).len(), 4);
        assert_eq!(Translations::open(path.clone(), &Options { guard: false, ..o.clone() }).len(), 0);
        // A file that is there and can't be read (here: a folder in its place) isn't begun again; once it can, what is new goes behind what it holds.
        let away = path.with_extension("away");
        std::fs::rename(&path, &away).unwrap();
        std::fs::create_dir(&path).unwrap();
        let t = Translations::open(path.clone(), &o);
        put(&t, 5);
        assert!(t.kept.read().unread && t.save().is_err() && t.unsaved() == 1);
        std::fs::remove_dir(&path).unwrap();
        std::fs::rename(&away, &path).unwrap();
        assert_eq!((t.save().unwrap().0, t.len(), raw(&t, 9), raw(&t, 5)), (1, 5, Some(vec![9; 109]), Some(vec![5; 105])));
        let _ = std::fs::remove_file(&path);
    }
}
