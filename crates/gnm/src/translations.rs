//! Translations kept between runs (`native-translations.bin` beside the pipeline cache). With the driver's pipelines kept too, a
//! place seen before is drawn without translating or compiling anything: before, its first frames waited for the translations.
//! A record is the key (program, variant, options), its length, and the translation: how many words it has, what it says besides (`Shader::to_bytes` without words, its length first; all of
//! that is read at the start, some 7 MB), then the words, deflated, read only where something has to be compiled of them. New ones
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

const MAGIC: &[u8; 8] = b"SOTCTR02";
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
    /// Each kept translation: what it says, and where its words lie in the file.
    at: HashMap<u64, Lies>,
    /// There is no file, or it holds another version's: it is begun again when new ones are written.
    stale: bool,
    /// It couldn't be read (the system had no memory left, or something else had it): before anything is written it is tried again, and never begun again for that. (On 2026-12-24 two
    /// starts on a PC without free memory took a file they couldn't read for none, and 330 MB were made anew.)
    unread: bool,
}
/// A kept translation: how many words, what else it says, where its deflated words lie and how many bytes they are.
#[derive(Clone)]
struct Lies {
    count: u32,
    said: Box<[u8]>,
    at: u64,
    n: u32,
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
        // The index: keys, lengths and what each says, some hundred bytes in every 24 KB of the file, so a small buffer: with one of 64 KB the 22,246 of this PC took 1.5 s, all of the file being read
        // twice over; with this 0.2 (examples/index.rs, 2026-12-24).
        let size = f.metadata()?.len();
        let mut r = std::io::BufReader::with_capacity(512, &mut f);
        let mut pos = HEAD;
        let mut rec = [0u8; 12];
        while pos + 12 <= size {
            r.read_exact(&mut rec)?;
            let key = u64::from_le_bytes(rec[..8].try_into().unwrap());
            let n = u32::from_le_bytes(rec[8..].try_into().unwrap());
            if n < 8 || pos + 12 + n as u64 > size {
                break;
            }
            let mut two = [0u8; 8];
            r.read_exact(&mut two)?;
            let [count, long] = [0, 4].map(|i| u32::from_le_bytes(two[i..i + 4].try_into().unwrap()));
            if long > n - 8 {
                break;
            }
            let mut said = vec![0u8; long as usize].into_boxed_slice();
            r.read_exact(&mut said)?;
            r.seek_relative((n - 8 - long) as i64)?;
            k.at.insert(key, Lies { count, said, at: pos + 20 + long as u64, n: n - 8 - long });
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
    /// `all`: most of it is going to be wanted (nothing compiled of it is kept).
    pub fn open(path: PathBuf, o: &Options, all: bool) -> Translations {
        // (Most of the file is wanted within seconds, in no order, by sixteen threads: on a disk that has other work, or one that turns, that takes a minute, front to back a few seconds.
        // So it is read once like that, for the system to keep.)
        if all && current(&path).is_ok_and(|c| c) {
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

    /// What a kept translation says, without its words, and how many those are; this run's own among them.
    pub fn said(&self, key: u64) -> Option<(Shader, u32)> {
        let new = self.new.lock().get(&key).cloned();
        let (count, s) = match new {
            Some(d) => parts(&d).map(|(n, said, _)| (n, Shader::from_bytes(said)))?,
            None => self.kept.read().at.get(&key).map(|l| (l.count, Shader::from_bytes(&l.said)))?,
        };
        self.counts[0].fetch_add(s.is_some() as u64, Relaxed);
        Some((s?, count))
    }
    /// Its words.
    pub fn words(&self, key: u64) -> Option<Vec<u32>> {
        let t = std::time::Instant::now();
        // (First among the new ones: they leave there only once they are in the file.)
        let new = self.new.lock().get(&key).cloned();
        let (count, d) = match &new {
            Some(d) => parts(d).map(|(n, _, w)| (n, w.to_vec()))?,
            None => {
                let k = self.kept.read();
                // (None where they were let go: `slim`.)
                let l = k.at.get(&key).filter(|l| l.n > 0)?;
                let mut d = vec![0u8; l.n as usize];
                read_at(k.file.as_ref()?, &mut d, l.at).ok()?;
                (l.count, d)
            }
        };
        let b = miniz_oxide::inflate::decompress_to_vec_zlib(&d).ok().filter(|b| b.len() == count as usize * 4)?;
        self.counts[2].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        Some(b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect())
    }

    /// A new translation, to be kept at the next `save`. Its words are taken out: `words` has them.
    pub fn put(&self, key: u64, s: &mut Shader) {
        self.counts[1].fetch_add(1, Relaxed);
        let w = std::mem::take(&mut s.spirv);
        let bytes: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
        let said = s.to_bytes();
        let mut d = Vec::new();
        d.extend((w.len() as u32).to_le_bytes());
        d.extend((said.len() as u32).to_le_bytes());
        d.extend(&said);
        d.extend(miniz_oxide::deflate::compress_to_vec_zlib(&bytes, 1));
        self.new.lock().insert(key, Arc::new(d));
    }

    /// The words go out of the file, and what each translation says stays: all of it has been compiled, and that is kept. What is to be compiled once more, for another driver, is translated again
    /// in some milliseconds. (They were 0.9 of the 3.4 GB that a player's folder held after the preparing, 2026-12-27.) The file's size before and after.
    pub fn slim(&self) -> std::io::Result<(u64, u64)> {
        let _one = self.saving.lock();
        let mut k = self.kept.write();
        if k.stale || k.unread {
            return Ok((0, 0));
        }
        let (before, new) = (std::fs::metadata(&self.path)?.len(), self.path.with_extension("new"));
        let (mut at, mut pos) = (HashMap::with_capacity(k.at.len()), HEAD);
        {
            let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&new)?);
            f.write_all(&self.head)?;
            for (key, l) in &k.at {
                let long = l.said.len() as u32;
                f.write_all(&key.to_le_bytes())?;
                [8 + long, l.count, long].iter().try_for_each(|n| f.write_all(&n.to_le_bytes()))?;
                f.write_all(&l.said)?;
                pos += 20 + long as u64;
                at.insert(*key, Lies { at: pos, n: 0, ..l.clone() });
            }
            f.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        }
        // (Closed first: Windows lets nothing take the place of a file that is open.)
        k.file = None;
        let r = std::fs::rename(&new, &self.path);
        k.file = std::fs::File::open(&self.path).ok();
        r?;
        k.at = at;
        Ok((before, pos))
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
            (k.stale, k.at.values().map(|l| l.at + l.n as u64).max().unwrap_or(HEAD))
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
            let (count, said, words) = parts(d).ok_or(std::io::ErrorKind::InvalidData)?;
            lie.push((*k, Lies { count, said: said.into(), at: pos + 20 + said.len() as u64, n: words.len() as u32 }));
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

/// A record's bytes: how many words, what is said, the deflated words.
fn parts(d: &[u8]) -> Option<(u32, &[u8], &[u8])> {
    let [count, long] = [0, 4].map(|i| d.get(i..i + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())));
    let (said, words) = d.get(8..)?.split_at_checked(long? as usize)?;
    Some((count?, said, words))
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
        let t = Translations::open(path.clone(), &o, false);
        // (Three bytes said, as many words as the key says.)
        let put = |t: &Translations, key: u64| {
            let d = [&(key as u32).to_le_bytes()[..], &3u32.to_le_bytes(), &[7; 3], &vec![key as u8; 100 + key as usize]].concat();
            t.new.lock().insert(key, Arc::new(d));
        };
        let raw = |t: &Translations, key: u64| {
            let k = t.kept.read();
            let l = k.at.get(&key)?;
            assert_eq!((l.count, &l.said[..]), (key as u32, &[7u8; 3][..]));
            let mut d = vec![0u8; l.n as usize];
            read_at(k.file.as_ref()?, &mut d, l.at).ok()?;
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
        let t = Translations::open(path.clone(), &o, false);
        assert_eq!((t.len(), raw(&t, 9)), (3, None));
        put(&t, 9);
        assert_eq!(t.save().unwrap(), (1, size));
        assert_eq!((raw(&t, 1), raw(&t, 9)), (Some(vec![1; 101]), Some(vec![9; 109])));
        drop(t);
        assert_eq!(Translations::open(path.clone(), &o, false).len(), 4);
        assert_eq!(Translations::open(path.clone(), &Options { guard: false, ..o.clone() }, false).len(), 0);
        // Without their words, in this start and the next; what comes behind them has its own.
        let small = path.with_extension("small");
        std::fs::copy(&path, &small).unwrap();
        let t = Translations::open(small.clone(), &o, false);
        let (before, after) = t.slim().unwrap();
        assert_eq!((before, after, t.len()), (size, HEAD + 4 * 23, 4));
        put(&t, 6);
        t.save().unwrap();
        for t in [t, Translations::open(small.clone(), &o, false)] {
            assert_eq!((t.len(), raw(&t, 9), t.words(9), raw(&t, 6)), (5, Some(vec![]), None, Some(vec![6; 106])));
        }
        std::fs::remove_file(&small).unwrap();
        // A file that is there and can't be read (here: a folder in its place) isn't begun again; once it can, what is new goes behind what it holds.
        let away = path.with_extension("away");
        std::fs::rename(&path, &away).unwrap();
        std::fs::create_dir(&path).unwrap();
        let t = Translations::open(path.clone(), &o, false);
        put(&t, 5);
        assert!(t.kept.read().unread && t.save().is_err() && t.unsaved() == 1);
        std::fs::remove_dir(&path).unwrap();
        std::fs::rename(&away, &path).unwrap();
        assert_eq!((t.save().unwrap().0, t.len(), raw(&t, 9), raw(&t, 5)), (1, 5, Some(vec![9; 109]), Some(vec![5; 105])));
        let _ = std::fs::remove_file(&path);
    }

    /// A translation comes back as it went in, before it is in the file and out of it: what it says, and its words when they are asked for.
    #[test]
    fn words_apart() {
        let path = std::env::temp_dir().join(format!("sotc-translations-words-{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let words: Vec<u32> = (0..5000).map(|i| i * i).collect();
        let mut s = Shader { spirv: words.clone(), stage: shaders::Stage::Pixel, targets: 5, whole_targets: 4, writes_depth: true, writes_memory: false, outputs: 0, inputs: 9, corners: Some(shaders::Corners { values: vec![(3, [1, 2])], weights: [None, Some(4)], others: 1 }), wave: false, wave64: false, subgroups: true, structured: true, images: vec![], sources: vec![], reach: Default::default(), formats: Default::default(), warnings: vec!["a".into()] };
        let t = Translations::open(path.clone(), &Options::default(), false);
        t.put(77, &mut s);
        assert!(s.spirv.is_empty());
        for _ in 0..2 {
            let (x, n) = t.said(77).unwrap();
            assert_eq!((x.targets, x.inputs, x.spirv.len(), n, x.warnings), (5, 9, 0, 5000, vec!["a".to_string()]));
            assert_eq!(t.words(77), Some(words.clone()));
            t.save().unwrap();
        }
        assert_eq!((t.said(78).is_none(), t.words(78)), (true, None));
        drop(t);
        let t = Translations::open(path.clone(), &Options::default(), false);
        assert_eq!((t.said(77).unwrap().1, t.words(77)), (5000, Some(words)));
        drop(t);
        let _ = std::fs::remove_file(&path);
    }
}
