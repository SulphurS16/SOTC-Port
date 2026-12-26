//! The title's archives with files of the port's replaced (the PC settings menu,
//! docs/PC-SETTINGS.md): an archive holding a registered path opens as
//! [rebuilt table][the original data][the replacements] (`bpdata::psarc`), served
//! from the original file without copying it; the game files stay untouched.
//!
//! The title mounts pak0..pakN and cachedfiles in that order and a later archive's
//! entry hides an earlier one's (2026-11-01: an archive mounted before them through
//! the developers' `$/devpsarcs/` list was read for its table only), so the entry is
//! replaced where it is. Replacements are made when the title first opens or stats
//! the archive (on its I/O thread, from the original contents: `Maker`), once per
//! session.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::fs::File;
use std::os::windows::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

/// Makes a file's new contents from its original ones (as stored in the archive).
pub type Maker = Box<dyn Fn(&[u8]) -> Result<Vec<u8>, String> + Send + Sync>;

struct Override {
    path: String,
    md5: [u8; 16],
    make: Maker,
}

static OVERRIDES: Mutex<Vec<Override>> = Mutex::new(Vec::new());
/// Archives by lowercased guest path: the served one, or None (nothing replaced in it).
static ARCHIVES: Mutex<Option<HashMap<String, Option<Arc<VPak>>>>> = Mutex::new(None);

/// Replaces the file at `path` (inside the title's archives, e.g.
/// `text/common/_cmn/ui.en.ctxt`) with what `make` gives from its contents.
pub fn register(path: &str, make: Maker) {
    OVERRIDES.lock().push(Override { path: path.to_string(), md5: bpdata::md5::md5(path.as_bytes()), make });
}

pub struct VPak {
    base: File,
    head: Vec<u8>,
    shift: u64,
    base_len: u64,
    tail: Vec<u8>,
}

impl VPak {
    pub fn len(&self) -> u64 {
        self.base_len + self.shift + self.tail.len() as u64
    }

    /// The original archive's metadata (times; the size is `len`).
    pub fn metadata(&self) -> std::io::Result<std::fs::Metadata> {
        self.base.metadata()
    }

    pub fn read_at(&self, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
        let (head, data_end) = (self.head.len() as u64, self.base_len + self.shift);
        let mut done = 0;
        while done < buf.len() {
            let at = off + done as u64;
            let n = if at < head {
                let n = ((head - at) as usize).min(buf.len() - done);
                buf[done..done + n].copy_from_slice(&self.head[at as usize..at as usize + n]);
                n
            } else if at < data_end {
                let want = ((data_end - at) as usize).min(buf.len() - done);
                match super::fs::guest_read(&self.base, &mut buf[done..done + want], at - self.shift)? {
                    0 => break,
                    n => n,
                }
            } else if at < self.len() {
                let t = (at - data_end) as usize;
                let n = (self.tail.len() - t).min(buf.len() - done);
                buf[done..done + n].copy_from_slice(&self.tail[t..t + n]);
                n
            } else {
                break;
            };
            done += n;
        }
        Ok(done)
    }
}

fn is_archive(guest: &str) -> bool {
    guest.to_ascii_lowercase().ends_with(".psarc")
}

/// The served archive for a guest path, when the port replaces files in it.
pub fn get(guest: &str, host: &Path) -> Option<Arc<VPak>> {
    if !is_archive(guest) || OVERRIDES.lock().is_empty() {
        return None;
    }
    let key = guest.to_ascii_lowercase();
    let mut cache = ARCHIVES.lock();
    let cache = cache.get_or_insert_with(HashMap::new);
    if let Some(v) = cache.get(&key) {
        return v.clone();
    }
    let t0 = std::time::Instant::now();
    let v = match build(host) {
        Ok(None) => None,
        Ok(Some((v, names))) => {
            crate::info!(
                "archives: {guest} served with {} replaced ({} bytes appended, table +{} bytes, {:.1} ms)",
                names.join(", "),
                v.tail.len(),
                v.shift,
                t0.elapsed().as_secs_f64() * 1e3
            );
            Some(Arc::new(v))
        }
        Err(e) => {
            crate::warn!("archives: {guest} served as it is: {e}");
            None
        }
    };
    cache.insert(key, v.clone());
    v
}

/// The served size of an archive path (stat), when the port replaces files in it.
pub fn served_len(guest: &str, host: &Path) -> Option<u64> {
    get(guest, host).map(|v| v.len())
}

/// Development (SOTC_DUMP_RESOURCES=<substring>[,<substring>..]): the archive's
/// entries whose path holds one of the substrings, decoded as the title does (its resource footer,
/// its Oodle), into `<run>/resources/` -- game-derived data, in the run folder
/// under `local` only.
fn dump(host: &Path, toc: &bpdata::psarc::Toc, read: &mut dyn FnMut(u64, usize) -> std::io::Result<Vec<u8>>) {
    let Ok(sub) = std::env::var("SOTC_DUMP_RESOURCES") else { return };
    let Some(dir) = crate::run_dir().map(|d| d.join("resources")) else { return };
    let Ok(manifest) = toc.read_entry(0, read) else { return };
    let names: Vec<String> = String::from_utf8_lossy(&manifest).split(['\n', '\0']).map(str::to_string).collect();
    let mut n = 0;
    let subs: Vec<&str> = sub.split(',').filter(|s| !s.is_empty()).collect();
    for name in names.iter().filter(|x| !x.is_empty() && subs.iter().any(|s| x.contains(s))) {
        let Some(i) = toc.find(&bpdata::md5::md5(name.as_bytes())) else { continue };
        let Ok(raw) = toc.read_entry(i, read) else { continue };
        let data = match bpdata::resource::contents(&raw, &|p, k, st| crate::pcmenu::oodle::decompress(p, k, st)) {
            Ok((d, _)) => d,
            Err(_) => raw,
        };
        let _ = std::fs::create_dir_all(&dir);
        if std::fs::write(dir.join(name.replace(['/', '\\'], "_")), &data).is_ok() {
            n += 1;
        }
    }
    crate::info!("resources: {n} entries of {} dumped to {} ('{sub}')", host.display(), dir.display());
}

/// The pad's prompt textures as the title decodes them (`prompts::capture`:
/// keyboard and mouse prompts are matched to them by contents), and its menu
/// font (`letters`).
fn capture_prompts(toc: &bpdata::psarc::Toc, read: &mut dyn FnMut(u64, usize) -> std::io::Result<Vec<u8>>) {
    for name in [crate::letters::TABLE, crate::letters::PICTURE] {
        let Some(i) = toc.find(&bpdata::md5::md5(name.as_bytes())) else { continue };
        let Ok(raw) = toc.read_entry(i, read) else { continue };
        if let Ok((d, _)) = bpdata::resource::contents(&raw, &|p, k, st| crate::pcmenu::oodle::decompress(p, k, st)) {
            crate::letters::capture(name, d);
        }
    }
    let Ok(manifest) = toc.read_entry(0, read) else { return };
    let names: Vec<String> = String::from_utf8_lossy(&manifest).split(['\n', '\0']).filter(|x| x.starts_with(crate::prompts::PREFIX)).map(str::to_string).collect();
    for name in &names {
        let Some(i) = toc.find(&bpdata::md5::md5(name.as_bytes())) else { continue };
        let Ok(raw) = toc.read_entry(i, read) else { continue };
        if let Ok((d, _)) = bpdata::resource::contents(&raw, &|p, k, st| crate::pcmenu::oodle::decompress(p, k, st)) {
            crate::prompts::capture(name, d);
        }
    }
    if !names.is_empty() {
        crate::info!("prompts: {} pad textures captured", names.len());
    }
}

fn build(host: &Path) -> Result<Option<(VPak, Vec<String>)>, String> {
    let (base, toc, replace, names) = made(host)?;
    if replace.is_empty() {
        return Ok(None);
    }
    let base_len = base.metadata().map_err(|e| e.to_string())?.len();
    let r = toc.rebuild(base_len, &replace);
    Ok(Some((VPak { base, head: r.head, shift: r.shift, base_len, tail: r.tail }, names)))
}

/// An archive's table, and the new contents of the entries the port replaces in it, by their numbers (`hle::libs::files`, which needs no archive made of them).
pub fn contents(guest: &str, host: &Path) -> Result<(bpdata::psarc::Toc, Vec<(usize, Vec<u8>)>), String> {
    let (_, toc, replace, names) = made(host)?;
    if !names.is_empty() {
        crate::info!("archives: {guest}: replaced: {}", names.join(", "));
    }
    Ok((toc, replace))
}

type Made = (File, bpdata::psarc::Toc, Vec<(usize, Vec<u8>)>, Vec<String>);
fn made(host: &Path) -> Result<Made, String> {
    let base = sotc_config::files::again(|| File::open(host)).map_err(|e| e.to_string())?;
    let read = |off: u64, n: usize| -> std::io::Result<Vec<u8>> {
        let mut b = vec![0u8; n];
        let mut done = 0;
        while done < n {
            match sotc_config::files::patiently(|| base.seek_read(&mut b[done..], off + done as u64))? {
                0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                k => done += k,
            }
        }
        Ok(b)
    };
    let header = read(0, bpdata::psarc::HEADER).map_err(|e| e.to_string())?;
    let table_len = bpdata::psarc::Toc::table_len(&header)?;
    let toc = bpdata::psarc::Toc::parse(&read(0, table_len as usize).map_err(|e| e.to_string())?)?;
    dump(host, &toc, &mut |off, n| read(off, n));
    crate::regions::opened(&|name| toc.find(name).is_some());
    capture_prompts(&toc, &mut |off, n| read(off, n));
    let overrides = OVERRIDES.lock();
    let mut replace = Vec::new();
    let mut names = Vec::new();
    for o in overrides.iter() {
        let Some(i) = toc.find(&o.md5) else { continue };
        let original = toc.read_entry(i, &mut |off, n| read(off, n))?;
        match (o.make)(&original) {
            Ok(new) => {
                names.push(o.path.clone());
                replace.push((i, new));
            }
            Err(e) => crate::warn!("archives: {} kept as it is: {e}", o.path),
        }
    }
    drop(overrides);
    Ok((base, toc, replace, names))
}
