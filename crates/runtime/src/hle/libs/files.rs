//! The game's files, read by the port itself: the 34 functions the title calls of Sony's file library (`libSceFios2.prx`, which isn't loaded any more), and the 7 more its C
//! library does all its own file work with (`open`, `fopen`, `rename`, ...).
//!
//! The title's data lies in six archives (PSARC 1.4) it mounts over its own folder; a later one's file hides an earlier one's. Every block in them is stored as it is (all six
//! of version 1.01, 2026-12-24), so a file in an archive is one piece of it, and a read of the title's is one read there, straight to where it wants it. Sony's library took
//! every read apart into blocks of 64 KiB for one thread. Here reads go to a few threads, large ones in pieces at once; one that is told to hurry (`HURRY`) goes in front.
//! Files the port replaces (`vpak`) come from memory. An archive the title asks a cache for (the 40,000 small files of `cachedfiles.psarc`) is held whole.
//!
//! `SOTC_FILES=sony`: Sony's library as until 2026-12-24. `SOTC_FILES=both`: Sony's answers, each compared with ours (`both`).

use crate::hle::{Registry, cstr};
use crate::hle::kernel::{fs, vpak};
use crate::{reg, sysv};
use bpdata::md5::md5;
use parking_lot::{Condvar, Mutex, RwLock};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

/// Errors: the title only asks whether there is one; its C library makes `errno` of them (`libc.prx`+0x9e340: ENOENT, EBADF, EIO and EROFS from these).
const NOT_THERE: i32 = 0x8082_0005u32 as i32;
const NO_HANDLE: i32 = 0x8082_000Bu32 as i32;
const CANCELLED: i32 = 0x8082_0006u32 as i32;
const NOT_ARCHIVE: i32 = 0x8082_0002u32 as i32;
const READ_ONLY: i32 = 0x8082_0015u32 as i32;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum How {
    Ours,
    Sony,
    Both,
}
/// Who reads the title's files.
pub fn how() -> How {
    static H: OnceLock<How> = OnceLock::new();
    *H.get_or_init(|| match std::env::var("SOTC_FILES").as_deref() {
        Ok("sony") => How::Sony,
        Ok("both") => How::Both,
        _ => How::Ours,
    })
}

// --- Archives --------------------------------------------------------------------------------------------------------------------

/// An archive the title has mounted.
struct Archive {
    handle: i32,
    /// Its path, and where its files appear (small letters, `/` at the end).
    path: String,
    point: String,
    file: File,
    /// Each file by its path's MD5, as the archive has it: where it begins, how long it is.
    files: HashMap<[u8; 16], (u64, u64)>,
    /// The port's own in the place of the title's.
    ours: HashMap<[u8; 16], Arc<Vec<u8>>>,
    whole: OnceLock<Vec<u8>>,
}
static ARCHIVES: RwLock<Vec<Arc<Archive>>> = RwLock::new(Vec::new());

fn small(path: &str) -> String {
    let mut p = path.replace('\\', "/").to_ascii_lowercase();
    while p.contains("//") {
        p = p.replace("//", "/");
    }
    p
}

fn mount(path: &str, point: &str) -> Result<i32, String> {
    let t = Instant::now();
    let host = fs::host_path_existing(path).ok_or("not there")?;
    let (toc, replaced) = vpak::contents(path, &host)?;
    let mut files = HashMap::with_capacity(toc.entries.len());
    let mut packed = 0;
    for i in 1..toc.entries.len() {
        let e = toc.entry(i);
        if toc.as_it_is(i) { files.insert(toc.md5(i), (e.offset, e.size)); } else { packed += 1; }
    }
    if packed > 0 {
        // (None in the version the port is for; another's would be missed here, so it is said.)
        crate::error!("files: {path}: {packed} files are packed in a way that isn't read: they are missing");
    }
    let ours: HashMap<[u8; 16], Arc<Vec<u8>>> = replaced.into_iter().map(|(i, d)| (toc.md5(i), Arc::new(d))).collect();
    let point = format!("{}/", small(point).trim_end_matches('/'));
    let handle = next_handle();
    let file = sotc_config::files::again(|| File::open(&host)).map_err(|e| e.to_string())?;
    crate::info!("files: {path} over {point}: {} files, {} of the port's own, {:.1} ms", files.len(), ours.len(), t.elapsed().as_secs_f64() * 1e3);
    ARCHIVES.write().push(Arc::new(Archive { handle, path: small(path), point, file, files, ours, whole: OnceLock::new() }));
    Ok(handle)
}

/// The title wants an archive's files at hand: all of it in memory, read by a thread of its own.
fn hold(path: &str) {
    let Some(a) = ARCHIVES.read().iter().rev().find(|a| a.path == small(path)).cloned() else { return };
    let _ = std::thread::Builder::new().name("files hold".into()).spawn(move || {
        let (t, n) = (Instant::now(), a.file.metadata().map_or(0, |m| m.len()) as usize);
        if n == 0 || n > 256 << 20 {
            return;
        }
        let mut b = vec![0u8; n];
        if fs::read_whole(&a.file, &mut b, 0) {
            crate::info!("files: {} held in memory: {:.1} MB, {:.1} ms", a.path, n as f64 / 1e6, t.elapsed().as_secs_f64() * 1e3);
            let _ = a.whole.set(b);
        }
    });
}

// --- Files -----------------------------------------------------------------------------------------------------------------------

enum From {
    /// A piece of an archive.
    Archive(Arc<Archive>, u64),
    Memory(Arc<Vec<u8>>),
    /// A file of its own, by the number `kernel::fs` has for it.
    Disk(i32),
}
struct Open {
    from: From,
    /// How long it is (a file of its own is asked each time).
    long: u64,
    at: AtomicI64,
    path: String,
    /// It was read ahead (`soon`), or is just being read.
    ahead: Option<Arc<Ahead>>,
    /// The resources' loader opened it (`for_loader`): it takes what is in a packed file from `Ahead::unpacked`.
    loader: bool,
}
impl Drop for Open {
    fn drop(&mut self) {
        if let From::Disk(fd) = self.from {
            fs::vfs_close(fd);
        }
    }
}
impl Open {
    /// Whether what is read of it comes from memory: then that is done on the spot, without waking anybody.
    fn at_hand(&self) -> bool {
        match &self.from {
            From::Memory(_) => true,
            From::Archive(a, _) => a.whole.get().is_some() || self.ahead.as_ref().is_some_and(|s| s.ready() && s.raw.get().is_some()),
            From::Disk(_) => false,
        }
    }
    fn size(&self) -> i64 {
        match self.from {
            From::Disk(fd) => {
                let was = fs::vfs_lseek(fd, 0, 1);
                let end = fs::vfs_lseek(fd, 0, 2);
                fs::vfs_lseek(fd, was, 0);
                end
            }
            _ => self.long as i64,
        }
    }
    /// So many bytes from there to where the title wants them; how many there were.
    fn read(&self, to: u64, n: usize, at: u64) -> Result<usize, i32> {
        // SAFETY: the title's own buffer, for as long as its read goes on.
        let to = unsafe { std::slice::from_raw_parts_mut(to as *mut u8, n) };
        let within = |long: u64, to: &'_ mut [u8]| -> usize { (long.saturating_sub(at) as usize).min(to.len()) };
        match &self.from {
            From::Disk(fd) => fs::pread_fd(*fd, to, at),
            From::Memory(v) => {
                let n = within(v.len() as u64, to);
                fs::copy_to_guest(&mut to[..n], &v[at as usize..at as usize + n]);
                Ok(n)
            }
            From::Archive(a, start) => {
                let n = within(self.long, to);
                if let Some(b) = self.ahead.as_ref().filter(|s| s.state.load(Acquire) == READ).and_then(|s| s.raw.get()).filter(|b| at as usize + n <= b.len()) {
                    // (Where what is in it is unpacked already, the title only needs its last bytes, which say how it was packed: `native::loading` gives it the rest.)
                    let skip = if self.loader && self.ahead.as_ref().is_some_and(|s| s.whole.get().is_some() || s.placed().is_some()) && at == 0 && n == b.len() { n.saturating_sub(64) } else { 0 };
                    fs::copy_to_guest(&mut to[skip..n], &b[at as usize + skip..at as usize + n]);
                    return Ok(n);
                }
                match a.whole.get() {
                    Some(w) => {
                        let b = (start + at) as usize;
                        fs::copy_to_guest(&mut to[..n], &w[b..b + n]);
                        Ok(n)
                    }
                    None => fs::read_to_guest(&a.file, &self.path, &mut to[..n], start + at),
                }
            }
        }
    }
}

/// Where a file of the title's is.
enum Found {
    Archived(Arc<Archive>, u64, u64),
    Ours(Arc<Archive>, Arc<Vec<u8>>),
}
fn find(path: &str) -> Option<Found> {
    let p = small(path);
    let p = if p.starts_with('/') { p } else { format!("/app0/{p}") };
    let l = ARCHIVES.read();
    let mut known: Option<(&str, [u8; 16])> = None;
    for a in l.iter().rev() {
        let Some(name) = p.strip_prefix(a.point.as_str()) else { continue };
        let k = match known {
            Some((n, k)) if n == name => k,
            _ => known.insert((name, md5(name.as_bytes()))).1,
        };
        if let Some(v) = a.ours.get(&k) {
            return Some(Found::Ours(a.clone(), v.clone()));
        }
        if let Some(&(at, n)) = a.files.get(&k) {
            return Some(Found::Archived(a.clone(), at, n));
        }
    }
    None
}

/// All of a file of the title's archives, as it lies there.
pub fn whole(path: &str) -> Option<Vec<u8>> {
    match find(path)? {
        Found::Ours(_, v) => Some(v.to_vec()),
        Found::Archived(a, at, n) => {
            let mut b = vec![0u8; n as usize];
            fs::read_whole(&a.file, &mut b, at).then_some(b)
        }
    }
}

/// What the port has to say to a file the title opens: which language is played (its table of menu texts), and a menu font that lacks letters, which comes with them.
fn noticed(path: &str) -> Option<Arc<Vec<u8>>> {
    let name = path.rsplit('/').next()?;
    if let Some(l) = name.strip_prefix("ui.").and_then(|n| n.strip_suffix(".ctxt")).filter(|l| *l != "global") {
        if sotc_config::words::spoken() != l {
            sotc_config::words::speak(l);
            crate::info!("files: the title's texts are in '{l}', the port's in '{}'", sotc_config::words::spoken());
        }
    }
    if name.starts_with("menu-default-") { crate::pcmenu::fonts::opened(path) } else { None }
}

/// The file the title gets, whichever way it asks for it: how long it is first, then what is in it. (Asked for its length it was told the archive's until 2026-12-24, and read our
/// longer one cut short: black boxes for letters in Japanese, a crash in Chinese.)
fn given(path: &str) -> Option<Found> {
    if let Some(f) = finer(path).and_then(|p| find(&p)) {
        return Some(f);
    }
    match (find(path)?, noticed(path)) {
        (Found::Archived(a, ..) | Found::Ours(a, _), Some(v)) => Some(Found::Ours(a, v)),
        (f, None) => Some(f),
    }
}

/// The menus' pictures (the logos at the start, the title's name, the signs and frames) lie in the archives in two sizes, `x.ctxr` for the console's 1920x1080 and `x_4k.ctxr` for its 4K output,
/// which the port doesn't run in: on a screen of more than 1080 lines the small ones looked soft. The large one takes the small one's place there; where it goes is laid out without asking for its size.
/// (`SOTC_FINE_PICTURES=0`: as the title asks.)
fn finer(path: &str) -> Option<String> {
    static WANTED: OnceLock<bool> = OnceLock::new();
    let name = path.strip_suffix(".ctxr").filter(|p| p.contains("/ui/") && !p.ends_with("_4k"))?;
    if !*WANTED.get_or_init(|| std::env::var("SOTC_FINE_PICTURES").map_or(true, |v| v != "0")) || crate::window::output_size().1 <= 1080 {
        return None;
    }
    Some(format!("{name}_4k.ctxr"))
}

static OPEN: Mutex<Option<HashMap<i32, Arc<Open>>>> = Mutex::new(None);
fn next_handle() -> i32 {
    static N: AtomicI32 = AtomicI32::new(0x1000);
    N.fetch_add(1, Relaxed)
}
fn opened(h: i32) -> Option<Arc<Open>> {
    OPEN.lock().as_ref()?.get(&h).cloned()
}

/// How the title opens a file: 1 to read, 2 to write, 4 at its end, 8 made if it isn't there, 0x10 emptied.
fn open(path: &str, how: u32) -> Result<i32, i32> {
    // (`SOTC_TRACE_OPENS=TEXT`: every file the game asks for whose name holds it, and whether it is there.)
    static SAID: OnceLock<Option<String>> = OnceLock::new();
    let said = SAID.get_or_init(|| std::env::var("SOTC_TRACE_OPENS").ok()).as_ref().is_some_and(|t| path.contains(t.as_str()));
    let r = open_it(path, how);
    if said {
        crate::info!("files: {path} {}", if r.is_ok() { "opened" } else { "isn't there" });
    }
    r
}
fn open_it(path: &str, how: u32) -> Result<i32, i32> {
    COUNTS[0].fetch_add(1, Relaxed);
    let theirs = if how & 2 == 0 { given(path) } else { None };
    let o = match theirs {
        Some(Found::Archived(a, at, n)) => {
            let found = SOON.lock().as_mut().and_then(|s| s.remove(&(a.handle, at)));
            let ahead = found.map(|s| {
                come_to(s.0);
                s.2
            });
            // (Still in its turn: then the title reads it itself.)
            let ahead = ahead.filter(|s| s.state.compare_exchange(ASKED, TAKEN, AcqRel, Relaxed).is_err());
            COUNTS[7].fetch_add(ahead.is_some() as u64, Relaxed);
            LAST.set(ahead.clone().or_else(|| a.whole.get().map(|_| in_memory())));
            Open { from: From::Archive(a, at), long: n, at: AtomicI64::new(0), path: path.into(), ahead, loader: LOADER.get() }
        }
        Some(Found::Ours(_, v)) => {
            LAST.set(Some(in_memory()));
            Open { long: v.len() as u64, from: From::Memory(v), at: AtomicI64::new(0), path: path.into(), ahead: None, loader: false }
        }
        None => {
            let kernel = match how & 3 { 2 => fs::O_WRONLY, 3 => fs::O_RDWR, _ => 0 } | if how & 4 != 0 { fs::O_APPEND } else { 0 } | if how & 8 != 0 { fs::O_CREAT } else { 0 } | if how & 16 != 0 { fs::O_TRUNC } else { 0 };
            if how & 2 == 0 && !fs::host_path_existing(path).is_some_and(|p| p.is_file()) {
                COUNTS[1].fetch_add(1, Relaxed);
                return Err(NOT_THERE);
            }
            let fd = fs::vfs_open(path, kernel, 0o666);
            if fd < 0 {
                COUNTS[1].fetch_add(1, Relaxed);
                return Err(if how & 2 != 0 { READ_ONLY } else { NOT_THERE });
            }
            let at = if how & 4 != 0 { fs::vfs_lseek(fd, 0, 2) } else { 0 };
            Open { from: From::Disk(fd), long: 0, at: AtomicI64::new(at), path: path.into(), ahead: None, loader: false }
        }
    };
    let h = next_handle();
    OPEN.lock().get_or_insert_default().insert(h, Arc::new(o));
    Ok(h)
}
fn close(h: i32) -> i32 {
    // (Reads under way keep it until they are done.)
    let o = OPEN.lock().get_or_insert_default().remove(&h);
    if o.is_some() { 0 } else { NO_HANDLE }
}

fn exists(path: &str) -> bool {
    find(path).is_some() || fs::host_path_existing(path).is_some_and(|p| p.is_file())
}
fn size_of(path: &str) -> i64 {
    match given(path) {
        Some(Found::Archived(_, _, n)) => n as i64,
        Some(Found::Ours(_, v)) => v.len() as i64,
        None => fs::host_path_existing(path).and_then(|p| p.metadata().ok()).filter(|m| m.is_file()).map_or(NOT_THERE as i64, |m| m.len() as i64),
    }
}

/// What the title is told of a file: how long, three dates (nanoseconds since 1970), what may be done with it, the kernel's own word for that last. As Sony's library tells it:
/// a file in an archive has the archive's date.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct About {
    size: i64,
    dates: [u64; 3],
    may: u32,
    _r: u32,
    more: [i64; 5],
}
fn about(path: &str) -> Option<About> {
    let of = |m: std::fs::Metadata, size: i64| {
        let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as u64);
        About { size, dates: [t; 3], may: 2, _r: 0, more: [0, 0, 0, 0, 0x81FF] }
    };
    match given(path) {
        Some(Found::Archived(a, _, n)) => a.file.metadata().ok().map(|m| of(m, n as i64)),
        Some(Found::Ours(a, v)) => a.file.metadata().ok().map(|m| of(m, v.len() as i64)),
        None => fs::host_path_existing(path).and_then(|p| p.metadata().ok()).map(|m| { let n = m.len() as i64; of(m, n) }),
    }
}

// --- Reads under way -------------------------------------------------------------------------------------------------------------

/// Something the title asked for and will ask after: how many pieces of it are still to come, the first error, how many bytes came.
#[derive(Default)]
struct Op {
    left: AtomicU32,
    error: AtomicI32,
    count: AtomicI64,
    off: AtomicBool,
}
struct Piece {
    file: Arc<Open>,
    op: Arc<Op>,
    to: u64,
    n: usize,
    at: u64,
}
static OPS: Mutex<Option<HashMap<i32, Arc<Op>>>> = Mutex::new(None);
/// What is to be read: in a hurry, and in its turn.
static WORK: Mutex<[VecDeque<Piece>; 2]> = Mutex::new([VecDeque::new(), VecDeque::new()]);
static MORE: Condvar = Condvar::new();
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// A read of more than this goes in pieces.
const PIECE: usize = 1 << 20;
/// A deadline that says: at once (the title has only this one and none).
const HURRY: i64 = 1;

// --- Read ahead ------------------------------------------------------------------------------------------------------------------

/// A file read ahead.
#[derive(Default)]
pub struct Ahead {
    /// `ASKED`, `BUSY`, `READ`; `TAKEN`: the title came first.
    state: AtomicU32,
    /// As it lies in the archive; and what is in it, where it is a packed resource.
    raw: OnceLock<Vec<u8>>,
    whole: OnceLock<Vec<u8>>,
    /// The same in the title's own memory, where the title wants it there (`Helper::place`): where, how long. Taken over with `take_placed`.
    placed: AtomicU64,
    long: AtomicU64,
    /// What the port made of it meanwhile (`Helper::make`).
    made: OnceLock<Made>,
}
impl Drop for Ahead {
    fn drop(&mut self) {
        if let (Some(at), Some(h)) = (self.take_placed(), HELPER.get()) {
            (h.free)(at);
        }
        for b in [self.raw.take(), self.whole.take()].into_iter().flatten().filter(|b| b.capacity() > 0) {
            HELD.fetch_sub(b.len() as u64, Relaxed);
            let mut l = SPARE.lock();
            if l.1 + b.capacity() <= 128 << 20 {
                l.1 += b.capacity();
                l.0.push(b);
            }
        }
    }
}
pub type Made = Box<dyn std::any::Any + Send + Sync>;
/// What the title's side of loading does for files read ahead, on threads the title's own code can run on.
pub struct Helper {
    /// What the port can make of a file: from its path and what is in it.
    pub make: fn(&str, &[u8]) -> Option<Made>,
    /// The title's memory for what is in a packed resource, by its path and its last word (`bpdata::resource`); 0: none.
    pub place: fn(&str, u32) -> u64,
    pub free: fn(u64),
}
pub static HELPER: OnceLock<Helper> = OnceLock::new();

/// Memory of files that went, for the next ones, and how much it is: fresh memory costs a visit to the system for every 4 KiB, and those of twelve threads stand in the way of the
/// thread that loads.
static SPARE: Mutex<(Vec<Vec<u8>>, usize)> = Mutex::new((Vec::new(), 0));
/// `n` bytes, whatever is in them.
fn some_memory(n: usize) -> Vec<u8> {
    let mut b = {
        let mut l = SPARE.lock();
        let best = l.0.iter().enumerate().filter(|(_, b)| b.capacity() >= n && b.capacity() <= (4 * n).max(256 << 10)).min_by_key(|(_, b)| b.capacity()).map(|(i, _)| i);
        match best {
            Some(i) => {
                let b = l.0.swap_remove(i);
                l.1 -= b.capacity();
                b
            }
            None => Vec::with_capacity(n.next_power_of_two().max(4096)),
        }
    };
    // SAFETY: bytes, all of which the caller fills; there is room for them.
    #[allow(clippy::uninit_vec)]
    unsafe {
        b.set_len(n)
    };
    b
}
impl Ahead {
    /// Whether it is there; waits for it if a thread is just at it.
    pub fn ready(&self) -> bool {
        if self.state.load(Acquire) == BUSY {
            let t = Instant::now();
            let mut l = DONE.0.lock();
            while self.state.load(Acquire) == BUSY {
                DONE.1.wait(&mut l);
            }
            drop(l);
            COUNTS[9].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        }
        self.state.load(Acquire) == READ
    }
    pub fn there(&self) -> bool {
        self.ready() && self.raw.get().is_some()
    }
    pub fn raw(&self) -> &[u8] {
        self.raw.get().map_or(&[], |b| &b[..])
    }
    pub fn made(&self) -> Option<&Made> {
        self.made.get()
    }
    pub fn unpacked(&self) -> Option<&[u8]> {
        self.whole.get().map(|b| &b[..])
    }
    /// How long what is in it is, unpacked into the title's memory; None: it isn't there.
    pub fn placed(&self) -> Option<(u64, u64)> {
        let at = self.placed.load(Acquire);
        (at != 0).then(|| (at, self.long.load(Relaxed)))
    }
    /// The title takes that memory over.
    pub fn take_placed(&self) -> Option<u64> {
        let at = self.placed.swap(0, AcqRel);
        (at != 0).then(|| {
            HELD.fetch_sub(self.long.load(Relaxed), Relaxed);
            at
        })
    }
}
thread_local! {
    /// What this thread's last opened file was read ahead as.
    static LAST: std::cell::Cell<Option<Arc<Ahead>>> = const { std::cell::Cell::new(None) };
    /// The resources' loader is opening files on this thread.
    static LOADER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
pub fn for_loader(on: bool) {
    LOADER.set(on);
}
/// For files that lie in memory anyway: there, and nothing unpacked.
fn in_memory() -> Arc<Ahead> {
    static A: OnceLock<Arc<Ahead>> = OnceLock::new();
    A.get_or_init(|| {
        let a = Ahead::default();
        a.state.store(READ, Release);
        let _ = a.raw.set(Vec::new());
        Arc::new(a)
    })
    .clone()
}
pub fn last_ahead() -> Option<Arc<Ahead>> {
    LAST.take()
}

/// Files the title will want soon (`native::loading`), by archive and place: as number what they were asked for, since when, and how far they are. The last number the title came to.
static SOON: Mutex<Option<HashMap<(i32, u64), (u64, Instant, Arc<Ahead>)>>> = Mutex::new(None);
static LATEST: AtomicU64 = AtomicU64::new(0);
const ASKED: u32 = 0;
const READ: u32 = 1;
const TAKEN: u32 = 2;
const BUSY: u32 = 3;
/// To be read, in their order: which archive, from where, how much, what to fill, its path.
type Wanted = (Arc<Archive>, u64, u64, Arc<Ahead>, String);
static FIRST: (Mutex<VecDeque<Wanted>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());
/// Files up to this size are held; of larger ones the beginning is only read, so that the system has it.
const HOLD: u64 = 4 << 20;
/// What is held, in bytes, and how much that may be.
static HELD: AtomicU64 = AtomicU64::new(0);
const MOST_HELD: u64 = 96 << 20;

/// How many files are asked for and not begun yet.
pub fn waiting() -> usize {
    FIRST.0.lock().len()
}
/// The title has come to the file asked for as number `n`: those asked for long before it were passed over, and go.
fn come_to(n: u64) {
    static TOLD: AtomicU64 = AtomicU64::new(0);
    LATEST.fetch_max(n, Relaxed);
    if TOLD.fetch_add(1, Relaxed) % 64 == 0 {
        forget();
    }
    if HELD.load(Relaxed) > MOST_HELD {
        FIRST.1.notify_all();
    }
}
fn forget() {
    let to = LATEST.load(Relaxed).saturating_sub(2000);
    let mut gone = Vec::new();
    if let Some(s) = SOON.lock().as_mut() {
        s.retain(|_, v| {
            let stays = v.0 >= to && v.1.elapsed().as_secs_f32() < 10.0;
            if !stays {
                gone.push(v.2.clone());
            }
            stays
        });
    }
}
/// A file of the title's that will be wanted: brought from the disk by a thread, so that the system has it when it is. True: it is one, and wasn't asked for yet.
pub fn soon(path: &str) -> bool {
    let Some(Found::Archived(a, at, n)) = finer(path).and_then(|p| find(&p)).or_else(|| find(path)) else { return false };
    if n == 0 || a.whole.get().is_some() {
        return false;
    }
    let state = {
        let mut s = SOON.lock();
        let s = s.get_or_insert_default();
        if s.contains_key(&(a.handle, at)) {
            return false;
        }
        static N: AtomicU64 = AtomicU64::new(0);
        let state = Arc::new(Ahead::default());
        s.insert((a.handle, at), (N.fetch_add(1, Relaxed), Instant::now(), state.clone()));
        state
    };
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        // (Threads the title's own code can run on: its unpacker, and its memory.)
        for k in 0..2 * threads() {
            let name = format!("files ahead {k}");
            let t = crate::thread::new_thread(&name, 0, 0, 1 << 20, 700);
            let _ = crate::thread::spawn_host(&name, 2 << 20, Box::new(move || {
                crate::thread::enter(t);
                bring();
            }));
        }
    });
    FIRST.0.lock().push_back((a, at, n, state, path.to_string()));
    FIRST.1.notify_one();
    true
}
fn bring() {
    let (mut b, mut work) = (Vec::new(), Vec::new());
    loop {
        let (a, at, n, state, path) = {
            // (As much as may be held is read, no more, until the title takes some of it.)
            let mut l = FIRST.0.lock();
            loop {
                if HELD.load(Relaxed) > MOST_HELD {
                    if FIRST.1.wait_for(&mut l, std::time::Duration::from_millis(5)).timed_out() && !l.is_empty() {
                        parking_lot::MutexGuard::unlocked(&mut l, forget);
                    }
                    continue;
                }
                match l.pop_front() {
                    Some(x) => break x,
                    None => FIRST.1.wait(&mut l),
                }
            }
        };
        if state.state.compare_exchange(ASKED, BUSY, AcqRel, Relaxed).is_err() {
            continue;
        }
        let t = Instant::now();
        if n <= HOLD {
            let mut raw = some_memory(n as usize);
            if fs::read_whole(&a.file, &mut raw, at) {
                let what = unpack(&raw, &path, &mut work);
                COUNTS[10].fetch_add(!matches!(what, What::Raw) as u64, Relaxed);
                {
                    // SAFETY: memory of the title's nobody else knows of yet, as long as was unpacked into it.
                    let d = match &what {
                        What::Placed(at, n) => unsafe { std::slice::from_raw_parts(*at as *const u8, *n as usize) },
                        What::Ours(w) => w,
                        What::Raw => bpdata::resource::split(&raw).map_or(&raw[..], |s| s.0),
                    };
                    if let Some(m) = HELPER.get().and_then(|h| (h.make)(&path, d)) {
                        let _ = state.made.set(m);
                    }
                }
                HELD.fetch_add(n, Relaxed);
                match what {
                    What::Placed(at, n) => {
                        HELD.fetch_add(n, Relaxed);
                        state.long.store(n, Relaxed);
                        state.placed.store(at, Release);
                    }
                    What::Ours(w) => {
                        HELD.fetch_add(w.len() as u64, Relaxed);
                        let _ = state.whole.set(w);
                    }
                    What::Raw => {}
                }
                let _ = state.raw.set(raw);
            }
        } else {
            b.resize(1 << 20, 0);
            (0..(2 * HOLD).min(n)).step_by(b.len()).all(|k| { let m = ((n - k) as usize).min(b.len()); fs::read_whole(&a.file, &mut b[..m], at + k) });
        }
        COUNTS[8].fetch_add(n.min(2 * HOLD), Relaxed);
        COUNTS[11].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        state.state.store(READ, Release);
        let _l = DONE.0.lock();
        DONE.1.notify_all();
    }
}
/// What was made of a file: nothing, what is in it in the title's memory (where, how long), or in ours.
enum What {
    Raw,
    Placed(u64, u64),
    Ours(Vec<u8>),
}
/// What is in a resource packed by Oodle (its last twelve bytes say so); `Raw`: something else, or not as expected (then the title does it).
fn unpack(raw: &[u8], path: &str, work: &mut Vec<u8>) -> What {
    let Some((from, f)) = bpdata::resource::split(raw) else { return What::Raw };
    // (No more than Oodle's best: something else's last bytes may look like it.)
    if !f.is_oodle() || f.size() < from.len() / 2 || f.size() > from.len().saturating_mul(4096).min(256 << 20) || !crate::pcmenu::oodle::available() {
        return What::Raw;
    }
    let mut to = |at: u64| crate::pcmenu::oodle::decompress_to(from.as_ptr() as u64, from.len() as u64, at, f.size() as u64, 2, work) == Some(f.size() as u64);
    if let Some(h) = HELPER.get() {
        let at = (h.place)(path, f.desc);
        if at != 0 {
            if to(at) {
                return What::Placed(at, f.size() as u64);
            }
            (h.free)(at);
            return What::Raw;
        }
    }
    // (Room behind the end, as the title's own has. Always the careful way, 2: it isn't certain here that this is what it says.)
    let mut out = some_memory(f.size() + 0x1000);
    if !to(out.as_mut_ptr() as u64) {
        return What::Raw;
    }
    out.truncate(f.size());
    What::Ours(out)
}

/// Files opened, not found, reads, bytes, reads the title waited for itself; microseconds it waited; microseconds our threads read; files opened that were read ahead; bytes read
/// ahead; microseconds the title waited for a file just being read ahead; files unpacked ahead; microseconds the threads were at both.
static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
/// In words, since the last time; None: nothing was read. (And memory kept for more goes when nothing is loaded.)
pub fn status() -> Option<String> {
    let c = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    if c[0] == 0 {
        *SPARE.lock() = (Vec::new(), 0);
    }
    (c[2] > 0).then(|| format!("{} files opened ({} not there, {} read ahead; {:.0} MB ahead in all, {} unpacked, {:.0} ms of the threads', waited for {:.1} ms; {:.0} MB held), {} reads of {:.1} MB in all, {} of them waited for on the spot; the title waited {:.1} ms, reading took {:.1} ms", c[0], c[1], c[7], c[8] as f64 / 1e6, c[10], c[11] as f64 / 1e3, c[9] as f64 / 1e3, HELD.load(Relaxed) as f64 / 1e6, c[2], c[3] as f64 / 1e6, c[4], c[5] as f64 / 1e3, c[6] as f64 / 1e3))
}

fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("SOTC_FILE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| (std::thread::available_parallelism().map_or(4, |n| n.get()) / 2).clamp(2, 6)))
}

fn next_piece() -> Piece {
    let mut w = WORK.lock();
    loop {
        if let Some(p) = w[0].pop_front() {
            return p;
        }
        if let Some(p) = w[1].pop_front() {
            return p;
        }
        MORE.wait(&mut w);
    }
}
/// `SOTC_STARVE=<from>,<for>` (seconds), a test: what the game reads of its sounds' files comes so much too late, as from a disk that has other things to do.
fn starve(f: &Open) {
    static WHEN: OnceLock<Option<(f64, f64)>> = OnceLock::new();
    let Some((from, long)) = *WHEN.get_or_init(|| std::env::var("SOTC_STARVE").ok().and_then(|v| v.split_once(',').and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?))))) else { return };
    let now = crate::log::elapsed_ms() / 1e3;
    if f.path.contains(".sxd") && (from..from + long).contains(&now) {
        crate::info!("files: {} has to wait {:.1} s (SOTC_STARVE)", f.path, from + long - now);
        std::thread::sleep(std::time::Duration::from_secs_f64(from + long - now));
    }
}
fn read_on() {
    loop {
        let p = next_piece();
        starve(&p.file);
        let t = Instant::now();
        let r = if p.op.off.load(Relaxed) { Err(CANCELLED) } else { p.file.read(p.to, p.n, p.at) };
        match r {
            Ok(n) => {
                p.op.count.fetch_add(n as i64, Relaxed);
            }
            Err(e) => {
                let _ = p.op.error.compare_exchange(0, e, Relaxed, Relaxed);
            }
        }
        COUNTS[6].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        if p.op.left.fetch_sub(1, AcqRel) == 1 {
            let _l = DONE.0.lock();
            DONE.1.notify_all();
        }
    }
}

/// A new piece of work, already done if nothing of it is left.
fn begin(error: i32, count: i64) -> (i32, Arc<Op>) {
    let op = Arc::new(Op { error: AtomicI32::new(error), count: AtomicI64::new(count), ..Default::default() });
    let h = next_handle();
    OPS.lock().get_or_insert_default().insert(h, op.clone());
    (h, op)
}
fn op(h: i32) -> Option<Arc<Op>> {
    OPS.lock().as_ref()?.get(&h).cloned()
}

/// The threads that read.
fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        for k in 0..threads() {
            let _ = std::thread::Builder::new().name(format!("files {k}")).spawn(read_on);
        }
    });
}
/// Hands a read to the threads.
fn read_later(op: &Arc<Op>, file: &Arc<Open>, to: u64, n: usize, at: u64, hurry: bool) {
    start();
    COUNTS[2].fetch_add(1, Relaxed);
    COUNTS[3].fetch_add(n as u64, Relaxed);
    if file.at_hand() {
        let t = Instant::now();
        match file.read(to, n, at) {
            Ok(n) => op.count.store(n as i64, Relaxed),
            Err(e) => op.error.store(e, Relaxed),
        }
        COUNTS[6].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        return;
    }
    let pieces = n.div_ceil(PIECE).max(1);
    op.left.store(pieces as u32, Release);
    let mut w = WORK.lock();
    for k in 0..pieces {
        let from = k * PIECE;
        w[!hurry as usize].push_back(Piece { file: file.clone(), op: op.clone(), to: to + from as u64, n: (n - from).min(PIECE), at: at + from as u64 });
    }
    drop(w);
    if pieces > 1 {
        MORE.notify_all();
    } else {
        MORE.notify_one();
    }
}
fn wait(op: &Op) {
    if op.left.load(Acquire) == 0 {
        return;
    }
    let t = Instant::now();
    let mut l = DONE.0.lock();
    while op.left.load(Acquire) != 0 {
        DONE.1.wait(&mut l);
    }
    drop(l);
    COUNTS[5].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
}
/// A read the title waits for: small ones right here.
fn read_now(file: &Arc<Open>, to: u64, n: usize, at: u64) -> i64 {
    starve(file);
    COUNTS[4].fetch_add(1, Relaxed);
    if n <= PIECE {
        COUNTS[2].fetch_add(1, Relaxed);
        COUNTS[3].fetch_add(n as u64, Relaxed);
        let t = Instant::now();
        let r = file.read(to, n, at);
        COUNTS[5].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        return r.map_or_else(|e| e as i64, |n| n as i64);
    }
    let op = Arc::new(Op::default());
    read_later(&op, file, to, n, at, true);
    wait(&op);
    match op.error.load(Relaxed) {
        0 => op.count.load(Relaxed),
        e => e as i64,
    }
}
/// A read into several places, one behind the other in the file: each a pointer and a length.
fn read_into(h: i32, into: *const [u64; 2], n: u32, at: Option<i64>, hurry: bool) -> i32 {
    let Some(f) = opened(h) else { return begin(NO_HANDLE, 0).0 };
    // SAFETY: the title's own list.
    let l: Vec<[u64; 2]> = (0..n as usize).map(|k| unsafe { into.add(k).read_unaligned() }).collect();
    let all = l.iter().map(|b| b[1] as usize).sum::<usize>();
    let mut at = at.map_or_else(|| forward(&f, all), |a| a.max(0) as u64);
    let (i, op) = begin(0, 0);
    COUNTS[2].fetch_add(1, Relaxed);
    COUNTS[3].fetch_add(all as u64, Relaxed);
    op.left.store(l.len() as u32, Release);
    start();
    let mut w = WORK.lock();
    for b in &l {
        w[!hurry as usize].push_back(Piece { file: f.clone(), op: op.clone(), to: b[0], n: b[1] as usize, at });
        at += b[1];
    }
    drop(w);
    MORE.notify_all();
    i
}
/// How much of what is asked for there is, from where the file stands: that much further it stands then.
fn forward(f: &Open, n: usize) -> u64 {
    let end = f.size();
    let mut at = 0;
    let _ = f.at.fetch_update(AcqRel, Acquire, |p| {
        at = p;
        Some((p + n as i64).min(end.max(p)))
    });
    at as u64
}
/// (The first eight bytes of what the title says beside a request.)
fn hurry(attr: *const i64) -> bool {
    // SAFETY: the title's own structure, or none.
    !attr.is_null() && unsafe { attr.read_unaligned() } == HURRY
}

fn seek(f: &Open, to: i64, from: i32) -> i64 {
    let base = match from {
        0 => 0,
        1 => f.at.load(Acquire),
        2 => f.size(),
        _ => return NO_HANDLE as i64,
    };
    let at = (base + to).max(0);
    f.at.store(at, Release);
    at
}

sysv! {
    fn sceFiosInitialize(p: *const u8) -> i32 { 0 }
    fn sceFiosIOFilterPsarcDearchiver(a: u64, b: u64, c: u64) -> i32 { 0 }
    fn sceFiosIOFilterCache(a: u64, b: u64, c: u64) -> i32 { 0 }
    fn sceFiosIOFilterAdd(i: i32, f: u64, context: *const u8) -> i32 {
        // (The cache's settings name the archive at +0x20.)
        if f == sceFiosIOFilterCache as *const () as usize as u64 && !context.is_null() {
            let path = (context.add(0x20) as *const *const u8).read_unaligned();
            if !path.is_null() { hold(cstr(path)) }
        }
        0
    }
    fn sceFiosArchiveGetMountBufferSizeSync(attr: *const i64, path: *const u8, p: *const u32) -> i64 {
        // (Ours needs none of the title's memory; none at all is an error to it.)
        if fs::host_path_existing(cstr(path)).is_some() { 0x4000 } else { NOT_THERE as i64 }
    }
    fn sceFiosArchiveMountSync(attr: *const i64, out: *mut i32, path: *const u8, point: *const u8, buffer: u64, n: u64, p: *const u32) -> i32 {
        match mount(cstr(path), cstr(point)) {
            Ok(h) => { if !out.is_null() { *out = h } 0 }
            Err(e) => { crate::error!("files: {} can't be used: {e}", cstr(path)); NOT_ARCHIVE }
        }
    }
    fn sceFiosArchiveUnmountSync(attr: *const i64, h: i32) -> i32 {
        ARCHIVES.write().retain(|a| a.handle != h); 0
    }
    fn sceFiosFileExistsSync(attr: *const i64, path: *const u8) -> bool { exists(cstr(path)) }
    fn sceFiosFileGetSizeSync(attr: *const i64, path: *const u8) -> i64 { size_of(cstr(path)) }
    fn sceFiosStatSync(attr: *const i64, path: *const u8, out: *mut About) -> i32 {
        match about(cstr(path)) { Some(a) => { out.write_unaligned(a); 0 } None => NOT_THERE }
    }
    fn sceFiosFHStatSync(attr: *const i64, h: i32, out: *mut About) -> i32 {
        match opened(h).and_then(|f| about(&f.path)) { Some(a) => { out.write_unaligned(a); 0 } None => NO_HANDLE }
    }
    fn sceFiosFHOpenSync(attr: *const i64, out: *mut i32, path: *const u8, p: *const u32) -> i32 {
        match open(cstr(path), if p.is_null() { 1 } else { *p }) { Ok(h) => { *out = h; 0 } Err(e) => { *out = -1; e } }
    }
    fn sceFiosFHOpen(attr: *const i64, out: *mut i32, path: *const u8, p: *const u32) -> i32 {
        match open(cstr(path), if p.is_null() { 1 } else { *p }) { Ok(h) => { *out = h; begin(0, 0).0 } Err(e) => { *out = -1; begin(e, 0).0 } }
    }
    // (The C library's `open`: the last two say what a file it makes may be used for.)
    fn sceFiosFHOpenWithModeSync(attr: *const i64, out: *mut i32, path: *const u8, p: *const u32, a: u64, b: u64) -> i32 {
        match open(cstr(path), if p.is_null() { 1 } else { *p }) { Ok(h) => { *out = h; 0 } Err(e) => { *out = -1; e } }
    }
    fn sceFiosFHCloseSync(attr: *const i64, h: i32) -> i32 { close(h) }
    fn sceFiosFHClose(attr: *const i64, h: i32) -> i32 { begin(close(h), 0).0 }
    fn sceFiosIsValidHandle(h: i32) -> bool { opened(h).is_some() }
    fn sceFiosFHToFileno(h: i32) -> i32 { opened(h).map_or(-1, |f| match f.from { From::Disk(fd) => fd, _ => -1 }) }
    fn sceFiosFilenoToFH(fd: i32) -> i32 {
        // (One the kernel's calls opened: read and written on through its own number, which this closes with it.)
        let l = OPEN.lock();
        let there = l.as_ref().and_then(|l| l.iter().find(|(_, f)| matches!(f.from, From::Disk(n) if n == fd)).map(|(h, _)| *h));
        drop(l);
        if let Some(h) = there { return h }
        if fs::vfs_lseek(fd, 0, 1) < 0 { return 0 }
        let h = next_handle();
        OPEN.lock().get_or_insert_default().insert(h, Arc::new(Open { from: From::Disk(fd), long: 0, at: AtomicI64::new(fs::vfs_lseek(fd, 0, 1)), path: format!("number {fd}"), ahead: None, loader: false }));
        h
    }
    /// `+mfO27a-bEY`: its name isn't known. The C library calls it for a number it has made a file of (above) when it can't use that after all: forgotten, not closed.
    fn sceFiosForgetFH(h: i32) -> i32 {
        if let Some(f) = OPEN.lock().get_or_insert_default().remove(&h) { std::mem::forget(f) }
        0
    }
    fn sceFiosDeleteSync(attr: *const i64, path: *const u8) -> i32 { if fs::vfs_unlink(cstr(path)) < 0 { NOT_THERE } else { 0 } }
    fn sceFiosFileDeleteSync(attr: *const i64, path: *const u8) -> i32 { if fs::vfs_unlink(cstr(path)) < 0 { NOT_THERE } else { 0 } }
    fn sceFiosRenameSync(attr: *const i64, from: *const u8, to: *const u8) -> i32 { if fs::vfs_rename(cstr(from), cstr(to)) < 0 { NOT_THERE } else { 0 } }
    fn sceFiosFHReadv(attr: *const i64, h: i32, into: *const [u64; 2], n: i32) -> i32 { read_into(h, into, n.max(0) as u32, None, hurry(attr)) }
    fn sceFiosFHPreadv(attr: *const i64, h: i32, into: *const [u64; 2], n: i32, at: i64) -> i32 { read_into(h, into, n.max(0) as u32, Some(at), hurry(attr)) }
    fn sceFiosFHGetSize(h: i32) -> i64 { opened(h).map_or(NO_HANDLE as i64, |f| f.size()) }
    fn sceFiosFHTell(h: i32) -> i64 { opened(h).map_or(NO_HANDLE as i64, |f| f.at.load(Acquire)) }
    fn sceFiosFHSeek(h: i32, to: i64, from: i32) -> i64 { opened(h).map_or(NO_HANDLE as i64, |f| seek(&f, to, from)) }
    fn sceFiosFHRead(attr: *const i64, h: i32, to: u64, n: i64) -> i32 {
        let Some(f) = opened(h) else { return begin(NO_HANDLE, 0).0 };
        let (i, op) = begin(0, 0);
        read_later(&op, &f, to, n.max(0) as usize, forward(&f, n.max(0) as usize), hurry(attr));
        i
    }
    fn sceFiosFHPread(attr: *const i64, h: i32, to: u64, n: i64, at: i64) -> i32 {
        let Some(f) = opened(h) else { return begin(NO_HANDLE, 0).0 };
        let (i, op) = begin(0, 0);
        read_later(&op, &f, to, n.max(0) as usize, at.max(0) as u64, hurry(attr));
        i
    }
    fn sceFiosFHReadSync(attr: *const i64, h: i32, to: u64, n: i64) -> i64 {
        let Some(f) = opened(h) else { return NO_HANDLE as i64 };
        let at = forward(&f, n.max(0) as usize);
        read_now(&f, to, n.max(0) as usize, at)
    }
    fn sceFiosFHPreadSync(attr: *const i64, h: i32, to: u64, n: i64, at: i64) -> i64 {
        opened(h).map_or(NO_HANDLE as i64, |f| read_now(&f, to, n.max(0) as usize, at.max(0) as u64))
    }
    fn sceFiosFHWriteSync(attr: *const i64, h: i32, from: *const u8, n: i64) -> i64 {
        let Some(f) = opened(h) else { return NO_HANDLE as i64 };
        let From::Disk(fd) = f.from else { return NO_HANDLE as i64 };
        let at = f.at.load(Acquire);
        match fs::pwrite_fd(fd, std::slice::from_raw_parts(from, n.max(0) as usize), Some(at as u64)) {
            Ok(n) => { f.at.store(at + n as i64, Release); n as i64 }
            Err(_) => NOT_THERE as i64,
        }
    }
    fn sceFiosFHTruncateSync(attr: *const i64, h: i32, n: i64) -> i32 {
        match opened(h).map(|f| match f.from { From::Disk(fd) => fs::ftruncate(fd, n.max(0) as u64), _ => NO_HANDLE }) { Some(r) => r, None => NO_HANDLE }
    }
    fn sceFiosFHSyncSync(attr: *const i64, h: i32) -> i32 { if opened(h).is_some() { 0 } else { NO_HANDLE } }
    fn sceFiosOpWait(h: i32) -> i32 { match op(h) { Some(o) => { wait(&o); o.error.load(Relaxed) } None => 0 } }
    fn sceFiosOpIsDone(h: i32) -> bool { op(h).is_none_or(|o| o.left.load(Acquire) == 0) }
    fn sceFiosOpGetError(h: i32) -> i32 { op(h).map_or(0, |o| o.error.load(Relaxed)) }
    fn sceFiosOpGetActualCount(h: i32) -> i64 { op(h).map_or(0, |o| o.count.load(Relaxed)) }
    fn sceFiosOpCancel(h: i32) { if let Some(o) = op(h) { o.off.store(true, Relaxed) } }
    fn sceFiosOpDelete(h: i32) { OPS.lock().get_or_insert_default().remove(&h); }
}

pub fn register(r: &mut Registry) {
    match how() {
        How::Sony => {}
        How::Both => both::register(r),
        How::Ours => {
            reg!(r, "libSceFios2", [
                sceFiosInitialize, sceFiosIOFilterPsarcDearchiver, sceFiosIOFilterCache, sceFiosIOFilterAdd, sceFiosArchiveGetMountBufferSizeSync, sceFiosArchiveMountSync,
                sceFiosArchiveUnmountSync, sceFiosFileExistsSync, sceFiosFileGetSizeSync, sceFiosStatSync, sceFiosFHStatSync, sceFiosFHOpenSync, sceFiosFHOpen, sceFiosFHCloseSync,
                sceFiosFHClose, sceFiosFHGetSize, sceFiosFHTell, sceFiosFHSeek, sceFiosFHRead, sceFiosFHPread, sceFiosFHReadSync, sceFiosFHPreadSync, sceFiosFHWriteSync,
                sceFiosFHTruncateSync, sceFiosFHSyncSync, sceFiosOpWait, sceFiosOpIsDone, sceFiosOpGetError, sceFiosOpGetActualCount, sceFiosOpCancel, sceFiosOpDelete,
                sceFiosFHOpenWithModeSync, sceFiosIsValidHandle, sceFiosFHToFileno, sceFiosFilenoToFH, sceFiosDeleteSync, sceFiosFileDeleteSync, sceFiosRenameSync, sceFiosFHReadv, sceFiosFHPreadv,
            ]);
            r.func_nid("libSceFios2", "+mfO27a-bEY", "sceFiosForgetFH", sceFiosForgetFH as *const () as usize as u64);
        }
    }
}

// --- Beside Sony's ---------------------------------------------------------------------------------------------------------------

/// `SOTC_FILES=both`: Sony's library answers the title, ours is asked the same, and the log says where they differ (`files: other than Sony's`).
mod both {
    use super::*;

    /// Sony's file numbers, and ours for the same.
    static OURS: Mutex<Option<HashMap<i32, i32>>> = Mutex::new(None);
    enum Asked {
        /// Where the title wants the number, the path, how.
        Open(u64, String, u32),
        /// Our number, where to, how much, from where.
        Read(i32, u64, usize, u64),
    }
    static ASKED: Mutex<Option<HashMap<i32, Asked>>> = Mutex::new(None);
    /// Compared, and differing.
    static TOLD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    fn compare<T: PartialEq + std::fmt::Debug>(what: &str, path: &str, sony: T, ours: T) {
        let n = TOLD[0].fetch_add(1, Relaxed);
        if sony != ours {
            if TOLD[1].fetch_add(1, Relaxed) < 200 {
                crate::warn!("files: other than Sony's: {what} '{path}': {sony:?}, ours {ours:?}");
            }
        } else if n % 20000 == 19999 {
            crate::info!("files: {} answers compared with Sony's, {} differ", n + 1, TOLD[1].load(Relaxed));
        }
    }
    fn path_of(h: i32) -> String {
        opened(h).map_or("?".into(), |f| f.path.clone())
    }
    fn ours(sony: i32) -> i32 {
        OURS.lock().get_or_insert_default().get(&sony).copied().unwrap_or(0)
    }
    /// What Sony's call gave where the title wanted it, and what our own read gives.
    fn bytes(h: i32, to: u64, n: usize, at: u64, came: i64) {
        let Some(f) = opened(h) else { return };
        let mut b = vec![0u8; n];
        let r = f.read(b.as_mut_ptr() as u64, n, at).map_or(-1, |n| n as i64);
        compare("bytes read of", &f.path, came, r);
        if came > 0 && came == r {
            // SAFETY: the title's own buffer, which Sony's library has just filled.
            let theirs = unsafe { std::slice::from_raw_parts(to as *const u8, came as usize) };
            compare("contents of", &f.path, None, theirs.iter().zip(&b).position(|(a, b)| a != b).map(|k| at + k as u64));
        }
    }

    macro_rules! sony {
        ($name:ident ( $( $a:expr => $t:ty ),* ) -> $r:ty) => {{
            static F: OnceLock<u64> = OnceLock::new();
            let f = *F.get_or_init(|| crate::loader::export("libSceFios2", stringify!($name)).unwrap_or_else(|| panic!("libSceFios2 has no {}", stringify!($name))));
            // SAFETY: Sony's own function of that name, called as the title does.
            unsafe { std::mem::transmute::<u64, unsafe extern "sysv64" fn($($t),*) -> $r>(f)($($a),*) }
        }};
    }

    sysv! {
        fn sceFiosArchiveMountSync(attr: *const i64, out: *mut i32, path: *const u8, point: *const u8, buffer: u64, n: u64, p: *const u32) -> i32 {
            let r = sony!(sceFiosArchiveMountSync(attr => *const i64, out => *mut i32, path => *const u8, point => *const u8, buffer => u64, n => u64, p => *const u32) -> i32);
            if let Err(e) = mount(cstr(path), cstr(point)) { crate::warn!("files: {}: {e}", cstr(path)) }
            r
        }
        fn sceFiosFileExistsSync(attr: *const i64, path: *const u8) -> bool {
            let r = sony!(sceFiosFileExistsSync(attr => *const i64, path => *const u8) -> bool);
            compare("exists", cstr(path), r, exists(cstr(path))); r
        }
        fn sceFiosFileGetSizeSync(attr: *const i64, path: *const u8) -> i64 {
            let r = sony!(sceFiosFileGetSizeSync(attr => *const i64, path => *const u8) -> i64);
            compare("size of", cstr(path), r.max(-1), size_of(cstr(path)).max(-1)); r
        }
        fn sceFiosStatSync(attr: *const i64, path: *const u8, out: *mut About) -> i32 {
            let r = sony!(sceFiosStatSync(attr => *const i64, path => *const u8, out => *mut About) -> i32);
            compare("about", cstr(path), (r == 0).then(|| out.read_unaligned()), about(cstr(path))); r
        }
        fn sceFiosFHStatSync(attr: *const i64, h: i32, out: *mut About) -> i32 {
            let r = sony!(sceFiosFHStatSync(attr => *const i64, h => i32, out => *mut About) -> i32);
            let p = path_of(ours(h));
            compare("about the open", &p, (r == 0).then(|| out.read_unaligned()), about(&p)); r
        }
        fn sceFiosFHOpenSync(attr: *const i64, out: *mut i32, path: *const u8, p: *const u32) -> i32 {
            let r = sony!(sceFiosFHOpenSync(attr => *const i64, out => *mut i32, path => *const u8, p => *const u32) -> i32);
            let how = if p.is_null() { 1 } else { *p };
            if how & 2 == 0 {
                let o = open(cstr(path), how);
                compare("open", cstr(path), r == 0, o.is_ok());
                if let (0, Ok(h)) = (r, o) { OURS.lock().get_or_insert_default().insert(*out, h); }
            }
            r
        }
        fn sceFiosFHOpen(attr: *const i64, out: *mut i32, path: *const u8, p: *const u32) -> i32 {
            let how = if p.is_null() { 1 } else { *p };
            let r = sony!(sceFiosFHOpen(attr => *const i64, out => *mut i32, path => *const u8, p => *const u32) -> i32);
            if how & 2 == 0 { ASKED.lock().get_or_insert_default().insert(r, Asked::Open(out as u64, cstr(path).to_string(), how)); }
            r
        }
        fn sceFiosOpWait(h: i32) -> i32 {
            let r = sony!(sceFiosOpWait(h => i32) -> i32);
            settled(h, r); r
        }
        fn sceFiosOpGetError(h: i32) -> i32 {
            let r = sony!(sceFiosOpGetError(h => i32) -> i32);
            settled(h, r); r
        }
        fn sceFiosOpGetActualCount(h: i32) -> i64 {
            let r = sony!(sceFiosOpGetActualCount(h => i32) -> i64);
            let a = { let mut l = ASKED.lock(); let l = l.get_or_insert_default(); if matches!(l.get(&h), Some(Asked::Read(..))) { l.remove(&h) } else { None } };
            if let Some(Asked::Read(f, to, n, at)) = a { bytes(f, to, n, at, r) }
            r
        }
        fn sceFiosFHCloseSync(attr: *const i64, h: i32) -> i32 {
            let o = OURS.lock().get_or_insert_default().remove(&h);
            if let Some(o) = o { close(o); }
            sony!(sceFiosFHCloseSync(attr => *const i64, h => i32) -> i32)
        }
        fn sceFiosFHClose(attr: *const i64, h: i32) -> i32 {
            let o = OURS.lock().get_or_insert_default().remove(&h);
            if let Some(o) = o { close(o); }
            sony!(sceFiosFHClose(attr => *const i64, h => i32) -> i32)
        }
        fn sceFiosFHGetSize(h: i32) -> i64 {
            let r = sony!(sceFiosFHGetSize(h => i32) -> i64);
            if let Some(f) = opened(ours(h)) { compare("size of the open", &f.path, r, f.size()) }
            r
        }
        fn sceFiosFHTell(h: i32) -> i64 {
            let r = sony!(sceFiosFHTell(h => i32) -> i64);
            if let Some(f) = opened(ours(h)) { compare("place in", &f.path, r, f.at.load(Acquire)) }
            r
        }
        fn sceFiosFHSeek(h: i32, to: i64, from: i32) -> i64 {
            let r = sony!(sceFiosFHSeek(h => i32, to => i64, from => i32) -> i64);
            if let Some(f) = opened(ours(h)) { compare("another place in", &f.path, r, seek(&f, to, from)) }
            r
        }
        fn sceFiosFHRead(attr: *const i64, h: i32, to: u64, n: i64) -> i32 {
            let r = sony!(sceFiosFHRead(attr => *const i64, h => i32, to => u64, n => i64) -> i32);
            if let Some(f) = opened(ours(h)) {
                let at = forward(&f, n as usize);
                ASKED.lock().get_or_insert_default().insert(r, Asked::Read(ours(h), to, n as usize, at));
            }
            r
        }
        fn sceFiosFHPread(attr: *const i64, h: i32, to: u64, n: i64, at: i64) -> i32 {
            let r = sony!(sceFiosFHPread(attr => *const i64, h => i32, to => u64, n => i64, at => i64) -> i32);
            if opened(ours(h)).is_some() { ASKED.lock().get_or_insert_default().insert(r, Asked::Read(ours(h), to, n as usize, at as u64)); }
            r
        }
        fn sceFiosFHReadSync(attr: *const i64, h: i32, to: u64, n: i64) -> i64 {
            let r = sony!(sceFiosFHReadSync(attr => *const i64, h => i32, to => u64, n => i64) -> i64);
            if let Some(f) = opened(ours(h)) { let at = forward(&f, n as usize); bytes(ours(h), to, n as usize, at, r) }
            r
        }
        fn sceFiosFHPreadSync(attr: *const i64, h: i32, to: u64, n: i64, at: i64) -> i64 {
            let r = sony!(sceFiosFHPreadSync(attr => *const i64, h => i32, to => u64, n => i64, at => i64) -> i64);
            bytes(ours(h), to, n as usize, at as u64, r);
            r
        }
        fn sceFiosOpDelete(h: i32) {
            ASKED.lock().get_or_insert_default().remove(&h);
            sony!(sceFiosOpDelete(h => i32) -> ())
        }
    }
    /// An open the title asked for is done: ours too, if it isn't yet.
    fn settled(h: i32, error: i32) {
        let a = { let mut l = ASKED.lock(); let l = l.get_or_insert_default(); if matches!(l.get(&h), Some(Asked::Open(..))) { l.remove(&h) } else { None } };
        if let Some(Asked::Open(out, path, how)) = a {
            let o = open(&path, how);
            compare("open", &path, error == 0, o.is_ok());
            // SAFETY: where the title wants the number: Sony's library has just written it.
            if let (0, Ok(n)) = (error, o) { OURS.lock().get_or_insert_default().insert(unsafe { *(out as *const i32) }, n); }
        }
    }

    pub fn register(r: &mut Registry) {
        reg!(r, "libSceFios2", [
            sceFiosArchiveMountSync, sceFiosFileExistsSync, sceFiosFileGetSizeSync, sceFiosStatSync, sceFiosFHStatSync, sceFiosFHOpenSync, sceFiosFHOpen, sceFiosOpWait, sceFiosOpGetError,
            sceFiosOpGetActualCount, sceFiosFHCloseSync, sceFiosFHClose, sceFiosFHGetSize, sceFiosFHTell, sceFiosFHSeek, sceFiosFHRead, sceFiosFHPread, sceFiosFHReadSync, sceFiosFHPreadSync,
            sceFiosOpDelete,
        ]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An archive as the title's are: a table, blocks stored as they are.
    fn archive(files: &[(&str, &[u8])]) -> Vec<u8> {
        const BLOCK: usize = 64;
        let names = files.iter().map(|f| f.0).collect::<Vec<_>>().join("\n").into_bytes();
        let all: Vec<([u8; 16], &[u8])> = std::iter::once(([0; 16], &names[..])).chain(files.iter().map(|f| (md5(f.0.as_bytes()), f.1))).collect();
        let (mut blocks, mut table, mut data) = (Vec::<u16>::new(), Vec::new(), Vec::new());
        for (k, d) in &all {
            table.extend_from_slice(k);
            table.extend_from_slice(&(blocks.len() as u32).to_be_bytes());
            table.extend_from_slice(&(d.len() as u64).to_be_bytes()[3..]);
            table.extend_from_slice(&(data.len() as u64).to_be_bytes()[3..]);
            blocks.extend(d.chunks(BLOCK).map(|c| if c.len() == BLOCK { 0 } else { c.len() as u16 }));
            data.extend_from_slice(d);
        }
        let long = (32 + table.len() + 2 * blocks.len()) as u64;
        for e in table.chunks_exact_mut(30) {
            let at = u64::from_be_bytes([0, 0, 0, e[25], e[26], e[27], e[28], e[29]]) + long;
            e[25..30].copy_from_slice(&at.to_be_bytes()[3..]);
        }
        let mut out = b"PSAR\0\x01\0\x04zlib".to_vec();
        for w in [long as u32, 30, all.len() as u32, BLOCK as u32, 0] {
            out.extend_from_slice(&w.to_be_bytes());
        }
        out.extend(table);
        blocks.iter().for_each(|b| out.extend_from_slice(&b.to_be_bytes()));
        out.extend(data);
        out
    }

    #[test]
    fn archives_over_a_folder() {
        let dir = std::env::temp_dir().join(format!("sotc-files-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("own")).unwrap();
        let long: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8).collect();
        std::fs::write(dir.join("a.psarc"), archive(&[("one/first.txt", b"the first"), ("one/both.txt", b"of the first archive")])).unwrap();
        std::fs::write(dir.join("b.psarc"), archive(&[("one/both.txt", b"of the second"), ("one/long.bin", &long)])).unwrap();
        std::fs::write(dir.join("own/plain.txt"), b"beside them").unwrap();
        fs::mount("/files-test", vec![dir.clone()], false);
        mount("/files-test/a.psarc", "/files-test/").unwrap();
        let second = mount("/files-test/b.psarc", "/files-test").unwrap();
        let read = |path: &str, at: u64, n: usize| -> Result<Vec<u8>, i32> {
            let f = opened(open(path, 1)?).unwrap();
            let mut b = vec![0u8; n];
            let n = f.read(b.as_mut_ptr() as u64, n, at)?;
            b.truncate(n);
            Ok(b)
        };
        // (Whatever the letters' size, and with a slash too many; the later archive's file hides the earlier one's.)
        assert_eq!(read("/files-test/ONE//First.txt", 0, 64).unwrap(), b"the first");
        assert_eq!(read("/files-test/one/both.txt", 7, 64).unwrap(), b"second");
        assert_eq!(read("/files-test/one/long.bin", 600, 300).unwrap(), long[600..900]);
        assert_eq!(read("/files-test/one/long.bin", 950, 300).unwrap(), long[950..]);
        assert_eq!((read("/files-test/one/long.bin", 2000, 8).unwrap().len(), read("/files-test/one/none.txt", 0, 8)), (0, Err(NOT_THERE)));
        assert_eq!(read("/files-test/own/plain.txt", 7, 4).unwrap(), b"them");
        assert!(exists("/files-test/one/long.bin") && !exists("/files-test/one") && size_of("/files-test/one/long.bin") == 1000 && size_of("/files-test/one/none.txt") < 0);
        // Its place in a file.
        let h = open("/files-test/one/long.bin", 1).unwrap();
        let f = opened(h).unwrap();
        assert_eq!((forward(&f, 400), forward(&f, 400), forward(&f, 400), f.at.load(Relaxed)), (0, 400, 800, 1000));
        assert_eq!((seek(&f, 100, 0), seek(&f, 50, 1), seek(&f, -10, 2)), (100, 150, 990));
        assert_eq!((close(h), close(h)), (0, NO_HANDLE));
        // Read by the threads, in pieces.
        let mut b = vec![0u8; 1000];
        let (i, o) = begin(0, 0);
        read_later(&o, &opened(open("/files-test/one/long.bin", 1).unwrap()).unwrap(), b.as_mut_ptr() as u64, 1000, 0, false);
        wait(&op(i).unwrap());
        assert_eq!((o.error.load(Relaxed), o.count.load(Relaxed), &b == &long), (0, 1000, true));
        // Without the second archive the first one's file is there again.
        ARCHIVES.write().retain(|a| a.handle != second);
        assert_eq!(read("/files-test/one/both.txt", 0, 64).unwrap(), b"of the first archive");
        ARCHIVES.write().clear();
        let _ = std::fs::remove_dir_all(dir);
    }
}
