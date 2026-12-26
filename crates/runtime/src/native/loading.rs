//! The game's loading, faster (`ENGINE.md`, "How the game loads").
//!
//! A thread of the engine's opens one file after the other and has up to ten read at a time, each by a job (`LoadFileInternal`). What has come is unpacked and made into an object
//! by another job, one at a time (`CreateResource`): the unpacker has one working memory for all, and objects are made in order. Unpacking is most of that, and needs no order. So
//! here the job that has read a file unpacks it as well, with a working memory of its own, and the one that makes the objects finds it done. (`SOTC_UNPACK_AHEAD=0`: as the engine
//! does it.)
//!
//! And what it reads is brought from the disk before: the engine's lists say what comes next (`look_ahead`), some hundred files on. Its four job threads wait for their reads, so by
//! itself it has three or four on their way, half a millisecond each on a busy disk: more than half of the time of a load. (`SOTC_READ_AHEAD=0`: not.) Those threads unpack it, too.
//!
//! The engine's loop is itself a job on one of its four threads. With everything there it does its small steps on the spot (`start`, `begin`) instead of handing each to another
//! thread and looking whether that is done.

use super::patch::{base, own, rd, wr};
use crate::hle::libs::files;
use parking_lot::{Mutex, RwLock};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::time::Instant;

own! {
    next(also): 0x146ea0, fn(u64, u64, u64), next;
    prepare(also): 0x14aee0, fn(u64, u64), prepare;
    start(also): 0x14b800, fn(u64) -> u64, start;
    read_file(also): 0x14b980, fn(u64), read_file;
    create(also): 0x147160, fn(u64, u64), create;
    let_go(also): 0x14ad40, fn(u64), let_go;
    effect(also): 0x102590, fn(u64, u64, u64) -> u64, effect;
}

/// The engine's memory: so many bytes, aligned so, of that kind; back; and its own unpacker (the way it is packed, from, how long, to, room).
const MEMORY: u64 = 0x12820;
const FREE: u64 = 0x170b0;
const UNPACK: u64 = 0x1aa2a0;
/// `JobSystem::BeginJobArray`.
const BEGIN: u64 = 0x35480;
/// `ParticleWorld::DestroyParticleSystem`: takes the pools kept for an effect of that name out of every world and takes them apart, then the effect's data (a null here: only the pools);
/// where in a list of pools (sorted by name) those of a name lie; the engine's lock and its opposite.
const DESTROY_EFFECT: u64 = 0xfdfd0;
const OF_NAME: u64 = 0x10b9a0;
const LOCK: u64 = 0x3b390;
const UNLOCK: u64 = 0x3b3c0;
/// How much room a resource needs unpacked, by the way it is packed.
const ROOM: u64 = 0x1aa260;
type Memory = extern "sysv64" fn(u64, u64, u32, u64) -> u64;
type Unpack = extern "sysv64" fn(u64, u64, u64, u64, u64) -> u64;

/// One of the engine's functions, as it is called.
fn engine<T: Copy>(at: u64) -> T {
    assert_eq!(size_of::<T>(), 8);
    let a = base() + at;
    // SAFETY: a function of the engine's at that place, of the type the caller names.
    unsafe { std::mem::transmute_copy(&a) }
}

/// What a loader's file was read ahead as.
static OURS_AHEAD: Mutex<Option<HashMap<u64, Arc<files::Ahead>>>> = Mutex::new(None);
fn ahead_of(loader: u64) -> Option<Arc<files::Ahead>> {
    OURS_AHEAD.lock().as_ref()?.get(&loader).cloned()
}
/// Whether small steps are made right where they come up instead of being handed to a job (`SOTC_LOAD_INLINE=0`: as the engine does it).
fn at_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_LOAD_INLINE").map_or(true, |v| v != "0"))
}

/// Unpacked and not yet asked for, by its loader: where, how long, how much room it takes.
static READY: Mutex<Option<HashMap<u64, (u64, u64, u64)>>> = Mutex::new(None);
/// How many bytes that may be in all: beyond it the engine's own way (its memory is the game's, sized for things as the PS4 loads them).
const MOST: u64 = 96 << 20;
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Files opened, read, unpacked ahead, made into objects; microseconds each took in all, those of the engine's own unpacking apart; bytes unpacked.
static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
fn count(i: usize, t: Instant) {
    let us = t.elapsed().as_micros() as u64;
    COUNTS[i].fetch_add(1, Relaxed);
    COUNTS[i + 1].fetch_add(us, Relaxed);
    super::hitches::LOADED[0].fetch_add(1, Relaxed);
    super::hitches::LOADED[1].fetch_add(us, Relaxed);
}
/// In words since the last time; None: nothing was loaded.
pub fn status() -> Option<String> {
    if by_kind() {
        if let Some(l) = again() {
            crate::info!("loading: {l}");
        }
    }
    let c = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    let ms = |i: usize| c[i] as f64 / 1e3;
    (c[0] + c[2] + c[6] > 0).then(|| {
        format!("{} opened ({:.0} ms), {} read ({:.0} ms, waiting among them), {} unpacked ahead ({:.0} ms) and {} in their turn ({:.0} ms), {:.0} MB in all; {} made into objects ({:.0} ms){}", c[0], ms(1), c[2], ms(3), c[4], ms(5), c[8], ms(9), WHOLE.swap(0, Relaxed) as f64 / 1e6, c[6], ms(7), if by_kind() { format!(": {}", kinds()) } else { String::new() })
    })
}
static WHOLE: AtomicU64 = AtomicU64::new(0);
/// The port's own part in the making of objects, microseconds: images made, pixels brought, programs, buffers.
static OURS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub fn ours(i: usize, t: Instant) {
    OURS[i].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
}
/// (`SOTC_LOADING=1`) How often each file was loaded in the last while, and how long it is.
static AGAIN: Mutex<Option<HashMap<String, (u32, u64)>>> = Mutex::new(None);
/// In words, every so often: files loaded more than once since the last time.
fn again() -> Option<String> {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut t = LAST.lock();
    if t.get_or_insert_with(Instant::now).elapsed().as_secs() < 20 {
        return None;
    }
    *t = Some(Instant::now());
    let l = AGAIN.lock().take()?;
    let more: Vec<_> = l.iter().filter(|(_, v)| v.0 > 1).collect();
    let (times, bytes) = more.iter().fold((0u64, 0u64), |a, (_, v)| (a.0 + v.0 as u64 - 1, a.1 + (v.0 as u64 - 1) * v.1));
    let mut top = more.clone();
    top.sort_by_key(|(_, v)| std::cmp::Reverse(v.0));
    Some(format!("in 20 s {} files loaded, {} of them more than once ({times} times too often, {:.0} MB); most often: {}", l.len(), more.len(), bytes as f64 / 1e6, top.iter().take(12).map(|(n, v)| format!("{} {} x {} KB", n.rsplit('/').next().unwrap_or("?"), v.0, v.1 >> 10)).collect::<Vec<_>>().join(", ")))
}
/// (`SOTC_LOADING=1`) What making an object took, by the kind of file: how many, microseconds, the longest.
static KINDS: Mutex<Option<HashMap<String, (u32, u64, u64)>>> = Mutex::new(None);
fn by_kind() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_LOADING").is_ok_and(|v| v == "1"))
}
/// Copies of what was unpacked ahead: bytes and nanoseconds, below 64 KiB, below 1 MiB, larger.
static COPIES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
fn kinds() -> String {
    let k = COPIES.each_ref().map(|c| c.swap(0, Relaxed) as f64);
    let k = format!("copies {:.0} MB in {:.0} ms, {:.0} in {:.0}, {:.0} in {:.0}; ", k[0] / 1e6, k[1] / 1e6, k[2] / 1e6, k[3] / 1e6, k[4] / 1e6, k[5] / 1e6);
    let mut l: Vec<_> = KINDS.lock().get_or_insert_default().drain().collect();
    l.sort_by_key(|k| std::cmp::Reverse(k.1.1));
    let o = OURS.each_ref().map(|o| o.swap(0, Relaxed) as f64 / 1e3);
    k + &format!("the port's part: images {:.0} ms, pixels {:.0}, programs {:.0}, buffers {:.0}; ", o[0], o[1], o[2], o[3])
        + &l.iter().take(12).map(|(k, v)| format!("{k} {} in {:.0} ms (longest {:.1})", v.0, v.1 as f64 / 1e3, v.2 as f64 / 1e3)).collect::<Vec<_>>().join(", ")
}

fn ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_UNPACK_AHEAD").map_or(true, |v| v != "0") && crate::pcmenu::oodle::available())
}

/// A new instance of an effect (`ParticleWorld::CreateInstance`: the world, whose effect, where). An effect's pool of particles is kept once the last of them has gone (the world's list at
/// +0x104B8, by name), with addresses inside the effect's data, but doesn't hold that data any more. If nobody else does, it goes: the loading thread takes it apart and the pools kept
/// for it with it, one thing a round, each round loading something as well. When the effect was wanted again before its turn had come, and loaded anew, the game took the kept pool
/// along with the addresses inside the old data; that was taken apart next, and the job that moves the particles read what was gone (0x14cf3f in 0x1051f0; runs 20261225-041343,
/// -042551, -043547, 20261226-054045, -060005: seconds after Wander had been put elsewhere, the PC busy). A pool kept for other data than the effect has now goes first.
extern "sysv64" fn effect(world: u64, whose: u64, how: u64) -> u64 {
    if let Some(name) = kept_for_old_data(world, whose) {
        let nothing = 0u64;
        engine::<extern "sysv64" fn(u64, u64)>(DESTROY_EFFECT)(&name as *const u64 as u64, &nothing as *const u64 as u64);
        crate::info!("loading: a pool of particles kept for data of its effect's that is being let go wasn't used again");
    }
    own::effect().map_or(0, |f| f(world, whose, how))
}
/// Where that effect's name stands, if a pool is kept for data it no longer has.
fn kept_for_old_data(world: u64, whose: u64) -> Option<u64> {
    #[repr(C)]
    struct Places(u64, u64);
    // SAFETY: the engine's world of particles and a resource it is told to show, on its main thread; the list of kept pools under the engine's own lock.
    unsafe {
        let resource: u64 = rd(whose + 0x28);
        // (Nothing kept: what a frame meets nearly always. The nameless resource has no name of its own.)
        if rd::<u64>(world + 0x104b8) == rd::<u64>(world + 0x104c0) || resource == 0 || rd::<u64>(resource + 0x78) == 0 {
            return None;
        }
        let name = resource + 0x70;
        let object: u64 = rd(resource + 0x20);
        // The data of the first emitter, as a pool made now would have it.
        let first = match object {
            0 => 0,
            o => {
                let l: u64 = rd(o + 0x60);
                l + 0x74 + rd::<i32>(l + 0x74) as i64 as u64
            }
        };
        let place = [c"particles".as_ptr() as u64, c"sotc".as_ptr() as u64, line!() as u64];
        engine::<extern "sysv64" fn(u64, u64)>(LOCK)(world + 0x10558, place.as_ptr() as u64);
        let at = engine::<extern "sysv64" fn(u64, u64, u64) -> Places>(OF_NAME)(rd(world + 0x104b8), rd(world + 0x104c0), name);
        let old = (at.0..at.1).step_by(0x30).any(|e| {
            let pool: u64 = rd(e + 0x28);
            rd::<u32>(pool + 0x68) > 0 && rd::<u64>(rd::<u64>(pool + 0x170) + 0x10) != first
        });
        engine::<extern "sysv64" fn(u64)>(UNLOCK)(world + 0x10558);
        old.then_some(name)
    }
}

/// The next resource to load has been picked, on the engine's loading thread.
extern "sysv64" fn next(factory: u64, resource: u64, loader: u64) {
    if by_kind() {
        URGENCY.store(unsafe { rd::<u32>(resource + 0xF4) } as u64, Relaxed);
    }
    if AHEAD_OF.load(Relaxed) > 0 {
        look_ahead(factory);
    }
    if let Some(f) = own::next() {
        f(factory, resource, loader);
    }
}
/// How many places of the engine's lists are to be on their way before it opens them.
static AHEAD_OF: AtomicU64 = AtomicU64::new(96);

/// Which memory resources lie in and what they are, by the end of their names: as the engine's own kinds say, seen at the first of each.
static KINDS_OF: RwLock<Option<HashMap<String, (u32, u8)>>> = RwLock::new(None);
fn learn(loader: u64, kind: u64) {
    if kind == 0 {
        return;
    }
    // SAFETY: the engine's loader and kind, just used by its own function.
    let (name, place, may) = unsafe { (crate::hle::cstr(rd::<u64>(rd::<u64>(loader) + 0x78) as *const u8), rd::<u32>(kind + 0x54), rd::<u8>(kind + 0x70)) };
    let Some(end) = name.rsplit('.').next() else { return };
    if KINDS_OF.read().as_ref().is_some_and(|k| k.contains_key(end)) {
        return;
    }
    KINDS_OF.write().get_or_insert_default().insert(end.to_string(), (place, may));
}
/// Room in the game's memory for what is in a resource read ahead, as the making of the object would ask for it.
fn place(path: &str, how: u32) -> u64 {
    let end = path.rsplit('.').next().unwrap_or("");
    let Some((place, may)) = KINDS_OF.read().as_ref().and_then(|k| k.get(end).copied()) else { return 0 };
    if may & 8 == 0 {
        return 0;
    }
    let room = engine::<extern "sysv64" fn(u64) -> u64>(ROOM)(&how as *const u32 as u64);
    engine::<Memory>(MEMORY)(room, 1, place, 0)
}
fn free(at: u64) {
    engine::<extern "sysv64" fn(u64)>(FREE)(at);
}

/// What was looked at in this load: each once, with all it needs. (Since when: after a pause it is another load.)
static SEEN: Mutex<Option<(Instant, HashSet<u64>)>> = Mutex::new(None);
/// (For the log) How urgent the resource is that was picked last.
static URGENCY: AtomicU64 = AtomicU64::new(0);

/// What the engine will load next, by its own lists, asked of the disk now. The factory: ten lists by how urgent (0x28 bytes each from +0xF0 on, the head's +0x10 the first one),
/// behind the lock at +0x58. A resource: +0 itself (it hangs in its list by its first words, +0x10 the next one), +0x20 the object once it is made, +0x78 its name, +0xA8 to
/// +0xB0 what it needs first (16 bytes each), +0xF0 how far it is.
fn look_ahead(factory: u64) {
    use crate::hle::kernel::sync;
    static TURN: AtomicU64 = AtomicU64::new(0);
    // (A walk goes over the beginning of the list again: not at every file.)
    if TURN.fetch_add(1, Relaxed) % 8 != 0 {
        return;
    }
    let mut seen = SEEN.lock();
    let seen = seen.get_or_insert_with(|| (Instant::now(), HashSet::new()));
    if seen.0.elapsed().as_secs_f32() > 0.5 || seen.1.len() > 200_000 {
        seen.1.clear();
    }
    seen.0 = Instant::now();
    let seen = &mut seen.1;
    // (Enough to go on with: a level needs thousands at once.)
    if files::waiting() > 1000 {
        return;
    }
    // The first so many places of the lists are to be covered: by what was asked for before, or now. (And so many looked at anew at most, whatever they are.)
    let (mut left, mut looks) = (AHEAD_OF.load(Relaxed) as usize, 4096usize);
    let lock = (factory + 0x58) as *mut u64;
    // SAFETY: the engine's own lock and lists, on the thread that takes things out of them.
    unsafe {
        if sync::scePthreadMutexLock(lock) != 0 {
            return;
        }
        // (The first, textures' larger parts, is served in between all but the most urgent: some of it always.)
        for (k, some) in [(0, 32usize)].into_iter().chain((1..10).map(|k| (k, usize::MAX))).chain([(0, usize::MAX)]) {
            let head = factory + 0xF0 + 0x28 * k;
            let mut n: u64 = rd(head + 0x10);
            let mut some = some;
            while n != head && n != 0 && left > 0 && looks > 0 && some > 0 {
                some -= 1;
                let r: u64 = rd(n);
                if !seen.contains(&r) {
                    want(r, 0, &mut left, &mut looks, seen);
                }
                left = left.saturating_sub(1);
                n = rd(n + 0x10);
            }
        }
        sync::scePthreadMutexUnlock(lock);
    }
}
/// A resource's file, and first those it needs.
///
/// # Safety
/// As `look_ahead`.
unsafe fn want(resource: u64, deep: u32, left: &mut usize, looks: &mut usize, seen: &mut HashSet<u64>) {
    // SAFETY: the caller's word.
    unsafe {
        if resource == 0 || !seen.insert(resource) {
            return;
        }
        *looks = looks.saturating_sub(1);
        if rd::<u64>(resource + 0x20) != 0 || rd::<u32>(resource + 0xF0) >= 2 {
            return;
        }
        // (Once begun, all it needs is asked for, even if that is some more than wanted: it is not looked at again.)
        let (mut d, end) = (rd::<u64>(resource + 0xA8), rd::<u64>(resource + 0xB0));
        while d < end && deep < 8 {
            want(rd(d), deep + 1, left, looks, seen);
            d += 16;
        }
        let name = rd::<u64>(resource + 0x78);
        if name == 0 {
            return;
        }
        let name = crate::hle::cstr(name as *const u8);
        let path = name.strip_prefix('$').map_or_else(|| name.to_string(), |n| format!("/app0{n}"));
        // (Programs are in files of another name: those of the finished game.)
        let path = path.strip_suffix(".csdr").map_or(path.clone(), |p| format!("{p}_shipping.csdr"));
        *left = left.saturating_sub(crate::hle::libs::files::soon(&path) as usize);
    }
}

extern "sysv64" fn prepare(loader: u64, kind: u64) {
    let t = Instant::now();
    files::last_ahead();
    files::for_loader(true);
    if let Some(f) = own::prepare() {
        f(loader, kind);
    }
    files::for_loader(false);
    learn(loader, kind);
    let a = files::last_ahead();
    if by_kind() {
        // SAFETY: the engine's loader: its resource's name, how long the file is.
        let (name, n) = unsafe { (crate::hle::cstr(rd::<u64>(rd::<u64>(loader) + 0x78) as *const u8), rd::<u64>(loader + 0x78)) };
        let mut l = AGAIN.lock();
        let v = l.get_or_insert_default().entry(name.to_string()).or_default();
        v.0 += 1;
        v.1 = n;
    }
    if by_kind() && a.is_none() {
        // (Which weren't ahead, one of fifty: was it looked at, how many were under way?)
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Relaxed) % 50 == 0 {
            let r: u64 = unsafe { rd(loader) };
            crate::info!("loading: not ahead: {} (urgency {}, looked at {}, {} asked for)", unsafe { crate::hle::cstr(rd::<u64>(r + 0x78) as *const u8) }, URGENCY.load(Relaxed), SEEN.lock().as_ref().is_some_and(|s| s.1.contains(&r)), files::waiting());
        }
    }
    if let Some(a) = a {
        OURS_AHEAD.lock().get_or_insert_default().insert(loader, a);
    }
    count(0, t);
    if by_kind() {
        // SAFETY: the engine's loader, just prepared: the resource's name, and the path its file was found by.
        let (name, path) = unsafe { (crate::hle::cstr(rd::<u64>(rd::<u64>(loader) + 0x78) as *const u8), rd::<u64>(loader + 0xA8)) };
        let path = if path == 0 { "" } else { unsafe { crate::hle::cstr(path as *const u8) } };
        static SEEN: Mutex<Option<HashMap<String, u32>>> = Mutex::new(None);
        let mut s = SEEN.lock();
        let n = s.get_or_insert_default().entry(name.rsplit('.').next().unwrap_or("?").to_string()).or_default();
        *n += 1;
        if *n <= 2 {
            crate::info!("loading: '{name}' from '{path}'");
        }
    }
}
/// A file's reading is to be handed to a job. What is there already is taken over on the spot: that is a copy, and waking somebody takes longer. (Its fields: +8 its kind, +0x20 1:
/// the file is open; +0xD0 what is waited for.)
extern "sysv64" fn start(loader: u64) -> u64 {
    if at_once() && ahead_of(loader).is_some_and(|a| a.there()) {
        // SAFETY: the engine's loader; nobody else has it now.
        unsafe {
            if rd::<u64>(loader + 8) == 0 || rd::<u32>(loader + 0x20) != 1 {
                return 0;
            }
            wr(loader + 0xD0, 0u64);
        }
        read_file(loader);
        return 1;
    }
    own::start().map_or(0, |f| f(loader))
}
extern "sysv64" fn read_file(loader: u64) {
    let t = Instant::now();
    if let Some(f) = own::read_file() {
        f(loader);
    }
    count(2, t);
    if ahead() && ahead_of(loader).is_none_or(|a| a.unpacked().is_none() && a.placed().is_none()) {
        unpack(loader);
    }
}
/// The loading loop hands the making of an object to a job, waits for nothing meanwhile, and looks again and again whether it is done. Here it is made right there: the loop is a job
/// itself, one of four threads', and what it would do meanwhile, starting to read more files, others do ahead. (The job's description: +0x28 the factory, +0x48 the loader, +0x58
/// what counts it.)
extern "sysv64" fn begin(system: u64, job: u64, n: u32, x: u64, place: u64, y: u32, z: u32) {
    if !at_once() {
        return engine::<extern "sysv64" fn(u64, u64, u32, u64, u64, u32, u32)>(BEGIN)(system, job, n, x, place, y, z);
    }
    // SAFETY: the description the loop has just written, on its stack.
    unsafe {
        create(rd(job + 0x28), rd(job + 0x48));
        (*(rd::<u64>(job + 0x58) as *const AtomicU64)).store(0, Release);
    }
}
extern "sysv64" fn create(factory: u64, loader: u64) {
    // SAFETY: the engine's loader (its resource first, whose +0x78 is its name).
    // SAFETY: the engine's loader, whose file is there.
    let raw: u64 = unsafe { rd(loader + 0x90) };
    let a = ahead_of(loader).filter(|a| a.made().is_some());
    if let Some(a) = &a {
        LIES_AT.lock().get_or_insert_default().insert(raw, a.clone());
    }
    let name = by_kind().then(|| unsafe { crate::hle::cstr(rd::<u64>(rd::<u64>(loader) + 0x78) as *const u8) }.rsplit('.').next().unwrap_or("?").to_string());
    if a.is_none() {
        // SAFETY: as above.
        let n = unsafe { crate::hle::cstr(rd::<u64>(rd::<u64>(loader) + 0x78) as *const u8) };
        if n.ends_with(".csdr") {
            NAMED.lock().get_or_insert_default().insert(raw, n.to_string());
        }
    }
    let t = Instant::now();
    if let Some(f) = own::create() {
        f(factory, loader);
    }
    if a.is_none() {
        NAMED.lock().get_or_insert_default().remove(&raw);
    }
    if let Some(a) = a {
        LIES_AT.lock().get_or_insert_default().retain(|_, x| !Arc::ptr_eq(x, &a));
    }
    count(6, t);
    if let Some(n) = name {
        let us = t.elapsed().as_micros() as u64;
        let mut k = KINDS.lock();
        let v = k.get_or_insert_default().entry(n).or_default();
        (v.0, v.1, v.2) = (v.0 + 1, v.1 + us, v.2.max(us));
    }
}
/// What the resources being made were read ahead as, by where their data lies. (Not by thread: a job that waits may go on on another.)
static LIES_AT: Mutex<Option<HashMap<u64, Arc<files::Ahead>>>> = Mutex::new(None);
type Programs = (usize, Vec<Option<&'static gnm::programs::Program>>);
/// While a file is read ahead: one of programs is taken apart then, and its programs are known (and their translation begins).
fn made_ahead(path: &str, d: &[u8]) -> Option<files::Made> {
    path.ends_with(".csdr").then(|| Box::new((d.len(), super::core().programs.load(path, d))) as files::Made)
}
/// The name of the file of programs that is being made into an object, by where it lies: of one that wasn't read ahead.
pub fn programs_file(at: u64) -> Option<String> {
    NAMED.lock().as_mut()?.remove(&at)
}
static NAMED: Mutex<Option<HashMap<u64, String>>> = Mutex::new(None);
/// The programs of the file that is being made into an object, by where it lies and how long it is, if they were read ahead.
pub fn programs_ahead(at: u64, n: u64) -> Option<Vec<Option<&'static gnm::programs::Program>>> {
    let a = LIES_AT.lock().as_mut()?.remove(&at)?;
    a.made().and_then(|m| m.downcast_ref::<Programs>()).filter(|p| p.0 as u64 == n).map(|p| p.1.clone())
}

/// A loader is set back for its next file, or for good: what nobody asked for goes with it.
extern "sysv64" fn let_go(loader: u64) {
    if let Some(r) = taken(loader) {
        engine::<extern "sysv64" fn(u64)>(FREE)(r.0);
    }
    let a = OURS_AHEAD.lock().get_or_insert_default().remove(&loader);
    drop(a);
    if let Some(f) = own::let_go() {
        f(loader);
    }
}
fn taken(loader: u64) -> Option<(u64, u64, u64)> {
    let r = READY.lock().as_mut()?.remove(&loader)?;
    WAITING.fetch_sub(r.2, Relaxed);
    Some(r)
}

/// What a loader has read, unpacked. (Its fields: +8 its kind of resource, whose +0x54 says which memory such things lie in and +0x70, 8: that they may be packed; +0x80 how long
/// the data is and +0x90 where; +0x9C an error; +0xF0 how it is packed, three bits, and how long it is unpacked.)
fn unpack(loader: u64) {
    // SAFETY: the engine's loader, whose file its own function has just read; nobody else has it until this job is over.
    let (kind, n, from, error, how) = unsafe { (rd::<u64>(loader + 8), rd::<u64>(loader + 0x80), rd::<u64>(loader + 0x90), rd::<u32>(loader + 0x9C), rd::<u32>(loader + 0xF0)) };
    let (way, long) = (how >> 29, (how & 0x1FFF_FFFF) as u64);
    // (1 is another packer, rare; 0: not packed.)
    if kind == 0 || n == 0 || from == 0 || error != 0 || !(2..=5).contains(&way) || long == 0 {
        return;
    }
    // SAFETY: as above.
    let (place, may) = unsafe { (rd::<u32>(kind + 0x54), rd::<u8>(kind + 0x70)) };
    if may & 8 == 0 {
        return;
    }
    let room = engine::<extern "sysv64" fn(u64) -> u64>(ROOM)(loader + 0xF0);
    if WAITING.fetch_add(room, Relaxed) + room > MOST {
        WAITING.fetch_sub(room, Relaxed);
        return;
    }
    let to = engine::<Memory>(MEMORY)(room, 1, place, 0);
    if to == 0 {
        WAITING.fetch_sub(room, Relaxed);
        return;
    }
    let t = Instant::now();
    thread_local!(static ROOM_TO_WORK: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) });
    let got = copied(from, n, to, long).or_else(|| ROOM_TO_WORK.with_borrow_mut(|w| crate::pcmenu::oodle::decompress_to(from, n, to, long, way, w)));
    if got != Some(long) {
        // (Then the engine tries it itself, and says what is wrong.)
        WAITING.fetch_sub(room, Relaxed);
        engine::<extern "sysv64" fn(u64)>(FREE)(to);
        return;
    }
    count(4, t);
    WHOLE.fetch_add(long, Relaxed);
    READY.lock().get_or_insert_default().insert(loader, (to, long, room));
}

/// A file of the port's own, which only has to be copied to where the engine wants it (`bpdata::resource::ours`); how much that was.
fn copied(from: u64, n: u64, to: u64, room: u64) -> Option<u64> {
    // SAFETY: what the engine has read of a file, n bytes; and as much room for what is in it as its last word says.
    unsafe {
        let d = bpdata::resource::own_payload(std::slice::from_raw_parts(from as *const u8, n as usize)).filter(|d| d.len() as u64 <= room)?;
        std::ptr::copy_nonoverlapping(d.as_ptr(), to as *mut u8, d.len());
        Some(d.len() as u64)
    }
}

/// The making of an object asks for memory to unpack into: there it is already.
extern "sysv64" fn memory_for(n: u64, align: u64, place: u32, x: u64, loader: u64) -> u64 {
    if let Some(p) = ahead_of(loader).and_then(|a| a.placed()) {
        return p.0;
    }
    match READY.lock().as_ref().and_then(|r| r.get(&loader)) {
        Some(r) => r.0,
        None => engine::<Memory>(MEMORY)(n, align, place, x),
    }
}
/// And to unpack.
extern "sysv64" fn unpacked(how: u64, from: u64, n: u64, to: u64, room: u64, loader: u64) -> u64 {
    if let Some(r) = taken(loader) {
        return r.1;
    }
    let t = Instant::now();
    // SAFETY: the engine's word of how it is packed, and the room it has just made for what is in it.
    let long = unsafe { rd::<u32>(how) } as u64 & 0x1FFF_FFFF;
    if let Some(a) = ahead_of(loader) {
        if let Some((at, n)) = a.placed().filter(|p| p.0 == to) {
            a.take_placed();
            if a.made().is_some() {
                LIES_AT.lock().get_or_insert_default().insert(at, a.clone());
            }
            WHOLE.fetch_add(n, Relaxed);
            if checked() {
                compare(how, a.raw().as_ptr() as u64, a.raw().len() as u64 - 12, room, unsafe { std::slice::from_raw_parts(at as *const u8, n as usize) });
            }
            return n;
        }
        if let Some(b) = a.unpacked().filter(|b| b.len() as u64 == long && long <= room) {
            crate::hle::kernel::fs::copy_to_guest(unsafe { std::slice::from_raw_parts_mut(to as *mut u8, b.len()) }, b);
            count(4, t);
            if a.made().is_some() {
                LIES_AT.lock().get_or_insert_default().insert(to, a.clone());
            }
            if by_kind() {
                let k = match b.len() { 0..=0xFFFF => 0, 0x1_0000..=0xF_FFFF => 1, _ => 2 };
                COPIES[2 * k].fetch_add(b.len() as u64, Relaxed);
                COPIES[2 * k + 1].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            }
            WHOLE.fetch_add(long, Relaxed);
            if checked() && a.raw().len() as u64 >= n {
                compare(how, a.raw().as_ptr() as u64, n, room, b);
            }
            return long;
        }
    }
    let got = copied(from, n, to, long.min(room)).unwrap_or_else(|| engine::<Unpack>(UNPACK)(how, from, n, to, room));
    count(8, t);
    WHOLE.fetch_add(got, Relaxed);
    got
}

/// (`SOTC_UNPACK_AHEAD=check`) What was unpacked ahead against what the engine's own unpacker makes of it.
fn checked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_UNPACK_AHEAD").is_ok_and(|v| v == "check"))
}
fn compare(how: u64, from: u64, n: u64, room: u64, ours: &[u8]) {
    static SAME: AtomicU64 = AtomicU64::new(0);
    let mut own = vec![0u8; room as usize + 0x1000];
    let got = engine::<Unpack>(UNPACK)(how, from, n, own.as_mut_ptr() as u64, room);
    if got != ours.len() as u64 || own[..ours.len()] != *ours {
        crate::error!("loading: unpacked ahead otherwise than the engine does: {} bytes, the engine {got}", ours.len());
    } else if SAME.fetch_add(1, Relaxed) % 5000 == 4999 {
        crate::info!("loading: {} files unpacked ahead as the engine does", SAME.load(Relaxed));
    }
}

/// The two calls in the making of an object, each through a few bytes that say whose (the loader is in r15 there).
pub fn install(p: &mut crate::patch::Patcher) -> usize {
    let _ = files::HELPER.set(files::Helper { make: made_ahead, place, free });
    if let Some(k) = std::env::var("SOTC_READ_AHEAD").ok().and_then(|v| v.parse().ok()) {
        AHEAD_OF.store(k, Relaxed);
    }
    if crate::hle::libs::files::how() != crate::hle::libs::files::How::Ours {
        AHEAD_OF.store(0, Relaxed);
    }
    let mut n = 0;
    // (And the loop's call for the making: nothing more to say there.)
    for (at, was, extra, ours) in [
        (0x14723cusize, MEMORY, &[0x4Du8, 0x89, 0xF8][..], memory_for as *const () as u64),
        (0x147257, UNPACK, &[0x4D, 0x89, 0xF9], unpacked as *const () as u64),
        (0x148d01, BEGIN, &[], begin as *const () as u64),
    ] {
        // `call` to where it was, as expected.
        let rel = was as i64 - (at as i64 + 5);
        let mut own = vec![0xE8u8];
        own.extend((rel as i32).to_le_bytes());
        if p.image.get(at..at + 5) != Some(&own[..]) {
            crate::warn!("native: loading: +{at:#x} is not as expected: the engine unpacks in its turn");
            continue;
        }
        // mov r8 or r9, r15; jmp [rip]
        let mut hop = extra.to_vec();
        hop.extend([0xFF, 0x25, 0, 0, 0, 0]);
        hop.extend(ours.to_le_bytes());
        let Some(hop) = p.emit_trampoline(&hop) else { continue };
        let rel = hop as i64 - (p.base as i64 + at as i64 + 5);
        p.image[at + 1..at + 5].copy_from_slice(&(rel as i32).to_le_bytes());
        n += 1;
    }
    n
}
