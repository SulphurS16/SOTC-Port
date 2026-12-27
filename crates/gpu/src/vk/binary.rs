//! Compiled pipelines kept by the port itself (VK_KHR_pipeline_binary).
//!
//! Until 2026-12-24 the driver's own cache was relied on (an earlier form of this lay here, switched off). NVIDIA's holds about a gigabyte for all Vulkan programs of a PC together: once
//! others had filled it, a start compiled again what had been compiled long ago. And every program of the game had to be translated or its translation read, a module and a pipeline
//! made of it at each start, 14,000 of them, to be ready for whatever comes: 1 to 2 GB of the PC's memory and some seconds.
//! Here each pipeline made is asked for its binaries, which go into a file of ours (`native-binaries.bin` in the port's cache folder) at once; the next time the same pipeline is wanted it is made
//! from them, without compiling, in one or two milliseconds; what nobody draws with stays on the disk. A pipeline is looked for by a number of the port's own first (`ours`: what program,
//! translated how, for what state), without its words.
//!
//! Two files. The data of all binaries, one after another (`native-binaries.bin`); and what lies where (`.list`, read whole at the start, in
//! milliseconds): "PIPESET4", which driver and card (its size, 32 bytes at most: `identity`), then records, each beginning with its kind (u32):
//! 1, a binary: its key (its size, 32 bytes at most), where its data lies, how long it is, a sum of it (u64 each); 2, a pipeline: its key, how many
//! binaries, the key of each; 3, a pipeline nobody asks for any more: its key; 4, a pipeline's key and the port's own number for it; 5, which version of the port's translator what follows
//! is from. Another driver starts both anew. A binary several pipelines name is held once, given to the driver once and kept. The
//! data is written before what names it, and what doesn't fit its sum (the PC lost its power) counts as not there.
//!
//! (From another port by way of another port, `docs/PROVENANCE.md`; what follows was found there.)
//!
//! **NVIDIA's dictionary** (`plain`). NVIDIA's driver packs programs of more than ~64 KiB with a dictionary (zstd's, 2 MiB), which it hands out as a
//! binary beside each, always under the same key ("_NVDICT_" in it). But its content isn't always the same: three different ones within an hour,
//! another for another program's name (2026-12-22). A driver that has made itself another one meanwhile takes no notice of ours, can't unpack what
//! was packed with it, and refuses the pipelines (VK_PIPELINE_COMPILE_REQUIRED): all 1,036 were compiled again, a minute on twelve threads. So a
//! program is unpacked with the dictionary it came with and packed again without one, as the driver itself does with smaller programs, and
//! the dictionary isn't kept. Tried under a program's name the driver had never seen: every pipeline made from the store, 1.8 ms each.
//!
//! (The extension's own mark of the driver, its global key, isn't asked for: NVIDIA's 621.40 comes back from that call with the lower half of rdi
//! zeroed, a register it has to leave as it was (2026-12-22, looked at register by register): a crash wherever the compiler keeps something there.)

use ash::vk;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::c_void;
use std::io::{Seek, SeekFrom, Write};

pub(crate) const NAME: &std::ffi::CStr = c"VK_KHR_pipeline_binary";
pub(crate) const FEATURES: i32 = 1000483000;
const CREATE_INFO: i32 = 1000483001;
const INFO: i32 = 1000483002;
const KEY: i32 = 1000483003;
const RELEASE: i32 = 1000483005;
const DATA_INFO: i32 = 1000483006;
const PIPELINE_CREATE_INFO: i32 = 1000483007;
const HANDLES: i32 = 1000483009;
/// VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR.
pub(crate) const CAPTURE: u64 = 0x8000_0000;
const MAGIC: &[u8; 8] = b"PIPESET4";
/// The kinds of records.
const BINARY: u32 = 1;
const PIPELINE: u32 = 2;
/// A pipeline that isn't wanted any more (`prune`).
const GONE: u32 = 3;
/// The port's own number for a pipeline.
const OURS: u32 = 4;
/// The port's version from here on (`version`): 0 begun, 1 with the older ones that nobody asked for left out.
const MARK: u32 = 5;

type Handle = u64;

/// Why there is no pipeline out of its kept form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unkept {
    /// None is kept by that name.
    Nothing,
    /// The driver didn't take it.
    Refused,
}

thread_local!(static COMPILED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });
/// How many pipelines and parts this thread has had compiled so far, not found kept: who asks before and after knows whether what it made was there.
pub fn compiled_here() -> u32 {
    COMPILED.with(|c| c.get())
}

/// (A part that says there is no pixel program has nothing to compile, and nothing to keep: every start makes it anew.)
fn compiled(programs: [u64; 2]) {
    COMPILED.with(|c| c.set(c.get() + (programs != [0; 2]) as u32));
}

/// The programs being compiled in pipelines right now, by the numbers of their words.
///
/// NVIDIA's driver (621.40) takes no kept pipeline while a program of it is being compiled in another one (VK_PIPELINE_COMPILE_REQUIRED), and takes it a moment later. So who is refused
/// looks here whether that was so, waits, and asks again, instead of compiling it anew in the middle of a frame. (Found in another port, 2026-12-24; a run of this one
/// of the same day has it too.)
#[derive(Default)]
struct Compiling {
    /// How many pipelines with it are being compiled, and how many ever were.
    now: Mutex<HashMap<u64, (u32, u32)>>,
    less: parking_lot::Condvar,
}

impl Compiling {
    /// While what comes back lives, these are being compiled.
    fn begin(&self, programs: [u64; 2]) -> impl Drop + '_ {
        struct End<'a>(&'a Compiling, [u64; 2]);
        impl Drop for End<'_> {
            fn drop(&mut self) {
                let mut g = self.0.now.lock();
                self.1.iter().filter(|p| **p != 0).for_each(|p| g.entry(*p).or_default().0 -= 1);
                drop(g);
                self.0.less.notify_all();
            }
        }
        let mut g = self.now.lock();
        for p in programs.iter().filter(|p| **p != 0) {
            let e = g.entry(*p).or_default();
            *e = (e.0 + 1, e.1 + 1);
        }
        End(self, programs)
    }
    /// How many were begun with them so far, and how many are under way.
    fn seen(&self, programs: [u64; 2]) -> (u32, u32) {
        let g = self.now.lock();
        programs.iter().filter_map(|p| g.get(p)).fold((0, 0), |(a, b), x| (a + x.1, b + x.0))
    }
    /// Until none is under way (or a second has gone by: others may begin all the time).
    fn wait(&self, programs: [u64; 2]) {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(1);
        let mut g = self.now.lock();
        while programs.iter().any(|p| g.get(p).is_some_and(|x| x.0 > 0)) && !self.less.wait_until(&mut g, end).timed_out() {}
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Key {
    ty: i32,
    next: *const c_void,
    size: u32,
    key: [u8; 32],
}
impl Key {
    fn new() -> Key {
        Key { ty: KEY, next: std::ptr::null(), size: 0, key: [0; 32] }
    }
    fn bytes(&self) -> &[u8] {
        &self.key[..(self.size as usize).min(32)]
    }
}
#[repr(C)]
struct Data {
    size: usize,
    data: *const c_void,
}
#[repr(C)]
struct KeysAndData {
    count: u32,
    keys: *const Key,
    data: *const Data,
}
#[repr(C)]
struct PipelineCreateInfo {
    ty: i32,
    next: *const c_void,
}
#[repr(C)]
struct CreateInfo {
    ty: i32,
    next: *const c_void,
    keys_and_data: *const KeysAndData,
    pipeline: vk::Pipeline,
    create_info: *const PipelineCreateInfo,
}
#[repr(C)]
pub(crate) struct BinaryInfo {
    ty: i32,
    pub next: *const c_void,
    count: u32,
    binaries: *const Handle,
}
#[repr(C)]
struct Release {
    ty: i32,
    next: *const c_void,
    pipeline: vk::Pipeline,
}
#[repr(C)]
struct DataInfo {
    ty: i32,
    next: *const c_void,
    binary: Handle,
}
#[repr(C)]
struct Handles {
    ty: i32,
    next: *const c_void,
    count: u32,
    binaries: *mut Handle,
}

type CreateBinaries = unsafe extern "system" fn(vk::Device, *const CreateInfo, *const c_void, *mut Handles) -> vk::Result;
type DestroyBinary = unsafe extern "system" fn(vk::Device, Handle, *const c_void);
type GetKey = unsafe extern "system" fn(vk::Device, *const PipelineCreateInfo, *mut Key) -> vk::Result;
type GetData = unsafe extern "system" fn(vk::Device, *const DataInfo, *mut Key, *mut usize, *mut c_void) -> vk::Result;
type ReleaseData = unsafe extern "system" fn(vk::Device, *const Release, *const c_void) -> vk::Result;

/// The binaries' data. (Opened several times: Windows lets one thread at a time read through a file as opened once.)
struct Kept(Vec<std::fs::File>);
impl Kept {
    fn open(p: &std::path::Path, writes: bool) -> std::io::Result<Kept> {
        (0..8).map(|_| std::fs::OpenOptions::new().read(true).write(writes).create(writes).truncate(false).open(p)).collect::<std::io::Result<_>>().map(Kept)
    }
    /// This thread's.
    fn mine(&self) -> &std::fs::File {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        thread_local!(static ME: usize = NEXT.fetch_add(1, Relaxed));
        &self.0[ME.with(|n| *n) % self.0.len()]
    }
}

#[derive(Default)]
struct File {
    file: Option<std::sync::Arc<Kept>>,
    /// What lies where; None: another program writes it, it is only read here.
    list: Option<std::fs::File>,
    /// A binary's key -> where its data lies, how long it is, its sum.
    binaries: HashMap<Vec<u8>, (u64, u64, u64)>,
    /// How many pipelines name each binary.
    uses: HashMap<Vec<u8>, u32>,
    /// A pipeline's key -> its binaries' keys.
    pipelines: HashMap<Vec<u8>, Vec<Vec<u8>>>,
    /// The port's own numbers -> pipelines' keys.
    ours: HashMap<u64, Vec<u8>>,
    /// How long the data is.
    end: u64,
    /// The version of the port the last pipelines are from, and which are older and haven't been asked for since it began (None: it is settled).
    version: Option<u64>,
    older: Option<std::collections::HashSet<Vec<u8>>>,
}

pub(crate) struct Binaries {
    device: vk::Device,
    create: CreateBinaries,
    destroy: DestroyBinary,
    key: GetKey,
    data: GetData,
    release: ReleaseData,
    file: Mutex<File>,
    /// Binaries several pipelines name, made once and kept, by their keys.
    shared: Mutex<HashMap<Vec<u8>, Handle>>,
    /// The driver's dictionaries met, by their numbers (`plain`).
    dictionaries: Mutex<HashMap<u32, std::sync::Arc<Vec<u8>>>>,
    compiling: Compiling,
    /// Pipelines whose kept binaries the driver refused for good, said the first times; and those it took when it was asked again.
    refused: std::sync::atomic::AtomicU32,
    again: std::sync::atomic::AtomicU32,
    /// Made from binaries, compiled and kept, compiled and not kept.
    pub(crate) counts: [std::sync::atomic::AtomicU64; 3],
    /// Microseconds making them from binaries took all threads together: reading, unpacking, the driver's binaries, its pipelines.
    pub(crate) times: [std::sync::atomic::AtomicU64; 4],
}

// SAFETY: the device's functions may be called from any thread; the file is behind its lock.
unsafe impl Send for Binaries {}
unsafe impl Sync for Binaries {}

impl Binaries {
    /// `identity`: which driver and card made what the file holds.
    ///
    /// # Safety
    /// `dev` has the extension and its feature on.
    pub(crate) unsafe fn new(instance: &ash::Instance, dev: &ash::Device, path: Option<(std::path::PathBuf, bool)>, identity: &[u8]) -> Option<Binaries> {
        let f = |n: &std::ffi::CStr| unsafe { (instance.fp_v1_0().get_device_proc_addr)(dev.handle(), n.as_ptr()) };
        // SAFETY: the functions of the extension, by their names, in the shapes the specification gives them.
        let b = unsafe {
            Binaries {
                device: dev.handle(),
                create: std::mem::transmute::<_, CreateBinaries>(f(c"vkCreatePipelineBinariesKHR")?),
                destroy: std::mem::transmute::<_, DestroyBinary>(f(c"vkDestroyPipelineBinaryKHR")?),
                key: std::mem::transmute::<_, GetKey>(f(c"vkGetPipelineKeyKHR")?),
                data: std::mem::transmute::<_, GetData>(f(c"vkGetPipelineBinaryDataKHR")?),
                release: std::mem::transmute::<_, ReleaseData>(f(c"vkReleaseCapturedPipelineDataKHR")?),
                file: Default::default(),
                shared: Default::default(),
                dictionaries: Default::default(),
                compiling: Default::default(),
                refused: Default::default(),
                again: Default::default(),
                counts: Default::default(),
                times: Default::default(),
            }
        };
        if let Some((p, writes)) = path {
            *b.file.lock() = open(&p, identity, writes);
        }
        Some(b)
    }

    /// How many pipelines the file holds, and its size in bytes.
    pub(crate) fn held(&self) -> (usize, u64) {
        let f = self.file.lock();
        (f.pipelines.len(), f.end)
    }

    /// The port translates programs its way number `v` from now on: what other versions left behind goes once it is clear what of it is still asked for (`settled`).
    pub(crate) fn version(&self, v: u64) {
        let mut f = self.file.lock();
        if f.version != Some(v) {
            let mut r = Vec::new();
            mark_record(&mut r, v, 0);
            if f.list.as_mut().is_some_and(|l| l.write_all(&r).is_ok()) {
                f.mark(v, 0);
            }
        }
    }
    /// Everything this version wants ready has been asked for: lets go of what older ones made and nobody asked for. (The room they took is given back at the next start, once that is
    /// worth it.) How many that were.
    pub(crate) fn settled(&self) -> usize {
        let mut f = self.file.lock();
        let Some(v) = f.version.filter(|_| f.older.is_some()) else { return 0 };
        let dead: Vec<Vec<u8>> = f.older.iter().flatten().filter(|k| f.pipelines.contains_key(*k)).cloned().collect();
        let mut r = Vec::new();
        for k in &dead {
            r.extend_from_slice(&GONE.to_le_bytes());
            named(&mut r, k);
        }
        mark_record(&mut r, v, 1);
        if !f.list.as_mut().is_some_and(|l| l.write_all(&r).is_ok()) {
            return 0;
        }
        dead.iter().for_each(|k| f.leave(k));
        f.mark(v, 1);
        dead.len()
    }

    /// The key of the pipeline the port knows by that number, if it is kept.
    pub(crate) fn ours(&self, number: u64) -> Option<Vec<u8>> {
        let mut f = self.file.lock();
        let k = f.ours.get(&number).filter(|k| f.pipelines.contains_key(*k)).cloned()?;
        if let Some(l) = &mut f.older {
            l.remove(&k);
        }
        Some(k)
    }
    /// That number is this pipeline's from now on.
    pub(crate) fn name(&self, number: u64, key: &[u8]) {
        let mut f = self.file.lock();
        if f.ours.get(&number).is_some_and(|k| k == key) {
            return;
        }
        let mut r = Vec::new();
        ours_record(&mut r, number, key);
        if f.list.as_mut().is_some_and(|l| l.write_all(&r).is_ok()) {
            f.ours.insert(number, key.to_vec());
        }
    }

    /// Makes a pipeline from its create info (`info`: a pointer to the Vk*PipelineCreateInfo whose `next` this may change; `next`: where that
    /// field is). `make(flags2, cache)` creates it: with the extra flags of pipeline creation (CAPTURE, or 0) and whether the pipeline cache may
    /// be used. From binaries if the file has them; else compiled and its binaries kept. With the key they are kept by (None: they aren't). `programs`: the numbers of the programs it is made
    /// of (0: none).
    ///
    /// # Safety
    /// `info` and `next` belong to a create info that stays alive through the call; `make` creates from it.
    pub(crate) unsafe fn made(&self, info: *const c_void, programs: [u64; 2], next: *mut *const c_void, make: &mut dyn FnMut(u64) -> Result<vk::Pipeline, vk::Result>) -> Result<(vk::Pipeline, Option<Vec<u8>>), vk::Result> {
        use std::sync::atomic::Ordering::Relaxed;
        let pci = PipelineCreateInfo { ty: PIPELINE_CREATE_INFO, next: info };
        let mut key = Key::new();
        // SAFETY: the caller's create info.
        if unsafe { (self.key)(self.device, &pci, &mut key) } != vk::Result::SUCCESS {
            self.counts[2].fetch_add(1, Relaxed);
            compiled(programs);
            let _here = self.compiling.begin(programs);
            return make(0).map(|p| (p, None));
        }
        // SAFETY: the caller's create info.
        if let Some(p) = unsafe { self.known(key.bytes(), programs, next, make) } {
            return Ok((p, Some(key.bytes().to_vec())));
        }
        let p = {
            let _here = self.compiling.begin(programs);
            make(CAPTURE)?
        };
        // SAFETY: a pipeline made with its data captured.
        let kept = unsafe { self.capture(p) }.is_some_and(|l| self.write(key.bytes(), &l));
        self.counts[if kept { 1 } else { 2 }].fetch_add(1, Relaxed);
        compiled(programs);
        Ok((p, kept.then(|| key.bytes().to_vec())))
    }

    /// The pipeline whose binaries are kept by `key`, made from them: its create info names the same state, and its stages need no programs (the
    /// interface has them ignored beside binaries). None: there are none, or they didn't do. A refused one is asked for again as long as another pipeline with one of its programs was being
    /// compiled meanwhile (`Compiling`), and once more where none was; after that it is forgotten.
    ///
    /// # Safety
    /// As `made`.
    pub(crate) unsafe fn known(&self, key: &[u8], programs: [u64; 2], next: *mut *const c_void, make: &mut dyn FnMut(u64) -> Result<vk::Pipeline, vk::Result>) -> Option<vk::Pipeline> {
        use std::sync::atomic::Ordering::Relaxed;
        let mut last = false;
        for asked in 0..8 {
            let begun = self.compiling.seen(programs).0;
            // SAFETY: the caller's create info.
            match unsafe { self.from(key, next, make, last || asked == 7) } {
                Ok(p) => {
                    self.counts[0].fetch_add(1, Relaxed);
                    self.again.fetch_add((asked > 0) as u32, Relaxed);
                    return Some(p);
                }
                Err(Unkept::Nothing) => return None,
                Err(Unkept::Refused) if last => return None,
                Err(Unkept::Refused) => {
                    let (then, now) = self.compiling.seen(programs);
                    last = now == 0 && then == begun;
                    self.compiling.wait(programs);
                }
            }
        }
        None
    }
    /// Kept pipelines the driver refused for good, and those it took when it was asked again.
    pub(crate) fn refusals(&self) -> [u32; 2] {
        [&self.refused, &self.again].map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// A pipeline made from the binaries kept for `key`. `last`: refused ones are forgotten, for what is compiled in their place.
    unsafe fn from(&self, key: &[u8], next: *mut *const c_void, make: &mut dyn FnMut(u64) -> Result<vk::Pipeline, vk::Result>, last: bool) -> Result<vk::Pipeline, Unkept> {
        let names = self.file.lock().pipelines.get(key).ok_or(Unkept::Nothing)?.clone();
        // (Its own ones go once the pipeline is made; those it shares stay.)
        let (mut handles, mut own) = (Vec::with_capacity(names.len()), Vec::new());
        let mut whole = true;
        let mut why = String::new();
        let mut t = std::time::Instant::now();
        let mut took = |i: usize| self.times[i].fetch_add(std::mem::replace(&mut t, std::time::Instant::now()).elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        for name in &names {
            if let Some(&h) = self.shared.lock().get(name) {
                handles.push(h);
                continue;
            }
            let read = self.read(name);
            took(0);
            let read = read.map(|(d, uses)| (framed(&d).unwrap_or(d), uses));
            took(1);
            let made = match read {
                // SAFETY: as `make`.
                Some((d, uses)) => unsafe { self.make(name, &d) }.map(|h| (h, uses)).map_err(|e| format!("{e} for a binary of {} bytes", d.len())),
                None => Err("a binary can't be read".into()),
            };
            took(2);
            match made {
                Ok((h, uses)) if uses > 1 => {
                    // (Another thread may have made it meanwhile: the first stays.)
                    let kept = *self.shared.lock().entry(name.clone()).or_insert(h);
                    if kept != h {
                        own.push(h);
                    }
                    handles.push(kept);
                }
                Ok((h, _)) => {
                    own.push(h);
                    handles.push(h);
                }
                Err(e) => {
                    (whole, why) = (false, e);
                    break;
                }
            }
        }
        let p = whole.then(|| {
            let bi = BinaryInfo { ty: INFO, next: unsafe { *next }, count: handles.len() as u32, binaries: handles.as_ptr() };
            // SAFETY: the caller's create info, its chain lengthened for the call.
            let old = unsafe { std::mem::replace(&mut *next, &bi as *const BinaryInfo as *const c_void) };
            let p = make(0);
            unsafe { *next = old };
            took(3);
            p.map_err(|e| why = format!("{e} for the pipeline of {} binaries", handles.len())).ok()
        });
        for b in own {
            // SAFETY: ours, used.
            unsafe { (self.destroy)(self.device, b, std::ptr::null()) };
        }
        let p = p.flatten();
        if p.is_none() && last {
            let n = self.refused.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 6 {
                crate::gpu_log!(1, "a kept pipeline is compiled again: {why}");
            }
            // (Forgotten: what is compiled now is kept in their place.)
            self.file.lock().forget(key);
        }
        p.ok_or(Unkept::Refused)
    }

    /// One binary from its key and data, as the driver handed them out before.
    unsafe fn make(&self, name: &[u8], d: &[u8]) -> Result<Handle, vk::Result> {
        let mut k = Key::new();
        k.size = name.len().min(32) as u32;
        k.key[..k.size as usize].copy_from_slice(&name[..k.size as usize]);
        let data = Data { size: d.len(), data: d.as_ptr() as *const c_void };
        let kd = KeysAndData { count: 1, keys: &k, data: &data };
        let info = CreateInfo { ty: CREATE_INFO, next: std::ptr::null(), keys_and_data: &kd, pipeline: vk::Pipeline::null(), create_info: std::ptr::null() };
        let mut one: Handle = 0;
        let mut h = Handles { ty: HANDLES, next: std::ptr::null(), count: 1, binaries: &mut one };
        // SAFETY: the structures above, alive through the call.
        match unsafe { (self.create)(self.device, &info, std::ptr::null(), &mut h) } {
            vk::Result::SUCCESS => Ok(one),
            e => Err(e),
        }
    }

    /// The binaries of a pipeline made with its data captured, by their keys (the data only of those not held yet), without the driver's dictionary;
    /// the captured data let go.
    unsafe fn capture(&self, p: vk::Pipeline) -> Option<Vec<(Vec<u8>, Vec<u8>)>> {
        let info = CreateInfo { ty: CREATE_INFO, next: std::ptr::null(), keys_and_data: std::ptr::null(), pipeline: p, create_info: std::ptr::null() };
        let mut h = Handles { ty: HANDLES, next: std::ptr::null(), count: 0, binaries: std::ptr::null_mut() };
        let mut out = None;
        // SAFETY: the pipeline was made with CAPTURE.
        unsafe {
            if (self.create)(self.device, &info, std::ptr::null(), &mut h) == vk::Result::SUCCESS && h.count > 0 {
                let mut handles = vec![0 as Handle; h.count as usize];
                h.binaries = handles.as_mut_ptr();
                if (self.create)(self.device, &info, std::ptr::null(), &mut h) == vk::Result::SUCCESS {
                    out = self.taken(&handles[..h.count as usize]);
                    for &b in &handles[..h.count as usize] {
                        (self.destroy)(self.device, b, std::ptr::null());
                    }
                }
            }
            let rel = Release { ty: RELEASE, next: std::ptr::null(), pipeline: p };
            let _ = (self.release)(self.device, &rel, std::ptr::null());
        }
        out
    }

    /// `capture`'s binaries out of the driver's hands.
    unsafe fn taken(&self, handles: &[Handle]) -> Option<Vec<(Vec<u8>, Vec<u8>)>> {
        // (Key and size first: the dictionary's 2 MiB are asked for only when a program needs one not met yet.)
        let ask = |b: Handle, d: Option<usize>| -> Option<(Vec<u8>, usize, Vec<u8>)> {
            let di = DataInfo { ty: DATA_INFO, next: std::ptr::null(), binary: b };
            let (mut k, mut n) = (Key::new(), d.unwrap_or(0));
            let mut v = vec![0u8; n];
            // SAFETY: the driver's binary, and room for as much as it said.
            let r = unsafe { (self.data)(self.device, &di, &mut k, &mut n, if d.is_some() { v.as_mut_ptr() as *mut c_void } else { std::ptr::null_mut() }) };
            v.truncate(n);
            (r == vk::Result::SUCCESS && k.size > 0).then(|| (k.bytes().to_vec(), n, v))
        };
        let all = handles.iter().map(|&b| ask(b, None).map(|(k, n, _)| (b, k, n))).collect::<Option<Vec<_>>>()?;
        let mut l: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for (b, k, n) in all.iter().filter(|x| !is_dictionary(&x.1)) {
            if self.file.lock().binaries.contains_key(k) {
                l.push((k.clone(), Vec::new()));
                continue;
            }
            let d = ask(*b, Some(*n))?.2;
            let d = match packed_with(&d) {
                None => d,
                Some(id) => {
                    if !self.dictionaries.lock().contains_key(&id) {
                        for (b, _, n) in all.iter().filter(|x| is_dictionary(&x.1)) {
                            let x = ask(*b, Some(*n))?.2;
                            if let Some(id) = dictionary_number(&x) {
                                self.dictionaries.lock().insert(id, std::sync::Arc::new(x));
                            }
                        }
                    }
                    let dictionary = self.dictionaries.lock().get(&id).cloned()?;
                    plain(&d, &dictionary)?
                }
            };
            l.push((k.clone(), d));
        }
        (!l.is_empty()).then_some(l)
    }

    /// A binary's data, and how many pipelines name it.
    fn read(&self, name: &[u8]) -> Option<(Vec<u8>, u32)> {
        let f = self.file.lock();
        let &(at, n, sum) = f.binaries.get(name)?;
        let uses = f.uses.get(name).copied().unwrap_or(0);
        let file = f.file.clone()?;
        drop(f);
        let mut d = vec![0u8; n as usize];
        (read_at(file.mine(), at, &mut d).is_ok() && sum_of(&d) == sum).then_some((d, uses))
    }

    /// A pipeline's binaries kept: the new ones, then which they are. Whether all of it is in the files.
    fn write(&self, key: &[u8], l: &[(Vec<u8>, Vec<u8>)]) -> bool {
        let mut f = self.file.lock();
        let f = &mut *f;
        let (Some(file), Some(list)) = (f.file.as_ref(), f.list.as_mut()) else { return false };
        let (mut data, mut r) = (Vec::new(), Vec::new());
        let mut new: Vec<(Vec<u8>, (u64, u64, u64))> = Vec::new();
        for (k, d) in l {
            if f.binaries.contains_key(k) || new.iter().any(|x| x.0 == *k) {
                continue;
            }
            // (Held when it was asked for, forgotten since.)
            if d.is_empty() {
                return false;
            }
            let at = (f.end + data.len() as u64, d.len() as u64, sum_of(d));
            binary_record(&mut r, k, at);
            new.push((k.clone(), at));
            data.extend_from_slice(d);
        }
        pipeline_record(&mut r, key, l.iter().map(|x| &x.0));
        if write_at(&file.0[0], f.end, &data).is_err() || list.write_all(&r).is_err() {
            (f.file, f.list) = (None, None);
            return false;
        }
        f.end += data.len() as u64;
        f.binaries.extend(new);
        f.name(key.to_vec(), l.iter().map(|x| x.0.clone()).collect());
        true
    }
}

fn named(to: &mut Vec<u8>, k: &[u8]) {
    to.extend_from_slice(&(k.len() as u32).to_le_bytes());
    to.extend_from_slice(k);
}
fn binary_record(to: &mut Vec<u8>, k: &[u8], (at, n, sum): (u64, u64, u64)) {
    to.extend_from_slice(&BINARY.to_le_bytes());
    named(to, k);
    [at, n, sum].iter().for_each(|v| to.extend_from_slice(&v.to_le_bytes()));
}
fn pipeline_record<'a>(to: &mut Vec<u8>, k: &[u8], l: impl ExactSizeIterator<Item = &'a Vec<u8>>) {
    to.extend_from_slice(&PIPELINE.to_le_bytes());
    named(to, k);
    to.extend_from_slice(&(l.len() as u32).to_le_bytes());
    l.for_each(|b| named(to, b));
}
fn ours_record(to: &mut Vec<u8>, number: u64, k: &[u8]) {
    to.extend_from_slice(&OURS.to_le_bytes());
    named(to, k);
    to.extend_from_slice(&number.to_le_bytes());
}
fn mark_record(to: &mut Vec<u8>, version: u64, state: u32) {
    to.extend_from_slice(&MARK.to_le_bytes());
    named(to, &version.to_le_bytes());
    to.extend_from_slice(&state.to_le_bytes());
}
/// Some 10 GB a second: eight bytes at a time.
fn sum_of(d: &[u8]) -> u64 {
    let mix = |h: u64, v: u64| (h ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29);
    let (l, rest) = d.as_chunks::<8>();
    let h = l.iter().fold(d.len() as u64, |h, b| mix(h, u64::from_le_bytes(*b)));
    rest.iter().fold(h, |h, b| mix(h, *b as u64))
}
/// Many threads read at once, each at its own place.
fn read_at(f: &std::fs::File, at: u64, d: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::read_exact_at(f, d, at);
    #[cfg(windows)]
    {
        let mut done = 0;
        while done < d.len() {
            match std::os::windows::fs::FileExt::seek_read(f, &mut d[done..], at + done as u64)? {
                0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                n => done += n,
            }
        }
        Ok(())
    }
}
fn write_at(f: &std::fs::File, at: u64, d: &[u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::write_all_at(f, d, at);
    #[cfg(windows)]
    {
        let mut done = 0;
        while done < d.len() {
            done += std::os::windows::fs::FileExt::seek_write(f, &d[done..], at + done as u64)?;
        }
        Ok(())
    }
}

impl File {
    /// A version of the port begins (0), or is settled (1).
    fn mark(&mut self, version: u64, state: u32) {
        self.version = Some(version);
        self.older = (state == 0).then(|| self.pipelines.keys().cloned().collect());
    }

    /// Pipeline `key` is made of these binaries (and no longer of those named before).
    fn name(&mut self, key: Vec<u8>, l: Vec<Vec<u8>>) {
        if let Some(o) = &mut self.older {
            o.remove(&key);
        }
        for k in &l {
            *self.uses.entry(k.clone()).or_insert(0) += 1;
        }
        let before = self.pipelines.insert(key, l).unwrap_or_default();
        self.fewer(&before);
    }

    fn fewer(&mut self, l: &[Vec<u8>]) {
        for k in l {
            if let Some(n) = self.uses.get_mut(k) {
                *n -= 1;
                if *n == 0 {
                    self.uses.remove(k);
                }
            }
        }
    }

    /// Pipeline `key` isn't wanted any more, nor what it alone was made of.
    fn leave(&mut self, key: &[u8]) {
        let l = self.pipelines.remove(key).unwrap_or_default();
        self.fewer(&l);
        for k in l {
            if !self.uses.contains_key(&k) {
                self.binaries.remove(&k);
            }
        }
    }

    /// Pipeline `key` and its binaries are looked for no more.
    fn forget(&mut self, key: &[u8]) {
        let l = self.pipelines.remove(key).unwrap_or_default();
        self.fewer(&l);
        for k in l {
            self.binaries.remove(&k);
        }
    }
}

/// The key NVIDIA's driver gives its dictionary, whatever that holds.
fn is_dictionary(key: &[u8]) -> bool {
    key.windows(8).any(|w| w == b"_NVDICT_")
}

/// A zstd dictionary's number.
fn dictionary_number(d: &[u8]) -> Option<u32> {
    (d.get(..4)? == [0x37, 0xA4, 0x30, 0xEC]).then(|| u32::from_le_bytes(d[4..8].try_into().unwrap()))
}

/// The number of the dictionary a program is packed with: {its size unpacked (u32), a zstd frame whose header names one}. None: with none, or it
/// isn't of that form.
fn packed_with(d: &[u8]) -> Option<u32> {
    let f = d.get(4..)?;
    if f.get(..4)? != [0x28, 0xB5, 0x2F, 0xFD] {
        return None;
    }
    // (The header's first byte: bits 0-1 how long the number is, bit 5 whether a window's byte is left out before it.)
    let h = *f.get(4)?;
    let n = [0usize, 1, 2, 4][(h & 3) as usize];
    let at = 5 + (h & 0x20 == 0) as usize;
    let id = f.get(at..at + n)?.iter().rev().fold(0u32, |v, &b| v << 8 | b as u32);
    (id != 0).then_some(id)
}

/// The same program for the file, without the dictionary: its size and what it unpacks to, deflated.
fn plain(d: &[u8], dictionary: &[u8]) -> Option<Vec<u8>> {
    use ruzstd::decoding::{BlockDecodingStrategy, Dictionary, FrameDecoder};
    let n = u32::from_le_bytes(d.get(..4)?.try_into().ok()?) as usize;
    let (mut f, mut from) = (FrameDecoder::new(), &d[4..]);
    f.add_dict(Dictionary::decode_dict(dictionary).ok()?).ok()?;
    f.init(&mut from).ok()?;
    f.decode_blocks(&mut from, BlockDecodingStrategy::All).ok()?;
    let x = f.collect().filter(|x| x.len() == n)?;
    Some([DEFLATED, &(n as u32).to_le_bytes(), &miniz_oxide::deflate::compress_to_vec(&x, 6)].concat())
}
/// How such data begins in the file.
const DEFLATED: &[u8] = b"DEFLATED";
/// What the driver takes for it: its size, then a zstd frame that holds it as it is, block by block.
fn framed(d: &[u8]) -> Option<Vec<u8>> {
    let d = d.strip_prefix(DEFLATED)?;
    let n = u32::from_le_bytes(d.get(..4)?.try_into().ok()?);
    let x = miniz_oxide::inflate::decompress_to_vec_with_limit(&d[4..], n as usize).ok().filter(|x| x.len() == n as usize)?;
    let blocks = x.len().div_ceil(BLOCK).max(1);
    let mut o = Vec::with_capacity(13 + x.len() + 3 * blocks);
    o.extend(n.to_le_bytes());
    // (The magic number; one segment, its size in four bytes, no dictionary, no checksum; the size.)
    o.extend([0x28, 0xB5, 0x2F, 0xFD, 0xA0]);
    o.extend(n.to_le_bytes());
    for i in 0..blocks {
        let b = &x[i * BLOCK..x.len().min((i + 1) * BLOCK)];
        let head = (b.len() as u32) << 3 | (i + 1 == blocks) as u32;
        o.extend(&head.to_le_bytes()[..3]);
        o.extend(b);
    }
    Some(o)
}
/// A zstd block holds no more.
const BLOCK: usize = 128 << 10;

/// The records of a list, as far as they are whole and name only what stands before them; how many bytes that is. `len`: how much data there is.
fn records(b: &[u8], len: u64, f: &mut File) -> usize {
    struct At<'a>(&'a [u8]);
    impl At<'_> {
        fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
            let (x, rest) = self.0.split_first_chunk::<N>()?;
            self.0 = rest;
            Some(*x)
        }
        fn key(&mut self) -> Option<Vec<u8>> {
            let n = u32::from_le_bytes(self.take()?);
            let (k, rest) = self.0.split_at_checked(n as usize).filter(|_| (1..=32).contains(&n))?;
            self.0 = rest;
            Some(k.to_vec())
        }
    }
    let mut r = At(b);
    let mut good = 0;
    let mut one = || {
        let kind = u32::from_le_bytes(r.take()?);
        let k = r.key()?;
        match kind {
            BINARY => {
                let [at, n, sum] = [r.take()?, r.take()?, r.take()?].map(u64::from_le_bytes);
                if at.checked_add(n)? > len {
                    return None;
                }
                f.binaries.insert(k, (at, n, sum));
            }
            PIPELINE => {
                let n = u32::from_le_bytes(r.take()?);
                let l = (0..n.min(64)).map(|_| r.key()).collect::<Option<Vec<_>>>()?;
                if l.iter().all(|b| f.binaries.contains_key(b)) {
                    f.name(k, l);
                }
            }
            GONE => f.leave(&k),
            OURS => drop(f.ours.insert(u64::from_le_bytes(r.take()?), k)),
            MARK => {
                let state = u32::from_le_bytes(r.take()?);
                f.mark(u64::from_le_bytes(k.try_into().ok()?), state);
            }
            _ => return None,
        }
        Some(b.len() - r.0.len())
    };
    while let Some(n) = one() {
        good = n;
    }
    good
}

/// Opens the two files (`p`: the data's), or begins them anew for another driver. `writes`: what is compiled goes into them, and they are written anew if they are
/// mostly dead; otherwise they are only read, as another program that is at them has left them so far.
fn open(p: &std::path::Path, identity: &[u8], writes: bool) -> File {
    let head = [&MAGIC[..], &(identity.len() as u32).to_le_bytes(), identity].concat();
    let list = p.with_extension("list");
    let mut f = File::default();
    let there = crate::read_there(&list).and_then(|w| Ok((w.unwrap_or_default(), Kept::open(p, writes)?)));
    let (whole, data, len) = match there.and_then(|(w, d)| d.0[0].metadata().map(|m| (w, d, m.len()))) {
        Ok(x) => x,
        // (Both files stay as they are: they hold hours of the driver's work.)
        Err(e) => {
            crate::say(1, &format!("what the driver made in earlier runs can't be read now ({e}): it is made anew this time, and the file stays"));
            return f;
        }
    };
    let mut good = 0;
    if let Some(b) = whole.strip_prefix(&head[..]) {
        good = head.len() + records(b, len, &mut f);
    }
    f.end = f.binaries.values().map(|b| b.0 + b.1).max().unwrap_or(0);
    f.file = Some(std::sync::Arc::new(data));
    if !writes {
        return f;
    }
    // (What a run that stopped half way left behind a last record is written over.)
    let end = f.end;
    let opened = std::fs::OpenOptions::new().create(true).truncate(good == 0).write(true).open(&list).and_then(|mut l| {
        if good == 0 {
            f.file.as_ref().map_or(Ok(()), |d| d.0[0].set_len(0))?;
            l.write_all(&head)?;
        } else {
            f.file.as_ref().map_or(Ok(()), |d| d.0[0].set_len(end))?;
            l.set_len(good as u64)?;
            l.seek(SeekFrom::End(0))?;
        }
        Ok(l)
    });
    let Ok(l) = opened else { return File::default() };
    f.list = Some(l);
    // Mostly binaries the driver refused, written again since: what counts moved to the front, before anything uses it.
    let live: u64 = f.binaries.iter().filter(|b| f.uses.contains_key(b.0)).map(|b| b.1.1).sum();
    if f.end > 2 * live + (64 << 20) && swept(&mut f, &list, &head).is_none() {
        // (Half moved: begun anew.)
        drop(f);
        let _ = std::fs::remove_file(&list);
        return open(p, identity, writes);
    }
    f
}

/// Moves what counts together. While that goes on there is no list: whoever is stopped half way begins anew.
fn swept(f: &mut File, list: &std::path::Path, head: &[u8]) -> Option<()> {
    let whole = f.file.clone()?;
    let data = &whole.0[0];
    f.list = None;
    std::fs::remove_file(list).ok()?;
    let File { binaries, uses, .. } = f;
    binaries.retain(|k, _| uses.contains_key(k));
    let mut l: Vec<_> = binaries.iter_mut().collect();
    l.sort_by_key(|b| b.1.0);
    let (mut to, mut r) = (0, head.to_vec());
    for (k, at) in l {
        let mut d = vec![0u8; at.1 as usize];
        read_at(data, at.0, &mut d).ok()?;
        write_at(data, to, &d).ok()?;
        at.0 = to;
        to += at.1;
        binary_record(&mut r, k, *at);
    }
    // (Those of older versions first, then the mark, then this one's.)
    let older = |k: &Vec<u8>| f.older.as_ref().is_some_and(|o| o.contains(k));
    f.pipelines.iter().filter(|p| older(p.0)).for_each(|(k, l)| pipeline_record(&mut r, k, l.iter()));
    if let Some(v) = f.version {
        mark_record(&mut r, v, f.older.is_none() as u32);
    }
    f.pipelines.iter().filter(|p| !older(p.0)).for_each(|(k, l)| pipeline_record(&mut r, k, l.iter()));
    f.ours.retain(|_, k| f.pipelines.contains_key(k));
    f.ours.iter().for_each(|(n, k)| ours_record(&mut r, *n, k));
    data.set_len(to).ok()?;
    f.end = to;
    let mut l = std::fs::File::create(list).ok()?;
    l.write_all(&r).ok()?;
    f.list = Some(l);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two pipelines that share a binary, read back; a record cut short left out and written over; damaged data; another driver.
    #[test]
    fn a_binary_is_kept_once() {
        let p = std::env::temp_dir().join(format!("pipelines-{}.kept", std::process::id()));
        let list = p.with_extension("list");
        let away = || [&p, &list].iter().for_each(|f| drop(std::fs::remove_file(f)));
        away();
        let all = |f: File| {
            unsafe extern "system" fn no() {}
            // SAFETY: never called: only the files are used.
            unsafe {
                Binaries {
                    device: vk::Device::null(),
                    create: std::mem::transmute::<unsafe extern "system" fn(), CreateBinaries>(no),
                    destroy: std::mem::transmute::<unsafe extern "system" fn(), DestroyBinary>(no),
                    key: std::mem::transmute::<unsafe extern "system" fn(), GetKey>(no),
                    data: std::mem::transmute::<unsafe extern "system" fn(), GetData>(no),
                    release: std::mem::transmute::<unsafe extern "system" fn(), ReleaseData>(no),
                    file: Mutex::new(f),
                    shared: Default::default(),
                    dictionaries: Default::default(),
                    compiling: Default::default(),
                    refused: Default::default(),
                    again: Default::default(),
                    counts: Default::default(),
                    times: Default::default(),
                }
            }
        };
        // Another version of the port asks for one of them by its number, makes one, and is through with it.
        let settled = |f: File, v: u64, asked: u64, new: Option<&[u8]>| {
            let b = all(f);
            b.version(v);
            b.ours(asked);
            if let Some(k) = new {
                assert!(b.write(k, &[(k.to_vec(), k.to_vec())]));
            }
            (b.settled(), b.file.into_inner())
        };
        let put = |f: File, key: &[u8], l: &[(&[u8], &[u8])]| {
            let b = all(f);
            let written = b.write(key, &l.iter().map(|(k, d)| (k.to_vec(), d.to_vec())).collect::<Vec<_>>());
            assert_eq!(written, l.iter().all(|(k, _)| b.read(k).is_some()));
            (b.read(b"shared"), b.file.into_inner(), written)
        };
        let size = || std::fs::metadata(&list).unwrap().len();
        let big = vec![7u8; 5000];
        let (_, f, _) = put(open(&p, b"driver 1", true), b"one", &[(b"shared", &big), (b"a", b"first")]);
        let before = size();
        let (d, f, _) = put(f, b"two", &[(b"shared", b""), (b"b", b"second")]);
        assert_eq!((d, f.end), (Some((big.clone(), 2)), 5011));
        drop(f);
        // Only read: the same, and nothing of its own goes in.
        let whole = size();
        let (d, f, written) = put(open(&p, b"driver 1", false), b"three", &[(b"c", b"third")]);
        assert_eq!((d, f.pipelines.len(), written, size()), (Some((big.clone(), 2)), 2, false, whole));
        drop(f);
        // Cut short: the last record is gone, what stood before stays, and the next goes in its place.
        std::fs::OpenOptions::new().write(true).open(&list).unwrap().set_len(whole - 3).unwrap();
        let f = open(&p, b"driver 1", true);
        assert_eq!((f.pipelines.len(), f.binaries.len()), (1, 3));
        let (d, f, _) = put(f, b"two", &[(b"shared", b""), (b"b", b"")]);
        assert_eq!((d, f.end, size()), (Some((big.clone(), 2)), 5011, whole));
        drop(f);
        // Data that never reached the disk: what names it is left out; data that isn't what was written isn't used.
        let data = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
        data.set_len(5005).unwrap();
        write_at(&data, 100, b"damaged").unwrap();
        drop(data);
        let f = open(&p, b"driver 1", true);
        assert_eq!((f.pipelines.len(), f.binaries.len(), f.end, size()), (1, 2, 5005, before));
        let (d, mut f, _) = put(f, b"three", &[(b"c", b"third")]);
        assert_eq!(d, None);
        // Binaries the driver refused: kept again, and the newer ones found from then on.
        f.forget(b"one");
        let (d, f, _) = put(f, b"one", &[(b"shared", b"other"), (b"a", b"again")]);
        assert_eq!(d, Some((b"other".to_vec(), 1)));
        drop(f);
        let f = open(&p, b"driver 1", true);
        assert_eq!((f.pipelines.len(), f.binaries[&b"shared"[..]].1), (2, 5));
        drop(f);
        let f = open(&p, b"driver 2", true);
        assert_eq!((f.pipelines.len(), f.binaries.len(), f.end, std::fs::metadata(&p).unwrap().len()), (0, 0, 0, 0));
        // What nobody asks for any more: left out from the next start on, but for what others are made of, too.
        let f = open(&p, b"driver 1", true);
        let (_, f, _) = put(f, b"one", &[(b"shared", b"other"), (b"a", b"again")]);
        let (_, f, _) = put(f, b"four", &[(b"shared", b""), (b"d", b"fourth")]);
        assert_eq!((f.pipelines.len(), f.binaries.len()), (2, 3));
        let b = all(f);
        b.version(1);
        b.name(44, b"four");
        let f = b.file.into_inner();
        // (The same version, not settled yet, comes back: nothing is lost by that.)
        drop(f);
        let f = open(&p, b"driver 1", true);
        assert_eq!((f.version, f.older.as_ref().map(|o| o.len()), f.pipelines.len()), (Some(1), Some(2), 2));
        let (n, f) = settled(f, 1, 44, None);
        assert_eq!((n, f.pipelines.len(), f.binaries.len()), (1, 1, 2));
        drop(f);
        let f = open(&p, b"driver 1", true);
        assert_eq!((f.pipelines.len(), f.binaries.len(), f.pipelines.contains_key(&b"four"[..]), f.older.is_none()), (1, 2, true, true));
        // Settled, it stays as it is; the next version leaves out what it doesn't ask for, not what it made itself.
        let (n, f) = settled(f, 1, 0, None);
        assert_eq!((n, f.pipelines.len()), (0, 1));
        let (n, f) = settled(f, 2, 0, Some(b"five"));
        assert_eq!((n, f.pipelines.len(), f.pipelines.contains_key(&b"five"[..])), (1, 1, true));
        drop(f);
        let f = open(&p, b"driver 2", true);
        // Mostly dead: swept at the next start.
        let large = vec![1u8; 50 << 20];
        let (_, mut f, _) = put(f, b"one", &[(b"big", &large), (b"b", b"second")]);
        f.forget(b"one");
        let (_, mut f, _) = put(f, b"one", &[(b"big", &large), (b"b", b"other")]);
        f.forget(b"one");
        let (_, f, _) = put(f, b"one", &[(b"big", b"small"), (b"b", b"third")]);
        assert!(f.end > 100 << 20);
        drop(f);
        let f = open(&p, b"driver 2", true);
        assert_eq!((f.pipelines.len(), f.binaries.len(), f.end, std::fs::metadata(&p).unwrap().len()), (1, 2, 10, 10));
        let (_, f, _) = put(f, b"two", &[(b"b", b""), (b"shared", b"new")]);
        drop(f);
        let (d, f, _) = put(open(&p, b"driver 2", false), b"none", &[(b"nothing", b"")]);
        assert_eq!((d, f.uses[&b"b"[..]]), (Some((b"new".to_vec(), 1)), 2));
        drop(f);
        away();
    }

    /// What the file holds deflated comes back as a frame any reader of zstd's takes, whole and in blocks as large as one may be.
    #[test]
    fn a_program_is_kept_without_the_dictionary() {
        use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};
        for n in [0usize, 5, BLOCK, 3 * BLOCK + 17] {
            let x: Vec<u8> = (0..n).map(|i| (i * i % 251) as u8).collect();
            let kept = [DEFLATED, &(n as u32).to_le_bytes(), &miniz_oxide::deflate::compress_to_vec(&x, 6)].concat();
            let o = framed(&kept).unwrap();
            assert_eq!((packed_with(&o), &o[..4]), (None, &(n as u32).to_le_bytes()[..]));
            let (mut f, mut from) = (FrameDecoder::new(), &o[4..]);
            f.init(&mut from).unwrap();
            f.decode_blocks(&mut from, BlockDecodingStrategy::All).unwrap();
            assert_eq!(f.collect().unwrap(), x);
        }
        // What isn't of that form is left as it is.
        assert_eq!((framed(b"anything"), framed(b"DEFLATED")), (None, None));
        assert_eq!((packed_with(b"\0\0\0\0anything"), packed_with(b""), dictionary_number(b"")), (None, None, None));
        assert!(is_dictionary(b"\x23\x4d_NVDICT_\xff") && !is_dictionary(b"\x23\x4d"));
    }
}
