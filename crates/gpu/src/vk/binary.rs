//! Compiled pipelines kept by the port itself (VK_KHR_pipeline_binary), so that a start doesn't depend on the driver's own cache.
//!
//! NVIDIA's driver keeps what it compiles in a cache of its own, about a gigabyte for every Vulkan program on the PC together; once other
//! programs have filled it, more is compiled again at the next start (2026-12-20: the game stood still for 20 s when the world first showed,
//! mended by the order in which the helpers work). Correction of 2026-12-21: the pipeline cache handed to the driver does hold the parts
//! (`gnm/examples/partcache.rs`: 600 parts 45 ms each cold, 0.11 ms each with our cache file, 1.97 ms with only NVIDIA's own disk cache);
//! the "parts" milliseconds in the 2 s lines are summed over 16 threads that wait for each other in the driver.
//! Here each pipeline made is asked for its binaries, which go into a file of ours (`native-binaries.bin` beside the pipeline cache); the next
//! time the same pipeline is wanted it is made from them, without compiling.
//!
//! The file: "SOTCBINS", the driver's global key (its size, 32 bytes), then records: the pipeline's key (its size, 32 bytes), how many binaries, and
//! each binary's key (its size, 32 bytes), its length (u64) and its data. Another driver (another global key) starts the file anew.

use ash::vk;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::c_void;
use std::io::{Read, Seek, SeekFrom, Write};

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
const MAGIC: &[u8; 8] = b"SOTCBINS";

type Handle = u64;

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

struct File {
    file: Option<std::fs::File>,
    /// Pipeline key -> where its record lies and how long it is.
    index: HashMap<Vec<u8>, (u64, u32)>,
    end: u64,
}

pub(crate) struct Binaries {
    device: vk::Device,
    create: CreateBinaries,
    destroy: DestroyBinary,
    key: GetKey,
    data: GetData,
    release: ReleaseData,
    file: Mutex<File>,
    /// Made from binaries, compiled and kept, compiled and not kept.
    pub(crate) counts: [std::sync::atomic::AtomicU64; 3],
}

// SAFETY: the device's functions may be called from any thread; the file is behind its lock.
unsafe impl Send for Binaries {}
unsafe impl Sync for Binaries {}

impl Binaries {
    /// # Safety
    /// `dev` has the extension and its feature on.
    pub(crate) unsafe fn new(instance: &ash::Instance, dev: &ash::Device, path: Option<std::path::PathBuf>) -> Option<Binaries> {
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
                file: Mutex::new(File { file: None, index: HashMap::new(), end: 0 }),
                counts: Default::default(),
            }
        };
        let mut global = Key::new();
        // SAFETY: the device's global key.
        if unsafe { (b.key)(b.device, std::ptr::null(), &mut global) } != vk::Result::SUCCESS {
            return None;
        }
        if let Some(p) = path {
            *b.file.lock() = open(&p, global.bytes());
        }
        Some(b)
    }

    /// How many pipelines the file holds, and its size in bytes.
    pub(crate) fn held(&self) -> (usize, u64) {
        let f = self.file.lock();
        (f.index.len(), f.end)
    }

    /// Makes a pipeline from its create info (`info`: a pointer to the Vk*PipelineCreateInfo whose `next` this may change; `next`: where that
    /// field is). `make(flags2, cache)` creates it: with the extra flags of pipeline creation (CAPTURE, or 0) and whether the pipeline cache may
    /// be used. From binaries if the file has them; else compiled and its binaries kept.
    ///
    /// # Safety
    /// `info` and `next` belong to a create info that stays alive through the call; `make` creates from it.
    pub(crate) unsafe fn made(&self, info: *const c_void, next: *mut *const c_void, make: &mut dyn FnMut(u64) -> Result<vk::Pipeline, vk::Result>) -> Result<vk::Pipeline, vk::Result> {
        use std::sync::atomic::Ordering::Relaxed;
        let pci = PipelineCreateInfo { ty: PIPELINE_CREATE_INFO, next: info };
        let mut key = Key::new();
        // SAFETY: the caller's create info.
        if unsafe { (self.key)(self.device, &pci, &mut key) } != vk::Result::SUCCESS {
            self.counts[2].fetch_add(1, Relaxed);
            return make(0);
        }
        let kept = self.read(key.bytes());
        if let Some(record) = kept {
            if let Some(p) = unsafe { self.from(&record, next, make) } {
                self.counts[0].fetch_add(1, Relaxed);
                return Ok(p);
            }
        }
        let p = make(CAPTURE)?;
        // SAFETY: a pipeline made with its data captured.
        match unsafe { self.capture(p) } {
            Some(record) => {
                self.write(key.bytes(), &record);
                self.counts[1].fetch_add(1, Relaxed);
            }
            None => {
                self.counts[2].fetch_add(1, Relaxed);
            }
        }
        Ok(p)
    }

    /// A pipeline made from the binaries of a record. None: they didn't do (the record is taken for wrong).
    unsafe fn from(&self, record: &[u8], next: *mut *const c_void, make: &mut dyn FnMut(u64) -> Result<vk::Pipeline, vk::Result>) -> Option<vk::Pipeline> {
        let mut keys = Vec::new();
        let mut data = Vec::new();
        let mut at = 0usize;
        let mut take = |n: usize| -> Option<&[u8]> {
            let s = record.get(at..at + n)?;
            at += n;
            Some(s)
        };
        let count = u32::from_le_bytes(take(4)?.try_into().ok()?);
        for _ in 0..count {
            let size = u32::from_le_bytes(take(4)?.try_into().ok()?);
            let mut k = Key::new();
            k.size = size.min(32);
            k.key[..k.size as usize].copy_from_slice(take(size as usize)?.get(..k.size as usize)?);
            let n = u64::from_le_bytes(take(8)?.try_into().ok()?) as usize;
            let d = take(n)?;
            keys.push(k);
            data.push(Data { size: n, data: d.as_ptr() as *const c_void });
        }
        let kd = KeysAndData { count, keys: keys.as_ptr(), data: data.as_ptr() };
        let info = CreateInfo { ty: CREATE_INFO, next: std::ptr::null(), keys_and_data: &kd, pipeline: vk::Pipeline::null(), create_info: std::ptr::null() };
        let mut handles = vec![0 as Handle; count as usize];
        let mut h = Handles { ty: HANDLES, next: std::ptr::null(), count, binaries: handles.as_mut_ptr() };
        // SAFETY: keys and data as the driver handed them out before.
        if unsafe { (self.create)(self.device, &info, std::ptr::null(), &mut h) } != vk::Result::SUCCESS {
            return None;
        }
        let bi = BinaryInfo { ty: INFO, next: unsafe { *next }, count, binaries: handles.as_ptr() };
        // SAFETY: the caller's create info, its chain lengthened for the call.
        let old = unsafe { std::mem::replace(&mut *next, &bi as *const BinaryInfo as *const c_void) };
        let p = make(0);
        unsafe { *next = old };
        for b in handles {
            // SAFETY: ours, used.
            unsafe { (self.destroy)(self.device, b, std::ptr::null()) };
        }
        p.ok()
    }

    /// The binaries of a pipeline made with its data captured, as a record's body; the captured data let go.
    unsafe fn capture(&self, p: vk::Pipeline) -> Option<Vec<u8>> {
        let info = CreateInfo { ty: CREATE_INFO, next: std::ptr::null(), keys_and_data: std::ptr::null(), pipeline: p, create_info: std::ptr::null() };
        let mut h = Handles { ty: HANDLES, next: std::ptr::null(), count: 0, binaries: std::ptr::null_mut() };
        let mut out = None;
        // SAFETY: the pipeline was made with CAPTURE.
        unsafe {
            if (self.create)(self.device, &info, std::ptr::null(), &mut h) == vk::Result::SUCCESS && h.count > 0 {
                let mut handles = vec![0 as Handle; h.count as usize];
                h.binaries = handles.as_mut_ptr();
                if (self.create)(self.device, &info, std::ptr::null(), &mut h) == vk::Result::SUCCESS {
                    let mut r = Vec::new();
                    r.extend_from_slice(&h.count.to_le_bytes());
                    let mut ok = true;
                    for &b in &handles[..h.count as usize] {
                        let di = DataInfo { ty: DATA_INFO, next: std::ptr::null(), binary: b };
                        let mut k = Key::new();
                        let mut n = 0usize;
                        ok &= (self.data)(self.device, &di, &mut k, &mut n, std::ptr::null_mut()) == vk::Result::SUCCESS;
                        let mut d = vec![0u8; n];
                        ok &= ok && (self.data)(self.device, &di, &mut k, &mut n, d.as_mut_ptr() as *mut c_void) == vk::Result::SUCCESS;
                        r.extend_from_slice(&k.size.to_le_bytes());
                        r.extend_from_slice(k.bytes());
                        r.extend_from_slice(&(n as u64).to_le_bytes());
                        r.extend_from_slice(&d[..n.min(d.len())]);
                    }
                    for &b in &handles[..h.count as usize] {
                        (self.destroy)(self.device, b, std::ptr::null());
                    }
                    out = ok.then_some(r);
                }
            }
            let rel = Release { ty: RELEASE, next: std::ptr::null(), pipeline: p };
            let _ = (self.release)(self.device, &rel, std::ptr::null());
        }
        out
    }

    fn read(&self, key: &[u8]) -> Option<Vec<u8>> {
        let mut f = self.file.lock();
        let &(at, n) = f.index.get(key)?;
        let file = f.file.as_mut()?;
        let mut r = vec![0u8; n as usize];
        file.seek(SeekFrom::Start(at)).ok()?;
        file.read_exact(&mut r).ok()?;
        Some(r)
    }

    fn write(&self, key: &[u8], body: &[u8]) {
        let mut f = self.file.lock();
        let end = f.end;
        let Some(file) = f.file.as_mut() else { return };
        let mut head = Vec::with_capacity(40);
        head.extend_from_slice(&(key.len() as u32).to_le_bytes());
        head.extend_from_slice(key);
        head.extend_from_slice(&(body.len() as u32).to_le_bytes());
        let ok = file.seek(SeekFrom::Start(end)).is_ok() && file.write_all(&head).is_ok() && file.write_all(body).is_ok();
        if ok {
            let at = end + head.len() as u64;
            f.index.insert(key.to_vec(), (at, body.len() as u32));
            f.end = at + body.len() as u64;
        } else {
            f.file = None;
        }
    }
}

/// Opens the file of binaries, reading where its records lie; a new one for another driver.
fn open(p: &std::path::Path, global: &[u8]) -> File {
    let mut head = MAGIC.to_vec();
    head.extend_from_slice(&(global.len() as u32).to_le_bytes());
    head.extend_from_slice(global);
    let none = File { file: None, index: HashMap::new(), end: 0 };
    let Ok(mut file) = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(p) else { return none };
    let len = file.metadata().map_or(0, |m| m.len());
    let mut index = HashMap::new();
    let mut end = head.len() as u64;
    let mut first = vec![0u8; head.len()];
    if file.read_exact(&mut first).is_ok() && first == head {
        let mut r = std::io::BufReader::with_capacity(1 << 16, &mut file);
        let mut at = end;
        let mut word = [0u8; 4];
        loop {
            if r.read_exact(&mut word).is_err() {
                break;
            }
            let k = u32::from_le_bytes(word) as usize;
            let mut key = vec![0u8; k.min(64)];
            if k > 64 || r.read_exact(&mut key).is_err() || r.read_exact(&mut word).is_err() {
                break;
            }
            let n = u32::from_le_bytes(word) as u64;
            let body = at + 8 + k as u64;
            if body + n > len || r.seek_relative(n as i64).is_err() {
                break;
            }
            index.insert(key, (body, n as u32));
            at = body + n;
            end = at;
        }
    } else if file.set_len(0).is_err() || file.seek(SeekFrom::Start(0)).is_err() || file.write_all(&head).is_err() {
        return none;
    }
    // (What a run that stopped half way left behind a last record is written over.)
    File { file: Some(file), index, end }
}
