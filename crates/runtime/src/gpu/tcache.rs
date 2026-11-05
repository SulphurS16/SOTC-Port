//! The translation cache on disk (`tune trans_cache`, default 1): every
//! shader translation a session makes -- a command's preparation
//! (`shaders::prepare`) or the pipeline manifest's replay -- is appended,
//! its translator outputs and its SPIR-V packed (`spvpack`), to
//! `translation-cache.bin` beside the pipeline cache, and later sessions of
//! the same build (`manifest::build_identity`) start with all of them in
//! the translation cache, packed until a command uses one. The manifest's
//! replay translates only once per build: before this, each later session
//! translated every shader again at first sight -- the Shrine's load after
//! Continue ~780 translations, ~0.5 s of its worst frame (runs
//! 20261025-181507, -182613). One thread loads the file at start (inserting
//! only what the session has not translated meanwhile), then appends what
//! the session translates; the threads that translate only send it. The
//! file starts anew for another build, another layout or past `MAX_BYTES`;
//! a record cut short at the end (a session that ended while writing) is
//! dropped.

use super::shaders::Spirv;
use gcn::translate::spec_io::{Reader, Writer};
use gcn::translate::{Binding, BindingKind, ControlFlow, Output};
use parking_lot::Mutex;
use std::collections::HashSet;
use std::io::{Read, Seek, Write};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, TryRecvError};

const MAGIC: &[u8; 8] = b"SOTCTRC1";
/// Record layout version (bump when `encode` changes).
const VERSION: u32 = 1;
/// A larger file starts anew (~20 KB a translation: ~25,000 of them).
const MAX_BYTES: u64 = 512 << 20;

struct Rec {
    code_hash: u64,
    key_hash: u64,
    page_marks: u8,
    out: Arc<Output>,
    spirv: Spirv,
}

static TX: std::sync::OnceLock<Mutex<Sender<Rec>>> = std::sync::OnceLock::new();

/// Starts the cache at `path`: a thread loads it, then appends this
/// session's translations to it.
pub fn init(path: std::path::PathBuf) {
    // (Probe variants are not kept: measurements with them translate.)
    if crate::tune::get(crate::tune::TRANS_CACHE) == 0 || super::shaders::compile_probe() {
        return;
    }
    let id = super::manifest::build_identity();
    if id.is_empty() {
        return;
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let _ = TX.set(Mutex::new(tx));
    let _ = std::thread::Builder::new().name("trans-cache".into()).spawn(move || run(path, id, rx));
}

/// A translation made now (not with debug captures, not salted): appended
/// unless the file has it.
pub fn note(code_hash: u64, key_hash: u64, page_marks: u8, out: &Arc<Output>, spirv: &Spirv) {
    if super::render::SALTED.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    if let Some(tx) = TX.get() {
        let _ = tx.lock().send(Rec { code_hash, key_hash, page_marks, out: out.clone(), spirv: spirv.clone() });
    }
}

fn header(id: &str) -> Vec<u8> {
    let mut b = Vec::with_capacity(16 + id.len());
    b.extend_from_slice(MAGIC);
    let mut w = Writer(&mut b);
    w.u32(VERSION);
    w.u32(id.len() as u32);
    b.extend_from_slice(id.as_bytes());
    b
}

fn kind_code(k: BindingKind) -> (u8, u32) {
    match k {
        BindingKind::SgprData => (0, 0),
        BindingKind::Buffer(i) => (1, i as u32),
        BindingKind::Image(i) => (2, i as u32),
        BindingKind::StorageImage(i) => (3, i as u32),
        BindingKind::Sampler(i) => (4, i as u32),
        BindingKind::Gds => (5, 0),
        BindingKind::DebugOut => (6, 0),
        BindingKind::Lds => (7, 0),
        BindingKind::DirtyInfo => (8, 0),
        BindingKind::DirtyBits => (9, 0),
        BindingKind::LoopMark => (10, 0),
    }
}

fn kind_of(c: u8, i: u32) -> Option<BindingKind> {
    let i = i as usize;
    Some(match c {
        0 => BindingKind::SgprData,
        1 => BindingKind::Buffer(i),
        2 => BindingKind::Image(i),
        3 => BindingKind::StorageImage(i),
        4 => BindingKind::Sampler(i),
        5 => BindingKind::Gds,
        6 => BindingKind::DebugOut,
        7 => BindingKind::Lds,
        8 => BindingKind::DirtyInfo,
        9 => BindingKind::DirtyBits,
        10 => BindingKind::LoopMark,
        _ => return None,
    })
}

/// A record's payload: key, page marks, outputs, word count, packed SPIR-V.
fn encode(r: &Rec, packed: &[u8]) -> Vec<u8> {
    let o = &r.out;
    let mut b = Vec::with_capacity(48 + 9 * o.bindings.len() + packed.len());
    let mut w = Writer(&mut b);
    w.u64(r.code_hash);
    w.u64(r.key_hash);
    w.u8(r.page_marks);
    w.u32(o.params);
    w.u32(o.mrt_mask);
    w.u8(o.writes_depth as u8 | (o.wave as u8) << 1 | (o.wave64 as u8) << 2);
    w.u8(o.pos_exports);
    w.u8(o.pos_ignored);
    w.u8(match o.control_flow {
        ControlFlow::Straight => 0,
        ControlFlow::Structured => 1,
        ControlFlow::Dispatcher => 2,
    });
    w.u16(o.bindings.len() as u16);
    for bd in &o.bindings {
        let (c, i) = kind_code(bd.kind);
        w.u32(bd.binding);
        w.u8(c);
        w.u32(i);
    }
    w.u32(r.spirv.words() as u32);
    b.extend_from_slice(packed);
    b
}

/// A payload's key, page marks, outputs (without SPIR-V) and packed SPIR-V.
#[allow(clippy::type_complexity)]
fn decode(p: &[u8]) -> Option<((u64, u64), u8, Output, Spirv)> {
    let mut r = Reader(p);
    let key = (r.u64()?, r.u64()?);
    let page_marks = r.u8()?;
    let (params, mrt_mask, flags, pos_exports, pos_ignored) = (r.u32()?, r.u32()?, r.u8()?, r.u8()?, r.u8()?);
    let control_flow = match r.u8()? {
        0 => ControlFlow::Straight,
        1 => ControlFlow::Structured,
        2 => ControlFlow::Dispatcher,
        _ => return None,
    };
    let n = r.u16()? as usize;
    let mut bindings = Vec::with_capacity(n);
    for _ in 0..n {
        let binding = r.u32()?;
        let (c, i) = (r.u8()?, r.u32()?);
        bindings.push(Binding { binding, kind: kind_of(c, i)? });
    }
    let words = r.u32()? as usize;
    let packed = r.0;
    if words == 0 || packed.is_empty() {
        return None;
    }
    let out = Output { spirv: Vec::new(), bindings, params, mrt_mask, writes_depth: flags & 1 != 0, pos_exports, pos_ignored, warnings: Vec::new(), control_flow, wave: flags & 2 != 0, wave64: flags & 4 != 0 };
    Some((key, page_marks, out, Spirv::Packed(std::sync::Arc::new(super::shaders::Packed::new(packed.into(), words)))))
}

/// Reads the file's records into the translation cache; returns the keys
/// it holds and the length of its complete records (None: start anew).
fn load(f: &mut std::fs::File, id: &str) -> Option<(HashSet<(u64, u64)>, u64)> {
    let len = f.metadata().ok()?.len();
    if len > MAX_BYTES {
        crate::info!("translation cache: {} MiB, over {} MiB: started anew", len >> 20, MAX_BYTES >> 20);
        return None;
    }
    let mut rd = std::io::BufReader::with_capacity(1 << 20, &mut *f);
    let hdr = header(id);
    let mut got = vec![0u8; hdr.len()];
    if rd.read_exact(&mut got).is_err() || got != hdr {
        if len > 0 {
            crate::info!("translation cache: another build or layout, started anew");
        }
        return None;
    }
    let (mut known, mut end, mut bytes) = (HashSet::new(), hdr.len() as u64, 0u64);
    let mut lenb = [0u8; 4];
    while rd.read_exact(&mut lenb).is_ok() {
        let n = u32::from_le_bytes(lenb) as usize;
        let mut p = vec![0u8; n];
        if rd.read_exact(&mut p).is_err() {
            break;
        }
        let Some((key, page_marks, out, spirv)) = decode(&p) else { break };
        bytes += spirv.held();
        super::shaders::insert_loaded(key.0, key.1, out, spirv, page_marks);
        known.insert(key);
        end += 4 + n as u64;
    }
    if end < len {
        crate::info!("translation cache: {} bytes after the last complete record dropped", len - end);
    }
    crate::info!("translation cache: {} translations of earlier sessions loaded ({} MiB of packed SPIR-V)", known.len(), bytes >> 20);
    Some((known, end))
}

fn run(path: std::path::PathBuf, id: String, rx: Receiver<Rec>) {
    let t0 = std::time::Instant::now();
    let opened = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&path);
    let mut f = match opened {
        Ok(f) => f,
        Err(e) => {
            crate::warn!("translation cache {}: {e} (translations not kept)", path.display());
            return;
        }
    };
    let (mut known, end) = match load(&mut f, &id) {
        Some(k) => k,
        None => {
            let h = header(&id);
            if f.set_len(0).and_then(|_| f.seek(std::io::SeekFrom::Start(0))).and_then(|_| f.write_all(&h)).is_err() {
                crate::warn!("translation cache {}: cannot be written (translations not kept)", path.display());
                return;
            }
            (HashSet::new(), h.len() as u64)
        }
    };
    if f.set_len(end).and_then(|_| f.seek(std::io::SeekFrom::Start(end)).map(|_| ())).is_err() {
        crate::warn!("translation cache {}: cannot be appended to (translations not kept)", path.display());
        return;
    }
    crate::info!("translation cache: ready in {:.2} s", t0.elapsed().as_secs_f64());
    let mut out = std::io::BufWriter::with_capacity(1 << 20, f);
    let (mut added, mut size, mut logged) = (0usize, end, 0usize);
    // (Written as they come; flushed whenever none is waiting.)
    let mut next = rx.recv().ok();
    while let Some(r) = next {
        if size < MAX_BYTES && known.insert((r.code_hash, r.key_hash)) {
            let packed: Arc<[u8]> = match &r.spirv {
                Spirv::Packed(p) => p.bytes.clone(),
                Spirv::Plain(w) => super::spvpack::pack(w).into(),
            };
            let p = encode(&r, &packed);
            if out.write_all(&(p.len() as u32).to_le_bytes()).and_then(|_| out.write_all(&p)).is_err() {
                crate::warn!("translation cache: a write failed (no more translations kept)");
                return;
            }
            added += 1;
            size += 4 + p.len() as u64;
        }
        next = match rx.try_recv() {
            Ok(r) => Some(r),
            Err(TryRecvError::Empty) => {
                let _ = out.flush();
                if added >= logged + 1000 {
                    logged = added;
                    crate::info!("translation cache: {added} translations added this session ({} MiB in the file)", size >> 20);
                }
                rx.recv().ok()
            }
            Err(TryRecvError::Disconnected) => None,
        };
    }
    let _ = out.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_round_trip() {
        let words: Vec<u32> = (0..300u32).map(|i| 0x0723_0203 ^ i.wrapping_mul(0x9E37_79B9)).collect();
        let out = Output {
            spirv: Vec::new(),
            bindings: vec![Binding { binding: 0, kind: BindingKind::SgprData }, Binding { binding: 3, kind: BindingKind::Buffer(2) }, Binding { binding: 9, kind: BindingKind::DirtyBits }, Binding { binding: 12, kind: BindingKind::Sampler(5) }],
            params: 7,
            mrt_mask: 0b101,
            writes_depth: true,
            pos_exports: 3,
            pos_ignored: 2,
            warnings: Vec::new(),
            control_flow: ControlFlow::Structured,
            wave: false,
            wave64: true,
        };
        let r = Rec { code_hash: 0x1122_3344_5566_7788, key_hash: 0x99aa_bbcc_ddee_ff00, page_marks: 3, out: Arc::new(out), spirv: Spirv::Plain(Arc::new(words.clone())) };
        let packed = super::super::spvpack::pack(&words);
        let p = encode(&r, &packed);
        let (key, marks, o, s) = decode(&p).unwrap();
        assert_eq!(key, (r.code_hash, r.key_hash));
        assert_eq!(marks, 3);
        assert_eq!(s.unpack().into_owned(), words);
        assert_eq!((o.params, o.mrt_mask, o.writes_depth, o.pos_exports, o.pos_ignored, o.control_flow, o.wave, o.wave64), (7, 0b101, true, 3, 2, ControlFlow::Structured, false, true));
        assert_eq!(o.bindings.iter().map(|b| (b.binding, b.kind)).collect::<Vec<_>>(), r.out.bindings.iter().map(|b| (b.binding, b.kind)).collect::<Vec<_>>());
        assert!(decode(&p[..p.len() - packed.len()]).is_none());
    }
}
