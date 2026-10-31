//! The analysis cache on disk (`tune ana_cache`, default 1): the shader
//! analyses (`gcn::analysis` plans) a session makes are appended to
//! `analysis-cache.bin` beside the translation cache, and later sessions of
//! the same build (`manifest::build_identity`) take them instead of
//! analyzing again. Translations were kept already (`tcache`), but a
//! translation is found by a key the analysis gives, so every session still
//! analyzed each shader at first sight: ~1 s at ~784 MHz in each colossus
//! load, ~3 s from the title to gameplay, 20% of the graphics thread in the
//! loads' longest submissions (run 20261031-003108). Plans holding the
//! program's own address are not kept (`analysis_io::keepable`: 21 of
//! 4,135 programs read their address, which moves between runs). Keyed by
//! the analysis key's code part (the program's code hash, its fetch
//! shader's, the data-loads variant) and the user SGPR count. One thread
//! loads the file at start, then appends what the session analyzes; the
//! file starts anew for another build or layout or past `MAX_BYTES`, and a
//! record cut short at the end is dropped.

use super::render::FastMap;
use gcn::analysis::Plan;
use gcn::analysis_io;
use gcn::translate::spec_io::{Reader, Writer};
use parking_lot::Mutex;
use std::collections::HashSet;
use std::io::{Read, Seek, Write};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, TryRecvError};

const MAGIC: &[u8; 8] = b"SOTCANA1";
/// A larger file starts anew (plans are ~1-3 KB).
const MAX_BYTES: u64 = 128 << 20;

/// (Code key, user SGPRs.)
pub type Key = (u64, u16);

/// Plans of earlier sessions of this build.
static PLANS: Mutex<Option<FastMap<Key, Arc<Plan>>>> = Mutex::new(None);
static TX: std::sync::OnceLock<Mutex<Sender<(Key, Plan)>>> = std::sync::OnceLock::new();

/// Plans taken from the cache, and analyses made (SOTC_PERF).
pub static TAKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn on() -> bool {
    crate::tune::get(crate::tune::ANA_CACHE) != 0
}

/// Starts the cache at `path`: a thread loads it, then appends this
/// session's analyses to it.
pub fn init(path: std::path::PathBuf) {
    if !on() {
        return;
    }
    let id = super::manifest::build_identity();
    if id.is_empty() {
        return;
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let _ = TX.set(Mutex::new(tx));
    let _ = std::thread::Builder::new().name("ana-cache".into()).spawn(move || run(path, id, rx));
}

/// An earlier session's plan for `key`.
pub fn plan(key: Key) -> Option<Arc<Plan>> {
    if !on() {
        return None;
    }
    let p = PLANS.lock().as_ref()?.get(&key).cloned();
    if p.is_some() {
        TAKEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    p
}

/// Cached plans compared with fresh analyses (`tune ana_cache 2`), and the
/// ones that differed (SOTC_PERF; the first few are logged).
pub static CHECKED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Compares an earlier session's plan with this session's analysis of the
/// same program (at `addr` now).
pub fn check(key: Key, addr: u64, cached: &Plan, fresh: &Plan) {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    analysis_io::encode(cached, &mut a);
    analysis_io::encode(fresh, &mut b);
    CHECKED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if a != b && CHECKED[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        crate::warn!("analysis cache: the plan of {:#x} (key {:#x}, {} user SGPRs) differs from its analysis now ({} / {} bytes)", addr, key.0, key.1, a.len(), b.len());
    }
}

/// A plan made now: appended unless the file has it or it holds the
/// program's address.
pub fn note(key: Key, plan: &Plan) {
    if !on() || !analysis_io::keepable(plan) {
        return;
    }
    if let Some(tx) = TX.get() {
        let _ = tx.lock().send((key, plan.clone()));
    }
}

fn header(id: &str) -> Vec<u8> {
    let mut b = Vec::with_capacity(16 + id.len());
    b.extend_from_slice(MAGIC);
    let mut w = Writer(&mut b);
    w.u32(analysis_io::PLAN_IO_VERSION);
    w.u32(id.len() as u32);
    b.extend_from_slice(id.as_bytes());
    b
}

fn encode(key: Key, plan: &Plan) -> Vec<u8> {
    let mut p = Vec::with_capacity(1024);
    let mut w = Writer(&mut p);
    w.u64(key.0);
    w.u16(key.1);
    analysis_io::encode(plan, &mut p);
    p
}

fn decode(p: &[u8]) -> Option<(Key, Plan)> {
    let mut r = Reader(p);
    let key = (r.u64()?, r.u16()?);
    let plan = analysis_io::decode(&mut r)?;
    r.0.is_empty().then_some((key, plan))
}

fn load(f: &mut std::fs::File, id: &str) -> Option<(HashSet<Key>, u64)> {
    let len = f.metadata().ok()?.len();
    if len > MAX_BYTES {
        crate::info!("analysis cache: {} MiB, over {} MiB: started anew", len >> 20, MAX_BYTES >> 20);
        return None;
    }
    let mut rd = std::io::BufReader::with_capacity(1 << 20, &mut *f);
    let hdr = header(id);
    let mut got = vec![0u8; hdr.len()];
    if rd.read_exact(&mut got).is_err() || got != hdr {
        if len > 0 {
            crate::info!("analysis cache: another build or layout, started anew");
        }
        return None;
    }
    let (mut known, mut end) = (HashSet::new(), hdr.len() as u64);
    let mut lenb = [0u8; 4];
    let mut plans = FastMap::default();
    while rd.read_exact(&mut lenb).is_ok() {
        let n = u32::from_le_bytes(lenb) as usize;
        let mut p = vec![0u8; n];
        if rd.read_exact(&mut p).is_err() {
            break;
        }
        let Some((key, plan)) = decode(&p) else { break };
        plans.insert(key, Arc::new(plan));
        known.insert(key);
        end += 4 + n as u64;
    }
    if end < len {
        crate::info!("analysis cache: {} bytes after the last complete record dropped", len - end);
    }
    let n = plans.len();
    {
        // (Plans this session made meanwhile stay: the same.)
        let mut g = PLANS.lock();
        let m = g.get_or_insert_with(FastMap::default);
        for (k, p) in plans {
            m.entry(k).or_insert(p);
        }
    }
    crate::info!("analysis cache: {n} plans of earlier sessions loaded ({} KiB)", end >> 10);
    Some((known, end))
}

fn run(path: std::path::PathBuf, id: String, rx: Receiver<(Key, Plan)>) {
    let t0 = std::time::Instant::now();
    let opened = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&path);
    let mut f = match opened {
        Ok(f) => f,
        Err(e) => {
            crate::warn!("analysis cache {}: {e} (analyses not kept)", path.display());
            return;
        }
    };
    let (mut known, end) = match load(&mut f, &id) {
        Some(k) => k,
        None => {
            let h = header(&id);
            if f.set_len(0).and_then(|_| f.seek(std::io::SeekFrom::Start(0))).and_then(|_| f.write_all(&h)).is_err() {
                crate::warn!("analysis cache {}: cannot be written (analyses not kept)", path.display());
                return;
            }
            (HashSet::new(), h.len() as u64)
        }
    };
    if f.set_len(end).and_then(|_| f.seek(std::io::SeekFrom::Start(end)).map(|_| ())).is_err() {
        crate::warn!("analysis cache {}: cannot be appended to (analyses not kept)", path.display());
        return;
    }
    crate::info!("analysis cache: ready in {:.2} s", t0.elapsed().as_secs_f64());
    let mut out = std::io::BufWriter::with_capacity(1 << 20, f);
    let (mut added, mut size, mut logged) = (0usize, end, 0usize);
    // (Written as they come; flushed whenever none is waiting.)
    let mut next = rx.recv().ok();
    while let Some((key, plan)) = next {
        if size < MAX_BYTES && known.insert(key) {
            let p = encode(key, &plan);
            if out.write_all(&(p.len() as u32).to_le_bytes()).and_then(|_| out.write_all(&p)).is_err() {
                crate::warn!("analysis cache: a write failed (no more analyses kept)");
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
                    crate::info!("analysis cache: {added} plans added this session ({} KiB in the file)", size >> 10);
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
        let mut plan = Plan::default();
        plan.values.push(gcn::analysis::Prov::User(3));
        plan.inst_dyn.insert(0x20, 0);
        let p = encode((0x1122_3344_5566_7788, 12), &plan);
        let (key, back) = decode(&p).unwrap();
        assert_eq!(key, (0x1122_3344_5566_7788, 12));
        assert_eq!(back.values, plan.values);
        assert_eq!(back.inst_dyn.get(&0x20), Some(&0));
        assert!(decode(&p[..p.len() - 1]).is_none());
        let mut longer = p.clone();
        longer.push(0);
        assert!(decode(&longer).is_none());
    }
}
