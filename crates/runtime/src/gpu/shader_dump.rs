//! Development aid: disassembles each distinct shader once into the run dir
//! (with its code words as `.bin` and the SPIR-V of each translation, see
//! `shaders`). On by default in the development layout only
//! (`SOTC_SHADER_DUMP=0|1` overrides: `programs_on`). The GPU threads only
//! copy a program's words: a background thread decodes, lists and writes
//! them -- listed on the GPU threads they cost ~1 ms each, ~1 s of the
//! Shrine's load (~800 new programs) on the async compute queue the frame
//! waits for (run 20261025-182613); files created there cost milliseconds
//! more.

use parking_lot::Mutex;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

static SEEN: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
/// The run's shader directory (other diagnostics write beside it).
pub static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
static PROGRAMS: AtomicBool = AtomicBool::new(false);

/// Whether shader programs and their translations are dumped.
pub fn programs_on() -> bool {
    PROGRAMS.load(Ordering::Relaxed)
}

/// Sets the run's shader directory and whether programs are dumped there.
pub fn init(dir: PathBuf, programs: bool) {
    let _ = DIR.set(dir);
    PROGRAMS.store(programs, Ordering::Relaxed);
}

enum Job {
    File(PathBuf, Vec<u8>),
    /// A program's words (exactly its length) and, when it calls a fetch
    /// subroutine through user data, that subroutine's address and words.
    Program { stage: String, addr: u64, user: Vec<u32>, words: Vec<u32>, fetch: Option<(u64, Vec<u32>)> },
}

static WRITER: std::sync::OnceLock<Mutex<std::sync::mpsc::Sender<Job>>> = std::sync::OnceLock::new();

fn send(job: Job) {
    let Some(dir) = DIR.get() else { return };
    let tx = WRITER.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let dir = dir.clone();
        let _ = std::thread::Builder::new().name("shader-dump".into()).spawn(move || {
            let _ = std::fs::create_dir_all(&dir);
            for job in rx {
                match job {
                    Job::File(path, bytes) => {
                        let _ = std::fs::write(path, bytes);
                    }
                    Job::Program { stage, addr, user, words, fetch } => write_program(&dir, &stage, addr, &user, &words, fetch.as_ref()),
                }
            }
        });
        Mutex::new(tx)
    });
    let _ = tx.lock().send(job);
}

/// Writes `bytes` to `name` in the dump directory from a background thread.
pub fn write_file(name: String, bytes: Vec<u8>) {
    if let Some(dir) = DIR.get() {
        send(Job::File(dir.join(name), bytes));
    }
}

/// Returns the guest code words at `addr`, clamped to its mapping.
pub fn code_slice(addr: u64) -> Option<&'static [u32]> {
    let end = {
        let st = crate::mem::map_read();
        let v = st.find(addr)?;
        v.end()
    };
    let words = ((end - addr) / 4).min(1 << 18) as usize;
    Some(unsafe { std::slice::from_raw_parts(addr as *const u32, words) })
}

pub fn dump(stage: &str, addr: u64, user_data: &[u32]) {
    if !programs_on() {
        return;
    }
    {
        let mut g = SEEN.lock();
        if !g.get_or_insert_with(HashSet::new).insert(addr) {
            return;
        }
    }
    let Some((words, fetch_sgpr)) = super::shaders::program_dump_words(addr) else {
        crate::warn!("{stage} shader at {addr:#x} is not mapped");
        return;
    };
    // (The fetch subroutine whose address is in user data: copied now, the
    // guest may unmap it before the writer reads it.)
    let fetch = fetch_sgpr.map(|s| s as usize).filter(|&s| s + 1 < user_data.len()).and_then(|s| {
        let target = (user_data[s] as u64) | ((user_data[s + 1] as u64) << 32);
        super::shaders::program_dump_words(target).map(|(w, _)| (target, w))
    });
    send(Job::Program { stage: stage.to_string(), addr, user: user_data.to_vec(), words, fetch });
}

fn write_program(dir: &std::path::Path, stage: &str, addr: u64, user_data: &[u32], words: &[u32], fetch: Option<&(u64, Vec<u32>)>) {
    let mut text = format!("; {stage} shader at {addr:#x}\n; user data: {:x?}\n", user_data);
    match gcn::decode_program(words) {
        Ok(p) => {
            // The program's code words too, for offline tools (gcn's
            // examples/cfgsurvey.rs).
            let _ = std::fs::write(dir.join(format!("{stage}_{addr:x}.bin")), words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
            text.push_str(&gcn::listing(&p));
            // Follow s_swappc_b64 into the fetch subroutine when its address is in user data.
            for ins in &p {
                if ins.enc == gcn::Enc::Sop1 && ins.op == 33 {
                    let src = ins.ssrc0() as usize;
                    if src + 1 < user_data.len() {
                        let target = (user_data[src] as u64) | ((user_data[src + 1] as u64) << 32);
                        text.push_str(&format!("; s_swappc target s[{}:{}] = {:#x}\n", src, src + 1, target));
                        if let Some((_, w)) = fetch.filter(|f| f.0 == target) {
                            match gcn::decode_program(w) {
                                Ok(f) => text.push_str(&gcn::listing(&f)),
                                Err(e) => text.push_str(&format!("; fetch decode error: {}\n", e.0)),
                            }
                        }
                    }
                }
            }
        }
        Err(e) => text.push_str(&format!("; decode error: {}\n", e.0)),
    }
    let _ = std::fs::write(dir.join(format!("{stage}_{addr:x}.txt")), text);
}
