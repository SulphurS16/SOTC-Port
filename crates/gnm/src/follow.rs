//! Every table a frame's programs read, written out, to find what in them follows the camera (`native tables`, read by
//! `tools/run/follows.py`): for the pictures between frames, which are drawn from a frame's own lists with the camera moved on. A test,
//! and slow.

use crate::Core;
use crate::programs::Program;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicU32, Ordering::*};

/// How many uses of each program are still written out; 0: none.
pub static USES: AtomicU32 = AtomicU32::new(0);
static OUT: Mutex<Option<(std::io::BufWriter<std::fs::File>, HashMap<usize, u32>)>> = Mutex::new(None);
/// Words of a buffer that are written out at most.
const BUFFER: u64 = 8192;

pub fn begin(file: &std::path::Path, uses: u32) -> std::io::Result<()> {
    *OUT.lock() = Some((std::io::BufWriter::new(std::fs::File::create(file)?), HashMap::new()));
    USES.store(uses, Release);
    Ok(())
}
pub fn end() -> usize {
    USES.store(0, Release);
    OUT.lock().take().map_or(0, |(mut f, n)| {
        f.flush().ok();
        n.len()
    })
}
#[inline]
pub fn on() -> bool {
    USES.load(Relaxed) > 0
}

/// One draw's or dispatch's program with its registers: a line for it, then one for each table and buffer it reads: the way there, the address, the first byte, the words.
pub fn write(core: &Core, p: &'static Program, user: &[u32], part: &str) {
    let mut g = OUT.lock();
    let Some((f, seen)) = g.as_mut() else { return };
    let n = seen.entry(p as *const Program as usize).or_default();
    if *n >= USES.load(Relaxed) {
        return;
    }
    *n += 1;
    let tables = core.tables();
    let read = |a: u64| tables.word(a);
    let mut text = format!("P {} | {part} | {}\n", p.name.replace("a program ", ""), user.iter().map(|x| format!("{x:x}")).collect::<Vec<_>>().join(" "));
    let Some(s) = core.programs.shader(p) else { return };
    for (way, base, from, to) in s.reach.list(user, &read) {
        let w: Vec<u32> = (from / 4..to.min(from + 4 * BUFFER) / 4).map_while(|i| read(base + 4 * i)).collect();
        if !w.is_empty() {
            text += &format!("T {way} {base:x} {from:x} {}\n", w.iter().map(|x| format!("{x:x}")).collect::<Vec<_>>().join(" "));
        }
    }
    f.write_all(text.as_bytes()).ok();
}
