//! What the card reads over the bus (diagnostics; docs/native/TESTING.md): the game's memory of the processor's kind that draws and
//! dispatches lead to, by who allocated it. `SOTC_FAR=1` notes the game's allocations and their callers; `native far` then looks at
//! what a tenth of a second's draws and dispatches are told, follows the tables, and writes `far.txt` into the run's folder. (How
//! the decals' tables were found, 2026-12-23. Tables two steps away may be the processor's own: the card needn't read all it finds.)

use super::core;
use super::patch::{callers, own};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering::Relaxed;

own! {
    take(also): 0x12820, fn(u64, u32, u64, u64) -> u64, take;
}

pub fn wanted() -> bool {
    std::env::var("SOTC_FAR").is_ok_and(|v| v == "1")
}

/// Where each block begins: its bytes, the heap's number it was asked of, who asked.
static BLOCKS: Mutex<BTreeMap<u64, (u64, u32, Vec<u64>)>> = Mutex::new(BTreeMap::new());

extern "sysv64" fn take(bytes: u64, number: u32, alignment: u64, tag: u64) -> u64 {
    let a = own::take().map_or(0, |f| f(bytes, number, alignment, tag));
    if super::memory::shown(a) {
        BLOCKS.lock().insert(a, (bytes, number, callers(6)));
    }
    a
}

pub fn look() {
    gnm::tape::ASK.store(true, Relaxed);
    std::thread::spawn(|| {
        std::thread::sleep(std::time::Duration::from_millis(100));
        gnm::tape::ASK.store(false, Relaxed);
        let told = std::mem::take(&mut *gnm::tape::TOLD.lock());
        // Each address found: how deep, how often, whose.
        let mut found: BTreeMap<u64, (u32, u32)> = BTreeMap::new();
        for w in &told {
            for i in 0..w.len().saturating_sub(1) {
                follow(w[i] as u64 | (w[i + 1] as u64) << 32, 0, &mut found);
            }
        }
        let blocks = BLOCKS.lock();
        // By who asked for the block: places at each depth, how often they were told, the block's bytes, one example.
        let mut by: BTreeMap<String, ([u32; 3], [u32; 3], u64, u64)> = BTreeMap::new();
        found.retain(|a, _| super::memory::shown(*a));
        for (&a, &(deep, n)) in &found {
            let b = blocks.range(..=a).next_back().filter(|(at, b)| a - **at < b.0);
            let who = b.map_or("not known".to_string(), |(_, b)| format!("{} bytes of heap {}, by {:x?}", if b.0 > 4096 { "many".into() } else { b.0.to_string() }, b.1, b.2));
            let e = by.entry(who).or_default();
            e.0[deep as usize] += 1;
            e.1[deep as usize] += n;
            e.2 = b.map_or(0, |x| x.1.0);
            e.3 = a;
        }
        let mut l: Vec<_> = by.into_iter().collect();
        l.sort_by_key(|x| std::cmp::Reverse(x.1.1));
        let text: String = l.iter().map(|(who, (places, times, bytes, a))| format!("places {places:?} told {times:?} (one: {a:#x} in a block of {bytes})  {who}\n")).collect();
        let Some(to) = crate::run_dir().map(|d| d.join("far.txt")) else { return };
        crate::info!("native: {} sets of registers led to {} places in the processor's memory: far.txt", told.len(), found.len());
        if let Err(e) = std::fs::write(&to, text) {
            crate::warn!("native: {}: {e}", to.display());
        }
    });
}

fn follow(a: u64, deep: u32, found: &mut BTreeMap<u64, (u32, u32)>) {
    if a & 3 != 0 || a < 0x1_0000_0000 || core().space.read(a).is_none() {
        return;
    }
    let e = found.entry(a).or_insert((deep, 0));
    e.1 += 1;
    if e.1 > 1 || deep == 2 {
        return;
    }
    // (A frame's own tables, and those with a copy on the card, are followed too: they may lead there.)
    for i in (0..0x100).step_by(8) {
        if let (Some(x), Some(y)) = (core().space.read(a + i), core().space.read(a + i + 4)) {
            // (An address, or the first half of a buffer's description, whose stride stands above it.)
            follow(x as u64 | (y as u64 & 0xFFF) << 32, deep + 1, found);
        }
    }
}
