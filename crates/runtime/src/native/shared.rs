//! A check for tests (`SOTC_SHARED=1`): the engine hands out memory for a draw's constants through objects of its own that all its jobs share (0x8c0d0: the new address is put into the object, and read from there again when
//! it is told to the card). Two jobs that use the same one at the same moment take each other's addresses: on the console they never met, here they did (the decals, `decals::constants`, issue 14). `native shared` writes
//! into the log which objects two threads used within so many microseconds of each other, how often, and where from.
use super::patch::{base, callers, own, rd};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::time::Instant;

own! {
    fresh(also): 0x8c0d0, fn(u64, i32) -> u64, fresh;
}

/// The renderer's shared objects.
const OBJECTS: u64 = 0x2ee3ce0;
/// As near to each other as what is done between an address's being put down and its being read again takes.
const NEAR_US: f32 = 25.0;
type Use = (u32, Instant, u64);
static LAST: Mutex<BTreeMap<u64, Use>> = Mutex::new(BTreeMap::new());
/// By object and the two places: how often, and the least time between.
static MET: Mutex<BTreeMap<(u64, u64, u64), (u32, f32)>> = Mutex::new(BTreeMap::new());
/// Uses in all, and objects used by more than one thread ever.
static USES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

extern "sysv64" fn fresh(object: u64, bytes: i32) -> u64 {
    // SAFETY: the engine's pointer to its objects, and its own function.
    let globals: u64 = unsafe { rd(base() + OBJECTS) };
    // SAFETY: no arguments, no effect.
    let (me, now) = (unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, Instant::now());
    // (The words on the stack may be left over: only one behind a call to this function counts.)
    // SAFETY: the game's code, before an address within it.
    let from = callers(40).into_iter().find(|v| unsafe { rd::<u8>(base() + v - 5) == 0xE8 && v.wrapping_add_signed(rd::<i32>(base() + v - 4) as i64) == 0x8c0d0 }).unwrap_or(0);
    USES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let before = LAST.lock().insert(object, (me, now, from));
    if let Some((who, then, there)) = before.filter(|b| b.0 != me) {
        let us = now.duration_since(then).as_secs_f32() * 1e6;
        if us < NEAR_US {
            let _ = who;
            let mut m = MET.lock();
            let e = m.entry((object.wrapping_sub(globals), there, from)).or_insert((0, f32::MAX));
            *e = (e.0 + 1, e.1.min(us));
        }
    }
    own::fresh().map_or(0, |f| f(object, bytes))
}

pub fn say() {
    let m = std::mem::take(&mut *MET.lock());
    crate::info!("native: shared objects: {} uses, {} objects; {} met by two threads within {NEAR_US} us", USES.swap(0, std::sync::atomic::Ordering::Relaxed), LAST.lock().len(), m.len());
    for ((o, a, b), (n, us)) in m {
        crate::info!("native:   object +{o:x}: {n} times, {us:.1} us at the least, from {a:x} and then {b:x}");
    }
}
