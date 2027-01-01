//! A check for tests: `native sounds N` writes down the next N sounds the game begins, by the names its makers gave them, and from where in its code (`SoundSystemSndx::PlaySound`, 0xa5f6c0). What begins more often at
//! a higher frame rate is found that way (`docs/native/TESTING.md`).
use super::patch::{base, callers, own, rd};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

own! {
    play(also): 0xa5f6c0, fn(u64, u32, u32, u64) -> u32, play;
}
/// The sounds by the numbers made of their names.
const FIND: u64 = 0xb09f70;
const TABLE: u64 = 0x7270;

pub static TELL: AtomicU32 = AtomicU32::new(0);

extern "sysv64" fn play(system: u64, name: u32, starts: u32, said: u64) -> u32 {
    let r = own::play().map_or(u32::MAX, |f| f(system, name, starts, said));
    if TELL.load(Relaxed) > 0 {
        TELL.fetch_sub(1, Relaxed);
        // SAFETY: the game's own table of its sounds, looked through by its own function, which this one has just done itself.
        let named = unsafe {
            let find: extern "sysv64" fn(u64, u32) -> u64 = std::mem::transmute(base() + FIND);
            let e = find(system + TABLE, name);
            if e == 0 { format!("{name:#x}?") } else { std::ffi::CStr::from_ptr(rd::<u64>(e) as *const i8).to_string_lossy().into_owned() }
        };
        // (Only what lies behind a call.)
        // SAFETY: the game's code, before an address within it.
        let from: Vec<String> = callers(160).into_iter().filter(|v| *v > 16 && unsafe { rd::<u8>(base() + v - 5) == 0xE8 || rd::<u8>(base() + v - 2) == 0xFF || rd::<u8>(base() + v - 3) == 0xFF }).take(7).map(|v| format!("{v:x}")).collect();
        crate::info!("native: sound {named} ({}) from {}", if r == u32::MAX { "refused" } else { "begins" }, from.join(" "));
    }
    r
}
