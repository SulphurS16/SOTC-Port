//! `sotc --prepare`: all shader programs of the game are compiled for this PC's card before it is played, and kept on the disk. The launcher asks for it once the player presses Prepare Shaders, never by
//! itself (the owner, 2026-12-28), and says how far it is. (After another port, `ifl --prepare`: a new player never waits for one in play, from the first logo on. In the game the loading
//! screen still waits for those play is known to need, `hold`, should somebody not want to wait.) `sotc --prepared` says `ready` if all of that is there, and makes nothing.
//!
//! The game itself is started for that, without a window, silent, slow and with a folder of its own for saves: its engine loads all its programs from the player's files in the first ten
//! seconds. On the standard output stand `<done> <of>`, a line whenever that changes, and at the end `ready`. First come those the lists name, then the half nobody was ever seen to use: an effect no
//! test run had met cost another port 169 ms in one frame of its owner's sixth minute. It ends early when its standard input is closed (the launcher starts the game, or is gone) or when the
//! game is started: orderly, for what is being compiled as a program is killed counts as having crashed the driver at the next start (`gpu::guard`). What is made by then is kept.
//!
//! In play itself nothing is compiled that nothing asked for: those programs held up the ones that were needed (that port's finding too, 2026-12-26).

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

pub static ON: AtomicBool = AtomicBool::new(false);
/// Only whether everything is there is asked (`--prepared`): `start` answers with one of the two below.
pub static LOOKS: AtomicBool = AtomicBool::new(false);
/// The player started the game past the launcher, which is there: where this card isn't prepared yet, `start` says so instead of going on.
pub static ASKS: AtomicBool = AtomicBool::new(false);
/// The engine has loaded all it has to: its own frames, which nobody sees, only take time from now on.
static RESTS: AtomicBool = AtomicBool::new(false);
/// Called where a frame of the engine's begins. (Without a window nothing else held it: it made 150 frames a second beside the work, on the processor and on the card.)
pub fn rest() {
    if RESTS.load(Relaxed) {
        std::thread::sleep(Duration::from_millis(400));
    }
}
/// What `start` answers then; and what it answers to `--prepare` when all is there.
pub const UNPREPARED: &str = "not prepared for this graphics card yet";
pub const NOTHING: &str = "nothing is left to prepare";

struct State {
    /// How many programs the engine has loaded, and since when no more came.
    count: usize,
    since: Instant,
    /// How far it is, of how many: neither ever goes back.
    done: usize,
    of: usize,
    /// The second time through all of it (`gnm::programs::Programs::through`), of how many: the last part of the way.
    again: Option<usize>,
}
static STATE: parking_lot::Mutex<Option<State>> = parking_lot::Mutex::new(None);
/// What the second time takes of the first (a ninth: 26 s after 227, 2026-12-27).
const SECOND: usize = 9;

/// A line for whoever started it. False: nobody reads it any more.
pub fn say(t: &str) -> bool {
    let mut o = std::io::stdout().lock();
    writeln!(o, "{t}").and_then(|()| o.flush()).is_ok()
}

/// Called four times a second. Whether it is over.
pub fn tick() -> bool {
    let Some(c) = super::CORE.get() else { return false };
    let p = &c.programs;
    let mut s = STATE.lock();
    // (Its threads stay below everybody's priority, unlike behind a loading screen: the player may well be doing something else meanwhile.)
    let s = s.get_or_insert_with(|| State { count: 0, since: Instant::now(), done: 0, of: 0, again: None });
    let n = p.count();
    if n != s.count {
        (s.count, s.since) = (n, Instant::now());
    }
    // (Its 16,753 programs come within ten seconds; a release with fewer has them all once no more came for ten.)
    let there = n > 0 && s.since.elapsed() > Duration::from_secs(if n >= 10_000 { 2 } else { 10 });
    RESTS.store(there, Relaxed);
    let l = p.computes_left();
    let left = l.kept + l.pipelines + l.computes + l.others;
    let now = match s.again {
        None => {
            s.of = s.of.max(left).max(1);
            if there { s.of - left } else { 0 }
        }
        Some(all) => s.of + s.of / SECOND * all.saturating_sub(left) / all.max(1),
    };
    let now = now.max(s.done);
    if (now != s.done || s.done == 0) && !say(&format!("{now} {}", s.of + s.of / SECOND)) {
        return true;
    }
    s.done = now;
    if !there || left > 0 || p.waiting() > 0 || !p.idle() {
        return false;
    }
    if p.through() {
        let l = p.computes_left();
        s.again = Some(l.kept + l.pipelines + l.computes + l.others);
        return false;
    }
    gnm::gpu::CACHE_READ.store(1, Relaxed);
    super::prepared(true);
    // (Nothing needs the translations' words any more, nor what an earlier driver left in its cache.)
    if let Some(t) = p.translations.get() {
        match t.save().and_then(|_| t.slim()) {
            Ok((a, b)) => crate::info!("native: the translations' words are let go: {} MiB, now {}", a >> 20, b >> 20),
            Err(e) => crate::warn!("native: the translations' words stay: {e}"),
        }
    }
    crate::sweep_driver_cache();
    crate::info!("native: all {n} programs of the game are made for this card, {:.0} s after the start", crate::log::elapsed_ms() / 1e3);
    say("ready");
    true
}

/// Whoever started this wants no more of it: its standard input is a pipe that was closed, or the game begins (`wanted`).
#[cfg(windows)]
pub fn listen(end: impl Fn() + Send + Sync + 'static) {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Storage::FileSystem::{FILE_TYPE_PIPE, GetFileType};
    use windows_sys::Win32::System::Console::{GetStdHandle, STD_INPUT_HANDLE};
    use windows_sys::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    let end = std::sync::Arc::new(end);
    // SAFETY: this process's own standard input, only asked what it is.
    let piped = unsafe {
        let h = GetStdHandle(STD_INPUT_HANDLE);
        !h.is_null() && h != INVALID_HANDLE_VALUE && GetFileType(h) == FILE_TYPE_PIPE
    };
    if piped {
        let end = end.clone();
        let _ = std::thread::Builder::new().name("asked to end".into()).spawn(move || {
            let mut b = [0u8; 64];
            while std::io::Read::read(&mut std::io::stdin(), &mut b).is_ok_and(|n| n > 0) {}
            end();
        });
    }
    // SAFETY: an event of the port's own, waited for by a thread of its own.
    let e = unsafe { CreateEventW(std::ptr::null(), 1, 0, wide(END).as_ptr()) } as usize;
    if e != 0 {
        let _ = std::thread::Builder::new().name("the game begins".into()).spawn(move || {
            // SAFETY: as above; the handle stays open for the process's life.
            unsafe { WaitForSingleObject(e as _, INFINITE) };
            end();
        });
    }
}
#[cfg(windows)]
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}
#[cfg(windows)]
const END: &str = "Local\\sotc-prepare-end";
/// Held while it prepares.
pub const HELD: &str = "Local\\sotc-prepare";

/// The game begins: a preparing that is under way ends first, for both would write the same files. (At most eight seconds.)
#[cfg(windows)]
pub fn over_for_the_game() {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{EVENT_MODIFY_STATE, MUTEX_MODIFY_STATE, OpenEventW, OpenMutexW, SetEvent};
    let there = || {
        // SAFETY: whether the port's own mutex exists.
        let h = unsafe { OpenMutexW(MUTEX_MODIFY_STATE, 0, wide(HELD).as_ptr()) };
        !h.is_null() && unsafe { CloseHandle(h) } != 0
    };
    if !there() {
        return;
    }
    // SAFETY: the port's own event.
    unsafe {
        let e = OpenEventW(EVENT_MODIFY_STATE, 0, wide(END).as_ptr());
        if !e.is_null() {
            SetEvent(e);
            CloseHandle(e);
        }
    }
    let t = Instant::now();
    while there() && t.elapsed() < Duration::from_secs(8) {
        std::thread::sleep(Duration::from_millis(50));
    }
}
