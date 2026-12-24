//! The C library of a PS4 game, natively.
//!
//! A game brings Sony's C and C++ library along (`libc.prx`) and calls it for strings, numbers, printing, maths, time, sorting, what C++ needs at run time, and to hand on its own memory
//! functions. These are the port's own functions for all of that, for every system: written from the C and C++ standards and the Itanium C++ ABI, with the habits games may count on (what
//! `rand` gives, in which order `qsort` leaves equals, what a comparison returns) taken from how the original behaves; the port can hold them against it (`BB_CLIB=check`, `clibcheck.rs`).
//!
//! All functions have the game's calling convention (System V), whatever the system. A wide character has two bytes there, `long` has eight.
//!
//! What the library itself needs from outside is a `Host`: the threads' error number, where text goes, files, the clock's zone, how the game ends.

/// Functions with the game's calling convention: System V on x86; elsewhere, where the game's code comes translated, the system's own.
#[cfg(target_arch = "x86_64")]
macro_rules! game {
    ($( $(#[$m:meta])* fn $n:ident ( $( $a:ident : $t:ty ),* $(,)? ) $( -> $r:ty )? $b:block )*) => { $(
        $(#[$m])*
        #[allow(unused_unsafe, unused_variables, clippy::missing_safety_doc)]
        pub unsafe extern "sysv64" fn $n( $( $a : $t ),* ) $( -> $r )? { unsafe { $b } }
    )* };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! game {
    ($( $(#[$m:meta])* fn $n:ident ( $( $a:ident : $t:ty ),* $(,)? ) $( -> $r:ty )? $b:block )*) => { $(
        $(#[$m])*
        #[allow(unused_unsafe, unused_variables, clippy::missing_safety_doc)]
        pub unsafe extern "C" fn $n( $( $a : $t ),* ) $( -> $r )? { unsafe { $b } }
    )* };
}
/// The type of such a function.
#[cfg(target_arch = "x86_64")]
macro_rules! game_fn {
    ($($t:tt)*) => { unsafe extern "sysv64" $($t)* };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! game_fn {
    ($($t:tt)*) => { unsafe extern "C" $($t)* };
}
/// Names functions for `table`: `functions!(l, a, b, c = "_Name")`.
macro_rules! functions {
    ($l:expr, $( $f:ident $( = $name:literal )? ),* $(,)?) => {
        $( $l.push((functions!(@ $f $( $name )?), $f as *const () as usize as u64, false)); )*
    };
    (@ $f:ident) => { stringify!($f) };
    (@ $f:ident $name:literal) => { $name };
}

pub mod cxx;
pub mod files;
pub mod heap;
pub mod jump;
pub mod math;
pub mod number;
pub mod print;
pub mod scan;
pub mod sort;
pub mod streams;
pub mod text;
pub mod time;
pub mod unwind;

use std::sync::OnceLock;

/// What the library needs from the port.
pub struct Host {
    /// The calling thread's error number (the kernel's library keeps it).
    pub errno: fn() -> *mut i32,
    /// What is written to the console, and whether as an error.
    pub say: fn(&[u8], bool),
    pub files: &'static (dyn files::Files + Sync),
    /// How far local time is ahead of the world's at a moment (seconds since 1970), in seconds, and whether that is summer time.
    pub zone: fn(i64) -> (i32, bool),
    /// The game ends by itself, with a number.
    pub exit: fn(i32) -> !,
    /// It gives up: why.
    pub stop: fn(&str) -> !,
    /// The module a piece of code belongs to: where it lies, and where its table of frames (`.eh_frame_hdr`) does.
    pub module: fn(u64) -> Option<unwind::Module>,
}
static HOST: OnceLock<Host> = OnceLock::new();

/// Before the first call of any function.
pub fn begin(h: Host) {
    let _ = HOST.set(h);
}
/// None in the crate's own tests.
pub(crate) fn host() -> Option<&'static Host> {
    HOST.get()
}
pub(crate) fn stop(why: &str) -> ! {
    match host() {
        Some(h) => (h.stop)(why),
        None => panic!("{why}"),
    }
}

pub const EBADF: i32 = 9;
pub const EINVAL: i32 = 22;
pub const ERANGE: i32 = 34;
pub const EILSEQ: i32 = 86;

pub(crate) fn set_errno(n: i32) {
    if let Some(h) = host() {
        // SAFETY: the calling thread's own word.
        unsafe { *(h.errno)() = n };
    }
}

/// Everything there is, by the names the game asks with: name, address, whether it is data.
pub fn table() -> Vec<(&'static str, u64, bool)> {
    let mut l = Vec::new();
    text::table(&mut l);
    sort::table(&mut l);
    number::table(&mut l);
    math::table(&mut l);
    print::table(&mut l);
    scan::table(&mut l);
    time::table(&mut l);
    heap::table(&mut l);
    files::table(&mut l);
    jump::table(&mut l);
    cxx::table(&mut l);
    streams::table(&mut l);
    l
}
