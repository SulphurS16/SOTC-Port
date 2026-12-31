//! What the game's music does, for the log: a player hears that a piece is missing, but nobody could say why (a report on 0.1.0, 2026-12-31: silence at times on colossus 1 and 3).
//!
//! The game holds up to three pieces at once: one fades out while the next is opened (0x83dbc0). Each has a name, a stream (one of three, `adpcm` as on the PS2) and a phase. What is asked for while
//! none is free, or can't be started, is given up without a word.

use crate::native::patch::{base, rd};

/// The three pieces, 0x48 bytes each: the stream's number, flags, the phase; where its description is, whose first word leads to the name.
const PIECES: u64 = 0x329_35F0;
const PIECE: u64 = 0x48;
/// (0x15cec40)
const PHASES: [&str; 10] = ["nothing", "to open", "opening", "ready", "to play", "playing", "to fade out", "to close", "closing", "closed"];

#[derive(Clone, Copy, PartialEq)]
struct Piece {
    stream: i32,
    phase: i32,
    name: u64,
}

fn name(p: u64) -> String {
    // SAFETY: a description of the game's, which stays for good: its first word leads to a text that ends in a zero.
    unsafe {
        let t: u64 = if p != 0 { rd(p) } else { 0 };
        if t == 0 { "?".into() } else { std::ffi::CStr::from_ptr(t as *const _).to_string_lossy().chars().take(40).collect() }
    }
}

/// Four times a second: what has changed since.
pub fn look() {
    static BEFORE: parking_lot::Mutex<[Option<Piece>; 3]> = parking_lot::Mutex::new([None; 3]);
    if base() == 0 {
        return;
    }
    let mut before = BEFORE.lock();
    for (i, b) in before.iter_mut().enumerate() {
        let at = base() + PIECES + i as u64 * PIECE;
        // SAFETY: the game's own table, numbers read as they stand.
        let p = unsafe { Piece { stream: rd(at), phase: rd(at + 8), name: rd(at + 0x30) } };
        let was = b.replace(p);
        if !(0..PHASES.len() as i32).contains(&p.phase) || was == Some(p) || (was.is_none_or(|w| w.phase == 0) && p.phase == 0) {
            continue;
        }
        crate::info!("music: {i} {}: {}{}", name(p.name), PHASES[p.phase as usize], if p.phase == 0 { String::new() } else { format!(", stream {}", p.stream) });
        if p.phase != 0 && p.stream == -1 {
            crate::warn!("music: {} got no stream: the game leaves it out", name(p.name));
        }
    }
}
