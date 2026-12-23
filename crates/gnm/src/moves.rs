//! Programs that move things (particles), and how far each thing went: noted for the pictures between two frames (`shaders::Variant::moves`). How a game's
//! programs are built, and where the notes lie, is the game's own part's to say (`HOW`).

use crate::Core;
use crate::programs::Program;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// The words such a program finds in its user registers from `shaders::MOVES_WORDS` on, for this dispatch (its registers, which of their pointers leads to its
/// lists). None: it notes nothing this time.
pub type Words = fn(&Core, &[u32; 16], u32) -> Option<[u32; 12]>;
/// How the game's programs that move things are built, and who says where their notes lie.
pub static HOW: OnceLock<(shaders::Moves, Words)> = OnceLock::new();
/// Whether anything is noted.
pub static ON: AtomicBool = AtomicBool::new(false);
/// Dispatches of programs that move things: all, those whose noting edition isn't made yet, those the game's part had no notes for.
pub static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The edition of a program that takes notes, and all sixteen of its words, where it does.
pub(crate) fn noting(core: &Core, p: &'static Program, edition: u8, user: &[u32; 16]) -> Option<(u8, [u32; 16])> {
    let (how, words) = HOW.get()?;
    let shaders::Movers::Sprites(table) = p.moves(how)? else { return None };
    // (Its own registers end before those words.)
    if p.registers > shaders::MOVES_WORDS {
        return None;
    }
    COUNTS[0].fetch_add(1, Relaxed);
    let Some(e) = core.programs.moving(p, edition) else {
        COUNTS[1].fetch_add(1, Relaxed);
        return None;
    };
    let Some(w) = words(core, user, table) else {
        COUNTS[2].fetch_add(1, Relaxed);
        return None;
    };
    let mut all = *user;
    all[shaders::MOVES_WORDS as usize..].copy_from_slice(&w);
    Some((e, all))
}
