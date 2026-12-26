//! The eye's getting used to light goes by time (`ENGINE.md`, "The eye's getting used to light").
//!
//! `ComputeExposure` (0xb3590) has a program write each frame's brightness into a ring of 64 at the frame's number, and makes the picture as bright as the mean of the ring wants it. A place in it is a
//! sixtieth of a second of the game's here (`bytime::eye`): a shorter frame writes the same place as the one before until that time has passed, and a longer one, which has several, gets them all
//! filled by a copy behind the program. (Until 2026-12-26 the ring was made shorter instead for frames longer than a sixtieth, by each frame's own length: with uneven frames it lost and found again places
//! with the light of a shot long gone, and for a second or two after every cut to a darker or brighter shot the whole picture flickered, by up to a third. Seen by the check of the opening's pictures.)

use gnm::context::Context;
use gnm::gpu::Access;
use gnm::programs::Program;

/// `exposurecontrol`, at once and gliding, by their code's hash. Their registers: the result, the ring, the numbers they go by.
const PROGRAMS: [u64; 2] = [0x4740_2c9e_7edb_9807, 0xb851_4650_20f9_a3ec];
const RING: usize = 4;
const NUMBERS: usize = 8;
/// Among those: how many places the ring has, and which frame this is.
const PLACES: u64 = 0x24;
const FRAME: u64 = 0x2C;

/// A dispatch of the game's was told (`gnm::context::AFTER`).
pub fn behind(c: &mut Context, p: &'static Program, user: &[u32; 16]) {
    if !PROGRAMS.contains(&p.code) {
        return;
    }
    // (The number goes on by as many right after this, in the same function of the game's.)
    let more = crate::bytime::eye().saturating_sub(1);
    if more == 0 {
        return;
    }
    let address = |r: usize| user[r] as u64 | (user[r + 1] as u64 & 0xFFFF) << 32;
    let core = c.core();
    let at = address(NUMBERS);
    let (Some(n), Some(i), Some((b, ring))) = (core.space.read(at + PLACES), core.space.read(at + FRAME), core.space.find(address(RING))) else { return };
    if !(2..=128).contains(&n) {
        return;
    }
    let (from, more) = ((i % n) as u64, (more.min(n - 1)) as u64);
    c.along(p.code, move |c| {
        c.buffers(Access::Compute, Access::CopyFrom);
        c.buffers(Access::Compute, Access::CopyTo);
        c.barriers();
        for k in 1..=more {
            c.copy_buffer(b, ring + 4 * from, b, ring + 4 * ((from + k) % n as u64), 4);
        }
        c.buffers(Access::CopyTo, Access::Compute);
        c.barriers();
    });
}
