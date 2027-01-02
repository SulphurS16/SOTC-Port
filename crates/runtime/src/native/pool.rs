//! How much video memory the game's textures may take, and how they come and go.
//!
//! The engine streams the larger levels of its textures by what is seen and has a budget for them, `texturePoolSizeMiBs`: 5,120 MiB, on the console simply whatever is free. Each
//! part it loads takes video memory while it is there (`gnm::textures`, `arrive`), so the budget decides what a card needs: here it follows what the system grants this program
//! now, less what everything else of ours takes, unless the player chose a size. Two more of its numbers count frames or suit the console's disk: how many frames a texture must
//! be out of sight before it may go (5: a sixth of a second at 30 a second, a fiftieth at 240), and how many parts load at once (4). (Read and tried 2026-12-24.)

use super::core;
use super::patch::{base, rd, wr};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The player's choice, MiB; 0: by the card.
pub static CHOSEN: AtomicU32 = AtomicU32::new(0);
/// How many parts load at once (0: by the processor. With the game's 4 a far place's textures were all there after ten seconds, with 16 after four, and no frame took longer than
/// 22 ms meanwhile, 2026-12-24).
pub static LOADS: AtomicU32 = AtomicU32::new(0);

/// Where the engine finds the values of its variables.
const POOL: u64 = 0x2EE21D8;
const UNSEEN: u64 = 0x2EE2460;
const IN_FLIGHT: u64 = 0x2EE2538;
const GAMES: u32 = 5120;
/// Less than this shows: what stands before the camera no longer fits.
const LEAST: u32 = 384;
/// Bytes of memory for a byte of loaded levels: each part's image has the smaller levels as well, and there are holes between images.
pub const EACH: f64 = 1.42;

struct State {
    at: Instant,
    /// Seconds a frame takes, gliding.
    frame: f32,
    unseen: u32,
    pool: u32,
    /// When the budget was last changed.
    told: Instant,
}
static STATE: Mutex<Option<State>> = Mutex::new(None);

/// A variable of the engine's, once it has made them.
fn set(at: u64, v: u32) -> bool {
    // SAFETY: a pointer the engine sets at its start, to a word it reads each frame.
    unsafe {
        let p: u64 = if base() == 0 { 0 } else { rd(base() + at) };
        if p != 0 {
            wr(p, v);
        }
        p != 0
    }
}

/// The budget as the engine has it now, in bytes.
pub fn budget() -> u64 {
    // SAFETY: as `set`.
    unsafe {
        let p: u64 = if base() == 0 { 0 } else { rd(base() + POOL) };
        (if p == 0 { GAMES } else { rd::<u32>(p) }) as u64 * (1 << 20)
    }
}
/// Whether something that is looked at waits for a larger level: then many parts may load at once, otherwise a few (`wishes`).
static HURRY: AtomicBool = AtomicBool::new(true);
pub fn pace(hurry: bool) {
    if HURRY.swap(hurry, Relaxed) != hurry {
        set(IN_FLIGHT, loads());
    }
}
fn loads() -> u32 {
    match LOADS.load(Relaxed) {
        0 if !HURRY.load(Relaxed) => 3,
        0 if crate::thread::logical_processors() >= 12 => 16,
        0 => 8,
        n => n,
    }
}

/// At each frame's end, which took so long.
pub fn tend(ms: f32) {
    let now = Instant::now();
    let mut s = STATE.lock();
    let s = s.get_or_insert_with(|| State { at: now - Duration::from_secs(9), frame: 0.033, unseen: 0, pool: 0, told: now });
    s.frame += (ms.clamp(1.0, 100.0) / 1e3 - s.frame) * 0.05;
    let unseen = ((1.0 / 6.0 / s.frame).ceil() as u32).clamp(5, 60);
    if unseen.abs_diff(s.unseen) > s.unseen / 5 && set(UNSEEN, unseen) {
        s.unseen = unseen;
    }
    if now - s.at < Duration::from_secs(2) {
        return;
    }
    s.at = now;
    set(IN_FLIGHT, loads());
    let want = match CHOSEN.load(Relaxed) {
        0 => by_the_card(),
        n => n,
    };
    // (Small changes aren't worth textures that go and come back; a smaller gain is taken once it has been there for a while.)
    let more = if now - s.told > Duration::from_secs(8) { s.pool / 32 } else { s.pool / 8 };
    if (want < s.pool - s.pool / 32 || want > s.pool + more || s.pool == 0 && want != 0) && set(POOL, want) {
        s.told = now;
        if s.pool != 0 || want != GAMES {
            crate::info!("native: the game's textures may take {want} MiB (before: {})", if s.pool == 0 { GAMES } else { s.pool });
        }
        s.pool = want;
    }
}

/// What the levels take that are always there.
static OWN: AtomicU64 = AtomicU64::new(0);
pub fn own() -> u64 {
    OWN.load(Relaxed)
}

/// The card is part of the processor and has no memory but the PC's. (`SOTC_CHIP=1`, a test: as if this one were.)
pub fn chip() -> bool {
    static TEST: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("SOTC_CHIP").is_ok_and(|v| v == "1"));
    *TEST || !core().g.caps.discrete
}

/// What is left for this program of the memory the card works in, as far as the system tells: what other programs hold of a card of its own (`wholecard`; `SOTC_OTHERS=MIB`, a test: so much), or how much of the PC's memory
/// is free where the card has none (`SOTC_FREE=MIB`: so much). None: not told.
///
/// The system's own answer to one program (`gpu::Gpu::video_memory`) says neither. On 2027-01-02 it granted this one 23.4 of 24 GB while others held 8, and a player's card of 16 GB was full to the brim, with others'
/// programs beside (issue 16). And of a PC's 32 GB it granted a chip in the processor 18, whoever else needed them: the game took 13.5 and stood still now and then (issue 12).
fn left(ours: u64) -> Option<u64> {
    static TEST: std::sync::LazyLock<[Option<u64>; 2]> = std::sync::LazyLock::new(|| ["SOTC_OTHERS", "SOTC_FREE"].map(|n| std::env::var(n).ok()?.trim().parse::<u64>().ok().map(|m| m << 20)));
    static SAID: AtomicU64 = AtomicU64::new(0);
    let g = core().g;
    let (left, told) = if chip() {
        let (ram, free) = crate::hwprobe::memory_mib();
        if ram == 0 {
            return None;
        }
        let free = TEST[1].map_or(free, |m| m >> 20);
        // (The system and all else go on needing some: a tenth of it stays free, two gigabytes at least.)
        let spare = (ram / 10).max(2048);
        (((ours >> 20) + free).saturating_sub(spare) << 20, format!("the card works in the PC's memory, {free} of its {ram} MiB are free, {spare} stay so"))
    } else {
        let [asked, there] = crate::wholecard::held(g.caps.number?)?;
        // (`SOTC_VRAM`: as if the card were no larger than that.)
        let whole = Some(gnm::gpu::BUDGET.load(Relaxed)).filter(|&b| b != 0).unwrap_or(g.caps.video_memory);
        let others = TEST[0].unwrap_or_else(|| crate::wholecard::others(asked, ours, whole));
        (whole.saturating_sub(others), format!("of the card's {} MiB all programs have asked for {}, {} lie there", whole >> 20, asked >> 20, there >> 20))
    };
    let mib = left >> 20;
    if mib.abs_diff(SAID.load(Relaxed)) > 1024 {
        SAID.store(mib, Relaxed);
        crate::info!("native: {told}: {mib} are left to the game, which has {}", ours >> 20);
    }
    Some(left)
}

/// What this card has for textures now.
fn by_the_card() -> u32 {
    let g = core().g;
    let (_, [own, ..]) = core().textures.files();
    OWN.store(own, Relaxed);
    let granted = g.video_memory().map_or((g.caps.video_memory as f64 * 0.85) as u64, |x| x[0]);
    // (All that is counted for this program but the streamed parts: programs' code, lists and what else the driver keeps are some 900 MiB beside our own things.)
    let [stays, _, parts, _] = g.video_memory_of();
    // (Meshes nobody reads make room when textures want it, and those that are read come before textures: `heat`.)
    let (cold, near) = super::heat::wants();
    let stays = (g.video_memory().map_or(stays + (900 << 20), |x| x[1].saturating_sub(parts)) + near).saturating_sub(cold);
    let left = left(stays + parts);
    gnm::gpu::TIGHT.store(left.is_some_and(|l| stays + parts > l / 100 * 70), Relaxed);
    beside(pool(granted, stays, own), left.map(|l| pool(l.min(granted), stays, own)), if chip() { 1024 } else { ENOUGH })
}

/// What the textures keep, MiB, however much other programs hold. What stands before the camera takes 600 to 1,500; the rest is what was seen a while ago and comes back when it is seen again.
const ENOUGH: u32 = 2048;
/// The budget: as the system grants it, and no more than is left beside other programs, which costs the textures nothing below `enough`.
fn beside(granted: u32, left: Option<u32>, enough: u32) -> u32 {
    left.map_or(granted, |l| granted.min(l.max(enough)))
}

/// The budget, for so many bytes granted, taken by all that stays, and among that by the levels that are always there. (Some of it is left free, for what comes on top while the
/// game goes on.)
fn pool(granted: u64, stays: u64, own: u64) -> u32 {
    let room = granted as f64 * 0.97 - 100e6 - stays as f64;
    (((own as f64 + room.max(0.0) / EACH) / 1048576.0) as u32 / 32 * 32).clamp(LEAST, GAMES)
}

#[cfg(test)]
mod tests {
    use super::pool;

    /// What stays at 1080p (4.5 GB with 0.3 of textures' small levels): cards from 4 to 24 GB.
    #[test]
    fn budgets() {
        let of = |gb: f64| pool((gb * 0.93 * 1073741824.0) as u64, 4500 << 20, 320 << 20);
        assert_eq!(of(4.0), super::LEAST);
        assert!((800..1200).contains(&of(6.0)), "{}", of(6.0));
        assert!((2000..2800).contains(&of(8.0)), "{}", of(8.0));
        assert_eq!(of(16.0), super::GAMES);
    }

    /// Other programs take from what the system would grant, but not what the textures need.
    #[test]
    fn others_are_left_theirs() {
        let of = super::beside;
        assert_eq!((of(5120, None, 2048), of(5120, Some(5120), 2048)), (5120, 5120));
        assert_eq!((of(5120, Some(3000), 2048), of(5120, Some(500), 2048)), (3000, 2048));
        assert_eq!((of(1200, Some(500), 2048), of(384, Some(384), 2048)), (1200, 384));
    }
}
