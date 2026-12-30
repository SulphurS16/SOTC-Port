//! How the game's program ends: its exit code, and what to tell the player. Whoever starts it (this port's launcher, the owner's shared one, a script)
//! goes by these numbers, so they stay as they are; new ones are added behind. (All below 256: other systems hand on no more.)

/// Ended by the player.
pub const FINE: u32 = 0;
/// Ended from outside: Windows' task manager gives this number.
pub const ENDED: u32 = 1;
/// An argument it doesn't know, or one without its value.
pub const ARGUMENTS: u32 = 2;
/// The graphics card stopped working for the game.
pub const CARD_LOST: u32 = 3;
/// Another one runs already.
pub const RUNNING: u32 = 4;
/// No game files where the settings say.
pub const NO_GAME: u32 = 5;
/// The game files are there but can't be used: still encrypted, cut short, another program.
pub const GAME_UNUSABLE: u32 = 6;
/// Another version of the game than this port is for.
pub const GAME_VERSION: u32 = 7;
/// No graphics card, or driver, that can do what the port needs.
pub const GRAPHICS: u32 = 8;
/// Its own folder can't be written.
pub const FOLDER: u32 = 9;
/// The addresses the game's program needs are taken in its process (an overlay, a cheat tool, a virus scanner).
pub const ADDRESSES: u32 = 10;
/// The processor lacks instructions the game's program uses.
pub const PROCESSOR: u32 = 11;
/// It didn't start, for a reason of its own (the log has it).
pub const START: u32 = 12;
/// The system had no memory left for it.
pub const MEMORY: u32 = 13;
/// Another release's program, laid out otherwise than the one the port knows (`places`).
pub const OTHER_PROGRAM: u32 = 14;
/// It crashed (`crash.txt` in the log's folder).
pub const CRASH: u32 = 101;
/// The game's program found its own memory damaged, or gave up.
pub const GAVE_UP: u32 = 102;

/// It was ended from outside: by Windows' task manager, with its console, or at the end of the session.
pub fn outside(code: u32) -> bool {
    matches!(code, ENDED | 0xC000_013A | 0x4001_0004)
}

/// What the game's program needs of a processor and this one lacks, by name; nothing: it can run here. (On Apple's own processors the question is another one.)
pub fn lacks() -> Vec<&'static str> {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: every 64-bit processor has this first page of what it says of itself.
        #[allow(unused_unsafe)]
        let movbe = unsafe { core::arch::x86_64::__cpuid(1) }.ecx >> 22 & 1 != 0;
        let has = [
            ("AVX", std::arch::is_x86_feature_detected!("avx")),
            ("BMI1", std::arch::is_x86_feature_detected!("bmi1")),
            ("LZCNT", std::arch::is_x86_feature_detected!("lzcnt")),
            ("POPCNT", std::arch::is_x86_feature_detected!("popcnt")),
            ("MOVBE", movbe),
        ];
        has.iter().filter(|h| !h.1).map(|h| h.0).collect()
    }
    #[cfg(not(target_arch = "x86_64"))]
    Vec::new()
}

/// What a player is told about an end: what happened, and what may help. None: a good one. (In the words of another port, `crates/config/src/exit.rs`.)
pub fn said(code: u32) -> Option<&'static str> {
    Some(match code {
        FINE => return None,
        c if outside(c) => "The game was closed by another program.",
        ARGUMENTS => "The game was started the wrong way. Use the launcher.",
        CARD_LOST => "The graphics driver stopped responding. Updating it may help.",
        RUNNING => "The game is already running.",
        NO_GAME => "The game's files weren't found.",
        GAME_UNUSABLE => "The game's files are incomplete or damaged.",
        GAME_VERSION => "The port needs Shadow of the Colossus with update 1.01.",
        GRAPHICS => "The game needs Vulkan 1.3. Updating your graphics driver may help.",
        FOLDER => "The port can't write to its folder. The disk may be full.",
        ADDRESSES => "Another program is blocking the game. Close overlays and try again.",
        PROCESSOR => "Your processor is too old for the game.",
        MEMORY => "Your PC ran out of memory. Close other programs and try again.",
        START => "The game couldn't start. The logs show what happened.",
        OTHER_PROGRAM => "This version of the game isn't supported yet. Please report it.",
        CRASH => "The game crashed. The logs show what happened.",
        // (The game's own giving up, numbers of the system's.)
        _ => "The game stopped because of an error. The logs show what happened.",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_reason_has_words() {
        const ALL: [u32; 16] = [ENDED, START, ARGUMENTS, CARD_LOST, RUNNING, NO_GAME, GAME_UNUSABLE, GAME_VERSION, GRAPHICS, FOLDER, ADDRESSES, PROCESSOR, MEMORY, OTHER_PROGRAM, CRASH, GAVE_UP];
        for c in ALL {
            assert!(said(c).is_some_and(|t| !t.contains([':', ';'])));
            assert_eq!(ALL.iter().filter(|o| said(**o) == said(c)).count(), 1, "{c}");
        }
        assert_eq!(said(0xC000_0005), said(GAVE_UP));
        assert_eq!(said(0xC000_013A), said(ENDED));
        assert!(said(FINE).is_none() && [CRASH, GAVE_UP, START].iter().all(|c| *c < 256));
    }
}
