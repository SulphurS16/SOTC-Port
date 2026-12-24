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
/// It crashed (`crash.txt` in the log's folder).
pub const CRASH: u32 = 101;
/// The game's program found its own memory damaged, or gave up.
pub const GAVE_UP: u32 = 102;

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

/// What a player is told: what happened, what to do.
pub fn says(code: u32) -> (&'static str, &'static str) {
    match code {
        FINE => ("The game was closed.", ""),
        ARGUMENTS => ("The game was started with a launch option it doesn't know.", "Take your own launch options out and start it again."),
        CARD_LOST => (
            "The graphics card stopped working for the game.",
            "Usually the driver was reset, or an overclock is too much. Update the graphics driver, undo any overclock, and try lower settings.",
        ),
        RUNNING => ("The game is running already.", "Look for its window on the taskbar. If there is none, end it in the task manager."),
        NO_GAME => ("The game's files weren't found.", "Choose the folder of your game again."),
        GAME_UNUSABLE => ("The game's files can't be used.", "They may still be encrypted or not whole. Check the game's files to see which."),
        GAME_VERSION => ("This is another version of the game than the port is for.", "It needs the European version, CUSA08809, 1.01."),
        GRAPHICS => ("No graphics card here can do what the game needs.", "It needs Vulkan 1.3. Update the graphics driver; a card from about 2016 on should do."),
        FOLDER => ("The game can't write its own folder.", "The disk may be full, or the folder write-protected."),
        ADDRESSES => (
            "Another program is in the way in the game's memory.",
            "Close overlays, recording and cheat tools and start again. A virus scanner may need an exception for the game.",
        ),
        PROCESSOR => ("This PC's processor is too old for the game.", "It needs an Intel Core of 2013 or later, or an AMD Ryzen."),
        CRASH => ("The game crashed.", "Start it again. If it happens again at the same place, try safe mode; the log says more."),
        GAVE_UP => ("The game stopped because of a fault it noticed itself.", "Start it again. If it happens again, the log says more."),
        START => ("The game didn't start.", "The log says why."),
        ENDED => ("The game was ended from outside.", "If it had stopped answering, try safe mode; the log says more."),
        // (Numbers of the system's own.)
        _ => ("The game ended unexpectedly.", "Start it again. If it happens again, the log says more."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_reason_has_words() {
        for c in [ENDED, START, ARGUMENTS, CARD_LOST, RUNNING, NO_GAME, GAME_UNUSABLE, GAME_VERSION, GRAPHICS, FOLDER, ADDRESSES, PROCESSOR, CRASH, GAVE_UP] {
            let (what, todo) = says(c);
            assert!(!what.is_empty() && !todo.is_empty() && c < 256 && (c == START || what != says(9999).0), "{c}");
        }
    }
}
