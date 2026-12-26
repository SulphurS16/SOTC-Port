//! The game's releases made alike: the same button confirms in all of them, and each offers every language the player's files hold.
//!
//! One program knows all five (`ENGINE.md`, "The releases"): a table made at its start (0x52ec10), 0x80 bytes for each, of which the name in the player's `CommandLineArgs.txt`
//! ("+titleskuid=SCEJ") picks one (0xa44da0). In Japan's, Asia's and China's the circle confirms and the cross goes back, and each offers only the languages it was sold with. The port's keys, its
//! pointer and its prompts go by the cross, as A does in every PC game: with the circle, Enter and a click went back and Escape confirmed.

use crate::native::patch::{own, rd, wr};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

own! {
    pick(also): 0xa44da0, fn(u64, u64, u64), pick;
}

/// The languages by the game's numbers (a bit each) and as its files have them. (No menu texts are there for Czech, Canadian French and Greek: 4, 11, 13.)
const LANGUAGES: [(u32, &str); 23] = [
    (1, "ar"), (2, "zh-mo"), (3, "zh"), (5, "da"), (6, "nl"), (7, "en"), (8, "en-gb"), (9, "fi"), (10, "fr"), (12, "de"), (14, "it"), (15, "ja"), (16, "ko"), (17, "no"), (18, "pl"), (19, "pt"),
    (20, "pt-br"), (21, "ru"), (22, "es"), (23, "es-419"), (24, "sv"), (25, "tr"), (26, "th"),
];

/// In a release's entry: its name and how long that is, its languages (texts, subtitles, and once more), its flags; the one by which the circle confirms.
const ENTRY: u64 = 0x80;
const OFFERED: [u64; 3] = [0x2c, 0x30, 0x38];
const FLAGS: u64 = 0x3c;
const CIRCLE: u32 = 0x10_0000;

/// The languages whose texts were found in the player's archives so far (0: none was opened yet).
static FOUND: AtomicU32 = AtomicU32::new(0);
/// The game's table, and how many entries it has.
static TABLE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub fn install(p: &mut crate::patch::Patcher) {
    // (`SOTC_RELEASES=0`, a test: each as the game has it.)
    if std::env::var("SOTC_RELEASES").is_ok_and(|v| v == "0") {
        return crate::warn!("releases: each with its own button and languages (SOTC_RELEASES=0, a test)");
    }
    crate::native::patch::install(p, &table());
}

extern "sysv64" fn pick(this: u64, entries: u64, n: u64) {
    if entries != 0 && n <= 32 {
        // SAFETY: the game's own table, which it has just filled and hands over with how many entries it has.
        let circles = (0..n).filter(|i| unsafe { rd::<u32>(entries + i * ENTRY + FLAGS) } & CIRCLE != 0).count();
        TABLE[1].store(n, Relaxed);
        TABLE[0].store(entries, Release);
        offer();
        crate::info!("releases: {n} known to the game, the cross confirms in all (the circle did in {circles})");
    }
    if let Some(f) = own::pick() {
        f(this, entries, n);
    }
}

/// Every entry gets the languages found (all known ones until an archive was opened) and the cross.
fn offer() {
    let (at, n) = (TABLE[0].load(Acquire), TABLE[1].load(Relaxed));
    if at == 0 {
        return;
    }
    let all = LANGUAGES.iter().fold(0, |m, l| m | 1 << l.0);
    let there = match FOUND.load(Relaxed) { 0 => all, m => m };
    for e in (0..n).map(|i| at + i * ENTRY) {
        // SAFETY: `pick`'s table: numbers of four bytes in the game's own memory, there as long as it runs.
        unsafe {
            OFFERED.iter().for_each(|o| wr(e + o, there));
            wr(e + FLAGS, rd::<u32>(e + FLAGS) & !CIRCLE);
        }
    }
}

/// An archive of the player's was opened: `has` says whether a file is in it, by the MD5 of its name.
pub fn opened(has: &dyn Fn(&[u8; 16]) -> bool) {
    let new = LANGUAGES.iter().filter(|l| has(&bpdata::md5::md5(format!("text/common/_cmn/ui.{}.ctxt", l.1).as_bytes()))).fold(0, |m, l| m | 1 << l.0);
    let old = FOUND.fetch_or(new, Relaxed);
    if new & !old != 0 {
        offer();
        crate::info!("languages: texts for {} of the {} known", (old | new).count_ones(), LANGUAGES.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names are those the port adds its texts to, and the numbers those the European release was given (15 of them) and all there are.
    #[test]
    fn languages() {
        let mut l: Vec<&str> = LANGUAGES.iter().map(|l| l.1).collect();
        l.sort();
        let mut ours = crate::pcmenu::LANGUAGES.to_vec();
        ours.sort();
        assert_eq!(l, ours);
        let all = LANGUAGES.iter().fold(0u32, |m, l| m | 1 << l.0);
        assert_eq!(all, 0x7ff_d7ee);
        for sold in [0x36e_5762u32, 0x90_0880 & !(1 << 11), 0x8000, 0x401_0084, 8] {
            assert_eq!(all & sold, sold);
        }
    }

    /// A table as the game makes it: names, numbers and what isn't ours stay, the languages and the circle change.
    #[test]
    fn entries() {
        let mut t = vec![0u32; 7 * 32];
        for (i, e) in t.chunks_mut(32).enumerate() {
            e[8] = i as u32;
            (e[11], e[12], e[14], e[15]) = (0x8000, 0x8000, 0x8000, if i > 3 { 0x10_0072 } else { 0x72 });
        }
        TABLE[1].store(7, Relaxed);
        TABLE[0].store(t.as_mut_ptr() as u64, Release);
        offer();
        for (i, e) in t.chunks(32).enumerate() {
            assert_eq!((e[8], e[11], e[12], e[13], e[14], e[15]), (i as u32, 0x7ff_d7ee, 0x7ff_d7ee, 0, 0x7ff_d7ee, 0x72));
        }
        opened(&|m| *m == bpdata::md5::md5(b"text/common/_cmn/ui.ja.ctxt"));
        assert_eq!(t[11], 0x8000);
        TABLE[0].store(0, Release);
        FOUND.store(0, Relaxed);
    }
}
