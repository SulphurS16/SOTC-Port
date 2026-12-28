//! The game's releases made alike: the same button confirms in all of them, and each offers every language the player's files hold.
//!
//! One program knows all five (`ENGINE.md`, "The releases"): a table made at its start (0x52ec10), 0x80 bytes for each, of which the name in the player's `CommandLineArgs.txt`
//! ("+titleskuid=SCEJ") picks one (0xa44da0). In Japan's, Asia's and China's the circle confirms and the cross goes back, and each offers only the languages it was sold with. The port's keys, its
//! pointer and its prompts go by the cross, as A does in every PC game: with the circle, Enter and a click went back and Escape confirmed.

//!
//! **One choice of a language in two places** (the owner, 2026-12-28): what the launcher's first page says holds from the start, whatever the game kept among its own options, and what the player chooses on
//! the game's own Language page stands in the launcher from then on. In the game's code: its language manager (`*0x32f4fe0`) has a part of 0x3b0 bytes for each of four things (texts, subtitles, and two
//! more): the language it is at (+0xc) and those offered (+0x10, a bit each). One is set by 0xa2e620 (manager, which, language): all four to the system's at the start (0xa2e5d0), texts and subtitles
//! to those kept with the options once they are read (0x545d30, "LanguageText" and "LanguageSubtitles"), and either as the player chooses it (0x558b20, options 0xb5 and 0xb6). What the system's is
//! it asks 0xa2ea00, also for the first start's page and for "Reset to Defaults". (After another port, the same studio's engine: its `languages.rs`.)

use crate::native::patch::{own, rd, wr};
use sotc_config::languages::{self, ALL as LANGUAGES, Language};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

own! {
    pick(also): 0xa44da0, fn(u64, u64, u64), pick;
    systems(also): 0xa2ea00, fn(u64, i32) -> u32, systems;
    begin(also): 0xa2e5d0, fn(u64, u32), begin;
}
/// The function that sets one, and the calls of it that ours stand in for: the kept texts' and subtitles', the player's choice of texts.
const SET: u32 = 0xa2e620;
const KEPT: [u32; 2] = [0x548567, 0x54868d];
const CHOSEN: u32 = 0x558ed6;
const TEXTS: u32 = 0;
/// Where the game keeps its manager.
const MANAGER: u64 = 0x32f4fe0;
/// Of the manager's part for one of the four: those offered.
const PART: u64 = 0x3b0;
const OFFERS: u64 = 0x10;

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
    let ours = [(KEPT[0], kept as *const () as u64), (KEPT[1], kept as *const () as u64), (CHOSEN, chosen as *const () as u64)];
    for (at, f) in ours {
        if let Err(e) = crate::native::patch::call(p, at, SET, f) {
            crate::error!("languages: {e}");
        }
    }
}

/// The game's own function that sets a language.
fn set(manager: u64, which: u32, language: u32) {
    // SAFETY: the game's own function, called with what it was to be called with, but for the language: one of its numbers.
    let f: extern "sysv64" fn(u64, u32, u32) = unsafe { std::mem::transmute(crate::native::patch::base() + SET as u64) };
    f(manager, which, language);
}
/// The language the player set, or the system's where they left it to that. (`SOTC_LANGUAGE`: one for a test run.)
pub fn wanted() -> &'static Language {
    static TOLD: std::sync::OnceLock<Option<&'static Language>> = std::sync::OnceLock::new();
    let told = TOLD.get_or_init(|| std::env::var("SOTC_LANGUAGE").ok().and_then(|l| languages::of(&l)));
    told.or(crate::config::now().language).unwrap_or_else(|| languages::of(crate::systems_language()).unwrap_or(&LANGUAGES[0]))
}
/// The number of that, where the copy has its texts.
fn number(manager: u64, which: u32) -> Option<u32> {
    let l = wanted();
    // SAFETY: the game's own manager.
    let offered: u32 = unsafe { rd(manager + which as u64 * PART + OFFERS) };
    (offered >> l.number & 1 != 0).then_some(l.number)
}

/// What the system's language is.
extern "sysv64" fn systems(manager: u64, which: i32) -> u32 {
    let own = own::systems().map_or(LANGUAGES[0].number, |f| f(manager, which));
    number(manager, which as u32).unwrap_or(own)
}
/// The start: all four.
extern "sysv64" fn begin(manager: u64, language: u32) {
    let l = number(manager, TEXTS).unwrap_or(language);
    crate::info!("languages: the game begins in {}", languages::numbered(l).map_or("one of its own", |l| l.code));
    if let Some(f) = own::begin() {
        f(manager, l);
    }
}
/// What the game kept among its options: the texts' first, then the subtitles'. The launcher's choice counts; subtitles in another language than the texts stay as they were chosen in the game.
extern "sysv64" fn kept(manager: u64, which: u32, language: u32) {
    static WERE: AtomicU32 = AtomicU32::new(0);
    if which == TEXTS {
        WERE.store(language, Relaxed);
    }
    let to = if language == WERE.load(Relaxed) { number(manager, which).unwrap_or(language) } else { language };
    if to != language {
        crate::info!("languages: {} in {} as set, not in {}", if which == TEXTS { "texts" } else { "subtitles" }, languages::numbered(to).map_or("?", |l| l.code), languages::numbered(language).map_or("?", |l| l.code));
    }
    set(manager, which, to);
}
/// The language that is set, from now on, while the game runs: as a choice on the game's own page does it, which has the only row for it (control `set language ja`). On a thread of the game's.
pub fn live() {
    // SAFETY: the game's own manager, there from its start on.
    let manager: u64 = unsafe { rd(crate::native::patch::base() + MANAGER) };
    if manager == 0 {
        return;
    }
    for which in [TEXTS, TEXTS + 1] {
        if let Some(n) = number(manager, which) {
            set(manager, which, n);
        }
    }
    crate::info!("languages: {} from now on, as set", wanted().code);
}
/// The player chose another one on the game's own page.
extern "sysv64" fn chosen(manager: u64, which: u32, language: u32) {
    set(manager, which, language);
    if let Some(l) = languages::numbered(language).filter(|l| *l != wanted()) {
        crate::info!("languages: {} from now on", l.code);
        crate::pcmenu::keep(sotc_config::table::LANGUAGE, l.code);
    }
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
    let all = LANGUAGES.iter().fold(0, |m, l| m | 1 << l.number);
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
    let new = LANGUAGES.iter().filter(|l| has(&bpdata::md5::md5(format!("text/common/_cmn/ui.{}.ctxt", l.code).as_bytes()))).fold(0, |m, l| m | 1 << l.number);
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
        let mut l: Vec<&str> = LANGUAGES.iter().map(|l| l.code).collect();
        l.sort();
        let mut ours = crate::pcmenu::LANGUAGES.to_vec();
        ours.sort();
        assert_eq!(l, ours);
        let all = LANGUAGES.iter().fold(0u32, |m, l| m | 1 << l.number);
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
