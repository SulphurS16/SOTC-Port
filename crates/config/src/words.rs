//! The port's own texts in the languages of the game: `words/<language>.txt`, a line for each: the English text, a tab, the other language's. `{}` stands for what changes in
//! it (a number, a name). What has no line stays English. The languages go by the names of the game's text files (`ui.<language>.ctxt`); in them `zh` is traditional Chinese and
//! `zh-mo` simplified.
//!
//! (After another port, `crates/config/src/words.rs`. What another port says too stands here in its words, English and translated, so that all of their ports read alike:
//! docs/WORDS.md, `tools/words.py`.)

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// The languages besides English.
static FILES: [(&str, &str); 21] = [
    ("ar", include_str!("words/ar.txt")),
    ("da", include_str!("words/da.txt")),
    ("de", include_str!("words/de.txt")),
    ("es-419", include_str!("words/es-419.txt")),
    ("es", include_str!("words/es.txt")),
    ("fi", include_str!("words/fi.txt")),
    ("fr", include_str!("words/fr.txt")),
    ("it", include_str!("words/it.txt")),
    ("ja", include_str!("words/ja.txt")),
    ("ko", include_str!("words/ko.txt")),
    ("nl", include_str!("words/nl.txt")),
    ("no", include_str!("words/no.txt")),
    ("pl", include_str!("words/pl.txt")),
    ("pt-br", include_str!("words/pt-br.txt")),
    ("pt", include_str!("words/pt.txt")),
    ("ru", include_str!("words/ru.txt")),
    ("sv", include_str!("words/sv.txt")),
    ("th", include_str!("words/th.txt")),
    ("tr", include_str!("words/tr.txt")),
    ("zh-mo", include_str!("words/zh-mo.txt")),
    ("zh", include_str!("words/zh.txt")),
];

#[derive(Default)]
struct Words {
    whole: HashMap<&'static str, &'static str>,
    /// Texts with something in them that changes: what stands around it, and the other language's.
    parts: Vec<(Vec<&'static str>, &'static str)>,
}

fn words(language: &str) -> Option<&'static Words> {
    static ALL: [OnceLock<Words>; FILES.len()] = [const { OnceLock::new() }; FILES.len()];
    let i = FILES.iter().position(|f| f.0 == language)?;
    Some(ALL[i].get_or_init(|| {
        let mut w = Words::default();
        for (from, to) in FILES[i].1.lines().filter(|l| !l.starts_with('#')).filter_map(|l| l.split_once('\t')).filter(|l| !l.1.is_empty()) {
            if from.contains("{}") { w.parts.push((from.split("{}").collect(), to)) } else { w.whole.insert(from, to); }
        }
        // (The longest first: "Version {} is out." before one that is only a part of it.)
        w.parts.sort_by_key(|p| std::cmp::Reverse(p.0.iter().map(|x| x.len()).sum::<usize>()));
        w
    }))
}

/// What stands for each `{}` of a text, put into the other language's in the same order.
fn fill(pieces: &[&str], to: &str, text: &str) -> Option<String> {
    let mut rest = text.strip_prefix(pieces[0])?;
    let mut given = Vec::new();
    for (k, piece) in pieces[1..].iter().enumerate() {
        // (The last piece ends the text.)
        let i = if k + 2 == pieces.len() { rest.strip_suffix(piece)?.len() } else { rest.find(piece)? };
        given.push(&rest[..i]);
        rest = &rest[i + piece.len()..];
    }
    let mut given = given.into_iter();
    let mut out = String::new();
    for (k, piece) in to.split("{}").enumerate() {
        if k > 0 {
            out += given.next()?;
        }
        out += piece;
    }
    Some(out)
}

/// A text in a language, English where it has none.
pub fn say(language: &str, text: &str) -> String {
    let Some(w) = words(language) else { return text.to_string() };
    w.whole.get(text).map(|t| t.to_string()).or_else(|| w.parts.iter().find_map(|(pieces, to)| fill(pieces, to, text))).unwrap_or_else(|| text.to_string())
}

/// Whether there are words in a language.
pub fn has(language: &str) -> bool {
    FILES.iter().any(|f| f.0 == language)
}
/// Whether a text is one of the port's, whatever stands in it for what changes.
#[cfg(test)]
pub(crate) fn listed(text: &str) -> bool {
    include_str!("words/en.txt").lines().any(|l| l == text || l.contains("{}") && fill(&l.split("{}").collect::<Vec<_>>(), l, text).is_some())
}

/// Every letter of a language's texts that isn't on an English keyboard, for whoever has to see that its font has them.
pub fn letters(language: &str) -> std::collections::BTreeSet<char> {
    FILES.iter().filter(|f| f.0 == language).flat_map(|f| f.1.lines()).filter_map(|l| l.split_once('\t')).flat_map(|l| l.1.chars()).filter(|c| !c.is_ascii()).collect()
}

/// Which language the player reads now: 0 English, else its place in `FILES` and one.
static SPOKEN: AtomicU8 = AtomicU8::new(0);
/// The language from now on, by the name of the game's text file.
pub fn speak(language: &str) {
    SPOKEN.store(FILES.iter().position(|f| f.0 == language).map_or(0, |i| i as u8 + 1), Relaxed);
}
pub fn spoken() -> &'static str {
    match SPOKEN.load(Relaxed) {
        0 => "en",
        n => FILES[n as usize - 1].0,
    }
}
/// A text in the language the player reads.
pub fn t(text: &str) -> String {
    say(spoken(), text)
}

/// The language of a system, by its own two or three letters and the country's. (Chinese: traditional where it is written so.)
pub fn of_system(language: &str, country: &str) -> &'static str {
    let c = country.to_ascii_uppercase();
    match language.to_ascii_lowercase().as_str() {
        "ar" => "ar",
        "da" => "da",
        "de" => "de",
        "es" if matches!(c.as_str(), "" | "ES") => "es",
        "es" => "es-419",
        "fi" => "fi",
        "fr" => "fr",
        "it" => "it",
        "ja" => "ja",
        "ko" => "ko",
        "nl" => "nl",
        "no" | "nb" | "nn" => "no",
        "pl" => "pl",
        "pt" if c == "BR" => "pt-br",
        "pt" => "pt",
        "ru" => "ru",
        "sv" => "sv",
        "th" => "th",
        "tr" => "tr",
        "zh" if matches!(c.as_str(), "TW" | "HK" | "MO" | "HANT") => "zh",
        "zh" => "zh-mo",
        _ => "en",
    }
}

/// A line of text in the pieces it may be broken between, each with whether a blank is before it. (Chinese and Japanese have no blanks: there it may break after nearly every
/// sign, but no line begins with one that ends something, nor ends with one that begins something.)
pub fn pieces(text: &str) -> Vec<(bool, String)> {
    let sign = |c: char| matches!(c, '\u{2E80}'..='\u{A4CF}' | '\u{F900}'..='\u{FAFF}' | '\u{FF00}'..='\u{FF60}');
    let ends = |c: char| "、。，．！？）」』】〕》〉・ー々ぁぃぅぇぉっゃゅょァィゥェォッャュョ%,.!?)".contains(c);
    let begins = |c: char| "（「『【〔《〈(".contains(c);
    let mut out: Vec<(bool, String)> = Vec::new();
    for word in text.split_whitespace() {
        let mut blank = !out.is_empty();
        let mut last = None;
        for c in word.chars() {
            let apart = last.is_some_and(|l: char| (sign(l) || sign(c)) && !ends(c) && !begins(l));
            if last.is_none() || apart {
                out.push((std::mem::take(&mut blank), String::new()));
            }
            out.last_mut().unwrap().1.push(c);
            last = Some(c);
        }
    }
    out
}

/// An Arabic text as it is drawn: its letters in the shapes they take beside each other, the last one first. (For whoever draws letters one by one from the left; the game does
/// it for its own menus, Windows for its.) Everything else as it is.
pub fn drawn(text: &str) -> String {
    /// Where a letter's shapes begin in Unicode's list of them, and whether it joins the one after it.
    const SHAPES: [(char, u32, bool); 36] = [
        ('\u{621}', 0xFE80, false), ('\u{622}', 0xFE81, false), ('\u{623}', 0xFE83, false), ('\u{624}', 0xFE85, false), ('\u{625}', 0xFE87, false), ('\u{626}', 0xFE89, true),
        ('\u{627}', 0xFE8D, false), ('\u{628}', 0xFE8F, true), ('\u{629}', 0xFE93, false), ('\u{62A}', 0xFE95, true), ('\u{62B}', 0xFE99, true), ('\u{62C}', 0xFE9D, true),
        ('\u{62D}', 0xFEA1, true), ('\u{62E}', 0xFEA5, true), ('\u{62F}', 0xFEA9, false), ('\u{630}', 0xFEAB, false), ('\u{631}', 0xFEAD, false), ('\u{632}', 0xFEAF, false),
        ('\u{633}', 0xFEB1, true), ('\u{634}', 0xFEB5, true), ('\u{635}', 0xFEB9, true), ('\u{636}', 0xFEBD, true), ('\u{637}', 0xFEC1, true), ('\u{638}', 0xFEC5, true),
        ('\u{639}', 0xFEC9, true), ('\u{63A}', 0xFECD, true), ('\u{641}', 0xFED1, true), ('\u{642}', 0xFED5, true), ('\u{643}', 0xFED9, true), ('\u{644}', 0xFEDD, true),
        ('\u{645}', 0xFEE1, true), ('\u{646}', 0xFEE5, true), ('\u{647}', 0xFEE9, true), ('\u{648}', 0xFEED, false), ('\u{649}', 0xFEEF, false), ('\u{64A}', 0xFEF1, true),
    ];
    const HAMZA: char = '\u{621}';
    const LAM: char = '\u{644}';
    if !text.chars().any(|c| ('\u{600}'..='\u{6FF}').contains(&c)) {
        return text.to_string();
    }
    let shape = |c: char| SHAPES.iter().find(|s| s.0 == c);
    // (Marks above and below letters don't come between them.)
    let l: Vec<char> = text.chars().filter(|c| !('\u{64B}'..='\u{652}').contains(c)).collect();
    let mut out: Vec<char> = Vec::new();
    let (mut i, mut joined) = (0, false);
    while i < l.len() {
        let Some(&(c, first, joins)) = shape(l[i]) else {
            out.push(l[i]);
            (joined, i) = (false, i + 1);
            continue;
        };
        // (Lam and an alef after it are one letter.)
        let alef = match l.get(i + 1).filter(|_| c == LAM) { Some('\u{622}') => 0xFEF5, Some('\u{623}') => 0xFEF7, Some('\u{625}') => 0xFEF9, Some('\u{627}') => 0xFEFB, _ => 0 };
        if alef != 0 {
            out.extend(char::from_u32(alef + joined as u32));
            (joined, i) = (false, i + 2);
            continue;
        }
        let next = joins && l.get(i + 1).is_some_and(|n| *n != HAMZA && shape(*n).is_some());
        // (Their order there: alone, last, first, in the middle.)
        out.extend(char::from_u32(first + if c == HAMZA { 0 } else { joined as u32 + 2 * next as u32 }));
        (joined, i) = (next, i + 1);
    }
    // The last first, but for numbers and other scripts' words, which keep their order; brackets turn round.
    let mut line: Vec<char> = Vec::with_capacity(out.len());
    for (keeps, part) in runs(&out).into_iter().rev() {
        if keeps { line.extend(part) } else { line.extend(part.iter().rev().map(|c| turned(*c))) }
    }
    line.into_iter().collect()
}
fn turned(c: char) -> char {
    match c { '(' => ')', ')' => '(', '[' => ']', ']' => '[', c => c }
}
/// An Arabic text's parts, in the order it is read: numbers and other scripts' words, which are read from the left (true), and what is between them.
fn runs(l: &[char]) -> Vec<(bool, &[char])> {
    let left = |c: char| c.is_alphanumeric() && !matches!(c, '\u{600}'..='\u{6FF}' | '\u{FE70}'..='\u{FEFF}');
    let (mut out, mut from) = (Vec::new(), 0);
    while from < l.len() {
        let keeps = left(l[from]);
        let mut to = from + 1;
        // (A word or number goes on over what stands within it: 1.01, 16/9, a name of two words.)
        while to < l.len() && if keeps { left(l[to]) || matches!(l[to], '.' | '/' | '-' | '+' | ' ' | '&' | '\'') && l.get(to + 1).is_some_and(|c| left(*c)) } else { !left(l[to]) } {
            to += 1;
        }
        out.push((keeps, &l[from..to]));
        from = to;
    }
    out
}
/// The same text for whoever puts letters in order by itself, as Windows does: a number of two parts ("2560 x 1440") stays together, with a mark on both sides that says it is
/// read from the left.
pub fn marked(text: &str) -> String {
    if !text.chars().any(|c| ('\u{600}'..='\u{6FF}').contains(&c)) {
        return text.to_string();
    }
    let l: Vec<char> = text.chars().collect();
    runs(&l).into_iter().map(|(keeps, p)| { let p: String = p.iter().collect(); if keeps { format!("\u{200E}{p}\u{200E}") } else { p } }).collect()
}
/// And for the game's own menus: they turn the letters of each Arabic part round, words and the blanks between them, and leave everything else as it stands from the left. So its texts
/// have the last part first ("1" before "the colossus"), and a sentence's stop before the sentence.
pub fn for_game(text: &str) -> String {
    let arabic = |c: char| ('\u{600}'..='\u{6FF}').contains(&c);
    if !text.chars().any(arabic) {
        return text.to_string();
    }
    let l: Vec<char> = text.chars().collect();
    let mut out = String::new();
    for (keeps, p) in runs(&l).into_iter().rev() {
        if keeps {
            out.extend(p);
            continue;
        }
        // Its Arabic words, one row of them after another, and what stands between and around them.
        let mut parts: Vec<(bool, Vec<char>)> = Vec::new();
        for (i, c) in p.iter().enumerate() {
            let inside = arabic(*c) || *c == ' ' && i > 0 && arabic(p[i - 1]) && p.get(i + 1).is_some_and(|c| arabic(*c));
            match parts.last_mut() {
                Some(x) if x.0 == inside => x.1.push(*c),
                _ => parts.push((inside, vec![*c])),
            }
        }
        for (inside, x) in parts.into_iter().rev() {
            if inside { out.extend(x) } else { out.extend(x.iter().rev().map(|c| turned(*c))) }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_changes_in_a_text_stays_in_place() {
        assert_eq!(fill(&["", " of ", " earned"], "{} von {} erhalten", "3 of 24 earned").as_deref(), Some("3 von 24 erhalten"));
        assert_eq!(fill(&["Match Screen (", ")"], "Wie Bildschirm ({})", "Match Screen (165)").as_deref(), Some("Wie Bildschirm (165)"));
        assert_eq!(fill(&["Match Screen (", ")"], "x", "Unlimited"), None);
        assert_eq!(say("en", "Match Screen (165)"), "Match Screen (165)");
        speak("nowhere");
        assert_eq!((spoken(), t("On").as_str()), ("en", "On"));
    }

    #[test]
    fn arabic_letters_join() {
        // Seen, lam with alef, meem: the last one first.
        assert_eq!(drawn("\u{633}\u{644}\u{627}\u{645}"), "\u{FEE1}\u{FEFC}\u{FEB3}");
        assert_eq!(drawn("\u{628}\u{628} 16/9 (\u{627})"), "(\u{FE8D}) 16/9 \u{FE90}\u{FE91}");
        assert_eq!(drawn("16/9 (x)"), "16/9 (x)");
        // As the game's own texts have them: a colossus and its number, a sentence and its stop.
        assert_eq!(for_game("\u{627}\u{628} 1"), "1 \u{627}\u{628}");
        assert_eq!(for_game("\u{627}\u{628} (2560 x 1440)."), ".(2560 x 1440) \u{627}\u{628}");
        assert_eq!(for_game("\u{627}. \u{628} DLSS."), ".DLSS \u{628} .\u{627}");
        assert_eq!(marked("\u{627} (2560 x 1440)"), "\u{627} (\u{200E}2560 x 1440\u{200E})");
        // Turned round part by part, as the game does it, every text comes out as it is drawn.
        for l in FILES.iter().find(|f| f.0 == "ar").unwrap().1.lines().filter_map(|l| l.split_once('\t')) {
            let own = for_game(&l.1.replace("{}", "3 x 4"));
            let c: Vec<char> = own.chars().collect();
            let arabic = |c: &char| ('\u{600}'..='\u{6FF}').contains(c);
            let (mut seen, mut i) = (String::new(), 0);
            while i < c.len() {
                if !arabic(&c[i]) {
                    seen.push(c[i]);
                    i += 1;
                    continue;
                }
                let to = i + (i..c.len()).take_while(|&k| arabic(&c[k]) || c[k] == ' ' && c.get(k + 1).is_some_and(arabic)).count();
                seen.push_str(&drawn(&c[i..to].iter().collect::<String>()));
                i = to;
            }
            assert_eq!(seen, drawn(&l.1.replace("{}", "3 x 4")), "{}", l.0);
        }
    }

    #[test]
    fn lines_break_where_they_may() {
        let l = |t: &str| pieces(t).iter().map(|(b, p)| format!("{}{p}", if *b { "_" } else { "|" })).collect::<String>();
        assert_eq!(l("One more try."), "|One_more_try.");
        assert_eq!(l("（保存）しました。 DLSS 2倍"), "|（保|存）|し|ま|し|た。_DLSS_2|倍");
    }

    /// Every list: known lines only and all of them, as many `{}` on both sides, no colon or semicolon in any script, no longer than there is room for, and in English what every player knows by its
    /// English name (docs/WORDS.md; `tools/words.py --check` says the same).
    #[test]
    fn every_word_list_is_whole_and_fits() {
        const STAYS: [&str; 18] = [
            "Frames In Between", "Upscaling", "Render Scale", "V-Sync", "Low Latency", "Ray-Traced", "Ray Tracing", "Anti-Aliasing", "HDR", "HUD", "Overlay", "Shader", "FPS", "DLSS", "FSR", "XeSS", "Native AA",
            "Ultra Performance",
        ];
        let plain = |t: &str| t.to_lowercase().replace('-', " ");
        let known: std::collections::HashSet<&str> = include_str!("words/en.txt").lines().filter(|l| !l.starts_with('#') && !l.is_empty()).collect();
        let mut bad = Vec::new();
        for (language, file) in FILES {
            let mut seen = std::collections::HashSet::new();
            for l in file.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
                let Some((from, to)) = l.split_once('\t') else { bad.push(format!("{language}: no tab: {l}")); continue };
                if !known.contains(from) { bad.push(format!("{language}: not a text of the port's: {from}")); }
                if !seen.insert(from) { bad.push(format!("{language}: twice: {from}")); }
                if to.trim() != to || to.is_empty() { bad.push(format!("{language}: blanks around it, or nothing: {from}")); }
                if to.contains([':', ';', '\u{FF1A}', '\u{FF1B}', '\u{61B}']) || from.contains([':', ';']) { bad.push(format!("{language}: a colon or a semicolon: {to}")); }
                if from.matches("{}").count() != to.matches("{}").count() { bad.push(format!("{language}: other {{}}: {to}")); }
                // (Letters of Chinese, Japanese and Korean are as wide as two; Thai's marks take no room.)
                let wide = |s: &str| s.chars().map(|c| match c as u32 { 0xE31 | 0xE34..=0xE3A | 0xE47..=0xE4E => 0, 0xE00..=0xE7F | 0x2010..=0x205F | 0xFE70..=0xFEFF => 1, 0x1100.. => 2, _ => 1 }).sum::<usize>();
                // (A sentence stays one, in the language's own signs; Thai has none, and in the East menus go without. A word cut short ends with a dot in some.)
                let ends = |t: &str| t.ends_with(['.', '?', '!', '\u{3002}', '\u{FF1F}', '\u{FF01}', '\u{61F}']) && !t.ends_with("...") && wide(t) > 5;
                if !matches!(language, "th" | "ja" | "ko" | "zh" | "zh-mo") && !from.ends_with("{}") && ends(from) != ends(to) { bad.push(format!("{language}: ends otherwise: {to}")); }
                // (Sentences, and what is said of how far something is, have a line of their own.)
                let most = if ends(from) || from.contains("{}") || from.ends_with("PC...") { 100 } else { 40 };
                if wide(to) > most { bad.push(format!("{language}: {} wide, {most} fit: {to}", wide(to))); }
                for t in STAYS {
                    // (In a sentence they may be said in the language.)
                    if plain(from).contains(&plain(t)) && !(t == "Frames In Between" && ends(from)) && !plain(to).contains(&plain(t).replace("traced", "trac").replace("tracing", "trac")) { bad.push(format!("{language}: {t} stays English: {to}")); }
                }
            }
            bad.extend(known.iter().filter(|k| !seen.contains(**k)).map(|k| format!("{language}: missing: {k}")));
        }
        assert!(bad.is_empty(), "{} faults:\n{}", bad.len(), bad.iter().take(80).cloned().collect::<Vec<_>>().join("\n"));
    }
}
