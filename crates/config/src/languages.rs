//! The languages the game's files hold texts in: which there are, what a player reads as their names, and the numbers the game and the console know them by. The launcher's first page offers them, and
//! the game's own Language page: one choice in two places (the runtime's `regions`).

/// One of them.
#[derive(Debug, PartialEq, Eq)]
pub struct Language {
    /// By the name of the game's text files (`ui.<code>.ctxt`): settings.txt's value.
    pub code: &'static str,
    /// In its own words.
    pub name: &'static str,
    /// The game's own number for it: its bit in the list of a release's languages.
    pub number: u32,
    /// The console's number for a system set to it.
    pub system: i32,
}
const fn one(code: &'static str, name: &'static str, number: u32, system: i32) -> Language {
    Language { code, name, number, system }
}
/// All of them, in the order they are offered (another port's). (No menu texts are there for Czech, Canadian French and Greek: 4, 11, 13.)
pub static ALL: [Language; 23] = [
    one("en", "English", 7, 1),
    one("en-gb", "English (UK)", 8, 18),
    one("de", "Deutsch", 12, 4),
    one("fr", "Fran\u{e7}ais", 10, 2),
    one("it", "Italiano", 14, 5),
    one("es", "Espa\u{f1}ol (Espa\u{f1}a)", 22, 3),
    one("es-419", "Espa\u{f1}ol (Latinoam\u{e9}rica)", 23, 20),
    one("pt", "Portugu\u{ea}s (Portugal)", 19, 7),
    one("pt-br", "Portugu\u{ea}s (Brasil)", 20, 17),
    one("nl", "Nederlands", 6, 6),
    one("da", "Dansk", 5, 14),
    one("fi", "Suomi", 9, 12),
    one("no", "Norsk", 17, 15),
    one("sv", "Svenska", 24, 13),
    one("pl", "Polski", 18, 16),
    one("tr", "T\u{fc}rk\u{e7}e", 25, 19),
    one("ru", "\u{420}\u{443}\u{441}\u{441}\u{43a}\u{438}\u{439}", 21, 8),
    one("ar", "\u{627}\u{644}\u{639}\u{631}\u{628}\u{64a}\u{629}", 1, 21),
    one("th", "\u{e44}\u{e17}\u{e22}", 26, 27),
    one("ja", "\u{65e5}\u{672c}\u{8a9e}", 15, 0),
    one("ko", "\u{d55c}\u{ad6d}\u{c5b4}", 16, 9),
    one("zh", "\u{7e41}\u{9ad4}\u{4e2d}\u{6587}", 3, 10),
    one("zh-mo", "\u{7b80}\u{4f53}\u{4e2d}\u{6587}", 2, 11),
];
/// settings.txt's value for the system's own.
pub const AUTO: &str = "auto";

/// By settings.txt's value: the name of its text file, or what files from before 2026-12-28 call it.
pub fn of(value: &str) -> Option<&'static Language> {
    // (Until then one name for each language, which stood for these.)
    const BEFORE: [(&str, &str); 19] = [
        ("english", "en"), ("spanish", "es-419"), ("french", "fr"), ("portuguese", "pt-br"), ("german", "de"), ("italian", "it"), ("dutch", "nl"), ("russian", "ru"), ("polish", "pl"), ("finnish", "fi"),
        ("swedish", "sv"), ("danish", "da"), ("norwegian", "no"), ("turkish", "tr"), ("arabic", "ar"), ("japanese", "ja"), ("korean", "ko"), ("chinese-traditional", "zh"), ("chinese-simplified", "zh-mo"),
    ];
    let v = value.trim().to_ascii_lowercase();
    let v = BEFORE.iter().find(|b| b.0 == v).map_or(v.as_str(), |b| b.1);
    ALL.iter().find(|l| l.code == v)
}
/// By the game's own number.
pub fn numbered(number: u32) -> Option<&'static Language> {
    ALL.iter().find(|l| l.number == number)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_is_there_once() {
        for (i, l) in ALL.iter().enumerate() {
            assert!(!ALL[..i].iter().any(|o| o.code == l.code || o.number == l.number || o.system == l.system || o.name == l.name), "{}", l.code);
            assert!(of(l.code) == Some(l) && numbered(l.number) == Some(l));
            // (The port has words in all of them; Britain's are English.)
            assert!(crate::words::has(l.code) || l.code.starts_with("en"), "{}", l.code);
        }
        assert_eq!([of("german"), of("Spanish"), of("chinese-simplified"), of("klingon"), of(AUTO)].map(|l| l.map(|l| l.code)), [Some("de"), Some("es-419"), Some("zh-mo"), None, None]);
    }
}
