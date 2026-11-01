//! The title's string tables (`text/common/_cmn/ui.<lang>.ctxt`, `ui.global.ctxt`):
//! UTF-8 with a byte order mark, one `KEY:HASH=Text` line each, HASH the FNV-1a 32
//! of KEY in uppercase hex without leading zeros (`THOUSANDS_CUR_FORMAT:683C1FD`).
//! Scenes name their labels by KEY; the lines are in authoring order.

pub fn fnv1a(s: &str) -> u32 {
    s.bytes().fold(0x811c9dc5u32, |h, c| (h ^ c as u32).wrapping_mul(0x0100_0193))
}

pub fn line(key: &str, text: &str) -> String {
    format!("{key}:{:X}={}", fnv1a(key), text.replace(['\r', '\n'], " "))
}

fn key_of(l: &str) -> Option<&str> {
    l.trim_start_matches('\u{feff}').split_once(':').map(|(k, _)| k)
}

/// The text of a key, if the table has it.
pub fn get(table: &[u8], key: &str) -> Option<String> {
    let s = String::from_utf8_lossy(table);
    s.lines().find(|l| key_of(l) == Some(key)).and_then(|l| l.split_once('=')).map(|(_, t)| t.trim_end_matches('\r').to_string())
}

/// The table with these keys set: replaced in place where present, appended
/// otherwise (in the table's line endings).
pub fn set(table: &[u8], items: &[(&str, &str)]) -> Vec<u8> {
    let s = String::from_utf8_lossy(table);
    let crlf = s.contains("\r\n");
    let nl = if crlf { "\r\n" } else { "\n" };
    let mut lines: Vec<String> = s.split('\n').map(|l| l.trim_end_matches('\r').to_string()).collect();
    if lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    for (k, t) in items {
        let new = line(k, t);
        match lines.iter_mut().find(|l| key_of(l) == Some(k)) {
            Some(l) => *l = if l.starts_with('\u{feff}') { format!("\u{feff}{new}") } else { new },
            None => lines.push(new),
        }
    }
    let mut out = lines.join(nl);
    out.push_str(nl);
    out.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes() {
        // Lines of the title's tables.
        assert_eq!(line("UI_OPTIONS", "Settings"), "UI_OPTIONS:4B853292=Settings");
        assert_eq!(line("THOUSANDS_CUR_FORMAT", "x"), "THOUSANDS_CUR_FORMAT:683C1FD=x");
        assert_eq!(line("UI_LANGUAGE_ENGLISH", "English"), "UI_LANGUAGE_ENGLISH:6A4C5249=English");
    }

    #[test]
    fn edit() {
        let t = "\u{feff}A:1=one\nUI_OPTIONS:4B853292=Settings\n".as_bytes();
        let out = set(t, &[("UI_OPTIONS", "Options"), ("PC_NEW", "New\nline")]);
        let s = String::from_utf8(out).unwrap();
        assert_eq!(s, format!("\u{feff}A:1=one\nUI_OPTIONS:4B853292=Options\n{}\n", line("PC_NEW", "New line")));
        assert_eq!(get(s.as_bytes(), "UI_OPTIONS").as_deref(), Some("Options"));
        assert_eq!(get(s.as_bytes(), "A").as_deref(), Some("one"));
        assert_eq!(get(s.as_bytes(), "B"), None);
    }
}
