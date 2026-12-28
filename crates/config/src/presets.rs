//! One choice for how fine the picture is: what each step sets of the settings that say so. (Their names are the settings' in settings.txt.)

/// Its names in settings terms and for the player.
pub const NAMES: [(&str, &str); 4] = [("low", "Low"), ("ps4", "Original (PS4)"), ("high", "High"), ("ultra", "Max")];

/// A setting, and what it is at each step.
pub const ROWS: [(&str, [&str; 4]); 5] = [
    ("detail", ["low", "ps4", "high", "ultra"]),
    ("shadows", ["low", "ps4", "high", "ultra"]),
    ("shadow_maps", ["1024", "1024", "2048", "4096"]),
    ("foliage", ["low", "ps4", "high", "ultra"]),
    ("texture_filtering", ["2x", "game", "8x", "16x"]),
];

/// Which step the settings are at; None: at none (the player's own mix).
pub fn at(get: impl Fn(&str) -> Option<String>) -> Option<usize> {
    let now: Vec<String> = ROWS.iter().map(|r| get(r.0).unwrap_or_default()).collect();
    (0..NAMES.len()).find(|&k| ROWS.iter().zip(&now).all(|(r, n)| r.1[k].eq_ignore_ascii_case(n)))
}
/// What a step (by its name) sets.
pub fn sets(name: &str) -> Vec<(&'static str, String)> {
    match NAMES.iter().position(|n| n.0 == name) {
        Some(k) => ROWS.iter().map(|r| (r.0, r.1[k].to_string())).collect(),
        None => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::Settings;

    #[test]
    fn a_step_is_known_by_what_it_sets_and_the_settings_take_it() {
        for (k, (name, _)) in NAMES.iter().enumerate() {
            let set = sets(name);
            assert_eq!(at(|key| set.iter().find(|s| s.0 == key).map(|s| s.1.clone())), Some(k));
            let text: String = set.iter().map(|(k, v)| format!("{k} = {v}\n")).collect();
            let (s, errs) = Settings::parse(&text);
            assert!(errs.is_empty(), "{errs:?}");
            let mut f = crate::kv::KvFile::parse("");
            s.store(&mut f);
            assert_eq!(at(|key| f.get(key).map(str::to_string)), Some(k));
        }
        // As the game comes: the PS4's step.
        let mut f = crate::kv::KvFile::parse("");
        Settings::default().store(&mut f);
        assert_eq!(at(|key| f.get(key).map(str::to_string)), Some(1));
        assert_eq!(at(|_| Some("mine".into())), None);
    }
}
