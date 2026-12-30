//! Takes the port off the PC: its programs (by the package's own list), its shortcuts, its settings, what it made for itself, and at the player's word the saves, achievements and
//! pictures. The game's files stay; so does whatever else lies in its folders.

use sotc_config::paths::Paths;
use std::path::{Path, PathBuf};

/// Removes it all. `shortcuts`: those the port made. `saves`: the folders of the saves and their backups, where they go too. What couldn't go.
pub fn remove(paths: &Paths, shortcuts: &[PathBuf], saves: Option<(PathBuf, PathBuf)>) -> Vec<String> {
    let mut left = Vec::new();
    let mut gone = |p: &Path| {
        let r = match std::fs::symlink_metadata(p) {
            Ok(m) if m.is_dir() => std::fs::remove_dir_all(p),
            Ok(_) => std::fs::remove_file(p),
            Err(_) => return,
        };
        // (A program that runs can't be deleted on Windows, only moved: out of the way, to the folder for things that go by themselves.)
        let aside = std::env::temp_dir().join(format!("{}-{}", std::process::id(), p.file_name().unwrap_or_default().to_string_lossy()));
        if r.is_err() && std::fs::rename(p, aside).is_err() {
            left.push(p.file_name().unwrap_or_default().to_string_lossy().into_owned());
        }
    };
    shortcuts.iter().for_each(|p| gone(p));
    paths.made().iter().for_each(|p| gone(p));
    for f in [paths.settings_file(), paths.input_file()] {
        gone(&PathBuf::from(format!("{}.bak", f.display())));
        gone(&f);
    }
    // (The player's trophy key above all.)
    gone(&sotc_trophy::key_path(&paths.user));
    gone(&paths.user.join(crate::app::NO_CHECK));
    gone(&paths.user.join(crate::app::RESHELVE_OUT));
    if let Some((s, b)) = saves {
        gone(&s);
        gone(&b);
        gone(&paths.screenshots());
    }
    let root = &paths.exe_dir;
    let names = crate::update::installed(root);
    names.iter().for_each(|n| gone(&root.join(n)));
    gone(&root.join(crate::update::PLACE));
    // Folders of the package's that are empty now, the deepest first; then the port's own, if nothing of the player's is in them.
    let mut folders: Vec<&Path> = names.iter().flat_map(|n| Path::new(n).ancestors().skip(1)).filter(|p| !p.as_os_str().is_empty()).collect();
    folders.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
    for d in folders {
        let _ = std::fs::remove_dir(root.join(d));
    }
    for d in [&paths.user, &paths.cache] {
        let _ = std::fs::remove_dir(d);
    }
    if !names.is_empty() && paths.layout == sotc_config::paths::Layout::Portable && !paths.user.exists() {
        let _ = std::fs::remove_file(root.join(sotc_config::paths::PORTABLE_MARKER));
    }
    if !names.is_empty() {
        let _ = std::fs::remove_dir(root);
    }
    left
}

#[cfg(test)]
mod tests {
    use super::*;
    use sotc_config::paths::Layout;

    #[test]
    fn what_is_the_players_stays() {
        let d = std::env::temp_dir().join(format!("sotc-launcher-remove-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let put = |n: &str, t: &str| {
            std::fs::create_dir_all(d.join(n).parent().unwrap()).unwrap();
            std::fs::write(d.join(n), t).unwrap();
        };
        let user = d.join("user");
        let paths = Paths { layout: Layout::Portable, exe_dir: d.clone(), user: user.clone(), cache: user.clone(), game_root: user.join("game") };
        let saves = (user.join("saves"), user.join("save-backups"));
        put("files.txt", "sotc.exe\nupscalers/x.dll\nfiles.txt\n../outside.txt\nuser/saves\n");
        for n in ["sotc.exe", "upscalers/x.dll", "portable.txt", "user/settings.txt", "user/input.txt.bak", "user/trophy-key.txt", "user/no-update-check.txt", "user/reshelve.txt", "user/logs/1/sotc.log", "user/native-pipelines.txt", "user/saves/1/x", "user/game/CUSA08809/eboot.bin", "my notes.txt"] {
            put(n, "x");
        }
        let link = d.join("a desktop").join("Shadow of the Colossus.lnk");
        put("a desktop/Shadow of the Colossus.lnk", "x");
        assert!(remove(&paths, &[link.clone()], None).is_empty() && !link.exists());
        std::fs::remove_dir(d.join("a desktop")).unwrap();
        let there = |n: &str| d.join(n).exists();
        for n in ["sotc.exe", "upscalers", "files.txt", "user/settings.txt", "user/input.txt.bak", "user/trophy-key.txt", "user/no-update-check.txt", "user/reshelve.txt", "user/logs", "user/native-pipelines.txt"] {
            assert!(!there(n), "{n}");
        }
        assert!(there("user/saves/1/x") && there("user/game/CUSA08809/eboot.bin") && there("my notes.txt") && there("portable.txt"));
        // The saves too, at the player's word; an empty folder goes.
        put("files.txt", "files.txt\n");
        remove(&paths, &[], Some(saves.clone()));
        assert!(!there("user/saves") && there("user/game/CUSA08809/eboot.bin"));
        std::fs::remove_dir_all(&d).unwrap();
        put("files.txt", "files.txt\n");
        put("portable.txt", "");
        put("user/saves/1/x", "x");
        remove(&paths, &[], Some(saves));
        assert!(!d.exists());
    }
}
