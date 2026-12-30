//! Where a build keeps its files.
//!
//! - Development checkout (the executable under a directory holding `local\`
//!   or the workspace `Cargo.toml`; in a release build `local\`, `Cargo.toml`
//!   and `crates\` together): everything in `<root>\local` (git-ignored),
//!   runs in `local\runs`.
//! - Portable (`portable.txt` beside the executable, or `SOTC_HOME=<dir>`):
//!   everything in `<exe dir>\user` (or `<dir>`).
//! - Installed release (no checkout around it, or `sotc-release.txt` beside
//!   the executable, as packages up to 0.5.0 had): settings, bindings and
//!   saves in `%APPDATA%\SOTC`,
//!   caches and logs in `%LOCALAPPDATA%\SOTC`; game folders not set in the
//!   settings are looked for in `%LOCALAPPDATA%\SOTC\game`. On Linux
//!   `~/.local/share/sotc` and `~/.cache/sotc` (or where `XDG_DATA_HOME` and
//!   `XDG_CACHE_HOME` say), on a Mac `~/Library/Application Support/SOTC` and
//!   `~/Library/Caches/SOTC`.

use std::path::{Path, PathBuf};

pub const RELEASE_MARKER: &str = "sotc-release.txt";
pub const PORTABLE_MARKER: &str = "portable.txt";
/// The base application's and the update's folder names under `game_root`.
pub const BASE_DIR: &str = "CUSA08809";
pub const UPDATE_DIR: &str = "CUSA08809-patch";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Dev,
    Portable,
    User,
}

#[derive(Clone, Debug)]
pub struct Paths {
    pub layout: Layout,
    /// The executable's directory.
    pub exe_dir: PathBuf,
    /// Settings, bindings, saves and their backups.
    pub user: PathBuf,
    /// Pipeline cache, the guest's runtime directories, logs.
    pub cache: PathBuf,
    /// Where game folders not set in the settings are looked for.
    pub game_root: PathBuf,
}

/// A release build (`SOTC_RELEASE_BUILD` set while tools/package.ps1 builds
/// it): a checkout around the executable counts only as a whole - `local\`,
/// the workspace `Cargo.toml` and `crates\` - so a player's folder under one
/// that happens to hold a `local` folder or a `Cargo.toml` stays an installed
/// release without a marker file in the package.
const RELEASE_BUILD: bool = option_env!("SOTC_RELEASE_BUILD").is_some();

fn dev_root(dir: &Path, strict: bool) -> Option<PathBuf> {
    let mut p = Some(dir);
    while let Some(d) = p {
        let (local, cargo) = (d.join("local").is_dir(), d.join("Cargo.toml").is_file());
        if if strict { local && cargo && d.join("crates").is_dir() } else { local || cargo } {
            return Some(d.to_path_buf());
        }
        p = d.parent();
    }
    None
}

impl Paths {
    pub fn for_exe(exe: &Path) -> Paths {
        let exe_dir = exe.parent().map(Path::to_path_buf).unwrap_or_default();
        let portable = |dir: PathBuf| Paths { layout: Layout::Portable, exe_dir: exe_dir.clone(), user: dir.clone(), cache: dir.clone(), game_root: dir.join("game") };
        if let Some(home) = std::env::var_os("SOTC_HOME").filter(|h| !h.is_empty()) {
            return portable(PathBuf::from(home));
        }
        if exe_dir.join(PORTABLE_MARKER).is_file() {
            return portable(exe_dir.join("user"));
        }
        if !exe_dir.join(RELEASE_MARKER).is_file() {
            if let Some(root) = dev_root(&exe_dir, RELEASE_BUILD) {
                let local = root.join("local");
                return Paths { layout: Layout::Dev, exe_dir, user: local.clone(), cache: local.clone(), game_root: local.join("game") };
            }
        }
        Paths::installed(&exe_dir)
    }

    /// The installed release's paths (the player's own folders)
    /// for a program in `exe_dir`, whatever its layout.
    pub fn installed(exe_dir: &Path) -> Paths {
        let env_dir = |name: &str| std::env::var_os(name).filter(|d| !d.is_empty()).map(PathBuf::from);
        let home = |rest: &str| env_dir("HOME").map(|h| h.join(rest));
        let (user, cache, name) = if cfg!(windows) {
            (env_dir("APPDATA"), env_dir("LOCALAPPDATA"), "SOTC")
        } else if cfg!(target_os = "macos") {
            (home("Library/Application Support"), home("Library/Caches"), "SOTC")
        } else {
            (env_dir("XDG_DATA_HOME").or_else(|| home(".local/share")), env_dir("XDG_CACHE_HOME").or_else(|| home(".cache")), "sotc")
        };
        let [user, cache] = [user, cache].map(|d| d.unwrap_or_else(|| exe_dir.to_path_buf()).join(name));
        Paths { layout: Layout::User, exe_dir: exe_dir.to_path_buf(), user, game_root: cache.join("game"), cache }
    }

    pub fn current() -> Paths {
        Paths::for_exe(&std::env::current_exe().unwrap_or_default())
    }

    pub fn settings_file(&self) -> PathBuf {
        self.set().join("settings.txt")
    }

    pub fn input_file(&self) -> PathBuf {
        self.set().join("input.txt")
    }

    /// Where the settings lie. In a checkout `SOTC_SETTINGS=<dir>` has them elsewhere than beside the saves: test runs take a new player's instead of the developer's.
    fn set(&self) -> PathBuf {
        let own = std::env::var_os("SOTC_SETTINGS").filter(|d| self.layout == Layout::Dev && !d.is_empty());
        own.map_or_else(|| self.user.clone(), PathBuf::from)
    }

    pub fn saves(&self) -> PathBuf {
        self.user.join("saves")
    }

    /// Copies of earlier saves (`saves::backup`), newest last by name.
    pub fn save_backups(&self) -> PathBuf {
        self.user.join("save-backups")
    }

    /// The saves and their backups: under settings.txt's `save_dir` when set.
    pub fn save_dirs(&self, save_dir: Option<&Path>) -> (PathBuf, PathBuf) {
        match save_dir {
            Some(d) => (d.join("saves"), d.join("save-backups")),
            None => (self.saves(), self.save_backups()),
        }
    }

    /// One directory per run (log, crash report, screenshots).
    pub fn logs(&self) -> PathBuf {
        match self.layout {
            Layout::Dev => self.cache.join("runs"),
            _ => self.cache.join("logs"),
        }
    }

    /// Where `--prepare` keeps its log (and the game's own saves of that start, which are nobody's).
    pub fn preparing(&self) -> PathBuf {
        self.cache.join("preparing")
    }

    /// How many run directories to keep whole.
    pub fn logs_kept(&self) -> usize {
        match self.layout {
            Layout::Dev => 30,
            _ => 10,
        }
    }

    /// Bytes of older runs to keep slimmed to their logs and reports (0: older
    /// runs go whole). Development sessions come dozens a day, and the 30th run
    /// back can be this morning's baseline.
    pub fn logs_slim_budget(&self) -> u64 {
        match self.layout {
            Layout::Dev => 6 << 30,
            _ => 0,
        }
    }

    /// What the port makes on the player's disk and can make again, as far as it is there: prepared programs, translations, the console's own folders, logs.
    /// (Each by its name: the folder may hold the settings and the saves too.)
    pub fn made(&self) -> Vec<PathBuf> {
        // (From the pipeline cache on: what earlier versions kept, which nothing reads any more.)
        const NAMES: [&str; 12] =
            ["nvcache", "runtime", "preparing", "trophies", "upscalers", "running.txt", "this-pc.txt", "pipeline-cache.bin", "translation-cache.bin", "analysis-cache.bin", "pipeline-manifest.bin", "pipeline-manifest.built"];
        let mut l: Vec<PathBuf> = std::fs::read_dir(&self.cache)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.file_name().to_str().is_some_and(|n| NAMES.contains(&n) || (n.starts_with("native-") && e.path().is_file())))
            .map(|e| e.path())
            .collect();
        l.extend([self.logs()].into_iter().filter(|d| d.is_dir()));
        l
    }

    /// The pictures the player took (F12).
    pub fn screenshots(&self) -> PathBuf {
        self.user.join("screenshots")
    }

    pub fn runtime(&self) -> PathBuf {
        self.cache.join("runtime")
    }

    /// Where the vendor upscalers' libraries are looked for (DLSS, FSR,
    /// XeSS: the runtime's `upscale`): beside the program, then among the
    /// player's things (development: `local\upscalers`), where NVIDIA's file
    /// goes that they fetched: every later version finds it there. (Beside the
    /// program until 2026-12-28: a version unzipped elsewhere had to fetch it again.)
    pub fn upscalers(&self) -> Vec<PathBuf> {
        vec![self.exe_dir.join("upscalers"), self.cache.join("upscalers")]
    }

    pub fn default_base(&self) -> PathBuf {
        self.game_root.join(BASE_DIR)
    }

    pub fn default_update(&self) -> PathBuf {
        self.game_root.join(UPDATE_DIR)
    }

    /// What is known of the upscalers' starts, kept with the shaders prepared for this card.
    pub fn trials(&self) -> crate::trials::Trials {
        crate::trials::Trials::at(self.cache.clone())
    }

    /// What the game found this PC to offer, for the launcher (`table::Here`).
    pub fn this_pc(&self) -> PathBuf {
        self.cache.join("this-pc.txt")
    }

    /// Marks a running game (crash detection: a marker left behind means the
    /// previous run did not exit cleanly).
    pub fn running_marker(&self) -> PathBuf {
        self.cache.join("running.txt")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts() {
        let tmp = std::env::temp_dir().join(format!("sotc-config-paths-{}", std::process::id()));
        let dev = tmp.join("checkout");
        std::fs::create_dir_all(dev.join("local")).unwrap();
        std::fs::create_dir_all(dev.join("target").join("release")).unwrap();
        let exe = dev.join("target").join("release").join("sotc.exe");
        // (SOTC_HOME would override every layout.)
        if std::env::var_os("SOTC_HOME").is_none() {
            let p = Paths::for_exe(&exe);
            assert_eq!(p.layout, Layout::Dev);
            assert_eq!(p.user, dev.join("local"));
            assert_eq!(p.logs(), dev.join("local").join("runs"));
            assert_eq!(p.default_base(), dev.join("local").join("game").join(BASE_DIR));

            let rel = dev.join("dist").join("SOTC");
            std::fs::create_dir_all(&rel).unwrap();
            std::fs::write(rel.join(RELEASE_MARKER), "").unwrap();
            let p = Paths::for_exe(&rel.join("sotc.exe"));
            assert_eq!(p.layout, Layout::User);
            assert!(p.user.ends_with("SOTC") && p.cache.ends_with("SOTC"));

            std::fs::write(rel.join(PORTABLE_MARKER), "").unwrap();
            let p = Paths::for_exe(&rel.join("sotc.exe"));
            assert_eq!(p.layout, Layout::Portable);
            assert_eq!(p.user, rel.join("user"));
            assert_eq!(p.logs(), rel.join("user").join("logs"));
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn strict_checkout() {
        let tmp = std::env::temp_dir().join(format!("sotc-config-strict-{}", std::process::id()));
        let game = tmp.join("Games").join("another port-Port");
        std::fs::create_dir_all(&game).unwrap();
        // (A stray local folder above a player's folder.)
        std::fs::create_dir_all(tmp.join("local")).unwrap();
        assert_eq!(dev_root(&game, false), Some(tmp.clone()));
        assert_eq!(dev_root(&game, true), None);
        std::fs::write(tmp.join("Cargo.toml"), "").unwrap();
        std::fs::create_dir_all(tmp.join("crates")).unwrap();
        assert_eq!(dev_root(&game, true), Some(tmp.clone()));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
