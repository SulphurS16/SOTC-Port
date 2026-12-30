//! NVIDIA's DLSS file. It is NVIDIA's software under NVIDIA's license and no part of the port's package: the player's own copy, among their things, where every later version finds it
//! (`Paths::upscalers`). While it is missing whoever chooses DLSS is offered it from NVIDIA's own repository on GitHub, once they accept NVIDIA's license; it must be exactly that file (its size and
//! SHA-256). The game, which reaches no network itself, has this program do it (`sotc-launcher --fetch-dlss`). (After other ports launchers.)

use crate::update::By;
use std::path::{Path, PathBuf};

pub const FILE: &str = "nvngx_dlss.dll";
/// NVIDIA's DLSS SDK 310.9.16, the version the port was made and tried with.
const SIZE: u64 = 58_956_912;
const SUM: &str = "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e";
pub const LICENSE: &str = "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt";
/// Where NVIDIA's repository on GitHub gives it, and what it is asked for as: GitHub's servers for files, and its interface for programs. Some lines reach only one of them, and it is checked wherever it comes from.
/// (Another port, 0.3.1: a player's download had failed.)
const PLACES: [(&str, &str); 2] = [
    ("https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlss.dll", "application/octet-stream"),
    ("https://api.github.com/repos/NVIDIA/DLSS/contents/lib/Windows_x86_64/rel/nvngx_dlss.dll?ref=v310.9.16", "application/vnd.github.raw+json"),
];
/// How it is tried, one after the other, each going on where the last one stopped.
const WAYS: [(usize, By); 4] = [(0, By::Curl), (1, By::System), (0, By::System), (1, By::Curl)];

/// The folder it goes to.
pub fn place(p: &sotc_config::paths::Paths) -> PathBuf {
    p.upscalers().pop().unwrap_or_default()
}

/// Fetches it into a folder. `far`: how far it is, 0 to 1.
pub fn fetch(dir: &Path, far: impl Fn(f32)) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("The file can't be saved. {e}"))?;
    let part = dir.join(format!("{FILE}.part"));
    let long = || std::fs::metadata(&part).map_or(0, |m| m.len());
    let right = || long() == SIZE && sotc_config::game::sum_of(&part).ok().as_deref() == Some(SUM);
    if long() >= SIZE && !right() {
        let _ = std::fs::remove_file(&part);
    }
    // (A test's own two places, on this PC only.)
    let own = std::env::var("SOTC_DLSS_FROM").ok().filter(|_| crate::update::tested()).unwrap_or_default();
    let own: Vec<&str> = own.split_whitespace().collect();
    let mut wrong = None;
    let mut ways = WAYS.iter().filter(|w| w.1 == By::Curl || crate::http::THERE);
    while !right() {
        let Some(&(at, by)) = ways.next() else { return Err(wrong.unwrap_or_else(|| "The download is damaged. Nothing was changed.".to_string())) };
        if wrong.is_some() {
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
        let (url, accept) = PLACES[at];
        let e = match crate::update::download(own.get(at).copied().unwrap_or(url), accept, by, &part, SIZE, &far) {
            Ok(()) if right() => break,
            // (Something else came, a page of the line's owner say: nothing of it is gone on with.)
            Ok(()) => {
                let _ = std::fs::remove_file(&part);
                "The download is damaged. Nothing was changed.".to_string()
            }
            Err(e) => e,
        };
        // (Told is what was wrong the first time.)
        wrong.get_or_insert(e);
    }
    std::fs::rename(&part, dir.join(FILE)).map_err(|e| format!("The file can't be saved. {e}"))
}
