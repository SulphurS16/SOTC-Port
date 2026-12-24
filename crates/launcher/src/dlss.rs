//! NVIDIA's DLSS file. It is NVIDIA's software under NVIDIA's license and no part of the port's package: the player's own copy, in the folder `upscalers`. While it is missing the
//! launcher offers to fetch it from NVIDIA's own repository on GitHub, once the player accepts NVIDIA's license; it must be exactly that file (its size and SHA-256). (After the
//! another launcher, `crates/launcher/src/dlss.rs`.)

use std::path::{Path, PathBuf};

pub const FILE: &str = "nvngx_dlss.dll";
/// NVIDIA's DLSS SDK 310.9.16, the version the port was made and tried with.
const URL: &str = "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlss.dll";
const SIZE: u64 = 58_956_912;
const SUM: &str = "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e";
pub const LICENSE: &str = "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt";

pub fn there(folders: &[PathBuf]) -> bool {
    folders.iter().any(|d| d.join(FILE).is_file())
}

/// Fetches it into a folder. `far`: how far it is, 0 to 1.
pub fn fetch(dir: &Path, far: impl Fn(f32)) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("The folder can't be written to. {e}"))?;
    let part = dir.join(format!("{FILE}.part"));
    let long = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
    if long(&part) > SIZE {
        let _ = std::fs::remove_file(&part);
    }
    if long(&part) < SIZE {
        crate::update::download(URL, &part, SIZE, &far)?;
    }
    if long(&part) != SIZE || sotc_config::game::sum_of(&part).ok().as_deref() != Some(SUM) {
        let _ = std::fs::remove_file(&part);
        return Err("The download isn't right. Nothing was changed.".into());
    }
    std::fs::rename(&part, dir.join(FILE)).map_err(|e| format!("The folder can't be written to. {e}"))
}
