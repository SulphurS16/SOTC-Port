//! NVIDIA's file for DLSS, fetched while the game runs, once the player has come to DLSS in the menu and said yes. The game itself reaches no network: the launcher's program does it
//! (`sotc-launcher --fetch-dlss`), says how far it is, and puts the file among the player's things, where the upscalers are looked for as well (`Paths::upscalers`). Then DLSS is on. (After the owner's
//! another port, its `crates/iss/src/fetch.rs`.)

use std::io::BufRead;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

/// The player doesn't want it fetched in this run.
static LATER: AtomicBool = AtomicBool::new(false);
/// How far it is, in percent (above 100: nothing is fetched).
static GOING: AtomicU32 = AtomicU32::new(u32::MAX);
pub fn progress() -> Option<u32> {
    Some(GOING.load(Relaxed)).filter(|n| *n <= 100)
}

/// Asks the player whether to fetch it, on a thread of the game's. False: there is nothing to ask, for they don't want it now, or the card can't do DLSS at all.
pub fn asks() -> bool {
    if progress().is_some() {
        return true;
    }
    if LATER.load(Relaxed) || !crate::upscale::lacks_only_the_file() || !launcher().is_file() || !crate::ask::can() {
        return false;
    }
    let t = sotc_config::words::t;
    let mut b = crate::ask::empty();
    b.title = "NVIDIA DLSS".into();
    b.text = t("DLSS needs a file from NVIDIA. Download it now? By doing so you accept NVIDIA's license.");
    b.rows = ["Download", "License", "Not Now"].map(|n| crate::ask::Row { title: t(n), ..Default::default() }).into();
    b.done = Box::new(|a| match a {
        Some(0) => begin(),
        // (It is read in the player's browser, and the question stays for later.)
        Some(1) => _ = Command::new("explorer.exe").arg(LICENSE).spawn(),
        _ => LATER.store(true, Relaxed),
    });
    crate::ask::open(b)
}
const LICENSE: &str = "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt";

fn launcher() -> std::path::PathBuf {
    sotc_config::paths::Paths::current().exe_dir.join(format!("sotc-launcher{}", std::env::consts::EXE_SUFFIX))
}

fn begin() {
    if GOING.swap(0, Relaxed) <= 100 {
        return;
    }
    let _ = std::thread::Builder::new().name("fetches DLSS".into()).spawn(|| {
        let said = fetch().unwrap_or_else(|e| e.to_string());
        GOING.store(u32::MAX, Relaxed);
        crate::info!("upscaler: NVIDIA's file for DLSS: {said}");
        if said != "ready" {
            return crate::achievements::notice("NVIDIA DLSS", &said);
        }
        if let Err(e) = super::set("upscaling", "dlss") {
            crate::warn!("upscaler: DLSS: {e}");
        }
        crate::achievements::notice("NVIDIA DLSS", "DLSS is ready.");
    });
}
/// What the launcher's program says at its end.
fn fetch() -> std::io::Result<String> {
    let mut c = Command::new(launcher());
    c.current_dir(sotc_config::paths::Paths::current().exe_dir).arg("--fetch-dlss").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
    let mut c = c.spawn()?;
    let mut said = String::new();
    for l in c.stdout.take().into_iter().flat_map(|o| std::io::BufReader::new(o).lines()).map_while(Result::ok) {
        match l.trim().parse::<u32>() {
            Ok(n) => GOING.store(n.min(100), Relaxed),
            Err(_) => said = l.trim().to_string(),
        }
    }
    c.wait()?;
    Ok(said)
}
