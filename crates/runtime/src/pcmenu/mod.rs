//! The PC settings menu inside the title's own Settings (docs/PC-SETTINGS.md): the
//! title's UI scenes and string tables, rewritten on the player's machine from the
//! player's files when the title opens its archives (`hle::kernel::vpak`).
//! `SOTC_PCMENU=0` leaves the title's files as they are.

pub mod oodle;

#[allow(unused_imports)]
use crate::hle::kernel::vpak;

/// The title's UI string tables (`text/common/_cmn/ui.<lang>.ctxt`, pakN).
pub const LANGUAGES: [&str; 23] = [
    "ar", "da", "de", "en-gb", "en", "es-419", "es", "fi", "fr", "it", "ja", "ko", "nl", "no", "pl", "pt-br", "pt", "ru", "sv", "th", "tr", "zh-mo",
    "zh",
];

const OPTIONS_SCENE: &str = "scripts/shadow/ui/_cmn/options.cgpr";

pub fn init() {
    if std::env::var("SOTC_PCMENU").is_ok_and(|v| v == "0") {
        crate::info!("PC menu: off (SOTC_PCMENU=0): the title's menus as they are");
        return;
    }
}
