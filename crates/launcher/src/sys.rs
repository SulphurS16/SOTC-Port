//! What each system does its own way: shortcuts to the launcher.

use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Where {
    Desktop,
    Menu,
}
impl Where {
    /// What a player calls it here; None: this system has none.
    pub fn name(self) -> Option<&'static str> {
        match (self, std::env::consts::OS) {
            (Where::Desktop, "windows") => Some("Shortcut on the Desktop"),
            (Where::Menu, "windows") => Some("Shortcut in the Start Menu"),
            (Where::Menu, "linux") => Some("Entry in the Applications Menu"),
            _ => None,
        }
    }
}
const NAME: &str = "Shadow of the Colossus";

/// Where the shortcut is, or would be. (`SOTC_SHORTCUTS`: another folder, for tests.)
pub fn place(w: Where) -> Option<PathBuf> {
    let test = std::env::var_os("SOTC_SHORTCUTS").map(|d| PathBuf::from(d).join(if w == Where::Desktop { "desktop" } else { "menu" }));
    #[cfg(windows)]
    return test.or_else(|| windows::folder(w)).map(|d| d.join(format!("{NAME}.lnk")));
    #[cfg(not(windows))]
    {
        let home = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")));
        test.or_else(|| home.map(|h| h.join("applications"))).filter(|_| w == Where::Menu).map(|d| d.join("sotc-port.desktop"))
    }
}
pub fn has(w: Where) -> bool {
    place(w).is_some_and(|p| p.is_file())
}
/// Makes the shortcut to `program`, or takes it away.
pub fn set(w: Where, on: bool, program: &Path) -> Result<(), String> {
    let p = place(w).ok_or("This system has no such place.")?;
    if !on {
        return std::fs::remove_file(&p).map_err(|e| e.to_string());
    }
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    #[cfg(windows)]
    return windows::link(&p, program).map_err(|e| e.to_string());
    #[cfg(not(windows))]
    {
        let at = program.parent().unwrap_or(Path::new("/"));
        let text = format!("[Desktop Entry]\nType=Application\nName={NAME}\nExec=\"{}\"\nPath={}\nCategories=Game;\nTerminal=false\n", program.display(), at.display());
        std::fs::write(&p, text).map_err(|e| e.to_string())
    }
}

/// How far the player's clock is ahead of UTC at that time (seconds).
pub fn ahead(t: i64) -> i64 {
    #[cfg(windows)]
    return windows::ahead(t).unwrap_or(0);
    #[cfg(not(windows))]
    {
        // SAFETY: a time in, a filled record out.
        unsafe {
            let mut tm: libc::tm = std::mem::zeroed();
            let t = t as libc::time_t;
            if libc::localtime_r(&t, &mut tm).is_null() { 0 } else { tm.tm_gmtoff as i64 }
        }
    }
}

/// Puts a test's window behind all others.
pub fn behind(_window: usize) {
    #[cfg(windows)]
    // SAFETY: this program's own window.
    unsafe {
        use ::windows::Win32::Foundation::HWND;
        use ::windows::Win32::UI::WindowsAndMessaging::{HWND_BOTTOM, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SetWindowPos};
        let _ = SetWindowPos(HWND(_window as *mut _), Some(HWND_BOTTOM), 0, 0, 0, 0, SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE);
    }
}

/// The game's own language for the one the system is set to, by settings.txt's names; None: one the game doesn't have.
pub fn language() -> Option<&'static str> {
    let l = sdl::get()?.languages();
    l.iter().find_map(|(l, country)| {
        Some(match (l.as_str(), country.as_str()) {
            ("en", _) => "english",
            ("es", _) => "spanish",
            ("fr", _) => "french",
            ("pt", _) => "portuguese",
            ("de", _) => "german",
            ("it", _) => "italian",
            ("nl", _) => "dutch",
            ("ru", _) => "russian",
            ("pl", _) => "polish",
            ("fi", _) => "finnish",
            ("sv", _) => "swedish",
            ("da", _) => "danish",
            ("no" | "nb" | "nn", _) => "norwegian",
            ("tr", _) => "turkish",
            ("ar", _) => "arabic",
            ("ja", _) => "japanese",
            ("ko", _) => "korean",
            ("zh", "TW" | "HK" | "MO") => "chinese-traditional",
            ("zh", _) => "chinese-simplified",
            _ => return None,
        })
    })
}

#[cfg(windows)]
mod windows {
    use super::*;
    use ::windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree, IPersistFile};
    use ::windows::Win32::UI::Shell::{FOLDERID_Desktop, FOLDERID_Programs, IShellLinkW, KNOWN_FOLDER_FLAG, SHGetKnownFolderPath, ShellLink};
    use ::windows::core::{HSTRING, Interface};

    pub fn folder(w: Where) -> Option<PathBuf> {
        let id = if w == Where::Desktop { &FOLDERID_Desktop } else { &FOLDERID_Programs };
        // SAFETY: Windows' own text, copied and freed.
        unsafe {
            let p = SHGetKnownFolderPath(id, KNOWN_FOLDER_FLAG(0), None).ok()?;
            let s = p.to_string().ok();
            CoTaskMemFree(Some(p.0 as *const _));
            s.map(PathBuf::from)
        }
    }
    pub fn ahead(t: i64) -> Option<i64> {
        use ::windows::Win32::Foundation::{FILETIME, SYSTEMTIME};
        use ::windows::Win32::System::Time::{FileTimeToSystemTime, SystemTimeToFileTime, SystemTimeToTzSpecificLocalTime};
        // (Hundreds of nanoseconds since 1601.)
        let at = (t + 11_644_473_600) * 10_000_000;
        let (mut utc, mut own, mut back) = (SYSTEMTIME::default(), SYSTEMTIME::default(), FILETIME::default());
        // SAFETY: plain records in and out.
        unsafe {
            FileTimeToSystemTime(&FILETIME { dwLowDateTime: at as u32, dwHighDateTime: (at >> 32) as u32 }, &mut utc).ok()?;
            SystemTimeToTzSpecificLocalTime(None, &utc, &mut own).ok()?;
            SystemTimeToFileTime(&own, &mut back).ok()?;
        }
        Some((((back.dwHighDateTime as i64) << 32 | back.dwLowDateTime as i64) - at) / 10_000_000)
    }
    pub fn link(at: &Path, program: &Path) -> ::windows::core::Result<()> {
        // SAFETY: Windows' own objects, used on this thread only.
        unsafe {
            let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
            let l: IShellLinkW = CoCreateInstance(&ShellLink, None, CLSCTX_INPROC_SERVER)?;
            l.SetPath(&HSTRING::from(program.as_os_str()))?;
            if let Some(d) = program.parent() {
                l.SetWorkingDirectory(&HSTRING::from(d.as_os_str()))?;
            }
            l.SetDescription(&HSTRING::from(NAME))?;
            l.cast::<IPersistFile>()?.Save(&HSTRING::from(at.as_os_str()), true)
        }
    }
}
