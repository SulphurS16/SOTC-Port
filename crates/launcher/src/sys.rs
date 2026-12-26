//! What each system does its own way: shortcuts to the launcher, the player's clock, other processes, the window's frame.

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
            (Where::Desktop, "windows") => Some("Desktop Shortcut"),
            (Where::Menu, "windows") => Some("Start Menu Shortcut"),
            (Where::Menu, "linux") => Some("Menu Entry"),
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
    let Some(p) = place(w) else { return Ok(()) };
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

/// The languages the player set in the system, the wanted first (`("pt", "BR")`).
fn wanted() -> Vec<(String, String)> {
    sdl::get().map(|s| s.languages()).unwrap_or_default()
}
/// The launcher's own language, by the name of the game's text file.
pub fn language() -> &'static str {
    wanted().first().map_or("en", |(l, c)| sotc_config::words::of_system(l, c))
}
/// The game's language for the one the system is set to, by settings.txt's names; None: one the game doesn't have there.
pub fn games_language() -> Option<&'static str> {
    wanted().iter().find_map(|(l, c)| {
        Some(match sotc_config::words::of_system(l, c) {
            "en" if l != "en" => return None,
            "en" => "english",
            "es" | "es-419" => "spanish",
            "fr" => "french",
            "pt" | "pt-br" => "portuguese",
            "de" => "german",
            "it" => "italian",
            "nl" => "dutch",
            "ru" => "russian",
            "pl" => "polish",
            "fi" => "finnish",
            "sv" => "swedish",
            "da" => "danish",
            "no" => "norwegian",
            "tr" => "turkish",
            "ar" => "arabic",
            "ja" => "japanese",
            "ko" => "korean",
            "zh" => "chinese-traditional",
            "zh-mo" => "chinese-simplified",
            _ => return None,
        })
    })
}

/// The key where a US keyboard has a letter (`bindings::PLACE`; elsewhere than on Windows the US one's own).
pub fn key_there(letter: u8) -> Option<u8> {
    let place = *sotc_config::bindings::LETTER_PLACES.get(letter.wrapping_sub(b'A') as usize)?;
    #[cfg(windows)]
    {
        use ::windows::Win32::UI::Input::KeyboardAndMouse::{MAPVK_VSC_TO_VK_EX, MapVirtualKeyW};
        // SAFETY: a plain question.
        return Some(unsafe { MapVirtualKeyW(place as u32, MAPVK_VSC_TO_VK_EX) } as u8).filter(|k| *k != 0);
    }
    #[cfg(not(windows))]
    {
        let _ = place;
        None
    }
}

/// What stands on a key of the player's keyboard (`bindings::SIGN`; elsewhere than on Windows its English name).
pub fn key_sign(vk: u8) -> Option<char> {
    #[cfg(windows)]
    {
        use ::windows::Win32::UI::Input::KeyboardAndMouse::{MAPVK_VK_TO_CHAR, MapVirtualKeyW};
        // SAFETY: a plain question. (The highest bit: it only puts an accent on the next letter.)
        return char::from_u32(unsafe { MapVirtualKeyW(vk as u32, MAPVK_VK_TO_CHAR) } & 0xFFFF).filter(|c| *c != '\0');
    }
    #[cfg(not(windows))]
    {
        let _ = vk;
        None
    }
}

/// The virtual-key code of a key pressed in the window, by where it sits and what is written on it. (Windows itself says which sign a key has on the player's keyboard.)
pub fn code_of(key: u16) -> Option<u8> {
    let name = sdl::get().map(|s| s.key_name(key)).unwrap_or_default();
    let mut l = name.chars();
    let letter = l.next().filter(|_| l.next().is_none());
    #[cfg(windows)]
    {
        const PLACES: [(u16, u32); 12] = [(45, 0x0C), (46, 0x0D), (47, 0x1A), (48, 0x1B), (49, 0x2B), (51, 0x27), (52, 0x28), (53, 0x29), (54, 0x33), (55, 0x34), (56, 0x35), (100, 0x56)];
        if let Some(p) = PLACES.iter().find(|p| p.0 == key) {
            use ::windows::Win32::UI::Input::KeyboardAndMouse::{MAPVK_VSC_TO_VK_EX, MapVirtualKeyW};
            // SAFETY: a plain question.
            let vk = unsafe { MapVirtualKeyW(p.1, MAPVK_VSC_TO_VK_EX) } as u8;
            return if vk == 0 { sotc_config::bindings::code_of(key, letter) } else { Some(vk) };
        }
    }
    sotc_config::bindings::code_of(key, letter)
}

/// The window's frame is as light as what is in it, whatever the system's own colours are.
pub fn light_frame(_window: usize) {
    #[cfg(windows)]
    // SAFETY: the program's own window; a number as large as it is said to be.
    unsafe {
        use ::windows::Win32::Foundation::HWND;
        use ::windows::Win32::Graphics::Dwm::{DWMWA_USE_IMMERSIVE_DARK_MODE, DwmSetWindowAttribute};
        let dark = 0i32;
        let _ = DwmSetWindowAttribute(HWND(_window as *mut _), DWMWA_USE_IMMERSIVE_DARK_MODE, &dark as *const i32 as *const _, 4);
    }
}

/// Lets another program put its window in front: one this launcher started while its own window was. (Windows alone asks for that; without it the new window comes up behind.)
pub fn let_in_front(_process: u32) {
    #[cfg(windows)]
    // SAFETY: a number.
    unsafe {
        let _ = ::windows::Win32::UI::WindowsAndMessaging::AllowSetForegroundWindow(_process);
    }
}

/// Whether a process still runs, and what it gave back if it doesn't and that is known.
#[cfg(windows)]
fn state(pid: u32) -> Result<(), Option<u32>> {
    use ::windows::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
    use ::windows::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    // SAFETY: a handle for asking only, closed again.
    unsafe {
        let Ok(h) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else { return Err(None) };
        let mut code = 0u32;
        let known = GetExitCodeProcess(h, &mut code).is_ok();
        let _ = CloseHandle(h);
        if known && code == STILL_ACTIVE.0 as u32 { Ok(()) } else { Err(known.then_some(code)) }
    }
}
#[cfg(not(windows))]
fn state(pid: u32) -> Result<(), Option<u32>> {
    // (Signal 0 asks whether there is such a process.)
    // SAFETY: a number each.
    if unsafe { libc::kill(pid as libc::pid_t, 0) } == 0 { Ok(()) } else { Err(None) }
}
pub fn alive(pid: u32) -> bool {
    state(pid).is_ok()
}
/// Waits until it has ended; its code, where that is known.
pub fn wait_for(pid: u32) -> u32 {
    loop {
        match state(pid) {
            Ok(()) => std::thread::sleep(std::time::Duration::from_millis(500)),
            Err(code) => return code.unwrap_or(sotc_config::exit::FINE),
        }
    }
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
