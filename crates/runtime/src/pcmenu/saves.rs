//! The PC menu's Saves page: the save folder chosen (the saves copied along),
//! the folders opened in Explorer, and saves imported -- decrypted PS4 saves
//! or the port's own backups -- put in place at the next start (the title
//! holds its profile from its start on). Automatic backups are a setting
//! (`savedata::set_auto_backups`).
//!
//! The Windows dialogs run on the game window's thread, owned by the window
//! (`window::run_on_window`): modal there, and the window keeps its display
//! mode.

use crate::hle::libs::savedata;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// The title's save directories begin so (SAVEDATA0ShadowProfile0,
/// SAVEDATA0ShadowProgress0, ..).
const DIR_PREFIX: &str = "SAVEDATA0Shadow";
/// The title's file in each of them.
const SAVE_FILE: &str = "USR-DATA";
const CAPTION: &str = "Shadow of the Colossus";

/// A dialog is open (one at a time).
static BUSY: AtomicBool = AtomicBool::new(false);

/// A Saves page button (`pcmenu::event`, the title's UI thread).
pub fn action(id: &str) {
    let f: fn(isize) = match id {
        "save_folder" => choose_folder,
        "import_saves" => import,
        "open_saves" => {
            let saves = savedata::root();
            let own = saves.join(crate::hle::libs::app::USER_ID.to_string()).join(sotc_config::saves::TITLE);
            open(if own.is_dir() { &own } else { &saves });
            return;
        }
        "trophy_key" => {
            crate::achievements::key_from_clipboard();
            return;
        }
        "open_backups" => {
            if let Some(b) = savedata::backups_root() {
                let _ = std::fs::create_dir_all(&b);
                open(&b);
            }
            return;
        }
        _ => return,
    };
    if BUSY.swap(true, Ordering::AcqRel) {
        return;
    }
    let run = Box::new(move |hwnd| {
        f(hwnd);
        BUSY.store(false, Ordering::Release);
    });
    if !crate::gpu::vk::window::run_on_window(run) {
        BUSY.store(false, Ordering::Release);
    }
}

fn open(dir: &Path) {
    crate::info!("PC menu: opening {}", dir.display());
    if let Err(e) = std::process::Command::new("explorer.exe").arg(dir).spawn() {
        crate::warn!("PC menu: explorer: {e}");
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// A message box owned by the window (`hwnd` 0: logged only); with `ask`, Yes
/// and No (true: Yes).
fn message(hwnd: isize, text: &str, ask: bool) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging::{IDYES, MB_ICONINFORMATION, MB_ICONQUESTION, MB_OK, MB_YESNO, MessageBoxW};
    crate::info!("PC menu: {}", text.replace('\n', " "));
    if hwnd == 0 {
        return false;
    }
    let (t, c) = (wide(text), wide(CAPTION));
    let flags = if ask { MB_YESNO | MB_ICONQUESTION } else { MB_OK | MB_ICONINFORMATION };
    unsafe { MessageBoxW(hwnd as _, t.as_ptr(), c.as_ptr(), flags) == IDYES }
}

/// The Windows folder picker (None: cancelled).
pub(crate) fn pick_folder(hwnd: isize, title: &str, start: Option<&Path>) -> Option<PathBuf> {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, COINIT, COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoCreateInstance, CoInitializeEx, CoTaskMemFree, IBindCtx};
    use windows::Win32::UI::Shell::{FOS_FORCEFILESYSTEM, FOS_PICKFOLDERS, FileOpenDialog, IFileOpenDialog, IShellItem, SHCreateItemFromParsingName, SIGDN_FILESYSPATH};
    use windows::core::HSTRING;
    let r = unsafe {
        let _ = CoInitializeEx(None, COINIT(COINIT_APARTMENTTHREADED.0 | COINIT_DISABLE_OLE1DDE.0));
        (|| -> windows::core::Result<Option<PathBuf>> {
            let d: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;
            d.SetOptions(d.GetOptions()? | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM)?;
            d.SetTitle(&HSTRING::from(title))?;
            if let Some(s) = start.filter(|s| s.is_dir()) {
                if let Ok(item) = SHCreateItemFromParsingName::<_, _, IShellItem>(&HSTRING::from(s.as_os_str()), None::<&IBindCtx>) {
                    let _ = d.SetFolder(&item);
                }
            }
            if d.Show(Some(HWND(hwnd as *mut _))).is_err() {
                return Ok(None);
            }
            let p = d.GetResult()?.GetDisplayName(SIGDN_FILESYSPATH)?;
            let s = p.to_string();
            CoTaskMemFree(Some(p.0 as *const _));
            Ok(s.ok().map(PathBuf::from))
        })()
    };
    match r {
        Ok(p) => p,
        Err(e) => {
            crate::warn!("PC menu: folder picker: {e}");
            None
        }
    }
}

fn same_path(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => a.to_string_lossy().trim_end_matches('\\').eq_ignore_ascii_case(b.to_string_lossy().trim_end_matches('\\')),
    }
}

/// Whether a folder holds any file (in it or below).
fn holds_files(dir: &Path) -> bool {
    std::fs::read_dir(dir).into_iter().flatten().flatten().any(|e| e.file_type().is_ok_and(|t| t.is_file()) || holds_files(&e.path()))
}

/// Waits (a while) until no save is mounted.
fn wait_unmounted() {
    let t = std::time::Instant::now();
    while savedata::mounted() && t.elapsed() < std::time::Duration::from_secs(3) {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// Control `saves folder|import <path>`: the menu's actions with that folder
/// picked, the results logged instead of shown.
pub fn control(what: &str, path: &Path) -> Result<(), String> {
    match what {
        "folder" => set_folder(0, path.to_path_buf()),
        "import" => import_from(0, path),
        _ => return Err("saves folder|import <path>, or saves <action>".into()),
    }
    Ok(())
}

fn choose_folder(hwnd: isize) {
    let old = savedata::root();
    let base = old.parent().map(Path::to_path_buf).unwrap_or_else(|| crate::config::paths().user.clone());
    if let Some(picked) = pick_folder(hwnd, "Choose the folder for your saves", Some(&base)) {
        set_folder(hwnd, picked);
    }
}

/// "Save Folder": the folder holding `saves` and `save-backups`. The saves go
/// along to a folder without saves, at once; a folder that holds saves
/// already is used from the next start.
fn set_folder(hwnd: isize, mut picked: PathBuf) {
    let paths = crate::config::paths();
    let old = savedata::root();
    if picked.file_name().is_some_and(|n| n.eq_ignore_ascii_case("saves")) {
        picked = picked.parent().map(Path::to_path_buf).unwrap_or(picked);
    }
    let dir = (!same_path(&picked, &paths.user)).then(|| picked.clone());
    let (saves, backups) = paths.save_dirs(dir.as_deref());
    if same_path(&saves, &old) {
        message(hwnd, &format!("Your saves are in {} already.", saves.display()), false);
        return;
    }
    let setting = dir.as_ref().map(|d| d.display().to_string()).unwrap_or_default();
    if holds_files(&saves) {
        crate::config::persist("save_dir", &setting);
        message(
            hwnd,
            &format!(
                "{} holds saves already: the game uses them from the next time it starts.\n\nUntil then it goes on saving in {}.",
                saves.display(),
                old.display()
            ),
            false,
        );
        return;
    }
    wait_unmounted();
    let mut r = savedata::copy_tree(&old, &saves);
    if let (Ok(()), Some(old_b)) = (&r, savedata::backups_root()) {
        if old_b.is_dir() && !holds_files(&backups) {
            r = savedata::copy_tree(&old_b, &backups);
        }
    }
    match r {
        Ok(()) => {
            savedata::set_root(saves.clone(), backups);
            crate::config::persist("save_dir", &setting);
            message(hwnd, &format!("Your saves are in {} now.\n\nThey were copied from {}, which keeps its copy.", saves.display(), old.display()), false);
        }
        Err(e) => {
            message(hwnd, &format!("Copying the saves to {} failed: {e}.\n\nThey stay in {}.", saves.display(), old.display()), false);
        }
    }
}

/// A save of this title in `dir`: its directory name (from its param.sfo, else
/// the folder's name, a PS4 save tool's `<title id>_<name>` too).
fn save_name(dir: &Path) -> Option<String> {
    if !dir.join(SAVE_FILE).is_file() {
        return None;
    }
    let from_sfo = std::fs::read(dir.join("sce_sys").join("param.sfo")).ok().and_then(|b| crate::hle::libs::app::parse_sfo(&b)).and_then(|m| match m.get("SAVEDATA_DIRECTORY") {
        Some(crate::hle::libs::app::SfoValue::Str(s)) => Some(s.clone()),
        _ => None,
    });
    let folder = dir.file_name()?.to_string_lossy().into_owned();
    let folder = match folder.split_once('_') {
        Some((t, rest)) if t.starts_with("CUSA") => rest.to_string(),
        _ => folder,
    };
    [from_sfo, Some(folder)].into_iter().flatten().find(|n| n.starts_with(DIR_PREFIX) && n.len() <= 32 && n.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'))
}

/// The saves in `src` (it and the folders below it, three deep: a copy of the
/// port's own `saves` folder holds them in `1\CUSA08809\`), and notes on what
/// was not usable. (The port's `.backup` copies and staged imports are not
/// saves to import.)
fn find_saves(src: &Path) -> (Vec<(PathBuf, String)>, Vec<String>) {
    let mut found: Vec<(PathBuf, String)> = Vec::new();
    let mut notes = Vec::new();
    let mut dirs = vec![(src.to_path_buf(), 0)];
    while let Some((d, depth)) = dirs.pop() {
        if let Some(n) = save_name(&d) {
            if !found.iter().any(|(_, m)| *m == n) {
                found.push((d, n));
            }
            continue;
        }
        if d.join(SAVE_FILE).is_file() {
            notes.push(format!("{} holds a save without this game's save name.", d.display()));
        }
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with("sdimg_") {
                notes.push(format!("{} is an encrypted PS4 save: it needs decrypting on a PS4 first.", e.path().display()));
            } else if depth < 3 && e.file_type().is_ok_and(|t| t.is_dir()) && name != "sce_sys" && name != ".backup" && name != "pending-import" {
                dirs.push((e.path(), depth + 1));
            }
        }
    }
    found.sort_by(|a, b| a.1.cmp(&b.1));
    (found, notes)
}

fn import(hwnd: isize) {
    if let Some(src) = pick_folder(hwnd, "Import saves: choose a decrypted PS4 save, a folder of saves or a backup", None) {
        import_from(hwnd, &src);
    }
}

/// "Import Saves": a decrypted PS4 save (its folder, as a PS4 save tool
/// exports it: USR-DATA and sce_sys), a folder of them, or a backup of the
/// port's, staged for the next start.
fn import_from(hwnd: isize, src: &Path) {
    let (found, notes) = find_saves(src);
    let notes = if notes.is_empty() { String::new() } else { format!("\n\n{}", notes.join("\n")) };
    if found.is_empty() {
        message(hwnd, &format!("No save of this game in {}.{notes}", src.display()), false);
        return;
    }
    let pending = savedata::pending_import_dir();
    let mut staged = Vec::new();
    for (dir, name) in &found {
        match savedata::replace_tree(dir, &pending.join(name)) {
            Ok(()) => {
                crate::info!("PC menu: save {name} from {} staged for import", dir.display());
                staged.push(name.as_str());
            }
            Err(e) => crate::warn!("PC menu: staging {} failed: {e}", dir.display()),
        }
    }
    if staged.is_empty() {
        message(hwnd, &format!("The saves in {} could not be copied.{notes}", src.display()), false);
        return;
    }
    let quit = message(
        hwnd,
        &format!(
            "Ready to import: {}.\n\nThe game puts them in place the next time it starts (the saves they replace are backed up first).{notes}\n\nQuit the game now?",
            staged.join(", ")
        ),
        true,
    );
    if quit {
        crate::info!("PC menu: quitting for the save import");
        crate::gpu::vk::window::CLOSED.store(true, Ordering::SeqCst);
    }
}
