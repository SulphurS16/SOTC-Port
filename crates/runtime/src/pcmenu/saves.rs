//! The PC menu's Saves page: the save folder chosen (the saves copied along),
//! the folders opened in Explorer, and saves imported -- decrypted PS4 saves
//! or the port's own backups -- put in place at the next start (the title
//! holds its profile from its start on). How many backups are kept is a
//! setting (`savedata::set_backups`).
//!
//! The system's folder dialog runs on the game window's thread, owned by the
//! window (`window::run_on_window`): modal there, and the window keeps its
//! display mode. What came of it is told in a notice over the picture.

use crate::hle::libs::savedata;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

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
        "trophy_names" => |hwnd| {
            if let Some(d) = pick_folder(hwnd, "Choose the folder with your decrypted trophy files.", None) {
                crate::achievements::names_from(&d);
            }
        },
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
    if !crate::window::run_on_window(run) {
        BUSY.store(false, Ordering::Release);
    }
}

fn open(dir: &Path) {
    crate::info!("PC menu: opening {}", dir.display());
    if let Err(e) = std::process::Command::new("explorer.exe").arg(dir).spawn() {
        crate::warn!("PC menu: explorer: {e}");
    }
}

/// Tells the player (`hwnd` 0: the log only).
fn tell(hwnd: isize, text: &str) {
    if hwnd == 0 {
        return crate::info!("PC menu: {text}");
    }
    crate::achievements::notice("Saves", text);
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
            d.SetTitle(&HSTRING::from(sotc_config::words::t(title)))?;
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
    if let Some(picked) = pick_folder(hwnd, "Choose the folder for your saves.", Some(&base)) {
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
    let dir = (std::fs::canonicalize(&picked).ok() != std::fs::canonicalize(&paths.user).ok()).then(|| picked.clone());
    let (saves, backups) = paths.save_dirs(dir.as_deref());
    let setting = dir.as_ref().map(|d| d.display().to_string()).unwrap_or_default();
    wait_unmounted();
    use sotc_config::saves::Moved;
    match sotc_config::saves::move_to((&old, &savedata::backups_root().unwrap_or_else(|| old.with_file_name("save-backups"))), (&saves, &backups)) {
        Ok(Moved::Same) => tell(hwnd, "The saves are there already."),
        // (The title holds its profile from its start on: another one's saves count from the next.)
        Ok(Moved::Others) => {
            crate::config::persist("save_dir", &setting);
            tell(hwnd, "The saves in that folder are used from the next start on.");
        }
        Ok(Moved::Copied) => {
            crate::info!("PC menu: the saves were copied from {} to {}", old.display(), saves.display());
            savedata::set_root(saves, backups);
            crate::config::persist("save_dir", &setting);
            tell(hwnd, "The saves were copied there.");
        }
        Err(e) => {
            crate::warn!("PC menu: copying the saves to {}: {e}", saves.display());
            tell(hwnd, "The saves can't be copied there.");
        }
    }
}

fn import(hwnd: isize) {
    if let Some(src) = pick_folder(hwnd, "Choose a decrypted PS4 save or a backup.", None) {
        import_from(hwnd, &src);
    }
}

/// "Import Saves": a decrypted PS4 save (its folder, as a PS4 save tool
/// exports it: USR-DATA and sce_sys), a folder of them, or a backup of the
/// port's, staged for the next start.
fn import_from(hwnd: isize, src: &Path) {
    let (found, notes) = sotc_config::saves::find(src);
    if found.is_empty() {
        crate::info!("PC menu: no save to import in {}: {}", src.display(), notes.join(" "));
        return tell(hwnd, notes.first().map_or("There is no PS4 save in that folder.", String::as_str));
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
        return tell(hwnd, "The saves can't be copied.");
    }
    tell(hwnd, &if staged.len() == 1 { "One save is imported at the next start.".to_string() } else { format!("{} saves are imported at the next start.", staged.len()) });
}
