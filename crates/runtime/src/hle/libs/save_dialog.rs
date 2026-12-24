//! libSceSaveDataDialog: the dialog's state machine; its lists and questions
//! are asked in the game's picture (`crate::ask`), or answered at once where
//! there is none to ask in (test runs, the old renderer).
//!
//! The title drives each dialog through its status: Open, poll UpdateStatus
//! until RUNNING, then either Close it after its own work (progress dialogs:
//! PROGRESS_BAR mode, the PROGRESS system message, user messages without
//! buttons) or wait for FINISHED (questions), then GetResult. Answered at
//! once, they finish on the second status query after Open with OK / YES (a
//! LIST picks its first item); progress dialogs stay RUNNING until the title
//! closes them.

use crate::hle::{Registry, cstr};
use crate::{reg, sysv};
use parking_lot::Mutex;

const STATUS_NONE: u32 = 0;
const STATUS_INITIALIZED: u32 = 1;
const STATUS_RUNNING: u32 = 2;
const STATUS_FINISHED: u32 = 3;

const MODE_LIST: u32 = 1;
const MODE_USER_MSG: u32 = 2;
const MODE_SYSTEM_MSG: u32 = 3;
const MODE_ERROR_CODE: u32 = 4;
const MODE_PROGRESS_BAR: u32 = 5;

const SYSMSG_PROGRESS: u32 = 5;
const BUTTON_TYPE_NONE: u32 = 2;
const BUTTON_OK_YES: u32 = 1;
const BUTTON_NO: u32 = 2;
const RESULT_CANCELED: i32 = 1;

const ERR_NOT_INITIALIZED: i32 = 0x80B8_0003u32 as i32;
const ERR_ALREADY_INITIALIZED: i32 = 0x80B8_0004u32 as i32;
const ERR_NOT_FINISHED: i32 = 0x80B8_0005u32 as i32;
const ERR_INVALID_STATE: i32 = 0x80B8_0006u32 as i32;
const ERR_PARAM_INVALID: i32 = 0x80B8_000Au32 as i32;
const ERR_NOT_RUNNING: i32 = 0x80B8_000Bu32 as i32;
const ERR_ARG_NULL: i32 = 0x80B8_000Du32 as i32;

struct Dialog {
    status: u32,
    mode: u32,
    waits_close: bool,
    /// Status queries since Open (a question finishes on the second).
    polls: u32,
    button: u32,
    user_data: u64,
    /// LIST: the directory chosen (empty: a new one).
    dir_name: [u8; 32],
    /// The player is being asked: it finishes with the answer.
    asked: bool,
    result: i32,
    /// Which opening it is: an answer to an earlier one counts no more.
    turn: u32,
}

static DIALOG: Mutex<Dialog> = Mutex::new(Dialog {
    status: STATUS_NONE,
    mode: 0,
    waits_close: false,
    polls: 0,
    button: 0,
    user_data: 0,
    dir_name: [0; 32],
    asked: false,
    result: 0,
    turn: 0,
});

/// The player answered: which button, the directory, or None for going back.
fn answer(turn: u32, a: Option<(u32, [u8; 32])>) {
    let mut d = DIALOG.lock();
    if d.turn != turn || d.status != STATUS_RUNNING {
        return;
    }
    d.status = STATUS_FINISHED;
    match a {
        Some((button, dir)) => (d.button, d.dir_name, d.result) = (button, dir, 0),
        None => (d.button, d.result) = (0, RESULT_CANCELED),
    }
    crate::info!("SaveDataDialog: {} answered: {}", mode_name(d.mode), a.map_or("back".to_string(), |(b, dir)| format!("button {b} '{}'", String::from_utf8_lossy(&dir[..dir.iter().position(|c| *c == 0).unwrap_or(32)]))));
}

/// The saves of a list as rows to choose from.
fn rows(user: i32, title: *const u8, dirs: &[[u8; 32]]) -> Vec<crate::ask::Row> {
    dirs.iter()
        .map(|d| {
            let name = String::from_utf8_lossy(&d[..d.iter().position(|c| *c == 0).unwrap_or(32)]).into_owned();
            let Some(s) = crate::hle::libs::savedata::describe(user, title, &name) else { return crate::ask::Row { title: name, ..Default::default() } };
            let (first, second) = if s.sub_title.is_empty() { (s.title, String::new()) } else { (s.sub_title, s.detail) };
            crate::ask::Row { title: first, lines: vec![second], side: crate::hle::libs::rtc::local_text(s.time), picture: crate::ask::png(&s.icon) }
        })
        .collect()
}

/// What the console says for its own messages, by their numbers: the text, and whether it is a question. (Its own words aren't in the game: English.)
fn system_message(t: u32, saving: bool, save: &str) -> (String, bool) {
    let what = if save.is_empty() { String::new() } else { format!("\n{save}") };
    match t {
        1 => ("There is no saved data.".into(), false),
        2 => (format!("{}{what}", if saving { "Do you want to save?" } else { "Do you want to load this saved data?" }), true),
        3 => (format!("Do you want to overwrite this saved data?{what}"), true),
        4 | 8 => ("There isn't enough free space for the saved data.".into(), false),
        6 => (format!("The saved data is damaged and can't be used.{what}"), false),
        7 => (if saving { "Saved." } else { "Loaded." }.into(), false),
        10 => ("The damaged saved data was deleted.".into(), false),
        11 => ("The saved data was damaged. New saved data was made.".into(), false),
        13 => ("The saved data is damaged. Do you want to restore it from its backup?".into(), true),
        14 => ("There is too much saved data.".into(), false),
        _ => (format!("Saved data: message {t}"), false),
    }
}

fn mode_name(mode: u32) -> &'static str {
    match mode {
        MODE_LIST => "list",
        MODE_USER_MSG => "user message",
        MODE_SYSTEM_MSG => "system message",
        MODE_ERROR_CODE => "error code",
        MODE_PROGRESS_BAR => "progress bar",
        _ => "invalid",
    }
}

fn sysmsg_name(t: u32) -> &'static str {
    match t {
        1 => "NODATA",
        2 => "CONFIRM",
        3 => "OVERWRITE",
        4 => "NOSPACE",
        5 => "PROGRESS",
        6 => "FILE_CORRUPTED",
        7 => "FINISHED",
        8 => "NOSPACE_CONTINUABLE",
        10 => "CORRUPTED_AND_DELETED",
        11 => "CORRUPTED_AND_CREATED",
        13 => "CORRUPTED_AND_RESTORE",
        14 => "TOTAL_SIZE_EXCEEDED",
        _ => "?",
    }
}

/// Advances a running question to FINISHED on its second status query.
fn poll(d: &mut Dialog) -> u32 {
    if d.status == STATUS_RUNNING && !d.waits_close && !d.asked {
        d.polls += 1;
        if d.polls >= 2 {
            d.status = STATUS_FINISHED;
            d.button = BUTTON_OK_YES;
            crate::info!("SaveDataDialog: {} answered OK/YES (auto-answered: no dialog UI)", mode_name(d.mode));
        }
    }
    d.status
}

sysv! {
    fn sceSaveDataDialogInitialize() -> i32 {
        let mut d = DIALOG.lock();
        if d.status != STATUS_NONE { return ERR_ALREADY_INITIALIZED; }
        d.status = STATUS_INITIALIZED;
        0
    }
    fn sceSaveDataDialogTerminate() -> i32 {
        let mut d = DIALOG.lock();
        if d.status == STATUS_NONE { return ERR_NOT_INITIALIZED; }
        d.status = STATUS_NONE;
        0
    }
    /// {base 0x30, size, mode @0x34, dispType @0x38, anim* @0x40, items* @0x48,
    /// userMsg* @0x50, sysMsg* @0x58, errorCode* @0x60, progressBar* @0x68,
    /// userData @0x70, option* @0x78}
    fn sceSaveDataDialogOpen(param: *const u8) -> i32 {
        if param.is_null() { return ERR_ARG_NULL; }
        let mut d = DIALOG.lock();
        if d.status != STATUS_INITIALIZED && d.status != STATUS_FINISHED { return ERR_INVALID_STATE; }
        let mode = *(param.add(0x34) as *const u32);
        let disp = match *(param.add(0x38) as *const u32) { 1 => "save", 2 => "load", 3 => "delete", _ => "?" };
        let ptr = |off: usize| *(param.add(off) as *const u64) as *const u8;
        let items = ptr(0x48);
        let mut dir_name = [0u8; 32];
        let mut first_dir = String::new();
        let mut all: Vec<[u8; 32]> = Vec::new();
        if !items.is_null() {
            // {userId, -, titleId*, dirName*, dirNameNum, ...}
            let dirs = *(items.add(0x10) as *const u64) as *const u8;
            if !dirs.is_null() && *(items.add(0x18) as *const u32) > 0 {
                all = (0..(*(items.add(0x18) as *const u32)).min(1024) as usize).map(|i| std::ptr::read_unaligned(dirs.add(32 * i) as *const [u8; 32])).collect();
                std::ptr::copy_nonoverlapping(dirs, dir_name.as_mut_ptr(), 32);
                dir_name[31] = 0;
                first_dir = cstr(dirs).to_string();
            }
        }
        let (waits_close, what) = match mode {
            MODE_PROGRESS_BAR => (true, String::new()),
            MODE_SYSTEM_MSG => {
                let s = ptr(0x58);
                let t = if s.is_null() { 0 } else { *(s as *const u32) };
                (t == SYSMSG_PROGRESS, format!(" {}", sysmsg_name(t)))
            }
            MODE_USER_MSG => {
                let u = ptr(0x50);
                if u.is_null() {
                    (false, String::new())
                } else {
                    let msg = *(u.add(8) as *const u64) as *const u8;
                    let text = if msg.is_null() { "" } else { cstr(msg) };
                    (*(u as *const u32) == BUTTON_TYPE_NONE, format!(" (buttons {}) \"{text}\"", *(u as *const u32)))
                }
            }
            MODE_ERROR_CODE => {
                let e = ptr(0x60);
                (false, if e.is_null() { String::new() } else { format!(" {:#x}", *(e as *const u32)) })
            }
            MODE_LIST => (false, String::new()),
            _ => return ERR_PARAM_INVALID,
        };
        crate::info!(
            "SaveDataDialog open: {} {}{what} for '{first_dir}'{}",
            disp,
            mode_name(mode),
            if waits_close { " (stays until the title closes it)" } else { "" }
        );
        let turn = d.turn.wrapping_add(1);
        // (The title asks for its state from another thread while this one still puts the box together.)
        let asked = !waits_close && crate::ask::can();
        *d = Dialog { status: STATUS_RUNNING, mode, waits_close, polls: 0, button: 0, user_data: ptr(0x70) as u64, dir_name, asked, result: 0, turn };
        drop(d);
        if !asked { return 0; }
        // {userId, -, titleId*, dirName*, dirNameNum, -, newItem* {title*, icon*, ...}, focusPos, -, focusPosDirName*, itemStyle}
        let (user, title) = if items.is_null() { (crate::hle::libs::app::USER_ID, std::ptr::null()) } else { (*(items as *const i32), *(items.add(8) as *const u64) as *const u8) };
        let mut b = crate::ask::empty();
        let made = match mode {
            MODE_LIST => {
                let new = if items.is_null() { 0 } else { *(items.add(0x20) as *const u64) };
                b.title = crate::pcmenu::hooks::game_text(if disp == "load" { "UI_LOAD_GAME" } else { "UI_SAVE" }).unwrap_or_else(|| if disp == "load" { "Load Game".into() } else { "Save".into() });
                b.rows = rows(user, title, &all);
                // The newest is chosen first, whatever the title says of that.
                b.at = all.iter().enumerate().max_by_key(|(_, n)| crate::hle::libs::savedata::describe(user, title, cstr(n.as_ptr())).map_or(0, |s| s.time)).map_or(0, |x| x.0);
                if new != 0 && disp == "save" {
                    let t = *(new as *const u64) as *const u8;
                    let t = if t.is_null() { String::new() } else { cstr(t).to_string() };
                    let t = if t.is_empty() { crate::pcmenu::hooks::game_text("SAVEINFO_NewGameProgress").unwrap_or_else(|| "New Save Game".into()) } else { t };
                    let row = crate::ask::Row { title: t, lines: vec![String::new()], ..Default::default() };
                    // The game lists a name of its own for it, one there is no save of (its number is -1), and knows it again in the answer.
                    match all.iter().position(|n| crate::hle::libs::savedata::describe(user, title, cstr(n.as_ptr())).is_none()) {
                        Some(i) => (b.rows[i], b.at) = (row, i),
                        None => {
                            b.rows.insert(0, row);
                            all.insert(0, [0; 32]);
                            b.at = 0;
                        }
                    }
                }
                b.done = Box::new(move |a| answer(turn, a.map(|i| (BUTTON_OK_YES, all.get(i).copied().unwrap_or([0; 32])))));
                true
            }
            MODE_USER_MSG | MODE_SYSTEM_MSG | MODE_ERROR_CODE => {
                let first = all.first().and_then(|n| crate::hle::libs::savedata::describe(user, title, cstr(n.as_ptr()))).map_or(String::new(), |s| s.sub_title);
                let (text, question) = match mode {
                    MODE_USER_MSG => {
                        let u = ptr(0x50);
                        if u.is_null() { (String::new(), false) } else {
                            let msg = *(u.add(8) as *const u64) as *const u8;
                            (if msg.is_null() { String::new() } else { cstr(msg).to_string() }, matches!(*(u as *const u32), 1 | 3))
                        }
                    }
                    MODE_SYSTEM_MSG => {
                        let s = ptr(0x58);
                        system_message(if s.is_null() { 0 } else { *(s as *const u32) }, disp == "save", &first)
                    }
                    _ => {
                        let e = ptr(0x60);
                        (format!("The saved data can't be used (error {:#010x}).", if e.is_null() { 0 } else { *(e as *const u32) }), false)
                    }
                };
                crate::ask::answers(&mut b, text, question);
                b.done = Box::new(move |a| answer(turn, a.map(|i| (if i == 0 { BUTTON_OK_YES } else { BUTTON_NO }, dir_name))));
                true
            }
            _ => false,
        };
        if !made || !crate::ask::open(b) { DIALOG.lock().asked = false; }
        0
    }
    fn sceSaveDataDialogUpdateStatus() -> u32 { poll(&mut DIALOG.lock()) }
    fn sceSaveDataDialogGetStatus() -> u32 { poll(&mut DIALOG.lock()) }
    fn sceSaveDataDialogIsReadyToDisplay() -> i32 { 1 }
    fn sceSaveDataDialogProgressBarSetValue(target: u32, rate: u32) -> i32 { 0 }
    /// {anim, reserved}: the title closes a running dialog (progress, or a
    /// question it no longer needs).
    fn sceSaveDataDialogClose(param: *const u8) -> i32 {
        let mut d = DIALOG.lock();
        if d.status != STATUS_RUNNING { return ERR_NOT_RUNNING; }
        d.status = STATUS_FINISHED;
        if d.asked { crate::ask::close(); }
        0
    }
    /// {mode, result, buttonId, -, dirName*, param*, userData, reserved}
    fn sceSaveDataDialogGetResult(result: *mut u8) -> i32 {
        if result.is_null() { return ERR_ARG_NULL; }
        let d = DIALOG.lock();
        if d.status != STATUS_FINISHED { return ERR_NOT_FINISHED; }
        *(result as *mut u32) = d.mode;
        *(result.add(4) as *mut i32) = d.result;
        *(result.add(8) as *mut u32) = d.button;
        let dir = *(result.add(16) as *const u64) as *mut u8;
        if !dir.is_null() && d.mode == MODE_LIST {
            std::ptr::copy_nonoverlapping(d.dir_name.as_ptr(), dir, 32);
        }
        *(result.add(32) as *mut u64) = d.user_data;
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceSaveDataDialog", [
        sceSaveDataDialogInitialize, sceSaveDataDialogTerminate, sceSaveDataDialogOpen,
        sceSaveDataDialogUpdateStatus, sceSaveDataDialogGetStatus, sceSaveDataDialogIsReadyToDisplay,
        sceSaveDataDialogProgressBarSetValue, sceSaveDataDialogClose, sceSaveDataDialogGetResult,
    ]);
}
