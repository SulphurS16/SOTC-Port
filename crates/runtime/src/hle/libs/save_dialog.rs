//! libSceSaveDataDialog without UI: the dialog's state machine, with answers
//! given at once.
//!
//! The title drives each dialog through its status: Open, poll UpdateStatus
//! until RUNNING, then either Close it after its own work (progress dialogs:
//! PROGRESS_BAR mode, the PROGRESS system message, user messages without
//! buttons) or wait for FINISHED (questions), then GetResult. Questions finish
//! on the second status query after Open, answered OK / YES (a LIST picks its
//! first item); progress dialogs stay RUNNING until the title closes them.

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
    /// LIST: the directory chosen (the first item).
    dir_name: [u8; 32],
}

static DIALOG: Mutex<Dialog> = Mutex::new(Dialog {
    status: STATUS_NONE,
    mode: 0,
    waits_close: false,
    polls: 0,
    button: 0,
    user_data: 0,
    dir_name: [0; 32],
});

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
    if d.status == STATUS_RUNNING && !d.waits_close {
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
        if !items.is_null() {
            // {userId, -, titleId*, dirName*, dirNameNum, ...}
            let dirs = *(items.add(0x10) as *const u64) as *const u8;
            if !dirs.is_null() && *(items.add(0x18) as *const u32) > 0 {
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
        *d = Dialog { status: STATUS_RUNNING, mode, waits_close, polls: 0, button: 0, user_data: ptr(0x70) as u64, dir_name };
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
        0
    }
    /// {mode, result, buttonId, -, dirName*, param*, userData, reserved}
    fn sceSaveDataDialogGetResult(result: *mut u8) -> i32 {
        if result.is_null() { return ERR_ARG_NULL; }
        let d = DIALOG.lock();
        if d.status != STATUS_FINISHED { return ERR_NOT_FINISHED; }
        *(result as *mut u32) = d.mode;
        *(result.add(4) as *mut i32) = 0; // OK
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
