//! libSceMsgDialog: the console's message boxes, in the game's picture (`crate::ask`), or answered OK / YES at once where there is none to ask in (test runs, the old
//! renderer).

use crate::hle::{Registry, cstr};
use crate::{reg, sysv};
use parking_lot::Mutex;

const INITIALIZED: u32 = 1;
const RUNNING: u32 = 2;
const FINISHED: u32 = 3;
const ERR_NOT_FINISHED: i32 = 0x80B8_0005u32 as i32;
const ERR_ARG_NULL: i32 = 0x80B8_000Du32 as i32;

struct Dialog {
    status: u32,
    mode: u32,
    /// Going back is 1; the button: 1 OK or yes, 2 no.
    result: i32,
    button: u32,
    turn: u32,
}
static DIALOG: Mutex<Dialog> = Mutex::new(Dialog { status: 0, mode: 0, result: 0, button: 0, turn: 0 });

fn answer(turn: u32, a: Option<usize>) {
    let mut d = DIALOG.lock();
    if d.turn == turn && d.status == RUNNING {
        (d.status, d.result, d.button) = (FINISHED, a.is_none() as i32, a.map_or(0, |i| i as u32 + 1));
        crate::info!("MsgDialog answered: button {}", d.button);
    }
}

sysv! {
    fn sceMsgDialogInitialize() -> i32 { DIALOG.lock().status = INITIALIZED; 0 }
    fn sceMsgDialogTerminate() -> i32 { DIALOG.lock().status = 0; 0 }
    /// {base 0x30, size @0x30, mode @0x38, userMsg* @0x40, progressBar* @0x48, sysMsg* @0x50}; a user message: {buttons, -, text*, {first*, second*}*}
    fn sceMsgDialogOpen(param: *const u8) -> i32 {
        if param.is_null() { return ERR_ARG_NULL; }
        let mode = *(param.add(0x38) as *const u32);
        let (user, sys) = (*(param.add(0x40) as *const u64), *(param.add(0x50) as *const u64));
        let (mut text, mut buttons) = (String::new(), 0);
        let mut own = [String::new(), String::new()];
        if mode == 1 && user != 0 {
            buttons = *(user as *const u32);
            let msg = *((user + 8) as *const u64) as *const u8;
            if !msg.is_null() { text = cstr(msg).to_string(); }
            let two = *((user + 16) as *const u64);
            if buttons == 9 && two != 0 {
                for (i, w) in own.iter_mut().enumerate() {
                    let p = *((two + 8 * i as u64) as *const u64) as *const u8;
                    if !p.is_null() { *w = cstr(p).to_string(); }
                }
            }
        } else if mode == 3 && sys != 0 {
            text = format!("System message {}", *(sys as *const i32));
        }
        // (2 without buttons, 5 and 6 while something is waited for: until the title closes it.)
        let waits = mode == 2 || matches!(buttons, 2 | 5 | 6);
        crate::info!("MsgDialog: mode {mode}, buttons {buttons}: {text}");
        let turn = {
            let mut d = DIALOG.lock();
            let turn = d.turn.wrapping_add(1);
            *d = Dialog { status: if waits { RUNNING } else { FINISHED }, mode, result: 0, button: 1, turn };
            turn
        };
        if !crate::ask::can() || text.is_empty() { return 0; }
        let mut b = crate::ask::empty();
        crate::ask::answers(&mut b, text, matches!(buttons, 1 | 3 | 7 | 8 | 9));
        if buttons == 9 {
            for (r, w) in b.rows.iter_mut().zip(own) { r.title = w; }
        }
        if waits { b.rows.clear(); b.back = false; }
        b.at = matches!(buttons, 7 | 8) as usize;
        b.done = Box::new(move |a| answer(turn, a));
        DIALOG.lock().status = RUNNING;
        if !crate::ask::open(b) { DIALOG.lock().status = if waits { RUNNING } else { FINISHED }; }
        0
    }
    fn sceMsgDialogUpdateStatus() -> u32 { DIALOG.lock().status }
    fn sceMsgDialogClose() -> i32 {
        let was = std::mem::replace(&mut DIALOG.lock().status, FINISHED);
        if was == RUNNING { crate::ask::close(); }
        0
    }
    /// {mode, result, buttonId, reserved[32]}
    fn sceMsgDialogGetResult(result: *mut u32) -> i32 {
        if result.is_null() { return ERR_ARG_NULL; }
        let d = DIALOG.lock();
        if d.status != FINISHED { return ERR_NOT_FINISHED; }
        std::ptr::write_bytes(result as *mut u8, 0, 44);
        *result = d.mode;
        *result.add(1) = d.result as u32;
        *result.add(2) = d.button;
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceMsgDialog", [sceMsgDialogInitialize, sceMsgDialogOpen, sceMsgDialogUpdateStatus, sceMsgDialogTerminate, sceMsgDialogClose, sceMsgDialogGetResult]);
}
