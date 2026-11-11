//! The title's pooled-handle release list (read in Ghidra on 2026-11-11
//! after a crash at colossus 11, run 20261111-135426). The game-update loop
//! (+0x579000) starts each pass with a walk of the list (+0x577a00) that
//! handles released by +0x577960 are pushed onto (their released flag,
//! +0xe bit 0, set; next pointer at +0x20); handles whose count reaches
//! zero are processed there (their callbacks, their payload at +0 freed and
//! cleared). The crash read a node's next pointer that held float data -- a
//! listed handle's memory reused -- as did the one of 2026-10-24 (the
//! release itself, from a material teardown).
//!
//! What it is: a handle released twice. The material teardown (+0x6790e0,
//! its parameter slots: release, then the slot cleared) released handle
//! 0x102141f420 a second time 2 minutes after a jump into colossus 11, its
//! first release already processed (payload 0, flag set) -- one in 47,424
//! releases (run 20261111-143908). Pushed again, an object whose memory its
//! owner may free and reuse sits in the list. Every call comes from the
//! game-update thread (no cross-thread use: the list's lock is the title's
//! cooperative fiber semaphore, +0x574290 / +0x574c40 / +0x574b90).
//!
//! `tune handle_once` (1): a release of a handle whose released flag is set
//! already is left out (logged with where that handle was released before).
//! The title clears the flag when it hands a handle out again (it was set
//! at no other of those releases), so only repeats are left out.
//! Control `handles`: calls by OS thread, repeats. `SOTC_HANDLE_PROBE=0`
//! leaves the title's code alone.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// The release (`push rbp; mov rbp,rsp; push r14`) and the list walk
/// (`push rbp; mov rbp,rsp; push r15`).
const RELEASE: (u64, &[u8]) = (0x577960, &[0x55, 0x48, 0x89, 0xE5, 0x41, 0x56]);
const WALK: (u64, &[u8]) = (0x577a00, &[0x55, 0x48, 0x89, 0xE5, 0x41, 0x57]);
/// The update loop's instruction after its call of the walk (its only
/// caller): `mov dword ptr [rbx], 0` -- the walk has returned.
const WALK_END: (u64, &[u8]) = (0x579014, &[0xC7, 0x03, 0x00, 0x00, 0x00, 0x00]);
/// The material teardown that released a handle twice (its parameter
/// slots; `push rbp; mov rbp,rsp; push r15`), and its extent.
const TEARDOWN: (u64, &[u8]) = (0x6790e0, &[0x55, 0x48, 0x89, 0xE5, 0x41, 0x57]);
const TEARDOWN_END: u64 = 0x6790e0 + 231;
/// The eboot's code segment (ph0, read and execute): a handle's release
/// callback (+0x30) points there or is 0.
const CODE_END: u64 = 0x1593978;

static BASE: AtomicU64 = AtomicU64::new(0);
/// Per function (0 release, 1 walk): (OS thread id, its name, calls).
static CALLS: Mutex<[Vec<(u32, String, u64)>; 2]> = Mutex::new([Vec::new(), Vec::new()]);
/// The OS thread inside the walk now (0: none), and releases from another OS
/// thread while it was set.
static WALKER: AtomicU64 = AtomicU64::new(0);
static OVERLAPS: AtomicU64 = AtomicU64::new(0);
/// Releases of a handle whose released flag was set already, and those left
/// out (`tune handle_once`).
static AGAIN: AtomicU64 = AtomicU64::new(0);
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
/// Per handle: where it was last released from (the return address, guest
/// offset) and the walk count then.
static LAST: Mutex<Option<HashMap<u64, (u64, u64, u64)>>> = Mutex::new(None);
static WALKS: AtomicU64 = AtomicU64::new(0);
/// The material the teardown runs for now (game-update thread only).
static TEARING: AtomicU64 = AtomicU64::new(0);

pub fn install(p: &mut crate::patch::Patcher) {
    if std::env::var("SOTC_HANDLE_PROBE").is_ok_and(|v| v == "0") {
        return;
    }
    BASE.store(p.base, Ordering::Relaxed);
    for (k, site) in [RELEASE, WALK, WALK_END, TEARDOWN].into_iter().enumerate() {
        let f = match k {
            0 => note_release as extern "sysv64" fn(u64, u64) -> u32 as usize as u64,
            1 => note_walk as extern "sysv64" fn(u64, u64) -> u32 as usize as u64,
            2 => note_walk_end as extern "sysv64" fn(u64, u64) -> u32 as usize as u64,
            _ => note_teardown as extern "sysv64" fn(u64, u64) -> u32 as usize as u64,
        };
        match p.detour(site.0, site.1, |at| hook_code(at, f)) {
            Ok(_) => crate::info!("handle pool: +{:#x} hooked{}", site.0, if k == 0 { format!(" (tune handle_once {})", crate::tune::get(crate::tune::HANDLE_ONCE)) } else { String::new() }),
            Err(e) => crate::warn!("handle pool: +{:#x} not hooked: {e}", site.0),
        }
    }
}

/// Saves the argument registers, calls `f(rdi, return address)` on an
/// aligned stack, restores them; returns at once when `f` gave nonzero,
/// else goes on into the function.
fn hook_code(at: u64, f: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let ef = |e: IcedError| e.to_string();
    let mut a = CodeAssembler::new(64).map_err(ef)?;
    let mut skip = a.create_label();
    let mut go_on = a.create_label();
    let saved = [rdi, rsi, rdx, rcx, r8, r9, rax, r10, r11];
    for r in saved {
        a.push(r).map_err(ef)?;
    }
    a.mov(rsi, qword_ptr(rsp + 8 * saved.len() as i32)).map_err(ef)?;
    a.push(rbx).map_err(ef)?;
    a.mov(rbx, rsp).map_err(ef)?;
    a.and(rsp, -16).map_err(ef)?;
    a.mov(rax, f).map_err(ef)?;
    a.call(rax).map_err(ef)?;
    // (Flags survive the moves and pops below.)
    a.test(eax, eax).map_err(ef)?;
    a.mov(rsp, rbx).map_err(ef)?;
    a.pop(rbx).map_err(ef)?;
    for r in saved.iter().rev() {
        a.pop(*r).map_err(ef)?;
    }
    a.jnz(skip).map_err(ef)?;
    a.jmp(go_on).map_err(ef)?;
    a.set_label(&mut skip).map_err(ef)?;
    a.ret().map_err(ef)?;
    a.set_label(&mut go_on).map_err(ef)?;
    a.nop().map_err(ef)?;
    a.assemble(at).map_err(ef)
}

fn tid() -> u32 {
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

fn rel(ret: u64) -> u64 {
    ret.wrapping_sub(BASE.load(Ordering::Relaxed))
}

fn count(k: usize, ret: u64) {
    let me = tid();
    let mut g = CALLS.lock();
    match g[k].iter_mut().find(|e| e.0 == me) {
        Some(e) => e.2 += 1,
        None => {
            let name = crate::log::thread_name();
            crate::info!("handle pool: {} called by thread {me} '{name}' for the first time (from +{:#x})", ["release +0x577960", "list walk +0x577a00"][k], rel(ret));
            g[k].push((me, name, 1));
        }
    }
}

/// 1: leave this release out.
extern "sysv64" fn note_release(handle: u64, ret: u64) -> u32 {
    let w = WALKER.load(Ordering::Acquire);
    if w != 0 && w != tid() as u64 {
        let n = OVERLAPS.fetch_add(1, Ordering::Relaxed);
        if n < 20 {
            crate::warn!("handle pool: a release from thread {} '{}' (from +{:#x}) while thread {w} walks the list", tid(), crate::log::thread_name(), rel(ret));
        }
    }
    count(0, ret);
    if !crate::mem::is_guest(handle, 0x40) {
        return 0;
    }
    let walks = WALKS.load(Ordering::Relaxed);
    let r = rel(ret);
    let material = if (TEARDOWN.0..TEARDOWN_END).contains(&r) { TEARING.load(Ordering::Relaxed) } else { 0 };
    let before = LAST.lock().get_or_insert_with(HashMap::new).insert(handle, (r, walks, material));
    let flags = unsafe { std::ptr::read_volatile((handle + 0xe) as *const u8) };
    // (A handle whose memory was reused carries anything there: the crash
    // of 2026-10-24 called such a callback. Not one of the title's
    // functions: left out like a repeat.)
    let cb = unsafe { std::ptr::read_volatile((handle + 0x30) as *const u64) };
    let base = BASE.load(Ordering::Relaxed);
    let bad_cb = cb != 0 && !(base..base + CODE_END).contains(&cb);
    if flags & 1 == 0 && !bad_cb {
        return 0;
    }
    let skip = crate::tune::get(crate::tune::HANDLE_ONCE) != 0;
    let n = AGAIN.fetch_add(1, Ordering::Relaxed);
    if skip {
        LEFT_OUT.fetch_add(1, Ordering::Relaxed);
    }
    if n < 40 || n % 1000 == 0 {
        let rd = |o: u64| unsafe { std::ptr::read_volatile((handle + o) as *const u64) };
        let prev = before.map_or_else(|| "not seen before".to_string(), |(r, wk, m)| format!("released before from +{r:#x} (material {m:#x}), {} walks ago", walks - wk));
        crate::warn!(
            "handle pool: handle {handle:#x} {} (#{n}, from +{:#x} (material {material:#x}), thread '{}'; {prev}): +0 {:#x}, +8 {:#x}, +0x20 {:#x}, +0x30 {:#x}{}",
            if bad_cb { "released with a callback outside the title's code" } else { "released again" },
            r,
            crate::log::thread_name(),
            rd(0),
            rd(8),
            rd(0x20),
            rd(0x30),
            if skip { " -- left out" } else { "" }
        );
    }
    skip as u32
}

extern "sysv64" fn note_walk(_arg: u64, ret: u64) -> u32 {
    WALKER.store(tid() as u64, Ordering::Release);
    WALKS.fetch_add(1, Ordering::Relaxed);
    count(1, ret);
    0
}

extern "sysv64" fn note_teardown(material: u64, _ret: u64) -> u32 {
    TEARING.store(material, Ordering::Relaxed);
    0
}

extern "sysv64" fn note_walk_end(_arg: u64, _ret: u64) -> u32 {
    WALKER.store(0, Ordering::Release);
    0
}

/// The calls by thread so far (control `handles`).
pub fn report() {
    let g = CALLS.lock();
    for (k, name) in ["release +0x577960", "list walk +0x577a00"].iter().enumerate() {
        let v: Vec<String> = g[k].iter().map(|(t, n, c)| format!("{t} '{n}' {c}")).collect();
        crate::info!("handle pool: {name} by thread: {}", v.join(", "));
    }
    crate::info!(
        "handle pool: releases from another thread during a walk: {}; handles released again: {} ({} left out, tune handle_once {})",
        OVERLAPS.load(Ordering::Relaxed),
        AGAIN.load(Ordering::Relaxed),
        LEFT_OUT.load(Ordering::Relaxed),
        crate::tune::get(crate::tune::HANDLE_ONCE)
    );
}
