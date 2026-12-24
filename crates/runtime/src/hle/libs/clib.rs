//! The C and C++ library the game calls (`crates/clib`, from another port), and what it needs of the port. Sony's own (`libc.prx`), which comes with every dump, isn't loaded
//! any more; `SOTC_CLIB=sony` runs the game on it as until 2026-12-24, `SOTC_CLIB=check` holds the two against each other (`clibcheck.rs`).

use crate::hle::Registry;
use crate::hle::kernel::fs;
use clib::files::{Files, Mode};
use std::sync::OnceLock;

/// Whether the game runs on Sony's.
pub fn sony() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| std::env::var("SOTC_CLIB").is_ok_and(|v| v == "sony" || v == "check"))
}

struct Port;
impl Files for Port {
    fn open(&self, path: &[u8], m: Mode) -> Result<i32, i32> {
        let how = if m.read && m.write { fs::O_RDWR } else if m.write { 1 } else { 0 };
        let flag = |on: bool, f: i32| if on { f } else { 0 };
        let r = fs::vfs_open(&String::from_utf8_lossy(path), how | flag(m.make, fs::O_CREAT) | flag(m.empty, fs::O_TRUNC) | flag(m.append, fs::O_APPEND) | flag(m.only_new, fs::O_EXCL), 0o666);
        if r < 0 { Err(r & 0xFFFF) } else { Ok(r) }
    }
    fn close(&self, file: i32) {
        fs::vfs_close(file);
    }
    fn read(&self, file: i32, to: &mut [u8]) -> Result<usize, i32> {
        fs::vfs_read(file, to)
    }
    fn write(&self, file: i32, from: &[u8]) -> Result<usize, i32> {
        fs::pwrite_fd(file, from, None)
    }
    fn seek(&self, file: i32, by: i64, from: i32) -> Result<i64, i32> {
        let r = fs::vfs_lseek(file, by, from);
        if r < 0 { Err(r as i32 & 0xFFFF) } else { Ok(r) }
    }
    fn remove(&self, path: &[u8]) -> Result<(), i32> {
        let r = fs::vfs_unlink(&String::from_utf8_lossy(path));
        if r < 0 { Err(r & 0xFFFF) } else { Ok(()) }
    }
    fn say(&self, error: i32) -> &'static std::ffi::CStr {
        match error {
            0 => c"No error",
            1 => c"Operation not permitted",
            2 => c"No such file or directory",
            5 => c"Input/output error",
            9 => c"Bad file descriptor",
            12 => c"Cannot allocate memory",
            13 => c"Permission denied",
            17 => c"File exists",
            20 => c"Not a directory",
            21 => c"Is a directory",
            22 => c"Invalid argument",
            24 => c"Too many open files",
            27 => c"File too large",
            28 => c"No space left on device",
            30 => c"Read-only file system",
            34 => c"Result too large",
            _ => c"Unknown error",
        }
    }
}

fn say(b: &[u8], _error: bool) {
    for line in String::from_utf8_lossy(b).trim_end_matches('\n').split('\n') {
        crate::info!("[the game] {line}");
    }
}
fn exit(code: i32) -> ! {
    crate::info!("the game ends by itself with {code}");
    crate::shutdown(code)
}
/// It gives up: why. (Who called stands in the threads' list.)
fn stop(why: &str) -> ! {
    crate::error!("the game gives up: {why}");
    crate::thread::dump_threads("the game gave up");
    crate::fatal_exit(sotc_config::exit::CRASH, "the game gave up (its own check failed)")
}
fn module(at: u64) -> Option<clib::unwind::Module> {
    static ALL: OnceLock<Vec<clib::unwind::Module>> = OnceLock::new();
    // (Nothing is thrown before all of them are loaded.)
    let l = ALL.get_or_init(|| crate::loader::MODULES.read().iter().filter_map(|m| m.eh_frame_hdr.map(|(at, _)| clib::unwind::Module { from: m.base, to: m.base + m.size, frames: at })).collect());
    l.iter().find(|m| at >= m.from && at < m.to).copied()
}

pub fn register(r: &mut Registry) {
    clib::begin(clib::Host { errno: crate::hle::kernel::misc::errno, say, files: &Port, zone: |_| (0, false), exit, stop, module });
    if sony() {
        r.func_nid("libkernel", "OjWstbIRPUo", "setcontext", setcontext as *const () as u64);
    }
    for (name, at, data) in clib::table() {
        for lib in ["libc", "libSceLibcInternal"] {
            match name.strip_prefix('#') {
                // (Its number is known, its name not.)
                Some(nid) => r.data_nid(lib, nid, name, at),
                None if data => r.data(lib, name, at),
                None => r.func(lib, name, at),
            }
        }
    }
}

/// What Sony's library goes on by where something is caught (`setcontext`): the registers stand 0x40 into what it is given, in FreeBSD's order. Only for comparing: exceptions ended the game
/// on Sony's library until 2026-12-24, as this was missing.
#[unsafe(naked)]
unsafe extern "sysv64" fn setcontext() {
    core::arch::naked_asm!(
        "lea rax, [rdi + 0x40]",
        "mov rbx, [rax + 0x40]",
        "mov rbp, [rax + 0x48]",
        "mov r12, [rax + 0x60]",
        "mov r13, [rax + 0x68]",
        "mov r14, [rax + 0x70]",
        "mov r15, [rax + 0x78]",
        "mov rdi, [rax + 0x08]",
        "mov rsi, [rax + 0x10]",
        "mov rdx, [rax + 0x18]",
        "mov rcx, [rax + 0xA0]",
        "mov rsp, [rax + 0xB8]",
        "mov rax, [rax + 0x38]",
        "jmp rcx",
    )
}

/// On the game's first thread, before any code of its own: its functions for memory (`clib::heap`).
pub fn begin() {
    let param = crate::loader::main_module().and_then(|m| m.proc_param).unwrap_or(0);
    // SAFETY: the program's own start-up parameters, as its header names them: 0x40 bytes at least, the C library's part at 0x38.
    let own = unsafe {
        let part = if param != 0 && *(param as *const u64) >= 0x40 { *((param + 0x38) as *const u64) } else { 0 };
        clib::heap::begin(part as *const u8)
    };
    crate::info!("C library: the port's own; memory by {} functions", if own { "the game's own" } else { "the system's" });
}
