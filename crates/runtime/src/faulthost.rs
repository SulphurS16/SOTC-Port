//! The fault host: a child process attached as this process's debugger that
//! moves title-code faults off the title's red zone.
//!
//! The title's System V leaf functions keep values in the 128 bytes below the
//! stack pointer. A fault handled inside the process overwrites part of them
//! on some machines (the exception frame Windows builds on the faulting
//! thread's stack: the user's Ryzen 9 5900X, slots -56..-128; the laptop's
//! i7-10750H left them alone), so `exception::red_zone_check` turned block
//! arming (`cpu_watch`) and the lazy write-back (`lazy_wb`) off there -- their
//! faults land in title code -- at a price of 14-27% of the frame walking
//! (LOG 2026-11-14 evening). A debugger hears of a fault before Windows
//! builds that frame (another port's finding, its `hosted.rs`), so:
//!
//! - this process starts `sotc --fault-host <pid> <mapping>` (hidden, the
//!   same executable), which attaches with `DebugActiveProcess`;
//! - for a first-chance access violation whose instruction lies in title code
//!   (the code ranges published here, `add_code`), the host writes a record
//!   (the faulting RIP and RSP, the address and access) below the red zone,
//!   points the thread's RSP at it and its RIP at `sotc_fault_trampoline`,
//!   and lets it go on;
//! - the trampoline saves the flags, the integer registers and the whole
//!   extended state (XSAVE), runs this process's own fault logic
//!   (`exception::handle_guest_av`: cold blocks, lazy write-backs, the
//!   write-back probe), restores everything and resumes the faulting
//!   instruction with the original RSP -- through a slot just below the red
//!   zone, so nothing at or above RSP - 128 is ever written;
//! - a fault that logic does not claim is retried once more and passed on to
//!   the process's own handlers (the crash report).
//!
//! Everything else -- our own threads' faults, breakpoints, other exceptions --
//! goes to the process's handlers as before. Each redirected fault costs a
//! debug event (the process stopped while the host answers: tens of
//! microseconds); the lazy write-back takes ~10 such faults a second.
//! `SOTC_FAULT_HOST=0` never starts the host; `1` starts it where the red
//! zone is safe too (to test the path).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const MAGIC: u64 = 0x534f_5443_4648_3031; // "SOTCFH01"
/// Code ranges the host redirects faults from (the title's modules).
const MAX_CODE: usize = 32;
/// (thread, RIP) pairs a fault of which is passed on once (not claimed).
const PASS: usize = 64;

/// The record the host writes below the faulting thread's red zone (the
/// trampoline's argument).
#[repr(C)]
pub struct Redirect {
    pub rip: u64,
    pub rsp: u64,
    pub addr: u64,
    /// The access: 0 read, 1 write, 8 execute.
    pub kind: u64,
}

/// Bytes below the faulting RSP: the red zone (128), the return slot at
/// RSP - 136, the record above 16-byte alignment.
const BELOW: u64 = 192;
/// The return slot (the faulting RIP) below the red zone.
const RETURN_SLOT: u64 = 136;

/// The mapping shared with the host.
#[repr(C)]
struct Shared {
    magic: u64,
    /// The trampoline's address in this process.
    trampoline: u64,
    /// Set by the host once attached (its first breakpoint continued).
    attached: AtomicU32,
    /// Set here to ask the host to detach and exit.
    quit: AtomicU32,
    host_pid: AtomicU32,
    n_code: AtomicU32,
    /// [lo, hi) code ranges; a range is written before `n_code` counts it.
    code: [[AtomicU64; 2]; MAX_CODE],
    /// (thread id, RIP) of faults passed on next time.
    pass: [[AtomicU64; 2]; PASS],
    /// The host's counts: faults redirected, redirects that failed, faults
    /// passed on after a retry, debug events by code (1-9), the host's time
    /// on redirects (ns).
    redirected: AtomicU64,
    failed: AtomicU64,
    passed: AtomicU64,
    events: [AtomicU64; 10],
    redirect_ns: AtomicU64,
    /// Exception events' turnaround in the host, from WaitForDebugEvent's
    /// return to ContinueDebugEvent (the game's threads are all held through
    /// it): total and longest (ns), events over 1 ms.
    turn_ns: AtomicU64,
    turn_max_ns: AtomicU64,
    turn_slow: AtomicU64,
    /// Of those over 1 ms: redirected title faults (the host's kernel calls
    /// on the thread), and their longest (ns); the rest did nothing in the
    /// host but continue (the loop itself kept from a processor).
    turn_slow_redirect: AtomicU64,
    turn_slow_redirect_max_ns: AtomicU64,
    /// A redirect's three calls on the game's thread, each one's longest (ns):
    /// GetThreadContext, WriteProcessMemory (the record onto its stack),
    /// SetThreadContext.
    step_max_ns: [AtomicU64; 3],
    /// Exceptions passed on to the game's own handlers (not title-code faults
    /// redirected): [RIP's 4 KiB page | 1 if first chance, code, count] of
    /// the first `OTHERS` kinds seen, then one more slot counting the rest
    /// (written by the host's one thread only).
    others: [[AtomicU64; 3]; OTHERS + 1],
}

/// Distinct kinds of passed-on exceptions counted (`Shared::others`).
const OTHERS: usize = 15;

static SHARED: AtomicU64 = AtomicU64::new(0);
/// The trampoline's extended-state area (CPUID leaf 0xD: the XSAVE size for
/// the features enabled), plus alignment slack; set before the host starts.
static XSAVE_RESERVE: AtomicU64 = AtomicU64::new(4096 + 64);
/// Faults the trampoline ran the fault logic for, and those it claimed.
static TRAMPOLINE_RUNS: AtomicU64 = AtomicU64::new(0);
static TRAMPOLINE_CLAIMED: AtomicU64 = AtomicU64::new(0);

fn shared() -> Option<&'static Shared> {
    let p = SHARED.load(Ordering::Acquire);
    (p != 0).then(|| unsafe { &*(p as *const Shared) })
}

/// Whether the host is attached (faults in title code are redirected).
pub fn active() -> bool {
    shared().is_some_and(|s| s.attached.load(Ordering::Acquire) != 0)
}

/// Publishes a code range faults are redirected from (a title module, or a
/// probe of ours while it runs).
pub fn add_code(lo: u64, hi: u64) {
    let Some(s) = shared() else { return };
    let n = s.n_code.load(Ordering::Acquire) as usize;
    if n >= MAX_CODE {
        crate::warn!("fault host: code range {lo:#x}-{hi:#x} not published (table full)");
        return;
    }
    s.code[n][0].store(lo, Ordering::Release);
    s.code[n][1].store(hi, Ordering::Release);
    s.n_code.store(n as u32 + 1, Ordering::Release);
}

/// Takes the last published code range back (`add_code` for a probe).
pub fn pop_code() {
    if let Some(s) = shared() {
        let n = s.n_code.load(Ordering::Acquire);
        if n > 0 {
            s.n_code.store(n - 1, Ordering::Release);
        }
    }
}

// The trampoline. Entry: RSP = the record (16-byte aligned), every other
// register as at the fault. Saves the flags and the integer registers (16
// qwords), then the extended state on a 64-byte aligned area below them,
// calls `fault_redirected(record)` (Win64), restores all of it, writes the
// faulting RIP to the return slot below the red zone and jumps there with
// the original RSP. (`cld`: the Win64 ABI wants the direction flag clear;
// MXCSR and the x87 control word to their defaults for our code -- XRSTOR
// puts the title's back.)
core::arch::global_asm!(
    ".globl sotc_fault_trampoline",
    "sotc_fault_trampoline:",
    "pushfq",
    "cld",
    "push rax",
    "push rcx",
    "push rdx",
    "push rbx",
    "push rbp",
    "push rsi",
    "push rdi",
    "push r8",
    "push r9",
    "push r10",
    "push r11",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "mov rbp, rsp",
    "lea rbx, [rsp + 128]",
    "sub rsp, qword ptr [rip + {reserve}]",
    "and rsp, -64",
    "xor eax, eax",
    "mov qword ptr [rsp + 512], rax",
    "mov qword ptr [rsp + 520], rax",
    "mov qword ptr [rsp + 528], rax",
    "mov qword ptr [rsp + 536], rax",
    "mov qword ptr [rsp + 544], rax",
    "mov qword ptr [rsp + 552], rax",
    "mov qword ptr [rsp + 560], rax",
    "mov qword ptr [rsp + 568], rax",
    "mov eax, -1",
    "mov edx, -1",
    "xsave64 [rsp]",
    "sub rsp, 64",
    "mov dword ptr [rsp + 48], 0x1f80",
    "ldmxcsr dword ptr [rsp + 48]",
    "mov word ptr [rsp + 56], 0x027f",
    "fldcw word ptr [rsp + 56]",
    "mov rcx, rbx",
    "call {handler}",
    "add rsp, 64",
    "mov eax, -1",
    "mov edx, -1",
    "xrstor64 [rsp]",
    "mov rax, qword ptr [rbx]",
    "mov rcx, qword ptr [rbx + 8]",
    "mov qword ptr [rcx - 136], rax",
    "mov rsp, rbp",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop r11",
    "pop r10",
    "pop r9",
    "pop r8",
    "pop rdi",
    "pop rsi",
    "pop rbp",
    "pop rbx",
    "pop rdx",
    "pop rcx",
    "pop rax",
    "popfq",
    "mov rsp, qword ptr [rsp + 8]",
    "jmp qword ptr [rsp - 136]",
    handler = sym fault_redirected,
    reserve = sym XSAVE_RESERVE,
);

unsafe extern "C" {
    fn sotc_fault_trampoline();
}

/// The trampoline's call: this process's fault logic for a title-code fault
/// the host redirected; a fault it does not claim is marked to be passed on
/// when the instruction faults again.
extern "win64" fn fault_redirected(rec: *mut Redirect) {
    let r = unsafe { &*rec };
    TRAMPOLINE_RUNS.fetch_add(1, Ordering::Relaxed);
    if crate::exception::handle_guest_av(r.kind, r.addr, r.rip) {
        TRAMPOLINE_CLAIMED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if let Some(s) = shared() {
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as u64;
        let slot = &s.pass[(tid as usize) % PASS];
        slot[1].store(r.rip, Ordering::Release);
        slot[0].store(tid, Ordering::Release);
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// The XSAVE size for the features the OS enabled (CPUID 0xD.0 EBX).
fn xsave_size() -> u64 {
    let r = unsafe { core::arch::x86_64::__cpuid_count(0xD, 0) };
    (r.ebx as u64).max(576).next_multiple_of(64)
}

/// Starts the host and waits up to `wait_ms` for it to attach. Whether it did.
pub fn start(wait_ms: u64) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_ALL_ACCESS, MapViewOfFile, PAGE_READWRITE};
    use windows_sys::Win32::System::Threading::{CREATE_NO_WINDOW, CreateProcessW, PROCESS_INFORMATION, STARTUPINFOW};
    if std::env::var("SOTC_FAULT_HOST").is_ok_and(|v| v == "0") {
        crate::info!("fault host: not started (SOTC_FAULT_HOST=0)");
        return false;
    }
    if !std::arch::is_x86_feature_detected!("xsave") {
        crate::warn!("fault host: this CPU lacks XSAVE: not started");
        return false;
    }
    XSAVE_RESERVE.store(xsave_size() + 64, Ordering::Release);
    let pid = std::process::id();
    let name = format!("Local\\sotc-fault-host-{pid}");
    let size = std::mem::size_of::<Shared>();
    let s = unsafe {
        let h = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, size as u32, wide(&name).as_ptr());
        if h.is_null() {
            crate::warn!("fault host: CreateFileMapping failed ({})", std::io::Error::last_os_error());
            return false;
        }
        let v = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, size);
        if v.Value.is_null() {
            crate::warn!("fault host: MapViewOfFile failed ({})", std::io::Error::last_os_error());
            return false;
        }
        // (The mapping stays for the process's life.)
        let s = v.Value as *mut Shared;
        (*s).magic = MAGIC;
        (*s).trampoline = sotc_fault_trampoline as usize as u64;
        s
    };
    SHARED.store(s as u64, Ordering::Release);
    let Ok(exe) = std::env::current_exe() else { return false };
    let cmdline = format!("\"{}\" --fault-host {pid} {name}", exe.display());
    let mut cmd = wide(&cmdline);
    let mut si: STARTUPINFOW = unsafe { std::mem::zeroed() };
    si.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
    let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
    let t0 = std::time::Instant::now();
    if unsafe { CreateProcessW(std::ptr::null(), cmd.as_mut_ptr(), std::ptr::null(), std::ptr::null(), 0, CREATE_NO_WINDOW, std::ptr::null(), std::ptr::null(), &si, &mut pi) } == 0 {
        crate::warn!("fault host: CreateProcess failed ({})", std::io::Error::last_os_error());
        return false;
    }
    unsafe {
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
    let sh = unsafe { &*s };
    while sh.attached.load(Ordering::Acquire) == 0 {
        if t0.elapsed().as_millis() as u64 >= wait_ms {
            crate::warn!("fault host: pid {} did not attach within {wait_ms} ms", pi.dwProcessId);
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    crate::info!(
        "fault host: pid {} attached in {:.0} ms (XSAVE area {} bytes): faults in title code are answered off its red zone",
        pi.dwProcessId,
        t0.elapsed().as_secs_f64() * 1e3,
        xsave_size()
    );
    if std::env::var("SOTC_PERF").is_ok_and(|v| v != "0") {
        let _ = std::thread::Builder::new().name("freeze-watch".into()).spawn(freeze_watch);
    }
    true
}

/// SOTC_PERF with the host: a time-critical thread wakes every millisecond
/// (the process's timer period is 1 ms) and counts how late it woke. A debug
/// event holds every thread of the game until the host continues it -- a late
/// wake is such a hold, or the machine keeping even a time-critical thread
/// off its processors. Late (over 4 ms): wakes, their lateness in all and the
/// longest (us), since the last report.
static FREEZE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn freeze_watch() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL};
    crate::log::set_thread_name("freeze-watch");
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) };
    loop {
        let t0 = std::time::Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(1));
        let us = t0.elapsed().as_micros() as u64;
        if us > 4000 {
            let late = us - 1000;
            FREEZE[0].fetch_add(1, Ordering::Relaxed);
            FREEZE[1].fetch_add(late, Ordering::Relaxed);
            FREEZE[2].fetch_max(late, Ordering::Relaxed);
        }
    }
}

/// Asks the host to detach and exit (at a clean exit; it also leaves when this
/// process ends).
pub fn stop() {
    if let Some(s) = shared() {
        s.quit.store(1, Ordering::Release);
    }
}

/// A report line (with the renderer's reports).
pub fn report() {
    let Some(s) = shared() else { return };
    if s.attached.load(Ordering::Acquire) == 0 {
        return;
    }
    let r = s.redirected.load(Ordering::Relaxed);
    let ev: Vec<String> = (1..10).filter_map(|k| {
        let n = s.events[k].load(Ordering::Relaxed);
        (n > 0).then(|| format!("{}:{n}", ["", "exception", "thread", "process", "thread exit", "process exit", "dll", "dll unload", "debug string", "rip"][k]))
    }).collect();
    let exc = s.events[1].load(Ordering::Relaxed);
    crate::info!(
        "fault host: {r} faults redirected ({:.1} us each in the host), {} redirects failed, {} passed on; trampoline ran {} ({} claimed); exception events' turnaround {:.1} us on average, longest {:.2} ms, {} over 1 ms ({} of them redirects, the longest {:.2} ms; a redirect's longest GetThreadContext {:.2}, WriteProcessMemory {:.2}, SetThreadContext {:.2} ms); debug events {}",
        s.redirect_ns.load(Ordering::Relaxed) as f64 / 1e3 / r.max(1) as f64,
        s.failed.load(Ordering::Relaxed),
        s.passed.load(Ordering::Relaxed),
        TRAMPOLINE_RUNS.load(Ordering::Relaxed),
        TRAMPOLINE_CLAIMED.load(Ordering::Relaxed),
        s.turn_ns.load(Ordering::Relaxed) as f64 / 1e3 / exc.max(1) as f64,
        s.turn_max_ns.load(Ordering::Relaxed) as f64 / 1e6,
        s.turn_slow.load(Ordering::Relaxed),
        s.turn_slow_redirect.load(Ordering::Relaxed),
        s.turn_slow_redirect_max_ns.load(Ordering::Relaxed) as f64 / 1e6,
        s.step_max_ns[0].load(Ordering::Relaxed) as f64 / 1e6,
        s.step_max_ns[1].load(Ordering::Relaxed) as f64 / 1e6,
        s.step_max_ns[2].load(Ordering::Relaxed) as f64 / 1e6,
        ev.join(", ")
    );
    let fz: [u64; 3] = std::array::from_fn(|i| FREEZE[i].swap(0, Ordering::Relaxed));
    if fz[0] > 0 {
        crate::info!("fault host: freeze watch woke late {} times since the last report ({:.1} ms in all, the longest {:.1} ms)", fz[0], fz[1] as f64 / 1e3, fz[2] as f64 / 1e3);
    }
    // (The exceptions passed on: each held the game's threads for a round trip.)
    let mut kinds: Vec<(usize, u64, u64, u64)> = (0..=OTHERS)
        .map(|i| (i, s.others[i][0].load(Ordering::Relaxed), s.others[i][1].load(Ordering::Relaxed), s.others[i][2].load(Ordering::Acquire)))
        .filter(|&(_, _, _, n)| n > 0)
        .collect();
    kinds.sort_by(|a, b| b.3.cmp(&a.3));
    if !kinds.is_empty() {
        let shown: Vec<String> = kinds
            .iter()
            .map(|&(i, page, code, n)| if i == OTHERS { format!("others {n}") } else { format!("{code:#010x}{} at {}: {n}", if page & 1 != 0 { "" } else { " (second chance)" }, crate::sampler::module_offset(page & !0xFFF)) })
            .collect();
        crate::info!("fault host: exceptions passed on to the game's handlers by code and code page (module+offset of the page): {}", shown.join(", "));
    }
}

/// The host process (`sotc --fault-host <pid> <mapping>`): never returns when
/// asked to host; `None` for other command lines.
pub fn host_entry() -> Option<i32> {
    let mut a = std::env::args().skip(1);
    if a.next().as_deref() != Some("--fault-host") {
        return None;
    }
    let pid: u32 = a.next()?.parse().ok()?;
    let name = a.next()?;
    Some(run_host(pid, &name))
}

#[repr(C, align(16))]
struct Ctx(windows_sys::Win32::System::Diagnostics::Debug::CONTEXT);

fn run_host(pid: u32, name: &str) -> i32 {
    use windows_sys::Win32::Foundation::{DBG_CONTINUE, DBG_EXCEPTION_NOT_HANDLED, HANDLE};
    use windows_sys::Win32::System::Diagnostics::Debug::*;
    use windows_sys::Win32::System::Memory::{FILE_MAP_ALL_ACCESS, MapViewOfFile, OpenFileMappingW};
    // (CONTEXT_CONTROL for x64: RIP, RSP, EFLAGS, CS, SS.)
    const CONTEXT_CONTROL: u32 = 0x0010_0001;
    let size = std::mem::size_of::<Shared>();
    let s: &Shared = unsafe {
        let h = OpenFileMappingW(FILE_MAP_ALL_ACCESS, 0, wide(name).as_ptr());
        if h.is_null() {
            return 2;
        }
        let v = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, size);
        if v.Value.is_null() {
            return 2;
        }
        &*(v.Value as *const Shared)
    };
    if s.magic != MAGIC {
        return 2;
    }
    if unsafe { DebugActiveProcess(pid) } == 0 {
        return 3;
    }
    // (This process ending leaves the game running, unhosted.)
    unsafe { DebugSetProcessKillOnExit(0) };
    // (Every debug event -- each fault of any of the game's threads -- holds
    // all of the game's threads until this loop continues it: the loop runs
    // time-critical, so a desktop whose cores other programs keep busy does
    // not leave the game frozen while it waits for a processor. It sleeps
    // in WaitForDebugEvent between events, ~50 us of work each.)
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL};
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) };
    }
    s.host_pid.store(std::process::id(), Ordering::Release);
    let mut process: HANDLE = std::ptr::null_mut();
    let mut threads: std::collections::HashMap<u32, HANDLE> = std::collections::HashMap::new();
    let mut first_bp = true;
    let in_code = |rip: u64| {
        let n = (s.n_code.load(Ordering::Acquire) as usize).min(MAX_CODE);
        (0..n).any(|i| (s.code[i][0].load(Ordering::Acquire)..s.code[i][1].load(Ordering::Acquire)).contains(&rip))
    };
    loop {
        let mut ev: DEBUG_EVENT = unsafe { std::mem::zeroed() };
        if unsafe { WaitForDebugEvent(&mut ev, 200) } == 0 {
            if s.quit.load(Ordering::Acquire) != 0 {
                unsafe { DebugActiveProcessStop(pid) };
                return 0;
            }
            continue;
        }
        let code = ev.dwDebugEventCode;
        s.events[(code as usize).min(9)].fetch_add(1, Ordering::Relaxed);
        let woke = std::time::Instant::now();
        let mut redirected_now = false;
        let mut status = DBG_CONTINUE;
        match code {
            CREATE_PROCESS_DEBUG_EVENT => unsafe {
                let i = ev.u.CreateProcessInfo;
                process = i.hProcess;
                threads.insert(ev.dwThreadId, i.hThread);
                if !i.hFile.is_null() {
                    windows_sys::Win32::Foundation::CloseHandle(i.hFile);
                }
            },
            CREATE_THREAD_DEBUG_EVENT => unsafe {
                threads.insert(ev.dwThreadId, ev.u.CreateThread.hThread);
            },
            EXIT_THREAD_DEBUG_EVENT => {
                threads.remove(&ev.dwThreadId);
            }
            LOAD_DLL_DEBUG_EVENT => unsafe {
                let f = ev.u.LoadDll.hFile;
                if !f.is_null() {
                    windows_sys::Win32::Foundation::CloseHandle(f);
                }
            },
            EXIT_PROCESS_DEBUG_EVENT => {
                unsafe { ContinueDebugEvent(ev.dwProcessId, ev.dwThreadId, DBG_CONTINUE) };
                return 0;
            }
            EXCEPTION_DEBUG_EVENT => unsafe {
                let e = ev.u.Exception;
                let rec = e.ExceptionRecord;
                let exc = rec.ExceptionCode as u32;
                let rip = rec.ExceptionAddress as u64;
                if exc == 0x8000_0003 && first_bp {
                    // The attach's own breakpoint.
                    first_bp = false;
                    s.attached.store(1, Ordering::Release);
                } else if exc == 0xC000_0005 && e.dwFirstChance != 0 && rec.NumberParameters >= 2 && in_code(rip) {
                    let tid = ev.dwThreadId as u64;
                    let slot = &s.pass[(tid as usize) % PASS];
                    if slot[0].load(Ordering::Acquire) == tid && slot[1].load(Ordering::Acquire) == rip {
                        // Its fault logic did not claim it: the process's own
                        // handlers take it (a crash report).
                        slot[0].store(0, Ordering::Release);
                        s.passed.fetch_add(1, Ordering::Relaxed);
                        status = DBG_EXCEPTION_NOT_HANDLED;
                    } else {
                        let t = std::time::Instant::now();
                        let ok = match threads.get(&ev.dwThreadId) {
                            Some(&h) => {
                                let mut c: Ctx = std::mem::zeroed();
                                c.0.ContextFlags = CONTEXT_CONTROL;
                                let step = |i: usize, t: std::time::Instant| {
                                    s.step_max_ns[i].fetch_max(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                };
                                let t0 = std::time::Instant::now();
                                let got = GetThreadContext(h, &mut c.0) != 0;
                                step(0, t0);
                                if got && c.0.Rip == rip {
                                    let at = (c.0.Rsp - BELOW) & !0xF;
                                    let r = Redirect { rip, rsp: c.0.Rsp, addr: rec.ExceptionInformation[1] as u64, kind: rec.ExceptionInformation[0] as u64 };
                                    let mut written = 0usize;
                                    let t1 = std::time::Instant::now();
                                    let wrote = WriteProcessMemory(process, at as _, &r as *const Redirect as _, std::mem::size_of::<Redirect>(), &mut written) != 0;
                                    step(1, t1);
                                    if wrote {
                                        c.0.Rip = s.trampoline;
                                        c.0.Rsp = at;
                                        let t2 = std::time::Instant::now();
                                        let set = SetThreadContext(h, &c.0) != 0;
                                        step(2, t2);
                                        set
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            }
                            None => false,
                        };
                        if ok {
                            redirected_now = true;
                            s.redirected.fetch_add(1, Ordering::Relaxed);
                            s.redirect_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        } else {
                            s.failed.fetch_add(1, Ordering::Relaxed);
                            status = DBG_EXCEPTION_NOT_HANDLED;
                        }
                    }
                } else {
                    status = DBG_EXCEPTION_NOT_HANDLED;
                    // (What it was: the RIP's page with first chance, and the code.)
                    let page = (rip & !0xFFF) | (e.dwFirstChance as u64 & 1);
                    let slot = (0..OTHERS)
                        .find(|&i| s.others[i][2].load(Ordering::Relaxed) != 0 && s.others[i][0].load(Ordering::Relaxed) == page && s.others[i][1].load(Ordering::Relaxed) == exc as u64)
                        .or_else(|| {
                            let i = (0..OTHERS).find(|&i| s.others[i][2].load(Ordering::Relaxed) == 0)?;
                            s.others[i][0].store(page, Ordering::Relaxed);
                            s.others[i][1].store(exc as u64, Ordering::Relaxed);
                            Some(i)
                        });
                    s.others[slot.unwrap_or(OTHERS)][2].fetch_add(1, Ordering::Release);
                }
            },
            _ => {}
        }
        if code == EXCEPTION_DEBUG_EVENT {
            let ns = woke.elapsed().as_nanos() as u64;
            s.turn_ns.fetch_add(ns, Ordering::Relaxed);
            s.turn_max_ns.fetch_max(ns, Ordering::Relaxed);
            if ns >= 1_000_000 {
                s.turn_slow.fetch_add(1, Ordering::Relaxed);
                if redirected_now {
                    s.turn_slow_redirect.fetch_add(1, Ordering::Relaxed);
                    s.turn_slow_redirect_max_ns.fetch_max(ns, Ordering::Relaxed);
                }
            }
        }
        unsafe { ContinueDebugEvent(ev.dwProcessId, ev.dwThreadId, status) };
    }
}

const _: () = assert!(RETURN_SLOT < BELOW - 16 && RETURN_SLOT > 128);
