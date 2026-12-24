//! Guest threads: each guest thread is a host thread running guest code natively
//! on its own stack, with its TLS slot pointing at the guest thread pointer.

use parking_lot::{Condvar, Mutex};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};

std::arch::global_asm!(
    // u64 sotc_guest_thread_call(entry, a0, a1, *mut saved_rsp)  [sysv64]
    ".globl sotc_guest_thread_call",
    "sotc_guest_thread_call:",
    "push rbp",
    "mov rbp, rsp",
    "push rbx",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "sub rsp, 8",
    "mov [rcx], rsp",
    "mov rax, rdi",
    "mov rdi, rsi",
    "mov rsi, rdx",
    "call rax",
    "sotc_guest_thread_resume:",
    "add rsp, 8",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbx",
    "pop rbp",
    "ret",
    // ! sotc_guest_thread_exit(saved_rsp, value)  [sysv64]
    ".globl sotc_guest_thread_exit",
    "sotc_guest_thread_exit:",
    "mov rsp, rdi",
    "mov rax, rsi",
    "jmp sotc_guest_thread_resume",
);

unsafe extern "sysv64" {
    fn sotc_guest_thread_call(entry: u64, a0: u64, a1: u64, saved_rsp: *mut u64) -> u64;
    fn sotc_guest_thread_exit(saved_rsp: u64, value: u64) -> !;
}

pub const THREAD_MAGIC: u64 = 0x4242_5448_5245_4144; // "BBTHREAD"
pub const PTHREAD_KEYS_MAX: usize = 256;

pub struct GuestThread {
    pub magic: u64,
    pub id: u64,
    pub name: Mutex<String>,
    pub tp: AtomicU64,
    pub entry: u64,
    pub arg: u64,
    pub stack_size: u64,
    pub detached: AtomicBool,
    pub exited: Mutex<Option<u64>>,
    pub exit_cv: Condvar,
    pub saved_rsp: AtomicU64,
    pub errno: AtomicI32,
    pub priority: AtomicI32,
    pub affinity: AtomicU64,
    pub specific: Mutex<Vec<u64>>,
    pub host_tid: AtomicU64,
    /// HLE function the thread is in (address of a `&'static str`, 0 = guest code) and
    /// since when (time stamp counter): what a stuck thread is waiting in (`threads` command).
    pub hle_call: AtomicU64,
    pub hle_since: AtomicU64,
}

/// Records entry into HLE function `name`; returns the previous record for `hle_exit`.
/// (The time stamp counter, not the log clock: the title's threads make tens
/// of thousands of HLE calls a frame, and converting the performance counter
/// to milliseconds was ~5% of the render thread's busy time.)
#[inline]
pub fn hle_enter(name: &'static &'static str) -> (u64, u64) {
    match current() {
        Some(t) => {
            let since = unsafe { core::arch::x86_64::_rdtsc() };
            (t.hle_call.swap(name as *const &str as u64, Ordering::Relaxed), t.hle_since.swap(since, Ordering::Relaxed))
        }
        None => (0, 0),
    }
}

#[inline]
pub fn hle_exit(prev: (u64, u64)) {
    if let Some(t) = current() {
        t.hle_call.store(prev.0, Ordering::Relaxed);
        t.hle_since.store(prev.1, Ordering::Relaxed);
    }
}

/// A guest thread's name by its id (diagnosing hangs).
pub fn guest_name(id: u64) -> Option<String> {
    THREADS.lock().iter().find(|t| t.id as u64 == id).map(|t| t.name().to_string())
}

/// Logs every guest thread with the HLE call it is in (diagnosing hangs).
pub fn dump_threads(why: &str) {
    let now = unsafe { core::arch::x86_64::_rdtsc() };
    let per_ms = (crate::hle::kernel::time::tsc_hz_or(1_000_000_000) / 1000).max(1);
    let mut s = format!("guest threads ({why}):");
    for t in THREADS.lock().iter() {
        let exited = t.exited.try_lock().map(|g| g.is_some()).unwrap_or(false);
        let call = t.hle_call.load(Ordering::Relaxed);
        let what = if exited {
            "exited".to_string()
        } else if call == 0 {
            "in guest code".to_string()
        } else {
            let name = unsafe { *(call as *const &'static str) };
            format!("in {name} for {} ms", now.saturating_sub(t.hle_since.load(Ordering::Relaxed)) / per_ms)
        };
        s.push_str(&format!("\n  {:>3} {:<32} {what}", t.id, t.name()));
    }
    crate::info!("{s}");
    crate::hle::kernel::equeue::dump();
    crate::hle::kernel::sync::dump_event_flags();
}

/// Named host threads (`log::set_thread_name`) and their thread ids: the
/// kernel's view of them in stall reports (`kernel_view`).
static HOST_TIDS: Mutex<Vec<(String, u32)>> = Mutex::new(Vec::new());

/// Every thread of this process, named or not.
pub fn process_thread_ids() -> Vec<u32> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, THREADENTRY32, TH32CS_SNAPTHREAD, Thread32First, Thread32Next};
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    let mut out = Vec::new();
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == INVALID_HANDLE_VALUE {
            return out;
        }
        let pid = GetCurrentProcessId();
        let mut e: THREADENTRY32 = std::mem::zeroed();
        e.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        let mut ok = Thread32First(snap, &mut e) != 0;
        while ok {
            if e.th32OwnerProcessID == pid {
                out.push(e.th32ThreadID);
            }
            ok = Thread32Next(snap, &mut e) != 0;
        }
        CloseHandle(snap);
    }
    out
}

/// The named host threads: name and thread id.
pub fn host_threads() -> Vec<(String, u32)> {
    HOST_TIDS.lock().clone()
}

pub fn note_host_thread(name: &str) {
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let mut v = HOST_TIDS.lock();
    if !v.iter().any(|(_, t)| *t == tid) {
        v.push((name.to_string(), tid));
    }
}

/// The kernel's view of this process (SystemProcessInformation): per named host thread its state, wait
/// reason (`KWAIT_REASON`) and kernel + user time (100 ns units). None when
/// the query fails.
pub struct KernelView {
    pub threads: Vec<(String, u32, u32, u64)>,
}

/// NtQuerySystemInformation of `class` into `buf`, grown until it fits: the
/// bytes returned.
fn system_query(class: u32, buf: &mut Vec<u64>) -> Option<usize> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    type Query = unsafe extern "system" fn(u32, *mut std::ffi::c_void, u32, *mut u32) -> i32;
    static QUERY: std::sync::OnceLock<Option<Query>> = std::sync::OnceLock::new();
    let query = (*QUERY.get_or_init(|| unsafe {
        let name: Vec<u16> = "ntdll.dll\0".encode_utf16().collect();
        let m = GetModuleHandleW(name.as_ptr());
        GetProcAddress(m, b"NtQuerySystemInformation\0".as_ptr()).map(|p| std::mem::transmute::<_, Query>(p))
    }))?;
    // (Some classes take only their exact size: processor information
    // answers a larger buffer with a mismatch and the size it wants.)
    let mut len = buf.len() * 8;
    let mut exact = false;
    loop {
        let mut need = 0u32;
        let st = unsafe { query(class, buf.as_mut_ptr().cast(), len as u32, &mut need) };
        if st == 0xC000_0004u32 as i32 {
            if !exact && need != 0 && (need as usize) < len {
                exact = true;
                len = need as usize;
                continue;
            }
            if buf.len() < 1 << 24 {
                buf.resize((need as usize / 8 + 8192).max(buf.len() * 2), 0);
                len = buf.len() * 8;
                continue;
            }
        }
        return (st >= 0).then_some(need as usize);
    }
}

pub fn kernel_view() -> Option<KernelView> {
    // (Every process's entry.)
    let mut buf: Vec<u64> = vec![0; 1 << 17];
    system_query(5, &mut buf)?;
    // x64 SYSTEM_PROCESS_INFORMATION: next entry +0, threads +4, hard faults
    // +0x10, process id +0x50, page faults +0x80, threads from +0x100;
    // SYSTEM_THREAD_INFORMATION (0x50 bytes): kernel time +0, user time +8,
    // thread id +0x30, state +0x44, wait reason +0x48.
    let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessId() } as u64;
    let base = buf.as_ptr() as *const u8;
    let rd32 = |o: usize| unsafe { std::ptr::read_unaligned(base.add(o) as *const u32) };
    let rd64 = |o: usize| unsafe { std::ptr::read_unaligned(base.add(o) as *const u64) };
    let names = HOST_TIDS.lock().clone();
    let mut off = 0usize;
    loop {
        if rd64(off + 0x50) == me {
            let n = rd32(off + 4) as usize;
            let mut threads = Vec::new();
            for i in 0..n {
                let t = off + 0x100 + i * 0x50;
                let tid = rd64(t + 0x30) as u32;
                if let Some((name, _)) = names.iter().find(|(_, id)| *id == tid) {
                    threads.push((name.clone(), rd32(t + 0x44), rd32(t + 0x48), rd64(t) + rd64(t + 8)));
                }
            }
            return Some(KernelView { threads });
        }
        let next = rd32(off) as usize;
        if next == 0 {
            return None;
        }
        off += next;
    }
}

/// A thread state and wait reason as the kernel names them (`KTHREAD_STATE`,
/// `KWAIT_REASON`).
pub fn kernel_state_name(state: u32, reason: u32) -> String {
    const STATES: [&str; 10] = ["Initialized", "Ready", "Running", "Standby", "Terminated", "Waiting", "Transition", "DeferredReady", "GateWait", "WaitingForInSwap"];
    const REASONS: [&str; 43] = [
        "Executive", "FreePage", "PageIn", "PoolAllocation", "DelayExecution", "Suspended", "UserRequest", "WrExecutive", "WrFreePage", "WrPageIn", "WrPoolAllocation", "WrDelayExecution", "WrSuspended", "WrUserRequest", "WrSpare0", "WrQueue", "WrLpcReceive", "WrLpcReply", "WrVirtualMemory", "WrPageOut", "WrRendezvous", "WrKeyedEvent", "WrTerminated", "WrProcessInSwap", "WrCpuRateControl", "WrCalloutStack", "WrKernel", "WrResource", "WrPushLock", "WrMutex", "WrQuantumEnd", "WrDispatchInt", "WrPreempted", "WrYieldExecution", "WrFastMutex", "WrGuardedMutex", "WrRundown", "WrAlertByThreadId", "WrDeferredPreempt", "WrPhysicalFault", "WrIoRing", "WrMdlCache", "WrRcu",
    ];
    let s = STATES.get(state as usize).copied().unwrap_or("?");
    if state == 5 { format!("{s}/{}", REASONS.get(reason as usize).copied().unwrap_or("?")) } else { s.to_string() }
}

/// Every thread's CPU time (user + kernel) since the previous call, or since
/// it started, in ms per second of wall time, busiest first and summed by
/// name (`cpu` control command): who shares the cores and the power budget
/// with the renderer.
pub fn cpu_report() {
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, THREADENTRY32, TH32CS_SNAPTHREAD, Thread32First, Thread32Next};
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetThreadDescription, GetThreadTimes, OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
    static LAST: Mutex<Option<(std::time::Instant, std::collections::HashMap<u32, (u64, u64)>)>> = Mutex::new(None);
    let ft = |f: &FILETIME| ((f.dwHighDateTime as u64) << 32) | f.dwLowDateTime as u64;
    let mut now: std::collections::HashMap<u32, (String, u64, u64)> = std::collections::HashMap::new();
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == INVALID_HANDLE_VALUE {
            return;
        }
        let pid = GetCurrentProcessId();
        let mut e: THREADENTRY32 = std::mem::zeroed();
        e.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        let mut ok = Thread32First(snap, &mut e) != 0;
        while ok {
            if e.th32OwnerProcessID == pid {
                let h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, e.th32ThreadID);
                if !h.is_null() {
                    let (mut c, mut x, mut k, mut u) = (std::mem::zeroed(), std::mem::zeroed(), std::mem::zeroed(), std::mem::zeroed());
                    if GetThreadTimes(h, &mut c, &mut x, &mut k, &mut u) != 0 {
                        let mut name = String::new();
                        let mut w: *mut u16 = std::ptr::null_mut();
                        if GetThreadDescription(h, &mut w) >= 0 && !w.is_null() {
                            let n = (0..).take_while(|&i| *w.add(i) != 0).count();
                            name = String::from_utf16_lossy(std::slice::from_raw_parts(w, n));
                            windows_sys::Win32::Foundation::LocalFree(w as _);
                        }
                        if name.is_empty() {
                            name = format!("tid {}", e.th32ThreadID);
                        }
                        now.insert(e.th32ThreadID, (name, ft(&k) + ft(&u), ft(&k)));
                    }
                    CloseHandle(h);
                }
            }
            ok = Thread32Next(snap, &mut e) != 0;
        }
        CloseHandle(snap);
    }
    let mut last = LAST.lock();
    let (since, prev) = last.take().unwrap_or_else(|| (crate::log::start_instant(), std::collections::HashMap::new()));
    let secs = since.elapsed().as_secs_f64().max(1e-3);
    let mut by_name: std::collections::HashMap<String, (f64, usize, f64)> = std::collections::HashMap::new();
    for (tid, (name, t, kt)) in &now {
        let (p0, p1) = prev.get(tid).copied().unwrap_or((0, 0));
        let ms = t.saturating_sub(p0) as f64 / 1e4 / secs;
        let kms = kt.saturating_sub(p1) as f64 / 1e4 / secs;
        // Numbered siblings (job workers) summed under one name.
        let key = name.trim_end_matches(|c: char| c.is_ascii_digit()).to_string();
        let v = by_name.entry(key).or_default();
        v.0 += ms;
        v.1 += 1;
        v.2 += kms;
    }
    let total: f64 = by_name.values().map(|v| v.0).sum();
    let kernel: f64 = by_name.values().map(|v| v.2).sum();
    let mut rows: Vec<(String, (f64, usize, f64))> = by_name.into_iter().filter(|r| r.1.0 >= 5.0).collect();
    rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    let list: Vec<String> = rows.iter().map(|(n, (ms, k, kms))| if *k > 1 { format!("{n}* x{k} {ms:.0} (kernel {kms:.0})") } else { format!("{n} {ms:.0} (kernel {kms:.0})") }).collect();
    let hrt: [u64; 3] = std::array::from_fn(|i| crate::hle::kernel::equeue::HRT_STATS[i].swap(0, Ordering::Relaxed));
    crate::info!(
        "thread CPU over {secs:.1} s (ms per s; threads under 5 left out): total {total:.0}, kernel {kernel:.0}; {}; HR timers {:.0}/s ({:.0} us each, final spins {:.0} ms per s)",
        list.join(", "),
        hrt[0] as f64 / secs,
        hrt[1] as f64 / hrt[0].max(1) as f64,
        hrt[2] as f64 / 1e3 / secs
    );
    *last = Some((std::time::Instant::now(), now.into_iter().map(|(tid, (_, t, k))| (tid, (t, k))).collect()));
}

/// Spins until `done()` holds or `limit` has passed; returns `done()`.
/// Mostly pause instructions: the clock is read once per `tune spin_pauses`
/// of them.
#[inline]
pub fn spin_until(limit: std::time::Duration, mut done: impl FnMut() -> bool) -> bool {
    // (Timed with the time stamp counter: `Instant::elapsed` converts the
    // performance counter with a 128-bit multiply and divide, which after
    // every pause made the copy and record threads' polls mostly arithmetic
    // - power the heat-limited CPU's other threads need.)
    let hz = crate::hle::kernel::time::tsc_hz_or(0);
    if hz == 0 {
        let t0 = std::time::Instant::now();
        loop {
            if done() {
                return true;
            }
            std::hint::spin_loop();
            if t0.elapsed() >= limit {
                return done();
            }
        }
    }
    let ticks = (limit.as_nanos().min(u64::MAX as u128) as u64).saturating_mul(hz / 1000) / 1_000_000;
    let t0 = unsafe { core::arch::x86_64::_rdtsc() };
    let per = crate::tune::get(crate::tune::SPIN_PAUSES).max(1);
    loop {
        for _ in 0..per {
            if done() {
                return true;
            }
            std::hint::spin_loop();
        }
        if unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0) >= ticks {
            return done();
        }
    }
}

/// The logical processors of processor group 0 the process may run on (its
/// affinity mask; all bits when it cannot be read).
pub fn process_mask() -> u64 {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
    let (mut process, mut system) = (0usize, 0usize);
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) } != 0 && process != 0 {
        process as u64
    } else {
        u64::MAX
    }
}

/// The logical processors this process may run on: its affinity mask's
/// (`SOTC_CPU_AFFINITY` simulates a smaller CPU), at most what the system
/// reports -- for every automatic count of threads (`std::thread::
/// available_parallelism` ignores the mask: a 4-core simulation started
/// the recording workers of a 6-core CPU, run 20261113-005832).
pub fn logical_processors() -> usize {
    let sys = std::thread::available_parallelism().map_or(1, |p| p.get());
    (process_mask().count_ones() as usize).clamp(1, sys)
}

/// Spin-wait defaults for the logical processors the process has (`tune mutex_spins`, `hrt_spin`; their environment variables still decide). With 8 or fewer, contended guest
/// mutexes spin 400 pauses instead of 4,000 and the high-resolution timers only sleep: their spinning took processor time the title's threads needed (Falling Bridge uncapped on
/// 4 cores / 8 threads of this PC, SOTC_CPU_AFFINITY=ff: +2.7 to +4.2 % frames). Returns the count.
pub fn apply_cpu_budget() -> u32 {
    let n = process_mask().count_ones();
    if n <= 8 {
        use crate::tune::{HRT_SPIN, MUTEX_SPINS, set_default};
        set_default(MUTEX_SPINS, 400);
        set_default(HRT_SPIN, 0);
    }
    n
}

/// Gives the calling host thread above-normal priority: for the threads a
/// frame waits for, while the title's job workers poll their queue lock on
/// every core they get.
pub fn raise_priority() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
}

/// Whether a guest thread of SceKernel priority `prio` (256 highest .. 767
/// lowest) runs above normal on the host: at `tune::GUEST_PRIO` or higher.
fn guest_raised(prio: i32) -> bool {
    let limit = crate::tune::get(crate::tune::GUEST_PRIO);
    limit > 0 && (prio as i64) <= limit
}

/// The calling guest thread's host priority for its SceKernel priority.
pub fn apply_guest_priority(prio: i32) {
    if guest_raised(prio) {
        raise_priority();
    }
}

/// Every running guest thread's host priority again for the current
/// `tune::GUEST_PRIO` (after `tune guest_prio`, for A/B within a run).
pub fn reapply_guest_priorities() {
    use windows_sys::Win32::System::Threading::{OpenThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL, THREAD_SET_INFORMATION};
    let threads: Vec<&'static GuestThread> = THREADS.lock().clone();
    let mut n = 0;
    for t in threads {
        let tid = t.host_tid.load(Ordering::SeqCst) as u32;
        if tid == 0 || t.exited.lock().is_some() {
            continue;
        }
        let up = guest_raised(t.priority.load(Ordering::Relaxed));
        unsafe {
            let h = OpenThread(THREAD_SET_INFORMATION, 0, tid);
            if !h.is_null() {
                SetThreadPriority(h, if up { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL });
                windows_sys::Win32::Foundation::CloseHandle(h);
                n += u32::from(up);
            }
        }
    }
    crate::info!("guest thread priorities: {n} above normal (guest_prio {})", crate::tune::get(crate::tune::GUEST_PRIO));
}

/// The game's threads: name, the system's number, the cell that names which of our functions each is in.
pub fn guest_threads() -> Vec<(String, u32, &'static std::sync::atomic::AtomicU64)> {
    THREADS.lock().iter().map(|t| (t.name(), t.host_tid.load(Ordering::Relaxed) as u32, &t.hle_call)).filter(|t| t.1 != 0).collect()
}

/// Samples where every guest thread is for `ms` milliseconds (about once a
/// millisecond, on a thread of its own) and logs each thread's CPU use over
/// the window and its hottest locations: guest code by module offset (64-byte
/// buckets), otherwise the HLE call it is in. No lock is taken while a thread
/// is suspended.
pub fn sample_threads(ms: u64) {
    let _ = std::thread::Builder::new().name("sampler".into()).spawn(move || {
        use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, GetThreadContext};
        use windows_sys::Win32::System::Threading::{OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME};
        #[repr(C, align(16))]
        struct Ctx(CONTEXT);
        const CONTEXT_CONTROL_AMD64: u32 = 0x0010_0001;
        let threads: Vec<(String, u64, &'static GuestThread)> = THREADS.lock().iter().map(|t| (t.name(), t.host_tid.load(Ordering::Relaxed), *t)).filter(|(_, tid, _)| *tid != 0).collect();
        let handles: Vec<_> = threads.iter().map(|(_, tid, _)| unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, *tid as u32) }).collect();
        // (Location, HLE call.)
        let mut samples: Vec<Vec<(u64, u64)>> = vec![Vec::new(); threads.len()];
        // CPU time (user + kernel, 100 ns units) of each thread.
        let cpu = |h: windows_sys::Win32::Foundation::HANDLE| -> u64 {
            use windows_sys::Win32::Foundation::FILETIME;
            let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
            let (mut c, mut e, mut k, mut u) = (z, z, z, z);
            if h.is_null() || unsafe { windows_sys::Win32::System::Threading::GetThreadTimes(h, &mut c, &mut e, &mut k, &mut u) } == 0 {
                return 0;
            }
            let ft = |f: FILETIME| ((f.dwHighDateTime as u64) << 32) | f.dwLowDateTime as u64;
            ft(k) + ft(u)
        };
        let cpu0: Vec<u64> = handles.iter().map(|&h| cpu(h)).collect();
        let t0 = std::time::Instant::now();
        let end = t0 + std::time::Duration::from_millis(ms);
        while std::time::Instant::now() < end {
            for (k, &h) in handles.iter().enumerate() {
                if h.is_null() {
                    continue;
                }
                let mut c: Ctx = unsafe { std::mem::zeroed() };
                c.0.ContextFlags = CONTEXT_CONTROL_AMD64;
                unsafe {
                    if SuspendThread(h) == u32::MAX {
                        continue;
                    }
                    let ok = GetThreadContext(h, &mut c.0) != 0;
                    let call = threads[k].2.hle_call.load(Ordering::Relaxed);
                    ResumeThread(h);
                    if ok {
                        samples[k].push((c.0.Rip, call));
                    }
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let wall = t0.elapsed().as_secs_f64().max(1e-3);
        let busy: Vec<f64> = handles.iter().zip(&cpu0).map(|(&h, &c0)| cpu(h).saturating_sub(c0) as f64 * 1e-7 / wall * 100.0).collect();
        for h in handles {
            if !h.is_null() {
                unsafe { windows_sys::Win32::Foundation::CloseHandle(h) };
            }
        }
        let mut s = format!("thread samples over {ms} ms (CPU use of the window; {:.0}% in all):", busy.iter().sum::<f64>());
        // (Host locations as module+offset: `sotc.exe+0x..` symbolizes with
        // llvm-symbolizer at 0x140000000 + offset.)
        let module_of = |rip: u64| -> String {
            use windows_sys::Win32::System::LibraryLoader::{GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW};
            let mut m = std::ptr::null_mut();
            unsafe {
                if GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, rip as *const u16, &mut m) == 0 {
                    return format!("{rip:#x}");
                }
                let mut buf = [0u16; 260];
                let n = GetModuleFileNameW(m, buf.as_mut_ptr(), buf.len() as u32) as usize;
                let name = String::from_utf16_lossy(&buf[..n]).rsplit('\\').next().unwrap_or("?").to_string();
                format!("{name}+{:#x}", rip - m as u64)
            }
        };
        for (k, (name, _, _)) in threads.iter().enumerate() {
            let n = samples[k].len().max(1);
            let mut hist: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
            let mut host: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
            let mut kinds = [0usize; 3];
            for &(rip, call) in &samples[k] {
                let what = if crate::mem::is_guest(rip, 1) {
                    kinds[0] += 1;
                    crate::loader::describe_addr(rip & !0x3F)
                } else {
                    *host.entry(rip).or_default() += 1;
                    if call != 0 {
                        kinds[1] += 1;
                        format!("HLE {}", unsafe { *(call as *const &'static str) })
                    } else {
                        kinds[2] += 1;
                        "host".to_string()
                    }
                };
                *hist.entry(what).or_default() += 1;
            }
            let mut v: Vec<(String, usize)> = hist.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            let top: Vec<String> = v.iter().take(6).map(|(w, c)| format!("{w} {}%", c * 100 / n)).collect();
            s.push_str(&format!("\n  {name:<32} cpu {:3.0}% | guest code {}%, in HLE functions {}%, other host code {}% | {}", busy[k], kinds[0] * 100 / n, kinds[1] * 100 / n, kinds[2] * 100 / n, top.join(", ")));
            // (The hottest exact host locations, the waits' among them.)
            let mut h: Vec<(u64, usize)> = host.into_iter().collect();
            h.sort_by(|a, b| b.1.cmp(&a.1));
            if busy[k] >= 5.0 && !h.is_empty() {
                let top: Vec<String> = h.iter().take(8).map(|&(rip, c)| format!("{} {:.1}%", module_of(rip), c as f64 * 100.0 / n as f64)).collect();
                s.push_str(&format!("\n  {:<32}   host locations: {}", "", top.join(", ")));
            }
        }
        crate::info!("{s}");
    });
}

impl GuestThread {
    pub fn handle(&'static self) -> u64 {
        self as *const _ as u64
    }
    pub fn name(&self) -> String {
        self.name.lock().clone()
    }
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
pub static THREADS: Mutex<Vec<&'static GuestThread>> = Mutex::new(Vec::new());

thread_local! {
    static CURRENT: Cell<Option<&'static GuestThread>> = const { Cell::new(None) };
}

pub fn current() -> Option<&'static GuestThread> {
    CURRENT.with(|c| c.get())
}

/// Validates a guest-supplied thread handle.
pub fn from_handle(h: u64) -> Option<&'static GuestThread> {
    if h == 0 {
        return None;
    }
    let threads = THREADS.lock();
    threads.iter().copied().find(|t| t.handle() == h && t.magic == THREAD_MAGIC)
}

pub fn new_thread(name: &str, entry: u64, arg: u64, stack_size: u64, priority: i32) -> &'static GuestThread {
    let t: &'static GuestThread = Box::leak(Box::new(GuestThread {
        magic: THREAD_MAGIC,
        id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        name: Mutex::new(name.to_string()),
        tp: AtomicU64::new(0),
        entry,
        arg,
        stack_size,
        detached: AtomicBool::new(false),
        exited: Mutex::new(None),
        exit_cv: Condvar::new(),
        saved_rsp: AtomicU64::new(0),
        errno: AtomicI32::new(0),
        priority: AtomicI32::new(priority),
        affinity: AtomicU64::new(0x7F),
        specific: Mutex::new(vec![0; PTHREAD_KEYS_MAX]),
        host_tid: AtomicU64::new(0),
        hle_call: AtomicU64::new(0),
        hle_since: AtomicU64::new(0),
    }));
    let tp = crate::tls::alloc_thread_area(t.handle());
    t.tp.store(tp, Ordering::SeqCst);
    THREADS.lock().push(t);
    t
}

/// Binds the calling host thread to a guest thread (TLS slot + current pointer).
pub fn enter(t: &'static GuestThread) {
    CURRENT.with(|c| c.set(Some(t)));
    crate::tls::set_current_tp(t.tp.load(Ordering::SeqCst));
    crate::log::set_thread_name(&t.name());
    t.host_tid.store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as u64, Ordering::SeqCst);
}

/// Runs guest code `entry(a0, a1)` on the current (already entered) thread.
/// Returns when the function returns or the thread calls pthread_exit.
pub fn run_entry(t: &'static GuestThread, entry: u64, a0: u64, a1: u64) -> u64 {
    set_ps4_fpu();
    unsafe { sotc_guest_thread_call(entry, a0, a1, t.saved_rsp.as_ptr()) }
}

/// The PS4's initial floating-point state for guest code (`tune ps4_fpu`):
/// MXCSR 0x9FC0 - all exceptions masked, flush-to-zero, denormals-are-zero -
/// and the x87 control word 0x037F (64-bit precision), as in the default
/// environment of the title's libc (`__fe_dfl_env` in libc.prx). Windows
/// starts threads with 0x1F80 and 0x027F.
fn set_ps4_fpu() {
    if crate::tune::get(crate::tune::PS4_FPU) == 0 {
        return;
    }
    let (mxcsr, fcw): (u32, u16) = (0x9FC0, 0x037F);
    unsafe { std::arch::asm!("ldmxcsr [{0}]", "fldcw [{1}]", in(reg) &mxcsr, in(reg) &fcw, options(nostack)) };
}

/// Terminates the current guest thread with `value` (pthread_exit semantics).
pub fn exit_current(value: u64) -> ! {
    let t = current().expect("pthread_exit on a non-guest thread");
    run_key_destructors(t);
    let rsp = t.saved_rsp.load(Ordering::SeqCst);
    unsafe { sotc_guest_thread_exit(rsp, value) }
}

fn finish(t: &'static GuestThread, value: u64) {
    *t.exited.lock() = Some(value);
    t.exit_cv.notify_all();
    crate::debug!("thread '{}' exited with {:#x}", t.name(), value);
}

pub fn run_key_destructors(t: &'static GuestThread) {
    // POSIX: up to PTHREAD_DESTRUCTOR_ITERATIONS rounds.
    for _ in 0..4 {
        let mut any = false;
        for key in 0..PTHREAD_KEYS_MAX {
            let val = {
                let mut s = t.specific.lock();
                std::mem::replace(&mut s[key], 0)
            };
            if val == 0 {
                continue;
            }
            if let Some(dtor) = crate::hle::kernel::pthread::key_destructor(key) {
                any = true;
                unsafe {
                    crate::hle::call_guest(dtor, &[val]);
                }
            }
        }
        if !any {
            break;
        }
    }
}

/// Creates a host thread whose whole stack is committed up front. PS4 code does
/// not probe the stack, so lazily grown (guard-page) Windows stacks would fault
/// when a large frame is touched below the guard page.
pub fn spawn_host(name: &str, stack_size: usize, f: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
    use windows_sys::Win32::System::Threading::{CreateThread, SetThreadDescription};
    unsafe extern "system" fn proc_(param: *mut std::ffi::c_void) -> u32 {
        let f = unsafe { Box::from_raw(param as *mut Box<dyn FnOnce() + Send>) };
        f();
        0
    }
    let stack = (stack_size + 0xFFFF) & !0xFFFF;
    let param = Box::into_raw(Box::new(f)) as *mut std::ffi::c_void;
    let mut tid = 0u32;
    let h = unsafe { CreateThread(std::ptr::null(), stack, Some(proc_), param, 0, &mut tid) };
    if h.is_null() {
        drop(unsafe { Box::from_raw(param as *mut Box<dyn FnOnce() + Send>) });
        return Err(std::io::Error::last_os_error());
    }
    let wname: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
    unsafe {
        SetThreadDescription(h, wname.as_ptr());
        windows_sys::Win32::Foundation::CloseHandle(h);
    }
    Ok(())
}

/// Starts a host thread that runs a guest thread function.
pub fn spawn(t: &'static GuestThread) -> std::io::Result<()> {
    let host_stack = (t.stack_size as usize).max(256 << 10) + (1 << 20);
    spawn_host(
        &t.name(),
        host_stack,
        Box::new(move || {
            enter(t);
            apply_guest_priority(t.priority.load(Ordering::Relaxed));
            crate::debug!("thread '{}' start entry={:#x} arg={:#x}", t.name(), t.entry, t.arg);
            let v = run_entry(t, t.entry, t.arg, 0);
            run_key_destructors(t);
            finish(t, v);
        }),
    )
}

pub fn join(t: &'static GuestThread) -> u64 {
    let mut g = t.exited.lock();
    while g.is_none() {
        t.exit_cv.wait(&mut g);
    }
    g.unwrap()
}

#[cfg(test)]
mod tests {
    /// Guest code starts with the PS4's MXCSR (flush-to-zero, denormals-are-zero,
    /// exceptions masked) and x87 control word: a subnormal product is zero.
    #[test]
    fn ps4_fpu_state() {
        super::set_ps4_fpu();
        let (mut mxcsr, mut fcw): (u32, u16) = (0, 0);
        unsafe { std::arch::asm!("stmxcsr [{0}]", "fnstcw [{1}]", in(reg) &mut mxcsr, in(reg) &mut fcw, options(nostack)) };
        assert_eq!(mxcsr & !0x3F, 0x9FC0);
        assert_eq!(fcw, 0x037F);
        let tiny = std::hint::black_box(1e-30f32);
        assert_eq!(std::hint::black_box(tiny * 1e-10f32), 0.0);
    }
}
