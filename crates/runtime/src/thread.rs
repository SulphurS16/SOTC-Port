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
    /// The host thread's handle for `hold_guest_threads` (0: not opened yet;
    /// kept open, also after the thread exits).
    pub hold_handle: std::sync::atomic::AtomicUsize,
    /// In a wait that passes the hold gate on waking (`gated`): a hold need
    /// not stop the thread.
    pub gated: AtomicBool,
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
        if crate::gpu::timeline::on() {
            hle_span(t);
        }
        t.hle_call.store(prev.0, Ordering::Relaxed);
        t.hle_since.store(prev.1, Ordering::Relaxed);
    }
}

/// While a timeline records: the HLE call ending now on `t`, when long.
#[cold]
fn hle_span(t: &GuestThread) {
    let call = t.hle_call.load(Ordering::Relaxed);
    if call == 0 {
        return;
    }
    let ticks = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t.hle_since.load(Ordering::Relaxed));
    let hz = crate::hle::kernel::time::tsc_hz_or(1_000_000_000);
    if ticks >= hz / 5000 {
        // (A fiber's switch away ends when it is switched back to: a pause of
        // that fiber, not of the thread.)
        let name = unsafe { *(call as *const &'static str) };
        if !name.starts_with("sceFiber") {
            crate::gpu::timeline::guest_call(name, ticks as f64 / hz as f64);
        }
    } else {
        // (What a short call noted is not a later long call's.)
        crate::gpu::timeline::detail_clear();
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
    crate::gpu::dump_state();
}

/// Named host threads (`log::set_thread_name`) and their thread ids: the
/// kernel's view of them in stall reports (`kernel_view`).
static HOST_TIDS: Mutex<Vec<(String, u32)>> = Mutex::new(Vec::new());

/// The name of host thread `tid` (`log::set_thread_name`), if it has one.
pub fn host_thread_name(tid: u32) -> Option<String> {
    HOST_TIDS.lock().iter().find(|(_, t)| *t == tid).map(|(n, _)| n.clone())
}

/// CPU time (cycles the thread ran, `QueryThreadCycleTime`: time-stamp
/// counter ticks, exact where `GetThreadTimes` counts whole 15.6 ms
/// scheduler ticks) of the host threads whose names (`log::set_thread_name`)
/// start with each prefix, summed per prefix.
pub fn host_cpu_by_prefix(prefixes: &[&str]) -> Vec<u64> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
    let mut out = vec![0u64; prefixes.len()];
    let names = HOST_TIDS.lock().clone();
    for (name, tid) in names {
        let hits: Vec<usize> = prefixes.iter().enumerate().filter(|(_, p)| name.starts_with(*p)).map(|(k, _)| k).collect();
        if hits.is_empty() {
            continue;
        }
        unsafe {
            let h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid);
            if h.is_null() {
                continue;
            }
            let mut cycles = 0u64;
            if QueryThreadCycleTime(h, &mut cycles) != 0 {
                for i in hits {
                    out[i] += cycles;
                }
            }
            CloseHandle(h);
        }
    }
    out
}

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

/// The kernel's view of this process (SystemProcessInformation): its hard
/// and all page faults so far, and per named host thread its state, wait
/// reason (`KWAIT_REASON`) and kernel + user time (100 ns units). None when
/// the query fails.
pub struct KernelView {
    pub hard_faults: u32,
    pub faults: u32,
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

/// One look at the whole machine (`machine_view`, for `timeline hitch`):
/// what else used the processors while the title's threads did not run.
pub struct MachineView {
    /// Every process: id, image name, cycles so far.
    pub processes: Vec<(u64, String, u64)>,
    /// This process's named threads: name, state, wait reason, context
    /// switches so far.
    pub threads: Vec<(String, u32, u32, u32)>,
    /// This process's page faults so far.
    pub faults: u32,
    /// Per logical processor: idle, kernel (with idle), user, DPC, interrupt
    /// time so far (100 ns units).
    pub cpus: Vec<[u64; 5]>,
}

/// See `MachineView`; `buf` is kept between calls.
pub fn machine_view(buf: &mut Vec<u64>) -> Option<MachineView> {
    system_query(5, buf)?;
    // (Layouts: `kernel_view`; cycles +0x18, the image name's length +0x38
    // and buffer +0x40, a thread's context switches +0x40.)
    let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessId() } as u64;
    let base = buf.as_ptr() as *const u8;
    let rd16 = |o: usize| unsafe { std::ptr::read_unaligned(base.add(o) as *const u16) };
    let rd32 = |o: usize| unsafe { std::ptr::read_unaligned(base.add(o) as *const u32) };
    let rd64 = |o: usize| unsafe { std::ptr::read_unaligned(base.add(o) as *const u64) };
    let names = HOST_TIDS.lock().clone();
    let mut v = MachineView { processes: Vec::with_capacity(512), threads: Vec::new(), faults: 0, cpus: Vec::new() };
    let mut off = 0usize;
    loop {
        let id = rd64(off + 0x50);
        let len = rd16(off + 0x38) as usize / 2;
        let p = rd64(off + 0x40) as *const u16;
        let name = if p.is_null() || len == 0 { "Idle".to_string() } else { String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(p, len) }) };
        v.processes.push((id, name, rd64(off + 0x18)));
        if id == me {
            v.faults = rd32(off + 0x80);
            for i in 0..rd32(off + 4) as usize {
                let t = off + 0x100 + i * 0x50;
                let tid = rd64(t + 0x30) as u32;
                if let Some((name, _)) = names.iter().find(|(_, id)| *id == tid) {
                    v.threads.push((name.clone(), rd32(t + 0x44), rd32(t + 0x48), rd32(t + 0x40)));
                }
            }
        }
        let next = rd32(off) as usize;
        if next == 0 {
            break;
        }
        off += next;
    }
    // (SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION, 0x30 bytes a processor.)
    let n = system_query(8, buf)? / 0x30;
    let base = buf.as_ptr() as *const u8;
    for i in 0..n {
        let rd = |k: usize| unsafe { std::ptr::read_unaligned(base.add(i * 0x30 + k * 8) as *const u64) };
        v.cpus.push([rd(0), rd(1), rd(2), rd(3), rd(4)]);
    }
    Some(v)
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
            return Some(KernelView { hard_faults: rd32(off + 0x10), faults: rd32(off + 0x80), threads });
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
/// with the command processors.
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

/// The CPU sets our GPU threads get while the CCD split is on (`dedicate_core`
/// with `ccd`); empty while it is off.
static GPU_SETS: parking_lot::Mutex<Vec<u32>> = parking_lot::Mutex::new(Vec::new());

/// The CPU sets of the recording workers' cores (`tune par_cores`), and their
/// generation: a worker applies them at its next chunk (`place_par_worker`).
static PAR_SETS: parking_lot::Mutex<Vec<Vec<u32>>> = parking_lot::Mutex::new(Vec::new());
static PAR_SETS_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Recording worker `k`: on its own core if `tune par_cores` gave it one.
/// `seen`: the generation it applied last.
pub fn place_par_worker(k: usize, seen: &mut u64) {
    let g = PAR_SETS_GEN.load(std::sync::atomic::Ordering::Acquire);
    if g == *seen {
        return;
    }
    *seen = g;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    let s = PAR_SETS.lock().get(k).cloned().unwrap_or_default();
    unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), if s.is_empty() { std::ptr::null() } else { s.as_ptr() }, s.len() as u32) };
}

/// The CPU sets of the recorder's and copy thread's core (`tune poll_core`).
static POLL_SET: parking_lot::Mutex<Vec<u32>> = parking_lot::Mutex::new(Vec::new());

/// The recorder or the copy thread: on `tune poll_core`'s core, if any.
/// `seen`: the generation it applied last.
pub fn place_poller(seen: &mut u64) {
    let g = PAR_SETS_GEN.load(std::sync::atomic::Ordering::Acquire);
    if g == *seen {
        return;
    }
    *seen = g;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    let s = POLL_SET.lock().clone();
    unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), if s.is_empty() { std::ptr::null() } else { s.as_ptr() }, s.len() as u32) };
}

/// Our GPU threads (`GPU-*` but the graphics CP, `hrtimer`).
fn gpu_side(name: &str) -> bool {
    (name.starts_with("GPU-") && name != "GPU-gfx") || name == "hrtimer"
}

/// A thread of ours named `name` started (`log::set_thread_name`): with the
/// CCD split on, a GPU thread joins the graphics CP's cache - threads made
/// after the split took the process default, the title's side.
/// Our helper threads for `tune par_helpers`: the prepare thread, the
/// completion thread and the compute queues' threads.
fn helper_thread(name: &str) -> bool {
    name == "GPU-prep" || name == "GPU-complete" || name.starts_with("GPU-acb") || name == "GPU-cservice"
}

/// The recording workers' cores' sibling logical processors (`tune
/// par_helpers`; empty: off).
static HELPER_SET: parking_lot::Mutex<Vec<u32>> = parking_lot::Mutex::new(Vec::new());

pub fn place_by_name(name: &str) {
    if helper_thread(name) {
        let sets = HELPER_SET.lock().clone();
        if !sets.is_empty() {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
            unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), sets.as_ptr(), sets.len() as u32) };
            return;
        }
    }
    if !gpu_side(name) {
        return;
    }
    let sets = GPU_SETS.lock().clone();
    if !sets.is_empty() {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
        unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), sets.as_ptr(), sets.len() as u32) };
    }
}

/// Gives the calling thread physical core `core` alone (`tune gfx_core`):
/// it prefers that core's first logical processor (`soft`, the default:
/// confined to it, it starved for seconds while another process's thread
/// held it, `tune gfx_core_soft`) and the process's other threads run on
/// every processor but that core's; -1 undoes it. -2 picks the
/// third of the fastest cores (highest efficiency class: performance cores
/// on hybrid CPUs; core 0 takes most interrupts), and only when at least 6
/// logical processors remain for the rest (Falling Bridge on 4 cores / 8
/// threads: +4.4% fps, the graphics CP's time per frame -20%). Only the
/// processors the process may run on count. `ccd` (`tune ccd_split`): our
/// GPU threads (`GPU-*`, `hrtimer`) on the other cores sharing that core's
/// last-level cache (a CCD on Ryzen), every other thread - the title's
/// among them - on the cores of the other caches; 1 whenever there are
/// two caches, -1 when each side has at least 8 logical processors.
/// Returns what it did.
pub fn dedicate_core(core: i64, soft: bool, cs_core: i64, ccd: i64) -> String {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, THREADENTRY32, TH32CS_SNAPTHREAD, Thread32First, Thread32Next};
    use windows_sys::Win32::System::SystemInformation::GetSystemCpuSetInformation;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessId, GetCurrentThread, GetCurrentThreadId, OpenThread, SetProcessDefaultCpuSets, SetThreadSelectedCpuSets, THREAD_SET_LIMITED_INFORMATION};
    // The process's other threads, as they are now (later ones take the
    // process default); threads `special` picks by name get `cs` instead
    // when it is not empty.
    let others = |sets: &[u32], cs: &[u32], special: &dyn Fn(&str) -> bool| -> u32 {
        let mut n = 0;
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if snap == INVALID_HANDLE_VALUE {
                return 0;
            }
            let (pid, me) = (GetCurrentProcessId(), GetCurrentThreadId());
            let mut e: THREADENTRY32 = std::mem::zeroed();
            e.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
            let mut ok = Thread32First(snap, &mut e) != 0;
            while ok {
                if e.th32OwnerProcessID == pid && e.th32ThreadID != me {
                    use windows_sys::Win32::System::Threading::{GetThreadDescription, THREAD_QUERY_LIMITED_INFORMATION};
                    let h = OpenThread(THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, 0, e.th32ThreadID);
                    if !h.is_null() {
                        let mut use_set = sets;
                        if !cs.is_empty() {
                            let mut w: *mut u16 = std::ptr::null_mut();
                            if GetThreadDescription(h, &mut w) >= 0 && !w.is_null() {
                                let len = (0..).take_while(|&i| *w.add(i) != 0).count();
                                let name = String::from_utf16_lossy(std::slice::from_raw_parts(w, len));
                                windows_sys::Win32::Foundation::LocalFree(w as _);
                                if special(&name) {
                                    use_set = cs;
                                }
                            }
                        }
                        n += (SetThreadSelectedCpuSets(h, if use_set.is_empty() { std::ptr::null() } else { use_set.as_ptr() }, use_set.len() as u32) != 0) as u32;
                        CloseHandle(h);
                    }
                }
                ok = Thread32Next(snap, &mut e) != 0;
            }
            CloseHandle(snap);
        }
        n
    };
    unsafe {
        GPU_SETS.lock().clear();
        if core < 0 && core != -2 {
            SetThreadSelectedCpuSets(GetCurrentThread(), std::ptr::null(), 0);
            SetProcessDefaultCpuSets(GetCurrentProcess(), std::ptr::null(), 0);
            let n = others(&[], &[], &|_| false);
            return format!("every core shared again ({n} threads)");
        }
        let mut len = 0u32;
        GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut len, GetCurrentProcess(), 0);
        let mut buf = vec![0u64; (len as usize).div_ceil(8)];
        if GetSystemCpuSetInformation(buf.as_mut_ptr() as _, len, &mut len, GetCurrentProcess(), 0) == 0 {
            return "GetSystemCpuSetInformation failed".into();
        }
        // SYSTEM_CPU_SET_INFORMATION: Size u32, Type u32, then the CpuSet
        // fields: Id u32 (+8), Group u16, LogicalProcessorIndex u8 (+14),
        // CoreIndex u8 (+15), LastLevelCacheIndex, NumaNodeIndex,
        // EfficiencyClass u8 (+18).
        let bytes = std::slice::from_raw_parts(buf.as_ptr() as *const u8, len as usize);
        let mut sets: Vec<(u32, u8, u8, u8, u8)> = Vec::new();
        let mut at = 0usize;
        // (Only the processors the process may run on: SOTC_CPU_AFFINITY
        // measures a smaller CPU, and a core outside the mask is no help.)
        let mask = process_mask();
        while at + 19 <= bytes.len() {
            let size = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
            if size < 19 {
                break;
            }
            let id = u32::from_le_bytes(bytes[at + 8..at + 12].try_into().unwrap());
            let group = u16::from_le_bytes(bytes[at + 12..at + 14].try_into().unwrap());
            // (id, logical processor, core, efficiency class, last-level cache)
            if group != 0 || mask >> (bytes[at + 14] & 63) & 1 != 0 {
                sets.push((id, bytes[at + 14], bytes[at + 15], bytes[at + 18], bytes[at + 16]));
            }
            at += size;
        }
        let mut cores: Vec<u8> = sets.iter().map(|s| s.2).collect();
        cores.sort_unstable();
        cores.dedup();
        let c = if core == -2 {
            let best = sets.iter().map(|s| s.3).max().unwrap_or(0);
            let fast: Vec<u8> = cores.iter().copied().filter(|&c| sets.iter().any(|s| s.2 == c && s.3 == best)).collect();
            let Some(&c) = fast.get(2.min(fast.len().saturating_sub(1))) else { return "no cores listed".into() };
            if sets.iter().filter(|s| s.2 != c).count() < 6 {
                return format!("left to Windows ({} logical processors)", sets.len());
            }
            c
        } else {
            let Some(&c) = cores.get(core as usize) else { return format!("no core {core} ({} cores)", cores.len()) };
            c
        };
        let mine: Vec<u32> = sets.iter().filter(|s| s.2 == c).map(|s| s.0).collect();
        // (The compute group's core: given, or the one after the graphics CP's.)
        let cc = match cs_core {
            -2 => cores.iter().copied().find(|&x| x > c).or(cores.iter().copied().find(|&x| x != c)),
            n if n >= 0 => cores.get(n as usize).copied().filter(|&x| x != c),
            _ => None,
        };
        let cs: Vec<u32> = cc.map(|cc| sets.iter().filter(|s| s.2 == cc).map(|s| s.0).collect()).unwrap_or_default();
        let rest: Vec<u32> = sets.iter().filter(|s| s.2 != c && Some(s.2) != cc).map(|s| s.0).collect();
        if mine.is_empty() || rest.is_empty() {
            return format!("core {core}: nothing to split");
        }
        // (`ccd`: our GPU threads on the graphics CP's cache's other cores,
        // everything else on the other caches' cores.)
        let gpu_threads = |n: &str| gpu_side(n);
        let cs_threads = |n: &str| n.starts_with("GPU-acb") || n == "GPU-complete";
        let (rest, cs, split) = match sets.iter().find(|s| s.2 == c).map(|s| s.4) {
            Some(l) if ccd != 0 => {
                let near: Vec<u32> = sets.iter().filter(|s| s.4 == l && s.2 != c).map(|s| s.0).collect();
                let far: Vec<u32> = sets.iter().filter(|s| s.4 != l).map(|s| s.0).collect();
                let min = if ccd == 1 { 1 } else { 8 };
                if near.len() < min || far.len() < min { (rest, cs, false) } else { (far, near, true) }
            }
            _ => (rest, cs, false),
        };
        // (`tune par_cores`, `poll_core`, on one cache: the recording workers
        // on cores of their own, the last ones -- core 0 takes most
        // interrupts --, then the threads that poll for work on one core.
        // Two cores at least stay for the title and the others.)
        let (mut par_sets, mut poll): (Vec<Vec<u32>>, Vec<u32>) = (Vec::new(), Vec::new());
        if !split {
            let mut free: Vec<u8> = cores.iter().rev().copied().filter(|&x| x != c && Some(x) != cc).collect();
            let auto = cores.len() >= 6;
            let want_poll = match crate::tune::get(crate::tune::POLL_CORE) {
                -1 => auto,
                v => v != 0,
            } as usize;
            let par_tune = crate::tune::get(crate::tune::PAR_CORES);
            let want_par = match par_tune {
                -1 if auto => crate::gpu::par_workers(),
                -1 => 0,
                v => v.max(0) as usize,
            };
            // (Two cores at least stay for the title and the others. Four, so
            // that the workers shared theirs on six cores, was tried on
            // 2026-11-12: walking at the Shrine and colossi 15 and 14 the
            // worst frames fell in 5 of 6 comparisons, but riding every leg
            // got worse -- medians +3 to +15%, worst frames 173 / 138 / 124
            // against 163 / 100 / 97 ms, stutter time +24%, the CP's own
            // "queue" stutters: streaming bursts need the workers' cores --
            // so not kept; LOG 2026-11-12 morning.)
            let spare = free.len().saturating_sub(2);
            // (`tune par_soft`: a worker on one logical processor of its core,
            // the sibling left to the rest: Windows fills idle cores first,
            // so it is used when the title's threads need it.)
            let soft = crate::tune::get(crate::tune::PAR_SOFT) != 0;
            for &x in free.iter().take(want_par.min(spare)) {
                par_sets.push(sets.iter().filter(|s| s.2 == x).map(|s| s.0).take(if soft { 1 } else { usize::MAX }).collect());
            }
            free.drain(..want_par.min(spare));
            if want_poll != 0 && free.len() > 2 {
                poll = sets.iter().filter(|s| s.2 == free[0]).map(|s| s.0).collect();
            }
        }
        // (`tune par_helpers`: the workers keep their cores' first logical
        // processors, our helper threads get the siblings.)
        let mut helpers: Vec<u32> = Vec::new();
        if crate::tune::get(crate::tune::PAR_HELPERS) != 0 && crate::tune::get(crate::tune::PAR_SOFT) == 0 {
            for p in par_sets.iter_mut() {
                if p.len() > 1 {
                    helpers.extend(p.drain(1..));
                }
            }
        }
        let rest: Vec<u32> = rest.into_iter().filter(|id| !poll.contains(id) && !helpers.contains(id) && !par_sets.iter().any(|p| p.contains(id))).collect();
        *HELPER_SET.lock() = helpers.clone();
        *POLL_SET.lock() = poll;
        *PAR_SETS.lock() = par_sets;
        PAR_SETS_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        *GPU_SETS.lock() = if split { cs.clone() } else { Vec::new() };
        let ok1 = if soft {
            // Anywhere, preferably there.
            use windows_sys::Win32::System::Kernel::PROCESSOR_NUMBER;
            use windows_sys::Win32::System::Threading::SetThreadIdealProcessorEx;
            // (Its own set of every processor: the process default would
            // leave that core out for it too.)
            let lp = sets.iter().find(|s| s.0 == mine[0]).map_or(0, |s| s.1);
            let all: Vec<u32> = sets.iter().map(|s| s.0).collect();
            let mut ideal = PROCESSOR_NUMBER { Group: 0, Number: lp, Reserved: 0 };
            SetThreadSelectedCpuSets(GetCurrentThread(), all.as_ptr(), all.len() as u32) != 0 && SetThreadIdealProcessorEx(GetCurrentThread(), &mut ideal, std::ptr::null_mut()) != 0
        } else {
            SetThreadSelectedCpuSets(GetCurrentThread(), mine.as_ptr(), 1) != 0
        };
        let ok2 = SetProcessDefaultCpuSets(GetCurrentProcess(), rest.as_ptr(), rest.len() as u32) != 0;
        let helper_threads = |n: &str| helper_thread(n);
        let n = if !helpers.is_empty() && cs.is_empty() && !split {
            others(&rest, &helpers, &helper_threads)
        } else {
            others(&rest, &cs, if split { &gpu_threads } else { &cs_threads })
        };
        let lps: Vec<u8> = sets.iter().filter(|s| s.2 == c).map(|s| s.1).collect();
        let cs_lps: Vec<u8> = if split {
            sets.iter().filter(|s| cs.contains(&s.0)).map(|s| s.1).collect()
        } else {
            sets.iter().filter(|s| Some(s.2) == cc).map(|s| s.1).collect()
        };
        let what = if split { "our GPU threads" } else { "compute CPs and completion" };
        let helper_note = if helpers.is_empty() { String::new() } else { format!(" (our helper threads on the workers' siblings, {} sets)", helpers.len()) };
        format!("the core of logical processors {lps:?} dedicated{}{}: thread {ok1}, process default {ok2}, {n} other threads on the other {} sets{helper_note}", if soft { " (preferred only)" } else { "" }, if cs.is_empty() { String::new() } else { format!(", {what} on {cs_lps:?}") }, rest.len())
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

/// Spin-wait defaults for the logical processors the process has (`tune
/// copy_spin_us`, `rec_spin_us`, `mutex_spins`, `hrt_spin`; their
/// environment variables still decide). With 8 or fewer, the copy and
/// record threads poll 50 us for more work instead of 1 ms, contended guest
/// mutexes spin 400 pauses instead of 4,000 and the high-resolution timers
/// only sleep: their spinning took processor time the title's threads and
/// the graphics CP needed. Falling Bridge uncapped on 4 cores / 8 threads
/// of this PC (SOTC_CPU_AFFINITY=ff), four A/B runs: +3.4%, +2.7%, +4.2% fps
/// with the graphics CP on a core of its own, +1.8% without; on 6 cores / 12
/// threads -1.8% and on all 24 equal (99th percentile frame 22.9 vs 25.0
/// ms), so larger CPUs keep spinning. Returns the count.
pub fn apply_cpu_budget() -> u32 {
    let n = process_mask().count_ones();
    if n <= 8 {
        use crate::tune::{COPY_SPIN_US, HRT_SPIN, MUTEX_SPINS, REC_SPIN_US, set_default};
        set_default(COPY_SPIN_US, 50);
        set_default(REC_SPIN_US, 50);
        set_default(MUTEX_SPINS, 400);
        set_default(HRT_SPIN, 0);
    }
    n
}

/// Gives the calling host thread above-normal priority: the command
/// processors, the renderer and its completion thread are the frame's
/// critical path, while the title's job workers poll their queue lock on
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

/// Runs `f` with every other guest thread suspended (each one stopped before
/// `f` starts), for host writes into guest memory that no guest thread may
/// run into halfway. `f` must not take locks a guest thread may hold or
/// allocate (a suspended thread may hold the heap's lock); nothing here
/// allocates once the first thread is suspended.
pub fn hold_guest_threads<R>(f: impl FnOnce() -> R) -> R {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, GetThreadContext};
    use windows_sys::Win32::System::Threading::{GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_SUSPEND_RESUME};
    #[repr(C, align(16))]
    struct Ctx(CONTEXT);
    const CONTEXT_CONTROL_AMD64: u32 = 0x0010_0001;
    let me = unsafe { GetCurrentThreadId() };
    // (Callers may hold the memory map lock, which a thread being created
    // may wait for while it holds the thread list: not waited for long.)
    let Some(list) = THREADS.try_lock_for(std::time::Duration::from_millis(50)) else {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::warn!("hold_guest_threads: thread list busy; ran without holding the guest threads");
        }
        return f();
    };
    let t0 = std::time::Instant::now();
    let live: Vec<&'static GuestThread> = list.iter().copied().filter(|t| t.exited.try_lock().is_none_or(|e| e.is_none())).filter(|t| matches!(t.host_tid.load(Ordering::SeqCst) as u32, tid if tid != 0 && tid != me)).collect();
    drop(list);
    // (`tune hold_gate`: threads blocked in a gated wait are left as they
    // are -- woken meanwhile, they wait at the gate before running on. The
    // hold is counted before their marks are read, a waking thread clears
    // its mark before reading the count: one of the two sees the other.)
    let gate = crate::tune::get(crate::tune::HOLD_GATE) != 0;
    if gate {
        HOLD.fetch_add(1, Ordering::SeqCst);
    }
    let mut held: Vec<windows_sys::Win32::Foundation::HANDLE> = Vec::with_capacity(live.len());
    for t in live {
        if gate && t.gated.load(Ordering::SeqCst) {
            HOLDS[4].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        unsafe {
            // (Opened once per thread: OpenThread and CloseHandle were two of
            // the five kernel calls per thread of each hold.)
            let mut h = t.hold_handle.load(Ordering::Acquire) as windows_sys::Win32::Foundation::HANDLE;
            if h.is_null() {
                let o = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, 0, t.host_tid.load(Ordering::SeqCst) as u32);
                if o.is_null() {
                    continue;
                }
                match t.hold_handle.compare_exchange(0, o as usize, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => h = o,
                    Err(other) => {
                        CloseHandle(o);
                        h = other as windows_sys::Win32::Foundation::HANDLE;
                    }
                }
            }
            if SuspendThread(h) == u32::MAX {
                continue;
            }
            held.push(h);
        }
    }
    // (Suspension is asynchronous: reading a context waits for that thread to
    // stop. All are asked first, so they stop together.)
    for &h in &held {
        unsafe {
            let mut c: Ctx = std::mem::zeroed();
            c.0.ContextFlags = CONTEXT_CONTROL_AMD64;
            GetThreadContext(h, &mut c.0);
        }
    }
    let t1 = std::time::Instant::now();
    let r = f();
    let t2 = std::time::Instant::now();
    for h in held {
        unsafe {
            ResumeThread(h);
        }
    }
    if gate {
        let _g = HOLD_LOCK.lock();
        HOLD.fetch_sub(1, Ordering::SeqCst);
        HOLD_CV.notify_all();
    }
    HOLDS[0].fetch_add(1, Ordering::Relaxed);
    HOLDS[1].fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
    HOLDS[2].fetch_add((t2 - t1).as_nanos() as u64, Ordering::Relaxed);
    HOLDS[3].fetch_add(t2.elapsed().as_nanos() as u64, Ordering::Relaxed);
    r
}

/// `hold_guest_threads` calls and their time (ns): stopping the threads,
/// the work while they stood, resuming them; threads left in gated waits
/// (SOTC_PERF).
pub static HOLDS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Holds in progress (`hold_guest_threads` with `tune hold_gate`).
static HOLD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static HOLD_LOCK: Mutex<()> = Mutex::new(());
static HOLD_CV: Condvar = Condvar::new();

/// A blocking wait of the calling guest thread in an HLE function, `f` on
/// the guard `g` of the object waited on (a condition variable's wait):
/// marked gated, so a hold (`hold_guest_threads`) does not stop the thread;
/// woken during one, it waits at the gate -- `g` let go -- before the HLE
/// function goes on (it may write guest memory next). Stopping every guest
/// thread took ~1.4-1.9 ms a hold, most of a lazy write-back readback's
/// time (run 20261031-075417): blocked threads had to be woken to stop.
pub fn gated<'a, T, R>(g: &mut parking_lot::MutexGuard<'a, T>, f: impl FnOnce(&mut parking_lot::MutexGuard<'a, T>) -> R) -> R {
    let Some(t) = current().filter(|_| crate::tune::get(crate::tune::HOLD_GATE) != 0) else { return f(g) };
    t.gated.store(true, Ordering::SeqCst);
    let r = f(g);
    t.gated.store(false, Ordering::SeqCst);
    if HOLD.load(Ordering::SeqCst) != 0 {
        parking_lot::MutexGuard::unlocked(g, || pass_gate(t));
    }
    r
}

/// `gated` for a wait without a guard (parking, sleeping).
pub fn gated_plain<R>(f: impl FnOnce() -> R) -> R {
    let Some(t) = current().filter(|_| crate::tune::get(crate::tune::HOLD_GATE) != 0) else { return f() };
    t.gated.store(true, Ordering::SeqCst);
    let r = f();
    t.gated.store(false, Ordering::SeqCst);
    if HOLD.load(Ordering::SeqCst) != 0 {
        pass_gate(t);
    }
    r
}

/// Waits while holds are in progress, marked gated meanwhile.
fn pass_gate(t: &GuestThread) {
    loop {
        t.gated.store(true, Ordering::SeqCst);
        {
            let mut g = HOLD_LOCK.lock();
            while HOLD.load(Ordering::SeqCst) != 0 {
                HOLD_CV.wait(&mut g);
            }
        }
        t.gated.store(false, Ordering::SeqCst);
        if HOLD.load(Ordering::SeqCst) == 0 {
            return;
        }
    }
}

/// The current thread at raised (`raise_priority`) or normal priority.
pub fn set_raised_priority(raised: bool) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL};
    unsafe { SetThreadPriority(GetCurrentThread(), if raised { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL }) };
}

/// Samples where every guest thread is for `ms` milliseconds (about once a
/// millisecond, on a thread of its own) and logs each thread's CPU use over
/// the window and its hottest locations: guest code by module offset (64-byte
/// buckets), otherwise the HLE call it is in. No lock is taken while a thread
/// is suspended.
/// Samples every guest thread's location each millisecond for `ms` and logs
/// the hottest per thread; `starved`: only while the graphics CP waits for
/// the title's next submission (`gpu::GFX_STARVED`; CPU use stays the
/// whole window's); `hitch`: only the samples taken during frames longer
/// than `pacing::long_frame_ms` (`pacing::LONG_FRAMES`) -- what the title's
/// threads did in its long frames; `gap`: of those, the samples while the
/// graphics CP waited for the title (`hitch` too): what the title was doing
/// instead of submitting, with the job workers' guest code over all of them.
/// The game's threads: name, the system's number, the cell that names which of our functions each is in.
pub fn guest_threads() -> Vec<(String, u32, &'static std::sync::atomic::AtomicU64)> {
    THREADS.lock().iter().map(|t| (t.name(), t.host_tid.load(Ordering::Relaxed) as u32, &t.hle_call)).filter(|t| t.1 != 0).collect()
}

pub fn sample_threads(ms: u64, starved: bool, hitch: bool, gap: bool) {
    let _ = std::thread::Builder::new().name("sampler".into()).spawn(move || {
        use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, GetThreadContext};
        use windows_sys::Win32::System::Threading::{OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME};
        #[repr(C, align(16))]
        struct Ctx(CONTEXT);
        const CONTEXT_CONTROL_AMD64: u32 = 0x0010_0001;
        let threads: Vec<(String, u64, &'static GuestThread)> = THREADS.lock().iter().map(|t| (t.name(), t.host_tid.load(Ordering::Relaxed), *t)).filter(|(_, tid, _)| *tid != 0).collect();
        let handles: Vec<_> = threads.iter().map(|(_, tid, _)| unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, *tid as u32) }).collect();
        // (Location, HLE call, sampling round; `round_at`: each round's time.)
        let mut samples: Vec<Vec<(u64, u64, u32)>> = vec![Vec::new(); threads.len()];
        let mut round_at: Vec<std::time::Instant> = Vec::new();
        let mut round_gap: Vec<bool> = Vec::new();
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
        let mut rounds = (0u64, 0u64);
        while std::time::Instant::now() < end {
            rounds.0 += 1;
            if starved && !crate::gpu::GFX_STARVED.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(1));
                continue;
            }
            rounds.1 += 1;
            let round = round_at.len() as u32;
            round_at.push(std::time::Instant::now());
            round_gap.push(crate::gpu::GFX_STARVED.load(Ordering::Relaxed));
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
                        samples[k].push((c.0.Rip, call, round));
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
        let mut s = format!("thread samples over {ms} ms (CPU use of the window; {:.0}% in all){}", busy.iter().sum::<f64>(), if starved { format!(", only while the graphics CP waited for a submission: {} of {} rounds", rounds.1, rounds.0) } else { String::new() });
        if hitch {
            // (The rounds inside a long frame, the frames that began or ended
            // in the window.)
            let spans: Vec<(std::time::Instant, std::time::Instant)> = crate::pacing::LONG_FRAMES.lock().iter().copied().filter(|&(a, b)| b >= t0 && a <= end).collect();
            let inside: Vec<bool> = round_at.iter().zip(&round_gap).map(|(&t, &g)| (g || !gap) && spans.iter().any(|&(a, b)| a <= t && t <= b)).collect();
            for v in samples.iter_mut() {
                v.retain(|&(_, _, r)| inside[r as usize]);
            }
            let total: f64 = spans.iter().map(|&(a, b)| (b - a).as_secs_f64()).sum();
            s.push_str(&format!(", only during the {} frames over {:.0} ms in it ({:.1} s, {} of {} rounds)", spans.len(), crate::pacing::long_frame_ms(), total, inside.iter().filter(|&&x| x).count(), inside.len()));
        }
        s.push(':');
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
        if gap {
            // (The job workers together: guest code in 256-byte buckets, and
            // what they were in otherwise.)
            let mut hist: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
            let mut n = 0usize;
            for (k, (name, _, _)) in threads.iter().enumerate() {
                if !name.contains("JobWorker") {
                    continue;
                }
                for &(rip, call, _) in &samples[k] {
                    n += 1;
                    let what = if crate::mem::is_guest(rip, 1) {
                        crate::loader::describe_addr(rip & !0xFF)
                    } else if call != 0 {
                        format!("HLE {}", unsafe { *(call as *const &'static str) })
                    } else {
                        "host".to_string()
                    };
                    *hist.entry(what).or_default() += 1;
                }
            }
            let mut v: Vec<(String, usize)> = hist.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            let top: Vec<String> = v.iter().take(40).map(|(w, c)| format!("{w} {:.1}%", *c as f64 * 100.0 / n.max(1) as f64)).collect();
            s.push_str(&format!("
  job workers together ({n} samples): {}", top.join(", ")));
        }
        for (k, (name, _, _)) in threads.iter().enumerate() {
            let n = samples[k].len().max(1);
            let mut hist: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
            let mut host: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
            let mut kinds = [0usize; 3];
            for &(rip, call, _) in &samples[k] {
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
        hold_handle: std::sync::atomic::AtomicUsize::new(0),
        gated: AtomicBool::new(false),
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

/// What hung the harvest lock (LOG 2026-11-11 late evening): parking_lot parks
/// and unparks through a global table of bucket locks; a thread suspended
/// while it holds one (its own mutex's park or unpark) blocks every thread
/// that then parks or unparks on any lock hashing to that bucket -- the
/// suspending thread too, until it resumes the threads it suspended. Stress
/// tests (`cargo test --release -p sotc --bin sotc hold_ -- --ignored
/// --nocapture`): "guest" threads contend on mutexes in its bucket, two "GPU" threads
/// take a harvest-like lock, a holder suspends the guests and takes that lock
/// -- parking inside the hold (the old `lazywb::install`), or spinning and
/// letting go only after the guests run again (`mem::harvest_lock_spin`).
#[cfg(test)]
mod hold_tests {
    use std::os::windows::io::AsRawHandle;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
    use std::sync::Arc;
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, GetThreadContext};
    use windows_sys::Win32::System::Threading::{ResumeThread, SuspendThread};

    static H_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

    #[repr(C, align(16))]
    struct Ctx(CONTEXT);

    /// Holds made before the holder made no progress for 2 s (None: all done).
    /// The guests' mutexes are chosen to share `H_LOCK`'s parking_lot bucket
    /// (parking_lot_core 0.9: the key times 0x9E3779B97F4A7C15, its top bits;
    /// the same top 10 bits share a bucket in every table up to 1,024
    /// buckets), as a game session whose job mutex happens to does; held long
    /// enough that their waiters park.
    fn run(old: bool, holds: u64) -> Option<u64> {
        let stop = Arc::new(AtomicBool::new(false));
        let top = |k: usize| k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - 10);
        let hkey = top(&H_LOCK as *const _ as usize);
        let pool: &'static [parking_lot::Mutex<()>] = Box::leak((0..1 << 16).map(|_| parking_lot::Mutex::new(())).collect::<Vec<_>>().into_boxed_slice());
        let ms: Arc<Vec<&'static parking_lot::Mutex<()>>> = Arc::new(pool.iter().filter(|m| top(*m as *const _ as usize) == hkey).take(6).collect());
        assert!(!ms.is_empty());
        let mut guests = Vec::new();
        for t in 0..12u64 {
            let (stop, ms) = (stop.clone(), ms.clone());
            guests.push(std::thread::spawn(move || {
                let mut x = t * 7919 + 1;
                while !stop.load(Relaxed) {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let g = ms[(x % ms.len() as u64) as usize].lock();
                    for _ in 0..500 {
                        std::hint::spin_loop();
                    }
                    drop(g);
                }
            }));
        }
        let mut gpus = Vec::new();
        for _ in 0..2 {
            let stop = stop.clone();
            gpus.push(std::thread::spawn(move || {
                while !stop.load(Relaxed) {
                    let g = H_LOCK.lock();
                    for _ in 0..3000 {
                        std::hint::spin_loop();
                    }
                    drop(g);
                    for _ in 0..1000 {
                        std::hint::spin_loop();
                    }
                }
            }));
        }
        let handles: Arc<Vec<usize>> = Arc::new(guests.iter().map(|j| j.as_raw_handle() as usize).collect());
        let progress = Arc::new(AtomicU64::new(0));
        let holder = {
            let (stop, handles, progress) = (stop.clone(), handles.clone(), progress.clone());
            std::thread::spawn(move || {
                for _ in 0..holds {
                    if stop.load(Relaxed) {
                        break;
                    }
                    for &h in handles.iter() {
                        unsafe { SuspendThread(h as _) };
                    }
                    for &h in handles.iter() {
                        let mut c: Ctx = unsafe { std::mem::zeroed() };
                        c.0.ContextFlags = 0x0010_0001;
                        unsafe { GetThreadContext(h as _, &mut c.0) };
                    }
                    let kept = if old {
                        drop(H_LOCK.try_lock_for(std::time::Duration::from_millis(250)));
                        None
                    } else {
                        let t0 = std::time::Instant::now();
                        loop {
                            if let Some(g) = H_LOCK.try_lock() {
                                break Some(g);
                            }
                            if t0.elapsed() >= std::time::Duration::from_millis(50) {
                                break None;
                            }
                            std::thread::yield_now();
                        }
                    };
                    for &h in handles.iter() {
                        unsafe { ResumeThread(h as _) };
                    }
                    drop(kept);
                    progress.fetch_add(1, Relaxed);
                }
            })
        };
        let (mut last, mut since, mut stuck) = (u64::MAX, std::time::Instant::now(), None);
        while !holder.is_finished() {
            std::thread::sleep(std::time::Duration::from_millis(20));
            let p = progress.load(Relaxed);
            if p != last {
                (last, since) = (p, std::time::Instant::now());
            } else if since.elapsed() > std::time::Duration::from_secs(2) {
                stuck = Some(p);
                break;
            }
        }
        stop.store(true, Relaxed);
        // (A stuck holder waits for a guest it suspended: resumed here.)
        if stuck.is_some() {
            for &h in handles.iter() {
                loop {
                    let c = unsafe { ResumeThread(h as _) };
                    if c == u32::MAX || c <= 1 {
                        break;
                    }
                }
            }
        }
        holder.join().unwrap();
        for j in guests.into_iter().chain(gpus) {
            j.join().unwrap();
        }
        stuck
    }

    #[test]
    #[ignore]
    fn hold_parking_inside_hangs() {
        let r = run(true, 20_000);
        eprintln!("parking inside the hold: {}", r.map_or("no hang in 20,000 holds".to_string(), |n| format!("hung after {n} holds")));
    }

    #[test]
    #[ignore]
    fn hold_spinning_inside_does_not_hang() {
        let r = run(false, 20_000);
        eprintln!("spinning inside the hold: {}", r.map_or("no hang in 20,000 holds".to_string(), |n| format!("hung after {n} holds")));
        assert!(r.is_none());
    }
}
