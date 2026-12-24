//! Vectored exception handling: fatal faults in guest code or in our own image
//! are reported with guest module offsets, registers and a frame-pointer
//! backtrace, then the process terminates. Exceptions in other DLLs are left to
//! their own SEH handlers.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, CONTEXT, EXCEPTION_POINTERS};

const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

static HOST_IMAGE: OnceLock<(u64, u64)> = OnceLock::new();
static IN_HANDLER: AtomicBool = AtomicBool::new(false);
/// Host thread id of the thread producing the fatal report.
static REPORTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// [start, end) of our own executable image.
pub fn host_image() -> (u64, u64) {
    *HOST_IMAGE.get_or_init(|| unsafe {
        let base = windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) as u64;
        let nt = base + *((base + 0x3C) as *const u32) as u64;
        let size = *((nt + 0x50) as *const u32) as u64;
        (base, base + size)
    })
}

pub fn install() {
    host_image();
    let h = unsafe { AddVectoredExceptionHandler(1, Some(veh)) };
    crate::info!("vectored exception handler installed: {:?}", h);
}

/// Whether a fault handled inside the process leaves the 128 bytes below the
/// faulting stack pointer alone on this machine (`red_zone_check`; true
/// until it ran).
static RED_ZONE_SAFE: AtomicBool = AtomicBool::new(true);

pub fn red_zone_safe() -> bool {
    RED_ZONE_SAFE.load(Ordering::Relaxed)
}

/// Writes `addr` with the 16 qwords below the stack pointer set to a pattern
/// and the AVX upper state live (as the title's System V leaf functions keep
/// values there); the mask of slots changed after the write (bit k: [rsp - 8
/// (k + 1)]). The probe of another port's `faultbench`
/// (docs/PROVENANCE.md).
#[inline(never)]
#[target_feature(enable = "avx")]
unsafe fn red_zone_probe(addr: *mut u32) -> u64 {
    let mask: u64;
    unsafe {
        core::arch::asm!(
            "vpcmpeqd ymm1, ymm1, ymm1",
            "mov rax, 0x5a5a5a5a5a5a5a5a",
            "mov qword ptr [rsp-8], rax",
            "mov qword ptr [rsp-16], rax",
            "mov qword ptr [rsp-24], rax",
            "mov qword ptr [rsp-32], rax",
            "mov qword ptr [rsp-40], rax",
            "mov qword ptr [rsp-48], rax",
            "mov qword ptr [rsp-56], rax",
            "mov qword ptr [rsp-64], rax",
            "mov qword ptr [rsp-72], rax",
            "mov qword ptr [rsp-80], rax",
            "mov qword ptr [rsp-88], rax",
            "mov qword ptr [rsp-96], rax",
            "mov qword ptr [rsp-104], rax",
            "mov qword ptr [rsp-112], rax",
            "mov qword ptr [rsp-120], rax",
            "mov qword ptr [rsp-128], rax",
            "mov dword ptr [{a}], 1",
            "xor {m}, {m}",
            "cmp qword ptr [rsp-8], rax", "setne cl", "movzx ecx, cl", "or {m}, rcx",
            "cmp qword ptr [rsp-16], rax", "setne cl", "movzx ecx, cl", "shl ecx, 1", "or {m}, rcx",
            "cmp qword ptr [rsp-24], rax", "setne cl", "movzx ecx, cl", "shl ecx, 2", "or {m}, rcx",
            "cmp qword ptr [rsp-32], rax", "setne cl", "movzx ecx, cl", "shl ecx, 3", "or {m}, rcx",
            "cmp qword ptr [rsp-40], rax", "setne cl", "movzx ecx, cl", "shl ecx, 4", "or {m}, rcx",
            "cmp qword ptr [rsp-48], rax", "setne cl", "movzx ecx, cl", "shl ecx, 5", "or {m}, rcx",
            "cmp qword ptr [rsp-56], rax", "setne cl", "movzx ecx, cl", "shl ecx, 6", "or {m}, rcx",
            "cmp qword ptr [rsp-64], rax", "setne cl", "movzx ecx, cl", "shl ecx, 7", "or {m}, rcx",
            "cmp qword ptr [rsp-72], rax", "setne cl", "movzx ecx, cl", "shl ecx, 8", "or {m}, rcx",
            "cmp qword ptr [rsp-80], rax", "setne cl", "movzx ecx, cl", "shl ecx, 9", "or {m}, rcx",
            "cmp qword ptr [rsp-88], rax", "setne cl", "movzx ecx, cl", "shl ecx, 10", "or {m}, rcx",
            "cmp qword ptr [rsp-96], rax", "setne cl", "movzx ecx, cl", "shl ecx, 11", "or {m}, rcx",
            "cmp qword ptr [rsp-104], rax", "setne cl", "movzx ecx, cl", "shl ecx, 12", "or {m}, rcx",
            "cmp qword ptr [rsp-112], rax", "setne cl", "movzx ecx, cl", "shl ecx, 13", "or {m}, rcx",
            "cmp qword ptr [rsp-120], rax", "setne cl", "movzx ecx, cl", "shl ecx, 14", "or {m}, rcx",
            "cmp qword ptr [rsp-128], rax", "setne cl", "movzx ecx, cl", "shl ecx, 15", "or {m}, rcx",
            a = in(reg) addr,
            m = out(reg) mask,
            out("rax") _,
            out("rcx") _,
            out("ymm1") _,
            options(nostack),
        );
    }
    mask
}

/// Fills the 2 KiB below the stack pointer with a pattern, writes `addr`,
/// and returns the distance below the stack pointer of the nearest qword
/// changed and how many changed (0, 0: none): where Windows put the
/// handler's exception frame.
#[inline(never)]
unsafe fn frame_probe(addr: *mut u32) -> (u64, u64) {
    let (near, count): (u64, u64);
    unsafe {
        core::arch::asm!(
            "lea rdi, [rsp-2048]",
            "mov rcx, 256",
            "mov rax, 0x5a5a5a5a5a5a5a5a",
            "cld",
            "rep stosq",
            "mov dword ptr [{a}], 1",
            "xor {n}, {n}",
            "xor {c}, {c}",
            "mov rdx, 8",
            "2:",
            "mov rdi, rsp",
            "sub rdi, rdx",
            "cmp qword ptr [rdi], rax",
            "je 3f",
            "inc {c}",
            "test {n}, {n}",
            "jnz 3f",
            "mov {n}, rdx",
            "3:",
            "add rdx, 8",
            "cmp rdx, 2048",
            "jbe 2b",
            a = in(reg) addr,
            n = out(reg) near,
            c = out(reg) count,
            out("rax") _,
            out("rcx") _,
            out("rdx") _,
            out("rdi") _,
            options(nostack),
        );
    }
    (near, count)
}

static PROBE_PAGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROBE_FAULTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

unsafe extern "system" fn probe_veh(info: *mut EXCEPTION_POINTERS) -> i32 {
    unsafe {
        let rec = &*(*info).ExceptionRecord;
        let page = PROBE_PAGE.load(Ordering::SeqCst);
        if page != 0 && rec.ExceptionCode as u32 == 0xC000_0005 && rec.NumberParameters >= 2 && rec.ExceptionInformation[1] as u64 & !0xFFF == page {
            PROBE_FAULTS.fetch_add(1, Ordering::SeqCst);
            let mut old = 0u32;
            windows_sys::Win32::System::Memory::VirtualProtect(page as _, 0x1000, windows_sys::Win32::System::Memory::PAGE_READWRITE, &mut old);
            return -1; // EXCEPTION_CONTINUE_EXECUTION
        }
        EXCEPTION_CONTINUE_SEARCH
    }
}

/// What faults handled inside the process do below the faulting stack
/// pointer: `faults` write faults on a private page, each answered by a
/// vectored handler, from code that keeps values in the red zone with the
/// AVX upper state live. (faults handled, red-zone slots changed (mask, bit
/// k: [rsp - 8 (k + 1)]), the nearest qword the frame changed below the
/// stack pointer in 2 KiB, qwords it changed there).
pub fn probe_faults(faults: u32) -> (u64, u64, u64, u64) {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect};
    std::thread::Builder::new()
        .name("red-zone-check".into())
        .spawn(move || unsafe {
            // (The stack's pages below the probes committed first.)
            std::hint::black_box([0u8; 16384]);
            let page = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as u64;
            if page == 0 {
                return (0, 0, 0, 0);
            }
            PROBE_FAULTS.store(0, Ordering::SeqCst);
            PROBE_PAGE.store(page, Ordering::SeqCst);
            let h = windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(1, Some(probe_veh));
            let avx = std::arch::is_x86_feature_detected!("avx");
            let (mut mask, mut near, mut count) = (0u64, u64::MAX, 0u64);
            for i in 0..faults {
                let mut old = 0u32;
                VirtualProtect(page as _, 0x1000, PAGE_READONLY, &mut old);
                if i % 2 == 0 && avx {
                    mask |= red_zone_probe(page as *mut u32);
                } else {
                    let (n, c) = frame_probe(page as *mut u32);
                    if c > 0 {
                        near = near.min(n);
                    }
                    count = count.max(c);
                }
            }
            windows_sys::Win32::System::Diagnostics::Debug::RemoveVectoredExceptionHandler(h);
            PROBE_PAGE.store(0, Ordering::SeqCst);
            VirtualFree(page as _, 0, MEM_RELEASE);
            if near <= 128 {
                mask |= 1;
            }
            (PROBE_FAULTS.load(Ordering::SeqCst), mask, if near == u64::MAX { 0 } else { near }, count)
        })
        .ok()
        .and_then(|t| t.join().ok())
        .unwrap_or((0, 0, 0, 0))
}

/// At start-up: whether faults handled inside the process overwrite the red
/// zone on this machine. They do on some (another port measured
/// it on a Ryzen 9 5900X with Windows 11 26200: slots -0x30..-0x80 in every
/// fault), not on others (this project's i7-10750H, the same Windows build:
/// the frame starts 168 bytes below the stack pointer). Where they do, every
/// guest-code fault our protections take corrupts whatever the title's leaf
/// function kept there, so the cold-block arming (`cpu_watch`) and the lazy
/// write-back (`lazy_wb`), whose faults happen in title code, are off by
/// default (their environment variables still decide).
pub fn red_zone_check() {
    let (faults, mask, near, count) = probe_faults(16);
    let safe = faults > 0 && mask == 0;
    RED_ZONE_SAFE.store(safe, Ordering::Relaxed);
    if faults == 0 {
        crate::warn!("red zone check: no probe fault was handled; assuming in-process faults are unsafe for title code");
    }
    // Where they are not safe -- or when asked to (`SOTC_FAULT_HOST=1`) -- the
    // fault host answers title-code faults off the red zone (faulthost.rs);
    // the probe runs again through it, its code published as title code for
    // the while.
    let force = std::env::var("SOTC_FAULT_HOST").is_ok_and(|v| v == "1");
    if (!safe || force) && crate::faulthost::start(5000) {
        let (a, b) = (red_zone_probe as usize as u64, frame_probe as usize as u64);
        crate::faulthost::add_code(a, a + 0x300);
        crate::faulthost::add_code(b, b + 0x300);
        let (hf, hmask, hnear, hcount) = probe_faults(16);
        crate::faulthost::pop_code();
        crate::faulthost::pop_code();
        if hf > 0 && hmask == 0 {
            RED_ZONE_SAFE.store(true, Ordering::Relaxed);
            crate::info!(
                "red zone check: in-process faults {} here (slots {mask:#06x}, nearest write {near} bytes below the stack pointer); through the fault host {hf} faults left the 128 bytes below it intact (nearest write {hnear} bytes below, {hcount} qwords): cold-block arming and lazy write-back stay on",
                if safe { "were safe" } else { "overwrite the red zone" }
            );
            return;
        }
        crate::warn!("red zone check: through the fault host the probe still saw the red zone changed ({hf} faults, slots {hmask:#06x}, nearest write {hnear} bytes below): the host's path is not used");
        crate::faulthost::stop();
    }
    if safe {
        crate::info!("red zone check: {faults} faults handled in-process left the 128 bytes below the stack pointer intact (the exception frame starts {near} bytes below it, {count} qwords written)");
    } else {
        crate::tune::set_default(crate::tune::CPU_WATCH, 0);
        crate::tune::set_default(crate::tune::LAZY_WB, 0);
        crate::warn!(
            "red zone check: faults handled in-process overwrite the 128 bytes below the stack pointer on this machine (slots {mask:#06x}, nearest write {near} bytes below, {count} qwords; {faults} faults): cold-block arming and lazy write-back off unless SOTC_CPU_WATCH / SOTC_LAZY_WB say otherwise (their faults in title code would corrupt it)"
        );
    }
}

fn code_name(code: u32) -> &'static str {
    match code {
        0xC0000005 => "ACCESS_VIOLATION",
        0xC000001D => "ILLEGAL_INSTRUCTION",
        0xC0000096 => "PRIVILEGED_INSTRUCTION",
        0xC0000094 => "INTEGER_DIVIDE_BY_ZERO",
        0xC0000095 => "INTEGER_OVERFLOW",
        0x80000003 => "BREAKPOINT",
        0xC00000FD => "STACK_OVERFLOW",
        0xC000008C => "ARRAY_BOUNDS_EXCEEDED",
        0xC000008E => "FLOAT_DIVIDE_BY_ZERO",
        0xC0000090 => "FLOAT_INVALID_OPERATION",
        0xC0000409 => "STACK_BUFFER_OVERRUN",
        0x80000001 => "GUARD_PAGE",
        _ => "?",
    }
}

fn in_guest(addr: u64) -> bool {
    match crate::loader::MODULES.try_read() {
        Some(m) => m.iter().any(|x| x.contains(addr)),
        None => false,
    }
}

fn describe(addr: u64) -> String {
    if crate::loader::MODULES.try_read().is_some() && crate::loader::STUBS.try_lock().is_some() {
        crate::loader::describe_addr(addr)
    } else {
        format!("{addr:#x}")
    }
}

/// Debug breakpoints (`SOTC_BREAK=<eboot offsets>` from the start, `break` /
/// `unbreak` controls at run time): int3 patched over the first byte of a
/// guest instruction; each hit is logged. A replaced `push rbp` is emulated;
/// any other instruction is executed by restoring its byte and
/// single-stepping, then the int3 is re-armed (hits on other threads during
/// that step are missed). Removed breakpoints stay listed, disabled, so that
/// a thread that trapped just before the removal resumes correctly.
/// (address, hit count, original byte, enabled)
pub static BREAKPOINTS: parking_lot::Mutex<Vec<(u64, u64, u8, bool)>> = parking_lot::Mutex::new(Vec::new());

/// Peek expressions logged with each breakpoint hit (`breakpeek` control);
/// None: `SOTC_BREAK_PEEK`.
pub static BREAK_PEEK: parking_lot::Mutex<Option<String>> = parking_lot::Mutex::new(None);

/// `breaksave <ptr expr> <len expr> [match <text>] [follow <n>] [max <n>]`
/// (control): at each breakpoint hit, the guest bytes [ptr, ptr+len) --
/// expressions as `breakpeek`'s -- saved to `<run>/breaksave/` (with a
/// match: only buffers holding that text, and the `follow` hits after each
/// such one), at most `max` files. Reads the title's data as its code
/// leaves it, e.g. each block its archive reader decompressed.
pub struct BreakSave {
    pub ptr: String,
    pub len: String,
    pub matching: Option<Vec<u8>>,
    pub follow: u32,
    pub max: u32,
    following: u32,
    saved: u32,
}

impl BreakSave {
    pub fn new(ptr: String, len: String, matching: Option<Vec<u8>>, follow: u32, max: u32) -> BreakSave {
        BreakSave { ptr, len, matching, follow, max, following: 0, saved: 0 }
    }
}

pub static BREAK_SAVE: parking_lot::Mutex<Option<BreakSave>> = parking_lot::Mutex::new(None);

/// `breaksave`'s arguments (`<ptr> <len> [match <text>] [follow <n>] [max
/// <n>]`) parsed; also `SOTC_BREAK_SAVE` at start, with `SOTC_BREAK`.
pub fn parse_break_save<'a>(mut parts: impl Iterator<Item = &'a str>) -> Option<BreakSave> {
    let ptr = parts.next()?.to_string();
    let len = parts.next()?.to_string();
    let (mut matching, mut follow, mut max) = (None, 0u32, 64u32);
    while let Some(k) = parts.next() {
        let v = parts.next().unwrap_or("");
        match k {
            "match" => matching = Some(v.as_bytes().to_vec()),
            "follow" => follow = v.parse().unwrap_or(0),
            "max" => max = v.parse().unwrap_or(64),
            _ => {}
        }
    }
    Some(BreakSave::new(ptr, len, matching, follow, max))
}

/// Arms `SOTC_BREAK_SAVE` from the environment (at start).
pub fn break_save_from_env() {
    if let Ok(v) = std::env::var("SOTC_BREAK_SAVE") {
        if let Some(s) = parse_break_save(v.split_whitespace()) {
            crate::info!("breaksave armed from SOTC_BREAK_SAVE: [{}, +{}) match {:?} follow {} max {}", s.ptr, s.len, s.matching.as_deref().map(String::from_utf8_lossy), s.follow, s.max);
            *BREAK_SAVE.lock() = Some(s);
        }
    }
}

/// `BREAK_SAVE` at hit `n` of breakpoint `bp`, with the thread's registers.
unsafe fn break_save(bp: u64, n: u64, regs: &[(&str, u64)]) {
    let mut g = BREAK_SAVE.lock();
    let Some(s) = g.as_mut() else { return };
    if s.saved >= s.max {
        return;
    }
    let (Some(ptr), Some(len)) = (unsafe { eval_peek(&s.ptr, regs) }, unsafe { eval_peek(&s.len, regs) }) else { return };
    if len == 0 || len > 64 << 20 || !crate::mem::is_guest(ptr, len) {
        return;
    }
    let data = unsafe { std::slice::from_raw_parts(ptr as *const u8, len as usize) };
    // (Alternatives separated by '|'.)
    let found = |m: &[u8]| m.split(|&b| b == b'|').filter(|p| !p.is_empty()).any(|p| data.windows(p.len()).any(|w| w == p));
    let take = match &s.matching {
        None => true,
        Some(m) if found(m) => {
            s.following = s.follow;
            true
        }
        Some(_) if s.following > 0 => {
            s.following -= 1;
            true
        }
        Some(_) => false,
    };
    if !take {
        return;
    }
    let Some(dir) = crate::run_dir().map(|d| d.join("breaksave")) else { return };
    let _ = std::fs::create_dir_all(&dir);
    let name = dir.join(format!("{:04}_{:x}_hit{n}_{ptr:x}_{len:x}.bin", s.saved, bp));
    match std::fs::write(&name, data) {
        Ok(()) => {
            s.saved += 1;
            crate::info!("breaksave: {len:#x} bytes at {ptr:#x} (hit {n}) -> {}", name.display());
        }
        Err(e) => crate::warn!("breaksave: {}: {e}", name.display()),
    }
}

/// `SOTC_BREAK_STATS=1`: hits are counted per (breakpoint, caller chain) instead
/// of being logged one by one (logging slows the title enough to change its
/// behavior); `dump_break_stats` prints and resets the table.
static BREAK_STATS: parking_lot::Mutex<Option<std::collections::HashMap<(u64, [u64; 4]), u64>>> = parking_lot::Mutex::new(None);

pub fn break_stats_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SOTC_BREAK_STATS").is_some())
}

/// Logs the breakpoint hit histogram collected since the last call.
pub fn dump_break_stats() {
    // try_lock: also called from the fatal-fault path.
    let Some(map) = BREAK_STATS.try_lock_for(std::time::Duration::from_millis(100)).and_then(|mut g| g.take()) else { return };
    let mut v: Vec<_> = map.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    let total: u64 = v.iter().map(|e| e.1).sum();
    let mut s = format!("breakpoint stats: {total} hits");
    for ((bp, chain), n) in v.iter().take(40) {
        s.push_str(&format!("
  {n:>7} {}", describe(*bp).replace("Shadow_Shipping", "")));
        for &a in chain.iter().filter(|&&a| a != 0) {
            s.push_str(&format!(" <{}", describe(a).replace("Shadow_Shipping", "")));
        }
    }
    crate::log::write(crate::log::Level::Info, format_args!("{s}"));
}

thread_local! {
    /// Breakpoint to re-arm after this thread's single step (0 = none).
    static REARM: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Data-watch page to write-protect again after this thread's single
    /// step, and the watched bytes' address and contents before the write.
    static WATCH_STEP: std::cell::Cell<(u64, u64, [u8; 16])> = const { std::cell::Cell::new((0, 0, [0; 16])) };
}

/// Data watchpoint (`SOTC_DATA_WATCH=<hex addr>[+<hex len>]` from the start,
/// or the `watch` control at run time; e.g. to find who overwrites a buffer):
/// the pages holding the range are write-protected whenever they are mapped
/// or re-protected; each write into the range is logged with the writing
/// instruction (guest module offset or host address) and caller chain, the
/// bytes before and after, then executed with the page writable for one
/// single step. Writes elsewhere on the pages are let through silently (and
/// writes on other threads during that step are missed). GPU writes through
/// imported memory are not seen. Hits are logged like breakpoint hits: the
/// first 64, then powers of two, plus `breaklog N` more.
pub fn data_watch() -> Option<(u64, u64)> {
    static ENV: std::sync::Once = std::sync::Once::new();
    ENV.call_once(|| {
        let parsed = std::env::var("SOTC_DATA_WATCH").ok().and_then(|v| {
            let (a, n) = v.split_once('+').unwrap_or((&v, "8"));
            let a = u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()?;
            let n = u64::from_str_radix(n.trim().trim_start_matches("0x"), 16).ok()?.max(1);
            Some((a, a + n))
        });
        if let Some((a, e)) = parsed {
            crate::info!("data watch on {a:#x}+{:#x}", e - a);
            *WATCH.write() = Some((a, e));
        }
    });
    *WATCH.read()
}

/// The watched range [lo, hi).
static WATCH: parking_lot::RwLock<Option<(u64, u64)>> = parking_lot::RwLock::new(None);
/// Pages of earlier watches: write faults there (a page protected again by a
/// single step that raced with the switch) just make the page writable.
static RELEASED: parking_lot::Mutex<Vec<(u64, u64)>> = parking_lot::Mutex::new(Vec::new());
static WATCH_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

const WATCH_PAGE: u64 = 0x1000;

fn watch_pages() -> Option<(u64, u64)> {
    data_watch().map(|(lo, hi)| (lo & !(WATCH_PAGE - 1), (hi + WATCH_PAGE - 1) & !(WATCH_PAGE - 1)))
}

/// Committed, writable guest page (only those are protected for a watch).
fn writable_guest_page(page: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualQuery};
    if !crate::mem::is_guest(page, WATCH_PAGE) {
        return false;
    }
    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    if unsafe { VirtualQuery(page as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
        return false;
    }
    mbi.State == MEM_COMMIT && (mbi.Protect == PAGE_READWRITE || mbi.Protect == PAGE_EXECUTE_READWRITE)
}

/// Replaces the data watch (`watch` control; None removes it): the old
/// range's pages become writable again, the new range's committed pages are
/// write-protected. Returns a description for the log.
pub fn set_data_watch(new: Option<(u64, u64)>) -> String {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let old = watch_pages();
    *WATCH.write() = new;
    WATCH_HITS.store(0, Ordering::Relaxed);
    let new_pages = watch_pages();
    let in_new = |p: u64| new_pages.is_some_and(|(lo, hi)| p >= lo && p < hi);
    if let Some((plo, phi)) = old {
        RELEASED.lock().push((plo, phi));
        for p in (plo..phi).step_by(WATCH_PAGE as usize).filter(|&p| !in_new(p) && crate::mem::is_guest(p, WATCH_PAGE)) {
            let mut o = 0u32;
            unsafe { VirtualProtect(p as *const _, WATCH_PAGE as usize, PAGE_READWRITE, &mut o) };
        }
    }
    let Some((plo, phi)) = new_pages else { return "data watch removed".to_string() };
    let mut armed = 0;
    for p in (plo..phi).step_by(WATCH_PAGE as usize).filter(|&p| writable_guest_page(p)) {
        let mut o = 0u32;
        if unsafe { VirtualProtect(p as *const _, WATCH_PAGE as usize, PAGE_READONLY, &mut o) } != 0 {
            armed += 1;
        }
    }
    let (lo, hi) = new.unwrap();
    format!("data watch on {lo:#x}+{:#x}: {armed} of {} pages write-protected", hi - lo, (phi - plo) / WATCH_PAGE)
}

/// Write-protects the watched pages inside a guest range just committed or
/// re-protected with protection `prot` (no-op without a watch).
pub fn arm_data_watch(start: u64, end: u64, prot: u32) {
    let Some((plo, phi)) = watch_pages() else { return };
    let (lo, hi) = (plo.max(start), phi.min(end));
    if lo >= hi || prot & 2 == 0 {
        return;
    }
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let mut old = 0u32;
    let ok = unsafe { VirtualProtect(lo as *const _, (hi - lo) as usize, PAGE_READONLY, &mut old) };
    crate::info!("data watch armed on {lo:#x}-{hi:#x} (ok {ok})");
}

/// A write fault on a watched page: logs it when it hits the watched range,
/// makes the page writable and single-steps the instruction.
unsafe fn handle_watch_fault(ctx: &mut CONTEXT, addr: u64) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let page = addr & !(WATCH_PAGE - 1);
    if !watch_pages().is_some_and(|(plo, phi)| addr >= plo && addr < phi) {
        // A page of an earlier watch: writable again, retry the write.
        if RELEASED.lock().iter().any(|&(lo, hi)| addr >= lo && addr < hi) {
            let mut old = 0u32;
            unsafe { VirtualProtect(page as *const _, WATCH_PAGE as usize, PAGE_READWRITE, &mut old) };
            return true;
        }
        return false;
    }
    let (lo, hi) = data_watch().unwrap();
    let mut before = [0u8; 16];
    let hit = addr + 16 > lo && addr < hi;
    let n = if hit { WATCH_HITS.fetch_add(1, Ordering::Relaxed) + 1 } else { 0 };
    let log = hit && (n <= 64 || n.is_power_of_two() || BREAK_VERBOSE.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_sub(1)).is_ok());
    if log {
        unsafe { std::ptr::copy_nonoverlapping((addr & !7) as *const u8, before.as_mut_ptr(), 16) };
        // Caller chain (frame pointers within guest modules or our image).
        let mut chain = String::new();
        let mut fp = ctx.Rbp;
        for _ in 0..4 {
            if fp < 0x10000 || fp % 8 != 0 {
                break;
            }
            let ret = unsafe { std::ptr::read_volatile((fp + 8) as *const u64) };
            if ret == 0 {
                break;
            }
            chain.push_str(&format!(" <{}", describe(ret)));
            fp = unsafe { std::ptr::read_volatile(fp as *const u64) };
        }
        crate::log::write(
            crate::log::Level::Warn,
            format_args!(
                "data watch #{n}: write to {addr:#x} by {} [{}]{chain} | before {:02x?} | rax {:#x} rbx {:#x} rcx {:#x} rdx {:#x} rsi {:#x} rdi {:#x} r8 {:#x} r12 {:#x} r13 {:#x} r14 {:#x} r15 {:#x}",
                describe(ctx.Rip),
                crate::log::thread_name(),
                before,
                ctx.Rax,
                ctx.Rbx,
                ctx.Rcx,
                ctx.Rdx,
                ctx.Rsi,
                ctx.Rdi,
                ctx.R8,
                ctx.R12,
                ctx.R13,
                ctx.R14,
                ctx.R15
            ),
        );
    }
    let mut old = 0u32;
    unsafe { VirtualProtect(page as *const _, WATCH_PAGE as usize, PAGE_READWRITE, &mut old) };
    WATCH_STEP.with(|w| w.set((page, if log { addr & !7 } else { 0 }, before)));
    ctx.EFlags |= 0x100;
    true
}

/// After a watched write's single step: logs the new bytes, protects again
/// (unless the watch moved away from the page meanwhile).
unsafe fn finish_watch_step(ctx: &mut CONTEXT) -> bool {
    let (page, at, _before) = WATCH_STEP.with(|w| w.replace((0, 0, [0; 16])));
    if page == 0 {
        return false;
    }
    if at != 0 {
        let mut after = [0u8; 16];
        unsafe { std::ptr::copy_nonoverlapping(at as *const u8, after.as_mut_ptr(), 16) };
        crate::log::write(crate::log::Level::Warn, format_args!("data watch: {at:#x} now {after:02x?}"));
    }
    if watch_pages().is_some_and(|(plo, phi)| page >= plo && page < phi) {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        let mut old = 0u32;
        unsafe { VirtualProtect(page as *const _, WATCH_PAGE as usize, PAGE_READONLY, &mut old) };
    }
    ctx.EFlags &= !0x100;
    true
}

/// Hardware data watchpoint (control `hwwatch <addr> [len] [w]`, `hwwatch
/// off`): debug register 0 of every guest thread existing at the time watches
/// `len` bytes (1, 2, 4 or 8, aligned) for reads and writes (`w`: writes
/// only). The CPU traps after each access: hits are counted per trap address
/// (the instruction after the access) and caller, the first ones of each site
/// logged with the watched value; `hwwatch off` disarms and lists the sites.
/// Threads created later are not watched.
static HW_WATCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HW_HITS: parking_lot::Mutex<Option<std::collections::HashMap<(u64, u64), u64>>> = parking_lot::Mutex::new(None);

pub fn hw_watch(addr: u64, len: u64, write_only: bool) -> Result<(), String> {
    let len_bits = match len {
        1 => 0u64,
        2 => 1,
        4 => 3,
        8 => 2,
        _ => return Err(format!("hwwatch: length {len} (1, 2, 4 or 8)")),
    };
    if addr == 0 || addr % len != 0 {
        return Err(format!("hwwatch: {addr:#x} is not {len}-byte aligned"));
    }
    let dr7 = 1 | (if write_only { 1u64 } else { 3 }) << 16 | len_bits << 18;
    *HW_HITS.lock() = Some(Default::default());
    HW_WATCH.store(addr, Ordering::SeqCst);
    let _ = std::thread::Builder::new().name("hwwatch".into()).spawn(move || {
        let n = set_debug_regs(addr, dr7);
        crate::info!("hwwatch: {addr:#x}+{len} ({}) armed on {n} threads", if write_only { "writes" } else { "reads and writes" });
    });
    Ok(())
}

pub fn hw_watch_off() {
    let _ = std::thread::Builder::new().name("hwwatch".into()).spawn(|| {
        let n = set_debug_regs(0, 0);
        let addr = HW_WATCH.swap(0, Ordering::SeqCst);
        let mut v: Vec<_> = HW_HITS.lock().take().unwrap_or_default().into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        let mut s = format!("hwwatch {addr:#x}: disarmed on {n} threads; {} sites (trap address = the instruction after the access)", v.len());
        for ((rip, ret), c) in v.iter().take(40) {
            s.push_str(&format!("\n  {c:>8} after {} <{}", describe(*rip), describe(*ret)));
        }
        crate::info!("{s}");
    });
}

/// Sets debug registers 0 and 7 (slot 0 bits only) of every guest thread,
/// each suspended meanwhile; returns how many were set.
fn set_debug_regs(dr0: u64, dr7: u64) -> usize {
    use windows_sys::Win32::System::Diagnostics::Debug::{GetThreadContext, SetThreadContext};
    use windows_sys::Win32::System::Threading::{OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_SET_CONTEXT, THREAD_SUSPEND_RESUME};
    #[repr(C, align(16))]
    struct Ctx(CONTEXT);
    const CONTEXT_DEBUG_REGISTERS_AMD64: u32 = 0x0010_0010;
    let tids: Vec<u32> = crate::thread::THREADS.lock().iter().map(|t| t.host_tid.load(Ordering::Relaxed) as u32).filter(|&t| t != 0).collect();
    let mut n = 0;
    for tid in tids {
        unsafe {
            let h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT, 0, tid);
            if h.is_null() {
                continue;
            }
            if SuspendThread(h) != u32::MAX {
                let mut c: Ctx = std::mem::zeroed();
                c.0.ContextFlags = CONTEXT_DEBUG_REGISTERS_AMD64;
                if GetThreadContext(h, &mut c.0) != 0 {
                    c.0.Dr0 = dr0;
                    c.0.Dr7 = (c.0.Dr7 & !0xF_0003) | dr7;
                    c.0.Dr6 = 0;
                    if SetThreadContext(h, &c.0) != 0 {
                        n += 1;
                    }
                }
                ResumeThread(h);
            }
            windows_sys::Win32::Foundation::CloseHandle(h);
        }
    }
    n
}

/// Counts (and the first times logs) a hardware watch hit.
unsafe fn note_hw_watch(ctx: &CONTEXT) {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, VirtualQuery};
    let fp = ctx.Rbp;
    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let ret = if fp >= 0x10000 && fp % 8 == 0 && unsafe { VirtualQuery((fp + 8) as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } != 0 && mbi.State == MEM_COMMIT {
        unsafe { std::ptr::read_volatile((fp + 8) as *const u64) }
    } else {
        0
    };
    let n = {
        let mut g = HW_HITS.lock();
        let c = g.get_or_insert_with(Default::default).entry((ctx.Rip, ret)).or_insert(0);
        *c += 1;
        *c
    };
    if n <= 2 {
        let a = HW_WATCH.load(Ordering::Relaxed);
        let v = if a != 0 { unsafe { std::ptr::read_volatile((a & !7) as *const u64) } } else { 0 };
        crate::log::write(
            crate::log::Level::Info,
            format_args!("hwwatch hit #{n} after {} <{} [{}]: [{:#x}] {v:#018x}", describe(ctx.Rip), describe(ret), crate::log::thread_name(), a & !7),
        );
    }
}

/// Writes one code byte. The page is left writable: restoring its protection
/// would race with other threads patching the same page.
pub(crate) unsafe fn patch_code_byte(addr: u64, byte: u8) {
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    static LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    let _g = LOCK.lock();
    unsafe {
        let mut old = 0u32;
        if VirtualProtect(addr as *const _, 1, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return;
        }
        std::ptr::write_volatile(addr as *mut u8, byte);
        windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache(windows_sys::Win32::System::Threading::GetCurrentProcess(), addr as *const _, 1);
    }
}
/// Remaining breakpoint hits to log unconditionally (control `breaklog N`).
pub static BREAK_VERBOSE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Breakpoint hits logged only when an expression's value, masked, is one of the
/// values or in one of the ranges (control `breakwhen <expr> <mask> <v|lo-hi>,..`,
/// hex; `breakwhen -` logs every hit again): a message dispatcher's hits for some
/// message numbers. Others are counted, not logged.
pub struct BreakWhen {
    pub expr: String,
    pub mask: u64,
    pub ranges: Vec<(u64, u64)>,
}

pub static BREAK_WHEN: parking_lot::Mutex<Option<BreakWhen>> = parking_lot::Mutex::new(None);

pub fn parse_break_when(mut parts: std::str::SplitWhitespace) -> Result<Option<BreakWhen>, String> {
    let expr = parts.next().ok_or("breakwhen <expr> <mask> <v|lo-hi>,.. or -")?;
    if expr == "-" {
        return Ok(None);
    }
    let hex = |t: &str| u64::from_str_radix(t.trim().trim_start_matches("0x"), 16).map_err(|_| format!("'{t}' is not hex"));
    let mask = hex(parts.next().ok_or("no mask")?)?;
    let mut ranges = Vec::new();
    for t in parts.next().ok_or("no values")?.split(',').filter(|t| !t.is_empty()) {
        ranges.push(match t.split_once('-') {
            Some((a, b)) => (hex(a)?, hex(b)?),
            None => (hex(t)?, hex(t)?),
        });
    }
    Ok(Some(BreakWhen { expr: expr.to_string(), mask, ranges }))
}

/// A guest function call injected at a hook (`call` control: the title's own
/// debug functions, e.g. the console callback of `shadow_jumpToBoss`, have no
/// other way in). The first thread that executes the hook instruction calls
/// the function with the given integer arguments (System V: rdi, rsi, rdx,
/// rcx, r8, r9) on its own stack below the red zone, returning into an int3
/// on a trap page; there the call's result is logged, the hook's byte
/// restored and the thread's saved registers put back, so it executes the
/// hook instruction as if nothing happened. Other threads reaching the hook
/// meanwhile wait for that. Pick a hook that runs where the function may run
/// (a frame function's first instruction on the thread that owns the state).
struct InjectedCall {
    hook: u64,
    orig: u8,
    func: u64,
    args: [u64; 6],
    /// The calling thread and its registers at the hook, once running.
    running: Option<(u32, Box<CONTEXT>)>,
}

static INJECTED: parking_lot::Mutex<Option<InjectedCall>> = parking_lot::Mutex::new(None);
static TRAP_PAGE: OnceLock<u64> = OnceLock::new();

fn trap_page() -> u64 {
    *TRAP_PAGE.get_or_init(|| unsafe {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        let p = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
        std::ptr::write_bytes(p, 0xCC, 4096);
        p as u64
    })
}

/// Arms an injected call of `func` at `hook` (both absolute addresses; the
/// hook must start an instruction of `module_base`'s code).
pub fn request_call(hook: u64, func: u64, args: &[u64], module_base: u64) -> Result<(), String> {
    if args.len() > 6 {
        return Err("at most 6 arguments".into());
    }
    let mut g = INJECTED.lock();
    if g.is_some() {
        return Err("a call is already pending".into());
    }
    if BREAKPOINTS.lock().iter().any(|b| b.0 == hook && b.3) {
        return Err(format!("{hook:#x} is a breakpoint"));
    }
    let orig = unsafe { *(hook as *const u8) };
    if orig == 0xCC {
        return Err(format!("{hook:#x} already holds int3"));
    }
    let back = (hook - module_base).min(0x80) as usize;
    // SAFETY: the module's code is mapped from its base to past `hook`.
    let code = unsafe { std::slice::from_raw_parts((hook - back as u64) as *const u8, back + 16) };
    if !instruction_start(code, hook - back as u64, hook) {
        return Err(format!("{hook:#x} is not the start of an instruction"));
    }
    trap_page();
    let mut a = [0u64; 6];
    a[..args.len()].copy_from_slice(args);
    *g = Some(InjectedCall { hook, orig, func, args: a, running: None });
    unsafe { patch_code_byte(hook, 0xCC) };
    Ok(())
}

/// Whether an injected call is armed or running.
pub fn call_pending() -> bool {
    INJECTED.lock().is_some()
}

/// The injected call's part of the breakpoint handler (see `InjectedCall`).
unsafe fn handle_injected_call(ctx: &mut CONTEXT) -> bool {
    let rip = ctx.Rip;
    let trap = *TRAP_PAGE.get().unwrap_or(&0);
    let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let mut g = INJECTED.lock();
    let Some(c) = g.as_mut() else { return false };
    if trap != 0 && (rip == trap || rip == trap + 1) && c.running.as_ref().is_some_and(|r| r.0 == me) {
        // The function returned: log, restore the hook and the thread.
        let (_, saved) = c.running.take().unwrap();
        let (rax, func, hook, orig) = (ctx.Rax, c.func, c.hook, c.orig);
        let xmm0 = unsafe { ctx.Anonymous.FltSave.XmmRegisters[0].Low } as u32;
        *g = None;
        drop(g);
        unsafe { patch_code_byte(hook, orig) };
        *ctx = *saved;
        crate::log::write(
            crate::log::Level::Info,
            format_args!("injected call {} returned rax={rax:#x} xmm0={xmm0:#x} ({}) [{}]", describe(func), f32::from_bits(xmm0), crate::log::thread_name()),
        );
        return true;
    }
    if rip != c.hook && rip != c.hook + 1 {
        return false;
    }
    if c.running.is_some() {
        // Another thread at the hook during the call: wait for the hook's
        // byte to come back, then execute the instruction there.
        let hook = c.hook;
        drop(g);
        while INJECTED.lock().is_some() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        ctx.Rip = hook;
        return true;
    }
    // Start the call: the thread's state is kept to resume at the hook.
    ctx.Rip = c.hook;
    let saved = Box::new(*ctx);
    let mut sp = (ctx.Rsp - 0x400) & !0xF;
    sp -= 8;
    unsafe { *(sp as *mut u64) = trap };
    ctx.Rsp = sp;
    ctx.Rdi = c.args[0];
    ctx.Rsi = c.args[1];
    ctx.Rdx = c.args[2];
    ctx.Rcx = c.args[3];
    ctx.R8 = c.args[4];
    ctx.R9 = c.args[5];
    ctx.Rax = 0;
    ctx.Rip = c.func;
    ctx.EFlags &= !0x100;
    c.running = Some((me, saved));
    crate::log::write(crate::log::Level::Info, format_args!("injected call {} at {} [{}]", describe(c.func), describe(c.hook), crate::log::thread_name()));
    true
}

/// Installs a logging breakpoint at `addr`, which must be the first byte of
/// a guest instruction.
pub fn install_breakpoint(addr: u64, module_base: u64) -> Result<(), String> {
    {
        let mut bps = BREAKPOINTS.lock();
        if let Some(b) = bps.iter_mut().find(|b| b.0 == addr) {
            if b.3 {
                return Err(format!("{addr:#x}: already a breakpoint"));
            }
            b.3 = true;
            // (Counting anew: a hot getter's count from earlier uses would log
            // only at powers of two, and `actors.py find` waited 90 s in vain.)
            b.1 = 0;
            drop(bps);
            unsafe { patch_code_byte(addr, 0xCC) };
            return Ok(());
        }
    }
    let orig = unsafe { *(addr as *const u8) };
    if orig == 0xCC {
        return Err(format!("{addr:#x} already holds int3"));
    }
    let back = (addr - module_base).min(0x80) as usize;
    // SAFETY: the module's code is mapped from its base to past `addr`.
    let code = unsafe { std::slice::from_raw_parts((addr - back as u64) as *const u8, back + 16) };
    if !instruction_start(code, addr - back as u64, addr) {
        return Err(format!("{addr:#x} is not the start of an instruction (an int3 there would change the instruction instead of trapping)"));
    }
    BREAKPOINTS.lock().push((addr, 0, orig, true));
    unsafe { patch_code_byte(addr, 0xCC) };
    if unsafe { *(addr as *const u8) } != 0xCC {
        return Err("could not patch code".into());
    }
    Ok(())
}

/// Removes a breakpoint (its original byte is restored; the entry stays,
/// disabled). Returns its hit count.
pub fn remove_breakpoint(addr: u64) -> Result<u64, String> {
    let (orig, hits) = {
        let mut bps = BREAKPOINTS.lock();
        let b = bps.iter_mut().find(|b| b.0 == addr && b.3).ok_or_else(|| format!("{addr:#x}: no breakpoint"))?;
        b.3 = false;
        (b.2, b.1)
    };
    unsafe { patch_code_byte(addr, orig) };
    Ok(hits)
}

/// Whether `addr` starts an instruction in `code` (mapped at `base`): decoding
/// from several earlier points must land on it for most of them (x86
/// decoding resynchronizes within a few instructions).
pub fn instruction_start(code: &[u8], base: u64, addr: u64) -> bool {
    use iced_x86::{Decoder, DecoderOptions};
    let off = (addr - base) as usize;
    let backs: Vec<usize> = [0x80usize, 0x70, 0x61, 0x50].into_iter().filter(|&b| b <= off).collect();
    if backs.is_empty() {
        return true;
    }
    let hits = backs
        .iter()
        .filter(|&&b| {
            let mut d = Decoder::with_ip(64, &code[off - b..], addr - b as u64, DecoderOptions::NONE);
            while d.can_decode() && d.ip() < addr {
                let _ = d.decode();
            }
            d.ip() == addr
        })
        .count();
    hits * 4 >= backs.len() * 3
}

/// Evaluates a peek expression `base(+hex|*)*` against register values;
/// `*` loads a qword (when readable).
unsafe fn eval_peek(expr: &str, regs: &[(&str, u64)]) -> Option<u64> {
    let readable = |a: u64| -> bool {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(a as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            return false;
        }
        mbi.State == MEM_COMMIT && mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0 && mbi.Protect != 0 && a + 8 <= mbi.BaseAddress as u64 + mbi.RegionSize as u64
    };
    let base_end = expr.find(['+', '-', '*']).unwrap_or(expr.len());
    let base = &expr[..base_end];
    let mut v = regs.iter().find(|(n, _)| *n == base).map(|(_, v)| *v).or_else(|| u64::from_str_radix(base.trim_start_matches("0x"), 16).ok())?;
    let mut rest = &expr[base_end..];
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix('*') {
            if !readable(v & !7) {
                return None;
            }
            v = unsafe { *((v & !7) as *const u64) };
            rest = r;
        } else if let Some(r) = rest.strip_prefix('+') {
            let end = r.find(['+', '-', '*']).unwrap_or(r.len());
            v = v.wrapping_add(u64::from_str_radix(&r[..end], 16).ok()?);
            rest = &r[end..];
        } else if let Some(r) = rest.strip_prefix('-') {
            let end = r.find(['+', '-', '*']).unwrap_or(r.len());
            v = v.wrapping_sub(u64::from_str_radix(&r[..end], 16).ok()?);
            rest = &r[end..];
        } else {
            return None;
        }
    }
    Some(v)
}

unsafe fn handle_breakpoint(ctx: &mut CONTEXT) -> bool {
    unsafe {
        let rip = ctx.Rip;
        let hit = {
            let mut bps = BREAKPOINTS.lock();
            bps.iter_mut().find(|b| b.0 == rip || b.0 + 1 == rip).map(|b| {
                if b.3 {
                    b.1 += 1;
                }
                (b.0, b.1, b.2, b.3)
            })
        };
        let Some((bp, n, orig, enabled)) = hit else { return false };
        if !enabled {
            // Trapped just before its removal: run the restored instruction.
            ctx.Rip = bp;
            return true;
        }
        if *(bp as *const u8) != 0xCC && rip == bp {
            // Restored by another thread's step: just execute the instruction.
            return true;
        }
        if BREAK_SAVE.lock().is_some() {
            let regs = [
                ("rdi", ctx.Rdi),
                ("rsi", ctx.Rsi),
                ("rdx", ctx.Rdx),
                ("rcx", ctx.Rcx),
                ("r8", ctx.R8),
                ("r9", ctx.R9),
                ("r10", ctx.R10),
                ("r11", ctx.R11),
                ("rsp", ctx.Rsp),
                ("rax", ctx.Rax),
                ("rbx", ctx.Rbx),
                ("rbp", ctx.Rbp),
                ("r12", ctx.R12),
                ("r13", ctx.R13),
                ("r14", ctx.R14),
                ("r15", ctx.R15),
            ];
            break_save(bp, n, &regs);
        }
        if break_stats_enabled() {
            // Return address (meaningful at function entries) and rbp chain.
            let mut key = [0u64; 4];
            key[0] = *(ctx.Rsp as *const u64);
            let depth: usize = std::env::var("SOTC_BREAK_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(0).min(3);
            let mut fp = ctx.Rbp;
            for slot in key.iter_mut().skip(1).take(depth) {
                use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, VirtualQuery};
                let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                if fp < 0x1000 || fp & 7 != 0 || VirtualQuery(fp as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0 || mbi.State != MEM_COMMIT {
                    break;
                }
                *slot = *((fp + 8) as *const u64);
                fp = *(fp as *const u64);
            }
            *BREAK_STATS.lock().get_or_insert_with(Default::default).entry((bp, key)).or_insert(0) += 1;
        }
        let mut pass = true;
        if let Some(w) = BREAK_WHEN.lock().as_ref() {
            let regs = [
                ("rdi", ctx.Rdi),
                ("rsi", ctx.Rsi),
                ("rdx", ctx.Rdx),
                ("rcx", ctx.Rcx),
                ("r8", ctx.R8),
                ("r9", ctx.R9),
                ("rsp", ctx.Rsp),
                ("rax", ctx.Rax),
                ("rbx", ctx.Rbx),
                ("rbp", ctx.Rbp),
                ("r12", ctx.R12),
                ("r13", ctx.R13),
                ("r14", ctx.R14),
                ("r15", ctx.R15),
            ];
            let v = eval_peek(&w.expr, &regs).map(|v| v & w.mask);
            pass = v.is_some_and(|v| w.ranges.iter().any(|&(a, b)| (a..=b).contains(&v)));
        }
        let verbose = pass && BREAK_VERBOSE.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_sub(1)).is_ok();
        if pass && !break_stats_enabled() && (n <= 64 || n.is_power_of_two() || verbose) {
            let ret = *(ctx.Rsp as *const u64);
            // SOTC_BREAK_PEEK: comma-separated expressions logged with each hit.
            let mut extra = String::new();
            // SOTC_BREAK_DEPTH: caller frames (rbp chain) appended to each hit.
            let depth: usize = std::env::var("SOTC_BREAK_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            if depth > 0 {
                let mut bp_ = ctx.Rbp;
                extra.push_str(" chain");
                for _ in 0..depth {
                    if bp_ < 0x1000 || bp_ & 7 != 0 {
                        break;
                    }
                    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, VirtualQuery};
                    let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                    if VirtualQuery(bp_ as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0 || mbi.State != MEM_COMMIT {
                        break;
                    }
                    let r = *((bp_ + 8) as *const u64);
                    extra.push_str(&format!(" <{}", describe(r).replace("Shadow_Shipping", "")));
                    bp_ = *(bp_ as *const u64);
                }
            }
            if let Some(spec) = BREAK_PEEK.lock().clone().or_else(|| std::env::var("SOTC_BREAK_PEEK").ok()) {
                // (xmm0-3: their low float, as bits and value, `xmm0f` etc.)
                let xmm = |k: usize| ctx.Anonymous.FltSave.XmmRegisters[k].Low as u32 as u64;
                for k in 0..4 {
                    if spec.split(',').any(|e| e.trim() == format!("xmm{k}f")) {
                        extra.push_str(&format!(" xmm{k}={}", f32::from_bits(xmm(k) as u32)));
                    }
                }
                let regs = [
                    ("rdi", ctx.Rdi),
                    ("rsi", ctx.Rsi),
                    ("rdx", ctx.Rdx),
                    ("rcx", ctx.Rcx),
                    ("r8", ctx.R8),
                    ("r9", ctx.R9),
                    ("r10", ctx.R10),
                    ("r11", ctx.R11),
                    ("rsp", ctx.Rsp),
                    ("rax", ctx.Rax),
                    ("rbx", ctx.Rbx),
                    ("rbp", ctx.Rbp),
                    ("r12", ctx.R12),
                    ("r13", ctx.R13),
                    ("r14", ctx.R14),
                    ("r15", ctx.R15),
                ];
                for e in spec.split(',').map(str::trim).filter(|e| !e.is_empty() && !(e.starts_with("xmm") && e.ends_with('f'))) {
                    match eval_peek(e, &regs) {
                        Some(v) => extra.push_str(&format!(" {e}={v:#x}")),
                        None => extra.push_str(&format!(" {e}=?")),
                    }
                }
            }
            crate::log::write(
                crate::log::Level::Info,
                format_args!(
                    "break {} #{n}: rdi={:#x} rsi={:#x} rdx={:#x} rcx={:#x} r8={:#x} r9={:#x} ret {}{}",
                    describe(bp),
                    ctx.Rdi,
                    ctx.Rsi,
                    ctx.Rdx,
                    ctx.Rcx,
                    ctx.R8,
                    ctx.R9,
                    describe(ret),
                    extra
                ),
            );
        }
        if orig == 0x55 {
            // Emulate the replaced `push rbp`.
            ctx.Rsp -= 8;
            *(ctx.Rsp as *mut u64) = ctx.Rbp;
            ctx.Rip = bp + 1;
        } else {
            // Execute the original instruction with the trap flag set; the
            // single-step exception re-arms the breakpoint.
            patch_code_byte(bp, orig);
            ctx.Rip = bp;
            ctx.EFlags |= 0x100;
            REARM.with(|r| r.set(bp));
        }
        true
    }
}

/// Single-step after a non-`push rbp` breakpoint: re-arms it (unless it was
/// removed meanwhile).
unsafe fn handle_single_step(ctx: &mut CONTEXT) -> bool {
    let bp = REARM.with(|r| r.replace(0));
    if bp == 0 {
        return false;
    }
    let bps = BREAKPOINTS.lock();
    if bps.iter().any(|b| b.0 == bp && b.3) {
        unsafe { patch_code_byte(bp, 0xCC) };
    }
    drop(bps);
    ctx.EFlags &= !0x100;
    true
}

/// One of our own threads (a ring copy, a write-back) faulted on guest
/// memory no protection of ours claimed (`lazywb`, `cpuwatch` declined):
/// when the page is committed and its guest mapping allows the access, a
/// protection of ours there is stale -- the page is made accessible as the
/// mapping says and the access retried, logged with the page's state, the
/// mapping and the lazy write-back's view (an inconsistency to find; run
/// 20261027-114404 lost the process to a GPU-copy read of 0x1080217000).
/// False otherwise (the title's own inaccessible memory: passed on).
unsafe fn recover_host_fault(addr: u64, write: bool, rip: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, VirtualProtect, VirtualQuery};
    if !crate::mem::is_guest(addr, 1) {
        return false;
    }
    unsafe {
        let page = addr & !0xFFF;
        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        let q = VirtualQuery(page as _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>());
        // (The copies hold the map shared while they run: a recursive read,
        // never queued behind a writer.)
        let vma = crate::mem::MEM.try_read_recursive().and_then(|m| m.find(addr).map(|v| (v.start, v.end(), v.kind, v.prot)));
        let prot = vma.filter(|v| v.2 != crate::mem::VmaKind::Reserved).map(|v| crate::mem::win_prot(v.3));
        // (Readable: READONLY, READWRITE, WRITECOPY and their EXECUTE forms;
        // writable: READWRITE, WRITECOPY and theirs.)
        let allowed = prot.is_some_and(|p| p & if write { 0xCC } else { 0xEE } != 0);
        let mut old = 0u32;
        let ok = q != 0 && mbi.State == MEM_COMMIT && allowed && VirtualProtect(page as _, 0x1000, prot.unwrap_or(0), &mut old) != 0;
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 32 {
            crate::error!(
                "{} of guest {addr:#x} by {} [{}] faulted with no protection of ours claiming it: page state {:#x}, protection {:#x} (region {:#x}+{:#x}), mapping {}, lazy write-back {}; {}",
                if write { "a write" } else { "a read" },
                describe(rip),
                crate::log::thread_name(),
                mbi.State,
                mbi.Protect,
                mbi.BaseAddress as u64,
                mbi.RegionSize,
                match vma {
                    Some((s, e, k, p)) => format!("{s:#x}-{e:#x} {k:?} prot {p:#x}"),
                    None => "none (or the map held)".into(),
                },
                crate::gpu::lazywb::explain(addr),
                if ok { "made accessible, retried" } else { "passed on" }
            );
        }
        ok
    }
}

/// The access-violation logic for memory our protections guard (an access
/// `kind` 0 read, 1 write, 8 execute at `addr` by the instruction at `rip`):
/// armed cold blocks, lazy write-back ranges, the write-back probe, and the
/// red-zone probe's page. Whether it was claimed (the access can be retried).
/// Called by the vectored handler, and by the fault host's trampoline for
/// faults in title code (`faulthost.rs`: there off the title's red zone).
pub(crate) fn handle_guest_av(kind: u64, addr: u64, rip: u64) -> bool {
    let page = PROBE_PAGE.load(Ordering::SeqCst);
    if page != 0 && addr & !0xFFF == page {
        PROBE_FAULTS.fetch_add(1, Ordering::SeqCst);
        let mut old = 0u32;
        unsafe { windows_sys::Win32::System::Memory::VirtualProtect(page as _, 0x1000, windows_sys::Win32::System::Memory::PAGE_READWRITE, &mut old) };
        return true;
    }
    let tl = crate::gpu::timeline::mark();
    // (Armed cold blocks first: no system call. Lazy write-back ranges are
    // never armed - cpuwatch.rs, `lazywb::after_write`.)
    if kind == 1 && crate::gpu::cpuwatch::fault_armed(addr) {
        crate::gpu::timeline::end_long("fault", tl, 20, || "write to a cold block".into());
        return true;
    }
    if crate::gpu::lazywb::fault(addr, kind == 8, || format!("{} {} [{}]", if kind == 1 { "a write" } else { "a read" }, describe(rip), crate::log::thread_name())) {
        crate::gpu::timeline::end_long("fault", tl, 20, || "lazy write-back".into());
        return true;
    }
    if kind == 1 && crate::gpu::cpuwatch::fault(addr) {
        crate::gpu::timeline::end_long("fault", tl, 20, || "write watch".into());
        return true;
    }
    crate::gpu::wbprobe::fault(addr, kind == 1, rip, || format!("{} [{}]", describe(rip), crate::log::thread_name()))
}

unsafe extern "system" fn veh(info: *mut EXCEPTION_POINTERS) -> i32 {
    unsafe {
        let rec = &*(*info).ExceptionRecord;
        let code = rec.ExceptionCode as u32;
        if code == 0x80000003 && handle_injected_call(&mut *(*info).ContextRecord) {
            return -1;
        }
        if code == 0x80000003 && handle_breakpoint(&mut *(*info).ContextRecord) {
            return -1; // EXCEPTION_CONTINUE_EXECUTION
        }
        if code == 0x80000004 {
            let ctx = &mut *(*info).ContextRecord;
            // Hardware watch: Dr6.B0, or (should the context lack the debug
            // registers) any single step no other mechanism claims.
            let armed = HW_WATCH.load(Ordering::Relaxed) != 0;
            let hw = armed && ctx.Dr6 & 1 != 0;
            if hw {
                note_hw_watch(ctx);
                ctx.Dr6 = 0;
            }
            if finish_watch_step(ctx) || handle_single_step(ctx) {
                return -1;
            }
            if armed {
                if !hw {
                    note_hw_watch(ctx);
                }
                return -1;
            }
        }
        if code == 0xC000001D && crate::sse4a::handle_trap(&mut *(*info).ContextRecord) {
            return -1;
        }
        if code == 0xC0000005 && rec.NumberParameters >= 2 && rec.ExceptionInformation[0] == 1 && handle_watch_fault(&mut *(*info).ContextRecord, rec.ExceptionInformation[1] as u64) {
            return -1;
        }
        if code == 0xC0000005 && rec.NumberParameters >= 2 {
            let rip = (*(*info).ContextRecord).Rip;
            if (gnm::arena::START..gnm::arena::END).contains(&(rec.ExceptionInformation[1] as u64)) && crate::native::touched(rec.ExceptionInformation[1] as u64, rec.ExceptionInformation[0] == 1, describe(rip)) {
                return -1;
            }
            if crate::native::memory::touched(rec.ExceptionInformation[1] as u64) {
                return -1;
            }
            if handle_guest_av(rec.ExceptionInformation[0] as u64, rec.ExceptionInformation[1] as u64, rip) {
                return -1;
            }
            if rec.ExceptionInformation[0] != 8 && crate::thread::current().is_none() && recover_host_fault(rec.ExceptionInformation[1] as u64, rec.ExceptionInformation[0] == 1, rip) {
                return -1;
            }
        }
        let ctx = &*(*info).ContextRecord;
        let interesting = matches!(
            code,
            0xC0000005
                | 0xC000001D
                | 0xC0000096
                | 0xC0000094
                | 0xC0000095
                | 0x80000003
                | 0xC00000FD
                | 0xC000008C
                | 0xC000008E
                | 0xC0000090
                | 0xC0000409
        );
        if !interesting {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let rip = ctx.Rip;
        let host = host_image();
        let in_host = rip >= host.0 && rip < host.1;
        let stub = crate::loader::STUBS.try_lock().and_then(|s| s.describe(rip)).is_some();
        if !in_guest(rip) && !in_host && !stub {
            // Elsewhere (system or driver DLLs): passed on, but noted (a few
            // times) so a process that then dies leaves a trace.
            static NOTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if NOTED.fetch_add(1, Ordering::Relaxed) < 16 {
                use windows_sys::Win32::System::LibraryLoader::{GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW};
                let mut m = std::ptr::null_mut();
                let mut name = String::from("?");
                let mut base = 0u64;
                if GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, rip as *const u16, &mut m) != 0 {
                    let mut buf = [0u16; 260];
                    let n = GetModuleFileNameW(m, buf.as_mut_ptr(), buf.len() as u32) as usize;
                    name = String::from_utf16_lossy(&buf[..n]).rsplit('\\').next().unwrap_or("?").to_string();
                    base = m as u64;
                }
                let what = if code == 0xC0000005 && rec.NumberParameters >= 2 { format!(" ({} of {:#x})", if rec.ExceptionInformation[0] == 1 { "write" } else { "read" }, rec.ExceptionInformation[1]) } else { String::new() };
                crate::log::write(
                    crate::log::Level::Warn,
                    format_args!("first-chance exception {:#010x} at {name}+{:#x}{what} [{}] (passed on)", code, rip.wrapping_sub(base), crate::log::thread_name()),
                );
            }
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let me = windows_sys::Win32::System::Threading::GetCurrentThreadId();
        if IN_HANDLER.swap(true, Ordering::SeqCst) {
            if REPORTER.load(Ordering::SeqCst) == me {
                // A fault inside the report itself: stop immediately.
                windows_sys::Win32::System::Threading::TerminateProcess(
                    windows_sys::Win32::System::Threading::GetCurrentProcess(),
                    0xBB0F,
                );
            }
            // Another thread is already reporting a fatal fault: note this one
            // and park until that report terminates the process.
            crate::log::write(
                crate::log::Level::Error,
                format_args!("concurrent fatal fault {:#010x} at {} [{}]", code, describe(rip), crate::log::thread_name()),
            );
            loop {
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
        }
        REPORTER.store(me, Ordering::SeqCst);
        if break_stats_enabled() {
            dump_break_stats();
        }
        let mut r = String::new();
        use std::fmt::Write;
        let _ = writeln!(r, "FATAL {} ({:#010x}) at {} [{}]", code_name(code), code, describe(rip), crate::log::thread_name());
        if code == 0xC0000005 && rec.NumberParameters >= 2 {
            let kind = match rec.ExceptionInformation[0] {
                0 => "read",
                1 => "write",
                8 => "execute",
                _ => "?",
            };
            let addr = rec.ExceptionInformation[1] as u64;
            let _ = writeln!(r, "  {kind} of {:#x} ({})", addr, describe(addr));
        }
        let _ = writeln!(
            r,
            "  rax={:#018x} rbx={:#018x} rcx={:#018x} rdx={:#018x}\n  rsi={:#018x} rdi={:#018x} rbp={:#018x} rsp={:#018x}\n  r8 ={:#018x} r9 ={:#018x} r10={:#018x} r11={:#018x}\n  r12={:#018x} r13={:#018x} r14={:#018x} r15={:#018x} efl={:#x}",
            ctx.Rax, ctx.Rbx, ctx.Rcx, ctx.Rdx, ctx.Rsi, ctx.Rdi, ctx.Rbp, ctx.Rsp, ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12,
            ctx.R13, ctx.R14, ctx.R15, ctx.EFlags
        );
        // Memory at registers that point to readable memory (checked with
        // VirtualQuery: the handler must not take runtime locks).
        {
            use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_NOACCESS, PAGE_GUARD, VirtualQuery};
            let readable = |a: u64| -> bool {
                let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                if VirtualQuery(a as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
                    return false;
                }
                let end = mbi.BaseAddress as u64 + mbi.RegionSize as u64;
                mbi.State == MEM_COMMIT && mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0 && mbi.Protect != 0 && a + 64 <= end
            };
            let regs = [
                ("rax", ctx.Rax),
                ("rbx", ctx.Rbx),
                ("rcx", ctx.Rcx),
                ("rdx", ctx.Rdx),
                ("rsi", ctx.Rsi),
                ("rdi", ctx.Rdi),
                ("r8", ctx.R8),
                ("r9", ctx.R9),
                ("r10", ctx.R10),
                ("r11", ctx.R11),
                ("r12", ctx.R12),
                ("r13", ctx.R13),
                ("r14", ctx.R14),
                ("r15", ctx.R15),
            ];
            for (name, v) in regs {
                let a = v & !7;
                if crate::mem::is_guest(a, 64) && readable(a) {
                    let q: Vec<String> = (0..8).map(|i| format!("{:016x}", *((a + i * 8) as *const u64))).collect();
                    let _ = writeln!(r, "  [{name}] {a:#x}: {}", q.join(" "));
                }
            }
            // SOTC_CRASH_PEEK: comma-separated `base(+hex|*)*[:count]` expressions,
            // e.g. `rbx+b4c8*:8` (load the pointer at rbx+0xb4c8, dump 8 qwords).
            if let Ok(spec) = std::env::var("SOTC_CRASH_PEEK") {
                for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    let (expr, count) = match item.split_once(':') {
                        Some((e, c)) => (e, u64::from_str_radix(c, 16).unwrap_or(8).min(64)),
                        None => (item, 8),
                    };
                    let mut chars = expr;
                    let base_end = chars.find(['+', '*']).unwrap_or(chars.len());
                    let base = &chars[..base_end];
                    let mut v = regs.iter().find(|(n, _)| *n == base).map(|(_, v)| *v).or_else(|| u64::from_str_radix(base.trim_start_matches("0x"), 16).ok());
                    chars = &chars[base_end..];
                    while let (Some(cur), false) = (v, chars.is_empty()) {
                        if let Some(rest) = chars.strip_prefix('*') {
                            v = if readable(cur & !7) { Some(*((cur & !7) as *const u64)) } else { None };
                            chars = rest;
                        } else if let Some(rest) = chars.strip_prefix('+') {
                            let end = rest.find(['+', '*']).unwrap_or(rest.len());
                            v = u64::from_str_radix(&rest[..end], 16).ok().map(|o| cur.wrapping_add(o));
                            chars = &rest[end..];
                        } else {
                            v = None;
                        }
                    }
                    match v {
                        Some(a) if readable(a & !7) => {
                            let a = a & !7;
                            let q: Vec<String> = (0..count).map(|i| format!("{:016x}", *((a + i * 8) as *const u64))).collect();
                            let _ = writeln!(r, "  peek {item} = {a:#x}: {}", q.join(" "));
                        }
                        _ => {
                            let _ = writeln!(r, "  peek {item}: unreadable");
                        }
                    }
                }
            }
        }
        if code != 0xC00000FD {
            let mut lo = 0usize;
            let mut hi = 0usize;
            windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut lo, &mut hi);
            let (lo, hi) = (lo as u64, hi as u64);
            // Frame-pointer chain. With the usual prologue (push rbp; mov
            // rbp, rsp; push r15 .. rbx) the five qwords below a frame's rbp
            // are the register values of the function it returns into
            // (r15, r14, r13, r12, rbx): the objects the callers worked on,
            // dumped for the first frames.
            let _ = writeln!(r, "  backtrace (rbp chain; 'saved': the 5 qwords below each rbp):");
            let readable = |a: u64| -> bool {
                use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
                let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                if VirtualQuery(a as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
                    return false;
                }
                let end = mbi.BaseAddress as u64 + mbi.RegionSize as u64;
                mbi.State == MEM_COMMIT && mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0 && mbi.Protect != 0 && a + 128 <= end
            };
            let mut bp = ctx.Rbp;
            for i in 0..32 {
                if bp < lo || bp + 16 > hi || bp & 7 != 0 {
                    break;
                }
                let ret = *((bp + 8) as *const u64);
                let _ = writeln!(r, "    #{i:<2} {}", describe(ret));
                if i < 6 && bp >= lo + 0x28 {
                    let saved: Vec<u64> = (1..=5).map(|k| *((bp - 8 * k) as *const u64)).collect();
                    let s: Vec<String> = saved.iter().map(|v| format!("{v:#x}")).collect();
                    let _ = writeln!(r, "        saved {}", s.join(" "));
                    for v in saved {
                        let a = v & !7;
                        if i < 4 && crate::mem::is_guest(a, 128) && readable(a) {
                            let q: Vec<String> = (0..16).map(|k| format!("{:016x}", *((a + k * 8) as *const u64))).collect();
                            let _ = writeln!(r, "        [{a:#x}] {}", q.join(" "));
                        }
                    }
                }
                bp = *(bp as *const u64);
            }
            // Stack words that point into guest code.
            let _ = writeln!(r, "  stack scan (guest return candidates):");
            let mut sp = ctx.Rsp & !7;
            let mut n = 0;
            while sp + 8 <= hi && n < 24 && sp < ctx.Rsp + 0x2000 {
                let v = *(sp as *const u64);
                if in_guest(v) {
                    let _ = writeln!(r, "    [rsp+{:#06x}] {}", sp - ctx.Rsp, describe(v));
                    n += 1;
                }
                sp += 8;
            }
        }
        crate::fatal_report(&r);
        crate::fatal_exit(sotc_config::exit::CRASH, "fatal exception");
    }
}

#[cfg(test)]
mod tests {
    use super::instruction_start;

    /// The hazard of handling a guest thread's fault inside the process:
    /// Windows builds the handler's exception frame below the faulting stack
    /// pointer, on some machines over the 128 bytes a System V leaf function
    /// may keep values in (`red_zone_check`). Reports where the frame lands
    /// here; the faults must be handled and the frame found.
    #[test]
    fn in_process_fault_frames_below_the_stack_pointer() {
        let (faults, mask, near, count) = super::probe_faults(200);
        eprintln!("red zone: {faults} faults handled; red-zone slots changed {mask:#06x}; the frame's nearest write {near} bytes below the stack pointer, {count} qwords in 2 KiB");
        assert_eq!(faults, 200);
        assert!(near > 0 && count > 0, "no exception frame found below the stack pointer");
        // The same with 8 threads busy meanwhile (another port saw
        // more slots change so: -0x10..-0x80 against -0x30..-0x80).
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let busy: Vec<_> = (0..8)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut x = 0u64;
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
                    }
                })
            })
            .collect();
        let (faults, mask, near, count) = super::probe_faults(2000);
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        for t in busy {
            let _ = t.join();
        }
        eprintln!("red zone, 8 threads busy: {faults} faults handled; red-zone slots changed {mask:#06x}; the frame's nearest write {near} bytes below the stack pointer, {count} qwords in 2 KiB");
        assert_eq!(faults, 2000);
    }

    #[test]
    fn breakpoints_only_at_instruction_starts() {
        // 16 x `mov qword ptr [rbp-38h], 0` (8 bytes), then
        // `mov dword ptr [rbp-48h], 3D088889h` (whose disp8 byte 0xB8 starts
        // `mov eax, imm32` when decoded on its own), `mov rax, [r13+0C8h]`.
        let mut code = Vec::new();
        for _ in 0..16 {
            code.extend([0x48, 0xC7, 0x45, 0xC8, 0, 0, 0, 0]);
        }
        let site = code.len() as u64;
        code.extend([0xC7, 0x45, 0xB8, 0x89, 0x88, 0x08, 0x3D]);
        code.extend([0x49, 0x8B, 0x85, 0xC8, 0, 0, 0]);
        code.extend([0xC3; 16]);
        let base = 0x8_0000_0000u64;
        assert!(instruction_start(&code, base, base + site));
        assert!(instruction_start(&code, base, base + site + 7));
        assert!(!instruction_start(&code, base, base + site + 1));
        assert!(!instruction_start(&code, base, base + site + 2));
        // Too close to the start of the code to check: allowed.
        assert!(instruction_start(&code, base, base + 0x10));
    }
}
