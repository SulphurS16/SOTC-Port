//! `sotc --fault-bench [MiB] [rounds]`: what the first touch of freshly
//! committed memory costs per page -- the demand-zero faults the title takes
//! when it fills memory it just mapped (streaming at riding speed: ~10,000
//! faults a second, 17,000-55,000 in each hitch window, run 20261107-204557)
//! -- page by page, against populating each commit in one kernel call
//! (`VirtualLock` then `VirtualUnlock`), in a `MEM_WRITE_WATCH` reservation
//! like the guest's and in a plain one. Standalone: no game, no GPU.

use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualLock, VirtualUnlock, SetProcessWorkingSetSizeEx, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessWorkingSetSize};

const MEM_WRITE_WATCH: u32 = 0x0020_0000;
const PAGE: usize = 4096;

fn faults() -> u64 {
    let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PageFaultCount as u64
}

fn touch(base: *mut u8, size: usize) {
    let mut p = 0;
    while p < size {
        unsafe { std::ptr::write_volatile(base.add(p), 1u8) };
        p += PAGE;
    }
}

pub fn run(args: &[String]) -> i32 {
    let mib: usize = args.first().and_then(|a| a.parse().ok()).unwrap_or(64);
    let rounds: usize = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(5);
    let size = mib << 20;
    let pages = (size / PAGE) as f64;
    let proc = unsafe { GetCurrentProcess() };
    let (mut lo, mut hi) = (0usize, 0usize);
    unsafe { GetProcessWorkingSetSize(proc, &mut lo, &mut hi) };
    // (VirtualLock locks into the working set: its minimum must hold the
    // range. A setting of this process only, gone when it exits.)
    let ok = unsafe { SetProcessWorkingSetSizeEx(proc, lo + size + (16 << 20), hi.max(lo + size + (64 << 20)), 0) } != 0;
    println!("fault bench: {mib} MiB a commit, {rounds} rounds; working set {lo:#x}..{hi:#x}, raised for VirtualLock: {ok}");
    for ww in [true, false] {
        let flags = MEM_RESERVE | if ww { MEM_WRITE_WATCH } else { 0 };
        let base = unsafe { VirtualAlloc(std::ptr::null(), size, flags, PAGE_NOACCESS) } as *mut u8;
        if base.is_null() {
            println!("reservation failed");
            return 1;
        }
        let (mut a_us, mut a_f, mut b_us, mut b_t_us, mut b_f, mut locked) = (0f64, 0u64, 0f64, 0f64, 0u64, 0usize);
        for _ in 0..rounds {
            // A: page by page, as the title's first writes take them.
            unsafe { VirtualAlloc(base as _, size, MEM_COMMIT, PAGE_READWRITE) };
            let (f0, t0) = (faults(), std::time::Instant::now());
            touch(base, size);
            a_us += t0.elapsed().as_secs_f64() * 1e6;
            a_f += faults() - f0;
            unsafe { VirtualFree(base as _, size, MEM_DECOMMIT) };
            // B: one populate per commit, then the same writes.
            unsafe { VirtualAlloc(base as _, size, MEM_COMMIT, PAGE_READWRITE) };
            let (f0, t0) = (faults(), std::time::Instant::now());
            let l = unsafe { VirtualLock(base as _, size) } != 0;
            if l {
                unsafe { VirtualUnlock(base as _, size) };
                locked += 1;
            }
            b_us += t0.elapsed().as_secs_f64() * 1e6;
            let t1 = std::time::Instant::now();
            touch(base, size);
            b_t_us += t1.elapsed().as_secs_f64() * 1e6;
            b_f += faults() - f0;
            unsafe { VirtualFree(base as _, size, MEM_DECOMMIT) };
        }
        // C: pages already present, each round the write watch reset and
        // every page written again -- what the title's (and our write-backs')
        // writes cost after each of our harvests resets the watch. Counted
        // three ways: time, the process's page faults, the working-set
        // watch's entries (a census by that watch, tried 2026-11-12 and
        // removed, had it return ~660 entries a call in play with no fault
        // counted, run 20261112-153833: not a fault record here).
        {
            use windows_sys::Win32::System::Memory::ResetWriteWatch;
            use windows_sys::Win32::System::ProcessStatus::{GetWsChangesEx, InitializeProcessForWsWatch, PSAPI_WS_WATCH_INFORMATION_EX};
            static WS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let ws = *WS.get_or_init(|| unsafe { InitializeProcessForWsWatch(proc) } != 0);
            let mut wbuf: Vec<PSAPI_WS_WATCH_INFORMATION_EX> = vec![unsafe { std::mem::zeroed() }; 1 << 16];
            let mut ws_entries = |wbuf: &mut Vec<PSAPI_WS_WATCH_INFORMATION_EX>| -> u64 {
                let mut cb = (wbuf.len() * std::mem::size_of::<PSAPI_WS_WATCH_INFORMATION_EX>()) as u32;
                if unsafe { GetWsChangesEx(proc, wbuf.as_mut_ptr(), &mut cb) } == 0 {
                    return 0;
                }
                let n = wbuf.iter().take_while(|e| !e.BasicInfo.FaultingPc.is_null()).count();
                for e in wbuf.iter_mut().take(n) {
                    *e = unsafe { std::mem::zeroed() };
                }
                n as u64
            };
            unsafe { VirtualAlloc(base as _, size, MEM_COMMIT, PAGE_READWRITE) };
            touch(base, size);
            ws_entries(&mut wbuf);
            let (mut c_us, mut c_f, mut c_ws) = (0f64, 0u64, 0u64);
            for _ in 0..rounds {
                if ww {
                    unsafe { ResetWriteWatch(base as _, size) };
                }
                ws_entries(&mut wbuf);
                let (f0, t0) = (faults(), std::time::Instant::now());
                touch(base, size);
                c_us += t0.elapsed().as_secs_f64() * 1e6;
                c_f += faults() - f0;
                c_ws += if ws { ws_entries(&mut wbuf) } else { 0 };
            }
            unsafe { VirtualFree(base as _, size, MEM_DECOMMIT) };
            let n = rounds as f64;
            println!(
                "{}: present pages written again{} {:.3} us a page ({:.3} faults a page; working-set watch {:.3} entries a page{})",
                if ww { "MEM_WRITE_WATCH reservation" } else { "plain reservation" },
                if ww { " after ResetWriteWatch" } else { "" },
                c_us / n / pages,
                c_f as f64 / n / pages,
                c_ws as f64 / n / pages,
                if ws { "" } else { ", the watch not started" }
            );
        }
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
        let n = rounds as f64;
        println!(
            "{}: page by page {:.3} us a page ({:.2} faults a page); VirtualLock+Unlock {:.3} us a page ({locked} of {rounds} locked), then the writes {:.3} us a page ({:.2} faults a page in all)",
            if ww { "MEM_WRITE_WATCH reservation" } else { "plain reservation" },
            a_us / n / pages,
            a_f as f64 / n / pages,
            b_us / n / pages,
            b_t_us / n / pages,
            b_f as f64 / n / pages
        );
    }
    0
}

/// `sotc --ww-bench [seconds]`: a 64 KiB write-watch query's latency (with
/// reset, a few pages written before each) alone, then while another thread
/// commits, touches and decommits 16 MiB ranges of its own write-watch
/// reservation -- the title's unmaps while riding, when the graphics
/// thread's small queries took 4-8.6 ms (LOG 2026-11-08 morning). Standalone.
pub fn ww_bench(args: &[String]) -> i32 {
    use std::sync::atomic::{AtomicBool, Ordering};
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let secs: f64 = args.first().and_then(|a| a.parse().ok()).unwrap_or(4.0);
    const Q: usize = 64 << 10;
    const BIG: usize = 16 << 20;
    let q = unsafe { VirtualAlloc(std::ptr::null(), Q, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as *mut u8;
    let big = unsafe { VirtualAlloc(std::ptr::null(), BIG * 8, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_NOACCESS) } as usize;
    if q.is_null() || big == 0 {
        println!("reservation failed");
        return 1;
    }
    let measure = |label: &str| {
        let mut lat: Vec<f64> = Vec::new();
        let mut buf = vec![std::ptr::null_mut::<core::ffi::c_void>(); Q / PAGE];
        let t_end = std::time::Instant::now() + std::time::Duration::from_secs_f64(secs);
        while std::time::Instant::now() < t_end {
            for k in 0..4 {
                unsafe { std::ptr::write_volatile(q.add(k * 3 * PAGE), 1u8) };
            }
            let mut count = buf.len();
            let mut gran = 0u32;
            let t0 = std::time::Instant::now();
            unsafe { GetWriteWatch(1, q as _, Q, buf.as_mut_ptr(), &mut count, &mut gran) };
            lat.push(t0.elapsed().as_secs_f64() * 1e6);
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pct = |p: f64| lat[((lat.len() - 1) as f64 * p) as usize];
        let over = |us: f64| lat.iter().filter(|&&v| v >= us).count();
        println!("{label}: {} queries; us p50 {:.1} p99 {:.1} max {:.0}; 1 ms+ {}, 4 ms+ {}", lat.len(), pct(0.5), pct(0.99), lat[lat.len() - 1], over(1000.0), over(4000.0));
    };
    measure("alone");
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let s2 = stop.clone();
    let h = std::thread::spawn(move || {
        let mut i = 0usize;
        let mut decommits = 0u64;
        let mut ns = 0u128;
        while !s2.load(Ordering::Relaxed) {
            let a = big + (i % 8) * BIG;
            unsafe { VirtualAlloc(a as _, BIG, MEM_COMMIT, PAGE_READWRITE) };
            touch(a as *mut u8, BIG);
            let t0 = std::time::Instant::now();
            unsafe { VirtualFree(a as _, BIG, MEM_DECOMMIT) };
            ns += t0.elapsed().as_nanos();
            decommits += 1;
            i += 1;
        }
        (decommits, ns)
    });
    measure("with 16 MiB commit-touch-decommit cycles beside");
    stop.store(true, Ordering::Relaxed);
    let (n, ns) = h.join().unwrap_or((0, 0));
    println!("the other thread: {n} decommits of 16 MiB, {:.2} ms each", ns as f64 / n.max(1) as f64 / 1e6);
    unsafe {
        VirtualFree(q as _, 0, MEM_RELEASE);
        VirtualFree(big as _, 0, MEM_RELEASE);
    }
    0
}
