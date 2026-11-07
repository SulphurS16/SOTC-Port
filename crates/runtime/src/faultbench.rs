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
