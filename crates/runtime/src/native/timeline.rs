//! What every thread of the game does, moment by moment, over a few frames: `native timeline [ms]` writes timeline.txt into the
//! run's folder, `tools/run/timeline.py` reads it. The threads are stopped for an instant each, round after round; marks from
//! the renderer (hand-overs, the card done with them) come between. `native jobs [ms]` stops nobody and only writes down when
//! each job of the engine began, waited and ended (jobs.txt, `tools/run/jobs.py`).

use super::patch::{own, rd};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::time::{Duration, Instant};

static ON: AtomicBool = AtomicBool::new(false);
static MARKS: Mutex<Vec<(Instant, &'static str, u64, u32)>> = Mutex::new(Vec::new());

own! {
    job(also): 0x39800, fn(u64, u64), job;
    suspend(also): 0x37500, fn(u64, u64, u64, u32), suspend;
}
/// A worker runs a job (or goes on with one that waited).
extern "sysv64" fn job(scheduler: u64, job: u64) {
    if ON.load(Relaxed) {
        // SAFETY: the engine's job: a method or a function, by what its own code looks at.
        let f = unsafe {
            let m: u64 = rd(job + 0x10);
            let base = super::patch::base();
            if rd::<u64>(job + 0x118) != 0 {
                0
            } else if m != 0 || rd::<u64>(job + 8) != 0 {
                m - base
            } else if rd::<u64>(job + 0x30) == base + 0xd1b00 {
                // (Wraps a function: the render jobs and others.)
                rd::<u64>(rd::<u64>(job + 0x28) + rd::<u64>(job + 0x38) + 0x18) - base
            } else {
                rd::<u64>(job + 0x30) - base
            }
        };
        mark("job", f);
    }
    if let Some(f) = own::job() {
        f(scheduler, job);
    }
    mark("end", 0);
}
/// A job waits for a counter; it may go on in another thread.
extern "sysv64" fn suspend(scheduler: u64, counter: u64, value: u64, how: u32) {
    mark("wait", counter);
    if let Some(f) = own::suspend() {
        f(scheduler, counter, value, how);
    }
    mark("goes on", counter);
}

/// Notes that something happened, where a timeline is being taken.
#[inline]
pub fn mark(what: &'static str, value: u64) {
    if ON.load(Relaxed) {
        // SAFETY: plain query.
        let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        MARKS.lock().push((Instant::now(), what, value, thread));
    }
}

/// A thread stopped for an instant: when, which, where, in which of our functions, the game's return addresses on its stack.
struct Sample {
    at: u32,
    thread: u8,
    rip: u64,
    call: u64,
    callers: [u32; CALLERS],
}
const CALLERS: usize = 10;
const STACK: usize = 4096;

/// Tells when the card is done with each hand-over, while a timeline is taken.
fn watch_card() {
    let g = super::core().g;
    let mut n = g.finished() + 1;
    while ON.load(Relaxed) {
        if n < g.next_submission() {
            if !g.wait(n) {
                return;
            }
            mark("card done with", n);
            n += 1;
        } else {
            std::thread::yield_now();
        }
    }
}

pub fn take(ms: u64, jobs: bool) {
    if ON.swap(true, Relaxed) {
        return;
    }
    std::thread::Builder::new().name("timeline card".into()).spawn(watch_card).ok();
    std::thread::Builder::new().name("timeline".into()).spawn(move || if jobs { write_jobs(ms) } else { sample(ms) }).ok();
}

fn write_jobs(ms: u64) {
    let start = Instant::now();
    std::thread::sleep(Duration::from_millis(ms));
    ON.store(false, Relaxed);
    let mut s: String = crate::thread::guest_threads().iter().map(|t| format!("T {} {}\n", t.1, t.0)).collect();
    for (at, what, v, thread) in std::mem::take(&mut *MARKS.lock()) {
        use std::fmt::Write;
        writeln!(s, "{} {thread} {v:x} {what}", at.saturating_duration_since(start).as_nanos() / 100).ok();
    }
    if let Some(d) = crate::run_dir() {
        std::fs::write(d.join("jobs.txt"), s).ok();
        crate::info!("native: jobs.txt is written");
    }
}

fn sample(ms: u64) {
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, GetThreadContext, ReadProcessMemory};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_SUSPEND_RESUME};
    #[repr(C, align(16))]
    struct Ctx(CONTEXT);
    let threads = crate::thread::guest_threads();
    let handles: Vec<_> = threads.iter().map(|t| unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, 0, t.1) }).collect();
    let base = super::patch::base();
    let code = base..base + 0x159_0000;
    // (Nothing is allocated while a thread is stopped: it may hold the heap.)
    let mut out: Vec<Sample> = Vec::with_capacity(1 << 20);
    let mut stack = vec![0u64; STACK / 8];
    let start = Instant::now();
    let end = start + Duration::from_millis(ms);
    while Instant::now() < end && out.len() + handles.len() < out.capacity() {
        for (k, h) in handles.iter().enumerate() {
            if h.is_null() {
                continue;
            }
            // SAFETY: a thread of this process, stopped and started again at once; its stack is read with a call that fails
            // where there is no memory.
            unsafe {
                let mut c: Ctx = std::mem::zeroed();
                c.0.ContextFlags = 0x0010_0003;
                if SuspendThread(*h) == u32::MAX {
                    continue;
                }
                let ok = GetThreadContext(*h, &mut c.0) != 0;
                let call = threads[k].2.load(Relaxed);
                let at = start.elapsed().as_micros() as u32;
                // (Less where the stack ends sooner.)
                let mut got = 0usize;
                for n in [STACK, 1024, 256] {
                    if ReadProcessMemory(GetCurrentProcess(), c.0.Rsp as _, stack.as_mut_ptr() as _, n, &mut got) != 0 {
                        break;
                    }
                    got = 0;
                }
                ResumeThread(*h);
                if !ok {
                    continue;
                }
                let mut callers = [0u32; CALLERS];
                let mut n = 0;
                for &v in &stack[..got / 8] {
                    // (A word that lies behind a call.)
                    if code.contains(&v) && v > base + 8 && n < CALLERS {
                        let b = std::slice::from_raw_parts((v - 7) as *const u8, 7);
                        if b[2] == 0xE8 || b[5] == 0xFF || b[4] == 0xFF || b[1] == 0xFF || b[0] == 0x41 && b[1] == 0xFF || b[3] == 0x41 && b[4] == 0xFF {
                            callers[n] = (v - base) as u32;
                            n += 1;
                        }
                    }
                }
                out.push(Sample { at, thread: k as u8, rip: c.0.Rip, call, callers });
            }
        }
    }
    ON.store(false, Relaxed);
    for h in handles {
        if !h.is_null() {
            unsafe { windows_sys::Win32::Foundation::CloseHandle(h) };
        }
    }
    let mut s = String::new();
    use std::fmt::Write;
    for (k, t) in threads.iter().enumerate() {
        writeln!(s, "T {k} {}", t.0).ok();
    }
    for (at, what, v, _) in std::mem::take(&mut *MARKS.lock()) {
        writeln!(s, "M {} {what} {v}", at.saturating_duration_since(start).as_micros()).ok();
    }
    for x in &out {
        let here = if code.contains(&x.rip) { format!("{:x}", x.rip - base) } else { "-".into() };
        // SAFETY: the name of one of our functions, static.
        let call = if x.call == 0 { "-" } else { unsafe { *(x.call as *const &'static str) } };
        write!(s, "S {} {} {here} {call}", x.at, x.thread).ok();
        for c in x.callers.iter().take_while(|c| **c != 0) {
            write!(s, " {c:x}").ok();
        }
        s.push('\n');
    }
    if let Some(d) = crate::run_dir() {
        std::fs::write(d.join("timeline.txt"), s).ok();
        crate::info!("native: {} samples in timeline.txt", out.len());
    }
}
