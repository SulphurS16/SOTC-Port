//! libSceFiber: user-mode fibers (cooperative contexts with their own stacks).
//!
//! A switch saves the callee-saved registers, MXCSR and the x87 control word on the
//! current stack, records the stack pointer and the TEB stack bounds in the outgoing
//! context, installs the incoming context's bounds (as Windows' own fibers do, so the
//! OS exception dispatcher accepts frames on fiber stacks and grows them) and resumes
//! it. A fiber that has never run starts in `sotc_fiber_start`, which calls its guest
//! entry with (argOnInitialize, argOnRun); an entry must not return (fatal, as on
//! hardware).
//!
//! Stacks: a fiber runs on a stack of its own (`tune fiber_stacks`, default), the
//! title's context size committed plus slack, 1 MiB more reserved and committed as
//! it grows, not on the title's context. Our HLE functions and the exception
//! dispatch for the renderer's page faults (lazy write-backs, watched blocks) run on
//! whatever stack the title is on; the title sizes its job fibers for its own code
//! (16 KiB), and one overflowed (run 20261024-140538). The title reads its contexts'
//! addresses and sizes only to name its fibers (sceFiberGetInfo: still its own).
//!
//! The SceFiber object (256 bytes, title-allocated) holds this module's state:
//! signatures, state, entry, arguments, context range, name, saved context, flags,
//! the stack of its own.

use crate::hle::{Registry, cstr};
use crate::{reg, sysv};
use std::cell::UnsafeCell;

const ERR_NULL: i32 = 0x8059_0001u32 as i32;
const ERR_ALIGNMENT: i32 = 0x8059_0002u32 as i32;
const ERR_RANGE: i32 = 0x8059_0003u32 as i32;
const ERR_INVALID: i32 = 0x8059_0004u32 as i32;
const ERR_PERMISSION: i32 = 0x8059_0005u32 as i32;
const ERR_STATE: i32 = 0x8059_0006u32 as i32;

const SIG0: u32 = 0xDEF1_649C;
const SIG1: u32 = 0xB375_92A0;
const OPT_SIG: u32 = 0xBB40_E64D;
const STACK_SIG: u64 = 0x7149_F2CA_7149_F2CA;
const CONTEXT_MIN: u64 = 512;
const FLAG_SET_FPU_REGS: u32 = 0x100;

const STATE_RUN: u32 = 1;
const STATE_IDLE: u32 = 2;
const STATE_TERMINATED: u32 = 3;

/// Saved execution context: stack pointer and the TEB stack bounds (base,
/// committed limit, reservation start: what the kernel grows a stack by).
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Ctx {
    rsp: u64,
    stack_base: u64,
    stack_limit: u64,
    dealloc: u64,
}

#[repr(C)]
struct Fiber {
    sig0: u32,
    state: u32,
    entry: u64,
    arg_init: u64,
    addr_context: u64,
    size_context: u64,
    name: [u8; 32],
    ctx: Ctx,
    flags: u32,
    started: u32,
    /// The stack of its own: reservation start and size (0: none).
    host_base: u64,
    host_size: u64,
    sig1: u32,
}
const _: () = assert!(std::mem::size_of::<Fiber>() <= 256);

/// Reserved for a fiber's own stack beyond the title's context size.
const HOST_EXTRA: u64 = 1 << 20;
/// Committed beyond the title's context size at the start (the title's
/// functions need not probe their frames: its size is committed whole).
const HOST_SLACK: u64 = 64 << 10;

/// Per-thread fiber state.
#[derive(Default)]
struct ThreadFibers {
    current: u64,
    thread_ctx: Ctx,
    /// argOnRunTo of the latest Run/Switch (read by the resumed side).
    arg_run_to: u64,
    /// argOnReturn of the latest ReturnToThread.
    arg_return: u64,
}

thread_local! {
    static TF: UnsafeCell<ThreadFibers> = UnsafeCell::new(ThreadFibers::default());
}

/// Every fiber object initialized (for the `fibers` report).
static ALL: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());

/// Debug (`fibers` control): each live fiber's name and state, and for an
/// idle one the guest return addresses on its saved stack (values just
/// after a call instruction into a loaded module), innermost first -- where
/// a suspended script or job waits.
pub fn report() -> String {
    let fibers = ALL.lock().clone();
    let mut s = format!("{} fibers:", fibers.len());
    for f in fibers {
        let f = f as *const Fiber;
        unsafe {
            if valid(f).is_err() {
                continue;
            }
            let state = match (*f).state {
                STATE_RUN => "running",
                STATE_IDLE => "idle",
                STATE_TERMINATED => "terminated",
                _ => "?",
            };
            s.push_str(&format!("\n  {f:p} '{}' {state}", name_of(f)));
            if (*f).state != STATE_IDLE || (*f).started == 0 {
                continue;
            }
            let (lo, hi) = ((*f).ctx.rsp, (*f).ctx.stack_base.min((*f).ctx.rsp + 0x10000));
            let mut frames = Vec::new();
            let mut p = lo & !7;
            while p + 8 <= hi && frames.len() < 24 {
                let v = *(p as *const u64);
                if crate::loader::module_at(v).is_some() && after_call(v) {
                    frames.push(crate::loader::describe_addr(v).replace("Shadow_Shipping", ""));
                }
                p += 8;
            }
            s.push_str(&format!(": {}", frames.join(" < ")));
        }
    }
    s
}

/// Whether the bytes before `ret` end with a call instruction (E8 rel32, or
/// FF /2 through a register or memory operand).
unsafe fn after_call(ret: u64) -> bool {
    unsafe {
        let b = |k: u64| *((ret - k) as *const u8);
        b(5) == 0xE8 || (b(2) == 0xFF && (b(1) & 0x38) == 0x10) || (b(3) == 0xFF && (b(2) & 0x38) == 0x10) || (b(6) == 0xFF && (b(5) & 0x38) == 0x10) || (b(7) == 0xFF && (b(6) & 0x38) == 0x10)
    }
}

fn tf() -> *mut ThreadFibers {
    TF.with(|t| t.get())
}

std::arch::global_asm!(
    ".globl sotc_fiber_swap",
    "sotc_fiber_swap:", // rdi = outgoing Ctx*, rsi = incoming Ctx* (sysv64)
    "push rbp",
    "push rbx",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "sub rsp, 8",
    "stmxcsr [rsp]",
    "fnstcw [rsp+4]",
    "mov [rdi], rsp",
    "mov rax, gs:[8]",
    "mov [rdi+8], rax",
    "mov rax, gs:[16]",
    "mov [rdi+16], rax",
    "mov rax, gs:[0x1478]", // TEB DeallocationStack
    "mov [rdi+24], rax",
    "mov rax, [rsi+8]",
    "mov gs:[8], rax",
    "mov rax, [rsi+16]",
    "mov gs:[16], rax",
    "mov rax, [rsi+24]",
    "mov gs:[0x1478], rax",
    "mov rsp, [rsi]",
    "ldmxcsr [rsp]",
    "fldcw [rsp+4]",
    "add rsp, 8",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbx",
    "pop rbp",
    "ret",
    ".globl sotc_fiber_start",
    "sotc_fiber_start:",
    "xor ebp, ebp",
    "push rbp",
    "call {main}",
    "ud2",
    main = sym fiber_main,
);

unsafe extern "sysv64" {
    fn sotc_fiber_swap(out: *mut Ctx, inc: *const Ctx);
    fn sotc_fiber_start();
}

/// Entry of a fiber that runs for the first time (on its own stack).
extern "sysv64" fn fiber_main() -> ! {
    let t = tf();
    let (entry, arg_init, arg_run, f) = unsafe {
        let f = (*t).current as *mut Fiber;
        ((*f).entry, (*f).arg_init, (*t).arg_run_to, f)
    };
    unsafe { crate::hle::call_guest(entry, &[arg_init, arg_run]) };
    let name = unsafe { name_of(f) };
    crate::error!("fiber '{name}' returned from its entry {}: fibers must switch away instead", crate::loader::describe_addr(entry));
    crate::fatal_exit(3, "fiber entry returned");
}

unsafe fn name_of(f: *const Fiber) -> String {
    let n = unsafe { &(*f).name };
    String::from_utf8_lossy(&n[..n.iter().position(|&c| c == 0).unwrap_or(32)]).into_owned()
}

unsafe fn valid(f: *const Fiber) -> Result<(), i32> {
    if f.is_null() {
        return Err(ERR_NULL);
    }
    if f as u64 & 7 != 0 {
        return Err(ERR_ALIGNMENT);
    }
    unsafe {
        if (*f).sig0 != SIG0 || (*f).sig1 != SIG1 {
            return Err(ERR_INVALID);
        }
    }
    Ok(())
}

/// Reserves a stack for a fiber whose title context is `size` bytes: the
/// size plus `HOST_SLACK` committed, a guard page below, `HOST_EXTRA` more
/// reserved to grow into (the kernel grows it as it does thread stacks: the
/// TEB's bounds follow the fiber). Returns (reservation start, size,
/// committed bottom).
unsafe fn host_stack(size: u64) -> Option<(u64, u64, u64)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    let commit = (size + HOST_SLACK + 0xfff) & !0xfff;
    let total = (commit + HOST_EXTRA + 0xffff) & !0xffff;
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), total as usize, MEM_RESERVE, PAGE_READWRITE) as u64;
        if base == 0 {
            return None;
        }
        let lo = base + total - commit;
        if VirtualAlloc(lo as _, commit as usize, MEM_COMMIT, PAGE_READWRITE).is_null() || VirtualAlloc((lo - 0x1000) as _, 0x1000, MEM_COMMIT, PAGE_READWRITE | PAGE_GUARD).is_null() {
            VirtualFree(base as _, 0, MEM_RELEASE);
            return None;
        }
        Some((base, total, lo))
    }
}

/// Releases a fiber's own stack (it must not be running).
unsafe fn free_host_stack(f: *mut Fiber) {
    unsafe {
        if (*f).host_base != 0 {
            windows_sys::Win32::System::Memory::VirtualFree((*f).host_base as _, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
            (*f).host_base = 0;
            (*f).host_size = 0;
        }
    }
}

/// Prepares the first switch into a fiber: an initial frame on its stack that
/// `sotc_fiber_swap` "returns" from into `sotc_fiber_start`.
unsafe fn prepare_start(f: *mut Fiber) -> Result<(), i32> {
    unsafe {
        if (*f).addr_context == 0 {
            crate::error!("fiber '{}' has no context of its own: run-time contexts are not implemented", name_of(f));
            return Err(ERR_INVALID);
        }
        let (top, limit, dealloc) = if crate::tune::get(crate::tune::FIBER_STACKS) != 0 {
            free_host_stack(f);
            let Some((base, size, lo)) = host_stack((*f).size_context) else {
                crate::error!("fiber '{}': no stack of {:#x} bytes could be reserved", name_of(f), (*f).size_context + HOST_EXTRA);
                return Err(ERR_INVALID);
            };
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::info!("fibers run on stacks of their own: the title's context size plus {} KiB committed, {} KiB more reserved (tune fiber_stacks)", HOST_SLACK >> 10, HOST_EXTRA >> 10));
            (*f).host_base = base;
            (*f).host_size = size;
            (base + size, lo, base)
        } else {
            let base = (*f).addr_context;
            *(base as *mut u64) = STACK_SIG;
            ((base + (*f).size_context) & !15, base, base)
        };
        let (mut mxcsr, mut fcw): (u32, u16) = (0, 0);
        std::arch::asm!("stmxcsr [{0}]", "fnstcw [{1}]", in(reg) &mut mxcsr, in(reg) &mut fcw);
        if (*f).flags & FLAG_SET_FPU_REGS != 0 {
            mxcsr = 0x9FC0;
            fcw = 0x037F;
        }
        let w = |off: u64, v: u64| *((top - off) as *mut u64) = v;
        w(8, 0); // terminating return address
        w(16, sotc_fiber_start as usize as u64);
        for off in [24, 32, 40, 48, 56, 64] {
            w(off, 0); // rbp, rbx, r12..r15
        }
        w(72, mxcsr as u64 | (fcw as u64) << 32);
        (*f).ctx = Ctx { rsp: top - 72, stack_base: top, stack_limit: limit, dealloc };
        (*f).started = 1;
    }
    Ok(())
}

/// Verifies the stack-bottom signature of a fiber leaving the CPU (on the
/// title's context; a stack of its own ends in reserved memory instead).
unsafe fn check_overflow(f: *const Fiber) {
    unsafe {
        if (*f).host_base == 0 && (*f).addr_context != 0 && *((*f).addr_context as *const u64) != STACK_SIG {
            crate::error!("fiber '{}' overflowed its {:#x}-byte context", name_of(f), (*f).size_context);
            crate::fatal_exit(3, "fiber stack overflow");
        }
    }
}

sysv! {
    fn sceFiberOptParamInitialize(opt: *mut u32) -> i32 {
        if opt.is_null() { return ERR_NULL; }
        if opt as u64 & 7 != 0 { return ERR_ALIGNMENT; }
        std::ptr::write_bytes(opt as *mut u8, 0, 128);
        *opt = OPT_SIG;
        0
    }
    fn _sceFiberInitializeImpl(f: *mut Fiber, name: *const u8, entry: u64, arg_init: u64, addr_context: u64, size_context: u64, opt: *const u32, build: u32) -> i32 {
        if f.is_null() || name.is_null() || entry == 0 { return ERR_NULL; }
        if f as u64 & 7 != 0 || addr_context & 15 != 0 { return ERR_ALIGNMENT; }
        if !opt.is_null() && opt as u64 & 7 != 0 { return ERR_ALIGNMENT; }
        if size_context != 0 && size_context < CONTEXT_MIN { return ERR_RANGE; }
        if size_context & 15 != 0 || (addr_context == 0) != (size_context == 0) { return ERR_INVALID; }
        if !opt.is_null() && *opt != OPT_SIG { return ERR_INVALID; }
        // (Initialized again without a finalize: its stack goes.)
        if valid(f).is_ok() && (*f).state != STATE_RUN { free_host_stack(f); }
        std::ptr::write_bytes(f as *mut u8, 0, std::mem::size_of::<Fiber>());
        (*f).sig0 = SIG0;
        (*f).sig1 = SIG1;
        (*f).state = STATE_IDLE;
        (*f).entry = entry;
        (*f).arg_init = arg_init;
        (*f).addr_context = addr_context;
        (*f).size_context = size_context;
        crate::hle::write_cstr((*f).name.as_mut_ptr(), 32, cstr(name));
        crate::debug!("fiber '{}' at {f:p}: entry {}, context {addr_context:#x}+{size_context:#x}", cstr(name), crate::loader::describe_addr(entry));
        {
            let mut all = ALL.lock();
            if !all.contains(&(f as u64)) { all.push(f as u64); }
        }
        0
    }
    fn sceFiberFinalize(f: *mut Fiber) -> i32 {
        if let Err(e) = valid(f) { return e; }
        let st = std::sync::atomic::AtomicU32::from_ptr(&mut (*f).state);
        if st.compare_exchange(STATE_IDLE, STATE_TERMINATED, std::sync::atomic::Ordering::AcqRel, std::sync::atomic::Ordering::Acquire).is_err() { return ERR_STATE; }
        free_host_stack(f);
        0
    }
    /// Runs `f` from thread context until it returns to the thread.
    fn sceFiberRun(f: *mut Fiber, arg_run_to: u64, arg_on_return: *mut u64) -> i32 {
        if let Err(e) = valid(f) { return e; }
        let t = tf();
        if (*t).current != 0 { return ERR_PERMISSION; }
        let st = std::sync::atomic::AtomicU32::from_ptr(&mut (*f).state);
        if st.compare_exchange(STATE_IDLE, STATE_RUN, std::sync::atomic::Ordering::AcqRel, std::sync::atomic::Ordering::Acquire).is_err() { return ERR_STATE; }
        if (*f).started == 0 {
            if let Err(e) = prepare_start(f) { st.store(STATE_IDLE, std::sync::atomic::Ordering::Release); return e; }
        }
        (*t).current = f as u64;
        (*t).arg_run_to = arg_run_to;
        sotc_fiber_swap(&mut (*t).thread_ctx, &(*f).ctx);
        // Back in thread context: the fiber returned to the thread.
        if !arg_on_return.is_null() { *arg_on_return = (*t).arg_return; }
        0
    }
    /// Switches from the running fiber to `f`.
    fn sceFiberSwitch(f: *mut Fiber, arg_run_to: u64, arg_on_run: *mut u64) -> i32 {
        if let Err(e) = valid(f) { return e; }
        let t = tf();
        let cur = (*t).current as *mut Fiber;
        if cur.is_null() { return ERR_PERMISSION; }
        let st = std::sync::atomic::AtomicU32::from_ptr(&mut (*f).state);
        if st.compare_exchange(STATE_IDLE, STATE_RUN, std::sync::atomic::Ordering::AcqRel, std::sync::atomic::Ordering::Acquire).is_err() { return ERR_STATE; }
        if (*f).started == 0 {
            if let Err(e) = prepare_start(f) { st.store(STATE_IDLE, std::sync::atomic::Ordering::Release); return e; }
        }
        check_overflow(cur);
        (*cur).state = STATE_IDLE;
        (*t).current = f as u64;
        (*t).arg_run_to = arg_run_to;
        sotc_fiber_swap(&mut (*cur).ctx, &(*f).ctx);
        // Resumed (possibly on another thread): read that thread's state.
        let t = tf();
        if !arg_on_run.is_null() { *arg_on_run = (*t).arg_run_to; }
        0
    }
    fn sceFiberReturnToThread(arg_on_return: u64, arg_on_run: *mut u64) -> i32 {
        let t = tf();
        let cur = (*t).current as *mut Fiber;
        if cur.is_null() { return ERR_PERMISSION; }
        check_overflow(cur);
        (*cur).state = STATE_IDLE;
        (*t).arg_return = arg_on_return;
        (*t).current = 0;
        sotc_fiber_swap(&mut (*cur).ctx, &(*t).thread_ctx);
        let t = tf();
        if !arg_on_run.is_null() { *arg_on_run = (*t).arg_run_to; }
        0
    }
    fn sceFiberGetSelf(out: *mut u64) -> i32 {
        if out.is_null() { return ERR_NULL; }
        let cur = (*tf()).current;
        if cur == 0 { return ERR_PERMISSION; }
        *out = cur;
        0
    }
    /// SceFiberInfo: {size, entry, argOnInitialize, addrContext, sizeContext, name[32], sizeContextMargin}
    fn sceFiberGetInfo(f: *mut Fiber, info: *mut u64) -> i32 {
        if let Err(e) = valid(f) { return e; }
        if info.is_null() { return ERR_NULL; }
        if *info != 128 { return ERR_INVALID; }
        *info.add(1) = (*f).entry;
        *info.add(2) = (*f).arg_init;
        *info.add(3) = (*f).addr_context;
        *info.add(4) = (*f).size_context;
        std::ptr::copy_nonoverlapping((*f).name.as_ptr(), info.add(5) as *mut u8, 32);
        *info.add(9) = u64::MAX; // context-size checking is not active
        0
    }
    fn sceFiberRename(f: *mut Fiber, name: *const u8) -> i32 {
        if let Err(e) = valid(f) { return e; }
        if name.is_null() { return ERR_NULL; }
        crate::hle::write_cstr((*f).name.as_mut_ptr(), 32, cstr(name));
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceFiber", [
        sceFiberOptParamInitialize, _sceFiberInitializeImpl, sceFiberFinalize, sceFiberRun, sceFiberSwitch,
        sceFiberReturnToThread, sceFiberGetSelf, sceFiberGetInfo, sceFiberRename,
    ]);
}
