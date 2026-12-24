//! What C++ needs while it runs: `new` and `delete`, things made once, what is done at the end, exceptions (by the Itanium C++ ABI, as the console's compiler has it).

use crate::unwind::{Frame, Landing, Registers, go, landing};
use crate::{heap, stop};
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Condvar, Mutex};

pub fn table(l: &mut Vec<(&'static str, u64, bool)>) {
    functions!(l, new = "_Znwm", new = "_Znam", new_or_none = "_ZnwmRKSt9nothrow_t", new_or_none = "_ZnamRKSt9nothrow_t", delete = "_ZdlPv", delete = "_ZdaPv", __cxa_guard_acquire, __cxa_guard_release, __cxa_pure_virtual, set_new_handler = "_ZSt15set_new_handlerPFvvE", quick_exit, atexit,
        __cxa_atexit, __cxa_finalize, exit, abort, init_env = "_init_env", catch_return = "catchReturnFromMain", assert = "_Assert", __cxa_allocate_exception, __cxa_free_exception, __cxa_throw, __cxa_begin_catch, __cxa_end_catch,
        __cxa_rethrow, __cxa_call_unexpected, _Unwind_Resume, __gxx_personality_v0, terminate = "_ZSt9terminatev", bad_alloc = "_ZSt11_Xbad_allocv", length_error = "_ZSt14_Xlength_errorPKc",
        out_of_range = "_ZSt14_Xout_of_rangePKc", bad_function_call = "_ZSt19_Xbad_function_callv", raise = "_ZNKSt9exception6_RaiseEv", c_error = "_ZSt14_Throw_C_errori", system_error_text = "_ZSt13_Syserror_mapi",
        lock_system = "_Locksyslock", unlock_system = "_Unlocksyslock", mutex_make = "_Mtx_init", mutex_end = "_Mtx_destroy", mutex_lock = "_Mtx_lock", mutex_try = "_Mtx_trylock", mutex_unlock = "_Mtx_unlock",
        add = "_Atomic_fetch_add_4", sub = "_Atomic_fetch_sub_4");
    for (name, v) in [("_ZTVN10__cxxabiv117__class_type_infoE", &KINDS[0]), ("_ZTVN10__cxxabiv120__si_class_type_infoE", &KINDS[1]), ("_ZTVN10__cxxabiv121__vmi_class_type_infoE", &KINDS[2])] {
        l.push((name, v as *const _ as u64, true));
    }
    l.push(("_ZTIi", &INT as *const _ as u64, true));
    l.push(("_ZTVSt13runtime_error", &TROUBLES as *const _ as u64, true));
    l.push(("_ZTVSt12system_error", &TROUBLES as *const _ as u64, true));
    l.push(("_ZTVSt11range_error", &TROUBLES as *const _ as u64, true));
    l.push(("_ZTVNSt8ios_base7failureE", &TROUBLES as *const _ as u64, true));
    l.push(("_ZSt7nothrow", &NOTHROW as *const _ as u64, true));
    functions!(l, trouble_end = "_ZNSt8ios_base7failureD1Ev", trouble_end = "_ZNSt11range_errorD1Ev");
}

/// The descriptions of types say by this which kind they are: a class alone, one with a single base, one with several, a number. (Tables of functions nobody calls.)
type Slot = Option<game_fn!(fn())>;
static KINDS: [[Slot; 8]; 4] = [[None, None, Some(terminate), Some(terminate), Some(terminate), Some(terminate), Some(terminate), Some(terminate)]; 4];
/// (Where an object's own pointer to such a table leads: behind the table's first two words.)
fn kind(i: usize) -> u64 {
    &KINDS[i][2] as *const Slot as u64
}
/// The description of a type: which kind, its name, what it comes from.
#[repr(C)]
struct Type {
    kind: &'static Slot,
    name: *const u8,
    base: Option<&'static Type>,
}
// SAFETY: never written.
unsafe impl Sync for Type {}
const fn class(name: &'static std::ffi::CStr, base: Option<&'static Type>) -> Type {
    Type { kind: if base.is_some() { &KINDS[1][2] } else { &KINDS[0][2] }, name: name.as_ptr() as *const u8, base }
}
static INT: Type = Type { kind: &KINDS[3][2], name: c"i".as_ptr() as *const u8, base: None };
static EXCEPTION: Type = class(c"St9exception", None);
static BAD_ALLOC: Type = class(c"St9bad_alloc", Some(&EXCEPTION));
static BAD_FUNCTION_CALL: Type = class(c"St17bad_function_call", Some(&EXCEPTION));
static LOGIC_ERROR: Type = class(c"St11logic_error", Some(&EXCEPTION));
static LENGTH_ERROR: Type = class(c"St12length_error", Some(&LOGIC_ERROR));
static OUT_OF_RANGE: Type = class(c"St12out_of_range", Some(&LOGIC_ERROR));
static RUNTIME_ERROR: Type = class(c"St13runtime_error", Some(&EXCEPTION));
static NOTHROW: u64 = 0;

/// The functions of what the library itself throws: ended, ended and given back, what it was, thrown again.
#[repr(C)]
struct Troubles {
    head: [usize; 2],
    end: game_fn!(fn(*mut Trouble)),
    delete: game_fn!(fn(*mut Trouble)),
    what: game_fn!(fn(*const Trouble) -> *const u8),
    raise: game_fn!(fn(*const Trouble)),
}
static TROUBLES: Troubles = Troubles { head: [0; 2], end: trouble_end, delete: trouble_delete, what: trouble_what, raise: trouble_raise };
/// An exception of the standard library's. (Those the game makes itself have a string at 8; ours have what they say behind that.)
#[repr(C)]
pub struct Trouble {
    functions: &'static game_fn!(fn(*mut Trouble)),
    string: [u64; 7],
    says: *const u8,
}

/// What stands before a thrown thing.
#[repr(C, align(16))]
struct Thrown {
    kind: u64,
    end: u64,
    /// The one caught before it and not over yet.
    before: *mut Thrown,
    /// How often it is being caught.
    caught: i32,
    again: bool,
    /// Where it is caught: the frame, the number there, where the thing is as the `catch` sees it.
    base: u64,
    number: i64,
    pad: u64,
    seen: u64,
    /// What passes for it on the way (`_Unwind_Exception`).
    unwind: [u64; 4],
}
impl Thrown {
    unsafe fn of(thing: u64) -> *mut Thrown {
        (thing - size_of::<Thrown>() as u64) as *mut Thrown
    }
    fn thing(&self) -> u64 {
        self as *const Thrown as u64 + size_of::<Thrown>() as u64
    }
    unsafe fn on_the_way(unwind: u64) -> *mut Thrown {
        (unwind - std::mem::offset_of!(Thrown, unwind) as u64) as *mut Thrown
    }
}
thread_local! {
    static CAUGHT: Cell<*mut Thrown> = const { Cell::new(std::ptr::null_mut()) };
}

/// Whether something of type `t` at `at` is a `c` as well (the same type, or one it comes from), and where that part of it is.
unsafe fn is_a(t: u64, c: u64, at: u64) -> Option<u64> {
    unsafe {
        let word = |a: u64| *(a as *const u64);
        let (a, b) = (word(t + 8), word(c + 8));
        if t == c || a == b || crate::text::strcmp(a as *const u8, b as *const u8) == 0 {
            return Some(at);
        }
        if word(t) == kind(1) {
            return is_a(word(t + 16), c, at);
        }
        if word(t) == kind(2) {
            let n = *((t + 20) as *const u32) as u64;
            for i in 0..n {
                let (base, how) = (word(t + 24 + 16 * i), word(t + 32 + 16 * i) as i64);
                // (Bit 0: the base is shared, and how far off it is stands in the object's own table.)
                let off = if how & 1 != 0 { *((word(at) as i64 + (how >> 8)) as *const i64) } else { how >> 8 };
                if how & 2 != 0
                    && let Some(p) = is_a(base, c, at.wrapping_add_signed(off))
                {
                    return Some(p);
                }
            }
        }
        None
    }
}
fn module() -> fn(u64) -> Option<crate::unwind::Module> {
    crate::host().map_or(|_| None, |h| h.module)
}
unsafe fn name_of(t: u64) -> String {
    unsafe { String::from_utf8_lossy(crate::text::bytes(*((t + 8) as *const *const u8))).into_owned() }
}

/// Looks for who catches it, from the function with these registers on; then goes there.
unsafe fn throw(x: *mut Thrown, r: &Registers) -> ! {
    unsafe {
        let (kind, thing) = ((*x).kind, (*x).thing());
        let mut f = Frame::of(module(), *r);
        while let Some(at) = f {
            let mut seen = thing;
            match landing(&at, &mut |c| is_a(kind, c, thing).inspect(|p| seen = *p).is_some()) {
                Landing::Caught(pad, number) => {
                    ((*x).base, (*x).number, (*x).pad, (*x).seen) = (at.base, number, pad, seen);
                    pass(x, r)
                }
                Landing::Never => break,
                _ => f = at.caller(module()),
            }
        }
        // (Nobody: the game ends here, where it can still be seen from where.)
        let said = if is_a(kind, &EXCEPTION as *const _ as u64, thing).is_some() && *(thing as *const u64) == &TROUBLES.end as *const _ as u64 { crate::text::bytes((*(thing as *const Trouble)).says) } else { b"" };
        stop(&format!("an exception nobody catches: {} {}", name_of(kind), String::from_utf8_lossy(said)))
    }
}
/// On to the next function that has something to tidy up, or to the one that catches it.
unsafe fn pass(x: *mut Thrown, r: &Registers) -> ! {
    unsafe {
        let mut f = Frame::of(module(), *r);
        while let Some(at) = f {
            let to = if at.base == (*x).base {
                Some(((*x).pad, (*x).number))
            } else {
                match landing(&at, &mut |_| false) {
                    Landing::Tidy(pad) => Some((pad, 0)),
                    _ => None,
                }
            };
            if let Some((pad, number)) = to {
                let mut r = at.registers;
                (r.0[0], r.0[1], r.0[16]) = (&(*x).unwind as *const _ as u64, number as u64, pad);
                go(&r)
            }
            f = at.caller(module());
        }
        stop("an exception's way got lost")
    }
}

game! {
fn thrown_from(thing: u64, kind: u64, end: u64, r: *const Registers) {
    let x = Thrown::of(thing);
    ((*x).kind, (*x).end) = (kind, end);
    throw(x, &*r)
}
fn resumed_from(unwind: u64, a: u64, b: u64, r: *const Registers) {
    pass(Thrown::on_the_way(unwind), &*r)
}
fn rethrown_from(a: u64, b: u64, c: u64, r: *const Registers) {
    let x = CAUGHT.get();
    if x.is_null() {
        stop("nothing is caught that could be thrown again");
    }
    (*x).again = true;
    throw(x, &*r)
}

fn __cxa_allocate_exception(size: usize) -> u64 {
    let p = heap::memalign(16, size + size_of::<Thrown>());
    if p.is_null() {
        stop("no memory for an exception");
    }
    std::ptr::write_bytes(p, 0, size + size_of::<Thrown>());
    p as u64 + size_of::<Thrown>() as u64
}
fn __cxa_free_exception(thing: u64) {
    heap::free(Thrown::of(thing) as *mut u8)
}
fn __cxa_begin_catch(unwind: u64) -> u64 {
    let x = Thrown::on_the_way(unwind);
    if (*x).caught == 0 || (*x).again {
        if CAUGHT.get() != x {
            (*x).before = CAUGHT.get();
            CAUGHT.set(x);
        }
        (*x).again = false;
    }
    (*x).caught += 1;
    (*x).seen
}
fn __cxa_end_catch() {
    let x = CAUGHT.get();
    if x.is_null() {
        return;
    }
    (*x).caught -= 1;
    if (*x).caught <= 0 {
        CAUGHT.set((*x).before);
        // (Thrown again: it is still on its way.)
        if !(*x).again {
            if (*x).end != 0 {
                std::mem::transmute::<u64, game_fn!(fn(u64))>((*x).end)((*x).thing());
            }
            __cxa_free_exception((*x).thing());
        }
    }
}
fn __cxa_call_unexpected(unwind: u64) {
    stop(&format!("an exception a function says it doesn't throw: {}", name_of((*Thrown::on_the_way(unwind)).kind)))
}
/// (Named by the tables; ours are read without it.)
fn __gxx_personality_v0() {
    stop("__gxx_personality_v0")
}
fn terminate() {
    stop("the game ended itself (std::terminate)")
}

fn trouble_end(x: *mut Trouble) {}
fn trouble_delete(x: *mut Trouble) {
    heap::free(x as *mut u8)
}
fn trouble_what(x: *const Trouble) -> *const u8 {
    if (*x).says.is_null() { c"unknown".as_ptr() as *const u8 } else { (*x).says }
}
fn trouble_raise(x: *const Trouble) {
    raise(x)
}
/// An exception of the game's own making, thrown by itself.
fn raise(x: *const Trouble) {
    stop("an exception of the game's streams")
}
fn bad_alloc_from(a: u64, b: u64, c: u64, r: *const Registers) {
    trouble(&BAD_ALLOC, c"bad allocation".as_ptr() as *const u8, r)
}
fn bad_function_call_from(a: u64, b: u64, c: u64, r: *const Registers) {
    trouble(&BAD_FUNCTION_CALL, c"bad function call".as_ptr() as *const u8, r)
}
fn length_error_from(says: *const u8, b: u64, c: u64, r: *const Registers) {
    trouble(&LENGTH_ERROR, says, r)
}
fn out_of_range_from(says: *const u8, b: u64, c: u64, r: *const Registers) {
    trouble(&OUT_OF_RANGE, says, r)
}
fn c_error_from(what: i32, b: u64, c: u64, r: *const Registers) {
    trouble(&RUNTIME_ERROR, c"a lock or a thread".as_ptr() as *const u8, r)
}
/// An error's number in words; null: none.
fn system_error_text(e: i32) -> *const u8 {
    crate::files::strerror(e)
}
}

/// Throws one of the library's own, from the game's function with these registers.
unsafe fn trouble(kind: &'static Type, says: *const u8, r: *const Registers) -> ! {
    unsafe {
        let x = __cxa_allocate_exception(size_of::<Trouble>());
        *(x as *mut Trouble) = Trouble { functions: &TROUBLES.end, string: [0; 7], says };
        let t = Thrown::of(x);
        (*t).kind = kind as *const _ as u64;
        throw(t, &*r)
    }
}
#[allow(non_snake_case)]
mod entries {
use super::*;
crate::with_registers! {
    __cxa_throw => thrown_from;
    _Unwind_Resume => resumed_from;
    __cxa_rethrow => rethrown_from;
    bad_alloc => bad_alloc_from;
    bad_function_call => bad_function_call_from;
    length_error => length_error_from;
    out_of_range => out_of_range_from;
    c_error => c_error_from;
}
}
pub use entries::*;

// ---------------------------------------------------------------------------
// Things made once, and the end

/// Threads that wait for a thing another one is making.
static MAKING: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// What is done when the game ends, the last first: the function, its argument, whose it is.
static AT_THE_END: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());
fn at_the_end(f: u64, a: u64, whose: u64) -> i32 {
    AT_THE_END.lock().unwrap_or_else(|e| e.into_inner()).push((f, a, whose));
    0
}

static NO_MEMORY: AtomicU64 = AtomicU64::new(0);
static LOCKS: [sync::Lock; 32] = [const { sync::Lock::new() }; 32];
fn lock(l: &sync::Lock) {
    if l.lock(None) == sync::Taken::Already {
        l.again();
    }
}

game! {
/// (Null when there is none left: the library's templates look, and say so.)
/// (As long as there is no memory whoever is there for that is asked, and it is tried again.)
fn new(n: usize) -> *mut u8 {
    loop {
        let p = heap::malloc(n.max(1));
        let f = NO_MEMORY.load(Acquire);
        if !p.is_null() || f == 0 {
            return p;
        }
        std::mem::transmute::<u64, game_fn!(fn())>(f)();
    }
}
/// Who is called when `new` finds no memory; who was until now.
fn set_new_handler(f: u64) -> u64 {
    NO_MEMORY.swap(f, AcqRel)
}
fn new_or_none(n: usize, _nothrow: *const u8) -> *mut u8 {
    heap::malloc(n.max(1))
}
fn delete(p: *mut u8) {
    if !p.is_null() {
        heap::free(p);
    }
}

/// 1: the caller makes it. The first byte says that it is there, the second that someone is at it.
fn __cxa_guard_acquire(g: *mut u8) -> i32 {
    let (there, busy) = (&*(g as *const AtomicU8), &*(g.add(1) as *const AtomicU8));
    if there.load(Acquire) != 0 {
        return 0;
    }
    let mut l = MAKING.0.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if there.load(Acquire) != 0 {
            return 0;
        }
        if busy.swap(1, Relaxed) == 0 {
            return 1;
        }
        l = MAKING.1.wait(l).unwrap_or_else(|e| e.into_inner());
    }
}
fn __cxa_guard_release(g: *mut u8) {
    let _l = MAKING.0.lock().unwrap_or_else(|e| e.into_inner());
    (*(g.add(1) as *const AtomicU8)).store(0, Relaxed);
    (*(g as *const AtomicU8)).store(1, Release);
    MAKING.1.notify_all();
}
fn __cxa_pure_virtual() {
    stop("a function that isn't there was called (pure virtual)")
}

fn atexit(f: u64) -> i32 {
    at_the_end(f, 0, 0)
}
fn __cxa_atexit(f: u64, a: u64, whose: u64) -> i32 {
    at_the_end(f, a, whose)
}
/// Does what is to be done at the end, for one module or (0) all.
fn __cxa_finalize(whose: u64) {
    loop {
        let next = {
            let mut l = AT_THE_END.lock().unwrap_or_else(|e| e.into_inner());
            match l.iter().rposition(|x| whose == 0 || x.2 == whose) {
                Some(i) => l.remove(i),
                None => return,
            }
        };
        std::mem::transmute::<u64, game_fn!(fn(u64))>(next.0)(next.1);
    }
}
fn exit(code: i32) {
    __cxa_finalize(0);
    match crate::host() {
        Some(h) => (h.exit)(code),
        None => std::process::exit(code),
    }
}
/// (Without what is to be done at the end.)
fn quick_exit(code: i32) {
    match crate::host() {
        Some(h) => (h.exit)(code),
        None => std::process::exit(code),
    }
}
fn abort() {
    stop("the game ended itself (abort)")
}
/// (Nothing to prepare.)
fn init_env() {}
/// (`exit` comes next.)
fn catch_return(_code: i32) {}
fn assert(what: *const u8, function: *const u8) {
    let say = |s: *const u8| String::from_utf8_lossy(crate::text::bytes(s)).into_owned();
    stop(&format!("the game found something wrong: {} {}", say(what), say(function)))
}

/// Locks by their number: what the library's own parts keep one another out with.
fn lock_system(i: i32) {
    if let Some(l) = LOCKS.get(i as usize) {
        lock(l);
    }
}
fn unlock_system(i: i32) {
    if let Some(l) = LOCKS.get(i as usize) {
        l.unlock();
    }
}
fn mutex_make(m: *mut *mut sync::Lock, _kind: i32) -> i32 {
    *m = Box::into_raw(Box::new(sync::Lock::new()));
    0
}
fn mutex_end(m: *mut *mut sync::Lock) {
    if !(*m).is_null() {
        drop(Box::from_raw(*m));
        *m = std::ptr::null_mut();
    }
}
fn mutex_lock(m: *mut *mut sync::Lock) -> i32 {
    lock(&**m);
    0
}
/// 1: someone else has it.
fn mutex_try(m: *mut *mut sync::Lock) -> i32 {
    match (**m).try_lock() {
        sync::Taken::No => 1,
        t => {
            if t == sync::Taken::Already {
                (**m).again();
            }
            0
        }
    }
}
fn mutex_unlock(m: *mut *mut sync::Lock) -> i32 {
    (**m).unlock();
    0
}
fn add(at: *mut u32, n: u32, _order: i32) -> u32 {
    (*(at as *const AtomicU32)).fetch_add(n, SeqCst)
}
fn sub(at: *mut u32, n: u32, _order: i32) -> u32 {
    (*(at as *const AtomicU32)).fetch_sub(n, SeqCst)
}
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn what_a_catch_takes() {
        let at = |t: &Type| t as *const _ as u64;
        unsafe {
            assert_eq!(is_a(at(&LENGTH_ERROR), at(&EXCEPTION), 5), Some(5));
            assert_eq!(is_a(at(&LENGTH_ERROR), at(&OUT_OF_RANGE), 5), None);
            assert_eq!(is_a(at(&INT), at(&INT), 5), Some(5));
            // (By its name: each module has a description of its own.)
            let other = class(c"St11logic_error", None);
            assert_eq!(is_a(at(&LENGTH_ERROR), at(&other), 5), Some(5));
        }
    }
    #[test]
    fn made_once() {
        let mut g = 0u64;
        let g = &mut g as *mut u64 as usize;
        assert_eq!(unsafe { __cxa_guard_acquire(g as *mut u8) }, 1);
        let t = std::thread::spawn(move || unsafe { __cxa_guard_acquire(g as *mut u8) });
        std::thread::sleep(std::time::Duration::from_millis(20));
        unsafe { __cxa_guard_release(g as *mut u8) };
        assert_eq!(t.join().unwrap(), 0);
        assert_eq!(unsafe { __cxa_guard_acquire(g as *mut u8) }, 0);
    }
}
