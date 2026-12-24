//! Memory. A game may bring functions of its own for it (its start-up parameters name them); then all of it goes through those, what C++ makes with `new` included. Else the system's.

use std::sync::atomic::{AtomicUsize, Ordering::*};

type Make = game_fn!(fn(usize) -> *mut u8);
type Free = game_fn!(fn(*mut u8));
type Again = game_fn!(fn(*mut u8, usize) -> *mut u8);
type Aligned = game_fn!(fn(usize, usize) -> *mut u8);
type Begin = game_fn!(fn() -> i32);

pub fn table(l: &mut Vec<(&'static str, u64, bool)>) {
    functions!(l, malloc, free, realloc, memalign);
}

/// The game's own: make, free, make again, make aligned; 0: the system's.
static OWN: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
/// The C library's part of a game's start-up parameters: its size, and where the tables of its own functions stand.
const HEAP: usize = 0x30;
const THREADS: usize = 0x60;

/// Before the game begins: takes over its functions and begins them, those for its threads' memory first. Says whether it has any.
///
/// # Safety
/// `parameters` is the C library's part of the start-up parameters, or null; the calling thread is one of the game's.
pub unsafe fn begin(parameters: *const u8) -> bool {
    unsafe {
        let word = |p: *const u8, at: usize| *(p.add(at) as *const usize);
        if parameters.is_null() || word(parameters, 0) < 0x40 {
            return false;
        }
        let heap = word(parameters, HEAP) as *const u8;
        let threads = if word(parameters, 0) >= 0x68 { word(parameters, THREADS) as *const u8 } else { std::ptr::null() };
        let all = !heap.is_null() && word(heap, 0) >= 0x70 && [0x10, 0x20, 0x28, 0x38, 0x40].iter().all(|&at| word(heap, at) != 0);
        if all {
            for (own, at) in OWN.iter().zip([0x20, 0x28, 0x38, 0x40]) {
                own.store(word(heap, at), Release);
            }
        }
        for t in [threads, if all { heap } else { std::ptr::null() }] {
            if !t.is_null() && word(t, 0x10) != 0 {
                std::mem::transmute::<usize, Begin>(word(t, 0x10))();
            }
        }
        all
    }
}

/// The system's memory: before each piece stand its size and where it begins.
mod system {
    use std::alloc::{Layout, alloc, dealloc};
    pub unsafe fn make(n: usize, align: usize) -> *mut u8 {
        let align = align.max(16).next_power_of_two();
        let Ok(l) = Layout::from_size_align(n.saturating_add(align), align) else { return std::ptr::null_mut() };
        unsafe {
            let p = alloc(l);
            if p.is_null() {
                return p;
            }
            let at = p.add(align);
            *(at as *mut usize).sub(1) = n;
            *(at as *mut usize).sub(2) = align;
            at
        }
    }
    pub unsafe fn size(at: *mut u8) -> usize {
        unsafe { *(at as *mut usize).sub(1) }
    }
    pub unsafe fn free(at: *mut u8) {
        unsafe {
            let (n, align) = (size(at), *(at as *mut usize).sub(2));
            dealloc(at.sub(align), Layout::from_size_align_unchecked(n + align, align));
        }
    }
}

game! {
fn malloc(n: usize) -> *mut u8 {
    match OWN[0].load(Relaxed) {
        0 => system::make(n, 16),
        f => std::mem::transmute::<usize, Make>(f)(n),
    }
}
fn free(at: *mut u8) {
    match OWN[1].load(Relaxed) {
        0 if at.is_null() => {}
        0 => system::free(at),
        f => std::mem::transmute::<usize, Free>(f)(at),
    }
}
fn realloc(at: *mut u8, n: usize) -> *mut u8 {
    match OWN[2].load(Relaxed) {
        0 => {
            let p = system::make(n, 16);
            if !at.is_null() && !p.is_null() {
                std::ptr::copy_nonoverlapping(at, p, system::size(at).min(n));
                system::free(at);
            }
            p
        }
        f => std::mem::transmute::<usize, Again>(f)(at, n),
    }
}
fn memalign(align: usize, n: usize) -> *mut u8 {
    match OWN[3].load(Relaxed) {
        0 => system::make(n, align),
        f => std::mem::transmute::<usize, Aligned>(f)(align, n),
    }
}
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_systems_memory() {
        unsafe {
            let p = malloc(10);
            std::ptr::write_bytes(p, 7, 10);
            let q = realloc(p, 1000);
            assert_eq!((*q, *q.add(9), q as usize % 16), (7, 7, 0));
            free(q);
            let a = memalign(4096, 3);
            assert_eq!(a as usize % 4096, 0);
            free(a);
            free(std::ptr::null_mut());
        }
    }
}
