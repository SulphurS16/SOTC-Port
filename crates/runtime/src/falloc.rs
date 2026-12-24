//! The process's allocator for small blocks: a free list per thread and size
//! class in front of one reserved arena (`tune fast_alloc`, 1; 0: the system
//! heap for new blocks, a run-time switch for A/Bs).
//!
//! Commands are prepared on one thread and dropped on another (`Prepared`'s
//! vectors, the recorder's operation data): ~10 small blocks a command, a
//! million a second, each a heap call with its locks and the block's lines
//! moving between cores. Blocks here are taken from and given to the calling
//! thread's list; lists past `CACHE_MAX` blocks hand half to a shared pool in
//! one step (a chain of blocks, linked through their first two words).
//!
//! Larger blocks come from one of `HEAPS` heaps of their own, each thread
//! keeping to one (`big`); those aligned past 16 bytes and small ones once the
//! arena is full go to the system heap. A block's size class comes from its layout
//! at `dealloc`, whether it is ours from its address. Memory stays in the
//! arena: what threads free is used again, nothing returns to the system.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Sizes served here: a class per 16 bytes up to `SMALL`.
const SMALL: usize = 2048;
const CLASSES: usize = SMALL / 16;
/// Blocks a thread keeps per class before handing `CACHE_MAX / 2` to the pool.
const CACHE_MAX: u32 = 128;
/// Address space reserved, committed `CHUNK` at a time.
const ARENA: usize = 8 << 30;
const CHUNK: usize = 1 << 20;

struct Node {
    next: *mut Node,
    /// The first block of a chain in the pool: the next chain.
    chain: *mut Node,
}

struct Cache {
    head: [*mut Node; CLASSES],
    count: [u32; CLASSES],
}

thread_local! {
    static CACHE: UnsafeCell<Cache> = const { UnsafeCell::new(Cache { head: [std::ptr::null_mut(); CLASSES], count: [0; CLASSES] }) };
}

/// The pool: chains of `CACHE_MAX / 2` blocks per class, and the arena's
/// bump pointer.
struct Pool {
    chains: UnsafeCell<[*mut Node; CLASSES]>,
    /// Next free byte, end of the committed part.
    bump: UnsafeCell<(usize, usize)>,
}
// SAFETY: taken under `POOL_LOCK`.
unsafe impl Sync for Pool {}

static POOL: Pool = Pool { chains: UnsafeCell::new([std::ptr::null_mut(); CLASSES]), bump: UnsafeCell::new((0, 0)) };
static POOL_LOCK: AtomicBool = AtomicBool::new(false);
/// The arena's start (0: not reserved yet, 1: reservation failed).
static BASE: AtomicUsize = AtomicUsize::new(0);
/// Blocks of `LARGE` bytes and more from the system heap, and their bytes
/// (SOTC_PERF): the heap takes those from the system each time, and every page
/// is a page fault at first touch.
const LARGE: usize = 128 << 10;
pub static LARGE_ALLOCS: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
/// New blocks from here (`tune fast_alloc`).
pub static ON: AtomicBool = AtomicBool::new(true);

#[inline]
fn lock() {
    while POOL_LOCK.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        std::hint::spin_loop();
    }
}

#[inline]
fn unlock() {
    POOL_LOCK.store(false, Ordering::Release);
}

/// `n` bytes from the arena's end (under the lock); null when it is full.
unsafe fn bump(n: usize) -> *mut u8 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    const MEM_TOP_DOWN: u32 = 0x10_0000;
    let mut base = BASE.load(Ordering::Relaxed);
    if base == 0 {
        // (High up: the guest's fixed ranges start at 1.5 GiB.)
        let p = unsafe { VirtualAlloc(std::ptr::null(), ARENA, MEM_RESERVE | MEM_TOP_DOWN, PAGE_READWRITE) } as usize;
        base = if p == 0 { 1 } else { p };
        BASE.store(base, Ordering::Release);
        unsafe { *POOL.bump.get() = (p, p) };
    }
    if base == 1 {
        return std::ptr::null_mut();
    }
    let (next, end) = unsafe { &mut *POOL.bump.get() };
    if *next + n > *end {
        if *end + CHUNK > base + ARENA {
            return std::ptr::null_mut();
        }
        if unsafe { VirtualAlloc(*end as *const _, CHUNK, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
            return std::ptr::null_mut();
        }
        *end += CHUNK;
    }
    let p = *next;
    *next += n;
    p as *mut u8
}

/// A chain for class `c` into the thread's list (the pool's, or blocks new
/// from the arena); the block to hand out.
#[cold]
unsafe fn refill(cache: &mut Cache, c: usize) -> *mut u8 {
    let size = (c + 1) * 16;
    lock();
    let chains = unsafe { &mut *POOL.chains.get() };
    let first = chains[c];
    if !first.is_null() {
        chains[c] = unsafe { (*first).chain };
        unlock();
        cache.head[c] = unsafe { (*first).next };
        cache.count[c] = CACHE_MAX / 2 - 1;
        return first as *mut u8;
    }
    // (New blocks: a run of them in one bump.)
    let n = (16384 / size).clamp(1, 64);
    let p = unsafe { bump(n * size) };
    unlock();
    if p.is_null() {
        return p;
    }
    let mut head = cache.head[c];
    for i in 1..n {
        let b = unsafe { p.add(i * size) } as *mut Node;
        unsafe { (*b).next = head };
        head = b;
    }
    cache.head[c] = head;
    cache.count[c] += n as u32 - 1;
    p
}

/// Half the thread's list of class `c` to the pool.
#[cold]
unsafe fn spill(cache: &mut Cache, c: usize) {
    let first = cache.head[c];
    let mut last = first;
    for _ in 1..CACHE_MAX / 2 {
        last = unsafe { (*last).next };
    }
    cache.head[c] = unsafe { (*last).next };
    cache.count[c] -= CACHE_MAX / 2;
    unsafe { (*last).next = std::ptr::null_mut() };
    lock();
    let chains = unsafe { &mut *POOL.chains.get() };
    unsafe { (*first).chain = chains[c] };
    chains[c] = first;
    unlock();
}

/// Heaps for blocks past `SMALL` (aligned to at most 16), each thread keeping to one: a block's first 16 bytes name its heap.
/// (They all went to the process heap, at whose one lock the native renderer's 16 threads translating programs queued for 80 %
/// of their time; 17 ms a translation in the game against 1 to 3 outside it.)
const HEAPS: usize = 16;
static HEAP: [AtomicUsize; HEAPS] = [const { AtomicUsize::new(0) }; HEAPS];
static NEXT_HEAP: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static MY_HEAP: Cell<usize> = const { Cell::new(usize::MAX) };
}
const HEADER: usize = 16;

#[inline]
fn big(l: &Layout) -> bool {
    l.size() > SMALL && l.align() <= 16
}

/// The calling thread's heap.
fn heap() -> windows_sys::Win32::Foundation::HANDLE {
    use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapCreate, HeapDestroy};
    let i = MY_HEAP
        .try_with(|m| {
            if m.get() == usize::MAX {
                m.set(NEXT_HEAP.fetch_add(1, Ordering::Relaxed) % HEAPS);
            }
            m.get()
        })
        .unwrap_or(0);
    let h = HEAP[i].load(Ordering::Acquire);
    if h != 0 {
        return h as _;
    }
    // SAFETY: a new heap, growable and serialized: blocks may be freed on other threads.
    let new = unsafe { HeapCreate(0, 0, 0) } as usize;
    if new == 0 {
        // SAFETY: always there.
        return unsafe { GetProcessHeap() };
    }
    match HEAP[i].compare_exchange(0, new, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => new as _,
        Err(other) => {
            // SAFETY: nothing came from it.
            unsafe { HeapDestroy(new as _) };
            other as _
        }
    }
}

unsafe fn big_alloc(size: usize) -> *mut u8 {
    use windows_sys::Win32::System::Memory::HeapAlloc;
    let h = heap();
    // SAFETY: HeapAlloc's blocks are aligned to 16.
    let b = unsafe { HeapAlloc(h, 0, size + HEADER) } as *mut u8;
    if b.is_null() {
        return b;
    }
    unsafe {
        *(b as *mut usize) = h as usize;
        b.add(HEADER)
    }
}

unsafe fn big_free(p: *mut u8) {
    use windows_sys::Win32::System::Memory::HeapFree;
    unsafe {
        let b = p.sub(HEADER);
        HeapFree(*(b as *const usize) as _, 0, b as _);
    }
}

unsafe fn big_realloc(p: *mut u8, new_size: usize) -> *mut u8 {
    use windows_sys::Win32::System::Memory::HeapReAlloc;
    unsafe {
        let b = p.sub(HEADER);
        // (The heap's name moves with the block.)
        let n = HeapReAlloc(*(b as *const usize) as _, 0, b as _, new_size + HEADER) as *mut u8;
        if n.is_null() { n } else { n.add(HEADER) }
    }
}

/// What the process's heaps hold, in MiB: the blocks handed out and what the system gave for them, for the port's own heaps together, the arena of small blocks, the process's heap (the
/// graphics driver's things and Windows' own) and the others.
pub fn holds() -> String {
    use windows_sys::Win32::System::Memory::{GetProcessHeap, GetProcessHeaps, HEAP_SUMMARY, HeapSummary};
    let mut all = [std::ptr::null_mut(); 256];
    // SAFETY: handles of this process's own heaps, each asked under its lock.
    unsafe {
        let n = GetProcessHeaps(all.len() as u32, all.as_mut_ptr()) as usize;
        let mut sums = [[0u64; 2]; 3];
        for &h in &all[..n.min(all.len())] {
            let mut s = HEAP_SUMMARY { cb: size_of::<HEAP_SUMMARY>() as u32, ..std::mem::zeroed() };
            if HeapSummary(h, 0, &mut s) != 0 {
                let k = if h == GetProcessHeap() { 0 } else if HEAP.iter().any(|x| x.load(Ordering::Relaxed) == h as usize) { 1 } else { 2 };
                sums[k][0] += s.cbAllocated as u64 >> 20;
                sums[k][1] += s.cbCommitted as u64 >> 20;
            }
        }
        lock();
        let arena = (*POOL.bump.get()).1.saturating_sub(BASE.load(Ordering::Relaxed)) >> 20;
        unlock();
        format!("the port's heaps {:?}, small blocks {arena}, the process's heap {:?}, {n} heaps' rest {:?}", sums[1], sums[0], sums[2])
    }
}

pub struct Falloc;

#[inline]
fn ours(p: *mut u8) -> bool {
    let base = BASE.load(Ordering::Relaxed);
    base > 1 && (p as usize).wrapping_sub(base) < ARENA
}

// SAFETY: blocks come from the arena or the system allocator, each once;
// classes are multiples of 16 bytes and the arena's start is page-aligned, so
// blocks meet the alignments up to 16 served here.
unsafe impl GlobalAlloc for Falloc {
    #[inline]
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let size = l.size();
        if size != 0 && size <= SMALL && l.align() <= 16 && ON.load(Ordering::Relaxed) {
            let c = (size - 1) >> 4;
            let got = CACHE.try_with(|cache| {
                let cache = unsafe { &mut *cache.get() };
                let head = cache.head[c];
                if head.is_null() {
                    return unsafe { refill(cache, c) };
                }
                cache.head[c] = unsafe { (*head).next };
                cache.count[c] -= 1;
                head as *mut u8
            });
            if let Ok(p) = got {
                if !p.is_null() {
                    return p;
                }
            }
        }
        if size >= LARGE {
            LARGE_ALLOCS[0].fetch_add(1, Ordering::Relaxed);
            LARGE_ALLOCS[1].fetch_add(size, Ordering::Relaxed);
        }
        if big(&l) {
            return unsafe { big_alloc(size) };
        }
        unsafe { System.alloc(l) }
    }

    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if ours(p) {
            let c = (l.size() - 1) >> 4;
            let done = CACHE.try_with(|cache| {
                let cache = unsafe { &mut *cache.get() };
                let b = p as *mut Node;
                unsafe { (*b).next = cache.head[c] };
                cache.head[c] = b;
                cache.count[c] += 1;
                if cache.count[c] >= CACHE_MAX {
                    unsafe { spill(cache, c) };
                }
            });
            // (A thread past its local storage: the block stays unused.)
            let _ = done;
            return;
        }
        if big(&l) {
            return unsafe { big_free(p) };
        }
        unsafe { System.dealloc(p, l) }
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        if ours(p) {
            // (Within the block's class: nothing to do.)
            if new_size != 0 && new_size <= SMALL && (new_size - 1) >> 4 == (l.size() - 1) >> 4 {
                return p;
            }
        } else if big(&l) {
            if new_size > SMALL {
                return unsafe { big_realloc(p, new_size) };
            }
        } else if l.align() > 16 || (!ON.load(Ordering::Relaxed) && new_size <= SMALL) {
            return unsafe { System.realloc(p, l, new_size) };
        }
        let new = unsafe { self.alloc(Layout::from_size_align_unchecked(new_size, l.align())) };
        if !new.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(p, new, l.size().min(new_size));
                self.dealloc(p, l);
            }
        }
        new
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    fn fill(v: &mut [u8], seed: u32) {
        for (i, b) in v.iter_mut().enumerate() {
            *b = (seed as usize + i * 31) as u8;
        }
    }

    fn check(v: &[u8], seed: u32) {
        for (i, b) in v.iter().enumerate() {
            assert_eq!(*b, (seed as usize + i * 31) as u8, "block of {} bytes, byte {i}", v.len());
        }
    }

    /// Blocks made on one thread, checked and freed on the next (the prepared
    /// commands' way), past the lists' limits and the size classes' edges.
    #[test]
    fn blocks_move_between_threads() {
        const THREADS: usize = 4;
        let (txs, rxs): (Vec<_>, Vec<_>) = (0..THREADS).map(|_| mpsc::channel::<(Box<[u8]>, u32)>()).unzip();
        let mut rxs: Vec<_> = rxs.into_iter().map(Some).collect();
        let mut handles = Vec::new();
        for t in 0..THREADS {
            let tx = txs[(t + 1) % THREADS].clone();
            let rx = rxs[t].take().unwrap();
            handles.push(std::thread::spawn(move || {
                let mut x = 0x9E37_79B9u32.wrapping_mul(t as u32 + 1);
                for _ in 0..50_000 {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    let n = 1 + (x as usize % 2600);
                    let mut v = vec![0u8; n].into_boxed_slice();
                    fill(&mut v, x);
                    tx.send((v, x)).unwrap();
                    while let Ok((v, seed)) = rx.try_recv() {
                        check(&v, seed);
                    }
                }
                drop(tx);
                rx
            }));
        }
        drop(txs);
        // (All joined first: a receiver gone would fail a later thread's send.)
        let left: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for rx in left {
            while let Ok((v, seed)) = rx.try_recv() {
                check(&v, seed);
            }
        }
    }

    /// Growing and shrinking keep the contents, within a class and across
    /// classes, into the system heap and back.
    #[test]
    fn realloc_keeps_contents() {
        let mut v: Vec<u8> = Vec::new();
        for n in [1usize, 15, 16, 17, 100, 2047, 2048, 2049, 5000, 2048, 64, 3] {
            v.resize(n, 0);
            fill(&mut v, 7);
            v.shrink_to_fit();
            check(&v, 7);
            v.reserve_exact(n + 1);
            check(&v, 7);
        }
    }
}
