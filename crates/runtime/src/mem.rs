//! Guest virtual memory.
//!
//! The PS4 address range used by the guest is reserved once in the host process
//! and pages are committed/decommitted at 4 KiB granularity inside it, so guest
//! pointers are host pointers. A VMA map mirrors what the guest has mapped, and a
//! separate allocator models PS4 "direct memory" (physical) ranges.
//!
//! Limitation (reported, never silent): mapping the same direct-memory range at
//! two virtual addresses (aliasing) is not shared; it is detected and logged.

use parking_lot::{Mutex, RwLock};
use std::collections::BTreeMap;
use windows_sys::Win32::System::Memory::*;

pub const GUEST_BASE: u64 = 0x4_0000_0000; // 16 GiB
pub const GUEST_END: u64 = 0x100_0000_0000; // 1 TiB
/// Low window for the title's module images. On the PS4 the executable is loaded at
/// 0x400000; Shadow of the Colossus' engine stores pointers below its heap base
/// (0x10_0000_0000) as raw 31-bit values, so its static data must lie below 2 GiB.
pub const LOW_BASE: u64 = 0x6000_0000;
/// (Ends below the KUSER_SHARED_DATA page Windows maps at 0x7FFE0000 in every process.)
pub const LOW_END: u64 = 0x7FFE_0000;
pub const MODULE_BASE: u64 = LOW_BASE;
pub const MODULE_END: u64 = LOW_END;
pub const MMAP_BASE: u64 = 0x10_0000_0000; // default search start for guest mappings
pub const INTERNAL_BASE: u64 = 0x4_0000_0000; // runtime-owned guest-visible memory
pub const INTERNAL_END: u64 = 0x8_0000_0000;

/// Whether [addr, addr+len) lies in guest memory (the low module window or the main range).
#[inline]
pub fn is_guest(addr: u64, len: u64) -> bool {
    let Some(end) = addr.checked_add(len) else { return false };
    (addr >= GUEST_BASE && end <= GUEST_END) || (addr >= LOW_BASE && end <= LOW_END)
}
/// Whether [addr, addr+len) is committed, readable host memory (guest memory
/// or not: guest thread stacks are host allocations). For pointers inside
/// structures the title passes, before following them. Slow on guest memory:
/// about 2 to 3 ms a call in a running game (`jobdump`, 2026-12-22: one call
/// per field made a dump take 13 s), so check a structure once, not each read.
pub fn readable(addr: u64, len: u64) -> bool {
    let Some(end) = addr.checked_add(len) else { return false };
    if addr < 0x10000 {
        return false;
    }
    let mut a = addr;
    while a < end.max(addr + 1) {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(a as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            return false;
        }
        if mbi.State != MEM_COMMIT || mbi.Protect == 0 || mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0 {
            return false;
        }
        a = mbi.BaseAddress as u64 + mbi.RegionSize as u64;
    }
    true
}
pub const PAGE: u64 = 0x4000; // PS4 page size
/// Direct memory available to the title (a PS4's), plus what a title patch
/// adds before the title runs (`add_dmem`).
const DMEM_BASE: u64 = 5056 << 20;

pub fn dmem_size() -> u64 {
    DMEM_BASE
}

pub const PROT_CPU_READ: u32 = 0x1;
pub const PROT_CPU_WRITE: u32 = 0x2;
pub const PROT_CPU_EXEC: u32 = 0x4;
pub const PROT_GPU_READ: u32 = 0x10;
pub const PROT_GPU_WRITE: u32 = 0x20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmaKind {
    /// Held by something else in this process since the start: never the game's (`reserve_guest_range`).
    Other,
    Reserved,
    Direct,
    Flexible,
    Module,
    Internal,
}
impl VmaKind {
    /// Nothing of the game's lies there: set aside only, or held by something else.
    pub fn empty(self) -> bool {
        matches!(self, VmaKind::Reserved | VmaKind::Other)
    }
}

#[derive(Clone, Debug)]
pub struct Vma {
    pub start: u64,
    pub size: u64,
    pub kind: VmaKind,
    pub prot: u32,
    pub phys: u64,
    pub mtype: i32,
    pub name: String,
}

impl Vma {
    pub fn end(&self) -> u64 {
        self.start + self.size
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DmemBlock {
    pub size: u64,
    pub mtype: i32,
}

pub struct MemState {
    pub vmas: BTreeMap<u64, Vma>,
    pub dmem: BTreeMap<u64, DmemBlock>,
    pub flexible_used: u64,
    internal_cursor: u64,
    /// The direct mappings by physical range: (physical start, VA start) ->
    /// physical end. `map`'s aliasing check looks here instead of going over
    /// every mapping, of which there are tens of thousands (the game maps its
    /// memory in 64 KiB pieces), with every lookup waiting behind it.
    dphys: BTreeMap<(u64, u64), u64>,
}

/// The guest mappings. Readers (lookups, and the copies to and from guest memory that hold the mappings stable while they run) share it; mapping, unmapping and protection
/// changes take it alone.
pub static MEM: RwLock<MemState> = RwLock::new(MemState {
    vmas: BTreeMap::new(),
    dmem: BTreeMap::new(),
    dphys: BTreeMap::new(),
    flexible_used: 0,
    internal_cursor: INTERNAL_BASE,
});

/// A shared hold of the guest mappings, for lookups and the copies that need them stable.
pub fn map_read() -> parking_lot::RwLockReadGuard<'static, MemState> {
    MEM.read()
}

/// Copies from the game's memory; what isn't mapped there comes as zeros.
pub fn copy_out(dst: &mut [u8], addr: u64) {
    let end = addr + dst.len() as u64;
    dst.fill(0);
    if !is_guest(addr, dst.len() as u64) {
        return;
    }
    let st = map_read();
    let from = st.find(addr).map_or(addr, |v| v.start);
    for v in st.vmas.range(from..end).map(|(_, v)| v).filter(|v| !v.kind.empty()) {
        let (a, b) = (v.start.max(addr), v.end().min(end));
        if a < b {
            // SAFETY: mapped there, and held mapped.
            unsafe { std::ptr::copy_nonoverlapping(a as *const u8, dst[(a - addr) as usize..].as_mut_ptr(), (b - a) as usize) };
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemError {
    NoSpace,
    Invalid,
    HostFailure(u32),
}

pub fn align_up(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { (v + a - 1) & !(a - 1) }
}
pub fn align_down(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { v & !(a - 1) }
}

pub fn win_prot(prot: u32) -> u32 {
    let cpu = prot & 7;
    let gpu_rw = prot & (PROT_GPU_READ | PROT_GPU_WRITE) != 0;
    let exec = cpu & PROT_CPU_EXEC != 0;
    let write = cpu & PROT_CPU_WRITE != 0 || gpu_rw;
    let read = cpu != 0 || gpu_rw;
    match (read, write, exec) {
        (_, true, true) => PAGE_EXECUTE_READWRITE,
        (_, false, true) => PAGE_EXECUTE_READ,
        (_, true, false) => PAGE_READWRITE,
        (true, false, false) => PAGE_READONLY,
        (false, false, false) => PAGE_NOACCESS,
    }
}

fn last_error() -> u32 {
    unsafe { windows_sys::Win32::Foundation::GetLastError() }
}

/// What is held in a part of this process's memory: where, how much.
fn held(from: u64, to: u64) -> Vec<(u64, u64)> {
    let mut l: Vec<(u64, u64)> = Vec::new();
    let mut at = from;
    while at < to {
        // SAFETY: plain numbers for the system to fill.
        let mut i: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a question about an address of this process.
        if unsafe { VirtualQuery(at as _, &mut i, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let end = (i.BaseAddress as u64 + i.RegionSize as u64).min(to);
        if i.State != MEM_FREE {
            match l.last_mut() {
                Some(b) if b.0 + b.1 == at => b.1 = end - b.0,
                _ => l.push((at, end - at)),
            }
        }
        at = end;
    }
    l
}
fn reserve(from: u64, to: u64, watch: u32) -> bool {
    // SAFETY: a place that is free, or the system says no.
    from < to && !unsafe { VirtualAlloc(from as _, (to - from) as usize, MEM_RESERVE | watch, PAGE_NOACCESS) }.is_null()
}

/// Where NVIDIA's driver puts what DLSS runs on as the device is made: a block of four gigabytes or more, at a place divisible by that. Below the game's range that is here or nowhere, and without one the
/// program ends inside the driver without a word, or there is no device. What else this program asks for fills the places below from the bottom up, and a layer of an overlay's took these on a player's PC. So
/// what of them is free is kept from the start, with some room below, for what the driver takes in that call before it, and given free for that one call and nobody before (`with_room_for_dlss`). (Until 2026-12-29 it
/// was free from before Vulkan's own start on, whose memory, and that of the layers other programs put there, may go there as well: players of another port with an RTX 50 had no DLSS for that,
/// and two of them have it since its 0.3.1, from which this comes: its `mem::with_cuda_window`.)
const DLSS: (u64, u64) = (0x2_0000_0000, GUEST_BASE);
const DLSS_BLOCK: u64 = 4 << 30;
const DLSS_BESIDE: (u64, u64) = (0x1_8000_0000, 0x2_0000_0000);
/// What is kept: where, how much.
static KEPT_FREE: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
fn keep_for_dlss() {
    let mut l = KEPT_FREE.lock();
    for (from, to) in [DLSS, DLSS_BESIDE] {
        let mut at = from;
        for (a, n) in held(from, to).into_iter().chain([(to, 0)]) {
            let end = align_down(a, 0x1_0000);
            if at < end && reserve(at, end, 0) {
                l.push((at, end - at));
            }
            at = at.max(align_up(a + n, 0x1_0000));
        }
    }
    drop(l);
    // To try it out: `SOTC_LOW_TAKEN=<GiB>` takes so much more from the bottom up, as a program that grows, or others' parts in it.
    for _ in 0..std::env::var("SOTC_LOW_TAKEN").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0) * 16 {
        // SAFETY: an own reservation wherever the system has room.
        unsafe { VirtualAlloc(std::ptr::null(), 64 << 20, MEM_RESERVE, PAGE_NOACCESS) };
    }
}
/// Whether one of the blocks DLSS could have is free but for what is kept there.
pub fn has_room_for_dlss() -> bool {
    let kept = KEPT_FREE.lock();
    let within = |l: &[(u64, u64)], b: u64| l.iter().map(|&(a, n)| (a + n).min(b + DLSS_BLOCK).saturating_sub(a.max(b))).sum::<u64>();
    (DLSS.0..DLSS.1).step_by(DLSS_BLOCK as usize).any(|b| within(&held(b, b + DLSS_BLOCK), b) == within(&kept, b))
}
/// `f` with what is kept given free: NVIDIA's driver may take its block in it. `last`: what is left of it isn't kept any more after that. (Else it is again, unless the block is there by then.)
pub fn with_room_for_dlss<R>(last: bool, f: impl FnOnce() -> R) -> R {
    let mut l = std::mem::take(&mut *KEPT_FREE.lock());
    if l.is_empty() {
        return f();
    }
    for &(a, _) in &l {
        // SAFETY: a place `keep_for_dlss` has taken, with nothing in it.
        unsafe { VirtualFree(a as _, 0, MEM_RELEASE) };
    }
    let r = f();
    // (A piece of its own that begins there: what others took may lie side by side as well.)
    let block = (DLSS.0..DLSS.1).step_by(DLSS_BLOCK as usize).find_map(|b| piece(b).filter(|(i, end)| i.State != MEM_FREE && i.AllocationBase as u64 == b && end - b >= DLSS_BLOCK).map(|(_, end)| (b, end - b)));
    match block {
        Some((a, n)) => crate::info!("memory: NVIDIA's driver has what DLSS runs on at {a:#x} ({:.2} GiB)", n as f64 / (1u64 << 30) as f64),
        None if last => {}
        None => {
            // SAFETY: as above, where nothing has come meanwhile.
            l.retain(|&(a, n)| !unsafe { VirtualAlloc(a as _, n as usize, MEM_RESERVE, PAGE_NOACCESS) }.is_null());
            *KEPT_FREE.lock() = l;
        }
    }
    r
}
/// What is at a place of this process, and where it ends: all of one allocation's as one.
fn piece(a: u64) -> Option<(MEMORY_BASIC_INFORMATION, u64)> {
    let look = |a: u64| {
        // SAFETY: plain numbers for the system to fill, and a question about an address of this process.
        let mut i: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        (unsafe { VirtualQuery(a as _, &mut i, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } != 0).then_some((i, i.BaseAddress as u64 + i.RegionSize as u64))
    };
    let (i, mut end) = look(a)?;
    while i.State != MEM_FREE
        && let Some((_, to)) = look(end).filter(|(n, _)| n.State != MEM_FREE && n.AllocationBase == i.AllocationBase)
    {
        end = to;
    }
    Some((i, end))
}
/// What lies below the game's range, in pieces of 32 MiB and more or with a program's module in them, in words: for the log of a PC where the driver found no room.
pub fn low_places() -> String {
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let (mut s, mut free, mut at) = (String::new(), 0, 0x1_0000);
    while at < GUEST_BASE {
        let Some((i, to)) = piece(at) else { break };
        let from = i.BaseAddress as u64;
        let what = match (i.State, i.Type) {
            (MEM_FREE, _) => {
                free += to.min(GUEST_BASE) - from;
                "free".to_string()
            }
            (_, MEM_IMAGE) => crate::exception::module_of(from),
            _ => "taken".into(),
        };
        if to - from >= 32 << 20 || i.State != MEM_FREE && i.Type == MEM_IMAGE {
            s += &format!(", {:.3}+{:.3} {what}", gib(from), gib(to - from));
        }
        at = to;
    }
    format!("{:.2} GiB free below {}{s}", gib(free), GUEST_BASE >> 30)
}

/// Parts of the game's ranges that something else in this process held as it started; the game goes around them.
static AROUND: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
pub fn around() -> Vec<(u64, u64)> {
    AROUND.lock().clone()
}
fn listed(l: &[(u64, u64)]) -> String {
    l.iter().take(16).map(|(a, n)| format!("{a:#x}+{n:#x}")).collect::<Vec<_>>().join(", ")
}

/// Reserves the ranges the game's memory lies in. Must run before anything else allocates widely. What another program's module holds there (overlays, recorders and guards are put into
/// every program as it starts) may be let go of within a moment; if it isn't, the game goes around it. Only where the game's own program has to lie, and in the first stretch that is shown
/// to the card in one piece, nothing may be. (On players' PCs another port met both; the way is its and another port's, 2026-12-24.)
pub fn reserve_guest_range() -> Result<(), String> {
    use crate::native::memory::{CARD, CARD_END, END, START};
    const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    /// So much from `LOW_BASE` on is the game's program and its C library.
    const MODULE_ROOM: u64 = 192 << 20;
    // To try it out: `SOTC_HELD=<place>+<size>,...` (hexadecimal) takes these first.
    if let Ok(l) = std::env::var("SOTC_HELD") {
        let n = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).unwrap_or(0);
        l.split(',').filter_map(|p| p.split_once('+')).for_each(|(a, b)| _ = reserve(n(a), n(a) + n(b), 0));
    }
    let look = || [held(LOW_BASE, LOW_END), held(GUEST_BASE, GUEST_END)].concat();
    let mut l = look();
    for _ in 0..10 {
        if l.is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
        l = look();
    }
    let meets = |from: u64, to: u64| l.iter().any(|&(a, n)| a < to && a + n > from);
    if l.len() > 256 || meets(LOW_BASE, LOW_BASE + MODULE_ROOM) || meets(START, END) {
        return Err(format!("something else holds places the game can't do without: {}", listed(&l)));
    }
    // (Windows notes the writes to the middle part, where memory of the card's kind goes.)
    for (from, to, watch) in [(LOW_BASE, LOW_END, 0), (GUEST_BASE, CARD, 0), (CARD, CARD_END, MEM_WRITE_WATCH), (CARD_END, GUEST_END, 0)] {
        let mut at = from;
        // (The system gives out places by 64 KiB.)
        for &(a, n) in l.iter().filter(|x| x.0 < to && x.0 + x.1 > from).chain([&(to, 0)]) {
            let end = align_down(a, 0x1_0000).max(from);
            if at < end && !reserve(at, end, watch) {
                return Err(format!("reserving {at:#x}-{end:#x} failed (error {}); held: {}", last_error(), listed(&l)));
            }
            at = at.max(align_up(a + n, 0x1_0000)).min(to);
        }
    }
    let mut st = MEM.write();
    for (a, n) in &mut l {
        let (from, to) = (align_down(*a, 0x1_0000), align_up(*a + *n, 0x1_0000));
        (*a, *n) = (from, to - from);
        st.vmas.insert(from, Vma { start: from, size: to - from, kind: VmaKind::Other, prot: 0, phys: 0, mtype: 0, name: "another program's".into() });
    }
    drop(st);
    *AROUND.lock() = l;
    keep_for_dlss();
    Ok(())
}

/// Bytes of the last commit Windows refused for lack of memory (its commit
/// limit: RAM plus page file), 0 if none was refused.
pub static COMMIT_REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn host_commit(addr: u64, size: u64, prot: u32) -> Result<(), MemError> {
    // (What the card sees in place is committed for good.)
    let Some((addr, size)) = crate::native::memory::outside(addr, size) else { return Ok(()) };
    if crate::native::memory::idle(addr, size) {
        return Ok(());
    }
    // A system-managed page file grows when the commit limit is reached, and
    // commits fail while it grows: such a failure is retried for ~3 s.
    // (SOTC_REFUSE_COMMIT=<MiB>: commits of at least that size fail as at the
    // commit limit, to test what the player sees.)
    static REFUSE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let refuse = *REFUSE.get_or_init(|| std::env::var("SOTC_REFUSE_COMMIT").ok().and_then(|v| v.parse::<u64>().ok()).map_or(0, |m| m << 20));
    let mut tries = 0;
    loop {
        let p = if refuse != 0 && size >= refuse {
            unsafe { windows_sys::Win32::Foundation::SetLastError(1455) };
            std::ptr::null_mut()
        } else {
            unsafe { VirtualAlloc(addr as _, size as usize, MEM_COMMIT, win_prot(prot)) }
        };
        if !p.is_null() {
            if tries > 0 {
                crate::info!("memory: {size:#x} bytes at {addr:#x} committed after {tries} retries");
            }
            return Ok(());
        }
        let e = last_error();
        // (ERROR_COMMITMENT_LIMIT, ERROR_NOT_ENOUGH_MEMORY, ERROR_OUTOFMEMORY)
        let short = matches!(e, 1455 | 8 | 14);
        if !short || tries == 12 {
            if short {
                COMMIT_REFUSED.store(size, std::sync::atomic::Ordering::Relaxed);
                crate::error!("memory: Windows refused to commit {size:#x} bytes at {addr:#x} (error {e}: its commit limit, RAM plus page file, is reached)");
            }
            return Err(MemError::HostFailure(e));
        }
        if tries == 0 {
            crate::warn!("memory: committing {size:#x} bytes at {addr:#x} failed with error {e} (commit limit): retrying while Windows grows its page file");
        }
        tries += 1;
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
}

/// Unmaps [start, end): the mappings held alone only while they change; the pages go back to the system after that, with lookups going on (other changes wait).
pub fn unmap(start: u64, end: u64) {
    crate::addrlog::note("unmap", start, end, 0);
    let mut w = MEM.write();
    let gone = w.unmap_vmas(start, end);
    let _held = parking_lot::RwLockWriteGuard::downgrade_to_upgradable(w);
    for (a, n) in gone {
        host_decommit(a, n);
    }
}

fn host_decommit(addr: u64, size: u64) {
    let Some((addr, size)) = crate::native::memory::outside(addr, size) else { return };
    // SAFETY: the game's own memory, unmapped by it.
    unsafe { VirtualFree(addr as _, size as usize, MEM_DECOMMIT) };
}

fn host_protect(addr: u64, size: u64, prot: u32) -> Result<(), MemError> {
    let Some((addr, size)) = crate::native::memory::outside(addr, size) else { return Ok(()) };
    let mut old = 0u32;
    let ok = unsafe { VirtualProtect(addr as _, size as usize, win_prot(prot), &mut old) };
    if ok == 0 { Err(MemError::HostFailure(last_error())) } else { Ok(()) }
}

impl MemState {
    /// Finds a free, aligned range of `size` bytes at or above `hint`.
    pub fn find_free(&self, hint: u64, size: u64, align: u64, limit: u64) -> Option<u64> {
        let align = align.max(PAGE);
        let mut cand = align_up(hint, align);
        for (_, v) in self.vmas.range(..) {
            if v.end() <= cand {
                continue;
            }
            if v.start >= cand + size {
                break;
            }
            cand = align_up(v.end(), align);
        }
        if cand + size <= limit { Some(cand) } else { None }
    }

    pub fn find(&self, addr: u64) -> Option<&Vma> {
        self.vmas.range(..=addr).next_back().map(|(_, v)| v).filter(|v| addr < v.end())
    }

    /// Some mapping (reserved ranges included) overlaps [start, end).
    pub fn any_mapped(&self, start: u64, end: u64) -> bool {
        self.vmas.range(..start).next_back().is_some_and(|(_, v)| v.end() > start) || self.vmas.range(start..end).next().is_some()
    }

    /// Ensures a VMA boundary exists at `addr`.
    fn split_at(&mut self, addr: u64) {
        let Some(v) = self.vmas.range(..addr).next_back().map(|(_, v)| v.clone()) else { return };
        if addr > v.start && addr < v.end() {
            let mut lo = v.clone();
            lo.size = addr - v.start;
            let mut hi = v;
            hi.size = hi.end() - addr;
            if hi.kind == VmaKind::Direct {
                hi.phys += lo.size;
            }
            hi.start = addr;
            // (`lo` keeps the original's key in `dphys`, with its new end.)
            self.dphys_add(&lo);
            self.dphys_add(&hi);
            self.vmas.insert(lo.start, lo);
            self.vmas.insert(hi.start, hi);
        }
    }

    /// Removes the mappings in [start, end), and gives their pages back to the system.
    pub fn unmap_range(&mut self, start: u64, end: u64) {
        for (a, n) in self.unmap_vmas(start, end) {
            host_decommit(a, n);
        }
    }

    /// `unmap_range` without giving the pages back: the ranges whose pages are to go.
    fn unmap_vmas(&mut self, start: u64, end: u64) -> Vec<(u64, u64)> {
        self.split_at(start);
        self.split_at(end);
        let keys: Vec<u64> = self.vmas.range(start..end).map(|(k, _)| *k).collect();
        let mut gone = Vec::new();
        for k in keys {
            if self.vmas[&k].kind == VmaKind::Other {
                continue;
            }
            let v = self.vmas.remove(&k).unwrap();
            self.dphys_remove(&v);
            crate::native::memory::note(v.start, v.end(), false);
            if v.kind != VmaKind::Reserved {
                gone.push((v.start, v.size));
            }
            if v.kind == VmaKind::Flexible {
                self.flexible_used = self.flexible_used.saturating_sub(v.size);
            }
        }
        gone
    }

    /// Maps [addr, addr+size). For fixed mappings any existing mapping there is replaced.
    #[allow(clippy::too_many_arguments)]
    pub fn map(
        &mut self,
        addr: u64,
        size: u64,
        kind: VmaKind,
        prot: u32,
        phys: u64,
        mtype: i32,
        name: &str,
    ) -> Result<u64, MemError> {
        if !is_guest(addr, size) || size == 0 {
            return Err(MemError::Invalid);
        }
        crate::addrlog::note("map", addr, addr + size, prot as u64);
        if self.vmas.range(..addr + size).rev().take_while(|(_, v)| v.end() > addr).any(|(_, v)| v.kind == VmaKind::Other) {
            return Err(MemError::NoSpace);
        }
        if self.any_mapped(addr, addr + size) {
            self.unmap_range(addr, addr + size);
        }
        if kind != VmaKind::Reserved {
            host_commit(addr, size, prot)?;
            if kind != VmaKind::Direct {
                // (Memory that stays committed holds what lay there before; only direct memory may, as on the console.)
                crate::native::memory::zero(addr, size);
            }
            crate::exception::arm_data_watch(addr, addr + size, prot);
        }
        if kind == VmaKind::Direct {
            if let Some(va) = self.dphys_alias(phys, size) {
                crate::warn!("direct memory aliasing: phys {:#x}+{:#x} already mapped at {:#x} (new va {:#x}); contents are NOT shared", phys, size, va, addr);
            }
        }
        if kind == VmaKind::Flexible {
            self.flexible_used += size;
        }
        crate::native::memory::note(addr, addr + size, true);
        let v = Vma { start: addr, size, kind, prot, phys, mtype, name: name.to_string() };
        self.dphys_add(&v);
        self.vmas.insert(addr, v);
        Ok(addr)
    }

    /// `dphys` gets a direct mapping (`Vma`s of other kinds are not kept).
    fn dphys_add(&mut self, v: &Vma) {
        if v.kind == VmaKind::Direct {
            self.dphys.insert((v.phys, v.start), v.phys + v.size);
        }
    }

    /// `dphys` loses a direct mapping.
    fn dphys_remove(&mut self, v: &Vma) {
        if v.kind == VmaKind::Direct {
            self.dphys.remove(&(v.phys, v.start));
        }
    }

    /// The VA of a direct mapping of physical memory overlapping [p, p + n):
    /// one starting inside it, else the one starting last before it when it
    /// reaches in (mappings that overlap each other -- earlier aliasing,
    /// warned about then -- can hide a second one there).
    fn dphys_alias(&self, p: u64, n: u64) -> Option<u64> {
        if let Some((&(_, va), _)) = self.dphys.range((p, 0)..(p + n, 0)).next() {
            return Some(va);
        }
        self.dphys.range(..(p, 0)).next_back().filter(|e| *e.1 > p).map(|e| e.0 .1)
    }

    pub fn protect(&mut self, start: u64, end: u64, prot: u32) -> Result<(), MemError> {
        self.split_at(start);
        self.split_at(end);
        let keys: Vec<u64> = self.vmas.range(start..end).map(|(k, _)| *k).collect();
        for k in keys {
            let v = self.vmas.get_mut(&k).unwrap();
            if v.kind.empty() {
                continue;
            }
            v.prot = prot;
            host_protect(v.start, v.size, prot)?;
            crate::exception::arm_data_watch(v.start, v.start + v.size, prot);
        }
        Ok(())
    }

    pub fn dmem_allocate(&mut self, search_start: u64, search_end: u64, len: u64, align: u64, mtype: i32) -> Option<u64> {
        let align = align.max(PAGE);
        let end_limit = search_end.min(dmem_size());
        let mut cand = align_up(search_start, align);
        for (&s, b) in self.dmem.iter() {
            if s + b.size <= cand {
                continue;
            }
            if s >= cand + len {
                break;
            }
            cand = align_up(s + b.size, align);
        }
        if cand + len > end_limit {
            return None;
        }
        self.dmem.insert(cand, DmemBlock { size: len, mtype });
        Some(cand)
    }

    pub fn dmem_release(&mut self, start: u64, len: u64) {
        let end = start + len;
        let keys: Vec<u64> = self.dmem.range(..end).filter(|(s, b)| **s + b.size > start).map(|(s, _)| *s).collect();
        for s in keys {
            let b = self.dmem.remove(&s).unwrap();
            if s < start {
                self.dmem.insert(s, DmemBlock { size: start - s, mtype: b.mtype });
            }
            if s + b.size > end {
                self.dmem.insert(end, DmemBlock { size: s + b.size - end, mtype: b.mtype });
            }
        }
        // Unmap any virtual mappings of the released physical range.
        let vas: Vec<(u64, u64)> = self
            .vmas
            .values()
            .filter(|v| v.kind == VmaKind::Direct && v.phys < end && start < v.phys + v.size)
            .map(|v| {
                let s = v.start + start.saturating_sub(v.phys);
                let e = v.start + (end.min(v.phys + v.size) - v.phys);
                (s, e)
            })
            .collect();
        for (s, e) in vas {
            self.unmap_range(s, e);
        }
    }

    pub fn dmem_used(&self) -> u64 {
        self.dmem.values().map(|b| b.size).sum()
    }

    /// Largest free direct-memory block within [start, end).
    pub fn dmem_largest_free(&self, start: u64, end: u64) -> (u64, u64) {
        let end = end.min(dmem_size());
        let mut best = (0u64, 0u64);
        let mut cursor = start;
        for (&s, b) in self.dmem.iter() {
            if s + b.size <= cursor {
                continue;
            }
            if s > cursor && s.min(end) > cursor {
                let len = s.min(end) - cursor;
                if len > best.1 {
                    best = (cursor, len);
                }
            }
            cursor = cursor.max(s + b.size);
            if cursor >= end {
                break;
            }
        }
        if end > cursor && end - cursor > best.1 {
            best = (cursor, end - cursor);
        }
        best
    }

    /// Allocates runtime-owned guest-visible memory (stub code, HLE data objects).
    pub fn alloc_internal(&mut self, size: u64, prot: u32, name: &str) -> Result<u64, MemError> {
        let size = align_up(size, PAGE);
        let addr = self.find_free(self.internal_cursor, size, PAGE, INTERNAL_END).ok_or(MemError::NoSpace)?;
        self.map(addr, size, VmaKind::Internal, prot, 0, 0, name)?;
        self.internal_cursor = addr + size;
        Ok(addr)
    }
}

/// Simple bump allocator over internal guest memory for small HLE-owned objects.
pub struct GuestArena {
    cur: u64,
    end: u64,
}

pub static ARENA: Mutex<GuestArena> = Mutex::new(GuestArena { cur: 0, end: 0 });

pub fn arena_alloc(size: u64, align: u64) -> u64 {
    let mut a = ARENA.lock();
    let mut p = align_up(a.cur, align.max(8));
    if a.cur == 0 || p + size > a.end {
        let chunk = align_up(size.max(1 << 20), PAGE);
        let base = MEM
            .write()
            .alloc_internal(chunk, PROT_CPU_READ | PROT_CPU_WRITE, "hle-arena")
            .expect("internal arena exhausted");
        a.cur = base;
        a.end = base + chunk;
        p = align_up(a.cur, align.max(8));
    }
    a.cur = p + size;
    p
}

/// Copies a NUL-terminated string into the guest arena and returns its address.
pub fn arena_cstr(s: &str) -> u64 {
    let p = arena_alloc(s.len() as u64 + 1, 1);
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), p as *mut u8, s.len());
        *((p + s.len() as u64) as *mut u8) = 0;
    }
    p
}

/// Control `memmap`: the process's memory in the log -- the guest mappings
/// by kind (and the largest), committed private memory in the guest ranges
/// (how much of it resident) and outside them (the largest allocations; all
/// of them by protection), mapped files and images, the process's commit and
/// working set. (What lies on the card: `native files`.)
pub fn report() {
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX, PSAPI_WORKING_SET_EX_INFORMATION, QueryWorkingSetEx};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mib = |b: u64| b as f64 / (1 << 20) as f64;
    // The title's mappings.
    {
        let m = map_read();
        let mut by_kind: std::collections::BTreeMap<String, (u64, usize)> = std::collections::BTreeMap::new();
        let mut largest: Vec<(u64, u64, String, VmaKind)> = Vec::new();
        for v in m.vmas.values() {
            let e = by_kind.entry(format!("{:?}", v.kind)).or_default();
            e.0 += v.size;
            e.1 += 1;
            largest.push((v.size, v.start, v.name.clone(), v.kind));
        }
        largest.sort_by(|a, b| b.0.cmp(&a.0));
        let kinds: Vec<String> = by_kind.iter().map(|(k, (b, n))| format!("{k} {:.0} MiB in {n}", mib(*b))).collect();
        crate::info!("memmap: guest mappings: {}; direct memory allocated {:.0} of {:.0} MiB, flexible {:.0} MiB", kinds.join(", "), mib(m.dmem_used()), mib(dmem_size()), mib(m.flexible_used));
        for (size, start, name, kind) in largest.iter().take(12) {
            crate::info!("memmap:   {start:#x} {:.1} MiB {kind:?} '{name}'", mib(*size));
        }
    }
    // The address space by committed region.
    let (mut private_guest, mut private_other, mut mapped, mut image) = (0u64, 0u64, 0u64, 0u64);
    let mut guest_regions: Vec<(u64, u64)> = Vec::new();
    let mut other: std::collections::HashMap<u64, (u64, u32)> = std::collections::HashMap::new();
    let mut addr: u64 = 0x10000;
    loop {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(addr as _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let (base, size) = (mbi.BaseAddress as u64, mbi.RegionSize as u64);
        if mbi.State == MEM_COMMIT {
            match mbi.Type {
                MEM_MAPPED => mapped += size,
                MEM_IMAGE => image += size,
                _ => {
                    if is_guest(base, size) {
                        private_guest += size;
                        guest_regions.push((base, size));
                    } else {
                        private_other += size;
                        let e = other.entry(mbi.AllocationBase as u64).or_insert((0, mbi.Protect));
                        e.0 += size;
                    }
                }
            }
        }
        addr = base.saturating_add(size.max(0x1000));
        if addr >= 0x7FFF_FFFF_0000 {
            break;
        }
    }
    // Resident pages of the guest's committed memory (in chunks).
    let mut resident = 0u64;
    let mut buf: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = Vec::new();
    for &(base, size) in &guest_regions {
        let mut a = base;
        while a < base + size {
            let n = (((base + size - a) >> 12) as usize).min(1 << 16);
            buf.clear();
            buf.extend((0..n).map(|i| {
                let mut e: PSAPI_WORKING_SET_EX_INFORMATION = unsafe { std::mem::zeroed() };
                e.VirtualAddress = (a + ((i as u64) << 12)) as *mut _;
                e
            }));
            if unsafe { QueryWorkingSetEx(GetCurrentProcess(), buf.as_mut_ptr() as *mut _, (n * std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32) } != 0 {
                resident += buf.iter().filter(|e| unsafe { e.VirtualAttributes.Flags } & 1 != 0).count() as u64 * 4096;
            }
            a += (n as u64) << 12;
        }
    }
    crate::info!(
        "memmap: committed private memory {:.0} MiB in the guest ranges ({:.0} MiB of it resident) and {:.0} MiB outside them; mapped files {:.0} MiB, images {:.0} MiB",
        mib(private_guest),
        mib(resident),
        mib(private_other),
        mib(mapped),
        mib(image)
    );
    let mut v: Vec<(u64, (u64, u32))> = other.into_iter().collect();
    v.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    let mut by_prot: std::collections::BTreeMap<u32, (u64, usize)> = std::collections::BTreeMap::new();
    for (_, (bytes, prot)) in &v {
        let e = by_prot.entry(*prot).or_default();
        e.0 += bytes;
        e.1 += 1;
    }
    let prots: Vec<String> = by_prot.iter().map(|(p, (b, n))| format!("protection {p:#x}: {:.0} MiB in {n}", mib(*b))).collect();
    crate::info!("memmap:   outside the guest ranges by protection: {}", prots.join(", "));
    for (base, (bytes, prot)) in v.iter().take(16) {
        crate::info!("memmap:   outside: allocation {base:#x} {:.1} MiB committed (protection {prot:#x})", mib(*bytes));
    }
    let mut pmc: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    if unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc as *mut _ as *mut _, pmc.cb) } != 0 {
        crate::info!(
            "memmap: process: commit (private bytes) {:.0} MiB, working set {:.0} MiB (peak {:.0} MiB), page faults {}",
            mib(pmc.PrivateUsage as u64),
            mib(pmc.WorkingSetSize as u64),
            mib(pmc.PeakWorkingSetSize as u64),
            pmc.PageFaultCount
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_game_goes_around_what_others_hold() {
        let mut m = MemState { vmas: BTreeMap::new(), dmem: BTreeMap::new(), flexible_used: 0, internal_cursor: INTERNAL_BASE, dphys: BTreeMap::new() };
        let base = 0x90_0000_0000u64;
        m.vmas.insert(base + 0x10_0000, Vma { start: base + 0x10_0000, size: 0x20_0000, kind: VmaKind::Other, prot: 0, phys: 0, mtype: 0, name: String::new() });
        assert_eq!(m.find_free(base, 0x8_0000, 0, GUEST_END), Some(base));
        assert_eq!(m.find_free(base, 0x18_0000, 0, GUEST_END), Some(base + 0x30_0000));
        // Neither mapped over nor taken away.
        assert!(matches!(m.map(base + 0x20_0000, PAGE, VmaKind::Reserved, 0, 0, 0, ""), Err(MemError::NoSpace)));
        assert!(m.map(base, PAGE, VmaKind::Reserved, 0, 0, 0, "").is_ok());
        m.unmap_vmas(base, base + 0x100_0000);
        assert!(m.find(base + 0x20_0000).is_some_and(|v| v.kind == VmaKind::Other) && m.find(base).is_none());
    }

    /// The direct mappings' physical-range index (`MemState::dphys`): its
    /// overlap answers, and splits keeping both halves with their ranges.
    #[test]
    fn direct_mapping_index() {
        let mut s = MemState { vmas: BTreeMap::new(), dmem: BTreeMap::new(), flexible_used: 0, internal_cursor: INTERNAL_BASE, dphys: BTreeMap::new() };
        let va = 0x10_0000_0000u64;
        let v = Vma { start: va, size: 0x10000, kind: VmaKind::Direct, prot: 3, phys: 0x20_0000, mtype: 0, name: String::new() };
        s.dphys_add(&v);
        s.vmas.insert(va, v.clone());
        assert_eq!(s.dphys_alias(0x20_0000, 0x1000), Some(va));
        assert_eq!(s.dphys_alias(0x20_8000, 0x1000), Some(va));
        assert_eq!(s.dphys_alias(0x1F_0000, 0x2_0000), Some(va));
        assert_eq!(s.dphys_alias(0x21_0000, 0x1000), None);
        assert_eq!(s.dphys_alias(0x1F_0000, 0x1_0000), None);
        // (Flexible and reserved mappings are not indexed.)
        s.dphys_add(&Vma { start: va + 0x10_0000, size: 0x10000, kind: VmaKind::Flexible, prot: 3, phys: 0x40_0000, mtype: 0, name: String::new() });
        assert_eq!(s.dphys_alias(0x40_0000, 0x1000), None);
        s.split_at(va + 0x8000);
        assert_eq!(s.dphys.len(), 2);
        assert_eq!(s.dphys.get(&(0x20_0000, va)), Some(&0x20_8000));
        assert_eq!(s.dphys.get(&(0x20_8000, va + 0x8000)), Some(&0x21_0000));
        assert_eq!(s.dphys_alias(0x20_c000, 0x1000), Some(va + 0x8000));
        let hi = s.vmas.remove(&(va + 0x8000)).unwrap();
        s.dphys_remove(&hi);
        assert_eq!(s.dphys_alias(0x20_c000, 0x1000), None);
        assert_eq!(s.dphys_alias(0x20_4000, 0x1000), Some(va));
        assert_eq!((s.vmas.len(), s.dphys.len()), (1, 1));
        // (A mapping reaching in, one starting inside, none.)
        assert!(s.any_mapped(va + 0x4000, va + 0x5000));
        assert!(s.any_mapped(va - 0x1000, va + 0x1000));
        assert!(!s.any_mapped(va + 0x8000, va + 0x9000));
        assert!(!s.any_mapped(va - 0x2000, va));
    }
}
