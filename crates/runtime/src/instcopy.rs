//! The title's GPU copies of its objects' instance data (read in Ghidra on
//! 2026-11-09; docs/TOOLS.md "Ghidra"). Its copy helper (+0x928f0: a
//! dispatch of its pattern-copy kernel, `dst[i] = src[i % m]`, with the
//! destination, its dword count, the source and its count) is called per
//! dirty object by "Update GPU Data / InstanceData" (+0x118100): for each
//! type-1 object (+0x123410) two 128-byte blocks -- its transform and the
//! previous one, flags; its buffers' descriptors and lighting data -- are
//! written into the per-frame ring and copied into the object's instance
//! buffers. The setters mark an object dirty whenever they are called, so
//! about half of the copies bring the bytes their destination already holds
//! (49% at colossus 13, ~1,100 copies a frame there; 42-47% elsewhere, ~200
//! a frame), and each costs the graphics CP a dispatch -- all of them a
//! fifth of colossus 13's frame in replays. Nothing else writes those
//! buffers (traced frames at the Shrine and colossus 13).
//!
//! `tune copy_skip N` (60; 0: off): the type-1 handler's copies whose bytes
//! equal the last block copied to their destination are left out -- the
//! helper returns at once -- except once every N frames per destination (a
//! refresh, should the memory there have been reused for something else).
//! Colossus 13: ~1,100 dispatches a frame fewer, standing -10.5%, walking
//! -11.6% (LOG 2026-11-09 night, later).
//! `SOTC_COPY_PROBE=1` (a diagnostic) adds, per call site, the dwords that
//! changed.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The copy helper's entry (`push rbp; mov rbp,rsp; push r15`).
const HELPER: (u64, &[u8]) = (0x928f0, &[0x55, 0x48, 0x89, 0xE5, 0x41, 0x57]);
/// The type-1 instance-data handler (its calls are the instance copies).
const TYPE1: (u64, u64) = (0x123410, 0x123410 + 1017);
/// Blocks compared, at most (dwords).
const MAX_WORDS: usize = 32;
/// Dwords the handler leaves unwritten in a call site's block (whatever the
/// ring held there: no shader can rely on them), not compared: the second
/// block's 1-3 (its dword 0 is set to 0, 4-31 filled; the probe saw only
/// 1-3 change there, run 20261109-193017).
const PADDING: [(u64, u32); 1] = [(0x123788, 0b1110)];

static BASE: AtomicU64 = AtomicU64::new(0);
static INSTALLED: AtomicBool = AtomicBool::new(false);
static PROBE: AtomicBool = AtomicBool::new(false);

/// What a destination last received by a copy that ran, and the frame of
/// that copy.
struct Dest {
    words: [u32; MAX_WORDS],
    n: u8,
    frame: u64,
}

struct State {
    dests: HashMap<u64, Dest>,
    /// (Probe) per call site: calls, unchanged, per dword how often it changed.
    sites: HashMap<u64, (u64, u64, [u32; MAX_WORDS])>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// The type-1 handler's copies, those unchanged at their destination, those
/// left out, those run as refreshes.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub fn install(p: &mut crate::patch::Patcher) {
    if std::env::var("SOTC_COPY_HOOK").is_ok_and(|v| v == "0") {
        return;
    }
    BASE.store(p.base, Ordering::Relaxed);
    PROBE.store(std::env::var("SOTC_COPY_PROBE").is_ok_and(|v| v == "1"), Ordering::Relaxed);
    let f = check as extern "sysv64" fn(u64, u64, u64, u64, u64) -> u32 as usize as u64;
    match p.detour(HELPER.0, HELPER.1, |at| hook_code(at, f)) {
        Ok(_) => {
            INSTALLED.store(true, Ordering::Relaxed);
            crate::info!("instance copies: the title's copy helper +{:#x} hooked; tune copy_skip {}", HELPER.0, crate::tune::get(crate::tune::COPY_SKIP));
        }
        Err(e) => crate::warn!("instance copies: not hooked: {e}"),
    }
}

/// At the helper's entry (rdi context, rsi destination, edx its dwords, rcx
/// source, r8d its dwords; [rsp] the return address): `check(destination,
/// dwords, source, dwords, return address)`, every register kept; a nonzero
/// answer returns from the helper at once (the stack is as at its entry).
fn hook_code(at: u64, f: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let ef = |e: IcedError| e.to_string();
    let mut a = CodeAssembler::new(64).map_err(ef)?;
    let mut skip = a.create_label();
    let mut go_on = a.create_label();
    let saved = [rdi, rsi, rdx, rcx, r8, r9, rax, r10, r11];
    for r in saved {
        a.push(r).map_err(ef)?;
    }
    a.mov(rax, qword_ptr(rsp + 8 * saved.len() as i32)).map_err(ef)?;
    a.mov(rdi, rsi).map_err(ef)?;
    a.mov(rsi, rdx).map_err(ef)?;
    a.mov(rdx, rcx).map_err(ef)?;
    a.mov(rcx, r8).map_err(ef)?;
    a.mov(r8, rax).map_err(ef)?;
    a.push(rbx).map_err(ef)?;
    a.mov(rbx, rsp).map_err(ef)?;
    a.and(rsp, -16).map_err(ef)?;
    a.mov(rax, f).map_err(ef)?;
    a.call(rax).map_err(ef)?;
    // (Flags survive the moves and pops below.)
    a.test(eax, eax).map_err(ef)?;
    a.mov(rsp, rbx).map_err(ef)?;
    a.pop(rbx).map_err(ef)?;
    for r in saved.iter().rev() {
        a.pop(*r).map_err(ef)?;
    }
    a.jnz(skip).map_err(ef)?;
    a.jmp(go_on).map_err(ef)?;
    a.set_label(&mut skip).map_err(ef)?;
    a.ret().map_err(ef)?;
    a.set_label(&mut go_on).map_err(ef)?;
    a.nop().map_err(ef)?;
    a.assemble(at).map_err(ef)
}

/// 1: leave this copy out.
extern "sysv64" fn check(dst: u64, dst_dwords: u64, src: u64, src_dwords: u64, ret: u64) -> u32 {
    let rel = ret.wrapping_sub(BASE.load(Ordering::Relaxed));
    if !(TYPE1.0..TYPE1.1).contains(&rel) {
        return 0;
    }
    // (Plain copies of up to 32 dwords: the period equals the count.)
    let n = src_dwords as u32;
    if n == 0 || n as usize > MAX_WORDS || dst_dwords as u32 != n || !crate::mem::is_guest(src, n as u64 * 4) {
        return 0;
    }
    let mut words = [0u32; MAX_WORDS];
    for (i, w) in words.iter_mut().take(n as usize).enumerate() {
        *w = unsafe { std::ptr::read_volatile((src + i as u64 * 4) as *const u32) };
    }
    let every = crate::tune::get(crate::tune::COPY_SKIP).max(0) as u64;
    let frame = crate::gpu::FRAMES.load(Ordering::Relaxed);
    let probe = PROBE.load(Ordering::Relaxed);
    let pad = PADDING.iter().find(|p| p.0 == rel).map_or(0, |p| p.1);
    let equal = |d: &Dest| d.n as u32 == n && (0..n as usize).all(|k| pad >> k & 1 != 0 || d.words[k] == words[k]);
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(|| State { dests: HashMap::new(), sites: HashMap::new() });
    let (same, skip) = match st.dests.get_mut(&dst) {
        Some(d) if equal(d) => {
            if every > 0 && frame.wrapping_sub(d.frame) < every {
                (true, true)
            } else {
                d.frame = frame;
                (true, false)
            }
        }
        old => {
            if probe {
                let e = st.sites.entry(rel).or_insert((0, 0, [0; MAX_WORDS]));
                if let Some(d) = old.as_ref().filter(|d| d.n as u32 == n) {
                    for k in 0..n as usize {
                        e.2[k] += (d.words[k] != words[k]) as u32;
                    }
                }
            }
            st.dests.insert(dst, Dest { words, n: n as u8, frame });
            (false, false)
        }
    };
    if probe {
        let e = st.sites.entry(rel).or_insert((0, 0, [0; MAX_WORDS]));
        e.0 += 1;
        e.1 += same as u64;
    }
    drop(g);
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    COUNTS[1].fetch_add(same as u64, Ordering::Relaxed);
    COUNTS[2].fetch_add(skip as u64, Ordering::Relaxed);
    COUNTS[3].fetch_add((same && !skip) as u64, Ordering::Relaxed);
    skip as u32
}

/// The per-second report's line (None when not hooked).
pub fn report() -> Option<String> {
    if !INSTALLED.load(Ordering::Relaxed) {
        return None;
    }
    let v: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
    if v[0] == 0 {
        return None;
    }
    let mut g = STATE.lock();
    let st = g.as_mut()?;
    let mut line = format!(
        "title instance copies/s: {} ({} unchanged at their destination: {} left out, {} run as refreshes; tune copy_skip {}); {} destinations",
        v[0],
        v[1],
        v[2],
        v[3],
        crate::tune::get(crate::tune::COPY_SKIP),
        st.dests.len()
    );
    if PROBE.load(Ordering::Relaxed) {
        let mut sites: Vec<(u64, (u64, u64, [u32; MAX_WORDS]))> = st.sites.drain().collect();
        sites.sort_by_key(|x| x.0);
        for (site, (calls, same, diff)) in sites {
            let d: Vec<String> = diff.iter().enumerate().filter(|(_, c)| **c > 0).map(|(k, c)| format!("{k}:{c}")).collect();
            line.push_str(&format!("; site +{site:#x}: {calls} calls, {same} unchanged, dwords changed [{}]", d.join(" ")));
        }
    }
    Some(line)
}
