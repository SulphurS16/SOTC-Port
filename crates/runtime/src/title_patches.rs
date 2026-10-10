//! Title code patches for another port (CUSA03173, main module of update 01.09):
//! frame rates other than the title's fixed 30 fps with game speed kept
//! right. `BB_FPS=<n>` (15..=240) caps the frame rate at n, `BB_FPS=0` runs
//! uncapped; in both the game steps by the measured frame time, up to
//! `BB_DT_MAX_MS` per frame (default 50: game speed stays real-time down to
//! 20 fps, longer frames such as hitches slow it down; 33.3 restores the
//! console's slowdown below 30 fps). Unset: the title's own behavior (fixed
//! 1/30 s steps).
//!
//! How the title paces and steps frames (found by tracing and disassembly):
//! * The engine's frame timer (the object `[main+0x55404F8]`) ends every frame
//!   by spinning on `gettimeofday` until its target frame time (`+0x18`,
//!   1/30 s in the gameplay modes) has passed since the previous frame
//!   (0x2034770), then stores the measured frame time in seconds (`+0x264`)
//!   and a 16-frame average rate (`+0x2B8`). The title sets the video flip
//!   rate to 60 Hz; this spin is the only cap. Mode 2 of the timer's own mode
//!   switch already targets 1/60 s.
//! * The frame function (0x2018dc0) then steps the game through the task
//!   manager with an update record `{vtable 0x52EFD40, dt}` whose dt is the
//!   constant 1/30 (0x2018e36); a second per-frame stepper (0x1e2bcd1, via
//!   0x1549731) builds the same record for another manager. Game logic thus
//!   advances 1/30 s per frame whatever the frame rate: unlocking the cap
//!   alone runs the game fast (measured: a 1.2 s walk covered ~1.5x the
//!   distance at ~45 fps).
//!
//! * Further per-frame steps of 1/30 s (breakpoint survey of all 126 sites
//!   using the constant, 3 minutes in Old Yharnam with enemies): a virtual
//!   `Update(1/30)` (0x1f77d4a); a periodic timer `t += 1/30` (0x12a4416);
//!   per-object updates (0x1515ec0) passing 1/30 to 0x1811040 / 0x1811650 /
//!   0x180df90, which add it to an object timer. Other uses there convert
//!   frame counts authored at 30 fps to seconds (`count * 1/30`: 0x12ab70c,
//!   0x12abe6f, 0x12abed7, 0xf1e64e) or set a minimum blend time (0xee596a):
//!   those stay (0x1dbc308 sizes the direction history below). A second survey
//!   (boot and title menus, in-game menu) found one more update record with
//!   dt 1/30 (0x1ab54d9, boot/title phase) and only conversions otherwise.
//! * Physics: the game steps its Havok world (hknp; `stepCollide` 0xb597d0,
//!   which re-derives the solver's step info from the step input every step,
//!   0xb59cc0) with a step input whose `m_deltaTime` is the constant 1/30
//!   (0x17f9b71, built per physics step): unpatched, physics would run at
//!   twice its speed at 60 fps. (The surveys missed it: their site list had
//!   that breakpoint two bytes into the instruction.)
//! * A per-character direction history (0x1dbbd00; updated with the
//!   character's own record: every frame, or for distant characters less
//!   often with the accumulated dt) keeps the last 30 vectors in a ring and
//!   sums a window sized for the time step: `n = count * (1/30) / dt`
//!   entries for a span of `count` 30 fps frames (0x1dbc308; count measured
//!   1-29 in Cainhurst). The window's start never moves backwards (it is
//!   the maximum of `idx - n` and the previous start), so with n >= 30 it
//!   stops advancing and the sums cycle over stale entries; and the summing
//!   loop stops after `count` entries, the older part of the window when
//!   n > count. Correct whenever dt >= 1/30, i.e. always on the console; at
//!   60 fps count >= 15 gives n >= 30.
//!
//! Patches: the timer's target becomes 1/n in every mode; both update records
//! get the frame's measured duration, clamped to [1/240, 1/30] s (never a
//! larger step than the original's; below 30 fps the game slows down as it
//! does on the console), which the main record's trampoline also stores in a
//! "dt cell" next to the module; the further per-frame steps read the cell
//! instead of the 1/30 constant; the direction history's loop sums its n
//! entries (n clamped to 29, the ring's capacity). Each patch site is
//! checked against the original bytes and skipped, with a warning, if they
//! differ.

use crate::patch::Patcher;

/// Pointer to the engine frame timer (module offset).
const FRAME_TIMER_GLOBAL: u64 = 0x55404F8;
/// Frame timer: measured duration of the last frame (f32 seconds).
const FT_LAST_FRAME: u32 = 0x264;
/// 1/30 as f32 bits.
const THIRTIETH: u32 = 0x3D08_8889;

/// `mov dword ptr [reg+0x18], imm32` writes of the frame timer's target
/// (offset of the instruction, bytes before the immediate).
const TARGET_SITES: [(u64, &[u8]); 5] = [
    (0x2034608, &[0x41, 0xC7, 0x45, 0x18]),
    (0x2034840, &[0x41, 0xC7, 0x44, 0x24, 0x18]),
    (0x203485A, &[0x41, 0xC7, 0x44, 0x24, 0x18]),
    (0x203487E, &[0x41, 0xC7, 0x44, 0x24, 0x18]),
    (0x20348B3, &[0x41, 0xC7, 0x44, 0x24, 0x18]),
];

/// `mov dword ptr [rbp+disp], 1/30` stores of a time step (offset,
/// instruction bytes): the frame function's update record, the second
/// gameplay stepper's, a virtual update running in the boot/title phase, and
/// the Havok world step input's `m_deltaTime`.
const DT_SITES: [(u64, &[u8]); 4] = [
    (0x2018E36, &[0xC7, 0x45, 0xC8, 0x89, 0x88, 0x08, 0x3D]),
    (0x1E2BCD1, &[0xC7, 0x85, 0x48, 0xFE, 0xFF, 0xFF, 0x89, 0x88, 0x08, 0x3D]),
    (0x1AB54D9, &[0xC7, 0x45, 0xE0, 0x89, 0x88, 0x08, 0x3D]),
    (0x17F9B71, &[0xC7, 0x45, 0xB8, 0x89, 0x88, 0x08, 0x3D]),
];

/// RIP-relative loads of a 1/30 constant that are per-frame time steps
/// (`vmovss`/`vaddss xmm, [rip+disp32]`): redirected to the dt cell.
const CELL_SITES: [u64; 4] = [0x1F77D4A, 0x12A4416, 0x1515FAB, 0x1516030];

/// 0x1515f69: `vmovss xmm0, [1/30]` (the dt argument) followed by
/// `vmulss xmm1, xmm1, xmm0` (a frame count to seconds, must stay 1/30).
const SPLIT_SITE: (u64, &[u8]) = (0x1515F69, &[0xC5, 0xFA, 0x10, 0x05, 0xF3, 0x03, 0x41, 0x03, 0xC5, 0xF2, 0x59, 0xC8]);

/// 0x1dbc32f: `cmp eax, 1; mov esi, 1; cmova esi, eax` (esi = the window's
/// entry count n) then `mov eax, [r13+0x248]` (0x1dbc33a, replaced by a jump
/// to a trampoline that clamps n and makes it the loop bound in edx), and the
/// loop's `cmp esi, edx` (0x1dbc3c2).
const HISTORY_SITE: (u64, &[u8]) = (0x1DBC32F, &[0x83, 0xF8, 0x01, 0xBE, 0x01, 0x00, 0x00, 0x00, 0x0F, 0x47, 0xF0, 0x41, 0x8B, 0x85, 0x48, 0x02, 0x00, 0x00]);
const HISTORY_LOOP: (u64, &[u8]) = (0x1DBC3C2, &[0x39, 0xD6]);

/// The title's own measured duration of its last frame in ms (its frame
/// timer's `+0x264`), once the timer exists; another port's main module only.
pub fn guest_frame_ms() -> Option<f32> {
    use std::sync::atomic::{AtomicU64, Ordering};
    // Address of the timer pointer: 0 = not resolved yet, 1 = not this title.
    static GLOBAL: AtomicU64 = AtomicU64::new(0);
    let mut g = GLOBAL.load(Ordering::Relaxed);
    if g == 0 {
        let m = crate::loader::main_module()?;
        g = if m.name == "SPRJ_ps4_Master_LTO" { m.base + FRAME_TIMER_GLOBAL } else { 1 };
        GLOBAL.store(g, Ordering::Relaxed);
    }
    if g == 1 {
        return None;
    }
    // SAFETY: a pointer-sized global of the loaded main module; the timer it
    // points to (when set) lives as long as the title.
    let timer = unsafe { *(g as *const u64) };
    if timer == 0 {
        return None;
    }
    let bits = unsafe { *((timer + FT_LAST_FRAME as u64) as *const u32) };
    Some(f32::from_bits(bits) * 1000.0)
}

/// The requested frame rate (`BB_FPS`): a cap of 15..=240, or 0 for
/// uncapped; None (the title's own fixed steps) when unset or invalid.
pub fn target_fps() -> Option<u32> {
    static FPS: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *FPS.get_or_init(|| {
        let v = std::env::var("BB_FPS").ok()?;
        let n: u32 = v.trim().parse().ok()?;
        if n == 0 || (15..=240).contains(&n) {
            Some(n)
        } else {
            crate::warn!("BB_FPS={v}: expected 15..240 or 0 (uncapped): the title's own 30 fps");
            None
        }
    })
}

/// The longest step the game takes in one frame, in seconds
/// (`BB_DT_MAX_MS`, 20..=100 ms; default 50 ms). Measured at a 20 fps cap
/// (`BB_FPS=20`, every frame a 50 ms step): walking covers the 30 fps
/// baseline's distance segment by segment, and a 2-minute fight with kills
/// (Havok, cloth and ragdolls at 50 ms steps) ran without a crash or
/// visible physics trouble; with 33.3 ms the game ran at 2/3 speed.
fn dt_max() -> f32 {
    std::env::var("BB_DT_MAX_MS").ok().and_then(|v| v.trim().parse::<f32>().ok()).map_or(0.05, |ms| ms.clamp(20.0, 100.0) / 1000.0)
}

/// Patch groups left out for A/B tests (`BB_FPS_SKIP=havok,history`).
fn skipped(group: &str) -> bool {
    let skip = std::env::var("BB_FPS_SKIP").is_ok_and(|v| v.split(',').any(|g| g.trim() == group));
    if skip {
        crate::warn!("BB_FPS: '{group}' patch left out (BB_FPS_SKIP)");
    }
    skip
}

/// Applies the frame-rate patches to the main module (before its pages are
/// made executable).
pub fn apply(p: &mut Patcher, name: &str) {
    let Some(fps) = target_fps() else { return };
    if name != "SPRJ_ps4_Master_LTO" {
        crate::warn!("BB_FPS={fps}: main module '{name}' is not another port's: no frame-rate patches");
        return;
    }
    // Uncapped: a 1 ms target, the limiter's spin returns at once.
    let target = if fps == 0 { 0.001f32 } else { 1.0 / fps as f32 }.to_bits();
    let mut applied = 0;
    for (off, prefix) in TARGET_SITES {
        let at = off as usize;
        let n = prefix.len();
        let old = p.image.get(at + n..at + n + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
        if p.image.get(at..at + n) != Some(prefix) || !(old == THIRTIETH || old == 0x3C88_8889) {
            crate::warn!("BB_FPS: frame timer target site {off:#x} does not match (another title version?): skipped");
            continue;
        }
        // A cap never slows a mode below its own rate (mode 2 runs at 60),
        // except test caps under 30 (simulated slow frames).
        let new = if fps != 0 && fps < 30 { target } else { target.min(old) };
        p.image[at + n..at + n + 4].copy_from_slice(&new.to_le_bytes());
        applied += 1;
    }
    let timer = p.base + FRAME_TIMER_GLOBAL;
    let (min, max) = ((1.0f32 / 240.0).min(f32::from_bits(target)).to_bits(), dt_max().to_bits());
    let Some(cell) = p.alloc_data(&THIRTIETH.to_le_bytes()) else {
        crate::warn!("BB_FPS: no trampoline space: no frame-rate patches");
        return;
    };
    for (i, (off, orig)) in DT_SITES.into_iter().enumerate() {
        if off == 0x17F9B71 && skipped("havok") {
            continue;
        }
        let at = off as usize;
        if p.image.get(at..at + orig.len()) != Some(orig) {
            crate::warn!("BB_FPS: update-record dt site {off:#x} does not match (another title version?): skipped");
            continue;
        }
        // The record's rbp displacement (disp8 or disp32 form).
        let disp: i32 = if orig[1] == 0x45 { orig[2] as i8 as i32 } else { i32::from_le_bytes(orig[2..6].try_into().unwrap()) };
        let site = p.base + off;
        let back = site + orig.len() as u64;
        let Some(t) = dt_trampoline(p, timer, min, max, disp, back, (i == 0).then_some(cell)) else {
            crate::warn!("BB_FPS: no trampoline space for {off:#x}: skipped");
            continue;
        };
        let rel = i32::try_from(t as i64 - (site as i64 + 5)).expect("trampoline within 2 GiB");
        p.image[at] = 0xE9;
        p.image[at + 1..at + 5].copy_from_slice(&rel.to_le_bytes());
        for b in &mut p.image[at + 5..at + orig.len()] {
            *b = 0xCC; // never executed: the trampoline returns past them
        }
        applied += 1;
    }
    for off in CELL_SITES {
        if retarget_to_cell(p, off, cell) {
            applied += 1;
        } else {
            crate::warn!("BB_FPS: per-frame step site {off:#x} does not match (another title version?): skipped");
        }
    }
    if split_site(p, cell) {
        applied += 1;
    } else {
        crate::warn!("BB_FPS: per-object step site {:#x} does not match (another title version?): skipped", SPLIT_SITE.0);
    }
    if skipped("history") {
    } else if history_site(p) {
        applied += 1;
    } else {
        crate::warn!("BB_FPS: direction history site {:#x} does not match (another title version?): skipped", HISTORY_SITE.0);
    }
    crate::info!(
        "BB_FPS={fps}: {applied} of {} frame-rate patches applied (frame timer target {:.6} s; game steps by the measured frame time, clamped to {:.2}..{:.1} ms; dt cell at {cell:#x})",
        TARGET_SITES.len() + DT_SITES.len() + CELL_SITES.len() + 2,
        f32::from_bits(target),
        f32::from_bits(min) * 1000.0,
        f32::from_bits(max) * 1000.0
    );
}

/// Decodes the instruction at module offset `off`; if it reads a 1/30
/// constant RIP-relative, points that operand at the dt cell instead.
fn retarget_to_cell(p: &mut Patcher, off: u64, cell: u64) -> bool {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic};
    let at = off as usize;
    let Some(bytes) = p.image.get(at..at + 15) else { return false };
    let mut d = Decoder::with_ip(64, bytes, p.base + off, DecoderOptions::NONE);
    let ins = d.decode();
    if !matches!(ins.mnemonic(), Mnemonic::Vmovss | Mnemonic::Vaddss) || !ins.is_ip_rel_memory_operand() {
        return false;
    }
    let target = ins.ip_rel_memory_address();
    let k = (target - p.base) as usize;
    if p.image.get(k..k + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())) != Some(THIRTIETH) {
        return false;
    }
    let co = d.get_constant_offsets(&ins);
    if co.displacement_size() != 4 {
        return false;
    }
    let Ok(rel) = i32::try_from(cell as i64 - ins.next_ip() as i64) else { return false };
    let dpos = at + co.displacement_offset();
    p.image[dpos..dpos + 4].copy_from_slice(&rel.to_le_bytes());
    true
}

/// 0x1515f69: through a trampoline, the frame count is converted with the
/// original 1/30 constant and the dt argument comes from the cell.
fn split_site(p: &mut Patcher, cell: u64) -> bool {
    let (off, orig) = SPLIT_SITE;
    let at = off as usize;
    if p.image.get(at..at + orig.len()) != Some(orig) {
        return false;
    }
    let site = p.base + off;
    let konst = site + 8 + i32::from_le_bytes(orig[4..8].try_into().unwrap()) as i64 as u64;
    let t = p.next_trampoline();
    let mut c: Vec<u8> = Vec::new();
    // vmulss xmm1, xmm1, [rip+konst]
    c.extend([0xC5, 0xF2, 0x59, 0x0D]);
    let Ok(r1) = i32::try_from(konst as i64 - (t as i64 + 8)) else { return false };
    c.extend(r1.to_le_bytes());
    // vmovss xmm0, [rip+cell]
    c.extend([0xC5, 0xFA, 0x10, 0x05]);
    let Ok(r2) = i32::try_from(cell as i64 - (t as i64 + 16)) else { return false };
    c.extend(r2.to_le_bytes());
    // jmp site+12
    c.push(0xE9);
    let Ok(r3) = i32::try_from((site + orig.len() as u64) as i64 - (t as i64 + 21)) else { return false };
    c.extend(r3.to_le_bytes());
    let Some(t) = p.emit_trampoline(&c) else { return false };
    let Ok(rel) = i32::try_from(t as i64 - (site as i64 + 5)) else { return false };
    p.image[at] = 0xE9;
    p.image[at + 1..at + 5].copy_from_slice(&rel.to_le_bytes());
    for b in &mut p.image[at + 5..at + orig.len()] {
        *b = 0xCC;
    }
    true
}

/// 0x1dbc33a: `esi = min(esi, 29); edx = esi` (the summing loop's bound),
/// then the replaced `mov eax, [r13+0x248]` and back. Flags are dead there
/// (the next flag use follows `sub edi, esi`) and edx is not read again
/// before the loop (it held the 30 fps frame count, already used).
fn history_site(p: &mut Patcher) -> bool {
    let (off, orig) = HISTORY_SITE;
    let (loop_off, loop_orig) = HISTORY_LOOP;
    let at = off as usize;
    if p.image.get(at..at + orig.len()) != Some(orig) || p.image.get(loop_off as usize..loop_off as usize + 2) != Some(loop_orig) {
        return false;
    }
    let site = p.base + off + 11;
    let back = site + 7;
    let t = p.next_trampoline();
    let mut c: Vec<u8> = Vec::new();
    c.extend([0x83, 0xFE, 0x1D]); // cmp esi, 29
    c.extend([0x76, 0x05]); // jbe +5
    c.extend([0xBE, 0x1D, 0x00, 0x00, 0x00]); // mov esi, 29
    c.extend([0x89, 0xF2]); // mov edx, esi
    c.extend(&orig[11..18]); // mov eax, [r13+0x248]
    c.push(0xE9); // jmp back
    let Ok(rel) = i32::try_from(back as i64 - (t as i64 + c.len() as i64 + 4)) else { return false };
    c.extend(rel.to_le_bytes());
    let Some(t) = p.emit_trampoline(&c) else { return false };
    let Ok(rel) = i32::try_from(t as i64 - (site as i64 + 5)) else { return false };
    let s = at + 11;
    p.image[s] = 0xE9;
    p.image[s + 1..s + 5].copy_from_slice(&rel.to_le_bytes());
    p.image[s + 5] = 0xCC;
    p.image[s + 6] = 0xCC;
    true
}

/// `[rbp+disp] = clamp(frame_timer->last_frame, min, max)` (1/30 without a
/// timer), preserving rax and the flags, then `jmp back`. Positive floats
/// order like their bit patterns, so the clamp compares integers.
fn dt_trampoline(p: &mut Patcher, timer_global: u64, min: u32, max: u32, disp: i32, back: u64, cell: Option<u64>) -> Option<u64> {
    let at = p.next_trampoline();
    let mut c: Vec<u8> = Vec::new();
    c.push(0x9C); // pushfq
    c.push(0x50); // push rax
    c.extend([0x48, 0xB8]); // mov rax, imm64
    c.extend(timer_global.to_le_bytes());
    c.extend([0x48, 0x8B, 0x00]); // mov rax, [rax]
    c.extend([0x48, 0x85, 0xC0]); // test rax, rax
    c.extend([0x74, 0x20]); // jz default (+32)
    c.extend([0x8B, 0x80]); // mov eax, [rax+FT_LAST_FRAME]
    c.extend(FT_LAST_FRAME.to_le_bytes());
    c.push(0x3D); // cmp eax, max
    c.extend(max.to_le_bytes());
    c.extend([0x76, 0x05]); // jbe +5
    c.push(0xB8); // mov eax, max
    c.extend(max.to_le_bytes());
    c.push(0x3D); // cmp eax, min
    c.extend(min.to_le_bytes());
    c.extend([0x73, 0x05]); // jae +5
    c.push(0xB8); // mov eax, min
    c.extend(min.to_le_bytes());
    c.extend([0xEB, 0x05]); // jmp store
    // default:
    c.push(0xB8); // mov eax, 1/30
    c.extend(THIRTIETH.to_le_bytes());
    // store:
    c.extend([0x89, 0x85]); // mov [rbp+disp32], eax
    c.extend(disp.to_le_bytes());
    if let Some(cell) = cell {
        c.extend([0x89, 0x05]); // mov [rip+cell], eax
        let rel = i32::try_from(cell as i64 - (at as i64 + c.len() as i64 + 4)).ok()?;
        c.extend(rel.to_le_bytes());
    }
    c.push(0x58); // pop rax
    c.push(0x9D); // popfq
    c.push(0xE9); // jmp back
    let rel = i32::try_from(back as i64 - (at as i64 + c.len() as i64 + 4)).ok()?;
    c.extend(rel.to_le_bytes());
    p.emit_trampoline(&c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic, OpKind};

    #[test]
    fn dt_trampoline_branches_and_store() {
        let mut image = vec![0u8; 0x100];
        let mut tramp = vec![0u8; 0x200 + crate::patch::DATA_SPACE];
        let mut p = Patcher { image: &mut image, base: 0x8_0000_0000, tls_slot_disp: 0, tramp_base: 0x8_0010_0000, tramp: &mut tramp, tramp_used: 0, data_used: 0 };
        let back = 0x8_0000_0040;
        let cell = 0x8_0010_0F00;
        let t = dt_trampoline(&mut p, 0x8_0550_04F8, 0x3B88_8889, THIRTIETH, -0x1B8, back, Some(cell)).unwrap();
        assert_eq!(t, 0x8_0010_0000);
        let code = p.tramp[..p.tramp_used].to_vec();
        let mut d = Decoder::with_ip(64, &code, t, DecoderOptions::NONE);
        let insts: Vec<Instruction> = d.iter().take_while(|i| i.mnemonic() != Mnemonic::INVALID && i.mnemonic() != Mnemonic::Add).collect();
        let at = |m: Mnemonic, n: usize| insts.iter().filter(|i| i.mnemonic() == m).nth(n).copied().unwrap();
        // jz -> `mov eax, 1/30`; jmp short -> the store; final jmp -> back.
        let jz = at(Mnemonic::Je, 0);
        // (The clamp's `mov eax, max` loads 1/30 too: the default is the last.)
        let default = insts.iter().filter(|i| i.mnemonic() == Mnemonic::Mov && i.op1_kind() == OpKind::Immediate32 && i.immediate32() == THIRTIETH).last().unwrap();
        assert_eq!(jz.near_branch_target(), default.ip());
        let store = insts.iter().find(|i| i.mnemonic() == Mnemonic::Mov && i.op0_kind() == OpKind::Memory).unwrap();
        assert_eq!(store.memory_displacement64() as i64, -0x1B8);
        let cell_store = insts.iter().filter(|i| i.mnemonic() == Mnemonic::Mov && i.op0_kind() == OpKind::Memory).nth(1).unwrap();
        assert!(cell_store.is_ip_rel_memory_operand() && cell_store.ip_rel_memory_address() == cell);
        let jmps: Vec<&Instruction> = insts.iter().filter(|i| i.mnemonic() == Mnemonic::Jmp).collect();
        assert_eq!(jmps[0].near_branch_target(), store.ip());
        assert_eq!(jmps[1].near_branch_target(), back);
        // Clamp branches skip exactly one 5-byte mov each.
        let jbe = at(Mnemonic::Jbe, 0);
        let jae = at(Mnemonic::Jae, 0);
        assert_eq!(jbe.near_branch_target(), jbe.next_ip() + 5);
        assert_eq!(jae.near_branch_target(), jae.next_ip() + 5);
        // Loads the timer's last frame time and restores rax and the flags.
        assert!(insts.iter().any(|i| i.mnemonic() == Mnemonic::Mov && i.op1_kind() == OpKind::Memory && i.memory_displacement64() == FT_LAST_FRAME as u64));
        assert_eq!(insts[0].mnemonic(), Mnemonic::Pushfq);
        assert_eq!(insts[insts.len() - 2].mnemonic(), Mnemonic::Popfq);
    }

    #[test]
    fn history_trampoline_clamps_and_bounds_the_loop() {
        let mut image = vec![0u8; 0x1DBC3D0];
        image[0x1DBC32F..0x1DBC341].copy_from_slice(HISTORY_SITE.1);
        image[0x1DBC3C2..0x1DBC3C4].copy_from_slice(HISTORY_LOOP.1);
        let base = 0x8_0000_0000u64;
        let mut tramp = vec![0u8; 0x200 + crate::patch::DATA_SPACE];
        let tb = base + 0x1DBC3D0;
        let mut p = Patcher { image: &mut image, base, tls_slot_disp: 0, tramp_base: tb, tramp: &mut tramp, tramp_used: 0, data_used: 0 };
        assert!(history_site(&mut p));
        assert_eq!(&p.image[0x1DBC32F..0x1DBC33A], &HISTORY_SITE.1[..11]);
        assert_eq!(p.image[0x1DBC33A], 0xE9);
        let rel = i32::from_le_bytes(p.image[0x1DBC33B..0x1DBC33F].try_into().unwrap()) as i64;
        assert_eq!((base as i64 + 0x1DBC33F + rel) as u64, tb);
        let code = p.tramp[..p.tramp_used].to_vec();
        // (Trampolines are padded: decode the six instructions.)
        let insts: Vec<Instruction> = Decoder::with_ip(64, &code, tb, DecoderOptions::NONE).iter().take(6).collect();
        let names: Vec<Mnemonic> = insts.iter().map(|i| i.mnemonic()).collect();
        assert_eq!(names, [Mnemonic::Cmp, Mnemonic::Jbe, Mnemonic::Mov, Mnemonic::Mov, Mnemonic::Mov, Mnemonic::Jmp]);
        assert_eq!(insts[0].immediate(1), 29);
        assert_eq!(insts[1].near_branch_target(), insts[3].ip());
        assert_eq!(insts[4].memory_displacement64(), 0x248);
        assert_eq!(insts[5].near_branch_target(), base + 0x1DBC341);
        // Bytes that differ: nothing is rewritten.
        let mut image2 = vec![0u8; 0x1DBC3D0];
        let mut tramp2 = vec![0u8; 0x200 + crate::patch::DATA_SPACE];
        let mut p2 = Patcher { image: &mut image2, base, tls_slot_disp: 0, tramp_base: tb, tramp: &mut tramp2, tramp_used: 0, data_used: 0 };
        assert!(!history_site(&mut p2));
        assert_eq!(p2.tramp_used, 0);
    }

    #[test]
    fn retarget_only_loads_of_the_constant() {
        let mut image = vec![0u8; 0x100];
        // vmovss xmm0, [rip+0x68] at 0x10 -> 0x80 (holding 1/30); the same at
        // 0x30 -> 0x90 (holding 1.0).
        image[0x10..0x18].copy_from_slice(&[0xC5, 0xFA, 0x10, 0x05, 0x68, 0, 0, 0]);
        image[0x80..0x84].copy_from_slice(&THIRTIETH.to_le_bytes());
        image[0x30..0x38].copy_from_slice(&[0xC5, 0xFA, 0x10, 0x05, 0x58, 0, 0, 0]);
        image[0x90..0x94].copy_from_slice(&1.0f32.to_bits().to_le_bytes());
        let mut tramp = vec![0u8; 0x10];
        let base = 0x8_0000_0000u64;
        let mut p = Patcher { image: &mut image, base, tls_slot_disp: 0, tramp_base: base + 0x100, tramp: &mut tramp, tramp_used: 0, data_used: 0 };
        let cell = base + 0x100;
        assert!(retarget_to_cell(&mut p, 0x10, cell));
        let rel = i32::from_le_bytes(p.image[0x14..0x18].try_into().unwrap()) as i64;
        assert_eq!(base as i64 + 0x18 + rel, cell as i64);
        assert!(!retarget_to_cell(&mut p, 0x30, cell));
        assert_eq!(&p.image[0x34..0x38], &[0x58, 0, 0, 0]);
    }

    #[test]
    fn sites_rewritten_only_when_bytes_match() {
        // A fake image holding the main dt site at its offset.
        let mut image = vec![0u8; 0x2018E36 + 16];
        image[0x2018E36..0x2018E3D].copy_from_slice(DT_SITES[0].1);
        let mut tramp = vec![0u8; 0x200 + crate::patch::DATA_SPACE];
        let mut p = Patcher { image: &mut image, base: 0x8_0000_0000, tls_slot_disp: 0, tramp_base: 0x8_0000_0000 + 0x2018E36 + 16, tramp: &mut tramp, tramp_used: 0, data_used: 0 };
        // SAFETY: tests run single-threaded with respect to this variable.
        unsafe { std::env::set_var("BB_FPS", "60") };
        apply(&mut p, "SPRJ_ps4_Master_LTO");
        unsafe { std::env::remove_var("BB_FPS") };
        assert_eq!(p.image[0x2018E36], 0xE9);
        let rel = i32::from_le_bytes(p.image[0x2018E37..0x2018E3B].try_into().unwrap()) as i64;
        // (The dt cell lives in the data page at the end of the space.)
        let t = (0x8_0000_0000i64 + 0x2018E36 + 5 + rel) as u64;
        assert_eq!(t, p.tramp_base);
        assert_eq!(p.tramp[0], 0x9C); // pushfq
        let cell = p.tramp.len() - crate::patch::DATA_SPACE;
        assert_eq!(u32::from_le_bytes(p.tramp[cell..cell + 4].try_into().unwrap()), THIRTIETH);
        assert_eq!(&p.image[0x2018E3B..0x2018E3D], &[0xCC, 0xCC]);
    }
}
