//! The title's GPU particles (`bpe::renderer::ParticleRenderer::UpdateSimulation`,
//! read in Ghidra on 2026-11-09; docs/TOOLS.md "Ghidra"). Every frame, for
//! the parent and then the child emitters of every particle system instance
//! in the world's list, five steps of dispatches run whatever the emitter
//! holds: enqueue spawn requests (direct, over all of the system's placed
//! instances), prep (1x1x1) and process spawn requests (indirect), prep and
//! update the particles alive (indirect) -- at the Shrine ~75 emitters, ~750
//! dispatches a frame with the per-system ones. The title decides on the GPU
//! whether there is work (its kernels end at once beyond their counts); what
//! its CPU side does know: the per-system loop weights each placed instance
//! by its distance against the system's LOD fade (`IN_RANGE`: those above
//! 0), and the enqueue kernels spawn only for instances weighted above 0, so
//! a system with none in range spawns nothing, and once its particles have
//! died its emitters' steps are empty. At the Shrine 23 of 51 systems had
//! none in range since the load (the waterfalls of another area among
//! them), and the GPU's per-type counters held 0 particles for every one.
//!
//! `tune particle_skip N` (1800; 0: off): systems with no instance in range
//! for N frames have their emitters hidden from the five steps -- their
//! emitter count zeroed after the per-system loop (which still runs for them)
//! and put back when the steps are done, before the rendering passes run
//! (those read the renderer's global records, not the systems' emitters).
//! The count's only other readers, the two passes that destroy dead systems
//! (+0xfdb20, BeginFrame +0x107540), take entries out of the list
//! UpdateSimulation walks without a lock, so the title never runs them
//! during it. Not applied while hidden: an instance's one-shot spawn-state
//! reset (its CPU flag lasts one frame). The control `particles` logs the
//! world's systems once (`report`). LOG 2026-11-09 night.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The hooks in UpdateSimulation's two forms (its job picks one: +0x103ad0
/// with a compute context -- async compute, the default; dispatches with
/// their argument addresses, the compute rings' form -- else +0x1051f0 on
/// the graphics ring, base and offset): (`hide` site, `show` site, the
/// displaced bytes of each, whether the world is in rbx or r13 there). The
/// `hide` site follows the per-system loop's closing marker call, the `show`
/// site the parent and child passes; the volatile registers are free at
/// both (after a call, reloaded after the site).
struct Form {
    hide: (u64, &'static [u8]),
    show: (u64, &'static [u8]),
    world_in_rbx: bool,
}

const FORMS: [Form; 2] = [
    // (`mov rsi,[r12+0E8h]`; `mov rdx,[r12+0E8h]`)
    Form { hide: (0x1040a6, &[0x49, 0x8B, 0xB4, 0x24, 0xE8, 0x00, 0x00, 0x00]), show: (0x105164, &[0x49, 0x8B, 0x94, 0x24, 0xE8, 0x00, 0x00, 0x00]), world_in_rbx: true },
    // (`mov r15,[rbp-110h]`; `mov rdx,[r12+0E8h]`)
    Form { hide: (0x1057ef, &[0x4C, 0x8B, 0xBD, 0xF0, 0xFE, 0xFF, 0xFF]), show: (0x106894, &[0x49, 0x8B, 0x94, 0x24, 0xE8, 0x00, 0x00, 0x00]), world_in_rbx: false },
];

// The world (ParticleWorld): its systems' list, begin and end pointers;
// entries of 0x30 bytes, the system instance at +0x28.
const LIST: u64 = 0x10498;
const ENTRY: u64 = 0x30;
const ENTRY_SYSTEM: u64 = 0x28;
// A system instance: its emitters (count, array of EMITTER_SIZE each), its
// placed instances and those within the LOD fade distance (this frame's,
// set by the per-system loop; all of them when the system has no LOD fade).
const EMITTERS: u64 = 0x68;
const EMITTER_ARRAY: u64 = 0x170;
const EMITTER_SIZE: u64 = 0x168;
const PLACED: u64 = 0x1B8;
const IN_RANGE: u64 = 0x1BC;
// Its placed instances' records (as uploaded this frame): their array and
// record size, the live ones' bitset (words, count) and the index bound; in
// a record the flags (bit 4: no spawning) and the LOD weight.
const INST_ARRAY: u64 = 0x178;
const INST_SIZE: u64 = 0x74;
const INST_BITS: u64 = 0x198;
const INST_WORDS: u64 = 0x1A0;
const INST_BOUND: u64 = 0x1A8;
const INST_FLAGS: u64 = 0xC8;
const INST_WEIGHT: u64 = 0xD4;
const NO_SPAWN: u32 = 16;
// An emitter: its type (the name at +0x24, relative), a child's parent, a
// descriptor whose +4 is its index in the per-type particle counters.
const EMITTER_TYPE: u64 = 0x10;
const EMITTER_PARENT: u64 = 0x20;
const EMITTER_DESC: u64 = 0x48;
const TYPE_NAME: u64 = 0x24;
// The world's per-type particle counters (a V# a frame parity, 0x28 apart)
// and the parity's word.
const WORLD_COUNTERS: u64 = 0x338;
const WORLD_PARITY: u64 = 0x1054C;

/// Systems by address: frames in a row with no instance in range.
struct State {
    idle: HashMap<u64, u32>,
    hidden: Vec<(u64, u32)>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static REPORT: AtomicBool = AtomicBool::new(false);
static INSTALLED: AtomicBool = AtomicBool::new(false);
/// Frames, systems, systems hidden and emitters hidden (sums, `stats`).
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub fn install(p: &mut crate::patch::Patcher) {
    if std::env::var("SOTC_PARTICLE_HOOKS").is_ok_and(|v| v == "0") {
        return;
    }
    // (Every site or none: `hide` without `show` would keep systems from
    // the rendering passes.)
    let matches = |site: (u64, &[u8])| p.image.get(site.0 as usize..site.0 as usize + site.1.len()) == Some(site.1);
    if !FORMS.iter().all(|f| matches(f.hide) && matches(f.show)) {
        crate::warn!("particles: UpdateSimulation's code is not this version's: not hooked");
        return;
    }
    let (hide_fn, show_fn) = (hide as extern "sysv64" fn(u64) as usize as u64, show as extern "sysv64" fn(u64) as usize as u64);
    let mut r: Result<u64, String> = Ok(0);
    for f in &FORMS {
        r = r.and_then(|_| p.detour(f.show.0, f.show.1, |at| hook_code(at, show_fn, f.world_in_rbx))).and_then(|_| p.detour(f.hide.0, f.hide.1, |at| hook_code(at, hide_fn, f.world_in_rbx)));
    }
    match r {
        Ok(_) => {
            INSTALLED.store(true, Ordering::Relaxed);
            crate::info!("particles: UpdateSimulation's two forms hooked; tune particle_skip {}", crate::tune::get(crate::tune::PARTICLE_SKIP));
        }
        Err(e) => crate::warn!("particles: not hooked: {e}"),
    }
}

/// The world (rbx or r13) to `f`, every register the title uses kept: the
/// sites follow calls, so the volatile ones are free; rbx is saved.
fn hook_code(at: u64, f: u64, world_in_rbx: bool) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let ef = |e: IcedError| e.to_string();
    let mut a = CodeAssembler::new(64).map_err(ef)?;
    if world_in_rbx {
        a.mov(rdi, rbx).map_err(ef)?;
    } else {
        a.mov(rdi, r13).map_err(ef)?;
    }
    a.push(rbx).map_err(ef)?;
    a.mov(rbx, rsp).map_err(ef)?;
    a.and(rsp, -16).map_err(ef)?;
    a.mov(rax, f).map_err(ef)?;
    a.call(rax).map_err(ef)?;
    a.mov(rsp, rbx).map_err(ef)?;
    a.pop(rbx).map_err(ef)?;
    a.assemble(at).map_err(ef)
}

/// The `particles` control: the next frame's systems in the log.
pub fn report() -> Result<(), String> {
    if !INSTALLED.load(Ordering::Relaxed) {
        return Err("particles: not hooked".into());
    }
    REPORT.store(true, Ordering::Relaxed);
    Ok(())
}

/// Frames seen, and per frame the systems and the hidden systems and emitters
/// on average since the last call (the per-second report).
pub fn stats() -> Option<(u64, f64, f64, f64)> {
    if !INSTALLED.load(Ordering::Relaxed) {
        return None;
    }
    let v: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
    let n = v[0].max(1) as f64;
    Some((v[0], v[1] as f64 / n, v[2] as f64 / n, v[3] as f64 / n))
}

fn rd32(a: u64) -> Option<u32> {
    crate::mem::is_guest(a, 4).then(|| unsafe { std::ptr::read_volatile(a as *const u32) })
}

fn rd64(a: u64) -> Option<u64> {
    crate::mem::is_guest(a, 8).then(|| unsafe { std::ptr::read_volatile(a as *const u64) })
}

/// The world's systems (at most 4,096; None if the list looks wrong).
fn systems(world: u64) -> Option<Vec<u64>> {
    let (b, e) = (rd64(world + LIST)?, rd64(world + LIST + 8)?);
    if e < b || (e - b) % ENTRY != 0 || (e - b) / ENTRY > 4096 {
        return None;
    }
    (0..(e - b) / ENTRY).map(|i| rd64(b + i * ENTRY + ENTRY_SYSTEM).filter(|&s| crate::mem::is_guest(s, 0x1C0))).collect()
}

fn type_name(ty: u64) -> String {
    let Some(rel) = rd32(ty + TYPE_NAME) else { return "?".into() };
    if rel == 0 {
        return "-".into();
    }
    let p = (ty + TYPE_NAME).wrapping_add(rel as i32 as i64 as u64);
    let mut s = String::new();
    for i in 0..96 {
        match crate::mem::is_guest(p + i, 1).then(|| unsafe { *((p + i) as *const u8) }) {
            Some(0) | None => break,
            Some(c) => s.push(c as char),
        }
    }
    s
}

/// The system's live instances that can spawn this frame: weighted above 0
/// and without the no-spawn flag (the enqueue kernels' two tests, all 76 of
/// the Shrine's: LOG 2026-11-09 night). None if the records look wrong.
fn spawners(s: u64) -> Option<u32> {
    let (arr, size, bits, words, bound) = (rd64(s + INST_ARRAY)?, rd32(s + INST_SIZE)? as u64, rd64(s + INST_BITS)?, rd32(s + INST_WORDS)? as u64, rd64(s + INST_BOUND)?);
    if words > 1024 || size < INST_WEIGHT + 4 || size > 0x1000 {
        return None;
    }
    let mut n = 0;
    for w in 0..words {
        let mut m = rd64(bits + w * 8)?;
        while m != 0 {
            let i = w * 64 + m.trailing_zeros() as u64;
            m &= m - 1;
            if i >= bound {
                return Some(n);
            }
            let r = arr + i * size;
            let weight = f32::from_bits(rd32(r + INST_WEIGHT)?);
            if weight > 0.0 && rd32(r + INST_FLAGS)? & NO_SPAWN == 0 {
                n += 1;
            }
        }
    }
    Some(n)
}

/// After the per-system loop: this frame's counts in, idle systems' emitters
/// hidden.
extern "sysv64" fn hide(world: u64) {
    let Some(list) = systems(world) else { return };
    let skip = crate::tune::get(crate::tune::PARTICLE_SKIP).max(0) as u32;
    // (Idle: no instance in range, or -- `tune particle_flags` -- none that
    // can spawn.)
    let flags = crate::tune::get(crate::tune::PARTICLE_FLAGS) != 0;
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(|| State { idle: HashMap::new(), hidden: Vec::new() });
    // (A pass that did not reach `show` -- none should -- leaves no system
    // without its emitters.)
    for (s, n) in st.hidden.drain(..) {
        unsafe { std::ptr::write_volatile((s + EMITTERS) as *mut u32, n) };
    }
    let mut idle = HashMap::with_capacity(list.len());
    let report = REPORT.swap(false, Ordering::Relaxed);
    let mut lines = Vec::new();
    let mut hidden_emitters = 0u64;
    for (i, &s) in list.iter().enumerate() {
        let (placed, in_range, emitters) = (rd32(s + PLACED).unwrap_or(0), rd32(s + IN_RANGE).unwrap_or(1), rd32(s + EMITTERS).unwrap_or(0));
        let can_spawn = if in_range == 0 { 0 } else if flags || report { spawners(s).unwrap_or(in_range) } else { in_range };
        let idle_now = if flags { can_spawn == 0 } else { in_range == 0 };
        let frames = if idle_now { st.idle.get(&s).copied().unwrap_or(0).saturating_add(1) } else { 0 };
        idle.insert(s, frames);
        let hide = skip > 0 && frames > skip && emitters > 0 && emitters <= 64;
        if report {
            let arr = rd64(s + EMITTER_ARRAY).unwrap_or(0);
            let names: Vec<String> = (0..emitters.min(16) as u64)
                .map(|k| {
                    let e = arr + k * EMITTER_SIZE;
                    let child = rd64(e + EMITTER_PARENT).is_some_and(|p| p != 0);
                    let counter = rd64(e + EMITTER_DESC).and_then(|d| rd32(d + 4)).map_or("?".to_string(), |c| c.to_string());
                    format!("{}{} (counter {counter})", if child { "child:" } else { "" }, rd64(e + EMITTER_TYPE).map(type_name).unwrap_or_else(|| "?".into()))
                })
                .collect();
            lines.push(format!("  {i:3} {s:#x}: placed {placed}, in range {in_range}, able to spawn {can_spawn}, idle {frames} frames, {emitters} emitters{}: {}", if hide { " (hidden)" } else { "" }, names.join(", ")));
        }
        if hide {
            st.hidden.push((s, emitters));
            hidden_emitters += emitters as u64;
            unsafe { std::ptr::write_volatile((s + EMITTERS) as *mut u32, 0) };
        }
    }
    st.idle = idle;
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    COUNTS[1].fetch_add(list.len() as u64, Ordering::Relaxed);
    COUNTS[2].fetch_add(st.hidden.len() as u64, Ordering::Relaxed);
    COUNTS[3].fetch_add(hidden_emitters, Ordering::Relaxed);
    if report {
        // (The per-type particle counters, one buffer a frame parity: their
        // V#s' base addresses and lengths, for `gpuread`.)
        let counters: Vec<String> = (0..2u64)
            .map(|k| {
                let v = world + WORLD_COUNTERS + k * 0x28;
                let base = rd32(v).unwrap_or(0) as u64 | (rd32(v + 4).unwrap_or(0) as u64 & 0xFFF) << 32;
                format!("{base:#x} ({} entries)", rd32(v + 8).unwrap_or(0))
            })
            .collect();
        crate::info!(
            "particles: world {world:#x}, {} systems ({} hidden, {} emitters; tune particle_skip {skip}); the frame's parity {}, particle counters per type {}:\n{}",
            list.len(),
            st.hidden.len(),
            hidden_emitters,
            rd32(world + WORLD_PARITY).unwrap_or(0) & 1,
            counters.join(" / "),
            lines.join("\n")
        );
    }
}

/// After the passes: the hidden emitters back.
extern "sysv64" fn show(_world: u64) {
    if let Some(st) = STATE.lock().as_mut() {
        for (s, n) in st.hidden.drain(..) {
            unsafe { std::ptr::write_volatile((s + EMITTERS) as *mut u32, n) };
        }
    }
}
