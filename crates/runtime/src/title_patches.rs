//! Title code patches for Shadow of the Colossus (CUSA08809, base application 01.00,
//! main module `Shadow_Shipping`).
//!
//! Mouse look (`crate::mouse`): the camera turns by the stick in the
//! camera controller's manual modes (5 and 7 of the mode switch at
//! 0x7b6476: they call the camera input step 0x7bc690), entered while the
//! right stick is deflected. That step copies the camera's yaw and pitch
//! into a yaw/pitch integrator (0x7d08f0 / 0x7d0900: +0x4C / +0x58,
//! radians; yaw grows to the right, pitch downwards) and runs it, 0x7cf490
//! (xmm0 / xmm1 = the stick direction; rate ramp, maximum speed and
//! inertia, the pitch clamp), which the step stores back to the camera. The
//! patch runs on the integrator's entry: it adds the mouse's counts x
//! radians-per-count to yaw and pitch, and when the stick deflection is
//! only the mouse's stand-in (`mouse::pad`), zeroes the stick direction --
//! no acceleration, smoothing or dead zone, the integrator's limits apply.
//! Observed with logging breakpoints in run 20261013-034332 (right stick
//! right: yaw -0.005 -> 0.76 in six frames, steps 0.038 -> 0.23; up: pitch
//! -0.035 -> 0.23, the view tilting down; down: -> -0.30).
//! Menus (`in_menu`, the keyboard/mouse menu mapping): `UIManager::
//! HasOpenMenus` (0x2420a0) returns a byte of the UI manager, whose pointer
//! is an eboot global; it is set in the main menu, the pause menu and their
//! pages, clear in gameplay and cutscenes (run 20261024-161506: left click
//! chose Continue in the main menu, Escape paused and went back).
//! Another port frame-rate patches this module held in the imported revision
//! are not applicable and were removed; the frame-rate options are the title's
//! own modes, set by a title argument (main.rs, `frame_cap`), not patches
//! (`target_fps` stays `None`).

use crate::patch::Patcher;
use std::sync::atomic::{AtomicBool, Ordering};

/// The title's own measured frame time, where a patch exposes it.
pub fn guest_frame_ms() -> Option<f32> {
    None
}

/// Frame-rate cap requested for the title (none: the game paces itself).
pub fn target_fps() -> Option<u32> {
    None
}

/// The camera's yaw/pitch integrator and its first instructions (push rbp;
/// mov rbp, rsp; push r15), which the detour moves into its trampoline.
const INTEGRATOR: (u64, &[u8]) = (0x7cf490, &[0x55, 0x48, 0x89, 0xE5, 0x41, 0x57]);
/// The integrator's yaw and pitch (radians), offsets in it.
const YAW: i32 = 0x4C;
const PITCH: i32 = 0x58;

static MOUSE_CAMERA: AtomicBool = AtomicBool::new(false);

/// Whether the mouse-look patch is in place (`mouse::pad` deflects the
/// stick only then).
pub fn mouse_camera_installed() -> bool {
    MOUSE_CAMERA.load(Ordering::Relaxed)
}

/// Mouse look from the input layer (`input::mouse_motion`): a camera turn in
/// radians, the input layer's convention (negative yaw turns right,
/// positive pitch looks up), for the integrator's next update (yaw grows to
/// the right, pitch downwards). False without the camera patch (the input
/// layer then moves the right stick).
pub fn add_camera_turn(yaw: f32, pitch: f32) -> bool {
    if !mouse_camera_installed() {
        return false;
    }
    crate::mouse::add_turn(-yaw, -pitch);
    true
}

/// Whether mouse look goes into the game camera (`add_camera_turn`).
pub fn camera_hooked() -> bool {
    mouse_camera_installed()
}

/// The main module's load base (set by `apply`).
static EBOOT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The job scheduler's worker loop (0x387a0) searches the job slots under
/// a mutex (0x38d40); when no job is runnable it unlocks - 0x38af3 calls
/// the thunk 0x3b3c0, which jumps to `scePthreadMutexUnlock` - and goes
/// round again at once. While jobs wait for the GPU the four workers spend
/// ~80% of a core each this way, ~2/3 of it in the lock (runs
/// 20261024-181234, -184709: 'CritSec' ~1.1 million locks a second).
/// The return address of that call (`job_idle_unlock`).
const JOB_IDLE_UNLOCK_RET: u64 = 0x38AF8;

/// Whether the current HLE call is the job scheduler's unlock after it
/// found no runnable job (`tune job_idle`).
pub fn job_idle_unlock() -> bool {
    let base = EBOOT.load(Ordering::Relaxed);
    base != 0 && crate::tls::hle_return_addr() == base + JOB_IDLE_UNLOCK_RET
}

/// The UIManager instance's pointer (an eboot global; the callers of
/// `UIManager::HasOpenMenus` 0x2420a0 load it from here) and the manager's
/// "menus open" byte, which HasOpenMenus returns (read under the manager's
/// lock at +0x590; a byte read needs none).
const UI_MANAGER: u64 = 0x2EEA478;
const UI_MENUS_OPEN: u64 = 0x598;

/// Whether the title shows a menu (keyboard/mouse menu mapping): the
/// UIManager's open-menus flag. None before the manager exists.
pub fn in_menu() -> Option<bool> {
    let base = EBOOT.load(Ordering::Relaxed);
    if base == 0 {
        return None;
    }
    // (A manager pointer is checked once for readable memory.)
    static CHECKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mgr = unsafe { *((base + UI_MANAGER) as *const u64) };
    if mgr == 0 {
        return None;
    }
    if CHECKED.load(Ordering::Relaxed) != mgr {
        if !crate::mem::readable(mgr + UI_MENUS_OPEN, 1) {
            return None;
        }
        CHECKED.store(mgr, Ordering::Relaxed);
    }
    Some(unsafe { *((mgr + UI_MENUS_OPEN) as *const u8) } != 0)
}

/// The title's own writes of its frame-rate mode (`TargetFramesPerSeconds`,
/// EFramesPerSecond: 0 unlocked, 1 60 fps, 2 30; main.rs passes the chosen
/// one at start): `mov dword [rbp+d], imm32` stores of the value each hands
/// the ConVar setter 0x25e870 -- the options handler's display-mode case
/// (option 0x3d of 0x49a130: 60 when set, else 30: a base PS4 profile's value
/// sets 30 again at every start, run 20261027-230758) and the state switch
/// 0x70a6d0 (30, 60, 30, each with a second setting at main+0x2EA8EE8). The
/// immediate's address, the store's bytes before it, the value it stores.
const FPS_WRITES: [(u64, &[u8], u8); 5] = [
    (0x49a2f6, &[0xC7, 0x85, 0x7C, 0xFF, 0xFF, 0xFF], 1),
    (0x49a482, &[0xC7, 0x45, 0x84], 2),
    (0x70a7a9, &[0xC7, 0x45, 0xB8], 2),
    (0x70a821, &[0xC7, 0x45, 0xC0], 1),
    (0x70a889, &[0xC7, 0x45, 0xC8], 2),
];

/// `frame_cap = 60` / `off`: the title's writes of 30 fps (and with `off`
/// of 60) store the chosen mode instead, so its options and states keep it.
/// The console (`con TargetFramesPerSeconds <n>`) still sets any.
fn patch_frame_mode(p: &mut Patcher) {
    use crate::config::FrameCap;
    let mode: u8 = match crate::hle::libs::videoout::frame_cap() {
        FrameCap::Game => return,
        FrameCap::Fps60 => 1,
        FrameCap::Off => 0,
    };
    let mut patched = 0;
    for &(imm, before, value) in &FPS_WRITES {
        let (i, b) = (imm as usize, before.len());
        let ok = p.image.get(i - b..i).is_some_and(|s| s == before) && p.image.get(i..i + 4).is_some_and(|s| s == [value, 0, 0, 0]);
        if !ok {
            crate::warn!("frame rate: the title's frame-rate store at +{imm:#x} is not as expected: the title's own mode may come back");
            continue;
        }
        if value > mode {
            p.image[i] = mode;
            patched += 1;
        }
    }
    crate::info!("frame rate: the title's {} mode -- {patched} of its writes of a slower mode store it instead (and +TargetFramesPerSeconds={mode} at start)", if mode == 1 { "60 fps" } else { "unlocked" });
}

/// The frame-rate mode switched while the game runs (the PC menu): the title's
/// stores of its mode (`FPS_WRITES`) store the chosen one as `patch_frame_mode`
/// makes them at start, or their own values again (`game`), the ConVar is set
/// through the console (2: the title's 30 fps mode in play) and the flip rate
/// follows (`tune frame_cap`).
pub fn set_frame_mode(cap: crate::config::FrameCap) {
    use crate::config::FrameCap;
    let base = EBOOT.load(Ordering::Relaxed);
    if base == 0 {
        return;
    }
    let mode = match cap {
        FrameCap::Game => None,
        FrameCap::Fps60 => Some(1u8),
        FrameCap::Off => Some(0),
    };
    for &(imm, _, value) in &FPS_WRITES {
        let v = match mode {
            Some(m) if value > m => m,
            _ => value,
        };
        // (One byte of the immediate: the values are 0-2.)
        unsafe { crate::exception::patch_code_byte(base + imm, v) };
    }
    let tune = match cap {
        FrameCap::Game => "1",
        FrameCap::Fps60 => "60",
        FrameCap::Off => "0",
    };
    let _ = crate::tune::set("frame_cap", tune);
    let con = format!("TargetFramesPerSeconds {}", mode.unwrap_or(2));
    match crate::devcon::run_now(&con) {
        Ok(_) => crate::info!("frame rate: switched to the title's {} mode ('{con}')", match cap {
            FrameCap::Game => "30 fps",
            FrameCap::Fps60 => "60 fps",
            FrameCap::Off => "unlocked",
        }),
        Err(e) => crate::warn!("frame rate: '{con}': {e}"),
    }
}

/// The 60 fps frame cap's time step forced by the port (another port's
/// patch): not needed here -- the cap is the title's own 60 fps mode
/// (`+TargetFramesPerSeconds=1`, main.rs), which sets its flip rate and
/// steps by the measured frame time itself (false: the title's rate stays).
pub fn set_step_60(_on: bool) -> bool {
    false
}

/// Per displayed flip (another port's camera log): nothing for this title.
pub fn camlog_tick(_flip: u64) {}

pub fn apply(p: &mut Patcher, name: &str) {
    if name != "Shadow_Shipping" {
        return;
    }
    EBOOT.store(p.base, Ordering::Relaxed);
    patch_frame_mode(p);
    crate::pcmenu::install(p);
    if !crate::mouse::camera_patch_enabled() {
        return;
    }
    match p.detour(INTEGRATOR.0, INTEGRATOR.1, mouse_camera_code) {
        Ok(t) => {
            MOUSE_CAMERA.store(true, Ordering::Relaxed);
            crate::info!("mouse look: camera yaw/pitch integrator +{:#x} detoured to {t:#x} (sensitivity and inversion: input.txt)", INTEGRATOR.0);
        }
        Err(e) => crate::warn!("mouse look: camera patch not applied: {e}"),
    }
}

/// Trampoline code (at `at`) run on the integrator's entry (rdi = the
/// integrator, xmm0 / xmm1 = the stick direction): zeroes the stick when it
/// is the mouse's stand-in, takes the pending counts (atomic exchange with
/// 0) and adds counts x radians-per-count to yaw and pitch. Saves what it
/// uses besides the zeroed arguments (rax, rcx, xmm2).
fn mouse_camera_code(at: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let ef = |e: IcedError| e.to_string();
    let slots = &crate::mouse::SLOTS as *const crate::mouse::Slots as u64;
    let mut a = CodeAssembler::new(64).map_err(ef)?;
    let mut keep_stick = a.create_label();
    a.push(rax).map_err(ef)?;
    a.push(rcx).map_err(ef)?;
    a.sub(rsp, 16).map_err(ef)?;
    a.movdqu(xmmword_ptr(rsp), xmm2).map_err(ef)?;
    a.mov(rax, slots).map_err(ef)?;
    a.cmp(dword_ptr(rax + 16), 0).map_err(ef)?;
    a.je(keep_stick).map_err(ef)?;
    a.xorps(xmm0, xmm0).map_err(ef)?;
    a.xorps(xmm1, xmm1).map_err(ef)?;
    a.set_label(&mut keep_stick).map_err(ef)?;
    for (slot, scale, field) in [(0, 8, YAW), (4, 12, PITCH)] {
        a.xor(ecx, ecx).map_err(ef)?;
        a.xchg(dword_ptr(rax + slot), ecx).map_err(ef)?;
        a.cvtsi2ss(xmm2, ecx).map_err(ef)?;
        a.mulss(xmm2, dword_ptr(rax + scale)).map_err(ef)?;
        a.addss(xmm2, dword_ptr(rdi + field)).map_err(ef)?;
        a.movss(dword_ptr(rdi + field), xmm2).map_err(ef)?;
    }
    a.movdqu(xmm2, xmmword_ptr(rsp)).map_err(ef)?;
    a.add(rsp, 16).map_err(ef)?;
    a.pop(rcx).map_err(ef)?;
    a.pop(rax).map_err(ef)?;
    a.assemble(at).map_err(ef)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The trampoline code, run on a fake integrator: pending counts become
    /// yaw and pitch and are consumed; the stick arguments are zeroed only
    /// for the mouse's stand-in deflection.
    #[test]
    fn mouse_camera_code_turns_the_integrator() {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        let _g = crate::mouse::TEST_LOCK.lock();
        let s = &crate::mouse::SLOTS;
        let scales = (s.yaw_scale.load(Ordering::Relaxed), s.pitch_scale.load(Ordering::Relaxed));
        s.yaw_scale.store(0.5f32.to_bits(), Ordering::Relaxed);
        s.pitch_scale.store((-0.25f32).to_bits(), Ordering::Relaxed);
        // Executable page: the prefix, then return the stick x argument.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as *mut u8;
        assert!(!mem.is_null());
        let mut code = mouse_camera_code(mem as u64).unwrap();
        code.push(0xC3);
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), mem, code.len()) };
        let f: extern "sysv64" fn(*mut f32, f32, f32) -> f32 = unsafe { std::mem::transmute(mem) };
        let mut integ = [0f32; 64];
        integ[YAW as usize / 4] = 1.0;
        integ[PITCH as usize / 4] = 2.0;
        s.yaw.store(6, Ordering::Relaxed);
        s.pitch.store(4, Ordering::Relaxed);
        s.fake_stick.store(0, Ordering::Relaxed);
        assert_eq!(f(integ.as_mut_ptr(), 0.75, -1.0), 0.75);
        assert_eq!((integ[YAW as usize / 4], integ[PITCH as usize / 4]), (4.0, 1.0));
        assert_eq!((s.yaw.load(Ordering::Relaxed), s.pitch.load(Ordering::Relaxed)), (0, 0));
        s.fake_stick.store(1, Ordering::Relaxed);
        assert_eq!(f(integ.as_mut_ptr(), 0.75, -1.0), 0.0);
        assert_eq!((integ[YAW as usize / 4], integ[PITCH as usize / 4]), (4.0, 1.0));
        s.fake_stick.store(0, Ordering::Relaxed);
        s.yaw_scale.store(scales.0, Ordering::Relaxed);
        s.pitch_scale.store(scales.1, Ordering::Relaxed);
        unsafe { VirtualFree(mem as *mut core::ffi::c_void, 0, MEM_RELEASE) };
    }
}
