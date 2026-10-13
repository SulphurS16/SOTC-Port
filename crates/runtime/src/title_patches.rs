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
//! Another port frame-rate patches this module held in the imported revision
//! are not applicable and were removed; frame-rate options for this title do not
//! exist yet (`target_fps` is always `None`).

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

pub fn apply(p: &mut Patcher, name: &str) {
    if name != "Shadow_Shipping" || !crate::mouse::camera_patch_enabled() {
        return;
    }
    let (deg, invert) = crate::mouse::init();
    match p.detour(INTEGRATOR.0, INTEGRATOR.1, mouse_camera_code) {
        Ok(t) => {
            MOUSE_CAMERA.store(true, Ordering::Relaxed);
            crate::info!("mouse look: camera yaw/pitch integrator +{:#x} detoured to {t:#x} ({deg} degrees per count{})", INTEGRATOR.0, if invert { ", inverted Y" } else { "" });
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
        unsafe { VirtualFree(mem as *mut core::ffi::c_void, 0, MEM_RELEASE) };
    }
}
