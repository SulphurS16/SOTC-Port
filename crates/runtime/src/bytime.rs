//! What the game does by the frame instead of by time, and what finds it.
//!
//! The game steps by the measured length of the last frame (0x25ccc0, called by `GameCoreLoop::GameLoop` once a frame: the
//! clock's difference plus what the last step left, at most `gameMaxDeltaTime`), so most of it keeps its pace at any rate.
//! What doesn't goes faster the more frames there are. To find it, the game can be told that its frames last exactly 1/n s,
//! whatever they take (`PRETEND`, `SOTC_PRETEND=n`, control command `pretend n`): the same scene then plays by the game's own
//! clock at 30 and at 240 frames a second, and whatever differs goes by the frame.

use std::sync::atomic::{AtomicU32, Ordering::*};

/// The step the game is told, as the bits of an `f32` in seconds (0: the measured one).
pub static PRETEND: AtomicU32 = AtomicU32::new(0);

/// Where the frame step stores the step it worked out, after the limit (`vmovss [rbx+0x2C], xmm2`; [rbx+0x28] holds it too):
/// xmm2 and both places get the pretended step instead.
const STEP: (u64, &[u8]) = (0x25ce37, &[0xC5, 0xFA, 0x11, 0x53, 0x2C]);

pub fn install(p: &mut crate::patch::Patcher) {
    let n = crate::tune::get(crate::tune::PRETEND);
    if n < 0 {
        return crate::info!("by time: the frame step left as it is (SOTC_PRETEND={n})");
    }
    if n > 0 {
        pretend(n as u32);
    }
    match p.detour(STEP.0, STEP.1, step_code) {
        Ok(t) => crate::info!("by time: the frame step +{:#x} detoured to {t:#x} (pretend)", STEP.0),
        Err(e) => crate::warn!("by time: the frame step not detoured: {e}"),
    }
}

/// Tells the game that its frames last 1/n s (0: as they do).
pub fn pretend(n: u32) {
    PRETEND.store(if n == 0 { 0 } else { (1.0 / n.clamp(10, 2000) as f32).to_bits() }, Release);
    crate::info!("by time: the game's frames last {}", if n == 0 { "as long as they take".into() } else { format!("1/{n} s") });
}

/// Run before the step is stored (rbx = the loop's timer): with a pretended step, xmm2 and [rbx+0x28] become it. Keeps rax.
fn step_code(at: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let ef = |e: IcedError| e.to_string();
    let mut a = CodeAssembler::new(64).map_err(ef)?;
    let mut skip = a.create_label();
    a.push(rax).map_err(ef)?;
    a.mov(rax, &PRETEND as *const AtomicU32 as u64).map_err(ef)?;
    a.mov(eax, dword_ptr(rax)).map_err(ef)?;
    a.test(eax, eax).map_err(ef)?;
    a.je(skip).map_err(ef)?;
    a.vmovd(xmm2, eax).map_err(ef)?;
    a.vmovss(dword_ptr(rbx + 0x28), xmm2).map_err(ef)?;
    a.set_label(&mut skip).map_err(ef)?;
    a.pop(rax).map_err(ef)?;
    a.assemble(at).map_err(ef)
}
