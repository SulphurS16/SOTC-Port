//! The field of view (settings.txt `field_of_view`, in degrees from side to side
//! on a 16:9 screen; the PC menu's row, live). Each frame the title copies the active camera's
//! vertical field of view (radians) into its render view (eboot 0x1c7007:
//! `mov eax,[rax]` .. `mov [r14+0D88h],eax`), which its projection (tanf at
//! 0x1580cc) and its culling and level-of-detail jobs (0xcf596, 0xd9b10) all
//! read -- found by logging breakpoints on the title's tanf calls in play, run
//! 20261101-160450. A detour there points the load at a scaled copy: the
//! camera's own value stays as the game set it.

use std::sync::atomic::{AtomicU32, Ordering};

/// [the factor, the scaled copy] (f32 bits), read and written by the title's
/// code.
static FOV: [AtomicU32; 2] = [AtomicU32::new(0x3f80_0000), AtomicU32::new(0)];

/// `mov eax,[rax]; mov rdi,r12` (the displaced instructions).
const SITE: (u64, &[u8]) = (0x1c7007, &[0x8b, 0x00, 0x4c, 0x89, 0xe7]);
/// The projections' copies (the builder 0x1580a0 reads its field of view from
/// its caller's stack, not from the render view: at 130% its tanf still got
/// the game's value, run 20261101-162123): `vmovss [rbp-28h],xmm0` (the
/// camera's [r14+100h], caller 0x20e79a) and `vmovss [rbp-158h],xmm0` (the
/// atan-derived one, caller 0xa7038): xmm0 scaled before the store.
const PROJ_SITES: [(u64, &[u8]); 2] = [
    (0x20e77e, &[0xc5, 0xfa, 0x11, 0x45, 0xd8]),
    (0xa7028, &[0xc5, 0xfa, 0x11, 0x85, 0xa8, 0xfe, 0xff, 0xff]),
];

/// (All of the game's own angles go along by the same factor: when aiming, in cutscenes.)
pub fn set(degrees: u32) {
    FOV[0].store(sotc_config::settings::fov_factor(degrees).to_bits(), Ordering::Relaxed);
}
/// What the game's own camera has now, in degrees from side to side on a 16:9 screen, and what is made of it.
pub fn seen() -> (f32, f32) {
    let [by, upright] = FOV.each_ref().map(|x| f32::from_bits(x.load(Ordering::Relaxed)));
    let across = |v: f32| 2.0 * ((v / 2.0).tan() * 16.0 / 9.0).atan().to_degrees();
    (across(upright / by), across(upright))
}

/// At load (title_patches::apply).
pub fn install(p: &mut crate::patch::Patcher) {
    set(crate::config::settings().field_of_view);
    let r = p.detour(SITE.0, SITE.1, |at| {
        use iced_x86::code_asm::*;
        let ef = |e: IcedError| e.to_string();
        let mut a = CodeAssembler::new(64).map_err(ef)?;
        // (After the call before it xmm15 and r11 hold nothing the code
        // after needs: both are caller-saved.)
        a.mov(r11, FOV.as_ptr() as u64).map_err(ef)?;
        a.vmovss(xmm15, dword_ptr(rax)).map_err(ef)?;
        a.vmulss(xmm15, xmm15, dword_ptr(r11)).map_err(ef)?;
        a.vmovss(dword_ptr(r11 + 4), xmm15).map_err(ef)?;
        a.lea(rax, qword_ptr(r11 + 4)).map_err(ef)?;
        a.assemble(at).map_err(ef)
    });
    if let Err(e) = r {
        crate::warn!("field of view: not installed ({e}): the game's own");
        return;
    }
    for (site, expect) in PROJ_SITES {
        let r = p.detour(site, expect, |at| {
            use iced_x86::code_asm::*;
            let ef = |e: IcedError| e.to_string();
            let mut a = CodeAssembler::new(64).map_err(ef)?;
            // (r11: caller-saved, not an argument of the builder.)
            a.mov(r11, FOV.as_ptr() as u64).map_err(ef)?;
            a.vmulss(xmm0, xmm0, dword_ptr(r11)).map_err(ef)?;
            a.assemble(at).map_err(ef)
        });
        if let Err(e) = r {
            crate::warn!("field of view: projection site +{site:#x} not hooked ({e})");
        }
    }
    crate::info!("field of view: {} degrees (the render view's copy and the projections' scaled)", crate::config::settings().field_of_view);
}
