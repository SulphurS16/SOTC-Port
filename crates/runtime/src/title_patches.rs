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
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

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

/// Where the game's main module lies (0 before `apply`).
pub fn eboot() -> u64 {
    EBOOT.load(Ordering::Relaxed)
}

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

/// The title's fixed sizes in its display setup (0x95b80..; docs/PC-SETTINGS.md
/// "Render size"): on a base PS4 the render target, the display target and the
/// display target's two views are 1920x1080. Each: the instruction's offset,
/// its opcode (`mov r32, imm32`), the immediate, whether it is a width.
const SIZE_IMMS: [(u64, u8, u32, bool); 8] = [
    (0x95bec, 0xb9, 0x438, false), // display target height (ecx)
    (0x95bf7, 0xb8, 0x780, true),  // display target width (eax)
    (0x95c91, 0xba, 0x780, true),  // first view (edx, ecx)
    (0x95c96, 0xb9, 0x438, false),
    (0x95d34, 0xba, 0x780, true), // second view
    (0x95d39, 0xb9, 0x438, false),
    (0x95d61, 0xb8, 0x780, true), // render width (eax)
    (0x95d7c, 0xb9, 0x438, false), // render height (ecx)
];

/// The HUD's scale on the frame (u, v as f32 bits; 1.0 each on a 16:9
/// frame). The title draws its HUD and menus on a 1920x1080 canvas that its
/// composite (R::HudResolve) stretches over the whole frame (run
/// 20261101-172010, traced at 2560x1080); on a frame of another shape the
/// composite's HUD sample is scaled about the centre instead
/// (`Spec::uv_remap`, `gpu::shaders`), so the canvas sits at 16:9 in the
/// frame's middle -- pillarboxed when wider, letterboxed when narrower -- and
/// the menu pointer maps through the same scale. SOTC_HUD_STRETCH=1: the
/// title's stretch (A/B).
static HUD_SCALE: [AtomicU32; 2] = [AtomicU32::new(0x3f80_0000), AtomicU32::new(0x3f80_0000)];

pub fn hud_scale() -> (f32, f32) {
    (f32::from_bits(HUD_SCALE[0].load(Ordering::Relaxed)), f32::from_bits(HUD_SCALE[1].load(Ordering::Relaxed)))
}

fn set_hud_scale(w: u32, h: u32) {
    if std::env::var("SOTC_HUD_STRETCH").is_ok_and(|v| v == "1") {
        return;
    }
    let (frame, hud) = (w as f32 / h as f32, 16.0 / 9.0);
    let (ku, kv) = if frame > hud * 1.002 {
        (frame / hud, 1.0)
    } else if frame < hud / 1.002 {
        (1.0, hud / frame)
    } else {
        return;
    };
    HUD_SCALE[0].store(f32::to_bits(ku), Ordering::Relaxed);
    HUD_SCALE[1].store(f32::to_bits(kv), Ordering::Relaxed);
    crate::info!("render size: the HUD kept 16:9 on the {w}x{h} frame (its sample scaled by {ku:.4} x {kv:.4})");
}

/// Whether the render or output size needs the title's PS4 Pro path (above
/// 1920x1080 in either direction; `hle::kernel::misc::neo_mode`).
pub fn wants_pro_path() -> bool {
    let (w, h) = crate::gpu::vk::window::render_size();
    let (ow, oh) = crate::gpu::vk::window::output_size();
    w.max(ow) > 1920 || h.max(oh) > 1080
}

/// The game rendered and displayed at the chosen sizes instead of 1920x1080
/// (`window::render_size`, `window::output_size`: settings.txt
/// `render_resolution` -- `display`: the screen's or the window's --,
/// SOTC_RENDER_SIZE, and `upscaling`): sizes up to 1920x1080 through the
/// base path's immediates, larger ones through the Pro path's. The display
/// target and its views (the buffers the title flips) take the output size,
/// the render target the render size: the title's HUD composite scales the
/// picture up between them (R::HudResolve samples it by UV).
fn patch_render_size(p: &mut Patcher) {
    let (w, h) = crate::gpu::vk::window::render_size();
    let (ow, oh) = crate::gpu::vk::window::output_size();
    if (w, h) == (1920, 1080) && (ow, oh) == (1920, 1080) {
        return;
    }
    if crate::hle::kernel::misc::neo_mode() {
        patch_render_size_neo(p, w, h, ow, oh);
        return;
    }
    let ok = SIZE_IMMS.iter().all(|&(off, op, imm, _)| {
        let i = off as usize;
        p.image.get(i) == Some(&op) && p.image.get(i + 1..i + 5).is_some_and(|b| b == imm.to_le_bytes())
    });
    if !ok {
        crate::warn!("render size: the title's display setup is not as expected: it renders at 1920x1080");
        return;
    }
    for (k, &(off, _, _, width)) in SIZE_IMMS.iter().enumerate() {
        let i = off as usize + 1;
        // (The first six: the display target and its views; the last two the
        // render target.)
        let (vw, vh) = if k < 6 { (ow, oh) } else { (w, h) };
        p.image[i..i + 4].copy_from_slice(&(if width { vw } else { vh }).to_le_bytes());
    }
    set_hud_scale(ow, oh);
    crate::info!("render size: the title renders at {w}x{h} and displays at {ow}x{oh} (its 1920x1080 replaced)");
}

/// The PS4 Pro path's sizes (`SOTC_NEO=1`): render 2560x1440 (`mov r13d`,
/// `mov r15d` with REX prefixes), display 3840x2160, and the dynamic
/// resolution's lower bound {1600, 900} in the {1600, 900, 1920, 1080} the
/// title copies with them (data at 0xF9F300; run 20261101-145644 rendered at
/// that bound): the bound set to the render size keeps it fixed.
const NEO_SIZE_IMMS: [(u64, [u8; 2], u32, bool); 4] = [
    (0x95d5b, [0x41, 0xbd], 0xa00, true),  // render width (r13d)
    (0x95d76, [0x41, 0xbf], 0x5a0, false), // render height (r15d)
    (0x95bfc, [0x41, 0xbc], 0xf00, true),  // display target width (r12d)
    (0x95bf1, [0x41, 0xbf], 0x870, false), // display target height (r15d)
];
const DRS_BOUND: u64 = 0xf9f300;

fn patch_render_size_neo(p: &mut Patcher, w: u32, h: u32, ow: u32, oh: u32) {
    let bound = DRS_BOUND as usize;
    let ok = NEO_SIZE_IMMS.iter().all(|&(off, op, imm, _)| {
        let i = off as usize;
        p.image.get(i..i + 2).is_some_and(|b| b == op) && p.image.get(i + 2..i + 6).is_some_and(|b| b == imm.to_le_bytes())
    }) && p.image.get(bound..bound + 16).is_some_and(|b| b == [0x40, 6, 0, 0, 0x84, 3, 0, 0, 0x80, 7, 0, 0, 0x38, 4, 0, 0]);
    if !ok {
        crate::warn!("render size: the title's PS4 Pro display setup is not as expected: its own sizes kept");
        return;
    }
    // (The display target: the output size -- the render size without
    // upscaling. The Pro's own 3840x2160 serves its 4K output path, which
    // the port does not take; behind a 2560x1080 render it left a 16:9
    // target under 21:9 views, run 20261101-153814.)
    for (k, &(off, _, _, width)) in NEO_SIZE_IMMS.iter().enumerate() {
        let i = off as usize + 2;
        let (vw, vh) = if k < 2 { (w, h) } else { (ow, oh) };
        p.image[i..i + 4].copy_from_slice(&(if width { vw } else { vh }).to_le_bytes());
    }
    p.image[bound..bound + 4].copy_from_slice(&w.to_le_bytes());
    p.image[bound + 4..bound + 8].copy_from_slice(&h.to_le_bytes());
    // (The display target's two views, the buffers a 1080p TV gets: the
    // output size, so the title's own output is at that size. A TV of more
    // lines takes its 4K output path instead, which showed nothing in run
    // 20261101-151628.)
    for &(off, op, imm, width) in &SIZE_IMMS[2..6] {
        let i = off as usize;
        if p.image.get(i) == Some(&op) && p.image.get(i + 1..i + 5).is_some_and(|b| b == imm.to_le_bytes()) {
            p.image[i + 1..i + 5].copy_from_slice(&(if width { ow } else { oh }).to_le_bytes());
        }
    }
    // (The heap holds the render targets; the display target is sized by
    // the output, so the larger of the two decides.)
    patch_rt_heap(p, w.max(ow), h.max(oh));
    set_hud_scale(ow, oh);
    crate::info!("render size: PS4 Pro path at {w}x{h}, fixed (its dynamic resolution's lower bound raised to it), displayed at {ow}x{oh}");
}

/// Whether a picture of this size has another shape than the title's 16:9.
fn shaped(w: u32, h: u32) -> bool {
    (w as f32 / h as f32 / (16.0 / 9.0) - 1.0).abs() > 0.002
}

/// How what lies over the picture (menus, texts, signs, the HUD) is drawn with the native renderer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Over {
    /// The size of its target (kRTT_UI_Onscreen): the output's.
    pub target: (u32, u32),
    /// The size of the title's canvas in it, the largest 16:9 the target holds, and where it begins.
    pub canvas: (u32, u32),
    pub at: (u32, u32),
}

/// The title lays menus and the HUD out for 1920x1080 but in its 4K output mode, draws them at that size and scales that over the whole
/// picture: soft texts at 1440p and 4K, and pulled out of shape on screens that aren't 16:9. With the native renderer they are drawn at
/// the output's size, on other shapes in its middle (`native::textures::over`). None: as the title has it (`SOTC_UI_SIZE=game`, the old
/// renderer, 16:9 up to 1920x1080).
pub fn over() -> Option<Over> {
    static OVER: std::sync::OnceLock<Option<Over>> = std::sync::OnceLock::new();
    *OVER.get_or_init(|| {
        let (w, h) = crate::gpu::vk::window::output_size();
        let k = (w as f32 / 1920.0).min(h as f32 / 1080.0);
        let wanted = std::env::var("SOTC_UI_SIZE").map_or(true, |v| v != "game");
        // (Even, and a quarter of the height a whole number: the side pictures are half as wide and a quarter as high.)
        let canvas = (((1920.0 * k).round() as u32 & !1).min(w), ((1080.0 * k).round() as u32 & !3).min(h));
        let larger = k > 1.0 && crate::hle::kernel::misc::neo_mode();
        (wanted && crate::native::on() && (larger || shaped(w, h))).then(|| Over { target: (w, h), canvas, at: ((w - canvas.0) / 2, (h - canvas.1) / 2) })
    })
}

/// Pairs of a screen size or a part of it, by whether the title is in its 4K output mode: every table the drawing of menus, texts
/// and signs takes its size from (found by the comparisons with that mode, 2026-12-23).
const UI_TABLES: [(u64, f32); 21] = [
    (0xfc34a0, 1920.0),
    (0xfc34a8, 1080.0),
    (0xfd7518, 1920.0),
    (0xfd7520, 1080.0),
    (0x1267f14, 1920.0),
    (0x1267f1c, 1080.0),
    (0x1267f24, 1920.0),
    (0x1267f2c, 1080.0),
    (0x1267f34, 1920.0),
    (0x1267f3c, 1080.0),
    (0x1267f44, 960.0),
    (0x1267f4c, 960.0),
    (0x1267f54, 1920.0),
    (0x1267f5c, 1080.0),
    (0x1267f74, 960.0),
    (0x1267f7c, 540.0),
    (0x1267f84, 1920.0),
    (0x1267f8c, 1080.0),
    (0x1267f94, 960.0),
    (0x1267f9c, 540.0),
    // (The fonts' scale, 0xb0c760.)
    (0x12cfac0, 1.0),
];
/// The same as whole numbers: `mov eax, 780h` or `438h` (the last picks the font made for the nearest height).
const UI_IMMS: [(u64, u32); 3] = [(0x16f2f3, 0x780), (0x16f313, 0x438), (0x175c64, 0x438)];

/// The menus', texts' and signs' drawing told the size of its canvas (`over`; the target itself: `native::textures`).
fn patch_ui_size(p: &mut Patcher) {
    let Some(Over { canvas: (w, h), target, at }) = over() else { return };
    let f = |i: usize| p.image.get(i..i + 4).map(|b| f32::from_le_bytes(b.try_into().unwrap()));
    let ok = UI_TABLES.iter().all(|&(a, v)| f(a as usize) == Some(v) && f(a as usize + 4) == Some(2.0 * v))
        && UI_IMMS.iter().all(|&(a, v)| p.image.get(a as usize) == Some(&0xb8) && p.image.get(a as usize + 1..a as usize + 5).is_some_and(|b| b == v.to_le_bytes()));
    if !ok {
        crate::warn!("menus: the title's size tables are not as expected: menus and texts stay at 1920x1080");
        return;
    }
    let (kw, kh) = (w as f32 / 1920.0, h as f32 / 1080.0);
    for &(a, v) in &UI_TABLES {
        // (Heights are 1080 and 540, the rest widths; the fonts' scale is the height's.)
        let k = if matches!(v as u32, 1 | 540 | 1080) { kh } else { kw };
        p.image[a as usize..a as usize + 4].copy_from_slice(&(v * k).to_le_bytes());
    }
    for &(a, v) in &UI_IMMS {
        p.image[a as usize + 1..a as usize + 5].copy_from_slice(&(if v == 0x780 { w } else { h }).to_le_bytes());
    }
    crate::info!("menus: menus, texts and signs drawn at {w}x{h} instead of 1920x1080, from {at:?} on in a picture of {target:?}");
}

/// The picture's shape: a constant 16:9 in the title's display object (`mov dword ptr [rbx+4], 3FE38E39h`), which the camera's projection
/// (0x20e6c0) and the shadow cascades' volumes (0xb0b60) are made with, both by the height: on a screen of another shape the view was
/// pulled wide (until 2026-12-23, in the old renderer too). Told the real shape, a wider screen shows more at its sides.
fn patch_shape(p: &mut Patcher) {
    let (w, h) = crate::gpu::vk::window::output_size();
    if !shaped(w, h) {
        return;
    }
    const AT: usize = 0x95b3e;
    if p.image.get(AT..AT + 7) != Some(&[0xc7, 0x43, 0x04, 0x39, 0x8e, 0xe3, 0x3f]) {
        crate::warn!("the picture's shape: the title's display object is not as expected: the view is stretched to {w}x{h}");
        return;
    }
    let shape = w as f32 / h as f32;
    p.image[AT + 3..AT + 7].copy_from_slice(&shape.to_le_bytes());
    // (Three helpers of the menus take a screen's width by its height by this shape: 1, as the canvas stays 16:9.)
    for a in [0x1267f14usize, 0x1267f24, 0x1267f34] {
        let high = f32::from_le_bytes(p.image[a + 8..a + 12].try_into().unwrap());
        p.image[a..a + 4].copy_from_slice(&(high * shape).to_le_bytes());
    }
    crate::info!("the picture's shape: {shape:.4} instead of 1.7778 for the camera and the shadows");
}

/// Points a side of the sun's five shadow maps (kRTT_CascadedShadow), which the title makes with 1024 (`mov edx, 400h` before its call of
/// `ViewportRenderTargets`, 0x9aef0): what it derives from their size it takes from the maps.
fn patch_shadow_maps(p: &mut Patcher) {
    const AT: usize = 0x95da2;
    let n: u32 = std::env::var("SOTC_SHADOW_MAPS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(crate::config::settings().shadow_maps);
    if n == 1024 || !crate::native::on() {
        return;
    }
    if p.image.get(AT..AT + 5) != Some(&[0xba, 0x00, 0x04, 0x00, 0x00]) {
        crate::warn!("shadow maps: the title's code is not as expected: they stay at 1024");
        return;
    }
    // (The heap the targets come from, on the base path and on the Pro one's, grows with them: five maps of 32 bits of depth, 8 of stencil, and what the console keeps beside.)
    let more = (5 * (n as u64 * n as u64 - (1 << 20)) * 11 / 2).next_multiple_of(0x10000);
    for (at, op) in [(0x9b74fusize, 0xbeu8), (RT_HEAP.0 as usize, 0xb8)] {
        let Some(own) = p.image.get(at..at + 5).filter(|b| b[0] == op).map(|b| u32::from_le_bytes(b[1..5].try_into().unwrap())) else {
            crate::warn!("shadow maps: the title's render-target heap is not as expected: they stay at 1024");
            return;
        };
        p.image[at + 1..at + 5].copy_from_slice(&((own as u64 + more).min(0xF000_0000) as u32).to_le_bytes());
    }
    crate::mem::add_dmem(more);
    p.image[AT + 1..AT + 5].copy_from_slice(&n.to_le_bytes());
    crate::info!("shadow maps: {n} x {n} instead of 1024 x 1024");
}

/// The Pro path's render-target heap ("RTAllocator"): `mov eax,23D10000h`
/// at 0x9b760, 573 MiB (the base path's `mov esi,14280000h`, 322 MiB) --
/// sized for the title's own 2560x1440: at 3616x1016 its targets took 525
/// MiB of it ("RenderTargets are overallocating memory", run
/// 20261101-203646), at 3840x1080 one allocation failed and the title
/// stopped (`int 41h`, runs -203351, -210026). Scaled with the render size's
/// pixels; the title's direct memory grows by as much (`mem::add_dmem`), so
/// its other heaps keep theirs.
const RT_HEAP: (u64, u32) = (0x9b760, 0x23D1_0000);

fn patch_rt_heap(p: &mut Patcher, w: u32, h: u32) {
    let (off, own) = RT_HEAP;
    let i = off as usize;
    if p.image.get(i) != Some(&0xb8) || p.image.get(i + 1..i + 5).is_none_or(|b| b != own.to_le_bytes()) {
        crate::warn!("render size: the title's render-target heap is not as expected: sizes above 2560x1440 may not fit");
        return;
    }
    let need = (own as u64 * w as u64 * h as u64).div_ceil(2560 * 1440).next_multiple_of(0x10000);
    if need <= own as u64 || need > u32::MAX as u64 {
        return;
    }
    p.image[i + 1..i + 5].copy_from_slice(&(need as u32).to_le_bytes());
    crate::mem::add_dmem(need - own as u64);
    crate::info!("render size: the title's render-target heap {} MiB instead of {} (its direct memory as much larger)", need >> 20, own >> 20);
}

/// The frame-rate mode switched while the game runs (the PC menu): the title's
/// stores of its mode (`FPS_WRITES`) store the chosen one as `patch_frame_mode`
/// makes them at start, or their own values again (`game`), the ConVar is set
/// through the console (2: the title's 30 fps mode in play) and the flip rate
/// follows (`tune frame_cap`). `title_thread`: the caller is a title thread
/// the console may run on (the PC menu's apply) and the command runs now;
/// otherwise it is armed for the game update thread (`devcon::run`) -- run
/// on the control thread it faulted in the title's code (run
/// 20261109-155544).
pub fn set_frame_mode(cap: crate::config::FrameCap, title_thread: bool) {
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
    let ran = if title_thread { crate::devcon::run_now(&con).map(|_| ()) } else { crate::devcon::run(&con) };
    match ran {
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

/// The executable the port's patches were made for: EU 1.01 (CUSA08809,
/// master 01.01) -- its eboot.bin's size and FNV-1a 64 over its
/// little-endian 64-bit words (zero-padded).
const KNOWN_EBOOT: (u64, u64) = (65_314_052, 0x38c4_4ec7_6dd4_d56f);

/// The render thread's wait for its render job's "ended" event (2026-12-23). `RenderThread::ThreadFunction` (0xbd6d0) waits
/// for "start" (an auto-reset event at +0 of the render object 0x2edf140), hands the frame's render job (0xcefa0) to the job
/// system (`BeginJobArray`, 0xbd8fe), waits for the event at +0x20 (0xbd908), then for the job's counter (0xbd922), and
/// loops. The job's last act sets +0x10 ("done", what the main thread waits for at the start of its next frame, 0xbd0a0)
/// and +0x20 together; both are manual-reset, and the main thread clears both when it starts the next frame (0xbcde0),
/// before it sets "start". So if the render thread is held off the processor between handing the job over and that wait,
/// for longer than the job and the main thread's next update take, the job ends, the main thread clears +0x20 and starts
/// the next frame, and the render thread then waits on +0x20 for ever, with the main thread behind it waiting for a "done"
/// no job will set. On the console the render thread has its own core; on a loaded PC this froze the game once, right
/// after a cutscene was skipped into a fight (run 20261223-031903: the render thread at 0xbd90d, the main thread at
/// 0xbd0d3, both events clear, no job queued or waiting, every worker idle, the card idle). The job's counter, waited for
/// next, reaches zero only after the job function has returned, so after it set +0x20; but that wait spins when the caller
/// isn't a fiber (0x35590: `usleep(1)`, a yield here, between looks), so leaving the event's wait out had the render thread
/// spin through every render job. Now the call goes to `handoff_wait`: the event waited for in slices of 1 ms, done as soon
/// as it is set or the counter has run out. Nothing else changes.
const HANDOFF_WAIT: (usize, [u8; 13]) = (0xbd903, [0x48, 0x8b, 0x7c, 0x24, 0x20, 0xe8, 0x93, 0xdb, 0xf7, 0xff, 0x49, 0x8b, 0x3f]);

fn patch_render_handoff(p: &mut Patcher) {
    let (at, bytes) = HANDOFF_WAIT;
    if p.image.get(at..at + bytes.len()) != Some(&bytes[..]) {
        return crate::warn!("render thread: +{:#x} isn't the wait for the render job's end event; left as it is", at + 5);
    }
    // (Test switches: `SOTC_HANDOFF_DELAY=ms` holds the render thread that long after it handed the job over, as a loaded PC
    // may; `SOTC_HANDOFF_WAIT=1` keeps the game's wait. Both together froze the game at once, the fix alone with the delay not.)
    let delay = std::env::var("SOTC_HANDOFF_DELAY").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
    if delay > 0 {
        HANDOFF_DELAY_MS.store(delay, Ordering::Relaxed);
        match p.detour(at as u64, &bytes[..5], handoff_delay_code) {
            Ok(_) => crate::warn!("render thread: held {delay} ms after handing each render job over (SOTC_HANDOFF_DELAY, a test)"),
            Err(e) => crate::warn!("render thread: the test delay not placed: {e}"),
        }
    }
    if std::env::var("SOTC_HANDOFF_WAIT").is_ok_and(|v| v == "1") {
        return crate::warn!("render thread: the game's wait for the render job's end event kept (SOTC_HANDOFF_WAIT=1, a test)");
    }
    // (The call, five bytes after the argument's load, goes to a trampoline that passes the job's counter along.)
    let t = p.next_trampoline();
    let code = match handoff_code(t) {
        Ok(c) => c,
        Err(e) => return crate::warn!("render thread: its wait for the render job's end left as it is: {e}"),
    };
    let Some(placed) = p.emit_trampoline(&code) else { return crate::warn!("render thread: no room for its wait's trampoline") };
    let call = at + 5;
    let rel = placed as i64 - (p.base as i64 + call as i64 + 5);
    let Ok(rel) = i32::try_from(rel) else { return crate::warn!("render thread: its wait's trampoline out of reach") };
    p.image[call] = 0xE8;
    p.image[call + 1..call + 5].copy_from_slice(&rel.to_le_bytes());
    crate::info!("render thread: its wait for the render job's end can't be missed any more (+{call:#x} -> {placed:#x})");
}

/// Run by the render thread in place of the game's wait for the render job's end event (+0x20): `event` is that event, `counter`
/// where the job's counter lies. The event waited for in slices of 1 ms; done when it is set, or once the counter has run out
/// (the job has ended though the main thread has cleared the event again for the next frame).
extern "sysv64" fn handoff_wait(event: u64, counter: u64) {
    // SAFETY: the game's event (its flag first) and the render thread's own variable holding its counter, as its code reads them.
    unsafe {
        let flag = *(event as *const u64);
        let counter = *(counter as *const u64);
        loop {
            if counter == 0 || std::ptr::read_volatile(counter as *const i64) == 0 {
                return;
            }
            let mut timeout: u32 = 1000;
            // (All of the pattern, no clearing: the main thread clears it, as for the game's own wait.)
            if crate::hle::kernel::sync::sceKernelWaitEventFlag::body(flag, 1, 1, std::ptr::null_mut(), &mut timeout) == 0 {
                return;
            }
        }
    }
}

/// The trampoline the render thread's call goes to (rdi = the event, as the game loaded it; the job's counter variable at
/// [rsp + 0xb8] of the caller, [rsp + 0xc0] here): calls `handoff_wait` on an aligned stack and returns.
fn handoff_code(at: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let ef = |e: IcedError| e.to_string();
    let mut a = CodeAssembler::new(64).map_err(ef)?;
    a.lea(rsi, ptr(rsp + 0xc0)).map_err(ef)?;
    a.mov(rax, rsp).map_err(ef)?;
    a.and(rsp, -16i32).map_err(ef)?;
    a.push(rax).map_err(ef)?;
    a.sub(rsp, 8i32).map_err(ef)?;
    a.mov(rax, handoff_wait as usize as u64).map_err(ef)?;
    a.call(rax).map_err(ef)?;
    a.add(rsp, 8i32).map_err(ef)?;
    a.pop(rsp).map_err(ef)?;
    a.ret().map_err(ef)?;
    a.assemble(at).map_err(ef)
}

static HANDOFF_DELAY_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

extern "sysv64" fn handoff_delay() {
    std::thread::sleep(std::time::Duration::from_millis(HANDOFF_DELAY_MS.load(Ordering::Relaxed)));
}

/// (`SOTC_HANDOFF_DELAY`) Run before the argument of the wait is loaded: calls `handoff_delay` on an aligned stack and
/// comes back with every register the code after it reads as it was (the call that follows clobbers the rest anyway).
fn handoff_delay_code(_at: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let ef = |e: IcedError| e.to_string();
    let mut a = CodeAssembler::new(64).map_err(ef)?;
    a.mov(rax, rsp).map_err(ef)?;
    a.and(rsp, -16i32).map_err(ef)?;
    a.push(rax).map_err(ef)?;
    a.sub(rsp, 8i32).map_err(ef)?;
    a.mov(rax, handoff_delay as usize as u64).map_err(ef)?;
    a.call(rax).map_err(ef)?;
    a.add(rsp, 8i32).map_err(ef)?;
    a.pop(rsp).map_err(ef)?;
    a.assemble(_at).map_err(ef)
}

/// Another version of the game (another region or update): the patches
/// check their bytes and leave out what does not match, so the PC options
/// they carry would just not work -- another port's issue #15. Logged and
/// told in a notice (a thread of its own: the file is 62 MiB).
fn check_version() {
    let _ = std::thread::Builder::new().name("version-check".into()).spawn(|| {
        let Some(path) = crate::hle::kernel::fs::host_path_existing("/app0/eboot.bin") else { return };
        let Ok(d) = std::fs::read(&path) else { return };
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for c in d.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        if (d.len() as u64, h) == KNOWN_EBOOT {
            crate::info!("game version: the port's (EU 1.01, eboot.bin {} bytes)", d.len());
            return;
        }
        crate::warn!("game version: eboot.bin is not the EU 1.01 the port was made for ({} bytes, hash {h:#x}; expected {} bytes, {:#x}): PC options that change the game's code may be missing (the log names each one left out)", d.len(), KNOWN_EBOOT.0, KNOWN_EBOOT.1);
        crate::achievements::notice("Not the game version the port was made for", "Some PC options may not work");
    });
}

pub fn apply(p: &mut Patcher, name: &str) {
    if name != "Shadow_Shipping" {
        return;
    }
    check_version();
    EBOOT.store(p.base, Ordering::Relaxed);
    patch_render_handoff(p);
    patch_frame_mode(p);
    patch_render_size(p);
    patch_ui_size(p);
    patch_shape(p);
    patch_shadow_maps(p);
    crate::fov::install(p);
    crate::bytime::workers(p);
    crate::bytime::install(p);
    // (The game's jitter, captured and widened for an upscaler: both renderers.)
    crate::gpu::upscale::install(p);
    if crate::native::on() {
        crate::native::install(p);
    } else {
        // (What these change serves the old renderer.)
        crate::particles::install(p);
        crate::instcopy::install(p);
    }
    crate::pcmenu::install(p);
    crate::handlepool::install(p);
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
