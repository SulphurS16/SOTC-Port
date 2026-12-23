//! The title's temporal anti-aliasing replaced by a vendor upscaler
//! (settings.txt `anti_aliasing`: `dlss`, `fsr`, `xess`), at the render
//! size (`upscaling = native`: DLAA, FSR Native AA, XeSS Native AA) or from
//! below the output size up to it (the other `upscaling` modes).
//!
//! Upscaling: the title renders and post-processes at the render size
//! (`render_scale`, `title_patches::patch_render_size`) and its HUD
//! composite (R::HudResolve, `Prepared::hud`) scales the finished picture up
//! to its display target as it draws the HUD over it. With a vendor
//! upscaler, the title's TAA passes the jittered scene through (exposed, its
//! flags kept: `fixup` from the scene), its depth and motion vectors are
//! copied, and at the HUD composite the upscaler brings the finished
//! picture (LDR) up to the output size in an image of the port's, which the
//! composite samples instead of the title's picture (`record_hud`,
//! `render.rs`). The vendors' guides take the scene before post-processing;
//! here the post-processing (bloom, depth of field, tone mapping) runs at
//! the render size before it, as in another port's upscaling. Without a TAA
//! that frame (menus, loads) the picture is scaled smoothly instead and the
//! upscaler's history starts again.
//!
//! The title's TAA (marker `TemporalAA`: one compute dispatch, its program
//! marked `s_mov_b32 m0, 0xa402ddac`, `shaders::Prepared::taa`) reads the lit
//! scene (RGBA16F, before exposure), the stencil copy (bits 2-5: per-pixel
//! flags), the reversed depth, the exposure its ComputeExposure pass wrote (a
//! buffer's first float), the motion vectors (RG16F in UV units: its history
//! at uv - mv) and its history; it writes the exposed, anti-aliased scene
//! (RGBA16F; alpha: its history counter << 4 | the flags) that the rest of the
//! post-processing reads (run 20261101-165346). In its place, recorded where
//! the dispatch would be (`rec::Rec::cmd_external`): the depth copied to R32F
//! (`kernels::depth_copy_cs`), the upscaler from the scene into an image of
//! the port's, and `kernels::upscale_fixup_cs` writing the title's output from
//! it -- times the exposure, the flags in its alpha.
//!
//! The jitter: the title's own (Halton 2,3 over 8 frames, eboot 0xbb950: the
//! table at 0xfa0580, its NDC offset scale * (2j - 1) with scale 0.5 or 1 per
//! pixel), captured where its view stores it (0xbbbb1) and carried with each
//! submission (`Submission::jitter`) to the graphics CP, which publishes it
//! for the frame it runs (`set_frame`).
//!
//! The vendors' libraries are the user's, from their SDKs (DLSS: NVIDIA's
//! `nvngx_dlss.dll` with the driver's NGX; FSR: AMD's signed
//! `amd_fidelityfx_loader_vk.dll` and `amd_fidelityfx_upscaler_vk.dll`; XeSS:
//! Intel's `libxess.dll`), looked for in the upscalers folders
//! (`sotc_config::Paths::upscalers`). A method that fails falls back to the
//! title's TAA for the session (logged).

use ash::vk;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};

use super::rec::REC;

/// The device the upscalers work on: the old renderer's (`gpu::vk::ctx`), or the native renderer's, given by `use_device` before
/// anything here is used.
pub struct Vkx {
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub push_desc: ash::khr::push_descriptor::Device,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// Runs something while the renderer uses none of its queues.
    alone: Alone,
}

pub type Alone = Box<dyn Fn(&mut dyn FnMut()) + Send + Sync>;

impl Vkx {
    pub fn new(instance: &ash::Instance, pdev: vk::PhysicalDevice, device: &ash::Device, alone: Alone) -> Vkx {
        // SAFETY: a physical device of that instance.
        let memory = unsafe { instance.get_physical_device_memory_properties(pdev) };
        Vkx { instance: instance.clone(), pdev, device: device.clone(), push_desc: ash::khr::push_descriptor::Device::new(instance, device), memory, alone }
    }

    /// `f` while nobody else uses any of the device's queues (Vulkan wants whoever uses one to see to that).
    pub fn alone<T>(&self, f: impl FnOnce() -> T) -> T {
        let (mut f, mut r) = (Some(f), None);
        (self.alone)(&mut || r = f.take().map(|f| f()));
        r.expect("run once")
    }

    /// Waits until the device is done with all it was given.
    fn idle(&self) {
        // SAFETY: nobody else is at the queues.
        let _ = self.alone(|| unsafe { self.device.device_wait_idle() });
    }

    /// Memory of a kind `want` names for an image of ours (a few per session: each its own).
    pub fn alloc(&self, req: vk::MemoryRequirements, want: vk::MemoryPropertyFlags) -> Result<vk::DeviceMemory, String> {
        let ty = (0..self.memory.memory_type_count)
            .find(|&i| req.memory_type_bits & (1 << i) != 0 && self.memory.memory_types[i as usize].property_flags.contains(want))
            .ok_or("no suitable memory type")?;
        let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        // SAFETY: plain allocation.
        unsafe { self.device.allocate_memory(&ai, None) }.map_err(|e| e.to_string())
    }

    pub fn free(&self, m: vk::DeviceMemory) {
        // SAFETY: memory `alloc` gave, no longer used (the callers wait for the device first).
        unsafe { self.device.free_memory(m, None) };
    }
}

static VKX: std::sync::OnceLock<Vkx> = std::sync::OnceLock::new();

/// What the native renderer's device needs for the upscalers: the instance and device extensions NGX and XeSS ask for (those the
/// device has), push descriptors for the port's own kernels here, the features XeSS asks for.
pub struct Extras;

impl gnm::gpu::Extras for Extras {
    fn instance(&self) -> Vec<std::ffi::CString> {
        dlss::extensions().0.into_iter().chain(xess::instance_extensions()).collect()
    }
    fn device(&self, i: vk::Instance, p: vk::PhysicalDevice) -> Vec<std::ffi::CString> {
        let mut l: Vec<std::ffi::CString> = dlss::extensions().1.into_iter().chain(xess::device_extensions(i, p)).collect();
        l.push(ash::khr::push_descriptor::NAME.to_owned());
        crate::info!("upscaler: the native device asked for {:?}", l);
        l
    }
    fn features(&self, i: vk::Instance, p: vk::PhysicalDevice) -> Vec<(vk::StructureType, *const std::ffi::c_void)> {
        xess::device_features(i, p)
    }
}

/// Whether a vendor's upscaler is chosen in the settings (the native renderer's device is then made for them).
pub fn chosen() -> bool {
    Method::from_setting(crate::config::settings().anti_aliasing) != Method::Game || std::env::var("SOTC_UPSCALER").is_ok()
}

/// Whether any vendor's library lies in the upscalers folders: the native renderer's device is made for them then (a quarter of a
/// second), so that the player can choose one while playing.
pub fn any() -> bool {
    ["nvngx_dlss.dll", "amd_fidelityfx_upscaler_vk.dll", "libxess.dll"].iter().any(|n| folders().iter().any(|d| d.join(n).is_file()))
}

/// The native renderer's device for the upscalers (once, before their first use).
pub fn use_device(v: Vkx) {
    if VKX.set(v).is_err() {
        crate::warn!("upscaler: a device was given twice");
    }
}

/// Whether a device is there for them.
fn has_device() -> bool {
    VKX.get().is_some() || !crate::native::on()
}

pub(crate) fn ctx() -> &'static Vkx {
    VKX.get_or_init(|| {
        let c = super::vk::ctx();
        Vkx::new(
            &c.instance,
            c.pdev,
            &c.device,
            Box::new(|f| {
                let c = super::vk::ctx();
                let _all = (c.queue.lock(), c.present_queue.as_ref().map(|q| q.lock()), c.readback_queue.as_ref().map(|q| q.lock()), c.bind_queue.as_ref().map(|q| q.lock()));
                f()
            }),
        )
    })
}

pub mod dlss;
pub mod fsr;
mod queues;
pub mod xess;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Method {
    /// The title's own temporal AA.
    Game = 0,
    Dlss = 1,
    Fsr = 2,
    Xess = 3,
}

impl Method {
    fn from_u8(v: u8) -> Method {
        match v {
            1 => Method::Dlss,
            2 => Method::Fsr,
            3 => Method::Xess,
            _ => Method::Game,
        }
    }

    pub fn from_setting(a: sotc_config::settings::AntiAliasing) -> Method {
        use sotc_config::settings::AntiAliasing;
        match a {
            AntiAliasing::Game => Method::Game,
            AntiAliasing::Dlss => Method::Dlss,
            AntiAliasing::Fsr => Method::Fsr,
            AntiAliasing::Xess => Method::Xess,
        }
    }

    /// The method's name for a backend's sizes: its native mode's, or the
    /// upscaling's with the render scale.
    pub fn name_for(self, k: Key) -> String {
        if k.render == k.output {
            return self.name().to_string();
        }
        let vendor = match self {
            Method::Game => "the game's TAA",
            Method::Dlss => "DLSS",
            Method::Fsr => "FSR",
            Method::Xess => "XeSS",
        };
        format!("{vendor} upscaling ({:.0}%)", k.render.0 as f32 * 100.0 / k.output.0.max(1) as f32)
    }

    pub fn vendor_name(self) -> &'static str {
        match self {
            Method::Game => "The game's TAA",
            Method::Dlss => "NVIDIA DLSS",
            Method::Fsr => "AMD FSR",
            Method::Xess => "Intel XeSS",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Method::Game => "the game's TAA",
            Method::Dlss => "DLAA",
            Method::Fsr => "FSR Native AA",
            Method::Xess => "XeSS Native AA",
        }
    }
}

/// The render size's fraction of the output size for this session
/// (settings.txt `upscaling` as the game started; development override
/// SOTC_RENDER_SCALE=<0.33-1>): 1 renders at the output size.
pub fn render_scale() -> f32 {
    static SCALE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *SCALE.get_or_init(|| {
        let dev = std::env::var("SOTC_RENDER_SCALE").ok().and_then(|v| v.trim().parse::<f32>().ok()).filter(|s| (0.25..=1.0).contains(s));
        let s = dev.unwrap_or_else(|| crate::config::settings().upscaling.scale());
        if s < 0.999 {
            crate::info!("upscaling: the game renders at {:.0}% of the output size per side{}", s * 100.0, if dev.is_some() { " (SOTC_RENDER_SCALE)" } else { "" });
        }
        s
    })
}

/// Whether the game renders below the output size this session.
pub fn upscaling() -> bool {
    render_scale() < 0.999
}

/// The texture LOD bias for the pixel shaders' implicit-LOD reads (f32
/// bits; 0 none): upscaling's log2(render / output), scaled by `tune
/// ups_lod_bias` (percent) -- the vendors' guides' bias, so textures keep
/// the output size's detail (`Spec::lod_bias`). A session constant: the
/// render scale is fixed at the start.
pub fn lod_bias_bits() -> u32 {
    if !upscaling() {
        return 0;
    }
    let pct = crate::tune::get(crate::tune::UPS_LOD_BIAS).clamp(0, 200) as f32 / 100.0;
    let b = render_scale().log2() * pct;
    if b.abs() < 0.01 { 0 } else { b.to_bits() }
}

static METHOD: AtomicU8 = AtomicU8::new(0);
/// Methods that failed this session (bit per method): the title's TAA again.
static FAILED: AtomicU8 = AtomicU8::new(0);

pub fn set_method(m: Method) {
    if METHOD.swap(m as u8, Ordering::Relaxed) != m as u8 {
        let k = Key { render: super::vk::window::render_size(), output: super::vk::window::output_size(), ldr: upscaling() };
        crate::info!("upscaler: {}", m.name_for(k));
    }
    update_jitter();
}

/// A method that failed: the game's anti-aliasing for the rest of the
/// session, its jitter as the title's; the player is told (a notice over
/// the picture).
fn mark_failed(m: Method) {
    if FAILED.fetch_or(1 << m as u8, Ordering::Relaxed) & (1 << m as u8) == 0 {
        crate::achievements::notice(&format!("{} could not start (see the log)", m.vendor_name()), "Using the game's anti-aliasing");
    }
    update_jitter();
}

pub fn method() -> Method {
    Method::from_u8(METHOD.load(Ordering::Relaxed))
}

/// Whether the title's TAA is to be replaced now.
pub fn wanted() -> bool {
    let m = METHOD.load(Ordering::Relaxed);
    m != 0 && FAILED.load(Ordering::Relaxed) & (1 << m) == 0
}

/// The folders the vendors' libraries are looked for in.
fn folders() -> Vec<std::path::PathBuf> {
    sotc_config::paths::Paths::current().upscalers()
}

/// Whether `m` can run on this PC as far as can be told before its first
/// use (the PC menu lists those): its libraries are present, and for DLSS
/// an NVIDIA graphics card whose driver has NGX. Err: why not.
pub fn available(m: Method) -> Result<(), String> {
    if m != Method::Game && !has_device() {
        return Err("the native renderer started without the upscalers (chosen after the start: from the next start)".into());
    }
    let has = |name: &str| folders().iter().any(|d| d.join(name).is_file());
    match m {
        Method::Game => Ok(()),
        Method::Fsr => {
            if has("amd_fidelityfx_loader_vk.dll") && has("amd_fidelityfx_upscaler_vk.dll") {
                Ok(())
            } else {
                Err("AMD FSR's libraries are not in the upscalers folder".into())
            }
        }
        Method::Xess => if has("libxess.dll") { Ok(()) } else { Err("Intel XeSS's libxess.dll is not in the upscalers folder".into()) },
        Method::Dlss => {
            let c = ctx();
            if unsafe { c.instance.get_physical_device_properties(c.pdev) }.vendor_id != 0x10DE {
                return Err("NVIDIA DLSS needs an NVIDIA RTX graphics card".into());
            }
            if !dlss::has_ngx() {
                return Err("this NVIDIA driver has no NGX (DLSS needs an RTX card and a recent driver)".into());
            }
            let beside = sotc_config::paths::Paths::current().exe_dir.join("nvngx_dlss.dll").is_file();
            if beside || has("nvngx_dlss.dll") {
                Ok(())
            } else {
                Err("NVIDIA's nvngx_dlss.dll is not in the upscalers folder (see the readme: it is not included)".into())
            }
        }
    }
}

/// A vendor library from the upscalers folders, loaded (kept for the
/// session), its folder searched for its own dependencies.
pub(crate) fn load_library(name: &str) -> Result<isize, String> {
    use windows_sys::Win32::System::LibraryLoader::{LoadLibraryExW, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR};
    let dirs = folders();
    for d in &dirs {
        let p = d.join(name);
        if !p.is_file() {
            continue;
        }
        let w: Vec<u16> = p.as_os_str().encode_wide_nul();
        let h = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) };
        if h.is_null() {
            return Err(format!("{} would not load ({})", p.display(), std::io::Error::last_os_error()));
        }
        crate::info!("upscaler: {} loaded", p.display());
        return Ok(h as isize);
    }
    Err(format!("{name} not found in {}", dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")))
}

/// An export of a library `load_library` gave.
pub(crate) fn symbol(lib: isize, name: &str) -> Result<*const std::ffi::c_void, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    let c = std::ffi::CString::new(name).unwrap();
    match unsafe { GetProcAddress(lib as _, c.as_ptr() as *const u8) } {
        Some(f) => Ok(f as *const std::ffi::c_void),
        None => Err(format!("no {name} export")),
    }
}

trait WideNul {
    fn encode_wide_nul(&self) -> Vec<u16>;
}

impl WideNul for std::ffi::OsStr {
    fn encode_wide_nul(&self) -> Vec<u16> {
        use std::os::windows::ffi::OsStrExt;
        self.encode_wide().chain(std::iter::once(0)).collect()
    }
}

// ---------------------------------------------------------------------------
// The jitter

/// The title's latest projection jitter: its NDC offset (x, y), the scale it
/// came from (x, y; f32 bits) and a count of stores.
static JITTER: [AtomicU32; 5] = [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];
/// The jitter of the frame the graphics CP runs (`set_frame`).
static FRAME_JITTER: AtomicU64 = AtomicU64::new(0);

/// `vmovlps [rbx+80h],xmm0`: the view's jitter stored (the call before it
/// returned it; its argument at [rbp-30h], the scale).
const SITE: (u64, &[u8]) = (0xbbbb1, &[0xc5, 0xf8, 0x13, 0x83, 0x80, 0x00, 0x00, 0x00]);

/// The jitter's caller (0xbbb00): `vmovss xmm0,[rcx+rax*4]` takes its scale
/// per pixel from {0.5, 1.0} at 0xfa06e0 by a mode byte (eax; 0 in this
/// build: +-0.25 px), and `mov rdi,r14; vdivss xmm0,xmm1,xmm0` follows its
/// phase count (`mov edx,8`; the jitter function takes up to 47 of its
/// 48-entry Halton (2,3) table, eboot 0xbb950).
const SCALE_SITE: (u64, &[u8]) = (0xbbb50, &[0xc5, 0xfa, 0x10, 0x04, 0x81]);
const PHASES_SITE: (u64, &[u8]) = (0xbbb96, &[0x4c, 0x89, 0xf7, 0xc5, 0xf2, 0x5e, 0xc0]);

/// A vendor upscaler's jitter (`update_jitter`): nonzero = the scale 1.0
/// (samples over the whole pixel, +-0.5 px) and `JITTER_PHASES` phases --
/// NVIDIA's guide: 8 x (output / render)^2 -- instead of the title's 0.5
/// and 8, which its own TAA keeps.
static JITTER_FULL: AtomicU8 = AtomicU8::new(0);
static JITTER_PHASES: AtomicU32 = AtomicU32::new(8);
/// Both jitter detours are in.
static JITTER_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The jitter for the method in use (its choice and failures).
fn update_jitter() {
    if !JITTER_OK.load(Ordering::Relaxed) || crate::tune::get(crate::tune::UPSCALE_JITTER) & 8 != 0 {
        JITTER_FULL.store(0, Ordering::Relaxed);
        return;
    }
    let full = wanted();
    let s = render_scale().max(0.25);
    let phases = ((8.0 / (s * s)).round() as u32).clamp(8, 47);
    JITTER_PHASES.store(phases, Ordering::Relaxed);
    if JITTER_FULL.swap(full as u8, Ordering::Relaxed) != full as u8 {
        crate::info!("upscaler: the title's jitter {}", if full { format!("over the whole pixel in {phases} phases") } else { "as the title's (+-0.25 px, 8 phases)".into() });
    }
}

/// At load (title_patches::apply).
pub fn install(p: &mut crate::patch::Patcher) {
    let scale = p.detour(SCALE_SITE.0, SCALE_SITE.1, |at| {
        use iced_x86::code_asm::*;
        let ef = |e: IcedError| e.to_string();
        let mut a = CodeAssembler::new(64).map_err(ef)?;
        let mut keep = a.create_label();
        // (r11 is free here: the next call clobbers it.)
        a.mov(r11, JITTER_FULL.as_ptr() as u64).map_err(ef)?;
        a.cmp(byte_ptr(r11), 0).map_err(ef)?;
        a.je(keep).map_err(ef)?;
        a.mov(eax, 1).map_err(ef)?;
        a.set_label(&mut keep).map_err(ef)?;
        a.nop().map_err(ef)?;
        a.assemble(at).map_err(ef)
    });
    let phases = p.detour(PHASES_SITE.0, PHASES_SITE.1, |at| {
        use iced_x86::code_asm::*;
        let ef = |e: IcedError| e.to_string();
        let mut a = CodeAssembler::new(64).map_err(ef)?;
        let mut keep = a.create_label();
        a.mov(r11, JITTER_FULL.as_ptr() as u64).map_err(ef)?;
        a.cmp(byte_ptr(r11), 0).map_err(ef)?;
        a.je(keep).map_err(ef)?;
        a.mov(r11, JITTER_PHASES.as_ptr() as u64).map_err(ef)?;
        a.mov(edx, dword_ptr(r11)).map_err(ef)?;
        a.set_label(&mut keep).map_err(ef)?;
        a.nop().map_err(ef)?;
        a.assemble(at).map_err(ef)
    });
    match scale.and(phases) {
        Ok(_) => {
            JITTER_OK.store(true, Ordering::Relaxed);
            update_jitter();
        }
        // (Both or neither: the title's own jitter then.)
        Err(e) => crate::warn!("upscaler: the title's jitter not widened ({e}): its own for every method"),
    }
    let r = p.detour(SITE.0, SITE.1, |at| {
        use iced_x86::code_asm::*;
        let ef = |e: IcedError| e.to_string();
        let mut a = CodeAssembler::new(64).map_err(ef)?;
        // (r11 and xmm15 are caller-saved and unused up to the function's
        // return; the flags are set again by its next compare.)
        a.mov(r11, JITTER.as_ptr() as u64).map_err(ef)?;
        a.vmovlps(qword_ptr(r11), xmm0).map_err(ef)?;
        a.vmovq(xmm15, qword_ptr(rbp - 0x30)).map_err(ef)?;
        a.vmovlps(qword_ptr(r11 + 8), xmm15).map_err(ef)?;
        a.add(dword_ptr(r11 + 16), 1).map_err(ef)?;
        a.assemble(at).map_err(ef)
    });
    if let Err(e) = r {
        crate::warn!("upscaler: the title's jitter not captured ({e}): upscalers off");
        FAILED.store(0xFF, Ordering::Relaxed);
    }
}

/// The latest jitter (NDC x, y as f32 bits), for a submission.
pub fn capture() -> u64 {
    JITTER[0].load(Ordering::Relaxed) as u64 | (JITTER[1].load(Ordering::Relaxed) as u64) << 32
}

/// The graphics CP starts a submission carrying this jitter.
pub fn set_frame(j: u64) {
    FRAME_JITTER.store(j, Ordering::Relaxed);
}

/// The frame's jitter in pixels at `size`, as the vendors take it: the
/// sub-pixel offset of the frame's samples (`tune ups_jitter` flips signs).
fn jitter_px(size: (u32, u32)) -> (f32, f32) {
    jitter_px_of(FRAME_JITTER.load(Ordering::Relaxed), size)
}

/// The same for a jitter captured (`capture`) when the frame was recorded.
fn jitter_px_of(j: u64, size: (u32, u32)) -> (f32, f32) {
    let (nx, ny) = (f32::from_bits(j as u32), f32::from_bits((j >> 32) as u32));
    let t = crate::tune::get(crate::tune::UPSCALE_JITTER);
    if t & 4 != 0 {
        return (0.0, 0.0);
    }
    // (NDC y up, pixels down.)
    let (mut x, mut y) = (nx * size.0 as f32 * 0.5, -ny * size.1 as f32 * 0.5);
    if t & 1 != 0 {
        x = -x;
    }
    if t & 2 != 0 {
        y = -y;
    }
    (x, y)
}

// ---------------------------------------------------------------------------
// The frame's inputs (from the TAA dispatch's descriptors) and its recording

#[derive(Clone, Copy, Debug)]
pub struct Img {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub format: vk::Format,
    /// The image's extent (may exceed the render size: padded targets).
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Inputs {
    /// The render size (the scene's T#).
    pub size: (u32, u32),
    pub color: Img,
    pub mv: Img,
    pub depth_view: vk::ImageView,
    pub stencil_view: vk::ImageView,
    /// The exposure's binding and its dword index there.
    pub exposure: vk::DescriptorBufferInfo,
    pub exposure_index: u32,
    pub output_view: vk::ImageView,
    /// Upscaling with the native renderer: the picture at the screen's size, which the frame's last steps go on with, and its size
    /// (`native::taa`); the title's output then gets it brought down.
    pub large: Option<(vk::ImageView, (u32, u32))>,
}

/// What a vendor upscaler gets each frame.
pub struct Frame<'a> {
    pub color: &'a Img,
    pub mv: &'a Img,
    /// The depth as R32F (the port's copy).
    pub depth: &'a Img,
    /// The port's RGBA16F image it writes.
    pub output: &'a Img,
    /// The render size (the inputs' region) and the output size.
    pub size: (u32, u32),
    pub out_size: (u32, u32),
    pub jitter: (f32, f32),
    pub mv_scale: (f32, f32),
    pub reset: bool,
    pub dt_ms: f32,
}

/// How a backend is made: the render and output sizes and its input --
/// the lit scene before exposure (HDR, the native modes at the title's TAA)
/// or the finished picture (LDR, upscaling at the HUD composite).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Key {
    pub render: (u32, u32),
    pub output: (u32, u32),
    pub ldr: bool,
}

trait Backend: Send {
    fn evaluate(&mut self, cb: vk::CommandBuffer, f: &Frame) -> Result<(), String>;
}

/// Held while a vendor's library makes something or lets it go: they aren't made for two threads at once (Intel's takes over a second to begin; in another port
///  port whoever went through the choices faster than that had it fault).
static ONE: Mutex<()> = Mutex::new(());

/// What an upscaler no longer uses: recordings made so far may still name it, sent or not.
enum Old {
    Backend(Box<dyn Backend>),
    Image(Own),
}
static OLD: Mutex<Vec<(gnm::gpu::Point, Old)>> = Mutex::new(Vec::new());

impl Old {
    fn gone(self) {
        match self {
            Old::Backend(b) => {
                let _one = ONE.lock();
                drop(b);
            }
            Old::Image(i) => i.destroy(),
        }
    }
}

/// Lets it go once the device is done with everything recorded so far (`sweep`); with the old renderer, which records nothing ahead, at once.
fn let_go(x: Old) {
    match crate::native::card() {
        Some(g) => OLD.lock().push((g.point(), x)),
        None => {
            ctx().idle();
            x.gone();
        }
    }
}

/// Now and then: what is over of that, on a thread of its own (a library may take its time).
fn sweep() {
    let Some(g) = crate::native::card() else { return };
    let mut l = OLD.lock();
    if l.is_empty() {
        return;
    }
    let mut over = Vec::new();
    let mut i = 0;
    while i < l.len() {
        if g.passed(&mut l[i].0) { over.push(l.remove(i).1) } else { i += 1 }
    }
    drop(l);
    if !over.is_empty() {
        let _ = std::thread::Builder::new().name("upscaler gone".into()).spawn(move || over.into_iter().for_each(Old::gone));
    }
}

fn make(m: Method, k: Key) -> Result<Box<dyn Backend>, String> {
    let _one = ONE.lock();
    match m {
        Method::Fsr => Ok(Box::new(fsr::Fsr::new(k)?)),
        Method::Dlss => Ok(Box::new(dlss::Dlss::new(k)?)),
        Method::Xess => Ok(Box::new(xess::Xess::new(k)?)),
        Method::Game => Err("no upscaler".into()),
    }
}

/// An image of the port's (the depth copy, the upscaler's output).
struct Own {
    img: Img,
    memory: vk::DeviceMemory,
}

impl Own {
    fn new(w: u32, h: u32, format: vk::Format) -> Result<Own, String> {
        let c = ctx();
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
        unsafe {
            let image = c.device.create_image(&ici, None).map_err(|e| e.to_string())?;
            let memory = match c.alloc(c.device.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                Ok(m) => m,
                Err(e) => {
                    c.device.destroy_image(image, None);
                    return Err(e);
                }
            };
            c.device.bind_image_memory(image, memory, 0).map_err(|e| e.to_string())?;
            let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
            let view = c.device.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(range), None).map_err(|e| e.to_string())?;
            Ok(Own { img: Img { image, view, format, width: w, height: h }, memory })
        }
    }

    /// Destroyed once the GPU is done with it (the caller waits).
    fn destroy(self) {
        let c = ctx();
        unsafe {
            c.device.destroy_image_view(self.img.view, None);
            c.device.destroy_image(self.img.image, None);
        }
        c.free(self.memory);
    }
}

struct Kernel {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

unsafe fn kernel(words: &[u32], bindings: &[vk::DescriptorType], push: u32) -> Result<Kernel, String> {
    let c = ctx();
    unsafe {
        let module = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None).map_err(|e| e.to_string())?;
        let b: Vec<vk::DescriptorSetLayoutBinding> = bindings
            .iter()
            .enumerate()
            .map(|(i, &t)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(t).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
            .collect();
        let set_layout = c
            .device
            .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&b), None)
            .map_err(|e| e.to_string())?;
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(push)];
        let sls = [set_layout];
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&ranges), None).map_err(|e| e.to_string())?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        let pipeline = c.device.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
        c.device.destroy_shader_module(module, None);
        Ok(Kernel { set_layout, layout, pipeline })
    }
}

struct Kernels {
    depth: Kernel,
    fixup: Kernel,
    picture: Kernel,
}

struct Images {
    /// The render size and the upscaler's output's.
    size: ((u32, u32), (u32, u32)),
    depth: Own,
    output: Own,
    /// Not yet in GENERAL layout.
    fresh: bool,
}

/// Upscaling's images: the motion vectors' copy at the render size and
/// the output-size picture the HUD composite samples (made when that draw
/// is recorded: its view goes into the draw's descriptors).
struct HudImages {
    mv: Option<Own>,
    out: Option<(Own, bool)>,
}

#[derive(Default)]
struct State {
    kernels: Option<Kernels>,
    images: Option<Images>,
    backend: Option<(Method, Key, Box<dyn Backend>)>,
    /// GPU frame of the last replaced TAA, and when.
    last: Option<(u64, std::time::Instant)>,
    frames: u64,
    /// Upscaling: the frame the TAA pass-through prepared (its jitter, its
    /// render size), taken by that frame's HUD composite.
    prepared: Option<((f32, f32), (u32, u32))>,
    /// Upscaling: the HUD composite's last frame and whether the upscaler
    /// ran there (a frame without starts its history again).
    hud_frames: u64,
    reset_next: bool,
    /// Milliseconds from the engine's frame before to its last.
    dt: f32,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static HUD: Mutex<HudImages> = Mutex::new(HudImages { mv: None, out: None });

/// Records the replacement of the title's TAA into `cmd` in stream order.
/// False: not now (the dispatch runs as the title's).
pub fn record(cmd: vk::CommandBuffer, i: Inputs) -> bool {
    if !wanted() {
        return false;
    }
    let m = method();
    let jitter = jitter_px(i.size);
    if upscaling() {
        // (The motion vectors' copy, made here: its size is known now.)
        if let Err(e) = hud_mv(i.size) {
            crate::warn!("upscaler: the motion vectors' copy could not be made ({e}): the game's anti-aliasing for this session");
            mark_failed(m);
            return false;
        }
        TAA_FRAME.store(super::FRAMES.load(Ordering::Relaxed), Ordering::Relaxed);
        unsafe { REC.cmd_external(cmd, move |cb| run_prepare(cb, &i, jitter)) };
        return true;
    }
    // (The title's TAA until the backend is made on a thread of its own: `ready_for`.)
    if !ready_for(i.size, i.size) {
        return false;
    }
    unsafe { REC.cmd_external(cmd, move |cb| run(cb, m, &i, jitter)) };
    true
}

/// The GPU frame (`gpu::FRAMES`, as the CP saw it) of the last TAA the
/// pass-through replaced: a HUD composite later than the next frame finds
/// none to take (menus, loads).
static TAA_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

fn hud_mv(size: (u32, u32)) -> Result<(), String> {
    let mut h = HUD.lock();
    if h.mv.as_ref().is_some_and(|o| (o.img.width, o.img.height) == size) {
        return Ok(());
    }
    if let Some(old) = h.mv.take() {
        let_go(Old::Image(old));
    }
    h.mv = Some(Own::new(size.0, size.1, vk::Format::R16G16_SFLOAT)?);
    // (Its layout: GENERAL at the first copy, `run_prepare`.)
    MV_FRESH.store(true, Ordering::Relaxed);
    Ok(())
}

static MV_FRESH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The HUD composite's frame sample, upscaling: records the chosen
/// upscaler from the finished picture (`frame`, `render` its region) to the
/// output size and returns the view the composite samples instead (None: the
/// title's own picture and scaling).
pub fn record_hud(cmd: vk::CommandBuffer, frame: Img, render: (u32, u32), output: (u32, u32)) -> Option<vk::ImageView> {
    if !upscaling() || !wanted() || render == output {
        return None;
    }
    let m = method();
    let view = {
        let mut h = HUD.lock();
        if !h.out.as_ref().is_some_and(|(o, _)| (o.img.width, o.img.height) == output) {
            if let Some((old, _)) = h.out.take() {
                let_go(Old::Image(old));
            }
            match Own::new(output.0, output.1, vk::Format::R16G16B16A16_SFLOAT) {
                Ok(o) => h.out = Some((o, true)),
                Err(e) => {
                    crate::warn!("upscaler: the output-size picture could not be made ({e}): the game's own scaling");
                    mark_failed(m);
                    return None;
                }
            }
        }
        h.out.as_ref().unwrap().0.img.view
    };
    // (A TAA replaced this frame or the one before -- the composite may be
    // recorded by a worker after the CP passed the next frame's TAA.)
    let taa = TAA_FRAME.load(Ordering::Relaxed);
    let now = super::FRAMES.load(Ordering::Relaxed);
    let with = taa != u64::MAX && now <= taa + 1;
    unsafe { REC.cmd_external(cmd, move |cb| run_hud(cb, m, frame, render, output, with)) };
    Some(view)
}

/// A backend being made on a thread of its own, and one made, not yet taken into use: a vendor's library starting and its context
/// being made take seconds (DLSS 3 to 5, FSR 1.9, XeSS 1.6 on this PC), which the first frame with the method stood still for. As
/// another port does with its upscalers, the native renderer has the game's own anti-aliasing until it is made.
/// (Answered with None: somebody chose another one before its turn came.)
type Making = std::sync::mpsc::Receiver<Option<Result<Box<dyn Backend>, String>>>;
type Made = Option<(Method, Key, Box<dyn Backend>)>;
static MAKING: Mutex<(Option<(Method, Key, Making)>, Made)> = Mutex::new((None, None));
/// The method and sizes the backend in use was made for (`code`; 0: none), read at each TAA without `STATE`'s lock.
static IN_USE: AtomicU64 = AtomicU64::new(0);

fn code(m: Method, k: Key) -> u64 {
    let d = |v: u32, at: u32| (v as u64 & 0x3FFF) << at;
    (m as u64 + 1) | (k.ldr as u64) << 4 | d(k.render.0, 8) | d(k.render.1, 22) | d(k.output.0, 36) | d(k.output.1, 50)
}

/// The backend made for `m` and `k`, if one is waiting.
fn take_made(m: Method, k: Key) -> Option<Box<dyn Backend>> {
    let mut g = MAKING.lock();
    if g.1.as_ref().is_some_and(|x| x.0 == m && x.1 == k) { g.1.take().map(|x| x.2) } else { None }
}

/// Whether the chosen method's backend from `size` to `output` is made (the native renderer, at the game's TAA; the same size:
/// native anti-aliasing): if not, it is begun on a thread of its own, once, and the game's own anti-aliasing runs meanwhile.
pub fn ready_for(size: (u32, u32), output: (u32, u32)) -> bool {
    let m = method();
    let k = Key { render: size, output, ldr: false };
    if IN_USE.load(Ordering::Relaxed) == code(m, k) {
        return true;
    }
    let mut g = MAKING.lock();
    let answer = g.0.as_ref().map(|(mm, kk, rx)| (*mm, *kk, rx.try_recv()));
    match answer {
        Some((mm, kk, Ok(Some(Ok(b))))) => {
            crate::info!("upscaler: {} made on a thread of its own, in use from the next frame", mm.name_for(kk));
            // (One made and never taken into use: no recording names it.)
            if let Some((_, _, unused)) = g.1.replace((mm, kk, b)) {
                let _ = std::thread::Builder::new().name("upscaler gone".into()).spawn(move || Old::Backend(unused).gone());
            }
            g.0 = None;
        }
        Some((_, _, Ok(None))) => g.0 = None,
        Some((mm, _, Ok(Some(Err(e))))) => {
            crate::warn!("upscaler: {} could not be made ({e}): the game's anti-aliasing for this session", mm.vendor_name());
            mark_failed(mm);
            g.0 = None;
        }
        Some((mm, _, Err(std::sync::mpsc::TryRecvError::Disconnected))) => {
            mark_failed(mm);
            g.0 = None;
        }
        _ => {}
    }
    if g.1.as_ref().is_some_and(|x| x.0 == m && x.1 == k) {
        return true;
    }
    if g.0.as_ref().is_none_or(|x| x.0 != m || x.1 != k) {
        let (send, receive) = std::sync::mpsc::channel();
        let started = std::thread::Builder::new().name("upscaler".into()).spawn(move || {
            // (One after another; what is no longer wished for when its turn comes isn't made.)
            static TURN: Mutex<()> = Mutex::new(());
            let _turn = TURN.lock();
            if method() != m {
                let _ = send.send(None);
                return;
            }
            let t = std::time::Instant::now();
            let r = make(m, k);
            crate::info!("upscaler: {} made in {} ms on a thread of its own{}", m.name_for(k), t.elapsed().as_millis(), if r.is_err() { " (failed)" } else { "" });
            if let Err(std::sync::mpsc::SendError(Some(Ok(b)))) = send.send(Some(r)) {
                // (Nobody waits for it any more.)
                Old::Backend(b).gone();
            }
        });
        match started {
            Ok(_) => g.0 = Some((m, k, receive)),
            Err(e) => {
                crate::warn!("upscaler: no thread to make {} on ({e})", m.vendor_name());
                mark_failed(m);
            }
        }
    }
    false
}

thread_local! {
    /// Which picture between two of the engine's frames is recorded on this thread (1 the first); 0: none, a frame of the engine's.
    static PICTURE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
/// How many of them the upscaler has made since the engine's last frame.
static SINCE: AtomicU32 = AtomicU32::new(0);

/// Records commands of picture `k` behind the engine's last frame (`native::between`).
pub fn for_picture(k: u32, f: impl FnOnce()) {
    PICTURE.set(k);
    f();
    PICTURE.set(0);
}

/// Which part of the motion it is told an upscaler's own last picture hasn't seen yet. A picture between is told how far all has gone since the
/// engine's frame before it, but the one before it was already on that way; and so for the engine's next frame.
fn went() -> f32 {
    match PICTURE.get() {
        0 => 1.0 / (SINCE.swap(0, Ordering::Relaxed) + 1) as f32,
        k => {
            SINCE.store(k, Ordering::Relaxed);
            1.0 / k as f32
        }
    }
}

/// The native renderer, where the game's TAA would have run: the chosen upscaler's frame into `cb` (`native::taa`), with the
/// jitter the game had stored when it recorded the dispatch (`capture`) and the method that was ready then (`m`: the player may have
/// chosen another since, which isn't made yet). If that one was given up since, the scene as it is.
pub fn run_native(cb: vk::CommandBuffer, m: Method, i: &Inputs, ndc: u64) {
    if FAILED.load(Ordering::Relaxed) & (1 << m as u8) == 0 {
        run(cb, m, i, jitter_px_of(ndc, i.size));
    } else {
        let mut g = STATE.lock();
        let st = g.get_or_insert_with(State::default);
        if let Err(e) = st.plain(cb, i) {
            crate::warn!("upscaler: the plain copy failed ({e})");
        }
    }
}

fn run(cb: vk::CommandBuffer, m: Method, i: &Inputs, jitter: (f32, f32)) {
    sweep();
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(State::default);
    if let Err(e) = st.run(cb, m, i, jitter) {
        crate::warn!("upscaler: {} failed ({e}): the game's anti-aliasing for this session", m.vendor_name());
        mark_failed(m);
        if let Some(old) = st.backend.take() {
            let_go(Old::Backend(old.2));
        }
        IN_USE.store(0, Ordering::Relaxed);
        // (This frame: the scene as it is, exposed, so the frame is whole.)
        if let Err(e) = st.plain(cb, i) {
            crate::warn!("upscaler: the plain copy failed too ({e})");
        }
    }
}

/// Upscaling, at the TAA: the depth and motion vectors copied, the scene
/// passed through (exposed, its flags kept), the frame's jitter kept for its
/// HUD composite.
fn run_prepare(cb: vk::CommandBuffer, i: &Inputs, jitter: (f32, f32)) {
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(State::default);
    if let Err(e) = st.prepare(cb, i, jitter) {
        crate::warn!("upscaler: the pass-through failed ({e})");
    }
}

fn run_hud(cb: vk::CommandBuffer, m: Method, frame: Img, render: (u32, u32), output: (u32, u32), with: bool) {
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(State::default);
    let h = HUD.lock();
    let Some((out, fresh)) = h.out.as_ref() else { return };
    let out = out.img;
    let fresh = *fresh;
    drop(h);
    if fresh {
        layout_general(cb, &[out.image]);
        if let Some((_, f)) = HUD.lock().out.as_mut() {
            *f = false;
        }
    }
    let prepared = st.prepared.take();
    let r = match (with, prepared) {
        (true, Some((jitter, size))) if size == render => st.hud(cb, m, &frame, &out, render, output, jitter),
        _ => {
            st.reset_next = true;
            blit(cb, &frame, render, &out);
            Ok(())
        }
    };
    if let Err(e) = r {
        crate::warn!("upscaler: {} failed ({e}): the game's anti-aliasing for this session", m.vendor_name());
        mark_failed(m);
        if let Some(old) = st.backend.take() {
            let_go(Old::Backend(old.2));
        }
        IN_USE.store(0, Ordering::Relaxed);
        blit(cb, &frame, render, &out);
    }
}

fn barrier(cb: vk::CommandBuffer) {
    let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    unsafe { ctx().device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[mb], &[], &[]) };
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }
}

/// New images of the port's into GENERAL layout.
fn layout_general(cb: vk::CommandBuffer, images: &[vk::Image]) {
    let b: Vec<vk::ImageMemoryBarrier> = images
        .iter()
        .map(|&image| {
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(color_range())
        })
        .collect();
    unsafe { ctx().device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &b) };
}

/// The picture's `render` region scaled smoothly over `out` (no upscaler
/// this frame).
fn blit(cb: vk::CommandBuffer, src: &Img, render: (u32, u32), out: &Img) {
    barrier(cb);
    let sub = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
    let region = vk::ImageBlit {
        src_subresource: sub,
        src_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: render.0.min(src.width) as i32, y: render.1.min(src.height) as i32, z: 1 }],
        dst_subresource: sub,
        dst_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: out.width as i32, y: out.height as i32, z: 1 }],
    };
    unsafe { ctx().device.cmd_blit_image(cb, src.image, vk::ImageLayout::GENERAL, out.image, vk::ImageLayout::GENERAL, &[region], vk::Filter::LINEAR) };
    barrier(cb);
}

fn image_info(view: vk::ImageView) -> vk::DescriptorImageInfo {
    vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::GENERAL }
}

impl State {
    fn kernels(&mut self) -> Result<&Kernels, String> {
        if self.kernels.is_none() {
            let s = vk::DescriptorType::SAMPLED_IMAGE;
            let depth = unsafe { kernel(&gcn::translate::kernels::depth_copy_cs(), &[s, vk::DescriptorType::STORAGE_IMAGE], 8)? };
            let fixup = unsafe { kernel(&gcn::translate::kernels::upscale_fixup_cs(), &[s, s, vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::STORAGE_IMAGE], 20)? };
            let words: Vec<u32> = include_bytes!("../../native/programs/picture.spv").chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            let picture = unsafe { kernel(&words, &[s, s, vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::STORAGE_IMAGE], 28)? };
            self.kernels = Some(Kernels { depth, fixup, picture });
        }
        Ok(self.kernels.as_ref().unwrap())
    }

    fn images(&mut self, cb: vk::CommandBuffer, size: (u32, u32), out: (u32, u32)) -> Result<(), String> {
        if self.images.as_ref().is_some_and(|i| i.size == (size, out)) {
            return Ok(());
        }
        if let Some(old) = self.images.take() {
            // (A new size: the old ones may still be in flight.)
            let_go(Old::Image(old.depth));
            let_go(Old::Image(old.output));
        }
        let depth = Own::new(size.0, size.1, vk::Format::R32_SFLOAT)?;
        let output = match Own::new(out.0, out.1, vk::Format::R16G16B16A16_SFLOAT) {
            Ok(o) => o,
            Err(e) => {
                depth.destroy();
                return Err(e);
            }
        };
        self.images = Some(Images { size: (size, out), depth, output, fresh: true });
        self.layouts(cb);
        Ok(())
    }

    /// The new images into GENERAL layout.
    fn layouts(&mut self, cb: vk::CommandBuffer) {
        let Some(im) = self.images.as_mut().filter(|i| i.fresh) else { return };
        layout_general(cb, &[im.depth.img.image, im.output.img.image]);
        im.fresh = false;
    }

    /// The backend for `m` and `k`, made anew when either changed (history
    /// reset: true).
    fn backend(&mut self, m: Method, k: Key) -> Result<bool, String> {
        if self.backend.as_ref().is_some_and(|b| b.0 == m && b.1 == k) {
            return Ok(false);
        }
        if let Some(old) = self.backend.take() {
            let_go(Old::Backend(old.2));
        }
        let t0 = std::time::Instant::now();
        // (Made on a thread of its own already, for the native renderer: `ready_for`.)
        let b = match take_made(m, k) {
            Some(b) => b,
            None => make(m, k)?,
        };
        IN_USE.store(code(m, k), Ordering::Relaxed);
        crate::info!(
            "upscaler: {} from {}x{} to {}x{}{} ({:.0} ms to set up)",
            m.name_for(k),
            k.render.0,
            k.render.1,
            k.output.0,
            k.output.1,
            if k.ldr { ", the finished picture" } else { "" },
            t0.elapsed().as_secs_f64() * 1e3
        );
        self.backend = Some((m, k, b));
        self.frames = 0;
        Ok(true)
    }

    /// The time since the last upscaled frame and whether the history is
    /// stale (a pause of the TAA: menus, loads).
    fn timing(&mut self) -> (f32, bool) {
        let frame = super::FRAMES.load(Ordering::Relaxed);
        let now = std::time::Instant::now();
        let r = match self.last {
            Some((f, t)) => ((now - t).as_secs_f32() * 1e3, frame > f + 4),
            None => (16.7, false),
        };
        self.last = Some((frame, now));
        self.frames += 1;
        (r.0.clamp(1.0, 100.0), r.1)
    }

    fn mv_scale(size: (u32, u32)) -> (f32, f32) {
        let mt = crate::tune::get(crate::tune::UPSCALE_MV);
        (if mt & 1 != 0 { size.0 as f32 } else { -(size.0 as f32) }, if mt & 2 != 0 { size.1 as f32 } else { -(size.1 as f32) })
    }

    /// The depth as R32F into the port's copy.
    fn depth_copy(&mut self, cb: vk::CommandBuffer, i: &Inputs) -> Result<(), String> {
        let (w, h) = i.size;
        let c = ctx();
        let k = &self.kernels()?.depth;
        let (pipeline, layout) = (k.pipeline, k.layout);
        let dst_view = self.images.as_ref().ok_or("no depth image")?.depth.img.view;
        barrier(cb);
        unsafe {
            c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            let src = [image_info(i.depth_view)];
            let dst = [image_info(dst_view)];
            let w0 = [
                vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&src),
                vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&dst),
            ];
            c.push_desc.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &w0);
            let pc: Vec<u8> = [w, h].iter().flat_map(|v| v.to_le_bytes()).collect();
            c.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            c.device.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
        }
        barrier(cb);
        Ok(())
    }

    fn run(&mut self, cb: vk::CommandBuffer, m: Method, i: &Inputs, jitter: (f32, f32)) -> Result<(), String> {
        let (w, h) = i.size;
        let to = i.large.map_or(i.size, |l| l.1);
        let key = Key { render: i.size, output: to, ldr: false };
        self.kernels()?;
        self.images(cb, i.size, to)?;
        let mut reset = self.backend(m, key)?;
        let between = PICTURE.get() > 0;
        let went = went();
        // (A picture between follows the frame it was drawn from: its time is a part of that one's.)
        let (dt_ms, stale) = if between { (self.dt, false) } else { self.timing() };
        self.dt = dt_ms;
        let dt_ms = (dt_ms * went).max(1.0);
        reset |= stale;
        self.depth_copy(cb, i)?;
        let im = self.images.as_ref().unwrap();
        let s = Self::mv_scale(i.size);
        let f = Frame { color: &i.color, mv: &i.mv, depth: &im.depth.img, output: &im.output.img, size: i.size, out_size: to, jitter, mv_scale: (s.0 * went, s.1 * went), reset, dt_ms };
        let out = im.output.img.view;
        let (_, _, b) = self.backend.as_mut().unwrap();
        b.evaluate(cb, &f)?;
        barrier(cb);
        match i.large {
            Some((large, size)) => {
                self.picture(cb, (out, to), (large, size), i, false)?;
                self.picture(cb, (out, to), (i.output_view, i.size), i, true)?;
                barrier(cb);
            }
            None => self.fixup(cb, out, i, 3)?,
        }
        if self.frames <= 3 || self.frames % 3600 == 0 {
            let up = if i.large.is_some() { format!(" to {}x{}", to.0, to.1) } else { String::new() };
            crate::info!("upscaler: {} frame {} at {w}x{h}{up}, jitter ({:.3}, {:.3}) px{}", m.name_for(key), self.frames, jitter.0, jitter.1, if reset { ", history reset" } else { "" });
        }
        Ok(())
    }

    /// Upscaling, at the TAA (`run_prepare`).
    fn prepare(&mut self, cb: vk::CommandBuffer, i: &Inputs, jitter: (f32, f32)) -> Result<(), String> {
        self.kernels()?;
        self.images(cb, i.size, i.size)?;
        self.depth_copy(cb, i)?;
        // The motion vectors' copy (their region).
        let h = HUD.lock();
        let mv = h.mv.as_ref().ok_or("no motion vectors' image")?.img;
        drop(h);
        if MV_FRESH.swap(false, Ordering::Relaxed) {
            layout_general(cb, &[mv.image]);
        }
        let (w, hh) = (i.size.0.min(i.mv.width).min(mv.width), i.size.1.min(i.mv.height).min(mv.height));
        let sub = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let region = vk::ImageCopy { src_subresource: sub, src_offset: vk::Offset3D::default(), dst_subresource: sub, dst_offset: vk::Offset3D::default(), extent: vk::Extent3D { width: w, height: hh, depth: 1 } };
        unsafe { ctx().device.cmd_copy_image(cb, i.mv.image, vk::ImageLayout::GENERAL, mv.image, vk::ImageLayout::GENERAL, &[region]) };
        barrier(cb);
        // The scene through, exposed, its flags kept.
        self.fixup(cb, i.color.view, i, 3)?;
        self.prepared = Some((jitter, i.size));
        Ok(())
    }

    /// Upscaling, at the HUD composite: the finished picture up to the
    /// output size.
    #[allow(clippy::too_many_arguments)]
    fn hud(&mut self, cb: vk::CommandBuffer, m: Method, frame: &Img, out: &Img, render: (u32, u32), output: (u32, u32), jitter: (f32, f32)) -> Result<(), String> {
        let mut reset = self.backend(m, Key { render, output, ldr: true })?;
        let (dt_ms, stale) = self.timing();
        reset |= stale | std::mem::take(&mut self.reset_next);
        let depth = self.images.as_ref().ok_or("no depth copy")?.depth.img;
        let mv = HUD.lock().mv.as_ref().ok_or("no motion vectors' copy")?.img;
        barrier(cb);
        let f = Frame { color: frame, mv: &mv, depth: &depth, output: out, size: render, out_size: output, jitter, mv_scale: Self::mv_scale(render), reset, dt_ms };
        let (_, _, b) = self.backend.as_mut().unwrap();
        b.evaluate(cb, &f)?;
        barrier(cb);
        self.hud_frames += 1;
        if self.hud_frames <= 3 || self.hud_frames % 3600 == 0 {
            crate::info!(
                "upscaler: {} frame {} from {}x{} to {}x{}, jitter ({:.3}, {:.3}) px{}",
                m.name_for(Key { render, output, ldr: true }),
                self.hud_frames,
                render.0,
                render.1,
                output.0,
                output.1,
                jitter.0,
                jitter.1,
                if reset { ", history reset" } else { "" }
            );
        }
        Ok(())
    }

    /// The title's output from `src` (the upscaler's, or the scene itself):
    /// times the exposure, the flags as alpha (`kernels::upscale_fixup_cs`).
    fn fixup(&mut self, cb: vk::CommandBuffer, src: vk::ImageView, i: &Inputs, flags: u32) -> Result<(), String> {
        let c = ctx();
        let k = &self.kernels()?.fixup;
        let (w, h) = i.size;
        unsafe {
            c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, k.pipeline);
            let a = [image_info(src)];
            let s = [image_info(i.stencil_view)];
            let e = [i.exposure];
            let o = [image_info(i.output_view)];
            let wr = [
                vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&a),
                vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&s),
                vk::WriteDescriptorSet::default().dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&e),
                vk::WriteDescriptorSet::default().dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&o),
            ];
            c.push_desc.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, k.layout, 0, &wr);
            // (Alpha's upper bits: the title's history counter, full.)
            let pc: Vec<u8> = [w, h, i.exposure_index, flags, 0xF0].iter().flat_map(|v| v.to_le_bytes()).collect();
            c.device.cmd_push_constants(cb, k.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            c.device.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
        }
        barrier(cb);
        Ok(())
    }

    /// A picture times the frame's exposure into another, larger or smaller (`native/programs/picture.comp`); `marked`: with the
    /// title's per-pixel flags in the alpha. The caller waits for what comes after.
    fn picture(&mut self, cb: vk::CommandBuffer, from: (vk::ImageView, (u32, u32)), to: (vk::ImageView, (u32, u32)), i: &Inputs, marked: bool) -> Result<(), String> {
        let c = ctx();
        let k = &self.kernels()?.picture;
        let (w, h) = to.1;
        unsafe {
            c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, k.pipeline);
            let (a, s, e, o) = ([image_info(from.0)], [image_info(i.stencil_view)], [i.exposure], [image_info(to.0)]);
            let wr = [
                vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&a),
                vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&s),
                vk::WriteDescriptorSet::default().dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&e),
                vk::WriteDescriptorSet::default().dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&o),
            ];
            c.push_desc.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, k.layout, 0, &wr);
            // (Alpha's upper bits: the title's history counter, full.)
            let pc: Vec<u8> = [w, h, from.1.0, from.1.1, i.exposure_index, marked as u32, 0xF0].iter().flat_map(|v| v.to_le_bytes()).collect();
            c.device.cmd_push_constants(cb, k.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            c.device.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
        }
        Ok(())
    }

    /// The scene into the title's output without anti-aliasing (a failed
    /// upscaler's frame).
    fn plain(&mut self, cb: vk::CommandBuffer, i: &Inputs) -> Result<(), String> {
        barrier(cb);
        if let Some(large) = i.large {
            self.picture(cb, (i.color.view, i.size), large, i, false)?;
        }
        self.fixup(cb, i.color.view, i, 3)
    }
}
