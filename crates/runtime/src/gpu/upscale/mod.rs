//! The title's temporal anti-aliasing replaced by a vendor upscaler at the
//! render size (settings.txt `anti_aliasing`: `dlaa`, `fsr`, `xess` -- DLSS's
//! DLAA, FSR Native AA, XeSS Native AA; image options, not a frame-rate gain).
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
use super::vk::ctx;

pub mod dlss;
pub mod fsr;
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

    pub fn name(self) -> &'static str {
        match self {
            Method::Game => "the game's TAA",
            Method::Dlss => "DLAA",
            Method::Fsr => "FSR Native AA",
            Method::Xess => "XeSS Native AA",
        }
    }
}

static METHOD: AtomicU8 = AtomicU8::new(0);
/// Methods that failed this session (bit per method): the title's TAA again.
static FAILED: AtomicU8 = AtomicU8::new(0);

pub fn set_method(m: Method) {
    if METHOD.swap(m as u8, Ordering::Relaxed) != m as u8 {
        crate::info!("upscaler: {}", m.name());
    }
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

/// At load (title_patches::apply).
pub fn install(p: &mut crate::patch::Patcher) {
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
    let j = FRAME_JITTER.load(Ordering::Relaxed);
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
}

/// What a vendor upscaler gets each frame.
pub struct Frame<'a> {
    pub color: &'a Img,
    pub mv: &'a Img,
    /// The depth as R32F (the port's copy).
    pub depth: &'a Img,
    /// The port's RGBA16F image it writes.
    pub output: &'a Img,
    pub size: (u32, u32),
    pub jitter: (f32, f32),
    pub mv_scale: (f32, f32),
    pub reset: bool,
    pub dt_ms: f32,
}

trait Backend: Send {
    fn evaluate(&mut self, cb: vk::CommandBuffer, f: &Frame) -> Result<(), String>;
}

fn make(m: Method, w: u32, h: u32) -> Result<Box<dyn Backend>, String> {
    match m {
        Method::Fsr => Ok(Box::new(fsr::Fsr::new(w, h)?)),
        Method::Dlss => Ok(Box::new(dlss::Dlss::new(w, h)?)),
        Method::Xess => Ok(Box::new(xess::Xess::new(w, h)?)),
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
}

struct Images {
    size: (u32, u32),
    depth: Own,
    output: Own,
    /// Not yet in GENERAL layout.
    fresh: bool,
}

#[derive(Default)]
struct State {
    kernels: Option<Kernels>,
    images: Option<Images>,
    backend: Option<(Method, (u32, u32), Box<dyn Backend>)>,
    /// GPU frame of the last replaced TAA, and when.
    last: Option<(u64, std::time::Instant)>,
    frames: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Records the replacement of the title's TAA into `cmd` in stream order.
/// False: not now (the dispatch runs as the title's).
pub fn record(cmd: vk::CommandBuffer, i: Inputs) -> bool {
    if !wanted() {
        return false;
    }
    let m = method();
    let jitter = jitter_px(i.size);
    unsafe { REC.cmd_external(cmd, move |cb| run(cb, m, &i, jitter)) };
    true
}

fn run(cb: vk::CommandBuffer, m: Method, i: &Inputs, jitter: (f32, f32)) {
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(State::default);
    if let Err(e) = st.run(cb, m, i, jitter) {
        crate::warn!("upscaler: {} failed ({e}): the game's anti-aliasing for this session", m.name());
        FAILED.fetch_or(1 << m as u8, Ordering::Relaxed);
        st.backend = None;
        // (This frame: the scene as it is, exposed, so the frame is whole.)
        if let Err(e) = st.plain(cb, i) {
            crate::warn!("upscaler: the plain copy failed too ({e})");
        }
    }
}

fn barrier(cb: vk::CommandBuffer) {
    let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    unsafe { ctx().device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[mb], &[], &[]) };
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
            self.kernels = Some(Kernels { depth, fixup });
        }
        Ok(self.kernels.as_ref().unwrap())
    }

    fn images(&mut self, cb: vk::CommandBuffer, size: (u32, u32)) -> Result<(), String> {
        if self.images.as_ref().is_some_and(|i| i.size == size) {
            return Ok(());
        }
        if let Some(old) = self.images.take() {
            // (A new size: the old ones may still be in flight.)
            unsafe {
                let _ = ctx().device.device_wait_idle();
            }
            old.depth.destroy();
            old.output.destroy();
        }
        let depth = Own::new(size.0, size.1, vk::Format::R32_SFLOAT)?;
        let output = match Own::new(size.0, size.1, vk::Format::R16G16B16A16_SFLOAT) {
            Ok(o) => o,
            Err(e) => {
                depth.destroy();
                return Err(e);
            }
        };
        self.images = Some(Images { size, depth, output, fresh: true });
        self.layouts(cb);
        Ok(())
    }

    /// The new images into GENERAL layout.
    fn layouts(&mut self, cb: vk::CommandBuffer) {
        let Some(im) = self.images.as_mut().filter(|i| i.fresh) else { return };
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let b: Vec<vk::ImageMemoryBarrier> = [im.depth.img.image, im.output.img.image]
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
                    .subresource_range(range)
            })
            .collect();
        unsafe { ctx().device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &b) };
        im.fresh = false;
    }

    fn run(&mut self, cb: vk::CommandBuffer, m: Method, i: &Inputs, jitter: (f32, f32)) -> Result<(), String> {
        let (w, h) = i.size;
        self.kernels()?;
        self.images(cb, i.size)?;
        let mut reset = false;
        if !self.backend.as_ref().is_some_and(|b| b.0 == m && b.1 == i.size) {
            if self.backend.take().is_some() {
                unsafe {
                    let _ = ctx().device.device_wait_idle();
                }
            }
            let t0 = std::time::Instant::now();
            let b = make(m, w, h)?;
            crate::info!("upscaler: {} at {w}x{h} ({:.0} ms to set up)", m.name(), t0.elapsed().as_secs_f64() * 1e3);
            self.backend = Some((m, i.size, b));
            reset = true;
            self.frames = 0;
        }
        // (After a pause of the TAA -- menus, loads -- the history is stale.)
        let frame = super::FRAMES.load(Ordering::Relaxed);
        let now = std::time::Instant::now();
        let dt_ms = match self.last {
            Some((f, t)) => {
                reset |= frame > f + 4;
                (now - t).as_secs_f32() * 1e3
            }
            None => 16.7,
        };
        self.last = Some((frame, now));
        self.frames += 1;
        let c = ctx();
        let k = self.kernels.as_ref().unwrap();
        let im = self.images.as_ref().unwrap();
        barrier(cb);
        unsafe {
            // The depth as R32F.
            c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, k.depth.pipeline);
            let src = [image_info(i.depth_view)];
            let dst = [image_info(im.depth.img.view)];
            let w0 = [
                vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&src),
                vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&dst),
            ];
            c.push_desc.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, k.depth.layout, 0, &w0);
            let pc: Vec<u8> = [w, h].iter().flat_map(|v| v.to_le_bytes()).collect();
            c.device.cmd_push_constants(cb, k.depth.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            c.device.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
        }
        barrier(cb);
        let mt = crate::tune::get(crate::tune::UPSCALE_MV);
        let mv_scale = (if mt & 1 != 0 { w as f32 } else { -(w as f32) }, if mt & 2 != 0 { h as f32 } else { -(h as f32) });
        let f = Frame { color: &i.color, mv: &i.mv, depth: &im.depth.img, output: &im.output.img, size: i.size, jitter, mv_scale, reset, dt_ms: dt_ms.clamp(1.0, 100.0) };
        let out = im.output.img.view;
        let (_, _, b) = self.backend.as_mut().unwrap();
        b.evaluate(cb, &f)?;
        barrier(cb);
        self.fixup(cb, out, i, 3)?;
        if self.frames <= 3 || self.frames % 3600 == 0 {
            crate::info!("upscaler: {} frame {} at {w}x{h}, jitter ({:.3}, {:.3}) px{}", m.name(), self.frames, jitter.0, jitter.1, if reset { ", history reset" } else { "" });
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

    /// The scene into the title's output without anti-aliasing (a failed
    /// upscaler's frame).
    fn plain(&mut self, cb: vk::CommandBuffer, i: &Inputs) -> Result<(), String> {
        barrier(cb);
        self.fixup(cb, i.color.view, i, 3)
    }
}
