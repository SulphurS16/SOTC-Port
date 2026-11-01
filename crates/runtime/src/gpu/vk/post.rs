//! The presenter's pass over the finished frame (`present`): sharpening
//! (settings.txt `sharpening`, the PC menu's slider) and an overlay -- a
//! pop-up the port draws -- blended at its rectangle, by the kernel
//! `gcn::translate::kernels::present_post_cs` writing an image of its own
//! that the presenter then blits. Off (sharpening 0, no overlay showing): the
//! frame goes to the window as before.

use super::ctx;
use ash::vk;
use parking_lot::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

struct Pipeline {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

static PIPELINE: OnceLock<Option<Pipeline>> = OnceLock::new();
/// Sharpness 0-1 (f32 bits; 0 = off).
static SHARP: AtomicU32 = AtomicU32::new(0);

/// The output image of one presenter slot, and the frame's view.
pub struct Slot {
    image: vk::Image,
    memory: vk::DeviceMemory,
    out_view: vk::ImageView,
    src_view: vk::ImageView,
    size: (u32, u32),
}

/// A pop-up: its pixels (RGBA8), size, place (top-left, frame pixels), until
/// when it shows and how long it fades.
pub struct Overlay {
    pub rgba: Vec<u8>,
    pub w: u32,
    pub h: u32,
    pub x: i32,
    pub y: i32,
    pub until: Instant,
    pub fade: Duration,
}

struct OverlayImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    staging: Option<(vk::Buffer, vk::DeviceMemory)>,
    uploaded: bool,
    size: (u32, u32),
}

struct State {
    shown: Option<Overlay>,
    image: Option<OverlayImage>,
    /// A 1x1 transparent image bound when nothing shows.
    blank: Option<OverlayImage>,
    /// Images no longer shown: destroyed after `RETIRE` presents.
    retired: Vec<(u64, OverlayImage)>,
    frames: u64,
}

static STATE: Mutex<State> = Mutex::new(State { shown: None, image: None, blank: None, retired: Vec::new(), frames: 0 });
const RETIRE: u64 = 8;

pub fn set_sharpening(percent: u32) {
    SHARP.store((percent.min(100) as f32 / 100.0).to_bits(), Ordering::Relaxed);
}

/// Shows a pop-up from now on (replacing one showing).
pub fn show(o: Overlay) {
    let mut s = STATE.lock();
    s.shown = Some(o);
    let frames = s.frames;
    if let Some(img) = s.image.take() {
        s.retired.push((frames, img));
    }
}

/// Whether the pass runs for this frame (a capture asked for runs it too).
pub fn active() -> bool {
    f32::from_bits(SHARP.load(Ordering::Relaxed)) > 0.0
        || STATE.lock().shown.as_ref().is_some_and(|o| Instant::now() < o.until)
        || CAPTURE.lock().is_some()
        || !CAPTURES.lock().is_empty()
}

fn pipeline() -> Option<&'static Pipeline> {
    PIPELINE
        .get_or_init(|| match unsafe { make_pipeline() } {
            Ok(p) => Some(p),
            Err(e) => {
                crate::warn!("present: no post pass ({e}): no sharpening or pop-ups");
                None
            }
        })
        .as_ref()
}

unsafe fn make_pipeline() -> Result<Pipeline, String> {
    let c = ctx();
    unsafe {
        let words = gcn::translate::kernels::present_post_cs();
        let module = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).map_err(|e| e.to_string())?;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let set_layout = c
            .device
            .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&bindings), None)
            .map_err(|e| e.to_string())?;
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(32)];
        let sls = [set_layout];
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&ranges), None).map_err(|e| e.to_string())?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        let pipeline = c.device.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
        c.device.destroy_shader_module(module, None);
        Ok(Pipeline { set_layout, layout, pipeline })
    }
}

fn view(c: &super::Ctx, image: vk::Image, format: vk::Format) -> Result<vk::ImageView, String> {
    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
    unsafe { c.device.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(range), None) }.map_err(|e| e.to_string())
}

fn image(c: &super::Ctx, w: u32, h: u32, usage: vk::ImageUsageFlags) -> Result<(vk::Image, vk::DeviceMemory), String> {
    let ici = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D { width: w, height: h, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage);
    unsafe {
        let img = c.device.create_image(&ici, None).map_err(|e| e.to_string())?;
        let mem = c.alloc(c.device.get_image_memory_requirements(img), vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        c.device.bind_image_memory(img, mem, 0).map_err(|e| e.to_string())?;
        Ok((img, mem))
    }
}

/// The slot's output image for a frame `src` of (w, h, format), made (again)
/// as needed.
pub fn ensure_slot(slot: &mut Option<Slot>, src: vk::Image, format: vk::Format, w: u32, h: u32) -> Result<(), String> {
    let c = ctx();
    if slot.as_ref().is_some_and(|s| s.size == (w, h)) {
        // (The frame image is made again with a new size or format only:
        // its view below is then made again too.)
        return Ok(());
    }
    if let Some(s) = slot.take() {
        destroy_slot(s);
    }
    let (image, memory) = image(c, w, h, vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC)?;
    let out_view = view(c, image, vk::Format::R8G8B8A8_UNORM)?;
    let src_view = view(c, src, format)?;
    *slot = Some(Slot { image, memory, out_view, src_view, size: (w, h) });
    Ok(())
}

pub fn destroy_slot(s: Slot) {
    let c = ctx();
    unsafe {
        c.device.destroy_image_view(s.out_view, None);
        c.device.destroy_image_view(s.src_view, None);
        c.device.destroy_image(s.image, None);
    }
    c.free(s.memory);
}

fn overlay_image(c: &super::Ctx, w: u32, h: u32, rgba: &[u8]) -> Result<OverlayImage, String> {
    let (image, memory) = image(c, w, h, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)?;
    let view = view(c, image, vk::Format::R8G8B8A8_UNORM)?;
    let (b, m, p) = c.host_buffer(rgba.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
    unsafe { std::ptr::copy_nonoverlapping(rgba.as_ptr(), p, rgba.len()) };
    Ok(OverlayImage { image, memory, view, staging: Some((b, m)), uploaded: false, size: (w, h) })
}

fn destroy_overlay(o: OverlayImage) {
    let c = ctx();
    unsafe {
        c.device.destroy_image_view(o.view, None);
        c.device.destroy_image(o.image, None);
        if let Some((b, m)) = o.staging {
            c.device.destroy_buffer(b, None);
            c.free(m);
        }
    }
    c.free(o.memory);
}

/// Records the pass into `cmd` (the frame image in SHADER_READ_ONLY_OPTIMAL):
/// the output image ends in TRANSFER_SRC_OPTIMAL, to blit from. False: not
/// recorded (blit the frame as is).
pub fn record(cmd: vk::CommandBuffer, slot: &Slot, w: u32, h: u32) -> bool {
    let Some(p) = pipeline() else { return false };
    let c = ctx();
    let sharp = f32::from_bits(SHARP.load(Ordering::Relaxed));
    let mut st = STATE.lock();
    st.frames += 1;
    let frames = st.frames;
    let (old, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut st.retired).into_iter().partition(|(at, _)| frames >= at + RETIRE);
    st.retired = keep;
    for (_, o) in old {
        destroy_overlay(o);
    }
    let now = Instant::now();
    let showing = st.shown.as_ref().is_some_and(|o| now < o.until);
    if !showing && st.shown.is_some() {
        st.shown = None;
        if let Some(img) = st.image.take() {
            st.retired.push((frames, img));
        }
    }
    if st.blank.is_none() {
        match overlay_image(c, 1, 1, &[0, 0, 0, 0]) {
            Ok(b) => st.blank = Some(b),
            Err(e) => {
                crate::warn!("present: post pass: {e}");
                return false;
            }
        }
    }
    if showing && st.image.is_none() {
        let o = st.shown.as_ref().unwrap();
        match overlay_image(c, o.w, o.h, &o.rgba) {
            Ok(img) => st.image = Some(img),
            Err(e) => crate::warn!("present: pop-up image: {e}"),
        }
    }
    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
    let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
    let to = |img: vk::Image, old: vk::ImageLayout, new: vk::ImageLayout| {
        let b = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img)
            .subresource_range(range);
        unsafe { c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]) };
    };
    // (Overlay images not yet uploaded: their pixels copied in now.)
    let state = &mut *st;
    for o in [state.blank.as_mut(), state.image.as_mut()].into_iter().flatten() {
        if !o.uploaded {
            to(o.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            let (b, _) = o.staging.unwrap();
            let region = vk::BufferImageCopy { buffer_offset: 0, buffer_row_length: 0, buffer_image_height: 0, image_subresource: layers, image_offset: vk::Offset3D::default(), image_extent: vk::Extent3D { width: o.size.0, height: o.size.1, depth: 1 } };
            unsafe { c.device.cmd_copy_buffer_to_image(cmd, b, o.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]) };
            to(o.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            o.uploaded = true;
        }
    }
    let (ovl_view, (ox, oy, ow, oh), opacity) = match (st.shown.as_ref().filter(|_| showing), st.image.as_ref()) {
        (Some(o), Some(img)) => {
            // (Fading out over its last `fade`.)
            let left = o.until.saturating_duration_since(now).as_secs_f32();
            let a = if o.fade.is_zero() { 1.0 } else { (left / o.fade.as_secs_f32()).min(1.0) };
            (img.view, (o.x, o.y, o.w, o.h), a)
        }
        _ => (st.blank.as_ref().unwrap().view, (0, 0, 0, 0), 0.0),
    };
    drop(st);
    to(slot.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
    let src_info = [vk::DescriptorImageInfo::default().image_view(slot.src_view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let out_info = [vk::DescriptorImageInfo::default().image_view(slot.out_view).image_layout(vk::ImageLayout::GENERAL)];
    let ovl_info = [vk::DescriptorImageInfo::default().image_view(ovl_view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let writes = [
        vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&src_info),
        vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&out_info),
        vk::WriteDescriptorSet::default().dst_binding(2).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&ovl_info),
    ];
    let mut pcs = [0u8; 32];
    for (i, v) in [w, h, sharp.to_bits(), ox as u32, oy as u32, ow, oh, opacity.to_bits()].iter().enumerate() {
        pcs[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    unsafe {
        c.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p.pipeline);
        c.push_desc.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::COMPUTE, p.layout, 0, &writes);
        c.device.cmd_push_constants(cmd, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &pcs);
        c.device.cmd_dispatch(cmd, w.div_ceil(8), h.div_ceil(8), 1);
    }
    to(slot.image, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
    capture(cmd, slot, w, h);
    let _ = p.set_layout;
    true
}

/// Control `postshot <name>`: the next post pass's output to
/// `<run>/shot_<name>.png` (the `shot` command takes the game's own image,
/// before this pass).
static CAPTURE: Mutex<Option<String>> = Mutex::new(None);
/// A copy in flight: its frame, buffer, memory, mapping, size and file.
struct Pending(u64, vk::Buffer, vk::DeviceMemory, *mut u8, u32, u32, std::path::PathBuf);
unsafe impl Send for Pending {}
static CAPTURES: Mutex<Vec<Pending>> = Mutex::new(Vec::new());

pub fn request_capture(name: &str) {
    *CAPTURE.lock() = Some(name.to_string());
}

fn capture(cmd: vk::CommandBuffer, slot: &Slot, w: u32, h: u32) {
    let c = ctx();
    let frames = STATE.lock().frames;
    // (Copies made `RETIRE` frames ago are done: their slots came round.)
    let mut done = Vec::new();
    CAPTURES.lock().retain(|e| {
        if frames >= e.0 + RETIRE {
            done.push((e.1, e.2, e.3, e.4, e.5, e.6.clone()));
            false
        } else {
            true
        }
    });
    for (b, m, p, cw, ch, path) in done {
        let px = unsafe { std::slice::from_raw_parts(p, (cw * ch * 4) as usize) };
        match std::fs::write(&path, crate::gpu::texdump::png(cw, ch, px)) {
            Ok(()) => crate::info!("post pass output written: {}", path.display()),
            Err(e) => crate::warn!("post pass output {}: {e}", path.display()),
        }
        unsafe { c.device.destroy_buffer(b, None) };
        c.free(m);
    }
    let Some(name) = CAPTURE.lock().take() else { return };
    let Some(dir) = crate::run_dir() else { return };
    let Ok((b, m, p)) = c.host_buffer((w * h * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST) else { return };
    let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
    let region = vk::BufferImageCopy { buffer_offset: 0, buffer_row_length: 0, buffer_image_height: 0, image_subresource: layers, image_offset: vk::Offset3D::default(), image_extent: vk::Extent3D { width: w, height: h, depth: 1 } };
    unsafe { c.device.cmd_copy_image_to_buffer(cmd, slot.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, b, &[region]) };
    CAPTURES.lock().push(Pending(frames, b, m, p, w, h, dir.join(format!("shot_{name}.png"))));
}

/// The output image (to blit from after `record`).
pub fn output(slot: &Slot) -> vk::Image {
    slot.image
}
