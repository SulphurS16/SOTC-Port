//! Swapchain presentation: copies a rendered image (or uploaded pixels) on
//! the game's queue and scales it into a swapchain image on the present
//! queue (`Ctx::present_queue`), so the game's GPU work never waits for the
//! window to hand out an image (a minimized or hidden window, a throttled
//! compositor). A frame whose slot is still being presented is not shown.

use super::{ctx, window};
use ash::vk;
use parking_lot::Mutex;

const FRAMES: usize = 3;

/// How long a present may wait for a swapchain image before the frame is
/// left out (ns).
const ACQUIRE_TIMEOUT_NS: u64 = 2_000_000;

/// One present: the frame copied into `image` on the game's queue, then
/// scaled into a swapchain image on the present queue.
struct Slot {
    copy: vk::CommandBuffer,
    blit: vk::CommandBuffer,
    /// Copy done (game queue) -> blit (present queue); unused with one queue.
    copied: vk::Semaphore,
    acquire: vk::Semaphore,
    /// The slot's last blit done (created signalled).
    fence: vk::Fence,
    /// The copy of the frame: image, memory, size, format.
    image: Option<(vk::Image, vk::DeviceMemory, u32, u32, vk::Format)>,
    /// Staging buffer of `Source::Pixels`.
    staging: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, u64)>,
    /// The post pass's output (`post`: sharpening, pop-ups).
    post: Option<super::post::Slot>,
}

struct Presenter {
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::Format,
    extent: vk::Extent2D,
    pool: vk::CommandPool,
    slots: Vec<Slot>,
    done: Vec<vk::Semaphore>,
    frame: usize,
    /// Frames not shown because the window was not taking images.
    skipped: u64,
    /// Swapchains replaced (with their present semaphores) and the frame
    /// count then: destroyed once every slot's blit since has finished
    /// (`release_retired`). Waiting for the device instead
    /// (vkDeviceWaitIdle) on the presenting thread, while the renderer
    /// threads keep submitting to the game's queue, hung windowed boots now
    /// and then: no GPU work completed again (the threads' stacks showed this
    /// one in vkDeviceWaitIdle, the rest waiting for fences).
    retired: Vec<(usize, vk::SwapchainKHR, Vec<vk::Semaphore>)>,
    /// The last present id given (`latency`: ids must grow).
    last_present_id: u64,
}

unsafe impl Send for Presenter {}

static PRESENTER: Mutex<Option<Presenter>> = Mutex::new(None);

pub enum Source {
    /// An image the GPU wrote; `layout` is its current layout (kept).
    Image { image: vk::Image, layout: vk::ImageLayout, width: u32, height: u32, format: vk::Format },
    /// Linear BGRA8 pixels.
    Pixels { data: Vec<u8>, width: u32, height: u32 },
}

unsafe fn create_swapchain(p: &mut Presenter) -> Result<(), String> {
    let c = ctx();
    unsafe {
        let caps = c.surface_i.get_physical_device_surface_capabilities(c.pdev, p.surface).map_err(|e| format!("surface caps: {e}"))?;
        let formats = c.surface_i.get_physical_device_surface_formats(c.pdev, p.surface).map_err(|e| format!("surface formats: {e}"))?;
        // UNORM: display images hold sRGB-encoded values in UNORM storage
        // (8-bit sRGB targets are stored as UNORM, A2R10G10B10 sRGB has no
        // sRGB format), which a blit must pass through unchanged; an sRGB
        // swapchain would encode them a second time.
        // HDR10 (settings.txt `hdr`, Windows' HDR on for the display; the
        // surface may offer ST 2084 without it): the post pass converts.
        let hdr10 = super::hdr_wanted()
            .then(|| {
                formats
                    .iter()
                    .find(|f| f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT && matches!(f.format, vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32))
                    .copied()
            })
            .flatten();
        let test = std::env::var("SOTC_HDR_TEST").is_ok_and(|v| v == "1");
        let fmt = match hdr10 {
            Some(f) => f,
            None => formats
                .iter()
                .find(|f| f.format == vk::Format::B8G8R8A8_UNORM && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
                .or_else(|| formats.iter().find(|f| f.format == vk::Format::R8G8B8A8_UNORM && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR))
                .or_else(|| formats.iter().find(|f| f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR))
                .or_else(|| formats.first())
                .copied()
                .ok_or("no surface format")?,
        };
        if super::hdr_wanted() && hdr10.is_none() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::info!("present: HDR wanted, but the display offers no HDR10 format (Windows' HDR off for it?): SDR"));
        }
        super::post::set_hdr((hdr10.is_some() || test).then(super::hdr_white));
        let mut extent = caps.current_extent;
        if extent.width == u32::MAX {
            extent = vk::Extent2D { width: window::CLIENT_W.load(std::sync::atomic::Ordering::Relaxed), height: window::CLIENT_H.load(std::sync::atomic::Ordering::Relaxed) };
        }
        if extent.width == 0 || extent.height == 0 {
            return Err("window minimized".into());
        }
        let count = (caps.min_image_count + 1).min(if caps.max_image_count == 0 { u32::MAX } else { caps.max_image_count });
        let old = p.swapchain;
        let sci = vk::SwapchainCreateInfoKHR::default()
            .surface(p.surface)
            .min_image_count(count)
            .image_format(fmt.format)
            .image_color_space(fmt.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode(p.surface))
            .clipped(true)
            .old_swapchain(old);
        // (Reflex: its sleep and markers name this swapchain, `latency`.)
        let mut lci = vk::SwapchainLatencyCreateInfoNV::default().latency_mode_enable(true);
        let sci = if super::latency::reflex() { sci.push_next(&mut lci) } else { sci };
        // (Windowed and borderless: the driver is not to take the screen
        // exclusively and switch its mode; exclusive fullscreen: its choice.)
        let exclusive = window::display_mode() == sotc_config::settings::DisplayMode::Fullscreen;
        let mut fsi = vk::SurfaceFullScreenExclusiveInfoEXT::default().full_screen_exclusive(if exclusive { vk::FullScreenExclusiveEXT::DEFAULT } else { vk::FullScreenExclusiveEXT::DISALLOWED });
        let sci = if c.fse { sci.push_next(&mut fsi) } else { sci };
        let mut current = super::latency::SWAPCHAIN.write();
        let sc = c.swapchain_d.create_swapchain(&sci, None).map_err(|e| format!("create swapchain: {e}"))?;
        super::latency::swapchain_created(sc, &mut current);
        drop(current);
        if old != vk::SwapchainKHR::null() {
            let done = std::mem::take(&mut p.done);
            p.retired.push((p.frame, old, done));
        }
        p.swapchain = sc;
        p.images = c.swapchain_d.get_swapchain_images(sc).map_err(|e| format!("swapchain images: {e}"))?;
        p.format = fmt.format;
        p.extent = extent;
        for _ in 0..p.images.len() {
            p.done.push(c.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(|e| e.to_string())?);
        }
        crate::info!("swapchain {}x{} {:?} {:?} ({} images, {:?}{})", extent.width, extent.height, fmt.format, fmt.color_space, p.images.len(), sci.present_mode, if c.fse && !exclusive { ", exclusive full screen disallowed" } else { "" });
    }
    Ok(())
}

/// The swapchain's present mode: FIFO (vsync), or `SOTC_PRESENT=mailbox`
/// (vsync without back-pressure: the newest frame is shown, for uncapped
/// rates above the display's) or `SOTC_PRESENT=immediate` (no vsync, tears)
/// when the surface supports them; else settings.txt `vsync`.
fn present_mode(surface: vk::SurfaceKHR) -> vk::PresentModeKHR {
    use crate::config::VSync;
    let want = match std::env::var("SOTC_PRESENT").as_deref() {
        Ok("mailbox") => vk::PresentModeKHR::MAILBOX,
        Ok("immediate") => vk::PresentModeKHR::IMMEDIATE,
        Ok("fifo") => vk::PresentModeKHR::FIFO,
        _ => match crate::config::vsync() {
            VSync::On => vk::PresentModeKHR::FIFO,
            VSync::Off => vk::PresentModeKHR::IMMEDIATE,
            VSync::Fast => vk::PresentModeKHR::MAILBOX,
        },
    };
    if want == vk::PresentModeKHR::FIFO {
        return want;
    }
    let c = ctx();
    let modes = unsafe { c.surface_i.get_physical_device_surface_present_modes(c.pdev, surface) }.unwrap_or_default();
    if modes.contains(&want) {
        want
    } else {
        crate::warn!("present mode {want:?} unsupported (supported: {modes:?}): FIFO");
        vk::PresentModeKHR::FIFO
    }
}

pub fn init(title: &str) -> Result<(), String> {
    super::init()?;
    let w = window::create(title)?;
    let c = ctx();
    unsafe {
        let sci = vk::Win32SurfaceCreateInfoKHR::default().hinstance(w.hinstance).hwnd(w.hwnd);
        let surface = c.win32_i.create_win32_surface(&sci, None).map_err(|e| format!("create surface: {e}"))?;
        let supported = c.surface_i.get_physical_device_surface_support(c.pdev, c.queue_family, surface).unwrap_or(false);
        if !supported {
            return Err("queue family cannot present".into());
        }
        let pool = c
            .device
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
            .map_err(|e| e.to_string())?;
        let cmds = c
            .device
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(2 * FRAMES as u32))
            .map_err(|e| e.to_string())?;
        let sem = || c.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(|e| e.to_string());
        let mut slots = Vec::new();
        for k in 0..FRAMES {
            slots.push(Slot {
                copy: cmds[2 * k],
                blit: cmds[2 * k + 1],
                copied: sem()?,
                acquire: sem()?,
                fence: c.device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).map_err(|e| e.to_string())?,
                image: None,
                staging: None,
                post: None,
            });
        }
        let mut p = Presenter {
            surface,
            swapchain: vk::SwapchainKHR::null(),
            images: Vec::new(),
            format: vk::Format::UNDEFINED,
            extent: vk::Extent2D::default(),
            pool,
            slots,
            done: Vec::new(),
            frame: 0,
            skipped: 0,
            retired: Vec::new(),
            last_present_id: 0,
        };
        create_swapchain(&mut p)?;
        *PRESENTER.lock() = Some(p);
    }
    Ok(())
}

fn barrier(c: &super::Ctx, cmd: vk::CommandBuffer, img: vk::Image, old: vk::ImageLayout, new: vk::ImageLayout) {
    let b = vk::ImageMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(img)
        .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 });
    unsafe {
        c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
    }
}

/// Where the last presented frame went in the swapchain image: (x0, y0, x1,
/// y1) of an image of (w, h) -- the PC menu's pointer maps the cursor with it.
pub static LAST_DST: parking_lot::Mutex<((i32, i32, i32, i32), (u32, u32))> = parking_lot::Mutex::new(((0, 0, 0, 0), (0, 0)));

/// Where a `sw` x `sh` frame goes in a `dw` x `dh` image: all of it
/// (`scaling = stretch`), or the largest centred area of the frame's shape
/// (`fit`; the rest black).
pub fn dst_rect(sw: u32, sh: u32, dw: u32, dh: u32) -> (i32, i32, i32, i32) {
    let r = if crate::config::scaling() == crate::config::Scaling::Stretch || sw == 0 || sh == 0 {
        (0, 0, dw as i32, dh as i32)
    } else {
        fit_rect(sw, sh, dw, dh)
    };
    *LAST_DST.lock() = (r, (dw, dh));
    r
}

/// A frame up to 1% smaller than the target in each direction is shown
/// pixel for pixel, centred (e.g. 1360x764 rendered for a 1366x768
/// screen); otherwise it is scaled to fit.
fn fit_rect(sw: u32, sh: u32, dw: u32, dh: u32) -> (i32, i32, i32, i32) {
    if sw <= dw && sh <= dh && (dw - sw) * 100 <= dw && (dh - sh) * 100 <= dh {
        let (x, y) = ((dw - sw) / 2, (dh - sh) / 2);
        return (x as i32, y as i32, (x + sw) as i32, (y + sh) as i32);
    }
    let (sw, sh, dw, dh) = (sw as u64, sh as u64, dw as u64, dh as u64);
    // Width-limited if the target is relatively narrower than the frame.
    let (w, h) = if dw * sh <= dh * sw { (dw, (dw * sh + sw / 2) / sw) } else { ((dh * sw + sh / 2) / sh, dh) };
    let (x, y) = ((dw - w) / 2, (dh - h) / 2);
    (x as i32, y as i32, (x + w) as i32, (y + h) as i32)
}

#[cfg(test)]
mod tests {
    #[test]
    fn fit() {
        assert_eq!(super::fit_rect(1920, 1080, 1920, 1080), (0, 0, 1920, 1080));
        assert_eq!(super::fit_rect(1920, 1080, 2560, 1440), (0, 0, 2560, 1440));
        // 16:10: bars above and below; 21:9: at the sides.
        assert_eq!(super::fit_rect(1920, 1080, 1920, 1200), (0, 60, 1920, 1140));
        assert_eq!(super::fit_rect(1920, 1080, 3440, 1440), (440, 0, 3000, 1440));
        assert_eq!(super::fit_rect(1920, 1080, 1280, 1024), (0, 152, 1280, 872));
        // Nearly the target's size: pixel for pixel.
        assert_eq!(super::fit_rect(1360, 764, 1366, 768), (3, 2, 1363, 766));
        assert_eq!(super::fit_rect(1280, 720, 1366, 768), (0, 0, 1365, 768));
    }
}

/// Presents one frame. Returns false if it was not shown (a minimized
/// window, or the window still holding the images of earlier frames).
pub fn present(src: Source) -> bool {
    if crate::tune::get(crate::tune::PRESENT_OFF) != 0 {
        return false;
    }
    let shown = present_frame(src);
    note_flip(shown);
    shown
}

/// Flips and frames the window took since the last look, and the batch count
/// then (`note_flip`).
static FLIPS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
static STARVED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The window takes too few frames for the driver's latency statistics: larger
/// batches meanwhile (`tune batch_idle_starved`).
pub fn starved() -> bool {
    STARVED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Every 64 flips: the driver keeps a ring of 1,024 records of submissions,
/// consumed by presents, ~4 frames behind (256 batches a present). A window
/// that takes few frames -- over Remote Desktop ~11 a second, whatever the
/// frame rate -- lets the count run past it, and the next pause in presents
/// costs a pass over all of it on the submitting thread: a freeze of ~1 us a
/// batch, seconds after some minutes (STATUS gap 7). Fewer, larger batches
/// stay under it; they cost ~5% where frames are short, so only then. A window
/// that takes every frame is under the limit by itself.
fn note_flip(shown: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let flips = FLIPS[0].fetch_add(1, Relaxed) + 1;
    if shown {
        FLIPS[1].fetch_add(1, Relaxed);
    }
    if flips < 64 {
        return;
    }
    FLIPS[0].store(0, Relaxed);
    let taken = FLIPS[1].swap(0, Relaxed);
    let now = crate::gpu::render::batches_submitted();
    let per = (now - FLIPS[2].swap(now, Relaxed)) / taken.max(1);
    let was = STARVED.load(Relaxed);
    // (Larger batches bring the count a present down: left by the window's
    // share alone.)
    let is = if was { taken * 10 < flips * 8 } else { taken * 10 < flips * 6 && per > 200 };
    if is != was {
        STARVED.store(is, Relaxed);
        crate::info!("present: the window took {taken} of {flips} frames, {per} batches each: {}", if is { "larger batches" } else { "batches as usual" });
    }
}

fn present_frame(src: Source) -> bool {
    // (The frame's batches are submitted ahead of the copy: queue order.)
    crate::gpu::rec::drain();
    let c = ctx();
    let mut g = PRESENTER.lock();
    let Some(p) = g.as_mut() else {
        // (No window: the hidden swapchain's present, on its own thread.)
        drop(g);
        headless_present();
        return false;
    };
    unsafe {
        if window::RESIZED.swap(false, std::sync::atomic::Ordering::SeqCst) {
            if let Err(e) = create_swapchain(p) {
                // (Asked again: the next frame retries -- the request had
                // been dropped with the failure, the old swapchain used on.
                // A minimized window is the usual reason: logged at debug.)
                window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
                static FAILS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let n = FAILS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if e.contains("minimized") {
                    crate::debug!("swapchain recreate: {e}");
                } else if n < 8 || n.is_power_of_two() {
                    crate::warn!("swapchain recreate failed ({} so far): {e}", n + 1);
                }
                return false;
            }
        }
        release_retired(p);
        let k = p.frame % FRAMES;
        // The slot's previous frame not yet presented: the window is not
        // taking images (minimized, hidden, a throttled compositor). This
        // frame is left out; nothing waits for the window.
        if c.device.get_fence_status(p.slots[k].fence) != Ok(true) {
            p.skipped += 1;
            note_skipped(p.skipped);
            return false;
        }
        let (sw, sh, fmt) = match &src {
            Source::Image { width, height, format, .. } => (*width, *height, *format),
            Source::Pixels { width, height, .. } => (*width, *height, vk::Format::B8G8R8A8_UNORM),
        };
        if let Err(e) = prepare_slot(&mut p.slots[k], sw, sh, fmt, &src) {
            crate::error!("present: {e}");
            return false;
        }
        let (idx, _) = match c.swapchain_d.acquire_next_image(p.swapchain, ACQUIRE_TIMEOUT_NS, p.slots[k].acquire, vk::Fence::null()) {
            Ok(r) => r,
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => {
                p.skipped += 1;
                note_skipped(p.skipped);
                return false;
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
                return false;
            }
            Err(e) => {
                crate::error!("acquire: {e}");
                return false;
            }
        };
        p.frame += 1;
        let two = c.present_queue.is_some();
        let s = &p.slots[k];
        let (copy_img, ..) = s.image.unwrap();
        // The copy, on the game's queue after its work.
        let cmd = s.copy;
        c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).ok();
        c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).ok();
        barrier(c, cmd, copy_img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        match &src {
            Source::Image { image, layout, .. } => {
                // (Its layout kept: the game's writes before the copy, the
                // copy before its later writes.)
                barrier(c, cmd, *image, *layout, *layout);
                let region = vk::ImageCopy { src_subresource: layers, src_offset: vk::Offset3D::default(), dst_subresource: layers, dst_offset: vk::Offset3D::default(), extent: vk::Extent3D { width: sw, height: sh, depth: 1 } };
                c.device.cmd_copy_image(cmd, *image, *layout, copy_img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
                barrier(c, cmd, *image, *layout, *layout);
            }
            Source::Pixels { data, .. } => {
                let (sb, _, sp, _) = s.staging.unwrap();
                std::ptr::copy_nonoverlapping(data.as_ptr(), sp, (sw * sh * 4) as usize);
                let region = vk::BufferImageCopy { buffer_offset: 0, buffer_row_length: 0, buffer_image_height: 0, image_subresource: layers, image_offset: vk::Offset3D::default(), image_extent: vk::Extent3D { width: sw, height: sh, depth: 1 } };
                c.device.cmd_copy_buffer_to_image(cmd, sb, copy_img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
            }
        }
        // (Sharpening or a pop-up: the post pass, its output blitted.)
        let mut blit_src = copy_img;
        let post = super::post::active() && super::post::ensure_slot(&mut p.slots[k].post, copy_img, fmt, sw, sh).is_ok();
        if post {
            barrier(c, cmd, copy_img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            let ps = p.slots[k].post.as_ref().unwrap();
            if super::post::record(cmd, ps, sw, sh) {
                blit_src = super::post::output(ps);
            } else {
                barrier(c, cmd, copy_img, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            }
        } else {
            barrier(c, cmd, copy_img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        }
        let s = &p.slots[k];
        c.device.end_command_buffer(cmd).ok();
        let copied: &[vk::Semaphore] = if two { std::slice::from_ref(&s.copied) } else { &[] };
        if let Err(e) = c.submit(cmd, &[], copied, vk::Fence::null()) {
            crate::error!("{e}");
            return false;
        }
        // The blit into the swapchain image, on the present queue.
        let cmd = s.blit;
        c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).ok();
        c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).ok();
        let dst = p.images[idx as usize];
        barrier(c, cmd, dst, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let (dx0, dy0, dx1, dy1) = dst_rect(sw, sh, p.extent.width, p.extent.height);
        if (dx0, dy0, dx1, dy1) != (0, 0, p.extent.width as i32, p.extent.height as i32) {
            // Black bars around the frame.
            let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
            c.device.cmd_clear_color_image(cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] }, &[range]);
            let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
        }
        let blit = vk::ImageBlit {
            src_subresource: layers,
            src_offsets: [vk::Offset3D::default(), vk::Offset3D { x: sw as i32, y: sh as i32, z: 1 }],
            dst_subresource: layers,
            dst_offsets: [vk::Offset3D { x: dx0, y: dy0, z: 0 }, vk::Offset3D { x: dx1, y: dy1, z: 1 }],
        };
        let filter = match crate::config::filter() {
            crate::config::Filter::Smooth => vk::Filter::LINEAR,
            crate::config::Filter::Sharp => vk::Filter::NEAREST,
        };
        c.device.cmd_blit_image(cmd, blit_src, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[blit], filter);
        barrier(c, cmd, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR);
        c.device.end_command_buffer(cmd).ok();
        let done = p.done[idx as usize];
        let queue = c.present_queue.as_ref().unwrap_or(&c.queue);
        let mut waits = vec![(s.acquire, vk::PipelineStageFlags::TRANSFER)];
        if two {
            waits.push((s.copied, vk::PipelineStageFlags::TRANSFER));
        }
        c.device.reset_fences(&[s.fence]).ok();
        if let Err(e) = c.submit_to(queue, &[cmd], &waits, &[done], s.fence) {
            crate::error!("{e}");
            return false;
        }
        TIMES.lock().0[k] = Some(std::time::Instant::now());
        let scs = [p.swapchain];
        let idxs = [idx];
        let waits = [done];
        let pi = vk::PresentInfoKHR::default().wait_semaphores(&waits).swapchains(&scs).image_indices(&idxs);
        // (Low latency: the title's frame number as the present's id, ids
        // only ever growing.)
        let id = crate::latency::presenting();
        let ids = [id];
        let mut pid = vk::PresentIdKHR::default().present_ids(&ids);
        let with_id = super::latency::reflex() && crate::latency::mode() != sotc_config::settings::LowLatency::Off && id > p.last_present_id;
        let pi = if with_id {
            p.last_present_id = id;
            pi.push_next(&mut pid)
        } else {
            pi
        };
        super::latency::present_begin(p.swapchain, id);
        let q = queue.lock();
        TIMES.lock().1 = Some(std::time::Instant::now());
        match c.swapchain_d.queue_present(*q, &pi) {
            Ok(false) => {}
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst),
            Err(e) => crate::error!("present: {e}"),
        }
        TIMES.lock().2 = Some(std::time::Instant::now());
        drop(q);
        super::latency::present_end(p.swapchain, id);
    }
    true
}

/// Destroys the replaced swapchains whose images no blit uses any more:
/// every slot has been used since the replacement (`FRAMES` presents) and
/// its blit has finished (the present queue runs in order, so the earlier
/// blits and presents into the old swapchain are done too). Never waits.
unsafe fn release_retired(p: &mut Presenter) {
    if p.retired.is_empty() {
        return;
    }
    let c = ctx();
    let idle = p.slots.iter().all(|s| unsafe { c.device.get_fence_status(s.fence) } == Ok(true));
    let frame = p.frame;
    p.retired.retain(|(at, sc, sems)| {
        if !idle || frame < at + FRAMES {
            return true;
        }
        unsafe {
            // (Not while a low-latency call on the title's thread uses it.)
            let _w = super::latency::SWAPCHAIN.write();
            c.swapchain_d.destroy_swapchain(*sc, None);
            for &s in sems {
                c.device.destroy_semaphore(s, None);
            }
        }
        false
    });
}

/// The present path's last steps (`present_report`): each slot's last blit
/// submission, the last present call's start and its return.
type Times = ([Option<std::time::Instant>; FRAMES], Option<std::time::Instant>, Option<std::time::Instant>);
static TIMES: Mutex<Times> = Mutex::new(([None; FRAMES], None, None));

/// The present queue's state (the stall report: a hang outside the main
/// queue's batches, LOG 2026-11-09): each slot's blit fence and how long ago
/// its blit was submitted, the last present call.
pub fn present_report() -> String {
    let c = ctx();
    let now = std::time::Instant::now();
    let ago = |t: Option<std::time::Instant>| t.map_or("never".to_string(), |t| format!("{} ms ago", now.saturating_duration_since(t).as_millis()));
    let Some(t) = TIMES.try_lock().map(|t| *t) else { return "present: (locked)".into() };
    let slots = match PRESENTER.try_lock() {
        Some(g) => match g.as_ref() {
            Some(p) => p
                .slots
                .iter()
                .enumerate()
                .map(|(k, s)| {
                    let st = match unsafe { c.device.get_fence_status(s.fence) } {
                        Ok(true) => "done".to_string(),
                        Ok(false) => "not done".to_string(),
                        Err(e) => format!("{e:?}"),
                    };
                    format!("slot {k} blit {st}, submitted {}", ago(t.0[k]))
                })
                .collect::<Vec<_>>()
                .join(", "),
            None => "no presenter".into(),
        },
        None => "(presenter locked)".into(),
    };
    let call = match (t.1, t.2) {
        (Some(a), Some(b)) if b >= a => format!("the last present call began {} and took {} us", ago(Some(a)), b.duration_since(a).as_micros()),
        (Some(a), _) => format!("a present call in progress since {}", ago(Some(a))),
        _ => "no present call yet".into(),
    };
    format!("present: {slots}; {call}")
}

/// Logs the first frames left out and then every 300th.
/// Runs without a window (`--headless`: the session scripts' runs) present
/// too: one 64x64 image a flip to a swapchain on a window that is never
/// shown. A process that presents nothing is left at a low clock by the
/// driver's power management (the desktop's RTX 4090 at P3-P5, 1,155-1,545 of
/// its 2,760 MHz early in a headless survey, 2026-11-21), and `note_flip` saw
/// a window that takes no frames: the larger batches meant for Remote
/// Desktop. Each hidden present counts as a frame taken. `tune
/// headless_present 0` (`SOTC_HEADLESS_PRESENT=0`): none, as until then.
///
/// Adapted from another port (docs/PROVENANCE.md): it runs on a
/// thread of its own (`gpu-hidden`, woken by each flip; the flip never waits
/// for it) and on the present queue (`Ctx::present_queue`; on a device with
/// one queue nothing is presented: that port's presents on its main queue
/// once blocked in the driver holding the queue's lock and hung the game).
/// Its image is asked for with a fence and presented only once free (a later
/// flip if not yet), at most one in `HIDDEN_GAP`.
struct Hidden {
    swapchain: vk::SwapchainKHR,
    cmds: Vec<vk::CommandBuffer>,
    fences: Vec<vk::Fence>,
    /// Per slot: the fence an image asked for signals once it is free.
    acquired: Vec<vk::Fence>,
    done: Vec<vk::Semaphore>,
    images: Vec<vk::Image>,
    frame: usize,
    /// An image asked for and its slot, not free yet at the flip that asked.
    pending: Option<(u32, usize)>,
    last: Option<std::time::Instant>,
    presented: u64,
    skipped: u64,
    held: u64,
    waited: u64,
}

/// The least time between two hidden presents (some 83 a second at most).
const HIDDEN_GAP: std::time::Duration = std::time::Duration::from_millis(12);
// (Vulkan handles; used under the lock.)
unsafe impl Send for Hidden {}

static HIDDEN: Mutex<Option<Hidden>> = Mutex::new(None);
static HIDDEN_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

unsafe fn hidden_make() -> Result<Hidden, String> {
    let c = ctx();
    let (hwnd, hinstance) = window::create_hidden()?;
    unsafe {
        let sci = vk::Win32SurfaceCreateInfoKHR::default().hinstance(hinstance).hwnd(hwnd);
        let surface = c.win32_i.create_win32_surface(&sci, None).map_err(|e| format!("create surface: {e}"))?;
        if !c.surface_i.get_physical_device_surface_support(c.pdev, c.queue_family, surface).unwrap_or(false) {
            return Err("queue family cannot present".into());
        }
        let caps = c.surface_i.get_physical_device_surface_capabilities(c.pdev, surface).map_err(|e| format!("surface caps: {e}"))?;
        let formats = c.surface_i.get_physical_device_surface_formats(c.pdev, surface).map_err(|e| format!("surface formats: {e}"))?;
        let fmt = formats.first().copied().ok_or("no surface format")?;
        let modes = c.surface_i.get_physical_device_surface_present_modes(c.pdev, surface).unwrap_or_default();
        // (Never held back by a display's refresh: the flips have their own clock.)
        let mode = [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX].into_iter().find(|m| modes.contains(m)).unwrap_or(vk::PresentModeKHR::FIFO);
        let extent = if caps.current_extent.width == u32::MAX || caps.current_extent.width == 0 { vk::Extent2D { width: 64, height: 64 } } else { caps.current_extent };
        let count = (caps.min_image_count + 1).min(if caps.max_image_count == 0 { u32::MAX } else { caps.max_image_count });
        let sci = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(count)
            .image_format(fmt.format)
            .image_color_space(fmt.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(mode)
            .clipped(true);
        let swapchain = c.swapchain_d.create_swapchain(&sci, None).map_err(|e| format!("create swapchain: {e}"))?;
        let images = c.swapchain_d.get_swapchain_images(swapchain).map_err(|e| format!("swapchain images: {e}"))?;
        let pool = c
            .device
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
            .map_err(|e| e.to_string())?;
        let cmds = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(FRAMES as u32)).map_err(|e| e.to_string())?;
        let mut h = Hidden { swapchain, cmds, fences: Vec::new(), acquired: Vec::new(), done: Vec::new(), images, frame: 0, pending: None, last: None, presented: 0, skipped: 0, held: 0, waited: 0 };
        for _ in 0..FRAMES {
            h.fences.push(c.device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).map_err(|e| e.to_string())?);
            h.acquired.push(c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?);
        }
        // (A present's semaphore per image, as the window's presenter has them:
        // an image comes back only after its present let go of the semaphore.)
        for _ in 0..h.images.len() {
            h.done.push(c.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(|e| e.to_string())?);
        }
        crate::info!("present: no window: one {}x{} image a flip presented to a swapchain that is never shown ({mode:?}, {} images; `tune headless_present`)", extent.width, extent.height, h.images.len());
        Ok(h)
    }
}

/// Flips seen (`headless_present`), for the hidden present's thread.
static HIDDEN_KICK: (Mutex<u64>, parking_lot::Condvar) = (Mutex::new(0), parking_lot::Condvar::new());
static HIDDEN_THREAD: std::sync::Once = std::sync::Once::new();

/// A flip of a run without a window: the hidden present's thread woken
/// (started at the first); nothing waited for here.
fn headless_present() {
    if crate::tune::get(crate::tune::HEADLESS_PRESENT) == 0 || HIDDEN_FAILED.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    HIDDEN_THREAD.call_once(|| {
        if ctx().present_queue.is_none() {
            crate::info!("present: no window and no second queue of the graphics family: nothing presented (the driver may keep the GPU's clock low)");
            HIDDEN_FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        let spawned = std::thread::Builder::new().name("gpu-hidden".into()).spawn(|| {
            crate::log::set_thread_name("gpu-hidden");
            let mut seen = 0u64;
            loop {
                {
                    let mut k = HIDDEN_KICK.0.lock();
                    while *k == seen {
                        HIDDEN_KICK.1.wait(&mut k);
                    }
                    seen = *k;
                }
                hidden_present_once();
                if HIDDEN_FAILED.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
            }
        });
        if let Err(e) = spawned {
            crate::warn!("present: no hidden present thread ({e})");
            HIDDEN_FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    *HIDDEN_KICK.0.lock() += 1;
    HIDDEN_KICK.1.notify_one();
}

/// The hidden present's work for a flip (its own thread): skipped while the
/// slot's last submission or a free image is not there yet, or the last
/// present was less than `HIDDEN_GAP` ago (nothing here waits, on the CPU or
/// on the GPU).
fn hidden_present_once() {
    let c = ctx();
    let Some(pq) = c.present_queue.as_ref() else { return };
    let mut g = HIDDEN.lock();
    if g.is_none() {
        match unsafe { hidden_make() } {
            Ok(h) => *g = Some(h),
            Err(e) => {
                crate::warn!("present: no window and no hidden swapchain ({e})");
                HIDDEN_FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
        }
    }
    let h = g.as_mut().unwrap();
    if h.last.is_some_and(|t| t.elapsed() < HIDDEN_GAP) {
        h.held += 1;
        return;
    }
    unsafe {
        // (An image asked for at an earlier flip: presented once it is free.)
        let (idx, f) = match h.pending {
            Some(p) => p,
            None => {
                let f = h.frame % FRAMES;
                if c.device.get_fence_status(h.fences[f]) != Ok(true) {
                    h.skipped += 1;
                    return;
                }
                match c.swapchain_d.acquire_next_image(h.swapchain, 0, vk::Semaphore::null(), h.acquired[f]) {
                    Ok((i, _)) => {
                        h.pending = Some((i, f));
                        (i, f)
                    }
                    Err(_) => {
                        h.skipped += 1;
                        return;
                    }
                }
            }
        };
        if c.device.get_fence_status(h.acquired[f]) != Ok(true) {
            h.waited += 1;
            return;
        }
        h.pending = None;
        h.frame += 1;
        let cmd = h.cmds[f];
        c.device.reset_fences(&[h.fences[f], h.acquired[f]]).ok();
        c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).ok();
        c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).ok();
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let to_present = vk::ImageMemoryBarrier::default()
            .image(h.images[idx as usize])
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(range);
        c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::BOTTOM_OF_PIPE, vk::DependencyFlags::empty(), &[], &[], &[to_present]);
        c.device.end_command_buffer(cmd).ok();
        // (No wait: the image's fence said it is free.)
        let signal = [h.done[idx as usize]];
        let cmds = [cmd];
        let si = vk::SubmitInfo::default().command_buffers(&cmds).signal_semaphores(&signal);
        let scs = [h.swapchain];
        let idxs = [idx];
        let pi = vk::PresentInfoKHR::default().wait_semaphores(&signal).swapchains(&scs).image_indices(&idxs);
        let q = pq.lock();
        if c.device.queue_submit(*q, &[si], h.fences[f]).is_ok() {
            let _ = c.swapchain_d.queue_present(*q, &pi);
            h.presented += 1;
            h.last = Some(std::time::Instant::now());
            // (A frame the "window" took: `note_flip`'s batching as with a
            // window that shows every frame.)
            FLIPS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// The hidden swapchain's presents since the start (`headless_present`), for
/// the per-run report; nothing when none was made.
pub fn hidden_report() {
    // (Without waiting: a present stuck in the driver holds the lock.)
    let Some(g) = HIDDEN.try_lock() else {
        crate::info!("hidden swapchain: busy (a present in the driver)");
        return;
    };
    if let Some(h) = g.as_ref() {
        crate::info!(
            "hidden swapchain: {} flips presented, {} skipped (no free image or the slot's submission still running), {} within {} ms of the last, {} waited for their image to be free",
            h.presented,
            h.skipped,
            h.held,
            HIDDEN_GAP.as_millis(),
            h.waited
        );
    }
}

fn note_skipped(n: u64) {
    if n <= 3 || n % 300 == 0 {
        crate::info!("present: {n} frames not shown so far (the window was not taking images)");
    }
}

/// The slot's copy image (and staging buffer for pixels) for a `w` x `h`
/// frame of `fmt`; the slot is idle (its fence signalled).
unsafe fn prepare_slot(s: &mut Slot, w: u32, h: u32, fmt: vk::Format, src: &Source) -> Result<(), String> {
    let c = ctx();
    unsafe {
        if s.image.is_none_or(|i| (i.2, i.3, i.4) != (w, h, fmt)) {
            // (The post pass's view of the old image goes with it.)
            if let Some(ps) = s.post.take() {
                super::post::destroy_slot(ps);
            }
            if let Some((img, mem, ..)) = s.image.take() {
                c.device.destroy_image(img, None);
                c.free(mem);
            }
            let ici = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(fmt)
                .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED);
            let img = c.device.create_image(&ici, None).map_err(|e| e.to_string())?;
            let mem = c.alloc(c.device.get_image_memory_requirements(img), vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            c.device.bind_image_memory(img, mem, 0).map_err(|e| e.to_string())?;
            s.image = Some((img, mem, w, h, fmt));
        }
        if let Source::Pixels { data, .. } = src {
            let size = (w * h * 4) as u64;
            if data.len() < size as usize {
                return Err(format!("{} bytes of pixels for {w}x{h}", data.len()));
            }
            if s.staging.as_ref().is_none_or(|st| st.3 < size) {
                let (b, m, ptr) = c.host_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC)?;
                s.staging = Some((b, m, ptr, size));
            }
        }
    }
    Ok(())
}
