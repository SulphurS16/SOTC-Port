//! Presenting in a window.

use super::latency::{Latency, Shared};
use super::resources::{Image, View};
use super::{Garbage, Gpu, err};
use crate::{Format, IDENTITY, ImageDesc, ImageKind, ViewDesc, ViewKind, gpu_log, usage};
use ash::vk;
use std::sync::Arc;
use std::sync::atomic::Ordering::*;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Present {
    /// Wait for the display's refresh.
    Wait,
    /// The newest frame at each refresh.
    Newest,
    /// At once.
    Immediate,
}

pub struct Surface {
    raw: vk::SurfaceKHR,
}
unsafe impl Send for Surface {}

pub struct Swapchain {
    gpu: &'static Gpu,
    surface: Surface,
    raw: vk::SwapchainKHR,
    pub images: Vec<Image>,
    /// Each to draw to.
    pub views: Vec<View>,
    /// The window takes HDR pictures: HDR10's curve, or (true) linear light.
    pub hdr: Option<bool>,
    ready: Vec<vk::Semaphore>,
    acquired: Vec<vk::Semaphore>,
    turn: usize,
    pub width: u32,
    pub height: u32,
    pub mode: Present,
    shared: Arc<Shared>,
}

/// An image to draw on and present: its number, what to wait for, what to signal; the number to present it with (`Caps::ids`; 0 for
/// none), greater than any before.
pub struct Presented {
    pub index: usize,
    pub wait: vk::Semaphore,
    pub signal: vk::Semaphore,
    pub id: u64,
}

/// What `Swapchain::acquire` found.
pub enum Next {
    Image(Presented),
    /// None became free in that time.
    NoneFree,
    /// The window changed: `resize` first.
    Changed,
}

impl Gpu {
    #[cfg(windows)]
    /// A window's surface, by its handles.
    pub fn surface(&self, hinstance: isize, hwnd: isize) -> Result<Surface, String> {
        let i = ash::khr::win32_surface::Instance::new(&self._entry, &self.instance);
        // SAFETY: the caller's window, alive as long as the program.
        let raw = err("surface", unsafe { i.create_win32_surface(&vk::Win32SurfaceCreateInfoKHR::default().hinstance(hinstance).hwnd(hwnd), None) })?;
        // SAFETY: plain query.
        if !unsafe { self.surface.get_physical_device_surface_support(self.pdev, self.family, raw) }.unwrap_or(false) {
            return Err("the device can't present in this window".into());
        }
        Ok(Surface { raw })
    }

    /// `more`: images beyond the usual three or so.
    pub fn swapchain(&'static self, surface: Surface, size: (u32, u32), mode: Present, hdr: bool, more: u32) -> Result<Swapchain, String> {
        let mut s = Swapchain { gpu: self, surface, raw: vk::SwapchainKHR::null(), images: vec![], views: vec![], hdr: None, ready: vec![], acquired: vec![], turn: 0, width: 0, height: 0, mode, shared: Shared::new() };
        s.resize(size, mode, hdr, more)?;
        Ok(s)
    }
}

impl Swapchain {
    /// Made again for a new size or mode; `hdr`: for HDR pictures if the display is set to them. Ok(false): nothing to present on
    /// now (minimized).
    pub fn resize(&mut self, size: (u32, u32), mode: Present, hdr: bool, more: u32) -> Result<bool, String> {
        let g = self.gpu;
        // SAFETY: the old swapchain is retired by the new one and freed once unused.
        unsafe {
            let caps = err("surface capabilities", g.surface.get_physical_device_surface_capabilities(g.pdev, self.surface.raw))?;
            let e = if caps.current_extent.width != u32::MAX { caps.current_extent } else { vk::Extent2D { width: size.0, height: size.1 } };
            if e.width == 0 || e.height == 0 {
                return Ok(false);
            }
            let formats = err("surface formats", g.surface.get_physical_device_surface_formats(g.pdev, self.surface.raw))?;
            let wide = [(vk::Format::A2B10G10R10_UNORM_PACK32, vk::ColorSpaceKHR::HDR10_ST2084_EXT, false), (vk::Format::R16G16B16A16_SFLOAT, vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT, true)];
            let wide = if hdr { wide.iter().find_map(|w| formats.iter().find(|f| f.format == w.0 && f.color_space == w.1).map(|f| (f, w.2))) } else { None };
            let plain = |f: &&vk::SurfaceFormatKHR| f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR;
            let f = wide.map(|w| w.0).or(formats.iter().filter(plain).find(|f| f.format == vk::Format::B8G8R8A8_UNORM)).or(formats.iter().filter(plain).find(|f| f.format == vk::Format::R8G8B8A8_UNORM)).or(formats.first()).ok_or("the window has no format")?;
            let modes = g.surface.get_physical_device_surface_present_modes(g.pdev, self.surface.raw).unwrap_or_default();
            let want = match mode {
                Present::Wait => vk::PresentModeKHR::FIFO,
                Present::Newest => vk::PresentModeKHR::MAILBOX,
                Present::Immediate => vk::PresentModeKHR::IMMEDIATE,
            };
            let pm = if modes.contains(&want) { want } else { vk::PresentModeKHR::FIFO };
            let n = ((caps.min_image_count + 1).max(3) + more).min(if caps.max_image_count == 0 { u32::MAX } else { caps.max_image_count });
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface.raw)
                .min_image_count(n)
                .image_format(f.format)
                .image_color_space(f.color_space)
                .image_extent(e)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST)
                .pre_transform(caps.current_transform)
                .composite_alpha(if caps.supported_composite_alpha.contains(vk::CompositeAlphaFlagsKHR::OPAQUE) { vk::CompositeAlphaFlagsKHR::OPAQUE } else { vk::CompositeAlphaFlagsKHR::INHERIT })
                .present_mode(pm)
                .clipped(false)
                .old_swapchain(self.raw);
            // (Reflex is allowed on every swapchain where the driver has it; whether it is on is set by `Latency::set_sleep`.)
            let mut latency = vk::SwapchainLatencyCreateInfoNV::default().latency_mode_enable(true);
            let info = if g.caps.reflex { info.push_next(&mut latency) } else { info };
            // (A window over the whole screen: the driver may take that for itself and change its mode, as NVIDIA's did, only where that is wanted.)
            let mut own = vk::SurfaceFullScreenExclusiveInfoEXT::default().full_screen_exclusive(if g.screen.load(Relaxed) { vk::FullScreenExclusiveEXT::DEFAULT } else { vk::FullScreenExclusiveEXT::DISALLOWED });
            let info = if g.caps.exclusive { info.push_next(&mut own) } else { info };
            let raw = {
                use vk::Handle;
                let _l = g.swap_calls.lock();
                let raw = err("swapchain", g.swap.create_swapchain(&info, None))?;
                self.shared.raw.store(raw.as_raw(), Release);
                raw
            };
            self.views.clear();
            for i in self.images.drain(..) {
                std::mem::forget(i); // (the swapchain's own)
            }
            if self.raw != vk::SwapchainKHR::null() {
                let sems = self.ready.drain(..).chain(self.acquired.drain(..)).collect();
                g.retire(Garbage::Swapchain(self.raw, sems));
            }
            self.raw = raw;
            let d = ImageDesc { kind: ImageKind::D2, format: match f.format { vk::Format::R8G8B8A8_UNORM => Format::RGBA8, vk::Format::A2B10G10R10_UNORM_PACK32 => Format(24), vk::Format::R16G16B16A16_SFLOAT => Format::RGBA16F, _ => Format::BGRA8 }, width: e.width, height: e.height, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::COLOR, cube: false };
            for i in err("swapchain images", g.swap.get_swapchain_images(raw))? {
                let i = Image::borrowed(g, i, d, f.format);
                self.views.push(g.view(&i, &ViewDesc { kind: ViewKind::D2, format: d.format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: IDENTITY, usage: usage::COLOR })?);
                self.images.push(i);
                self.ready.push(err("semaphore", g.dev.create_semaphore(&Default::default(), None))?);
            }
            for _ in 0..self.images.len() + 1 {
                self.acquired.push(err("semaphore", g.dev.create_semaphore(&Default::default(), None))?);
            }
            (self.width, self.height, self.mode, self.hdr) = (e.width, e.height, mode, wide.map(|w| w.1));
            gpu_log!(0, "swapchain {}x{} {:?} {:?}, {} images, {pm:?}", e.width, e.height, f.format, f.color_space, self.images.len());
            if g.caps.reflex {
                self.latency().apply();
            }
            Ok(true)
        }
    }

    /// The next image to draw on, waited for at most so many nanoseconds.
    pub fn acquire(&mut self, ns: u64) -> Result<Next, String> {
        let turn = (self.turn + 1) % self.acquired.len();
        let wait = self.acquired[turn];
        // (Asked again and again rather than waited for inside the driver: the lock of the swapchain's calls is held only for each question, so that other
        // threads' calls on it don't wait for a refresh of the display.)
        let until = Instant::now() + Duration::from_nanos(ns);
        loop {
            let got = {
                let _l = self.gpu.swap_calls.lock();
                // SAFETY: one more semaphore than images, used in turn: this one's last wait is over. The swapchain is held by the lock.
                unsafe { self.gpu.swap.acquire_next_image(self.raw, 0, wait, vk::Fence::null()) }
            };
            return match got {
                Ok((i, _)) => {
                    self.turn = turn;
                    Ok(Next::Image(Presented { index: i as usize, wait, signal: self.ready[i as usize], id: 0 }))
                }
                Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) if Instant::now() < until => {
                    std::thread::sleep(Duration::from_micros(100));
                    continue;
                }
                Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => Ok(Next::NoneFree),
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(Next::Changed),
                Err(e) => Err(format!("next image: {e}")),
            };
        }
    }

    /// The swapchain for other threads: waiting until a present is shown, Reflex.
    pub fn latency(&self) -> Latency {
        Latency::new(self.gpu, self.shared.clone())
    }

    /// Presents an image. False: the window changed.
    pub fn present(&mut self, p: Presented) -> Result<bool, String> {
        let (w, s, i, ids) = ([p.signal], [self.raw], [p.index as u32], [p.id]);
        let info = vk::PresentInfoKHR::default().wait_semaphores(&w).swapchains(&s).image_indices(&i);
        let mut numbered = vk::PresentIdKHR::default().present_ids(&ids);
        let info = if self.gpu.caps.ids && p.id != 0 { info.push_next(&mut numbered) } else { info };
        let _l = self.gpu.swap_calls.lock();
        // SAFETY: the queue is held, and the swapchain by the lock.
        match self.gpu.with_queue(|q| unsafe { self.gpu.swap.queue_present(q, &info) }) {
            Ok(suboptimal) => Ok(!suboptimal),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(false),
            Err(e) => Err(format!("present: {e}")),
        }
    }
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        self.views.clear();
        for i in self.images.drain(..) {
            std::mem::forget(i);
        }
    }
}
