//! Presenting in a window.
//!
//! The window's images are asked for with a fence that is looked at, never waited for (`Swapchain::acquire`): no queue of the device ever waits for the window. One did, by a
//! semaphore, and when the display took no more pictures from a hidden window every frame behind that wait stood still, until the card was given up for lost (seen by the
//! another port on 2026-12-23; its and another port's way since, `crates/gpu/src/vk/swapchain.rs` there).
//!
//! Intel's driver never signals that fence, or never names an image to somebody who doesn't wait: on the Arc graphics of a Core Ultra 9 185H (101.9261, a player's report, 2026-12-30) none of 123
//! windows' images in a row ever became free, and the screen stayed black. There, and wherever not one image came the first way, the card itself waits for them (`Asks::Card`), as in most programs:
//! the piece of work that puts the picture into the window waits for a semaphore, and nothing else does.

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

/// Who waits until the window has given an image back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Asks {
    /// The processor, by a fence it looks at before anything is drawn there.
    Looks,
    /// The card, by a semaphore.
    Card,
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
    /// By image: signalled by the work that draws it, waited for by its present.
    ready: Vec<vk::Semaphore>,
    /// Signalled once the window has given back the image it was asked for with; used in turn.
    given: Vec<vk::Fence>,
    turn: usize,
    /// The image the window will give next, and the fence that says when.
    asked: Option<(usize, vk::Fence)>,
    asks: Asks,
    /// The semaphores of `Asks::Card`: those nobody uses, those a submission waits for (with its number), all of them.
    spare: Vec<vk::Semaphore>,
    waited: Vec<(u64, vk::Semaphore)>,
    all: Vec<vk::Semaphore>,
    /// The window has given an image before.
    pub given_any: bool,
    /// How long that took after the window named it: images, all of them and the longest in ns.
    pub gave: [u64; 3],
    pub width: u32,
    pub height: u32,
    pub mode: Present,
    /// How often the driver said that its pictures could be shown better, and when the window's size was last asked for that.
    poorly: (u64, Option<Instant>),
    /// It has said so of these images.
    pub hinted: bool,
    /// For tests: the driver is taken to say so of every picture.
    pub pretends: bool,
    /// The driver has lost what stands for the window, as when another program takes the screen for itself or the driver begins anew: `resurface` first, then `resize`.
    pub lost: bool,
    shared: Arc<Shared>,
}

/// An image to draw on and present: its number, what to signal; the number to present it with (`Caps::ids`; 0 for none), greater than any before.
pub struct Presented {
    pub index: usize,
    pub signal: vk::Semaphore,
    /// What the work that draws on it has to wait for first (then told: `Swapchain::waits`).
    pub wait: Option<vk::Semaphore>,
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
        // (`GPU_WINDOW=card` or `looks`: one way or the other, to try it.)
        let asks = match std::env::var("GPU_WINDOW").as_deref() {
            Ok("card") => Asks::Card,
            Ok("looks") => Asks::Looks,
            _ if self.caps.window_by_card => Asks::Card,
            _ => Asks::Looks,
        };
        let mut s = Swapchain { gpu: self, surface, raw: vk::SwapchainKHR::null(), images: vec![], views: vec![], hdr: None, ready: vec![], given: vec![], turn: 0, asked: None, asks, spare: vec![], waited: vec![], all: vec![], given_any: false, gave: [0; 3], width: 0, height: 0, mode, poorly: (0, None), hinted: false, pretends: false, lost: false, shared: Shared::new() };
        s.resize(size, mode, hdr, more)?;
        Ok(s)
    }
}

impl Swapchain {
    /// Made again for a new size or mode; `hdr`: for HDR pictures if the display is set to them. Ok(false): nothing to present on
    /// now (minimized).
    pub fn resize(&mut self, size: (u32, u32), mode: Present, hdr: bool, more: u32) -> Result<bool, String> {
        let g = self.gpu;
        let t0 = Instant::now();
        // SAFETY: the old swapchain is retired by the new one and freed once unused.
        unsafe {
            let caps = match g.surface.get_physical_device_surface_capabilities(g.pdev, self.surface.raw) {
                Err(vk::Result::ERROR_SURFACE_LOST_KHR) => {
                    self.lost = true;
                    return Ok(false);
                }
                c => err("surface capabilities", c)?,
            };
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
            let asked = t0.elapsed();
            let raw = {
                use vk::Handle;
                let _l = g.swap_calls.lock();
                let raw = match g.swap.create_swapchain(&info, None) {
                    Err(vk::Result::ERROR_SURFACE_LOST_KHR) => {
                        self.lost = true;
                        return Ok(false);
                    }
                    r => err("swapchain", r)?,
                };
                self.shared.raw.store(raw.as_raw(), Release);
                raw
            };
            let made = t0.elapsed();
            self.views.clear();
            for i in self.images.drain(..) {
                std::mem::forget(i); // (the swapchain's own)
            }
            if self.raw != vk::SwapchainKHR::null() {
                let sems = self.ready.drain(..).chain(self.all.drain(..)).collect();
                (self.spare.clear(), self.waited.clear());
                self.forget_asked();
                g.retire(Garbage::Swapchain(self.raw, sems));
            }
            let forgotten = t0.elapsed();
            self.raw = raw;
            let d = ImageDesc { kind: ImageKind::D2, format: match f.format { vk::Format::R8G8B8A8_UNORM => Format::RGBA8, vk::Format::A2B10G10R10_UNORM_PACK32 => Format(24), vk::Format::R16G16B16A16_SFLOAT => Format::RGBA16F, _ => Format::BGRA8 }, width: e.width, height: e.height, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::COLOR, cube: false };
            for i in err("swapchain images", g.swap.get_swapchain_images(raw))? {
                let i = Image::borrowed(g, i, d, f.format);
                self.views.push(g.view(&i, &ViewDesc { kind: ViewKind::D2, format: d.format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: IDENTITY, usage: usage::COLOR })?);
                self.images.push(i);
                self.ready.push(err("semaphore", g.dev.create_semaphore(&Default::default(), None))?);
            }
            while self.given.len() < 2 {
                self.given.push(err("fence", g.dev.create_fence(&Default::default(), None))?);
            }
            (self.width, self.height, self.mode, self.hdr) = (e.width, e.height, mode, wide.map(|w| w.1));
            self.hinted = false;
            let ms = |a: Duration, b: Duration| (b - a).as_secs_f64() * 1e3;
            gpu_log!(0, "swapchain {}x{} {:?} {:?}, {} images, {pm:?}; asked {:.1} ms, made {:.1}, the last one let go {:.1}, its images {:.1}", e.width, e.height, f.format, f.color_space, self.images.len(), ms(Duration::ZERO, asked), ms(asked, made), ms(made, forgotten), ms(forgotten, t0.elapsed()));
            if g.caps.reflex {
                self.latency().apply();
            }
            Ok(true)
        }
    }

    /// Another surface for the same window in place of the one the driver has lost; `resize` makes its images. (From another port, there from another port's.)
    pub fn resurface(&mut self, new: Surface) {
        let g = self.gpu;
        self.forget_asked();
        g.wait(g.next_submission() - 1);
        // SAFETY: what used the window's images is through, its presents too once an empty submission behind them on their queue is; the swapchain is held by the lock and nobody's afterwards. The
        // new surface was made for this device's instance and is nobody else's.
        unsafe {
            if let Ok(f) = g.dev.create_fence(&Default::default(), None) {
                if g.with_queue(|q| g.dev.queue_submit(q, &[], f)).is_ok() {
                    let _ = g.dev.wait_for_fences(&[f], true, 5_000_000_000);
                }
                g.dev.destroy_fence(f, None);
            }
            self.views.clear();
            for i in self.images.drain(..) {
                std::mem::forget(i); // (the swapchain's own)
            }
            self.ready.drain(..).chain(self.all.drain(..)).for_each(|s| g.dev.destroy_semaphore(s, None));
            (self.spare.clear(), self.waited.clear());
            let _l = g.swap_calls.lock();
            self.shared.raw.store(0, Release);
            if self.raw != vk::SwapchainKHR::null() {
                g.swap.destroy_swapchain(std::mem::take(&mut self.raw), None);
            }
            g.surface.destroy_surface(self.surface.raw, None);
        }
        self.surface = new;
        self.lost = false;
        (self.width, self.height) = (0, 0);
    }

    /// An image that was asked for and won't be used: its fence is free again once it is signalled, or left to itself where that takes long.
    fn forget_asked(&mut self) {
        let Some((_, f)) = self.asked.take() else { return };
        // SAFETY: the swapchain's own fence, asked for with that image. One that is never signalled isn't used again.
        unsafe {
            if self.gpu.dev.wait_for_fences(&[f], true, 200_000_000).is_ok() {
                let _ = self.gpu.dev.reset_fences(&[f]);
            } else {
                self.given.retain(|x| *x != f);
            }
        }
    }

    /// The next image to draw on, waited for at most so many nanoseconds.
    pub fn acquire(&mut self, ns: u64) -> Result<Next, String> {
        // (Asked again and again rather than waited for inside the driver: the lock of the swapchain's calls is held only for each question, so that other
        // threads' calls on it don't wait for a refresh of the display.)
        if self.lost || self.raw == vk::SwapchainKHR::null() {
            return Ok(Next::Changed);
        }
        if self.asks == Asks::Card {
            return self.by_card(ns);
        }
        let begun = Instant::now();
        let until = begun + Duration::from_nanos(ns);
        let mut named = begun;
        loop {
            if self.asked.is_none() {
                self.turn = (self.turn + 1) % self.given.len();
                let f = self.given[self.turn];
                let got = {
                    let _l = self.gpu.swap_calls.lock();
                    // SAFETY: a fence nothing else waits for or signals (`asked` has the one in use). The swapchain is held by the lock.
                    unsafe { self.gpu.swap.acquire_next_image(self.raw, 0, vk::Semaphore::null(), f) }
                };
                match got {
                    Ok((i, _)) => (self.asked, named) = (Some((i as usize, f)), Instant::now()),
                    Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => {}
                    Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) => return Ok(Next::Changed),
                    Err(vk::Result::ERROR_SURFACE_LOST_KHR) => {
                        self.lost = true;
                        return Ok(Next::Changed);
                    }
                    Err(e) => return Err(format!("next image: {e}")),
                }
            }
            if let Some((i, f)) = self.asked {
                // SAFETY: the swapchain's own fence. (`GPU_WITHOUT=given`: as if the driver never signalled it.)
                match unsafe { self.gpu.dev.get_fence_status(f) }.map(|yes| yes && !super::without("given")) {
                    Ok(true) => {
                        // SAFETY: signalled, and nothing waits for it.
                        err("fence", unsafe { self.gpu.dev.reset_fences(&[f]) })?;
                        self.asked = None;
                        let took = named.elapsed().as_nanos() as u64;
                        self.gave = [self.gave[0] + 1, self.gave[1] + took, self.gave[2].max(took)];
                        self.given_any = true;
                        return Ok(Next::Image(Presented { index: i, signal: self.ready[i], wait: None, id: 0 }));
                    }
                    Ok(false) => {}
                    Err(e) => return Err(format!("next image: {e}")),
                }
            }
            if Instant::now() >= until {
                return Ok(Next::NoneFree);
            }
            // (Named, it is mostly there at once; a sleep is half a millisecond at least.)
            if self.asked.is_some() && named.elapsed() < Duration::from_micros(150) {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_micros(100));
            }
        }
    }

    /// The same where the card waits for the image: it is ours as soon as the window names it, and free by the time the card comes to draw there.
    fn by_card(&mut self, ns: u64) -> Result<Next, String> {
        let g = self.gpu;
        let done = g.finished();
        self.waited.retain(|(n, s)| {
            let over = *n <= done;
            if over {
                self.spare.push(*s);
            }
            !over
        });
        let s = match self.spare.pop() {
            Some(s) => s,
            None => {
                // SAFETY: plain object creation.
                let s = err("semaphore", unsafe { g.dev.create_semaphore(&Default::default(), None) })?;
                self.all.push(s);
                s
            }
        };
        let begun = Instant::now();
        let until = begun + Duration::from_nanos(ns);
        // (Whoever only wants what is there gets it at once. A driver that names none to somebody who doesn't wait is given half a millisecond.)
        let mut patience = if ns == 0 { 0 } else { 1_000_000 };
        loop {
            let got = {
                let _l = g.swap_calls.lock();
                // SAFETY: a semaphore nothing waits for or signals any more. The swapchain is held by the lock.
                unsafe { g.swap.acquire_next_image(self.raw, patience, s, vk::Fence::null()) }
            };
            match got {
                Ok((i, _)) => {
                    let took = begun.elapsed().as_nanos() as u64;
                    self.gave = [self.gave[0] + 1, self.gave[1] + took, self.gave[2].max(took)];
                    self.given_any = true;
                    return Ok(Next::Image(Presented { index: i as usize, signal: self.ready[i as usize], wait: Some(s), id: 0 }));
                }
                Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => {}
                Err(e) => {
                    self.spare.push(s);
                    return match e {
                        vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT => Ok(Next::Changed),
                        vk::Result::ERROR_SURFACE_LOST_KHR => {
                            self.lost = true;
                            Ok(Next::Changed)
                        }
                        e => Err(format!("next image: {e}")),
                    };
                }
            }
            if patience != 0 && Instant::now() >= until {
                self.spare.push(s);
                return Ok(Next::NoneFree);
            }
            patience = if ns == 0 { 500_000 } else { 1_000_000 };
        }
    }

    /// Submission `n` waits for what an image came with (`Presented::wait`); 0: it was never handed over, and what nobody waits for can't be used again.
    pub fn waits(&mut self, s: vk::Semaphore, n: u64) {
        // (One of images made anew meanwhile is gone with them.)
        if n != 0 && self.all.contains(&s) {
            self.waited.push((n, s));
        }
    }

    /// No image ever came the way they are waited for: the other one from now on, once `resize` has made them anew. False: that is how it is already, or some came.
    pub fn another_way(&mut self) -> bool {
        let other = self.asks == Asks::Looks && !self.given_any;
        if other {
            self.asks = Asks::Card;
        }
        other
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
        let begun = Instant::now();
        let (held, shown) = {
            let _l = self.gpu.swap_calls.lock();
            // SAFETY: the queue is held, and the swapchain by the lock.
            self.gpu.with_queue(|q| (begun.elapsed(), unsafe { self.gpu.swap.queue_present(q, &info) }))
        };
        super::kept_long("handing a picture to the window", begun, || format!(", {} of them until the queue was free", held.as_millis()));
        match shown {
            Ok(false) if !self.pretends => Ok(true),
            Ok(_) => Ok(!self.outgrown()),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) => Ok(false),
            Err(vk::Result::ERROR_SURFACE_LOST_KHR) => {
                self.lost = true;
                Ok(false)
            }
            Err(e) => Err(format!("present: {e}")),
        }
    }

    /// The driver has shown a picture and says that it could be done better ("suboptimal"): whether the window has another size than its images, for which alone they are made anew at once. It
    /// says so whenever something comes to lie over the window or leaves it, and on some PCs for good. (Until 2026-12-27 they were made anew each time, some 27 ms: a film started in front of
    /// the window was a hundred jerks in a minute, in the release's own tour. After other ports, which ask for the size alone.) What it means may
    /// be a shorter way to the display, though: `hinted`, for whoever knows of a moment in which nobody minds.
    fn outgrown(&mut self) -> bool {
        self.hinted = true;
        self.poorly.0 += 1;
        if self.poorly.0.is_power_of_two() {
            gpu_log!(0, "the window's pictures could be shown better (said {} times)", self.poorly.0);
        }
        if self.poorly.1.is_some_and(|t| t.elapsed() < Duration::from_millis(250)) {
            return false;
        }
        self.poorly.1 = Some(Instant::now());
        // SAFETY: plain query.
        let now = unsafe { self.gpu.surface.get_physical_device_surface_capabilities(self.gpu.pdev, self.surface.raw) };
        now.is_ok_and(|c| c.current_extent.width != u32::MAX && (c.current_extent.width, c.current_extent.height) != (self.width, self.height))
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
