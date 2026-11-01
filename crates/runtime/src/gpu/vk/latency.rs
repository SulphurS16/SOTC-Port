//! The drivers' low-latency interfaces (`crate::latency`): NVIDIA Reflex
//! (VK_NV_low_latency2, its markers tied to presents with VK_KHR_present_id)
//! and AMD Anti-Lag 2 (VK_AMD_anti_lag; not in ash, declared here). Frame n
//! is the title's n-th submit-and-flip and the present id of its present.

use ash::vk;
use ash::vk::Handle;
use parking_lot::RwLock;
use sotc_config::settings::LowLatency;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

const ANTI_LAG_FEATURES: i32 = 1000476000;
const ANTI_LAG_DATA: i32 = 1000476001;
const ANTI_LAG_PRESENTATION_INFO: i32 = 1000476002;
pub const ANTI_LAG_NAME: &std::ffi::CStr = c"VK_AMD_anti_lag";

/// VkPhysicalDeviceAntiLagFeaturesAMD.
#[repr(C)]
pub struct AntiLagFeatures {
    pub s_type: vk::StructureType,
    pub p_next: *mut std::ffi::c_void,
    pub anti_lag: vk::Bool32,
}

impl AntiLagFeatures {
    pub fn new(on: bool) -> Self {
        AntiLagFeatures { s_type: vk::StructureType::from_raw(ANTI_LAG_FEATURES), p_next: std::ptr::null_mut(), anti_lag: on as vk::Bool32 }
    }
}

/// VkAntiLagPresentationInfoAMD (stage 0: input, 1: present).
#[repr(C)]
struct AntiLagPresentationInfo {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    stage: i32,
    frame_index: u64,
}

/// VkAntiLagDataAMD (mode 1: on, 2: off).
#[repr(C)]
struct AntiLagData {
    s_type: vk::StructureType,
    p_next: *const std::ffi::c_void,
    mode: i32,
    max_fps: u32,
    presentation: *const AntiLagPresentationInfo,
}

type AntiLagUpdate = unsafe extern "system" fn(vk::Device, *const AntiLagData);

enum Backend {
    Reflex { d: ash::nv::low_latency2::Device, sleep: vk::Semaphore },
    AntiLag(AntiLagUpdate),
}

static BACKEND: OnceLock<Option<Backend>> = OnceLock::new();
/// The current swapchain (raw handle; Reflex's calls name it): read while a
/// call uses it, written while it is replaced or destroyed.
pub static SWAPCHAIN: RwLock<u64> = RwLock::new(0);
/// Reflex's sleep semaphore's last value.
static SLEEP_VALUE: AtomicU64 = AtomicU64::new(0);

/// At device creation: the backend the device's extensions allow.
pub fn init(c: &super::Ctx, reflex: bool, anti_lag: bool) {
    let b = if reflex {
        let d = ash::nv::low_latency2::Device::new(&c.instance, &c.device);
        let mut ti = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        match unsafe { c.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ti), None) } {
            Ok(sleep) => Some(Backend::Reflex { d, sleep }),
            Err(e) => {
                crate::warn!("low latency: Reflex's semaphore: {e}");
                None
            }
        }
    } else if anti_lag {
        let f = unsafe { c.instance.get_device_proc_addr(c.device.handle(), c"vkAntiLagUpdateAMD".as_ptr()) };
        f.map(|f| Backend::AntiLag(unsafe { std::mem::transmute::<unsafe extern "system" fn(), AntiLagUpdate>(f) }))
    } else {
        None
    };
    let _ = BACKEND.set(b);
    crate::info!("low latency: {} available", backend_name());
}

pub fn backend_name() -> &'static str {
    match BACKEND.get() {
        Some(Some(Backend::Reflex { .. })) => "NVIDIA Reflex",
        Some(Some(Backend::AntiLag(_))) => "AMD Anti-Lag 2",
        _ => "the port's own frame limit",
    }
}

/// Whether swapchains are made for Reflex (VkSwapchainLatencyCreateInfoNV)
/// and presents carry present ids.
pub fn reflex() -> bool {
    matches!(BACKEND.get(), Some(Some(Backend::Reflex { .. })))
}

fn reflex_parts() -> Option<(&'static ash::nv::low_latency2::Device, vk::Semaphore)> {
    match BACKEND.get() {
        Some(Some(Backend::Reflex { d, sleep })) => Some((d, *sleep)),
        _ => None,
    }
}

fn marker(d: &ash::nv::low_latency2::Device, sc: vk::SwapchainKHR, m: vk::LatencyMarkerNV, id: u64) {
    let info = vk::SetLatencyMarkerInfoNV::default().present_id(id).marker(m);
    unsafe { d.set_latency_marker(sc, &info) };
}

fn sleep_mode(m: LowLatency, sc: vk::SwapchainKHR) {
    let Some((d, _)) = reflex_parts() else { return };
    let info = vk::LatencySleepModeInfoNV::default().low_latency_mode(m != LowLatency::Off).low_latency_boost(m == LowLatency::Boost).minimum_interval_us(0);
    if let Err(e) = unsafe { d.set_latency_sleep_mode(sc, Some(&info)) } {
        crate::warn!("low latency: Reflex sleep mode: {e}");
    }
}

/// A swapchain was made (the presenter, holding `SWAPCHAIN` for writing).
pub fn swapchain_created(sc: vk::SwapchainKHR, slot: &mut u64) {
    *slot = sc.as_raw();
    sleep_mode(crate::latency::mode(), sc);
}

pub fn mode_changed(m: LowLatency) {
    let g = SWAPCHAIN.read();
    if *g != 0 {
        sleep_mode(m, vk::SwapchainKHR::from_raw(*g));
    }
}

/// The title's frame n ended (its submit-and-flip): the driver's wait before
/// frame n+1. False: no driver interface (the port's own wait instead).
pub fn frame_end(n: u64) -> bool {
    let Some(c) = super::try_ctx() else { return false };
    match BACKEND.get() {
        Some(Some(Backend::Reflex { d, sleep })) => {
            let g = SWAPCHAIN.read();
            if *g == 0 {
                return false;
            }
            let sc = vk::SwapchainKHR::from_raw(*g);
            marker(d, sc, vk::LatencyMarkerNV::SIMULATION_END, n);
            marker(d, sc, vk::LatencyMarkerNV::RENDERSUBMIT_START, n);
            let v = SLEEP_VALUE.fetch_add(1, Ordering::Relaxed) + 1;
            let info = vk::LatencySleepInfoNV::default().signal_semaphore(*sleep).value(v);
            if unsafe { d.latency_sleep(sc, &info) }.is_ok() {
                let (sems, vals) = ([*sleep], [v]);
                let wi = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals);
                let _ = unsafe { c.device.wait_semaphores(&wi, 100_000_000) };
            }
            true
        }
        Some(Some(Backend::AntiLag(f))) => {
            let pi = AntiLagPresentationInfo { s_type: vk::StructureType::from_raw(ANTI_LAG_PRESENTATION_INFO), p_next: std::ptr::null_mut(), stage: 0, frame_index: n + 1 };
            let data = AntiLagData { s_type: vk::StructureType::from_raw(ANTI_LAG_DATA), p_next: std::ptr::null(), mode: 1, max_fps: 0, presentation: &pi };
            unsafe { f(c.device.handle(), &data) };
            true
        }
        _ => false,
    }
}

/// The title's frame n starts (after the wait).
pub fn frame_start(n: u64) {
    let Some((d, _)) = reflex_parts() else { return };
    let g = SWAPCHAIN.read();
    if *g != 0 {
        marker(d, vk::SwapchainKHR::from_raw(*g), vk::LatencyMarkerNV::SIMULATION_START, n);
    }
}

/// The GPU thread reached frame n's flip: its work is all submitted.
pub fn render_submitted(n: u64) {
    if crate::latency::mode() == LowLatency::Off {
        return;
    }
    let Some((d, _)) = reflex_parts() else { return };
    let g = SWAPCHAIN.read();
    if *g != 0 {
        marker(d, vk::SwapchainKHR::from_raw(*g), vk::LatencyMarkerNV::RENDERSUBMIT_END, n);
    }
}

/// Just before frame `id`'s present (the presenter; `sc` its swapchain).
pub fn present_begin(sc: vk::SwapchainKHR, id: u64) {
    if crate::latency::mode() == LowLatency::Off {
        return;
    }
    match BACKEND.get() {
        Some(Some(Backend::Reflex { d, .. })) => marker(d, sc, vk::LatencyMarkerNV::PRESENT_START, id),
        Some(Some(Backend::AntiLag(f))) => {
            let Some(c) = super::try_ctx() else { return };
            let pi = AntiLagPresentationInfo { s_type: vk::StructureType::from_raw(ANTI_LAG_PRESENTATION_INFO), p_next: std::ptr::null_mut(), stage: 1, frame_index: id };
            let data = AntiLagData { s_type: vk::StructureType::from_raw(ANTI_LAG_DATA), p_next: std::ptr::null(), mode: 1, max_fps: 0, presentation: &pi };
            unsafe { f(c.device.handle(), &data) };
        }
        _ => {}
    }
}

pub fn present_end(sc: vk::SwapchainKHR, id: u64) {
    if crate::latency::mode() == LowLatency::Off {
        return;
    }
    if let Some((d, _)) = reflex_parts() {
        marker(d, sc, vk::LatencyMarkerNV::PRESENT_END, id);
    }
}

/// Reflex's own measurements of recent frames (the driver's timestamps):
/// simulation start to the GPU's end of rendering and to the present's end,
/// averaged in ms; None without Reflex or reports.
pub fn reflex_report() -> Option<(f64, f64, usize)> {
    let (d, _) = reflex_parts()?;
    let g = SWAPCHAIN.read();
    if *g == 0 {
        return None;
    }
    let mut reports = vec![vk::LatencyTimingsFrameReportNV::default(); 64];
    let n = {
        let mut info = vk::GetLatencyMarkerInfoNV::default().timings(&mut reports);
        unsafe { d.get_latency_timings(vk::SwapchainKHR::from_raw(*g), &mut info) };
        info.timing_count as usize
    };
    let n = n.min(reports.len());
    let usable: Vec<&vk::LatencyTimingsFrameReportNV> = reports[..n].iter().filter(|r| r.sim_start_time_us != 0 && r.gpu_render_end_time_us > r.sim_start_time_us).collect();
    if usable.is_empty() {
        return None;
    }
    let avg = |f: &dyn Fn(&vk::LatencyTimingsFrameReportNV) -> u64| usable.iter().map(|r| f(r).saturating_sub(r.sim_start_time_us) as f64).sum::<f64>() / usable.len() as f64 / 1000.0;
    Some((avg(&|r| r.gpu_render_end_time_us), avg(&|r| r.present_end_time_us), usable.len()))
}
