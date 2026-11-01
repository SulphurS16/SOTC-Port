//! The PC's hardware for the first start's settings (`sotc_config::auto`):
//! the graphics card the renderer would take (from a short-lived Vulkan
//! instance), logical processors, memory and the display's mode.

use ash::vk;
use sotc_config::auto::Hardware;

pub fn probe() -> Hardware {
    let mut h = Hardware { threads: std::thread::available_parallelism().map_or(1, |n| n.get()), ..Hardware::default() };
    unsafe {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut ms: MEMORYSTATUSEX = std::mem::zeroed();
        ms.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut ms) != 0 {
            h.ram_mib = ms.ullTotalPhys >> 20;
        }
        use windows_sys::Win32::Graphics::Gdi::{DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW};
        let mut dm: DEVMODEW = std::mem::zeroed();
        dm.dmSize = std::mem::size_of::<DEVMODEW>() as u16;
        if EnumDisplaySettingsW(std::ptr::null(), ENUM_CURRENT_SETTINGS, &mut dm) != 0 {
            h.display = Some((dm.dmPelsWidth, dm.dmPelsHeight, dm.dmDisplayFrequency));
        }
    }
    if let Some((name, vendor, discrete, vram)) = gpu() {
        h.gpu_name = name;
        h.gpu_vendor = vendor;
        h.discrete = discrete;
        h.vram_mib = vram;
    }
    h
}

/// As the renderer chooses (`vk::init` with `gpu = auto`): a discrete card
/// first, then the larger memory.
fn gpu() -> Option<(String, u32, bool, u64)> {
    let entry = unsafe { ash::Entry::load() }.ok()?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }.ok()?;
    let mut best: Option<(String, u32, bool, u64)> = None;
    for pd in unsafe { instance.enumerate_physical_devices() }.unwrap_or_default() {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        let mem = unsafe { instance.get_physical_device_memory_properties(pd) };
        let vram = mem.memory_heaps[..mem.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size >> 20)
            .max()
            .unwrap_or(0);
        let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned();
        let discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
        if best.as_ref().is_none_or(|b| (discrete, vram) > (b.2, b.3)) {
            best = Some((name, props.vendor_id, discrete, vram));
        }
    }
    unsafe { instance.destroy_instance(None) };
    best
}
