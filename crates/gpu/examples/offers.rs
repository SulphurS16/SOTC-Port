//! What each card's driver says of memory that isn't there and of memory in several places (for `Gpu::nothing`), and which driver it is. Also of AMD's without a card: `tools/amd.sh` has the
//! variables for that (AMDVLK_NULL_GPU, VK_DRIVER_FILES).
use ash::vk;
fn main() {
    // SAFETY: plain questions.
    unsafe {
        let entry = ash::Entry::load().expect("Vulkan");
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let i = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).expect("an instance");
        for p in i.enumerate_physical_devices().expect("devices") {
            let mut d = vk::PhysicalDeviceDriverProperties::default();
            let mut m3 = vk::PhysicalDeviceMaintenance3Properties::default();
            let mut q = vk::PhysicalDeviceProperties2::default().push_next(&mut d).push_next(&mut m3);
            i.get_physical_device_properties2(p, &mut q);
            let (l, s) = (q.properties.limits, q.properties.sparse_properties);
            let f = i.get_physical_device_features(p);
            println!(
                "{} ({} {}): parts of a buffer empty {}, reads of them zero {}, the same memory in several places {}, addresses {} GiB, largest allocation {} MiB, allocations {}, extensions {}",
                q.properties.device_name_as_c_str().unwrap_or(c"?").to_string_lossy(),
                d.driver_name_as_c_str().unwrap_or(c"?").to_string_lossy(),
                d.driver_info_as_c_str().unwrap_or(c"?").to_string_lossy(),
                f.sparse_binding != 0 && f.sparse_residency_buffer != 0,
                s.residency_non_resident_strict != 0,
                f.sparse_residency_aliased != 0,
                l.sparse_address_space_size >> 30,
                m3.max_memory_allocation_size >> 20,
                l.max_memory_allocation_count,
                i.enumerate_device_extension_properties(p).map_or(0, |e| e.len())
            );
        }
    }
}
