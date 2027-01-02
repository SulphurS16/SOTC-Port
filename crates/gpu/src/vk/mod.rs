//! The layer on Vulkan 1.3.

mod binary;
pub use binary::compiled_here;
mod commands;
mod fault;
mod generated;
mod anti_lag;
mod latency;
mod memory;
mod pipeline;
mod query;
mod rays;
mod resources;
mod rest;
mod spread;
mod swapchain;

pub use commands::{Commands, Pass, Submission};

/// A call into the driver that kept its caller long is told, the first times: a picture stood still in it. (A player's Arc held one for five seconds, and the log couldn't say in what, 2026-12-31.)
pub(crate) fn kept_long(what: &str, begun: std::time::Instant, more: impl FnOnce() -> String) {
    static TOLD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let took = begun.elapsed().as_millis();
    if took >= 250 && TOLD.fetch_add(1, Relaxed) < 40 {
        gpu_log!(0, "{what} took {took} ms{}", more());
    }
}
pub use generated::{ENTRY as GENERATED_ENTRY, Set as GeneratedSet};
pub use anti_lag::{NAME as ANTI_LAG, Step as LagStep};
pub use latency::{Latency, Mark, Sleep, Timing};
pub use memory::{BUDGET, MappedRange, Memory, SPARING, TIGHT};
pub use pipeline::{Module, Part, Pipeline};
pub use query::{Numbers, Query};
pub use rays::{Build, Tree, TreeBuild, TreeSize, Triangles};
/// What one piece of work on the device signals and another waits for.
pub type Semaphore = vk::Semaphore;
pub use resources::{Buffer, GLOBALS_BYTES, Image, Slots, View};
pub use spread::{BOUND, PIECE, Parts};
pub use swapchain::{Next, Present, Presented, Surface, Swapchain};

use crate::{Caps, Queue, gpu_log};
use ash::{khr, vk};
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};

/// The device. Made once and kept for the program's life, so everything holds a plain reference to it.
pub struct Gpu {
    _entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    pub(crate) pdev: vk::PhysicalDevice,
    pub(crate) dev: ash::Device,
    pub(crate) swap: khr::swapchain::Device,
    /// Only with `Caps::present_wait`, `Caps::reflex`, `Caps::clocks`.
    pub(crate) waits: Option<khr::present_wait::Device>,
    pub(crate) latency: Option<ash::nv::low_latency2::Device>,
    pub(crate) anti_lag: Option<anti_lag::Update>,
    clocks: Option<latency::Clocks>,
    calibration: Mutex<Option<latency::Calibration>>,
    /// Held for every call on a swapchain (`latency`).
    pub(crate) swap_calls: Mutex<()>,
    /// The present number of the frame that submissions belong to (Reflex; 0: none).
    pub(crate) frame: AtomicU64,
    /// A window over the whole screen may take that for itself, as the driver likes (exclusive fullscreen); else it is told never to.
    pub screen: AtomicBool,
    /// To see memory of the process (`Caps::import`).
    pub(crate) host_memory: Option<HostMemory>,
    pub(crate) dynamic: ash::ext::extended_dynamic_state3::Device,
    pub(crate) surface: khr::surface::Instance,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub(crate) debug_dev: Option<ash::ext::debug_utils::Device>,
    /// By `Queue`; the first in place of those the device doesn't have.
    queue: Mutex<[vk::Queue; 3]>,
    pub(crate) family: u32,
    /// By `Queue`: their families.
    pub(crate) families: [u32; 3],
    /// Every family in use, which all share every buffer and image.
    pub(crate) sharing: Vec<u32>,
    pub caps: Caps,
    pub(crate) memory: memory::Allocator,
    pub(crate) table: resources::Table,
    pub(crate) layout: vk::PipelineLayout,
    /// The pipeline caches (`CACHES`; what is made of a program goes to the one its words' hash names).
    pub(crate) caches: Vec<vk::PipelineCache>,
    pub(crate) queries: query::Queries,
    /// By `Queue`: its value is the last of its submissions the device finished. (All are counted together, whichever queue they go to.)
    timelines: [vk::Semaphore; 3],
    /// By `Queue`: its submissions the device wasn't done with when it was asked last, in order.
    open: Mutex<[VecDeque<u64>; 3]>,
    submitted: AtomicU64,
    finished: AtomicU64,
    /// What to free once nothing names it.
    pub(crate) garbage: rest::Rest<Garbage>,
    free_commands: Mutex<Vec<(u64, std::sync::Arc<commands::Recorder>)>>,
    /// Recordings begun ahead by the cleaner.
    ready_commands: Mutex<Vec<commands::Recorder>>,
    /// Asks the cleaner to look what the device is done with.
    clean: (Mutex<bool>, Condvar),
    pub(crate) fault: fault::Fault,
    /// Buffers may have nothing behind them, and reads there give zeros.
    pub(crate) sparse: bool,
    /// Memory full of zeros stands there all the same (`spread`), which the device can show in several places.
    pub(crate) aliased: bool,
    pub(crate) zeros: std::sync::OnceLock<Option<spread::Zeros>>,
    /// Puts memory behind them, beside all other work; None: the first queue does.
    pub(crate) binder: Option<Mutex<vk::Queue>>,
    pub(crate) spreads: Mutex<Vec<std::sync::Arc<Parts>>>,
    /// Compiled pipelines kept by the port (`binary`), where the device can.
    pub(crate) binaries: Option<binary::Binaries>,
    pub(crate) guard: crate::guard::Guard,
    /// Commands the device makes itself (`Caps::generated`).
    pub(crate) generated: Option<generated::Generated>,
    /// Only to be called with `Caps::rays`.
    pub(crate) trees: khr::acceleration_structure::Device,
}

/// Pipeline caches, kept in one file: NVIDIA's driver holds a limited amount in one cache and lets the oldest go for anything new
/// (2026-12-21, `gnm/examples/partcache.rs`: with the game's 654 MiB cache 20,000 parts were compiled again, 23 ms each, and the file
/// grew by 1 MiB; every start compiled some 15,000 parts). Spread over several, each stays below that. With eight, each held 61 to 65.5
/// MiB, 509.5 MiB in all, after a day of runs: the pipelines a start makes from the store came to more, the oldest were let go at every
/// start, and from one run to the next starts compiled 6,000 to 16,000 parts again (runs 20261221-051943 to -052819). Thirty-two hold
/// up to about 2 GiB.
pub const CACHES: usize = 32;
/// A moment in the work recorded (`Gpu::point`).
pub struct Point {
    begun: u64,
    at: Option<u64>,
}

/// What is let go stays for so many submissions more at least, some two frames' of two queues (and until the recordings begun before were sent: `rest`).
pub const REST: u64 = 48;
/// Bytes of pipeline caches read at the start (0: a first start, or the driver changed).
pub static CACHE_READ: AtomicU64 = AtomicU64::new(0);
const CACHES_MAGIC: &[u8; 8] = b"SOTCPC32";

/// Several caches' data in one file: the magic, then each one's length (u64) and data. Anything else is no cache (one of an older
/// build, kept in one piece, is let go: it was full).
fn caches_split(b: &[u8]) -> Vec<&[u8]> {
    let mut out = vec![&b[0..0]; CACHES];
    if !b.starts_with(CACHES_MAGIC) {
        return out;
    }
    let mut at = 8;
    for o in out.iter_mut() {
        let Some(n) = b.get(at..at + 8).map(|x| u64::from_le_bytes(x.try_into().unwrap()) as usize) else { break };
        let Some(d) = b.get(at + 8..at + 8 + n) else { break };
        *o = d;
        at += 8 + n;
    }
    out
}

/// Whether the device is opened with a queue for compute work beside the first, and one for copies (`Caps::beside`); set before
/// `Gpu::open`.
pub static QUEUES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Where the compiled pipelines are kept (`binary`), and whether this program writes there (no two may); set before `Gpu::new`. None: not kept.
pub static BINARIES: Mutex<Option<(std::path::PathBuf, bool)>> = Mutex::new(None);
/// The device to take where there are several: a part of its name, set before `Gpu::open` (empty: the best one).
pub static DEVICE: Mutex<String> = Mutex::new(String::new());

// SAFETY: Vulkan's objects may be used from any thread; those that need one user at a time are behind locks.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// What libraries of other makers want of a device before it is opened (`Gpu::new`): given where it has it.
pub trait Extras {
    fn instance(&self) -> Vec<CString>;
    fn device(&self, i: vk::Instance, p: vk::PhysicalDevice) -> Vec<CString>;
    /// Structures of features by their type, alive as long as the library.
    fn features(&self, i: vk::Instance, p: vk::PhysicalDevice) -> Vec<(vk::StructureType, *const std::ffi::c_void)>;
    /// Around the one call that makes the device; `with`: the extensions it is made with, everybody's.
    fn making(&self, _with: &[&CStr], make: &mut dyn FnMut()) {
        make();
    }
    /// The device couldn't be made with what they ask for. Whether they ask for less from now on: then the same card is tried once more.
    fn less(&self, _why: &str) -> bool {
        false
    }
}
pub struct Raw<'a> {
    pub instance: &'a ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: &'a ash::Device,
}

/// The one function of `VK_EXT_external_memory_host`.
pub(crate) struct HostMemory {
    device: vk::Device,
    get: vk::PFN_vkGetMemoryHostPointerPropertiesEXT,
}
impl HostMemory {
    /// # Safety
    /// As the interface says.
    pub unsafe fn get_memory_host_pointer_properties(&self, kind: vk::ExternalMemoryHandleTypeFlags, p: *const std::ffi::c_void, out: &mut vk::MemoryHostPointerPropertiesEXT) -> Result<(), vk::Result> {
        unsafe { (self.get)(self.device, kind, p, out) }.result()
    }
}

pub(crate) enum Garbage {
    Image(vk::Image, Memory),
    View(vk::ImageView),
    /// Entries of the table.
    Slots(u32, u32),
    /// With its address.
    Buffer(vk::Buffer, Memory, u64),
    Pipeline(vk::Pipeline, Vec<std::sync::Arc<Part>>),
    Tree(vk::AccelerationStructureKHR),
    Swapchain(vk::SwapchainKHR, Vec<vk::Semaphore>),
    /// What frees itself as it is dropped (another maker's library's).
    Other(Box<dyn std::any::Any + Send>),
}

/// A structure with one switch, for extensions newer than the bindings.
#[repr(C)]
struct Switch {
    ty: i32,
    next: *mut std::ffi::c_void,
    on: u32,
}
impl Switch {
    fn new(ty: i32) -> Switch {
        Switch { ty, next: std::ptr::null_mut(), on: 0 }
    }
}

pub(crate) fn err<T>(what: &str, r: Result<T, vk::Result>) -> Result<T, String> {
    r.map_err(|e| format!("{what}: {e}"))
}

unsafe extern "system" fn on_message(sev: vk::DebugUtilsMessageSeverityFlagsEXT, _ty: vk::DebugUtilsMessageTypeFlagsEXT, d: *const vk::DebugUtilsMessengerCallbackDataEXT, _u: *mut std::ffi::c_void) -> vk::Bool32 {
    static SEEN: Mutex<Vec<(i32, u32)>> = Mutex::new(Vec::new());
    // SAFETY: the layer's message, valid during the call.
    let (id, text) = unsafe { ((*d).message_id_number, if (*d).p_message.is_null() { "".into() } else { CStr::from_ptr((*d).p_message).to_string_lossy() }) };
    let mut seen = SEEN.lock();
    let n = match seen.iter_mut().find(|x| x.0 == id) {
        Some(x) => {
            x.1 += 1;
            x.1
        }
        None => {
            seen.push((id, 1));
            1
        }
    };
    drop(seen);
    if n <= 3 {
        gpu_log!(if sev.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) { 2 } else { 1 }, "validation ({n}): {text}");
    }
    vk::FALSE
}

/// Extras this run does without (`GPU_WITHOUT=geometry,robust,...`), to try the fallbacks on a device that has them.
fn without(what: &str) -> bool {
    std::env::var("GPU_WITHOUT").is_ok_and(|v| v.split(',').any(|x| x.trim() == what))
}

/// What a device lacks of what every picture needs (nothing: it does).
unsafe fn lacks(instance: &ash::Instance, p: vk::PhysicalDevice) -> Vec<&'static str> {
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
    // SAFETY: asks a device of this instance's.
    unsafe { instance.get_physical_device_features2(p, &mut f2) };
    let f = f2.features;
    [
        ("dynamic rendering", f13.dynamic_rendering),
        ("synchronization2", f13.synchronization2),
        ("descriptor indexing", f12.descriptor_indexing),
        ("partially bound descriptors", f12.descriptor_binding_partially_bound),
        ("runtime descriptor arrays", f12.runtime_descriptor_array),
        ("updates after binding", f12.descriptor_binding_sampled_image_update_after_bind & f12.descriptor_binding_storage_image_update_after_bind & f12.descriptor_binding_update_unused_while_pending),
        ("addresses of buffers", f12.buffer_device_address),
        ("timeline semaphores", f12.timeline_semaphore),
        ("queries reset by the processor", f12.host_query_reset),
        ("independent blending", f.independent_blend),
        ("indirect draws that begin at any instance", f.draw_indirect_first_instance),
        ("the base instance in programs", f11.shader_draw_parameters),
        ("block-compressed textures", f.texture_compression_bc),
        ("writes to images of any format", f.shader_storage_image_write_without_format),
        ("reads of written images of any format", f.shader_storage_image_read_without_format),
        ("64-bit integers in shaders", f.shader_int64),
        ("clip distances", f.shader_clip_distance),
    ]
    .iter()
    .filter(|x| x.1 == vk::FALSE)
    .map(|x| x.0)
    .collect()
}

impl Gpu {
    /// Opens the best device. `cache`: the pipeline cache kept from earlier runs.
    pub fn new(cache: &[u8], validate: bool, extras: Option<&dyn Extras>) -> Result<&'static Gpu, String> {
        Gpu::open(&|| cache.to_vec(), !cache.is_empty(), validate, extras)
    }

    /// The same; `cache` is asked for only where it helps. `warm`: earlier runs compiled much of what this one will want.
    ///
    /// NVIDIA's driver keeps on the disk what it compiles, for this port in a folder of its own (`__GL_SHADER_DISK_CACHE_PATH`), and
    /// leaves what came from there out of the caches given to it: they were no help to a start (2026-12-22), and cost 0.6 GB of
    /// memory and a file as large written at each end. There the port keeps none (`GPU_CACHES=1`: it does).
    pub fn open(cache: &dyn Fn() -> Vec<u8>, warm: bool, validate: bool, extras: Option<&dyn Extras>) -> Result<&'static Gpu, String> {
        loop {
            // (Only where it was the device itself that couldn't be made: no other fault is theirs.)
            let asked = std::cell::Cell::new(false);
            match Gpu::open_with(cache, warm, validate, extras, &asked) {
                Err(e) if asked.get() && extras.is_some_and(|x| x.less(&e)) => gpu_log!(1, "{e}: the device is made with less"),
                r => return r,
            }
        }
    }

    /// `asked`: the driver was asked for the device.
    fn open_with(cache: &dyn Fn() -> Vec<u8>, warm: bool, validate: bool, extras: Option<&dyn Extras>, asked: &std::cell::Cell<bool>) -> Result<&'static Gpu, String> {
        // SAFETY: Vulkan's own rules, followed throughout this function.
        unsafe {
            let entry = ash::Entry::load().map_err(|e| format!("no Vulkan: {e}"))?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3).application_name(c"native").engine_name(c"native");
            let have: Vec<vk::ExtensionProperties> = entry.enumerate_instance_extension_properties(None).unwrap_or_default();
            let has = |n: &CStr| have.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
            let mut exts: Vec<*const c_char> = Vec::new();
            for n in [khr::surface::NAME, khr::win32_surface::NAME, khr::xlib_surface::NAME, khr::wayland_surface::NAME, ash::ext::metal_surface::NAME, ash::ext::swapchain_colorspace::NAME, khr::get_surface_capabilities2::NAME] {
                if has(n) {
                    exts.push(n.as_ptr());
                }
            }
            // (`GPU_LABELS=1`: the frame's passes and levels named for frame debuggers and Nsight's GPU Trace, without validation.)
            let labels = has(ash::ext::debug_utils::NAME) && (validate || std::env::var("GPU_LABELS").is_ok_and(|v| v != "0"));
            let debug = has(ash::ext::debug_utils::NAME) && validate;
            if labels {
                exts.push(ash::ext::debug_utils::NAME.as_ptr());
            }
            let more: Vec<CString> = extras.map(|e| e.instance()).unwrap_or_default();
            for e in &more {
                if has(e) && !exts.iter().any(|&p| CStr::from_ptr(p) == e.as_c_str()) {
                    exts.push(e.as_ptr());
                }
            }
            let mut flags = vk::InstanceCreateFlags::empty();
            if has(khr::portability_enumeration::NAME) {
                exts.push(khr::portability_enumeration::NAME.as_ptr());
                flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
            }
            let layer = c"VK_LAYER_KHRONOS_validation".as_ptr();
            let layers: Vec<*const c_char> = if validate && entry.enumerate_instance_layer_properties().unwrap_or_default().iter().any(|l| l.layer_name_as_c_str() == Ok(c"VK_LAYER_KHRONOS_validation")) { vec![layer] } else { vec![] };
            if validate {
                gpu_log!(1, "{}", if layers.is_empty() { "no validation layer found" } else { "Vulkan's own checks are on" });
            }
            // (Each step of this is told where it takes long: this part of the start took eleven seconds on a player's Arc, 2026-12-31.)
            let begun = std::time::Instant::now();
            let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&exts).enabled_layer_names(&layers).flags(flags), None).map_err(|e| format!("Vulkan instance: {e}"))?;
            let debug = if debug {
                let d = ash::ext::debug_utils::Instance::new(&entry, &instance);
                let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
                    .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE)
                    .pfn_user_callback(Some(on_message));
                d.create_debug_utils_messenger(&info, None).ok().map(|m| (d, m))
            } else {
                None
            };
            // The device: one that does Vulkan 1.3 with what the base path needs, the player's choice first (`DEVICE`), a discrete one before an integrated one.
            // (`GPU_OFFLINE=1`: AMD's driver told to go on without a card, which has no queues; it compiles as for one. `tools/amd.sh`, from another port
            // port.)
            let offline = std::env::var("GPU_OFFLINE").is_ok_and(|v| v == "1");
            let mut all: Vec<(u32, vk::PhysicalDevice, u32, String)> = Vec::new();
            kept_long("starting Vulkan", begun, String::new);
            let begun = std::time::Instant::now();
            let there = err("devices", instance.enumerate_physical_devices())?;
            kept_long("looking for graphics cards", begun, String::new);
            for p in there {
                let props = instance.get_physical_device_properties(p);
                let name = props.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
                if props.api_version < vk::API_VERSION_1_3 {
                    gpu_log!(0, "{name}: Vulkan {}.{} only", vk::api_version_major(props.api_version), vk::api_version_minor(props.api_version));
                    continue;
                }
                let fam = instance.get_physical_device_queue_family_properties(p).iter().position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE));
                let Some(fam) = fam.or(offline.then_some(0)) else { continue };
                let wanted = std::env::var("GPU_DEVICE").ok().or(Some(DEVICE.lock().clone())).is_some_and(|v| !v.trim().is_empty() && name.to_lowercase().contains(&v.trim().to_lowercase()));
                let score = match props.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
                    _ => 0,
                } + if wanted { 100 } else { 0 };
                all.push((score, p, fam as u32, name));
            }
            all.sort_by_key(|d| std::cmp::Reverse(d.0));
            let (mut chosen, mut why) = (None, "no graphics device with Vulkan 1.3".to_string());
            for (i, (_, p, fam, name)) in all.iter().enumerate() {
                let m = lacks(&instance, *p);
                if m.is_empty() {
                    chosen = Some((*p, *fam));
                    break;
                }
                let l = format!("{name} lacks: {}", m.join(", "));
                gpu_log!(1, "{l}");
                if i == 0 {
                    why = l;
                }
            }
            let (pdev, family) = chosen.ok_or(why)?;
            let dev_exts: Vec<vk::ExtensionProperties> = instance.enumerate_device_extension_properties(pdev).unwrap_or_default();
            let dhas = |n: &CStr| dev_exts.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
            let mut f_border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
            let mut f_robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
            let mut f_parts = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
            let mut f_dynamic = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
            let mut f_slopes = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
            let mut f_corners = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
            let mut f_trees = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
            let mut f_rays = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
            let mut f_meet = Switch::new(1000434000); // VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR
            let mut f_layout = Switch::new(1000527000); // VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
            if dhas(ash::ext::robustness2::NAME) {
                f2 = f2.push_next(&mut f_robust);
            }
            if dhas(ash::ext::custom_border_color::NAME) {
                f2 = f2.push_next(&mut f_border);
            }
            let parts = dhas(ash::ext::graphics_pipeline_library::NAME) && dhas(khr::pipeline_library::NAME) && !without("parts");
            if parts {
                f2 = f2.push_next(&mut f_parts);
            }
            let dynamic = dhas(ash::ext::extended_dynamic_state3::NAME) && !without("dynamic");
            if dynamic {
                f2 = f2.push_next(&mut f_dynamic);
            }
            // (Taken by the upscalers' programs where it is there; the same structure under its first name.)
            const SLOPES: &CStr = c"VK_KHR_compute_shader_derivatives";
            // (Presents with numbers, waiting for one until it is shown, Reflex: `latency`.)
            let mut f_ids = vk::PhysicalDevicePresentIdFeaturesKHR::default();
            let mut f_waits = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
            let ids = dhas(khr::present_id::NAME) && !without("present_id");
            if ids {
                f2 = f2.push_next(&mut f_ids);
            }
            let waits = ids && dhas(khr::present_wait::NAME) && !without("present_wait");
            if waits {
                f2 = f2.push_next(&mut f_waits);
            }
            // (AMD's Anti-Lag 2: `anti_lag`.)
            let mut f_lag = anti_lag::Features::new(false);
            let lag = dhas(anti_lag::NAME) && !without("anti_lag");
            if lag {
                f2 = f2.push_next(&mut f_lag);
            }
            let slopes = dhas(SLOPES);
            if slopes {
                f2 = f2.push_next(&mut f_slopes);
            }
            const RAYS: [&CStr; 3] = [khr::acceleration_structure::NAME, khr::ray_query::NAME, khr::deferred_host_operations::NAME];
            let rays = RAYS.iter().all(|n| dhas(n)) && !without("rays");
            if rays {
                f2 = f2.push_next(&mut f_trees).push_next(&mut f_rays);
            }
            let corners = dhas(khr::fragment_shader_barycentric::NAME) && !without("corners");
            if corners {
                f2 = f2.push_next(&mut f_corners);
            }
            const MEET: &CStr = c"VK_KHR_shader_maximal_reconvergence";
            const LAYOUT: &CStr = c"VK_KHR_unified_image_layouts";
            let (meet, layout) = (dhas(MEET) && !without("reconverge"), dhas(LAYOUT) && !without("layout"));
            // (`GPU_COLD=1` or 2 tries a first start: nothing kept is used. `GPU_BINARIES=0`: the driver's own cache alone, to compare.)
            let keep = dhas(binary::NAME)
                && dhas(khr::maintenance5::NAME)
                && BINARIES.lock().is_some()
                && !std::env::var("GPU_BINARIES").is_ok_and(|v| v == "0")
                && !std::env::var("GPU_COLD").is_ok_and(|v| v == "1" || v == "2");
            let (mut f_binary, mut f_m5) = (Switch::new(binary::FEATURES), Switch::new(1000470000));
            // (Commands the device makes itself: only with `GPU_GENERATED=1`, a trial. On NVIDIA they cost the plain about a
            // millisecond more than they save, made inside each pass, and two lists in one pass lost the device, 2026-12-23.)
            let generating = dhas(generated::NAME) && dhas(khr::maintenance5::NAME) && std::env::var("GPU_GENERATED").is_ok_and(|v| v == "1");
            let mut f_gen = generated::Features::new(false);
            // (Structures this version of the bindings doesn't know: put in front of the chain by hand.)
            let mut chain = f2.p_next;
            if meet {
                f_meet.next = chain;
                chain = &raw mut f_meet as *mut _;
            }
            if layout {
                f_layout.next = chain;
                chain = &raw mut f_layout as *mut _;
            }
            if keep {
                f_binary.next = chain;
                chain = &raw mut f_binary as *mut _;
            }
            if generating {
                f_gen.next = chain;
                chain = &raw mut f_gen as *mut _;
            }
            if keep || generating {
                f_m5.next = chain;
                chain = &raw mut f_m5 as *mut _;
            }
            f2.p_next = chain;
            instance.get_physical_device_features2(pdev, &mut f2);
            let f = f2.features;
            let mut p_float = vk::PhysicalDeviceFloatControlsProperties::default();
            let mut p_driver = vk::PhysicalDeviceDriverProperties::default();
            let mut p_parts = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
            let mut p_host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut p_lanes = vk::PhysicalDeviceSubgroupProperties::default();
            let mut p_sizes = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut p_index = vk::PhysicalDeviceDescriptorIndexingProperties::default();
            let mut p_id = vk::PhysicalDeviceIDProperties::default();
            let mut p_trees = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p_float).push_next(&mut p_driver).push_next(&mut p_lanes).push_next(&mut p_sizes).push_next(&mut p_index).push_next(&mut p_id);
            let host = dhas(ash::ext::external_memory_host::NAME) && !without("import");
            if host {
                p2 = p2.push_next(&mut p_host);
            }
            if rays {
                p2 = p2.push_next(&mut p_trees);
            }
            if parts {
                p2 = p2.push_next(&mut p_parts);
            }
            let mut p_gen = generated::Properties::new();
            if generating {
                p_gen.next = p2.p_next;
                p2.p_next = &raw mut p_gen as *mut _;
            }
            instance.get_physical_device_properties2(pdev, &mut p2);
            let (limits, vendor) = (p2.properties.limits, p2.properties.vendor_id);
            // (Which driver and card what is compiled belongs to: `binary`.)
            let identity = [&vendor.to_le_bytes()[..], &p2.properties.device_id.to_le_bytes(), &p2.properties.driver_version.to_le_bytes(), &p2.properties.pipeline_cache_uuid].concat();
            let sparse = f.sparse_binding != 0 && f.sparse_residency_buffer != 0 && p2.properties.sparse_properties.residency_non_resident_strict != 0 && !without("sparse");
            // (`GPU_ZEROS=1` or `0`: with them or without, to try it.)
            let aliased = sparse && f.sparse_residency_aliased != 0 && std::env::var("GPU_ZEROS").map_or(vendor != 0x10DE, |v| v == "1");
            let name = p2.properties.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
            let mem_props = instance.get_physical_device_memory_properties(pdev);
            let direct = mem_props.memory_types_as_slice().iter().filter(|t| t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE)).map(|t| mem_props.memory_heaps[t.heap_index as usize].size).max().unwrap_or(0);
            // (The device's clock read with the processor's, under its new name or its old one.)
            let clock_name = [khr::calibrated_timestamps::NAME, ash::ext::calibrated_timestamps::NAME].into_iter().find(|n| dhas(n)).filter(|_| !without("clocks"));
            let clock_name = clock_name.filter(|n| {
                let domains = if *n == khr::calibrated_timestamps::NAME {
                    khr::calibrated_timestamps::Instance::new(&entry, &instance).get_physical_device_calibrateable_time_domains(pdev)
                } else {
                    ash::ext::calibrated_timestamps::Instance::new(&entry, &instance).get_physical_device_calibrateable_time_domains(pdev)
                };
                domains.unwrap_or_default().contains(&vk::TimeDomainKHR::DEVICE)
            });
            let ids = ids && f_ids.present_id != 0;
            let waits = ids && waits && f_waits.present_wait != 0;
            let reflex = ids && dhas(ash::nv::low_latency2::NAME) && !without("reflex");
            let robust = f_robust.robust_buffer_access2 != 0 && f_robust.null_descriptor != 0 && !without("robust");
            let caps = Caps {
                driver: format!("{} {}", p_driver.driver_name_as_c_str().unwrap_or(c"?").to_string_lossy(), p_driver.driver_info_as_c_str().unwrap_or(c"?").to_string_lossy()),
                name,
                dual_source: f.dual_src_blend != 0 && !without("dual_source"),
                wide_fill: f.fill_mode_non_solid != 0,
                anisotropy: if f.sampler_anisotropy != 0 { limits.max_sampler_anisotropy } else { 1.0 },
                storage_read_any: f.shader_storage_image_read_without_format != 0,
                flush_denormals: p_float.shader_denorm_flush_to_zero_float32 != 0,
                keeps_nan: p_float.shader_signed_zero_inf_nan_preserve_float32 != 0 && !without("nan"),
                quads: p_lanes.supported_operations.contains(vk::SubgroupFeatureFlags::QUAD) && p_lanes.supported_stages.contains(vk::ShaderStageFlags::FRAGMENT) && !without("quads"),
                custom_border: f_border.custom_border_color_without_format != 0 && f_border.custom_border_colors != 0 && !without("border"),
                robust,
                uniform_align: limits.min_uniform_buffer_offset_alignment.max(16),
                storage_align: limits.min_storage_buffer_offset_alignment.max(16),
                direct_memory: if without("direct") { 0 } else { direct },
                video_memory: mem_props.memory_heaps_as_slice().iter().filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|h| h.size).max().unwrap_or(0),
                number: (p_id.device_luid_valid != 0).then_some(p_id.device_luid),
                discrete: instance.get_physical_device_properties(pdev).device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
                timestamps_ns: limits.timestamp_period as f64,
                exact_samples: f.occlusion_query_precise != 0,
                numbers: f.pipeline_statistics_query != 0 && std::env::var_os("GPU_NUMBERS").is_some(),
                parts: parts && f_parts.graphics_pipeline_library != 0 && p_parts.graphics_pipeline_library_fast_linking != 0 && p_parts.graphics_pipeline_library_independent_interpolation_decoration != 0,
                dynamic_clamp: dynamic && f_dynamic.extended_dynamic_state3_depth_clamp_enable != 0 && f.depth_clamp != 0,
                barycentric: f_corners.fragment_shader_barycentric != 0,
                corner_stage: f_corners.fragment_shader_barycentric == 0 && f.geometry_shader != 0,
                lanes: if f13.subgroup_size_control != 0 && p_sizes.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE) { (p_sizes.min_subgroup_size, p_sizes.max_subgroup_size) } else { (p_lanes.subgroup_size, p_lanes.subgroup_size) },
                usual_lanes: p_lanes.subgroup_size,
                reconverge: f_meet.on != 0,
                group_memory: limits.max_compute_shared_memory_size,
                import: if host { p_host.min_imported_host_pointer_alignment } else { 0 },
                one_layout: f_layout.on != 0,
                beside: false,
                ids,
                present_wait: waits,
                reflex,
                anti_lag: lag && f_lag.anti_lag != 0 || anti_lag::pretended(),
                budget: dhas(ash::ext::memory_budget::NAME) && !without("budget"),
                exclusive: has(khr::get_surface_capabilities2::NAME) && dhas(ash::ext::full_screen_exclusive::NAME) && !without("exclusive"),
                clocks: clock_name.is_some(),
                generated: generating && f_gen.generated != 0 && f_m5.on != 0 && p_gen.enough(),
                stores: f.vertex_pipeline_stores_and_atomics != 0 && f.fragment_stores_and_atomics != 0,
                // (Intel's: `swapchain`.)
                window_by_card: vendor == 0x8086,
                rays: rays && f_trees.acceleration_structure != 0 && f_rays.ray_query != 0,
                scratch_align: (p_trees.min_acceleration_structure_scratch_offset_alignment as u64).max(16),
            };
            let mut want = vk::PhysicalDeviceFeatures {
                sparse_binding: sparse as u32,
                sparse_residency_buffer: sparse as u32,
                sparse_residency_aliased: aliased as u32,
                draw_indirect_first_instance: f.draw_indirect_first_instance,
                robust_buffer_access: f.robust_buffer_access,
                image_cube_array: f.image_cube_array,
                independent_blend: 1,
                geometry_shader: caps.corner_stage as u32,
                dual_src_blend: f.dual_src_blend,
                multi_draw_indirect: f.multi_draw_indirect,
                depth_clamp: f.depth_clamp,
                depth_bias_clamp: f.depth_bias_clamp,
                fill_mode_non_solid: f.fill_mode_non_solid,
                depth_bounds: f.depth_bounds,
                sampler_anisotropy: f.sampler_anisotropy,
                texture_compression_bc: 1,
                occlusion_query_precise: f.occlusion_query_precise,
                pipeline_statistics_query: caps.numbers as u32,
                vertex_pipeline_stores_and_atomics: f.vertex_pipeline_stores_and_atomics,
                fragment_stores_and_atomics: f.fragment_stores_and_atomics,
                shader_image_gather_extended: f.shader_image_gather_extended,
                shader_storage_image_read_without_format: f.shader_storage_image_read_without_format,
                shader_storage_image_write_without_format: 1,
                shader_clip_distance: 1,
                shader_int64: 1,
                shader_int16: f.shader_int16,
                ..Default::default()
            };
            let mut w13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true).maintenance4(f13.maintenance4 != 0).subgroup_size_control(f13.subgroup_size_control != 0).compute_full_subgroups(f13.compute_full_subgroups != 0).shader_demote_to_helper_invocation(f13.shader_demote_to_helper_invocation != 0);
            let mut w12 = vk::PhysicalDeviceVulkan12Features::default()
                .descriptor_indexing(true)
                .descriptor_binding_partially_bound(true)
                .descriptor_binding_update_unused_while_pending(true)
                .buffer_device_address(true)
                .descriptor_binding_sampled_image_update_after_bind(true)
                .descriptor_binding_storage_image_update_after_bind(true)
                .runtime_descriptor_array(true)
                .shader_sampled_image_array_non_uniform_indexing(f12.shader_sampled_image_array_non_uniform_indexing != 0)
                .shader_storage_image_array_non_uniform_indexing(f12.shader_storage_image_array_non_uniform_indexing != 0)
                .timeline_semaphore(true)
                .host_query_reset(true)
                .shader_output_layer(f12.shader_output_layer != 0)
                .draw_indirect_count(f12.draw_indirect_count != 0)
                .sampler_filter_minmax(false);
            let mut w11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(f11.shader_draw_parameters != 0);
            let mut w_robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default().robust_buffer_access2(robust).null_descriptor(robust).robust_image_access2(robust && f_robust.robust_image_access2 != 0);
            let mut w_border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default().custom_border_colors(caps.custom_border).custom_border_color_without_format(caps.custom_border);
            let mut w_dynamic = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default().extended_dynamic_state3_depth_clamp_enable(true);
            let mut w_parts = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default().graphics_pipeline_library(true);
            let mut names: Vec<*const c_char> = vec![];
            for n in [khr::swapchain::NAME, c"VK_KHR_portability_subset"] {
                if dhas(n) {
                    names.push(n.as_ptr());
                }
            }
            let mut w_mutable = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default().mutable_descriptor_type(true);
            // (Structures of yes and no: where asked for and offered, taken. `at` and `n`: the first one's offset and how many.)
            let join = |to: *mut u8, from: *const u8, have: *const u8, at: usize, n: usize| {
                for o in (0..n).map(|i| at + 4 * i) {
                    if std::ptr::read_unaligned(from.add(o) as *const u32) != 0 && std::ptr::read_unaligned(have.add(o) as *const u32) != 0 {
                        std::ptr::write_unaligned(to.add(o) as *mut u32, 1);
                    }
                }
            };
            for (ty, p) in extras.map(|e| e.features(instance.handle(), pdev)).unwrap_or_default() {
                let n = |size: usize| (size - 16) / 4;
                match ty {
                    vk::StructureType::PHYSICAL_DEVICE_FEATURES_2 => join(&raw mut want as *mut u8, (p as *const u8).add(16), &raw const f as *const u8, 0, std::mem::size_of::<vk::PhysicalDeviceFeatures>() / 4),
                    vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => join(&raw mut w12 as *mut u8, p as *const u8, &raw const f12 as *const u8, 16, n(std::mem::size_of::<vk::PhysicalDeviceVulkan12Features>())),
                    vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES => join(&raw mut w13 as *mut u8, p as *const u8, &raw const f13 as *const u8, 16, n(std::mem::size_of::<vk::PhysicalDeviceVulkan13Features>())),
                    _ => {}
                }
            }
            let prio = [1.0f32; 2];
            // (Another family that computes: work there goes on beside the drawing. And one that only copies. Only where asked for,
            // `QUEUES`: every family in use has to share every image, which other makers' cards may pay for.)
            let all = instance.get_physical_device_queue_family_properties(pdev);
            let of = |yes: vk::QueueFlags, no: vk::QueueFlags| all.iter().position(|q| q.queue_flags.contains(yes) && !q.queue_flags.intersects(no) && q.timestamp_valid_bits > 0).map(|f| f as u32);
            // (Or a second queue of the drawing's own family, `GPU_BESIDE=drawing`: on this card the family for compute work alone began each piece late and ran it
            // slowly, found by another port.)
            let second = all.get(family as usize).is_some_and(|q| q.queue_count >= 2) && std::env::var("GPU_BESIDE").is_ok_and(|v| v == "drawing");
            let beside = if second { Some(family) } else { of(vk::QueueFlags::COMPUTE, vk::QueueFlags::GRAPHICS) }.filter(|_| QUEUES.load(Relaxed) && !without("beside"));
            let copies = beside.and_then(|_| of(vk::QueueFlags::TRANSFER, vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)).filter(|_| !without("copies"));
            let sharing: Vec<u32> = [Some(family), beside.filter(|f| *f != family), copies].into_iter().flatten().collect();
            let two = beside == Some(family);
            // (What stands behind buffers with empty parts is changed on a queue of its own where there is one, the plainest: on the drawing's it waits for the drawing. It touches nothing the
            // buffers hold, so its family needn't share them.)
            let binds = |q: &vk::QueueFamilyProperties| q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS);
            let binder = all.iter().enumerate().filter(|(i, q)| sparse && binds(q) && !sharing.contains(&(*i as u32))).min_by_key(|x| x.1.queue_flags.as_raw().count_ones()).map(|x| x.0 as u32);
            let mut queues: Vec<_> = sharing.iter().map(|&f| vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&prio[..1 + (two && f == family) as usize])).collect();
            queues.extend(binder.map(|f| vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&prio[..1])));
            let mut info = vk::DeviceCreateInfo::default().queue_create_infos(if offline { &[] } else { &queues }).enabled_features(&want).push_next(&mut w11).push_next(&mut w12).push_next(&mut w13);
            if robust {
                names.push(ash::ext::robustness2::NAME.as_ptr());
                info = info.push_next(&mut w_robust);
            }
            if caps.parts {
                names.extend([khr::pipeline_library::NAME.as_ptr(), ash::ext::graphics_pipeline_library::NAME.as_ptr()]);
                info = info.push_next(&mut w_parts);
            }
            if caps.dynamic_clamp {
                names.push(ash::ext::extended_dynamic_state3::NAME.as_ptr());
                info = info.push_next(&mut w_dynamic);
            }
            let mut w_slopes = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default().compute_derivative_group_quads(f_slopes.compute_derivative_group_quads != 0).compute_derivative_group_linear(f_slopes.compute_derivative_group_linear != 0);
            if slopes {
                names.push(SLOPES.as_ptr());
                info = info.push_next(&mut w_slopes);
            }
            let mut w_trees = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
            let mut w_rays = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
            if caps.rays {
                names.extend(RAYS.map(|n| n.as_ptr()));
                info = info.push_next(&mut w_trees).push_next(&mut w_rays);
            }
            let mut w_corners = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default().fragment_shader_barycentric(true);
            if caps.barycentric {
                names.push(khr::fragment_shader_barycentric::NAME.as_ptr());
                info = info.push_next(&mut w_corners);
            }
            if host {
                names.push(ash::ext::external_memory_host::NAME.as_ptr());
            }
            let (mut w_meet, mut w_layout) = (Switch::new(1000434000), Switch::new(1000527000));
            let (mut w_binary, mut w_m5) = (Switch::new(binary::FEATURES), Switch::new(1000470000));
            let keep = keep && f_binary.on != 0 && f_m5.on != 0;
            for (on, name, w) in [(caps.reconverge, MEET, &mut w_meet), (caps.one_layout, LAYOUT, &mut w_layout), (keep || caps.generated, khr::maintenance5::NAME, &mut w_m5), (keep, binary::NAME, &mut w_binary)] {
                if on {
                    names.push(name.as_ptr());
                    w.on = 1;
                    w.next = info.p_next as *mut _;
                    info.p_next = w as *const Switch as *const _;
                }
            }
            let mut w_gen = generated::Features::new(true);
            if caps.generated {
                names.push(generated::NAME.as_ptr());
                w_gen.next = info.p_next as *mut _;
                info.p_next = &raw const w_gen as *const _;
            }
            if caps.custom_border {
                names.push(ash::ext::custom_border_color::NAME.as_ptr());
                info = info.push_next(&mut w_border);
            }
            // (Why it was lost, should it be.)
            let mut w_ids = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
            let mut w_waits = vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true);
            if caps.ids {
                names.push(khr::present_id::NAME.as_ptr());
                info = info.push_next(&mut w_ids);
            }
            if caps.present_wait {
                names.push(khr::present_wait::NAME.as_ptr());
                info = info.push_next(&mut w_waits);
            }
            if caps.reflex {
                names.push(ash::nv::low_latency2::NAME.as_ptr());
            }
            let mut w_lag = anti_lag::Features::new(true);
            if caps.anti_lag && !anti_lag::pretended() {
                names.push(anti_lag::NAME.as_ptr());
                info = info.push_next(&mut w_lag);
            }
            if caps.exclusive {
                names.push(ash::ext::full_screen_exclusive::NAME.as_ptr());
            }
            if caps.budget {
                names.push(ash::ext::memory_budget::NAME.as_ptr());
            }
            if let Some(n) = clock_name {
                names.push(n.as_ptr());
            }
            let faults = dhas(ash::ext::device_fault::NAME);
            let mut w_fault = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
            if faults {
                names.push(ash::ext::device_fault::NAME.as_ptr());
                info = info.push_next(&mut w_fault);
            }
            // (What the vendors' libraries ask for beyond that, where the device has it.)
            let more: Vec<CString> = extras.map(|e| e.device(instance.handle(), pdev)).unwrap_or_default();
            for e in &more {
                if dhas(e) && !names.iter().any(|&p| CStr::from_ptr(p) == e.as_c_str()) {
                    names.push(e.as_ptr());
                }
            }
            if names.iter().any(|&p| CStr::from_ptr(p) == ash::ext::mutable_descriptor_type::NAME) {
                info = info.push_next(&mut w_mutable);
            }
            let info = info.enabled_extension_names(&names);
            asked.set(true);
            let mut made = None;
            let mut make = || {
                let begun = std::time::Instant::now();
                made = Some(instance.create_device(pdev, &info, None));
                kept_long("making the graphics device", begun, String::new);
            };
            match extras {
                Some(x) => x.making(&names.iter().map(|&p| CStr::from_ptr(p)).collect::<Vec<_>>(), &mut make),
                None => make(),
            }
            let dev = match made {
                Some(Ok(d)) => d,
                r => {
                    // (What a driver that said no left behind may still be looked at, by it or by another program's layer: Vulkan stays loaded.)
                    std::mem::forget(entry.clone());
                    return Err(r.and_then(Result::err).map_or("device: it wasn't asked for".into(), |e| format!("device: {e}")));
                }
            };
            asked.set(false);
            let families = [family, beside.unwrap_or(family), copies.unwrap_or(family)];
            let mut queue = families.map(|f| if offline { vk::Queue::null() } else { dev.get_device_queue(f, 0) });
            if two {
                queue[1] = dev.get_device_queue(family, 1);
            }
            let binaries = if keep { binary::Binaries::new(&instance, &dev, BINARIES.lock().clone(), &identity) } else { None };
            let guard = crate::guard::Guard::new(BINARIES.lock().clone().filter(|b| b.1).map(|b| b.0), &caps.driver.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '-' }).collect::<String>());
            if let Some(b) = &binaries {
                let (n, bytes) = b.held();
                gpu_log!(0, "compiled pipelines kept by the port: {n} ({} MiB)", bytes >> 20);
            }
            let fault = fault::Fault::new(&instance, &dev, faults);
            let timeline = || {
                let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
                err("timeline", dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None))
            };
            let timelines = [timeline()?, timeline()?, timeline()?];
            let table = resources::Table::new(&dev, p_index.max_descriptor_set_update_after_bind_sampled_images.min(p_index.max_descriptor_set_update_after_bind_storage_images).min(p_index.max_per_stage_descriptor_update_after_bind_storage_images).min(p_index.max_per_stage_descriptor_update_after_bind_sampled_images))?;
            let queries = query::Queries::new(&dev, caps.rays)?;
            let sets = [table.layout];
            let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).size(128)];
            let layout = err("pipeline layout", dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&pc), None))?;
            let mut caps = caps;
            caps.beside = beside.is_some();
            let made_gen = if caps.generated {
                match generated::Generated::new(&instance, &dev, layout, p_gen.max_pipelines) {
                    Ok(g) => Some(g),
                    Err(e) => {
                        gpu_log!(1, "commands made by the device itself: {e}; drawn without");
                        caps.generated = false;
                        None
                    }
                }
            } else {
                None
            };
            let mut caches = Vec::new();
            let mut read = 0;
            let own = vendor == 0x10DE && std::env::var_os("__GL_SHADER_DISK_CACHE_PATH").is_some() && !std::env::var("GPU_CACHES").is_ok_and(|v| v == "1");
            let cache = if own { Vec::new() } else { cache() };
            if own {
                read = warm as usize;
            }
            for d in caches_split(&cache).into_iter().filter(|_| !own) {
                caches.push(match dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(d), None) {
                    Ok(c) => {
                        read += d.len();
                        c
                    }
                    Err(e) => {
                        gpu_log!(1, "pipeline cache: {} MiB refused ({e}), starting empty", d.len() >> 20);
                        err("pipeline cache", dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None))?
                    }
                });
            }
            if own {
                gpu_log!(0, "pipeline caches: the driver's own, in {:?}", std::env::var_os("__GL_SHADER_DISK_CACHE_PATH").unwrap_or_default());
            } else {
                gpu_log!(0, "pipeline caches: {} MiB read in {CACHES}", read >> 20);
            }
            CACHE_READ.store(read as u64, Relaxed);
            gpu_log!(0, "{} ({}), {} MiB, {} MiB written directly", caps.name, caps.driver, caps.video_memory >> 20, caps.direct_memory >> 20);
            let yes = |b: bool| if b { "yes" } else { "no" };
            gpu_log!(0, "numbered presents {}, waiting until shown {}, Reflex {}, Anti-Lag 2 {}, the device's clock {}", yes(caps.ids), yes(caps.present_wait), yes(caps.reflex), yes(caps.anti_lag), yes(caps.clocks));
            // (What decides which way a card is served: for reports from cards nobody here has.)
            let corners = if caps.barycentric { "the card's" } else if caps.corner_stage { "by a stage" } else { "none" };
            gpu_log!(0, "a triangle's corners {corners}, pipelines joined {}, lanes {} to {} ({} usually), brought together {}, empty descriptors {}, buffers with empty parts {}, rays {}", yes(caps.parts), caps.lanes.0, caps.lanes.1, caps.usual_lanes, yes(caps.reconverge), yes(caps.robust), yes(sparse), yes(caps.rays));
            let lag = if anti_lag::pretended() { Some(anti_lag::stand_in as anti_lag::Update) } else { instance.get_device_proc_addr(dev.handle(), c"vkAntiLagUpdateAMD".as_ptr()).map(|f| std::mem::transmute::<unsafe extern "system" fn(), anti_lag::Update>(f)) };
            let clocks = clock_name.map(|n| if n == khr::calibrated_timestamps::NAME { latency::Clocks::Khr(khr::calibrated_timestamps::Device::new(&instance, &dev)) } else { latency::Clocks::Ext(ash::ext::calibrated_timestamps::Device::new(&instance, &dev)) });
            let dev_queue = { let dev = dev.clone(); move |f| dev.get_device_queue(f, 0) };
            let g: &'static Gpu = Box::leak(Box::new(Gpu {
                waits: caps.present_wait.then(|| khr::present_wait::Device::new(&instance, &dev)),
                latency: caps.reflex.then(|| ash::nv::low_latency2::Device::new(&instance, &dev)),
                anti_lag: lag.filter(|_| caps.anti_lag),
                clocks,
                calibration: Mutex::new(None),
                swap_calls: Mutex::new(()),
                frame: AtomicU64::new(0),
                screen: AtomicBool::new(false),
                swap: khr::swapchain::Device::new(&instance, &dev),
                trees: khr::acceleration_structure::Device::new(&instance, &dev),
                host_memory: if host { instance.get_device_proc_addr(dev.handle(), c"vkGetMemoryHostPointerPropertiesEXT".as_ptr()).map(|f| HostMemory { device: dev.handle(), get: std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetMemoryHostPointerPropertiesEXT>(f) }) } else { None },
                dynamic: ash::ext::extended_dynamic_state3::Device::new(&instance, &dev),
                surface: khr::surface::Instance::new(&entry, &instance),
                debug_dev: labels.then(|| ash::ext::debug_utils::Device::new(&instance, &dev)),
                debug,
                memory: memory::Allocator::new(mem_props, true, caps.direct_memory, caps.budget.then(|| (instance.clone(), pdev))),
                _entry: entry,
                instance,
                pdev,
                dev,
                queue: Mutex::new(queue),
                family,
                families,
                sharing,
                caps,
                table,
                layout,
                caches,
                queries,
                timelines,
                open: Mutex::default(),
                submitted: AtomicU64::new(0),
                finished: AtomicU64::new(0),
                garbage: rest::Rest::new(),
                free_commands: Mutex::new(Vec::new()),
                ready_commands: Mutex::new(Vec::new()),
                clean: (Mutex::new(false), Condvar::new()),
                fault,
                sparse,
                aliased: aliased && !offline,
                zeros: std::sync::OnceLock::new(),
                binder: binder.filter(|_| !offline).map(|f| Mutex::new(dev_queue(f))),
                spreads: Mutex::default(),
                binaries,
                guard,
                generated: made_gen,
            }));
            std::thread::Builder::new().name("cleaner".into()).spawn(move || g.cleaner()).map_err(|e| e.to_string())?;
            if !offline {
                std::thread::spawn(move || g.memory.make_ready(&g.dev));
            }
            // (`GPU_BESIDE_OURS=MIB`: said whenever the driver took so much more of the card, or less, for itself.)
            if let Some(step) = std::env::var("GPU_BESIDE_OURS").ok().and_then(|v| v.parse::<i64>().ok()) {
                std::thread::spawn(move || {
                    let mut last = 0;
                    loop {
                        // (Asked twice: a block of ours may be on its way.)
                        if let Some(a) = g.memory.beside().map(|b| b >> 20).filter(|b| (b - last).abs() >= step) {
                            std::thread::sleep(std::time::Duration::from_millis(3));
                            if let Some(b) = g.memory.beside().map(|b| b >> 20).filter(|b| (b - a).abs() < step) {
                                gpu_log!(0, "beside our own things {b} MiB of the card are taken (before: {last}); {} pipelines made so far", pipeline::MADE.iter().map(|m| m.load(Relaxed)).sum::<u64>() / 2);
                                last = b;
                            }
                        }
                        std::thread::sleep(std::time::Duration::from_millis(4));
                    }
                });
            }
            Ok(g)
        }
    }

    /// Graphics pipelines and parts made under 5 ms (found in a cache) and over (compiled), and their microseconds.
    pub fn pipelines_made(&self) -> [u64; 4] {
        pipeline::MADE.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
    }
    /// By kind: whole, vertex input, before the rasterizer, pixel program, targets and blending; found and compiled each.
    pub fn pipelines_by_kind(&self) -> [u64; 10] {
        pipeline::KINDS.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Pipelines made from binaries the port kept, compiled and kept, compiled and not kept (`binary`); None without them.
    pub fn binaries(&self) -> Option<[u64; 3]> {
        self.binaries.as_ref().map(|b| b.counts.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)))
    }

    /// Kept pipelines the driver refused for good, and those it took when it was asked again a moment later.
    pub fn binaries_refused(&self) -> [u32; 2] {
        self.binaries.as_ref().map_or([0; 2], |b| b.refusals())
    }
    /// The program ends as it should: what is being compiled now is no sign of a crash.
    pub fn ended(&self) {
        self.guard.ended();
    }
    /// Programs are translated by this version from now on, and: all of it that is wanted has been asked for (how many pipelines of older ones went).
    pub fn binaries_from(&self, version: u64) {
        if let Some(b) = &self.binaries {
            b.version(version);
        }
    }
    pub fn binaries_settled(&self) -> usize {
        self.binaries.as_ref().map_or(0, |b| b.settled())
    }

    /// The device as the vendors' libraries want it; for nothing else.
    pub fn raw(&self) -> Raw<'_> {
        Raw { instance: &self.instance, physical: self.pdev, device: &self.dev }
    }

    /// The pipeline cache of a shard (none where the port keeps none, `caches`).
    pub(crate) fn cache(&self, shard: usize) -> vk::PipelineCache {
        self.caches.get(shard).copied().unwrap_or_default()
    }

    /// The pipeline cache, to keep for the next run (nothing where the port keeps none).
    pub fn cache_data(&self) -> Vec<u8> {
        if self.caches.is_empty() {
            return Vec::new();
        }
        let mut out = CACHES_MAGIC.to_vec();
        for &c in &self.caches {
            // SAFETY: the device's own cache. (Intel's driver faulted here on a player's PC as programs were still being compiled into it, 2026-12-30: then it isn't kept.)
            let d = crate::guard::call(|| unsafe { self.dev.get_pipeline_cache_data(c) }).and_then(|r| r.ok()).unwrap_or_default();
            out.extend_from_slice(&(d.len() as u64).to_le_bytes());
            out.extend_from_slice(&d);
        }
        out
    }

    /// The PC's memory taken for the card's use (`Memory::of_pc`).
    pub fn pc_memory_of(&self) -> [u64; 5] {
        self.memory.of_pc()
    }

    /// How many pieces of memory the driver has given, and the most at a time.
    pub fn blocks(&self) -> [usize; 2] {
        self.memory.blocks()
    }

    /// Who has the card's memory (`Memory::who`).
    pub fn who(&self, card: bool) -> Vec<(String, u64, u64)> {
        self.memory.who(card)
    }

    /// Bytes of video memory our own things take: blocks of those that stay, what of them is used, and the same for images that come and go (`usage::PASSING`).
    pub fn video_memory_of(&self) -> [u64; 4] {
        self.memory.of_device()
    }

    /// Bytes of video memory the system grants this program now, and how many it uses, as the system counts them; None where it doesn't say.
    pub fn video_memory(&self) -> Option<[u64; 2]> {
        self.memory.card_budget().map(|(granted, used)| [granted, used])
    }

    /// Bytes the system counts of the card's memory for this program beyond our own blocks: what the driver takes for itself.
    pub fn beside(&self) -> Option<i64> {
        self.memory.beside()
    }
    /// (`GPU_BESIDE_OURS=MIB`) `what` was just made: said if the driver took so much more of the card for itself meanwhile. With one thread making things (`GNM_HELPERS=1`) that names who
    /// needs it.
    pub fn told_beside(&self, what: impl Fn() -> String) {
        static STEP: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
        static LAST: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
        let step = *STEP.get_or_init(|| std::env::var("GPU_BESIDE_OURS").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
        if step == 0 {
            return;
        }
        let Some(b) = self.memory.beside().map(|b| b >> 20) else { return };
        let last = LAST.swap(b, Relaxed);
        if b >= last + step {
            gpu_log!(0, "beside our own things {b} MiB of the card are taken after {} (before: {last})", what());
        }
    }

    /// The number the next submission gets.
    pub fn next_submission(&self) -> u64 {
        self.submitted.load(Acquire) + 1
    }

    /// The last submission that is finished with all before it, whichever queue they went to.
    pub fn finished(&self) -> u64 {
        // (Every submission up to this one is among the open ones, or finished.)
        let mut v = self.submitted.load(Acquire);
        let mut open = self.open.lock();
        for (l, &s) in open.iter_mut().zip(&self.timelines) {
            if l.is_empty() {
                continue;
            }
            // SAFETY: the device's own semaphore.
            let done = unsafe { self.dev.get_semaphore_counter_value(s) }.unwrap_or_else(|e| {
                if e == vk::Result::ERROR_DEVICE_LOST {
                    self.lost();
                }
                0
            });
            while l.front().is_some_and(|&n| n <= done) {
                l.pop_front();
            }
            if let Some(&n) = l.front() {
                v = v.min(n - 1);
            }
        }
        drop(open);
        self.finished.fetch_max(v, AcqRel).max(v)
    }

    /// The queue asked for, or the first in its place.
    pub(crate) fn there(&self, queue: Queue) -> Queue {
        if self.families[queue as usize] == self.family { Queue::Main } else { queue }
    }

    /// Waits until the device has finished submission `n` and all before it. False: it stopped answering.
    pub fn wait(&self, n: u64) -> bool {
        if self.finished.load(Acquire) >= n {
            return true;
        }
        let last = self.open.lock().each_ref().map(|l| l.iter().rev().find(|&&x| x <= n).copied());
        let (s, v): (Vec<_>, Vec<_>) = self.timelines.iter().zip(last).filter_map(|(&s, v)| Some((s, v?))).unzip();
        if s.is_empty() {
            return true;
        }
        // SAFETY: the device's own semaphores.
        let r = unsafe { self.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v), 10_000_000_000) };
        if let Err(e) = r {
            gpu_log!(2, "waiting for submission {n} (finished {}): {e}", self.finished());
            if e == vk::Result::ERROR_DEVICE_LOST {
                self.lost();
            }
            return false;
        }
        self.finished.fetch_max(n, AcqRel);
        true
    }

    pub(crate) fn retire(&self, g: Garbage) {
        self.garbage.put(g, self.submitted.load(Acquire) + REST);
    }

    /// Something that frees what it has on the device by itself as it is dropped (another maker's library): it is once nothing recorded so far names it and the device is through with it.
    pub fn let_go<T: Send + 'static>(&self, x: T) {
        self.retire(Garbage::Other(Box::new(x)));
    }

    /// Submissions from now on belong to the frame presented with this number (Reflex; 0 for none).
    pub fn set_frame(&self, id: u64) {
        self.frame.store(id, Relaxed);
    }

    /// A point behind everything recorded so far, sent or not (`passed`): for what isn't this layer's and is named in recordings, another maker's.
    pub fn point(&self) -> Point {
        Point { begun: self.garbage.begun(), at: None }
    }

    /// Whether the device is done with all that was recorded before that point.
    pub fn passed(&self, p: &mut Point) -> bool {
        if p.at.is_none() && self.garbage.sent(p.begun) {
            p.at = Some(self.submitted.load(Acquire));
        }
        p.at.is_some_and(|n| self.finished() >= n)
    }

    /// Has what the device no longer uses freed. Called once a frame.
    pub fn collect(&self) {
        *self.clean.0.lock() = true;
        self.clean.1.notify_one();
    }

    /// The cleaner, a thread of its own: both freeing things and making a recording ready to be used again can take longer than
    /// the threads that draw have.
    fn cleaner(&'static self) {
        let mut looked = std::time::Instant::now();
        loop {
            {
                let mut g = self.clean.0.lock();
                while !std::mem::take(&mut *g) {
                    self.clean.1.wait(&mut g);
                }
            }
            self.make_ready();
            self.free_garbage();
            self.memory.tidy(&self.dev);
            let spreads = self.spreads.lock().clone();
            if !spreads.is_empty() && looked.elapsed().as_millis() >= 100 {
                looked = std::time::Instant::now();
                let tight = self.memory.card_budget().is_some_and(|(budget, used)| used > budget / 100 * 70);
                spreads.iter().for_each(|p| p.tidy(tight));
            }
        }
    }

    fn free_garbage(&self) {
        let rest::Due { over, lost } = self.garbage.due(&self.submitted, self.finished(), std::time::Instant::now());
        if let Some(n) = lost {
            gpu_log!(1, "recording {n} wasn't sent for half a minute: what was let go since doesn't wait for it any longer");
        }
        for g in over {
            // SAFETY: no recording and no submission names these any more.
            unsafe {
                match g {
                    Garbage::Image(i, m) => {
                        self.dev.destroy_image(i, None);
                        self.memory.free(&self.dev, m);
                    }
                    Garbage::View(v) => self.dev.destroy_image_view(v, None),
                    Garbage::Slots(first, count) => self.table.free(first, count),
                    Garbage::Buffer(b, m, address) => {
                        self.fault.freed(address);
                        self.dev.destroy_buffer(b, None);
                        self.memory.free(&self.dev, m);
                    }
                    Garbage::Tree(t) => self.trees.destroy_acceleration_structure(t, None),
                    Garbage::Pipeline(p, parts) => {
                        self.dev.destroy_pipeline(p, None);
                        drop(parts);
                    }
                    Garbage::Swapchain(s, sems) => {
                        self.swap.destroy_swapchain(s, None);
                        for s in sems {
                            self.dev.destroy_semaphore(s, None);
                        }
                    }
                    Garbage::Other(x) => drop(x),
                }
            }
        }
    }

    /// Video memory in use by this layer and reserved from the device, in bytes.
    pub fn memory_used(&self) -> (u64, u64) {
        self.memory.used()
    }

    pub fn validating(&self) -> bool {
        self.debug.is_some()
    }
    /// Whether commands can be named (`Commands::label`).
    pub fn labels(&self) -> bool {
        self.debug_dev.is_some()
    }
}
