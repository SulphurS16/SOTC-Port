//! Vulkan device context shared by the renderer and the presenter.

pub mod latency;
pub mod post;
pub mod present;
pub mod requirements;
pub mod window;

use ash::vk;
use parking_lot::Mutex;
use std::ffi::{CStr, c_char};
use std::sync::OnceLock;

/// Live `Ctx::alloc` allocations: memory handle -> (bytes, device-local,
/// allocating source location).
type AllocMap = std::collections::HashMap<u64, (u64, bool, &'static std::panic::Location<'static>)>;
static ALLOCS: std::sync::LazyLock<Mutex<AllocMap>> = std::sync::LazyLock::new(|| Mutex::new(AllocMap::new()));

/// The latest allocations and frees through `Ctx::alloc*` / `Ctx::free`
/// (when, bytes -- negative for a free --, device-local, the allocating
/// source location), for a stall's report (`recent_memory`): whether new
/// memory, which the driver must make resident before the work that uses it
/// runs, came just before submissions that never began (2026-11-12).
static MEM_EVENTS: Mutex<std::collections::VecDeque<(std::time::Instant, i64, bool, &'static std::panic::Location<'static>)>> = Mutex::new(std::collections::VecDeque::new());

fn note_mem(size: i64, local: bool, at: &'static std::panic::Location<'static>) {
    let mut e = MEM_EVENTS.lock();
    if e.len() >= 512 {
        e.pop_front();
    }
    e.push_back((std::time::Instant::now(), size, local, at));
}

/// Allocations and frees in the last `ms` milliseconds, summed and listed
/// (the latest 24), for stall reports.
pub fn recent_memory(ms: u64) -> String {
    let e = MEM_EVENTS.lock();
    let now = std::time::Instant::now();
    let w = std::time::Duration::from_millis(ms);
    let recent: Vec<_> = e.iter().filter(|x| now.saturating_duration_since(x.0) <= w).collect();
    let (mut na, mut ba, mut nf, mut bf) = (0, 0i64, 0, 0i64);
    for x in &recent {
        if x.1 >= 0 {
            na += 1;
            ba += x.1;
        } else {
            nf += 1;
            bf -= x.1;
        }
    }
    let list: Vec<String> = recent
        .iter()
        .rev()
        .take(24)
        .map(|x| format!("-{} ms {}{} KiB {} {}:{}", now.saturating_duration_since(x.0).as_millis(), if x.1 >= 0 { "+" } else { "-" }, x.1.unsigned_abs() >> 10, if x.2 { "local" } else { "system" }, x.3.file().rsplit(['/', '\\']).next().unwrap_or(""), x.3.line()))
        .collect();
    format!("device memory in the last {ms} ms: {na} allocations ({} MiB), {nf} frees ({} MiB); latest first: {}", ba >> 20, bf >> 20, list.join(", "))
}

pub struct Ctx {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: Mutex<vk::Queue>,
    /// A second queue of the family for presentation (`present::present`):
    /// its waits for the window's images never hold up the game's work
    /// (None with a single queue, or SOTC_PRESENT_QUEUE=0).
    pub present_queue: Option<Mutex<vk::Queue>>,
    /// Another queue of the family for the lazy write-backs' readbacks of
    /// completed batches' data (`lazywb::stage`): on `queue` each waited for
    /// every batch in flight (None without a third queue, or
    /// SOTC_READBACK_QUEUE=0).
    pub readback_queue: Option<Mutex<vk::Queue>>,
    pub queue_family: u32,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub limits: vk::PhysicalDeviceLimits,
    pub surface_i: ash::khr::surface::Instance,
    pub win32_i: ash::khr::win32_surface::Instance,
    pub swapchain_d: ash::khr::swapchain::Device,
    pub push_desc: ash::khr::push_descriptor::Device,
    /// VK_EXT_external_memory_host (zero-copy access to guest memory).
    pub ext_host: Option<ash::ext::external_memory_host::Device>,
    /// VK_EXT_memory_budget enabled (see `vram`).
    pub mem_budget: bool,
    /// VK_EXT_conditional_rendering (fast-clear metadata decided on the GPU).
    pub cond_render: Option<ash::ext::conditional_rendering::Device>,
    /// shaderClipDistance / shaderCullDistance enabled.
    pub clip_cull: (bool, bool),
    /// occlusionQueryPrecise enabled (exact sample counts).
    pub occl_precise: bool,
    /// depthBounds enabled (else the depth bounds test is left off).
    pub depth_bounds: bool,
    /// samplerMirrorClampToEdge enabled (else mirrored repeat stands in).
    pub mirror_clamp: bool,
    /// Compute pipelines may require 64-wide subgroups (subgroupSizeControl
    /// with 64 in the device's range for compute; AMD).
    pub wave64_cs: bool,
    /// shaderDenormFlushToZeroFloat32 (shaders may request FP32 flushing).
    pub denorm_flush32: bool,
    /// VK_KHR_fragment_shader_barycentric enabled.
    pub barycentric: bool,
    /// VK_EXT_image_view_min_lod enabled: views can clamp sampling to the
    /// levels uploaded so far (`tune mip_defer`).
    pub min_lod: bool,
    /// Subgroup size of compute shaders when they support ballots (0: no
    /// ballot support; `gcn::translate::Spec::wave_ballot`).
    pub subgroup_size: u32,
    /// VK_KHR_shader_maximal_reconvergence enabled: programs may declare
    /// MaximallyReconvergesKHR (`gcn::translate::Spec::max_reconverge`).
    pub max_reconverge: bool,
    /// Multi-draws: `multiDrawIndirect` and `shaderDrawParameters`.
    pub multi_draw: bool,
    /// VkPhysicalDevicePushDescriptorPropertiesKHR::maxPushDescriptors.
    pub push_max: u32,
    pub device_name: String,
    pub validation: bool,
    /// VK_EXT_device_fault: what the GPU was doing when the device was lost.
    pub device_fault: Option<ash::ext::device_fault::Device>,
    /// VK_NV_device_diagnostic_checkpoints (SOTC_GPU_DIAG=1).
    pub checkpoints: Option<ash::nv::device_diagnostic_checkpoints::Device>,
    /// VK_EXT_calibrated_timestamps with the device's and the performance
    /// counter's time domains (`calibrate`; the timeline's GPU spans).
    pub calibrated: Option<ash::ext::calibrated_timestamps::Device>,
    /// sparseBinding + sparseResidencyBuffer on the queue's family: buffers
    /// whose memory is bound block by block (`bind_sparse`; SOTC_SPARSE=0 off).
    pub sparse: bool,
    /// sparseResidencyImage2D besides `sparse`: streamed textures' images
    /// with memory bound only to the levels the title mapped (`tune
    /// tex_sparse`, `bind_image_sparse`; SOTC_SPARSE_IMAGES=0 off).
    pub sparse_images: bool,
    /// The image binds' timeline semaphore and the last value a bind handed
    /// to the main queue signals: every later submission there waits for it
    /// (`bind_image_sparse`, `submit_to`, `submit_batches`).
    pub img_bind_sem: vk::Semaphore,
    pub img_bind_value: std::sync::atomic::AtomicU64,
    /// The highest value of `img_bind_sem` seen signalled (`bind_wait`).
    pub img_bind_done: std::sync::atomic::AtomicU64,
    /// The queue image binds go to (another of the main queue's family), if
    /// the family has one free: there a bind does not wait for the main
    /// queue's work.
    pub bind_queue: Option<Mutex<vk::Queue>>,
    /// VK_EXT_full_screen_exclusive: windowed and borderless swapchains
    /// tell the driver not to take the screen exclusively (NVIDIA's took a
    /// borderless window covering the monitor and switched its mode -- another port
    /// port issue #4's class).
    pub fse: bool,
}

/// One sparse-resident image's binds (`Ctx::bind_image_sparse`): whole
/// levels below its mip tail, and the tail (an opaque range) when bound now.
pub struct ImageBind {
    pub image: vk::Image,
    pub levels: Vec<vk::SparseImageMemoryBind>,
    pub tail: Vec<vk::SparseMemoryBind>,
}

static CTX: OnceLock<Ctx> = OnceLock::new();

/// settings.txt `hdr` and `hdr_white` as they are now (the PC menu changes
/// them live: the swapchain is made again).
static HDR_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static HDR_WHITE_NITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(200);
static HDR_INIT: std::sync::Once = std::sync::Once::new();

fn hdr_init() {
    HDR_INIT.call_once(|| {
        let s = crate::config::settings();
        HDR_ON.store(s.hdr, std::sync::atomic::Ordering::Relaxed);
        HDR_WHITE_NITS.store(s.hdr_white, std::sync::atomic::Ordering::Relaxed);
    });
}

/// Whether HDR output is wanted, and Windows' HDR is on for the monitor (`window::hdr`).
pub fn hdr_wanted() -> bool {
    hdr_init();
    HDR_ON.load(std::sync::atomic::Ordering::Relaxed) && window::hdr()
}

/// The HDR10 output's paper white: the game's white in nits.
pub fn hdr_white() -> f32 {
    hdr_init();
    HDR_WHITE_NITS.load(std::sync::atomic::Ordering::Relaxed) as f32
}

/// The PC menu's HDR rows: the swapchain is made again with them.
pub fn set_hdr(on: Option<bool>, white: Option<u32>) {
    hdr_init();
    if let Some(on) = on {
        HDR_ON.store(on, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some(w) = white {
        HDR_WHITE_NITS.store(w, std::sync::atomic::Ordering::Relaxed);
    }
    window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// Descriptions of recent checkpoints (sequence number -> recorded command).
static DIAG_NOTES: Mutex<std::collections::VecDeque<(u64, String)>> = Mutex::new(std::collections::VecDeque::new());
static DIAG_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Records a checkpoint describing the next command (SOTC_GPU_DIAG=1).
pub fn checkpoint(cmd: vk::CommandBuffer, text: String) {
    let Some(cp) = try_ctx().and_then(|c| c.checkpoints.as_ref()) else { return };
    let seq = DIAG_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    {
        let mut n = DIAG_NOTES.lock();
        n.push_back((seq, text));
        if n.len() > 1 << 16 {
            n.pop_front();
        }
    }
    // (In the batch's order: through the recorder.)
    crate::gpu::rec::REC.raw(move |_| unsafe { cp.cmd_set_checkpoint(cmd, seq as usize as *const std::ffi::c_void) });
}

/// `checkpoint` in a command buffer its caller records itself, not through
/// the recorder (the lazy write-back readbacks' copies, `lazywb::stage`).
pub fn checkpoint_now(cmd: vk::CommandBuffer, text: impl FnOnce() -> String) {
    let Some(cp) = try_ctx().and_then(|c| c.checkpoints.as_ref()) else { return };
    let seq = DIAG_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    {
        let mut n = DIAG_NOTES.lock();
        n.push_back((seq, text()));
        if n.len() > 1 << 16 {
            n.pop_front();
        }
    }
    unsafe { cp.cmd_set_checkpoint(cmd, seq as usize as *const std::ffi::c_void) };
}

/// SOTC_GPU_DIAG: sparse binds in flight (`Ctx::bind_sparse` with a fence,
/// the time and what it bound), polled by the watchdog: a bind still
/// pending after a second is logged, and so are those in flight when a
/// readback times out or the device is lost (the losses of 2026-11-01 left
/// the main queue with no command buffer in flight: STATUS gap 7).
struct PendingBind {
    fence: vk::Fence,
    at: std::time::Instant,
    what: String,
    logged: bool,
}

static BINDS_PENDING: Mutex<Vec<PendingBind>> = Mutex::new(Vec::new());
static BIND_FENCES: Mutex<Vec<vk::Fence>> = Mutex::new(Vec::new());

fn bind_fence(c: &Ctx) -> vk::Fence {
    if let Some(f) = BIND_FENCES.lock().pop() {
        return f;
    }
    unsafe { c.device.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap_or(vk::Fence::null())
}

/// The last sparse binds: when, the call's microseconds, buffers, blocks,
/// those unbound (`recent_binds`).
static LAST_BINDS: Mutex<std::collections::VecDeque<(std::time::Instant, u64, usize, usize, usize)>> = Mutex::new(std::collections::VecDeque::new());

/// The last sparse binds, for stall reports.
pub fn recent_binds() -> String {
    let l = LAST_BINDS.lock();
    let v: Vec<String> = l.iter().map(|&(at, us, bufs, n, unbinds)| format!("{} ms ago ({us} us in the call): {bufs} buffers, {n} blocks, {unbinds} unbound", at.elapsed().as_millis())).collect();
    v.join("; ")
}

/// The watchdog's poll of the sparse binds in flight (SOTC_GPU_DIAG).
pub fn sparse_binds_check() {
    let Some(c) = try_ctx() else { return };
    let mut done = Vec::new();
    {
        let mut p = BINDS_PENDING.lock();
        if p.is_empty() {
            return;
        }
        p.retain_mut(|b| match unsafe { c.device.get_fence_status(b.fence) } {
            Ok(true) => {
                if b.logged {
                    crate::warn!("sparse bind done after {} ms: {}", b.at.elapsed().as_millis(), b.what);
                }
                done.push(b.fence);
                false
            }
            Ok(false) => {
                if !b.logged && b.at.elapsed() > std::time::Duration::from_secs(1) {
                    b.logged = true;
                    crate::warn!("sparse bind pending for {} ms: {}", b.at.elapsed().as_millis(), b.what);
                }
                true
            }
            // (The device lost: the fences are left as they are.)
            Err(_) => true,
        });
    }
    if !done.is_empty() && unsafe { c.device.reset_fences(&done) }.is_ok() {
        BIND_FENCES.lock().extend(done);
    }
}

/// The sparse binds not done yet (SOTC_GPU_DIAG; 0 without it).
pub fn binds_in_flight() -> usize {
    let Some(c) = try_ctx().filter(|c| c.checkpoints.is_some()) else { return 0 };
    BINDS_PENDING.lock().iter().filter(|b| unsafe { c.device.get_fence_status(b.fence) } != Ok(true)).count()
}

/// Logs the sparse binds in flight now (SOTC_GPU_DIAG), for `why`.
pub fn log_pending_binds(why: &str) {
    if !checkpoints_enabled() {
        return;
    }
    let p = BINDS_PENDING.lock();
    if p.is_empty() {
        crate::warn!("{why}: no sparse bind in flight");
    }
    for b in p.iter() {
        crate::warn!("{why}: sparse bind in flight for {} ms: {}", b.at.elapsed().as_millis(), b.what);
    }
}

/// `SOTC_VRAM_MIB=<n>`: this process's device-local budget at most n MiB --
/// a smaller card's eviction pressure, simulated (allocations past it still
/// succeed here, where a card with that much would page; tested
/// compatibility it is not). Also the heap size the mirror windows' share
/// is taken from (`render::vcache_budget`).
pub fn vram_cap() -> Option<u64> {
    static C: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("SOTC_VRAM_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n >= 512).map(|n| n << 20))
}

pub fn checkpoints_enabled() -> bool {
    try_ctx().is_some_and(|c| c.checkpoints.is_some())
}

/// After a device loss: logs the fault report and the last checkpoints reached (once).
pub fn report_device_lost() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        let Some(c) = try_ctx() else { return };
        // (The fault query itself crashed this driver after each of four
        // device losses, nvoglv64.dll+0xe8707c, a write through a null
        // pointer -- October 2026's driver, and again on 2026-11-12, run
        // 20261112-034358: only with SOTC_GPU_DIAG (after the checkpoints,
        // logged and flushed below), or SOTC_FAULT_QUERY=1 for the query
        // alone -- development sessions, for a later driver -- and not while
        // a save is being written: a crash here would cut it.)
        let diag = std::env::var("SOTC_GPU_DIAG").is_ok_and(|v| v != "0");
        let query = (diag || std::env::var("SOTC_FAULT_QUERY").is_ok_and(|v| v == "1")) && !crate::hle::libs::savedata::writing();
        if !query {
            crate::error!("device lost (SOTC_GPU_DIAG=1 for the driver's fault report and checkpoints, SOTC_FAULT_QUERY=1 for the report alone)");
        } else {
            crate::error!("device lost: asking the driver for its fault report (the query has crashed this driver at every loss so far)");
        }
        crate::error!("device lost: {}", crate::gpu::render::crumbs_text());
        if let Some(cp) = &c.checkpoints {
            let notes = DIAG_NOTES.lock();
            // (The main queue, then the readback queue's copies, `lazywb`: a
            // loss on 2026-11-01 left nothing in flight on the main queue
            // while a readback's copy never completed.)
            let rb = c.readback_queue.as_ref().and_then(|m| m.try_lock().map(|q| *q));
            for (name, q) in [("main", Some(*c.queue.lock())), ("readback", rb)] {
                let Some(q) = q else { continue };
                let n = cp.get_queue_checkpoint_data_len(q);
                let mut data = vec![vk::CheckpointDataNV::default(); n];
                cp.get_queue_checkpoint_data(q, &mut data);
                if data.is_empty() {
                    crate::error!("no checkpoint in flight on the {name} queue");
                    continue;
                }
                let mut last = 0;
                for d in &data {
                    let seq = d.p_checkpoint_marker as usize as u64;
                    let text = notes.iter().find(|(s, _)| *s == seq).map(|(_, t)| t.as_str()).unwrap_or("?");
                    crate::error!("last checkpoint on the {name} queue at {:?}: #{seq} {text}", d.stage);
                    last = last.max(seq);
                }
                // (A checkpoint follows its command: the hang is in a command
                // recorded after it. Notes carry their renderer and batch
                // ("[r<inst> b<batch>]"): the graphics CP and the recording
                // workers record at once, so these interleave -- the batch
                // starts and ends among them say which of their batches the
                // GPU had reached.)
                if name == "main" {
                    for (s, t) in notes.iter().filter(|(s, _)| *s > last).take(40) {
                        crate::error!("  recorded after it: #{s} {t}");
                    }
                }
            }
        }
        log_pending_binds("device lost");
        // (Checkpoints first, logged and flushed: the fault query below
        // may crash the driver, see above.)
        crate::log::try_flush();
        if let Some(df) = c.device_fault.as_ref().filter(|_| query) {
            let mut counts = vk::DeviceFaultCountsEXT::default();
            let r = (df.fp().get_device_fault_info_ext)(c.device.handle(), &mut counts, std::ptr::null_mut());
            if r == vk::Result::SUCCESS || r == vk::Result::INCOMPLETE {
                let mut addrs = vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
                let mut vendor = vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
                let mut info = vk::DeviceFaultInfoEXT::default();
                info.p_address_infos = addrs.as_mut_ptr();
                info.p_vendor_infos = vendor.as_mut_ptr();
                let r2 = (df.fp().get_device_fault_info_ext)(c.device.handle(), &mut counts, &mut info);
                let desc = CStr::from_ptr(info.description.as_ptr()).to_string_lossy().into_owned();
                let mut s = format!("device fault report ({r2:?}): '{desc}'");
                for a in &addrs {
                    s.push_str(&format!("\n  {:?} address {:#x} (precision {:#x})", a.address_type, a.reported_address, a.address_precision));
                }
                for v in &vendor {
                    s.push_str(&format!("\n  vendor: {} code {:#x} data {:#x}", CStr::from_ptr(v.description.as_ptr()).to_string_lossy(), v.vendor_fault_code, v.vendor_fault_data));
                }
                crate::error!("{s}");
            } else {
                crate::error!("device fault report unavailable: {r:?}");
            }
        }
        // Nothing is drawn without the device: the window froze until the
        // run's time limit (run 20261012-171549). The title's save thread
        // does not need the GPU, so a save being written gets up to 10 s.
        std::thread::spawn(|| {
            let t0 = std::time::Instant::now();
            while crate::hle::libs::savedata::writing() && t0.elapsed() < std::time::Duration::from_secs(10) {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            // (Told in words: the window just went away before.)
            window::restore_display();
            crate::config::user_error(
                "Shadow of the Colossus (sotc)",
                "The graphics driver stopped responding and reset the GPU, so the game has to close.

Your saved games are safe; progress since the last save is lost. The run's log holds what the GPU was doing.",
            );
            crate::fatal_exit(3, "GPU device lost (the driver reset the GPU; Windows logs nvlddmkm event 153 for it): the game cannot continue");
        });
    });
}

/// (Inlined: hot paths ask for it per binding; see `tune::get`.)
#[inline]
pub fn ctx() -> &'static Ctx {
    CTX.get().expect("Vulkan not initialized")
}

#[inline]
pub fn try_ctx() -> Option<&'static Ctx> {
    CTX.get()
}

unsafe extern "system" fn debug_cb(
    sev: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    let msg = unsafe { CStr::from_ptr((*data).p_message) }.to_string_lossy();
    if sev.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        crate::error!("vulkan: {msg}");
    } else {
        crate::warn!("vulkan: {msg}");
    }
    vk::FALSE
}

pub fn init() -> Result<(), String> {
    if CTX.get().is_some() {
        return Ok(());
    }
    unsafe {
        let entry = ash::Entry::load().map_err(|e| format!("loading Vulkan: {e}"))?;
        let app_name = c"sotc";
        let app = vk::ApplicationInfo::default()
            .application_name(app_name)
            .engine_name(app_name)
            .api_version(vk::API_VERSION_1_3);
        let layers_avail = entry.enumerate_instance_layer_properties().unwrap_or_default();
        let want_validation = std::env::var_os("SOTC_VK_VALIDATION").is_some();
        let validation_name = c"VK_LAYER_KHRONOS_validation";
        let has_validation = layers_avail.iter().any(|l| CStr::from_ptr(l.layer_name.as_ptr()) == validation_name);
        let validation = want_validation && has_validation;
        if want_validation && !has_validation {
            crate::warn!("SOTC_VK_VALIDATION set but the Khronos validation layer is not installed");
        }
        let layers: Vec<*const c_char> = if validation { vec![validation_name.as_ptr()] } else { vec![] };
        let mut exts = vec![ash::khr::surface::NAME.as_ptr(), ash::khr::win32_surface::NAME.as_ptr()];
        if validation {
            exts.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        // (VK_EXT_full_screen_exclusive's instance side, where offered.)
        let inst_avail = entry.enumerate_instance_extension_properties(None).unwrap_or_default();
        // (HDR10's color space among the surface's formats: VK_EXT_swapchain_colorspace.)
        if inst_avail.iter().any(|a| CStr::from_ptr(a.extension_name.as_ptr()) == ash::ext::swapchain_colorspace::NAME) {
            exts.push(ash::ext::swapchain_colorspace::NAME.as_ptr());
        }
        let surface_caps2 = inst_avail.iter().any(|a| CStr::from_ptr(a.extension_name.as_ptr()) == ash::khr::get_surface_capabilities2::NAME);
        if surface_caps2 {
            exts.push(ash::khr::get_surface_capabilities2::NAME.as_ptr());
        }
        // (The upscalers' own instance extensions, those the loader offers:
        // `upscale::dlss`, `upscale::xess`.)
        let avail = entry.enumerate_instance_extension_properties(None).unwrap_or_default();
        let ups_inst: Vec<std::ffi::CString> = super::upscale::dlss::extensions().0.into_iter().chain(super::upscale::xess::instance_extensions()).collect();
        for e in &ups_inst {
            if !exts.iter().any(|&p| CStr::from_ptr(p) == e.as_c_str()) && avail.iter().any(|a| CStr::from_ptr(a.extension_name.as_ptr()) == e.as_c_str()) {
                exts.push(e.as_ptr());
            }
        }
        let ici = vk::InstanceCreateInfo::default().application_info(&app).enabled_layer_names(&layers).enabled_extension_names(&exts);
        let instance = entry.create_instance(&ici, None).map_err(|e| format!("vkCreateInstance: {e}"))?;
        if validation {
            let du = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let mci = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING)
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL)
                .pfn_user_callback(Some(debug_cb));
            let _ = du.create_debug_utils_messenger(&mci, None);
        }
        // The GPU: settings.txt `gpu` (or SOTC_GPU) names one by part of its
        // name or its index; else a discrete GPU with a graphics+compute queue
        // and everything sotc needs, else any such device.
        let pdevs = instance.enumerate_physical_devices().map_err(|e| format!("enumerate devices: {e}"))?;
        let want = std::env::var("SOTC_GPU").unwrap_or_else(|_| crate::config::settings().gpu.clone());
        let want = want.trim().to_ascii_lowercase();
        let auto = want.is_empty() || want == "auto";
        let mut chosen: Option<(vk::PhysicalDevice, u32, vk::PhysicalDeviceProperties, Vec<String>)> = None;
        let mut named = None;
        for (i, &pd) in pdevs.iter().enumerate() {
            let props = instance.get_physical_device_properties(pd);
            let name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
            let qfs = instance.get_physical_device_queue_family_properties(pd);
            let missing = requirements::missing(&instance, pd, &props);
            crate::info!(
                "Vulkan device {i}: {name} ({:?}, API {}.{}.{}, driver {:#x}, vendor {:#06x}){}",
                props.device_type,
                vk::api_version_major(props.api_version),
                vk::api_version_minor(props.api_version),
                vk::api_version_patch(props.api_version),
                props.driver_version,
                props.vendor_id,
                if missing.is_empty() { String::new() } else { format!(" lacks {}", missing.join(", ")) }
            );
            let Some(qf) = qfs.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)) else { continue };
            if !auto && named.is_none() && (want.parse::<usize>().ok() == Some(i) || name.to_ascii_lowercase().contains(&want)) {
                named = Some((pd, qf as u32, props, missing.clone()));
            }
            let discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            let better = match &chosen {
                None => true,
                Some((_, _, cp, cm)) => (missing.is_empty(), discrete) > (cm.is_empty(), cp.device_type == vk::PhysicalDeviceType::DISCRETE_GPU),
            };
            if better {
                chosen = Some((pd, qf as u32, props, missing));
            }
        }
        if !auto && named.is_none() {
            crate::warn!("Vulkan: no device matches gpu = '{want}'; choosing automatically");
        }
        // (A named device that cannot run the game gives way to one that can
        // -- a laptop's integrated GPU with an old driver, say -- with a
        // warning, rather than no game.)
        let named = match named {
            Some(n) if !n.3.is_empty() && chosen.as_ref().is_some_and(|c| c.3.is_empty()) => {
                let name = |p: &vk::PhysicalDeviceProperties| CStr::from_ptr(p.device_name.as_ptr()).to_string_lossy().into_owned();
                crate::warn!("Vulkan: gpu = '{want}' is {}, which lacks {}: using {} instead", name(&n.2), n.3.join(", "), chosen.as_ref().map(|c| name(&c.2)).unwrap_or_default());
                None
            }
            n => n,
        };
        let (pdev, qf, props, missing) = named.or(chosen).ok_or("no Vulkan device with a graphics and compute queue")?;
        let device_name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
        if !missing.is_empty() {
            return Err(format!("{device_name} lacks Vulkan features sotc needs: {} (a newer driver may add them)", missing.join(", ")));
        }
        // (Shadow maps are sampled with depth compares through linear
        // samplers: hardware PCF needs linear filtering of the depth format.)
        let linear: Vec<String> = [vk::Format::D16_UNORM, vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT]
            .iter()
            .map(|&f| {
                let p = instance.get_physical_device_format_properties(pdev, f);
                format!("{f:?} {}", p.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR))
            })
            .collect();
        crate::info!("depth formats with linear filtering: {}", linear.join(", "));
        let family_queues = instance.get_physical_device_queue_family_properties(pdev)[qf as usize].queue_count;
        let two_queues = family_queues >= 2 && std::env::var("SOTC_PRESENT_QUEUE").map_or(true, |v| v != "0");
        let rb_index = 1 + two_queues as u32;
        let rb_queue = family_queues > rb_index && std::env::var("SOTC_READBACK_QUEUE").map_or(true, |v| v != "0");
        // (`tune tex_sparse`: sparse textures' binds on a queue of their own --
        // on the main queue a bind waited for the work before it and the work
        // after waited for the bind, 0.3-1 ms of an idle GPU a bind, `sotc
        // --sparse-probe`; SOTC_BIND_QUEUE=0: the main queue.)
        let bind_index = rb_index + rb_queue as u32;
        let bind_queue = family_queues > bind_index && std::env::var("SOTC_BIND_QUEUE").map_or(true, |v| v != "0");
        let prio = [1.0f32, 1.0, 1.0, 1.0];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio[..(bind_index + bind_queue as u32) as usize])];
        let host_import = instance
            .enumerate_device_extension_properties(pdev)
            .unwrap_or_default()
            .iter()
            .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::external_memory_host::NAME);
        let mut dexts = vec![ash::khr::swapchain::NAME.as_ptr(), ash::khr::push_descriptor::NAME.as_ptr()];
        if host_import {
            dexts.push(ash::ext::external_memory_host::NAME.as_ptr());
        }
        let fse = surface_caps2
            && instance.enumerate_device_extension_properties(pdev).unwrap_or_default().iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::full_screen_exclusive::NAME);
        if fse {
            dexts.push(ash::ext::full_screen_exclusive::NAME.as_ptr());
        }
        let mem_budget = instance
            .enumerate_device_extension_properties(pdev)
            .unwrap_or_default()
            .iter()
            .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::memory_budget::NAME);
        if mem_budget {
            dexts.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        // Out-of-range buffer/image accesses must not fault: GCN bounds-checks
        // buffer accesses against the descriptor (loads return 0, stores are
        // dropped), and titles rely on it. robustness2 gives exactly that.
        let has_robust2 = instance
            .enumerate_device_extension_properties(pdev)
            .unwrap_or_default()
            .iter()
            .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::robustness2::NAME)
            // (SOTC_NO_ROBUSTNESS2=1: as on a device without it, a test.)
            && !std::env::var("SOTC_NO_ROBUSTNESS2").is_ok_and(|v| v == "1");
        let mut r2_supported = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        if has_robust2 {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut r2_supported);
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let mut r2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
            .robust_buffer_access2(r2_supported.robust_buffer_access2 != 0)
            .robust_image_access2(r2_supported.robust_image_access2 != 0)
            .null_descriptor(r2_supported.null_descriptor != 0);
        if has_robust2 {
            dexts.push(ash::ext::robustness2::NAME.as_ptr());
        }
        let has_cond = instance
            .enumerate_device_extension_properties(pdev)
            .unwrap_or_default()
            .iter()
            .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::conditional_rendering::NAME);
        let mut cond_supported = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
        if has_cond {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut cond_supported);
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let cond_render = has_cond && cond_supported.conditional_rendering != 0;
        let mut cond_features = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default().conditional_rendering(true);
        if cond_render {
            dexts.push(ash::ext::conditional_rendering::NAME.as_ptr());
        }
        let have = instance.get_physical_device_features(pdev);
        let push_max = {
            let mut pd = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut pd);
            instance.get_physical_device_properties2(pdev, &mut p2);
            pd.max_push_descriptors
        };
        let denorm_flush32 = {
            let mut fc = vk::PhysicalDeviceFloatControlsProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut fc);
            instance.get_physical_device_properties2(pdev, &mut p2);
            crate::info!(
                "Vulkan float controls: FP32 denorm flush {} preserve {}, independence {:?}",
                fc.shader_denorm_flush_to_zero_float32,
                fc.shader_denorm_preserve_float32,
                fc.denorm_behavior_independence
            );
            fc.shader_denorm_flush_to_zero_float32 != 0
        };
        let subgroup_size = {
            let mut sp = vk::PhysicalDeviceSubgroupProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sp);
            instance.get_physical_device_properties2(pdev, &mut p2);
            let ok = sp.supported_stages.contains(vk::ShaderStageFlags::COMPUTE) && sp.supported_operations.contains(vk::SubgroupFeatureFlags::BALLOT);
            crate::info!("Vulkan subgroups: size {}, compute ballots {}", sp.subgroup_size, ok);
            // (The game's shaders swizzle across 32 lanes (ds_swizzle's
            // bit mode, as subgroup shuffles): their SPIR-V 1.3 runs at this
            // size. NVIDIA reports 32, AMD 64, Intel 32; a smaller one --
            // untested -- would read the wrong lanes.)
            if sp.subgroup_size < 32 {
                crate::warn!("Vulkan subgroups of {} lanes: the game's cross-lane shader operations expect at least 32 -- some effects may draw wrongly on this GPU", sp.subgroup_size);
            }
            if ok { sp.subgroup_size } else { 0 }
        };
        let clip_cull = (have.shader_clip_distance != 0, have.shader_cull_distance != 0);
        // Optional, with fallbacks: depth bounds (off: light volumes are not
        // limited to their depth range), mirror-once addressing (mirrored
        // repeat instead).
        let depth_bounds = have.depth_bounds != 0 && !std::env::var("SOTC_NO_DEPTH_BOUNDS").is_ok_and(|v| v == "1");
        // 64-wide compute subgroups on request (the console's wave size).
        let wave64_cs = {
            let mut s13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut s13);
            instance.get_physical_device_features2(pdev, &mut f2);
            let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p13);
            instance.get_physical_device_properties2(pdev, &mut p2);
            crate::info!("Vulkan subgroups: {}-{} wide, size control {} (stages {:?})", p13.min_subgroup_size, p13.max_subgroup_size, s13.subgroup_size_control, p13.required_subgroup_size_stages);
            s13.subgroup_size_control != 0 && p13.min_subgroup_size <= 64 && p13.max_subgroup_size >= 64 && p13.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE)
        };
        let mirror_clamp = {
            let mut s12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut s12);
            instance.get_physical_device_features2(pdev, &mut f2);
            s12.sampler_mirror_clamp_to_edge != 0 && !std::env::var("SOTC_NO_MIRROR_CLAMP").is_ok_and(|v| v == "1")
        };
        let occl_precise = have.occlusion_query_precise != 0;
        let sparse = have.sparse_binding != 0
            && have.sparse_residency_buffer != 0
            && instance.get_physical_device_queue_family_properties(pdev)[qf as usize].queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)
            && !std::env::var("SOTC_SPARSE").is_ok_and(|v| v == "0");
        // (`tune tex_sparse`: streamed textures as sparse-resident images.)
        let sparse_images = sparse && have.sparse_residency_image2_d != 0 && !std::env::var("SOTC_SPARSE_IMAGES").is_ok_and(|v| v == "0");
        let mut features = vk::PhysicalDeviceFeatures::default()
            .sparse_binding(sparse)
            .sparse_residency_buffer(sparse)
            .sparse_residency_image2_d(sparse_images)
            .occlusion_query_precise(occl_precise)
            .shader_clip_distance(clip_cull.0)
            .shader_cull_distance(clip_cull.1)
            .robust_buffer_access(true)
            .depth_bounds(depth_bounds)
            .geometry_shader(true)
            .tessellation_shader(true)
            .independent_blend(true)
            .dual_src_blend(true)
            .depth_clamp(true)
            .depth_bias_clamp(true)
            .sampler_anisotropy(true)
            .texture_compression_bc(true)
            .image_cube_array(true)
            .shader_int64(true)
            .shader_storage_image_write_without_format(true)
            .shader_storage_image_read_without_format(true)
            .vertex_pipeline_stores_and_atomics(true)
            .fragment_stores_and_atomics(true)
            // Non-constant texel offsets (GCN sample/gather offsets come from registers).
            .shader_image_gather_extended(have.shader_image_gather_extended != 0)
            // (Multi-draws, `render::try_multi`; off without them.)
            .multi_draw_indirect(have.multi_draw_indirect != 0);
        let multi_draw = have.multi_draw_indirect != 0 && {
            let mut s11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut s11);
            instance.get_physical_device_features2(pdev, &mut f2);
            s11.shader_draw_parameters != 0
        };
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(multi_draw);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true).sampler_mirror_clamp_to_edge(mirror_clamp);
        // (Without robustness2's image robustness: Vulkan 1.3's, so
        // out-of-range image accesses stay defined.)
        let robust_image = r2_supported.robust_image_access2 == 0;
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true).maintenance4(true).robust_image_access(robust_image).subgroup_size_control(wave64_cs);
        // Device-loss diagnostics: VK_EXT_device_fault (always, no cost) and NV
        // checkpoints (SOTC_GPU_DIAG=1: one per recorded command).
        let has_ext = |n: &CStr| instance.enumerate_device_extension_properties(pdev).unwrap_or_default().iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == n);
        let mut fault_supported = vk::PhysicalDeviceFaultFeaturesEXT::default();
        if has_ext(ash::ext::device_fault::NAME) {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut fault_supported);
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let device_fault = fault_supported.device_fault != 0;
        // (Calibrated timestamps: the timeline puts batches' GPU timestamps
        // on the performance counter's clock.)
        let calibrated = has_ext(ash::ext::calibrated_timestamps::NAME)
            && ash::ext::calibrated_timestamps::Instance::new(&entry, &instance)
                .get_physical_device_calibrateable_time_domains(pdev)
                .is_ok_and(|d| d.contains(&vk::TimeDomainEXT::DEVICE) && d.contains(&vk::TimeDomainEXT::QUERY_PERFORMANCE_COUNTER));
        if calibrated {
            dexts.push(ash::ext::calibrated_timestamps::NAME.as_ptr());
        }
        let mut fault_features = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
        if device_fault {
            dexts.push(ash::ext::device_fault::NAME.as_ptr());
        }
        // Fragment shader barycentrics: GCN pixel shaders read the I/J
        // barycentrics and each vertex's attributes (v_interp_mov_f32).
        let mut bary_supported = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        if has_ext(vk::KHR_FRAGMENT_SHADER_BARYCENTRIC_NAME) {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut bary_supported);
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let barycentric = bary_supported.fragment_shader_barycentric != 0;
        let mut bary_features = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default().fragment_shader_barycentric(true);
        if barycentric {
            dexts.push(vk::KHR_FRAGMENT_SHADER_BARYCENTRIC_NAME.as_ptr());
        }
        // Maximal reconvergence: invocations that diverged reconverge at
        // structured merges, as a GCN wave does when exec is restored, so
        // subgroup ballots after per-lane branches see every lane (it
        // depends on VK_KHR_shader_subgroup_uniform_control_flow).
        let mut mr_supported = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
        let mut sucf_supported = vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default();
        if has_ext(ash::khr::shader_maximal_reconvergence::NAME) && has_ext(ash::khr::shader_subgroup_uniform_control_flow::NAME) {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut mr_supported).push_next(&mut sucf_supported);
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let max_reconverge = mr_supported.shader_maximal_reconvergence != 0 && sucf_supported.shader_subgroup_uniform_control_flow != 0;
        let mut mr_features = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default().shader_maximal_reconvergence(true);
        let mut sucf_features = vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default().shader_subgroup_uniform_control_flow(true);
        if max_reconverge {
            dexts.push(ash::khr::shader_subgroup_uniform_control_flow::NAME.as_ptr());
            dexts.push(ash::khr::shader_maximal_reconvergence::NAME.as_ptr());
        }
        // Image views clamped to a minimum level of detail: textures whose top
        // levels are uploaded later (`tune mip_defer`).
        let mut minlod_supported = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
        if has_ext(ash::ext::image_view_min_lod::NAME) {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut minlod_supported);
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let min_lod = minlod_supported.min_lod != 0;
        let mut minlod_features = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default().min_lod(true);
        if min_lod {
            dexts.push(ash::ext::image_view_min_lod::NAME.as_ptr());
        }
        let checkpoints = std::env::var("SOTC_GPU_DIAG").is_ok_and(|v| v != "0") && has_ext(ash::nv::device_diagnostic_checkpoints::NAME);
        if checkpoints {
            dexts.push(ash::nv::device_diagnostic_checkpoints::NAME.as_ptr());
        }
        // Lower input lag (`latency`): NVIDIA Reflex (VK_NV_low_latency2,
        // present ids from VK_KHR_present_id) or AMD Anti-Lag 2.
        let want_reflex = has_ext(ash::nv::low_latency2::NAME) && has_ext(ash::khr::present_id::NAME);
        let want_anti_lag = has_ext(latency::ANTI_LAG_NAME);
        let mut pid_supported = vk::PhysicalDevicePresentIdFeaturesKHR::default();
        let mut al_supported = latency::AntiLagFeatures::new(false);
        if want_reflex || want_anti_lag {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut pid_supported);
            if want_anti_lag {
                al_supported.p_next = f2.p_next;
                f2.p_next = &mut al_supported as *mut latency::AntiLagFeatures as *mut std::ffi::c_void;
            }
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let reflex = want_reflex && pid_supported.present_id != 0;
        let anti_lag = !reflex && want_anti_lag && al_supported.anti_lag != 0;
        let mut pid_features = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
        let mut al_features = latency::AntiLagFeatures::new(true);
        if reflex {
            dexts.push(ash::nv::low_latency2::NAME.as_ptr());
            dexts.push(ash::khr::present_id::NAME.as_ptr());
        }
        if anti_lag {
            dexts.push(latency::ANTI_LAG_NAME.as_ptr());
        }
        // (The upscalers' device extensions, those this device offers;
        // XeSS's features logged -- the port's own cover them so far.)
        let ups_dev: Vec<std::ffi::CString> = super::upscale::dlss::extensions().1.into_iter().chain(super::upscale::xess::device_extensions(instance.handle(), pdev)).collect();
        let mut ups_added = Vec::new();
        for e in &ups_dev {
            if !dexts.iter().any(|&p| CStr::from_ptr(p) == e.as_c_str()) && has_ext(e.as_c_str()) {
                dexts.push(e.as_ptr());
                ups_added.push(e.to_string_lossy().into_owned());
            }
        }
        let xf = super::upscale::xess::device_features(instance.handle(), pdev);
        crate::info!("upscaler: device extensions added for the upscalers {ups_added:?}; XeSS's feature structures {:?}", xf.iter().map(|f| f.0).collect::<Vec<_>>());
        // (The features XeSS asks for, where the device has them, OR'd into
        // the port's own; the mutable descriptor type with its extension;
        // DLSS: buffer device addresses.)
        let mut sup12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut sup13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut sup_md = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default();
        let md_ext = ups_added.iter().any(|e| e.as_bytes() == ash::ext::mutable_descriptor_type::NAME.to_bytes());
        {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut sup12).push_next(&mut sup13);
            if md_ext {
                f2 = f2.push_next(&mut sup_md);
            }
            instance.get_physical_device_features2(pdev, &mut f2);
        }
        let sup10 = instance.get_physical_device_features(pdev);
        // (Bool32 runs: `n` of them from byte `off`.)
        let or_bools = |dst: *mut u8, src: *const u8, sup: *const u8, off: usize, n: usize| {
            for i in 0..n {
                let o = off + 4 * i;
                if std::ptr::read_unaligned(src.add(o) as *const u32) != 0 && std::ptr::read_unaligned(sup.add(o) as *const u32) != 0 {
                    std::ptr::write_unaligned(dst.add(o) as *mut u32, 1);
                }
            }
        };
        let mut want_md = false;
        for &(ty, p) in &xf {
            match ty {
                vk::StructureType::PHYSICAL_DEVICE_FEATURES_2 => {
                    let f = &*(p as *const vk::PhysicalDeviceFeatures2);
                    or_bools(&mut features as *mut _ as *mut u8, &f.features as *const _ as *const u8, &sup10 as *const _ as *const u8, 0, std::mem::size_of::<vk::PhysicalDeviceFeatures>() / 4);
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => {
                    or_bools(&mut f12 as *mut _ as *mut u8, p as *const u8, &sup12 as *const _ as *const u8, 16, (std::mem::size_of::<vk::PhysicalDeviceVulkan12Features>() - 16) / 4);
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES => {
                    or_bools(&mut f13 as *mut _ as *mut u8, p as *const u8, &sup13 as *const _ as *const u8, 16, (std::mem::size_of::<vk::PhysicalDeviceVulkan13Features>() - 16) / 4);
                }
                vk::StructureType::PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT => want_md = md_ext && sup_md.mutable_descriptor_type != 0,
                _ => {}
            }
        }
        if ups_added.iter().any(|e| e == "VK_KHR_buffer_device_address") && sup12.buffer_device_address != 0 {
            f12.buffer_device_address = vk::TRUE;
        }
        let mut md_features = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default().mutable_descriptor_type(true);
        let mut dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&dexts)
            .enabled_features(&features)
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        if has_robust2 {
            dci = dci.push_next(&mut r2);
        }
        if want_md {
            dci = dci.push_next(&mut md_features);
        }
        if cond_render {
            dci = dci.push_next(&mut cond_features);
        }
        if device_fault {
            dci = dci.push_next(&mut fault_features);
        }
        if barycentric {
            dci = dci.push_next(&mut bary_features);
        }
        if min_lod {
            dci = dci.push_next(&mut minlod_features);
        }
        if max_reconverge {
            dci = dci.push_next(&mut mr_features).push_next(&mut sucf_features);
        }
        if reflex {
            dci = dci.push_next(&mut pid_features);
        }
        if anti_lag {
            al_features.p_next = dci.p_next as *mut std::ffi::c_void;
            dci.p_next = &al_features as *const latency::AntiLagFeatures as *const std::ffi::c_void;
        }
        let device = instance.create_device(pdev, &dci, None).map_err(|e| format!("vkCreateDevice: {e}"))?;
        crate::info!("Vulkan diagnostics: device fault reports {device_fault}, checkpoints {checkpoints} (SOTC_GPU_DIAG); fragment shader barycentrics {barycentric}; maximal reconvergence {max_reconverge}; image view min LOD {min_lod}");
        crate::info!(
            "Vulkan robustness: robustBufferAccess, robustness2 {} (buffer {}, image {}, null descriptors {})",
            has_robust2,
            r2_supported.robust_buffer_access2 != 0,
            r2_supported.robust_image_access2 != 0,
            r2_supported.null_descriptor != 0
        );
        crate::info!("Vulkan optional features: depth bounds {depth_bounds}, mirror-once addressing {mirror_clamp}, Vulkan 1.3 image robustness {robust_image}, 64-wide compute subgroups {wave64_cs}");
        let queue = device.get_device_queue(qf, 0);
        let present_queue = two_queues.then(|| Mutex::new(device.get_device_queue(qf, 1)));
        let readback_queue = rb_queue.then(|| Mutex::new(device.get_device_queue(qf, rb_index)));
        let bind_queue = bind_queue.then(|| Mutex::new(device.get_device_queue(qf, bind_index)));
        let mem_props = instance.get_physical_device_memory_properties(pdev);
        let img_bind_sem = {
            let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None).map_err(|e| format!("vkCreateSemaphore (timeline): {e}"))?
        };
        let ctx = Ctx {
            surface_i: ash::khr::surface::Instance::new(&entry, &instance),
            win32_i: ash::khr::win32_surface::Instance::new(&entry, &instance),
            swapchain_d: ash::khr::swapchain::Device::new(&instance, &device),
            push_desc: ash::khr::push_descriptor::Device::new(&instance, &device),
            // Imported guest memory (zero-copy) is opt-in (SOTC_ZERO_COPY=1): with it the
            // GPU device is lost ~20 s into Shadow of the Colossus' boot on this host (a copy
            // out of an imported range; cause not yet found). Without it every access goes
            // through staging copies.
            ext_host: (host_import && std::env::var("SOTC_ZERO_COPY").is_ok_and(|v| v == "1"))
                .then(|| ash::ext::external_memory_host::Device::new(&instance, &device)),
            mem_budget,
            cond_render: cond_render.then(|| ash::ext::conditional_rendering::Device::new(&instance, &device)),
            device_fault: device_fault.then(|| ash::ext::device_fault::Device::new(&instance, &device)),
            checkpoints: checkpoints.then(|| ash::nv::device_diagnostic_checkpoints::Device::new(&instance, &device)),
            calibrated: calibrated.then(|| ash::ext::calibrated_timestamps::Device::new(&instance, &device)),
            sparse,
            sparse_images,
            img_bind_sem,
            img_bind_value: std::sync::atomic::AtomicU64::new(0),
            img_bind_done: std::sync::atomic::AtomicU64::new(0),
            bind_queue,
            fse,
            clip_cull,
            occl_precise,
            depth_bounds,
            mirror_clamp,
            wave64_cs,
            denorm_flush32,
            barycentric,
            min_lod,
            subgroup_size,
            max_reconverge,
            multi_draw,
            push_max,
            entry,
            instance,
            pdev,
            device,
            queue: Mutex::new(queue),
            present_queue,
            readback_queue,
            queue_family: qf,
            mem_props,
            limits: {
                // (Shaders' LDS fits the device's workgroup memory.)
                gcn::translate::LDS_MAX_BYTES.store(props.limits.max_compute_shared_memory_size, std::sync::atomic::Ordering::Relaxed);
                props.limits
            },
            device_name,
            validation,
        };
        crate::gpu::life::init();
        crate::info!("Vulkan device: {} (queue family {qf}, validation {}, sparse buffers {}, sparse images {}, present queue {}, readback queue {}, bind queue {})", ctx.device_name, validation, ctx.sparse, ctx.sparse_images, ctx.present_queue.is_some(), ctx.readback_queue.is_some(), ctx.bind_queue.is_some());
        for i in 0..mem_props.memory_heap_count as usize {
            let h = mem_props.memory_heaps[i];
            let types: Vec<String> = (0..mem_props.memory_type_count as usize).filter(|&t| mem_props.memory_types[t].heap_index as usize == i).map(|t| format!("{:?}", mem_props.memory_types[t].property_flags)).collect();
            crate::info!("Vulkan memory heap {i}: {} MiB {:?}; types [{}]", h.size >> 20, h.flags, types.join("; "));
        }
        {
            let exts = ctx.instance.enumerate_device_extension_properties(pdev).unwrap_or_default();
            let has = |n: &CStr| exts.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == n);
            let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
            ctx.instance.get_physical_device_properties2(pdev, &mut p2);
            crate::info!(
                "Vulkan limits: maxMemoryAllocationCount {}, maxComputeWorkGroupCount {:?}, maxStorageBufferRange {:#x}, minStorageBufferOffsetAlignment {}, external_memory_host {} (import alignment {:#x}), buffer_device_address {}, graphics_pipeline_library {}, shader_object {}",
                ctx.limits.max_memory_allocation_count,
                ctx.limits.max_compute_work_group_count,
                ctx.limits.max_storage_buffer_range,
                ctx.limits.min_storage_buffer_offset_alignment,
                has(ash::ext::external_memory_host::NAME),
                host.min_imported_host_pointer_alignment,
                has(ash::khr::buffer_device_address::NAME),
                has(ash::ext::graphics_pipeline_library::NAME),
                has(ash::ext::shader_object::NAME)
            );
        }
        CTX.set(ctx).ok();
        latency::init(self::ctx(), reflex, anti_lag);
        Ok(())
    }
}

/// Control `memmap <MiB>`: how the process's commit changes with a
/// device-local allocation of `bytes` (made, its commit measured, bound to a
/// buffer, measured again, freed).
pub fn commit_probe(bytes: u64) {
    let Some(c) = try_ctx() else { return };
    let before = crate::mem::process_commit();
    let Some(ty) = c.memory_type(!0, vk::MemoryPropertyFlags::DEVICE_LOCAL) else { return };
    let ai = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(ty);
    let Ok(mem) = (unsafe { c.device.allocate_memory(&ai, None) }) else {
        crate::warn!("memmap: device-local allocation of {} MiB failed", bytes >> 20);
        return;
    };
    let allocated = crate::mem::process_commit();
    let bi = vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST).sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buf = unsafe { c.device.create_buffer(&bi, None) }.ok();
    if let Some(b) = buf {
        unsafe { c.device.bind_buffer_memory(b, mem, 0) }.ok();
    }
    let bound = crate::mem::process_commit();
    unsafe {
        if let Some(b) = buf {
            c.device.destroy_buffer(b, None);
        }
        c.device.free_memory(mem, None);
    }
    let after = crate::mem::process_commit();
    let d = |a: u64| (a as i64 - before as i64) as f64 / (1 << 20) as f64;
    crate::info!(
        "memmap: a device-local allocation of {} MiB (memory type {ty}): the process's commit {:+.0} MiB once allocated, {:+.0} MiB bound to a buffer, {:+.0} MiB after freeing it",
        bytes >> 20,
        d(allocated),
        d(bound),
        d(after)
    );
}

impl Ctx {
    /// A GPU timestamp and the performance counter read together
    /// (VK_EXT_calibrated_timestamps; `timeline`).
    pub fn calibrate(&self) -> Option<(u64, i64)> {
        let d = self.calibrated.as_ref()?;
        let infos = [
            vk::CalibratedTimestampInfoEXT::default().time_domain(vk::TimeDomainEXT::DEVICE),
            vk::CalibratedTimestampInfoEXT::default().time_domain(vk::TimeDomainEXT::QUERY_PERFORMANCE_COUNTER),
        ];
        let (ts, _) = unsafe { d.get_calibrated_timestamps(&infos) }.ok()?;
        Some((ts[0], ts[1] as i64))
    }

    /// Device-local memory: (this process's usage, its budget) in bytes from
    /// VK_EXT_memory_budget (None without it). The budget accounts for what
    /// other processes use; beyond it the OS pages video memory.
    pub fn vram(&self) -> Option<(u64, u64)> {
        if !self.mem_budget {
            return None;
        }
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        {
            let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
            unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut p2) };
        }
        let (mut used, mut budget) = (0, 0);
        for i in 0..self.mem_props.memory_heap_count as usize {
            if self.mem_props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                used += b.heap_usage[i];
                budget += b.heap_budget[i];
            }
        }
        Some((used, budget.min(vram_cap().unwrap_or(u64::MAX))))
    }

    pub fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem_props.memory_type_count)
            .find(|&i| bits & (1 << i) != 0 && self.usable_type(i) && self.mem_props.memory_types[i as usize].property_flags.contains(want))
    }

    /// Whether the port may allocate from memory type `i`: not AMD's
    /// device-coherent ones (VK_AMD_device_coherent_memory: they need a
    /// feature the port does not enable, and the GPU does not cache them)
    /// nor protected ones (protected memory is not enabled either). Types
    /// are matched by the flags they contain, and AMD's drivers list such
    /// types with DEVICE_LOCAL and HOST_VISIBLE among their flags.
    fn usable_type(&self, i: u32) -> bool {
        let avoid = vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD | vk::MemoryPropertyFlags::PROTECTED;
        !self.mem_props.memory_types[i as usize].property_flags.intersects(avoid)
    }

    /// Allocates memory (recorded with the caller's source location for the
    /// VRAM report; release it with `free`).
    #[track_caller]
    pub fn alloc(&self, req: vk::MemoryRequirements, want: vk::MemoryPropertyFlags) -> Result<vk::DeviceMemory, String> {
        let ty = self.memory_type(req.memory_type_bits, want).ok_or("no suitable memory type")?;
        let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        let mem = match unsafe { self.device.allocate_memory(&ai, None) } {
            Ok(m) => m,
            // Video memory full (cards with little of it): system memory
            // where the resource may live there - slower, not lost.
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) if want.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) => {
                let rest = want & !vk::MemoryPropertyFlags::DEVICE_LOCAL;
                let sys = (0..self.mem_props.memory_type_count).find(|&i| {
                    let t = self.mem_props.memory_types[i as usize];
                    req.memory_type_bits & (1 << i) != 0 && self.usable_type(i) && t.property_flags.contains(rest) && !self.mem_props.memory_heaps[t.heap_index as usize].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                });
                let Some(sys) = sys else { return Err(format!("vkAllocateMemory({}): out of video memory", req.size)) };
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| crate::warn!("video memory full: allocations go to system memory from now on where they can (slower)"));
                let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(sys);
                let m = unsafe { self.device.allocate_memory(&ai, None) }.map_err(|e| format!("vkAllocateMemory({}) in system memory: {e}", req.size))?;
                let heap = self.mem_props.memory_types[sys as usize].heap_index as usize;
                let local = self.mem_props.memory_heaps[heap].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
                ALLOCS.lock().insert(vk::Handle::as_raw(m), (req.size, local, std::panic::Location::caller()));
                note_mem(req.size as i64, local, std::panic::Location::caller());
                return Ok(m);
            }
            Err(e) => return Err(format!("vkAllocateMemory({}): {e}", req.size)),
        };
        let heap = self.mem_props.memory_types[ty as usize].heap_index as usize;
        let local = self.mem_props.memory_heaps[heap].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let live = {
            let mut a = ALLOCS.lock();
            a.insert(vk::Handle::as_raw(mem), (req.size, local, std::panic::Location::caller()));
            note_mem(req.size as i64, local, std::panic::Location::caller());
            a.len() as u64
        };
        // (Each image has an allocation of its own: First Antenna holds
        // ~2,200. Some drivers allow 4,096 at once - AMD's on Windows.)
        if live * 4 >= self.limits.max_memory_allocation_count as u64 * 3 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::warn!("{live} device memory allocations, three quarters of the device's limit ({})", self.limits.max_memory_allocation_count));
        }
        Ok(mem)
    }

    /// A dedicated allocation for `image` (VkMemoryDedicatedAllocateInfo: the
    /// driver asked for one, e.g. for render targets' compression), device-local
    /// where it can be, else in system memory as `alloc` falls back.
    #[track_caller]
    pub fn alloc_dedicated(&self, req: vk::MemoryRequirements, image: vk::Image) -> Result<vk::DeviceMemory, String> {
        let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let system = (0..self.mem_props.memory_type_count).find(|&i| {
            let t = self.mem_props.memory_types[i as usize];
            req.memory_type_bits & (1 << i) != 0 && self.usable_type(i) && !self.mem_props.memory_heaps[t.heap_index as usize].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        });
        let types = [self.memory_type(req.memory_type_bits, local), system];
        let mut last = String::from("no suitable memory type");
        for ty in types.into_iter().flatten() {
            let mut ded = vk::MemoryDedicatedAllocateInfo::default().image(image);
            let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut ded);
            match unsafe { self.device.allocate_memory(&ai, None) } {
                Ok(mem) => {
                    let heap = self.mem_props.memory_types[ty as usize].heap_index as usize;
                    let on_device = self.mem_props.memory_heaps[heap].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
                    ALLOCS.lock().insert(vk::Handle::as_raw(mem), (req.size, on_device, std::panic::Location::caller()));
                    note_mem(req.size as i64, on_device, std::panic::Location::caller());
                    return Ok(mem);
                }
                Err(e) => last = format!("vkAllocateMemory(dedicated, {}): {e}", req.size),
            }
        }
        Err(last)
    }

    /// Allocates `size` bytes of memory type `ty` without `alloc`'s fallback to
    /// system memory (recorded like `alloc`'s; release it with `free`): image
    /// blocks (`suballoc`), whose callers fall back per image instead.
    #[track_caller]
    pub fn alloc_type(&self, size: u64, ty: u32) -> Option<vk::DeviceMemory> {
        let ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty);
        let mem = unsafe { self.device.allocate_memory(&ai, None) }.ok()?;
        let heap = self.mem_props.memory_types[ty as usize].heap_index as usize;
        let local = self.mem_props.memory_heaps[heap].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        ALLOCS.lock().insert(vk::Handle::as_raw(mem), (size, local, std::panic::Location::caller()));
        note_mem(size as i64, local, std::panic::Location::caller());
        Some(mem)
    }

    /// Live allocations made through `alloc` and `alloc_type`.
    pub fn allocation_count(&self) -> usize {
        ALLOCS.lock().len()
    }

    /// Frees memory from `alloc` (or imported).
    pub fn free(&self, mem: vk::DeviceMemory) {
        crate::gpu::sparsecheck::memory_freed(vk::Handle::as_raw(mem));
        if let Some((size, local, at)) = ALLOCS.lock().remove(&vk::Handle::as_raw(mem)) {
            note_mem(-(size as i64), local, at);
        }
        unsafe { self.device.free_memory(mem, None) };
    }

    /// Device-local memory this process holds through `alloc`, by allocating
    /// source location: (total bytes, [(location, bytes, allocations)]
    /// largest first).
    pub fn local_allocations(&self) -> (u64, Vec<(String, u64, usize)>) {
        let mut by: std::collections::HashMap<String, (u64, usize)> = std::collections::HashMap::new();
        let mut total = 0;
        for &(size, local, at) in ALLOCS.lock().values() {
            if local {
                total += size;
                let e = by.entry(format!("{}:{}", at.file().rsplit(['/', '\\']).next().unwrap_or("?"), at.line())).or_default();
                e.0 += size;
                e.1 += 1;
            }
        }
        let mut v: Vec<(String, u64, usize)> = by.into_iter().map(|(k, (b, n))| (k, b, n)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        (total, v)
    }

    /// Memory this process holds through `alloc` in system memory (host
    /// heaps: host-visible buffers, and what `alloc` moved there when video
    /// memory was full): (total bytes, [(location, bytes, allocations)]
    /// largest first).
    pub fn system_allocations(&self) -> (u64, Vec<(String, u64, usize)>) {
        let mut by: std::collections::HashMap<String, (u64, usize)> = std::collections::HashMap::new();
        let mut total = 0;
        for &(size, local, at) in ALLOCS.lock().values() {
            if !local {
                total += size;
                let e = by.entry(format!("{}:{}", at.file().rsplit(['/', '\\']).next().unwrap_or("?"), at.line())).or_default();
                e.0 += size;
                e.1 += 1;
            }
        }
        let mut v: Vec<(String, u64, usize)> = by.into_iter().map(|(k, (b, n))| (k, b, n)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        (total, v)
    }

    /// Device-local buffer (not host-visible).
    #[track_caller]
    pub fn device_buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
        unsafe {
            let bi = vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buf = self.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
            crate::gpu::life::created(crate::gpu::life::BUFFER, vk::Handle::as_raw(buf), size);
            let req = self.device.get_buffer_memory_requirements(buf);
            let mem = self.alloc(req, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            self.device.bind_buffer_memory(buf, mem, 0).map_err(|e| format!("bind buffer: {e}"))?;
            Ok((buf, mem))
        }
    }

    /// Imports existing host memory [ptr, ptr+size) (page aligned) as a GPU
    /// buffer (VK_EXT_external_memory_host): the GPU reads and writes it in place.
    pub fn import_host(&self, ptr: u64, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
        let ext = self.ext_host.as_ref().ok_or("VK_EXT_external_memory_host not available")?;
        let ht = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        unsafe {
            let mut props = vk::MemoryHostPointerPropertiesEXT::default();
            let r = (ext.fp().get_memory_host_pointer_properties_ext)(self.device.handle(), ht, ptr as *const std::ffi::c_void, &mut props);
            if r != vk::Result::SUCCESS {
                return Err(format!("vkGetMemoryHostPointerPropertiesEXT: {r}"));
            }
            let mut ebi = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
            let bi = vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE).push_next(&mut ebi);
            let buf = self.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
            crate::gpu::life::created(crate::gpu::life::BUFFER, vk::Handle::as_raw(buf), size);
            let req = self.device.get_buffer_memory_requirements(buf);
            let bits = req.memory_type_bits & props.memory_type_bits;
            let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let ty = self
                .memory_type(bits, hv | vk::MemoryPropertyFlags::HOST_CACHED)
                .or_else(|| self.memory_type(bits, hv))
                .or_else(|| self.memory_type(bits, vk::MemoryPropertyFlags::empty()));
            let Some(ty) = ty else {
                self.device.destroy_buffer(buf, None);
                return Err(format!("no memory type for imported host memory (bits {bits:#x})"));
            };
            let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(ht).host_pointer(ptr as *mut std::ffi::c_void);
            let ai = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty).push_next(&mut imp);
            let mem = match self.device.allocate_memory(&ai, None) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(buf, None);
                    return Err(format!("vkAllocateMemory(import {size:#x}): {e}"));
                }
            };
            if let Err(e) = self.device.bind_buffer_memory(buf, mem, 0) {
                self.device.destroy_buffer(buf, None);
                self.device.free_memory(mem, None);
                return Err(format!("bind imported buffer: {e}"));
            }
            Ok((buf, mem))
        }
    }

    /// Host-visible, coherent buffer (staging / per-draw data).
    #[track_caller]
    pub fn host_buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8), String> {
        unsafe {
            let bi = vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buf = self.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer: {e}"))?;
            crate::gpu::life::created(crate::gpu::life::BUFFER, vk::Handle::as_raw(buf), size);
            let req = self.device.get_buffer_memory_requirements(buf);
            // Prefer cached host memory: results are read back by the CPU
            // (buffer write-back), which is very slow from write-combined memory.
            let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let mem = self.alloc(req, hv | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|_| self.alloc(req, hv))?;
            self.device.bind_buffer_memory(buf, mem, 0).map_err(|e| format!("bind buffer: {e}"))?;
            let ptr = self.device.map_memory(mem, 0, size, vk::MemoryMapFlags::empty()).map_err(|e| format!("map: {e}"))? as *mut u8;
            Ok((buf, mem, ptr))
        }
    }

    /// A buffer whose memory is bound later block by block (`bind_sparse`):
    /// the buffer and the block size (its memory alignment).
    pub fn sparse_buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::MemoryRequirements), String> {
        let bi = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY);
        unsafe {
            let buf = self.device.create_buffer(&bi, None).map_err(|e| format!("vkCreateBuffer (sparse): {e}"))?;
            crate::gpu::life::created(crate::gpu::life::BUFFER, vk::Handle::as_raw(buf), size);
            Ok((buf, self.device.get_buffer_memory_requirements(buf)))
        }
    }

    /// Binds memory blocks into sparse buffers on the queue; `signal` is
    /// signalled once bound (the next submission waits for it).
    pub fn bind_sparse(&self, binds: &[(vk::Buffer, Vec<vk::SparseMemoryBind>)], signal: vk::Semaphore) -> Result<(), String> {
        let infos: Vec<vk::SparseBufferMemoryBindInfo> = binds.iter().map(|(b, v)| vk::SparseBufferMemoryBindInfo::default().buffer(*b).binds(v)).collect();
        let sig = [signal];
        let bi = vk::BindSparseInfo::default().buffer_binds(&infos).signal_semaphores(&sig);
        // (SOTC_GPU_DIAG: each bind with a fence, watched -- `sparse_binds_check`;
        // SOTC_GPU_DIAG_FENCE=0 leaves the fences out, as without diagnostics.)
        static FENCED: OnceLock<bool> = OnceLock::new();
        let fenced = *FENCED.get_or_init(|| std::env::var("SOTC_GPU_DIAG_FENCE").map_or(true, |v| v != "0"));
        let fence = if self.checkpoints.is_some() && fenced { bind_fence(self) } else { vk::Fence::null() };
        let t0 = std::time::Instant::now();
        let q = self.queue.lock();
        let r = unsafe { self.device.queue_bind_sparse(*q, &[bi], fence) }.map_err(|e| format!("vkQueueBindSparse: {e}"));
        drop(q);
        if r.is_ok() {
            crate::gpu::sparsecheck::binds(binds);
        }
        {
            let mut l = LAST_BINDS.lock();
            if l.len() >= 6 {
                l.pop_front();
            }
            let (n, unbinds) = binds.iter().fold((0usize, 0usize), |(n, u), (_, v)| (n + v.len(), u + v.iter().filter(|b| b.memory == vk::DeviceMemory::null()).count()));
            l.push_back((t0, t0.elapsed().as_micros() as u64, binds.len(), n, unbinds));
        }
        if fence != vk::Fence::null() {
            if r.is_ok() {
                let (mut n, mut unbinds, mut bytes) = (0usize, 0usize, 0u64);
                for (_, v) in binds {
                    n += v.len();
                    unbinds += v.iter().filter(|b| b.memory == vk::DeviceMemory::null()).count();
                    bytes += v.iter().map(|b| b.size).sum::<u64>();
                }
                let bufs: Vec<String> = binds.iter().take(4).map(|(b, _)| format!("{b:?}")).collect();
                let what = format!("{} buffer(s) [{}{}], {n} blocks ({unbinds} unbound), {} KiB", binds.len(), bufs.join(", "), if binds.len() > 4 { ", .." } else { "" }, bytes >> 10);
                BINDS_PENDING.lock().push(PendingBind { fence, at: std::time::Instant::now(), what, logged: false });
            } else {
                unsafe { self.device.destroy_fence(fence, None) };
            }
        }
        r
    }

    pub fn submit(&self, cmd: vk::CommandBuffer, wait: &[(vk::Semaphore, vk::PipelineStageFlags)], signal: &[vk::Semaphore], fence: vk::Fence) -> Result<(), String> {
        self.submit_cmds(&[cmd], wait, signal, fence)
    }

    /// `submit` of several command buffers, executed in order.
    pub fn submit_cmds(&self, cmds: &[vk::CommandBuffer], wait: &[(vk::Semaphore, vk::PipelineStageFlags)], signal: &[vk::Semaphore], fence: vk::Fence) -> Result<(), String> {
        self.submit_to(&self.queue, cmds, wait, signal, fence)
    }

    /// Waits for a submitted `fence` through timeouts, for up to two minutes:
    /// Ok once it signals, Err for a lost device or after that long. A wait
    /// is not taken as done when it times out -- a suspended PC, a slow GPU
    /// -- and one that returns at once without the fence (AMD's Windows
    /// drivers answer a wait for a fence not yet submitted so) pauses before
    /// the next (adapted from another port 0.7.2, its GitHub issue #7).
    pub fn wait_fence(&self, fence: vk::Fence, what: &str) -> Result<(), vk::Result> {
        let t0 = std::time::Instant::now();
        let mut told = false;
        loop {
            let t = std::time::Instant::now();
            match unsafe { self.device.wait_for_fences(&[fence], true, 1_000_000_000) } {
                Ok(()) => {
                    if told {
                        crate::warn!("{what}: the fence signalled after {:.1} s", t0.elapsed().as_secs_f64());
                    }
                    return Ok(());
                }
                Err(vk::Result::TIMEOUT) if t0.elapsed() < std::time::Duration::from_secs(120) => {
                    if t.elapsed() < std::time::Duration::from_millis(1) {
                        std::thread::sleep(std::time::Duration::from_micros(500));
                    }
                    if !told && t0.elapsed() > std::time::Duration::from_secs(10) {
                        told = true;
                        crate::warn!("{what}: still waiting for a fence after 10 s (a GPU hang, a suspended PC or a very slow GPU)");
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Several batches in one vkQueueSubmit on the main queue, in order, each
    /// with its waits and command buffers; `fence` signals after all of them
    /// (`rec`'s merged submissions, `tune par_merge`).
    /// The value of `img_bind_sem` a submission to the main queue now must
    /// wait for (0: none) -- the last bind handed to a queue, unless done
    /// already: a wait for another queue's signal cost ~0.5 ms of the GPU's
    /// time even when met (`sotc --sparse-probe`).
    fn bind_wait(&self) -> u64 {
        use std::sync::atomic::Ordering;
        let issued = self.img_bind_value.load(Ordering::Acquire);
        if issued == 0 || issued <= self.img_bind_done.load(Ordering::Relaxed) {
            return 0;
        }
        let done = unsafe { self.device.get_semaphore_counter_value(self.img_bind_sem) }.unwrap_or(0);
        self.img_bind_done.fetch_max(done, Ordering::Relaxed);
        if done >= issued { 0 } else { issued }
    }

    pub fn submit_batches(&self, batches: &[(&[(vk::Semaphore, vk::PipelineStageFlags)], &[vk::CommandBuffer])], fence: vk::Fence) -> Result<(), String> {
        let q = self.queue.lock();
        // (Behind the image binds handed to a queue so far and not done, each
        // batch: `bind_image_sparse`.)
        let bind = self.bind_wait();
        let extra = (bind != 0).then_some((self.img_bind_sem, vk::PipelineStageFlags::ALL_COMMANDS));
        let ws: Vec<Vec<vk::Semaphore>> = batches.iter().map(|b| b.0.iter().map(|w| w.0).chain(extra.map(|e| e.0)).collect()).collect();
        let wst: Vec<Vec<vk::PipelineStageFlags>> = batches.iter().map(|b| b.0.iter().map(|w| w.1).chain(extra.map(|e| e.1)).collect()).collect();
        let vals: Vec<Vec<u64>> = ws.iter().map(|w| (0..w.len()).map(|i| if extra.is_some() && i + 1 == w.len() { bind } else { 0 }).collect()).collect();
        let mut ts: Vec<vk::TimelineSemaphoreSubmitInfo> = vals.iter().map(|v| vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(v)).collect();
        let infos: Vec<vk::SubmitInfo> = batches
            .iter()
            .zip(ts.iter_mut())
            .enumerate()
            .map(|(i, (b, t))| {
                let si = vk::SubmitInfo::default().command_buffers(b.1).wait_semaphores(&ws[i]).wait_dst_stage_mask(&wst[i]);
                if extra.is_some() { si.push_next(t) } else { si }
            })
            .collect();
        unsafe { self.device.queue_submit(*q, &infos, fence) }.map_err(|e| format!("vkQueueSubmit ({} batches): {e}", batches.len()))
    }

    /// `submit_cmds` to a given queue (`queue` or `present_queue`).
    pub fn submit_to(&self, queue: &Mutex<vk::Queue>, cmds: &[vk::CommandBuffer], wait: &[(vk::Semaphore, vk::PipelineStageFlags)], signal: &[vk::Semaphore], fence: vk::Fence) -> Result<(), String> {
        let mut ws: Vec<vk::Semaphore> = wait.iter().map(|w| w.0).collect();
        let mut wst: Vec<vk::PipelineStageFlags> = wait.iter().map(|w| w.1).collect();
        let q = queue.lock();
        // (On the main queue, behind the image binds handed to it so far:
        // `bind_image_sparse`.)
        let bind = if std::ptr::eq(queue, &self.queue) { self.bind_wait() } else { 0 };
        let mut vals: Vec<u64> = Vec::new();
        if bind != 0 {
            ws.push(self.img_bind_sem);
            wst.push(vk::PipelineStageFlags::ALL_COMMANDS);
            vals.resize(ws.len(), 0);
            *vals.last_mut().expect("a wait") = bind;
        }
        let mut ts = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&vals);
        let si = vk::SubmitInfo::default().command_buffers(cmds).wait_semaphores(&ws).wait_dst_stage_mask(&wst).signal_semaphores(signal);
        let si = if bind != 0 { si.push_next(&mut ts) } else { si };
        unsafe { self.device.queue_submit(*q, &[si], fence) }.map_err(|e| format!("vkQueueSubmit: {e}"))
    }

    /// Memory bound to sparse-resident images' levels and mip tails
    /// (`tune tex_sparse`), on the bind queue where there is one (else the
    /// main queue): the bind signals the next value of `img_bind_sem`, and a
    /// submission to the main queue handed over after it waits for that value
    /// unless the bind is done already (`bind_wait`) -- a batch of any
    /// renderer that uses the image is submitted after its bind (the image is
    /// registered once the bind is queued: `render::Renderer::sparse_bind_levels`).
    pub fn bind_image_sparse(&self, binds: &[ImageBind]) -> Result<(), String> {
        let iinfos: Vec<vk::SparseImageMemoryBindInfo> = binds.iter().filter(|b| !b.levels.is_empty()).map(|b| vk::SparseImageMemoryBindInfo::default().image(b.image).binds(&b.levels)).collect();
        let oinfos: Vec<vk::SparseImageOpaqueMemoryBindInfo> = binds.iter().filter(|b| !b.tail.is_empty()).map(|b| vk::SparseImageOpaqueMemoryBindInfo::default().image(b.image).binds(&b.tail)).collect();
        if iinfos.is_empty() && oinfos.is_empty() {
            return Ok(());
        }
        let sig = [self.img_bind_sem];
        let q = self.bind_queue.as_ref().unwrap_or(&self.queue).lock();
        let value = self.img_bind_value.load(std::sync::atomic::Ordering::Acquire) + 1;
        let vals = [value];
        let mut ts = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
        let bi = vk::BindSparseInfo::default().image_binds(&iinfos).image_opaque_binds(&oinfos).signal_semaphores(&sig).push_next(&mut ts);
        let r = unsafe { self.device.queue_bind_sparse(*q, &[bi], vk::Fence::null()) }.map_err(|e| format!("vkQueueBindSparse (images): {e}"));
        if r.is_ok() {
            self.img_bind_value.store(value, std::sync::atomic::Ordering::Release);
        }
        r
    }
}
