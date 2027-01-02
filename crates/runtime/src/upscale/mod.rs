//! The game's temporal anti-aliasing replaced by a maker's upscaler (settings.txt `upscaling`: `dlss`, `fsr`, `xess`), at the size the game draws at
//! (`upscaling_quality = native`: DLAA, FSR Native AA, XeSS Native AA) or from below the screen's size up to it (the other qualities).
//!
//! The game's TAA (marker `TemporalAA`: one compute dispatch) reads the lit scene (RGBA16F, before exposure), the stencil copy (bits 2 to 5: marks of each point), the
//! reversed depth, the exposure its ComputeExposure pass wrote (a buffer's first float), the motion vectors (RG16F in UV units: its history at uv - mv) and its history; it
//! writes the exposed, anti-aliased scene (RGBA16F; alpha: its history's counter << 4 | the marks), which the frame's other steps read. `native::taa` finds all that and calls
//! `run_native` where the dispatch would be: the depth as R32F (`programs/depth.comp`), the upscaler from the scene into an image of the port's, and `programs/picture.comp`,
//! which writes the game's output from it, times the exposure, the marks in its alpha, and, when upscaling, the picture at the screen's size for the frame's last draws.
//!
//! The jitter: the game's own (Halton 2,3 over 8 frames, eboot 0xbb950: the table at 0xfa0580, its NDC offset scale * (2j - 1) with scale 0.5 or 1 per pixel), caught where its
//! view stores it (0xbbbb1), taken along with each dispatch (`capture`).
//!
//! The makers' libraries are the player's, from their SDKs (DLSS: NVIDIA's `nvngx_dlss.dll` with the driver's NGX; FSR: AMD's signed `amd_fidelityfx_loader_vk.dll` and
//! `amd_fidelityfx_upscaler_vk.dll`; XeSS: Intel's `libxess.dll`), looked for in the upscalers folders (`sotc_config::Paths::upscalers`).
//!
//! **One that can't be had never keeps the game from starting** (after another port, 0.3.1). A device that can't be made with what they ask for is made with less, on the same card: without DLSS
//! first, then without XeSS (`Extras::less`); AMD's asks for nothing and always stays. Where the driver ended the program in that call, the next start goes without DLSS (`sotc_config::trials`). In the place of one
//! that isn't there, or fails while the game runs, AMD's makes the picture, else the game's own TAA (`settle`), and the player is told. It stays in the lists, and chosen again it is tried again.

use ash::vk;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};

/// The renderer's device, on which the upscalers work, given by `use_device` before anything here is used.
pub struct Vkx {
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub push_desc: ash::khr::push_descriptor::Device,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// Runs something while the renderer uses none of its queues.
    alone: Alone,
}

pub type Alone = Box<dyn Fn(&mut dyn FnMut()) + Send + Sync>;

impl Vkx {
    pub fn new(instance: &ash::Instance, pdev: vk::PhysicalDevice, device: &ash::Device, alone: Alone) -> Vkx {
        // SAFETY: a physical device of that instance.
        let memory = unsafe { instance.get_physical_device_memory_properties(pdev) };
        Vkx { instance: instance.clone(), pdev, device: device.clone(), push_desc: ash::khr::push_descriptor::Device::new(instance, device), memory, alone }
    }

    /// `f` while nobody else uses any of the device's queues (Vulkan wants whoever uses one to see to that).
    pub fn alone<T>(&self, f: impl FnOnce() -> T) -> T {
        let (mut f, mut r) = (Some(f), None);
        (self.alone)(&mut || r = f.take().map(|f| f()));
        r.expect("run once")
    }

    /// Memory of a kind `want` names for an image of ours (a few per session: each its own).
    pub fn alloc(&self, req: vk::MemoryRequirements, want: vk::MemoryPropertyFlags) -> Result<vk::DeviceMemory, String> {
        let ty = (0..self.memory.memory_type_count)
            .find(|&i| req.memory_type_bits & (1 << i) != 0 && self.memory.memory_types[i as usize].property_flags.contains(want))
            .ok_or("no suitable memory type")?;
        let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        // SAFETY: plain allocation.
        unsafe { self.device.allocate_memory(&ai, None) }.map_err(|e| e.to_string())
    }

    pub fn free(&self, m: vk::DeviceMemory) {
        // SAFETY: memory `alloc` gave, no longer used (the callers wait for the device first).
        unsafe { self.device.free_memory(m, None) };
    }
}

static VKX: std::sync::OnceLock<Vkx> = std::sync::OnceLock::new();

/// What the renderer's device needs for the upscalers: the instance and device extensions NGX and XeSS ask for (those the
/// device has), push descriptors for the port's own kernels here, the features XeSS asks for.
pub struct Extras;

impl gnm::gpu::Extras for Extras {
    fn instance(&self) -> Vec<std::ffi::CString> {
        dlss::extensions().0.into_iter().chain(xess::instance_extensions()).collect()
    }
    fn device(&self, i: vk::Instance, p: vk::PhysicalDevice) -> Vec<std::ffi::CString> {
        let mut l: Vec<std::ffi::CString> = dlss::extensions().1.into_iter().chain(xess::device_extensions(i, p)).collect();
        l.push(ash::khr::push_descriptor::NAME.to_owned());
        crate::info!("upscaler: the device asked for {:?}", l);
        l
    }
    fn features(&self, i: vk::Instance, p: vk::PhysicalDevice) -> Vec<(vk::StructureType, *const std::ffi::c_void)> {
        xess::device_features(i, p)
    }
    /// NVIDIA's driver takes the memory DLSS runs on in this one call, and may end the program in it. (`SOTC_DLSS_DEVICE`, tests: `refuse`, as if the driver said no; `crash`, as if it faulted; `hold`, time to end
    /// it from outside. `SOTC_XESS_DEVICE=refuse`: no with XeSS's as well.)
    fn making(&self, with: &[&std::ffi::CStr], make: &mut dyn FnMut()) {
        let test = |k: &str| std::env::var(k).unwrap_or_default();
        if asks(Method::Xess) && test("SOTC_XESS_DEVICE") == "refuse" {
            return;
        }
        if !with.contains(&c"VK_NVX_binary_import") {
            // (Nobody needs that place.)
            return crate::mem::with_room_for_dlss(true, make);
        }
        trials().begin(DLSS, "the graphics device made with what DLSS asks for");
        match test("SOTC_DLSS_DEVICE").as_str() {
            "refuse" => {}
            // SAFETY: it faults on purpose.
            "crash" => unsafe { std::ptr::without_provenance_mut::<u64>(8).write_volatile(0) },
            "hold" => std::thread::sleep(std::time::Duration::from_secs(30)),
            _ => crate::mem::with_room_for_dlss(false, make),
        }
        trials().over(DLSS);
    }
    /// The one that asks for the most is left out next.
    fn less(&self, why: &str) -> bool {
        let Some(m) = [Method::Dlss, Method::Xess].into_iter().find(|m| asks(*m)) else { return false };
        crate::info!("memory: {}", crate::mem::low_places());
        leave_out(m, why);
        true
    }
}

/// Those this run goes without, and why: the device was made without what they ask for, so they can't be had before the next start.
static OUT: Mutex<Vec<(Method, String)>> = Mutex::new(Vec::new());
pub(crate) fn out(m: Method) -> Option<String> {
    OUT.lock().iter().find(|o| o.0 == m).map(|o| o.1.clone())
}
fn leave_out(m: Method, why: &str) {
    crate::warn!("upscaler: {} is left out this time: {why}", m.vendor_name());
    OUT.lock().push((m, why.to_string()));
}
/// Whether one asks for something of the device that is made next.
fn asks(m: Method) -> bool {
    out(m).is_none()
        && match m {
            Method::Dlss => !dlss::extensions().1.is_empty(),
            Method::Xess => folders().iter().any(|d| d.join("libxess.dll").is_file()),
            _ => false,
        }
}

/// The names the notes about them have.
const DLSS: &str = "dlss";
const XESS: &str = "xess";
fn trials() -> sotc_config::trials::Trials {
    sotc_config::paths::Paths::current().trials()
}

/// Before the device is made: whether anything speaks against asking for what DLSS wants.
pub fn before_the_device() {
    // (Intel's library was asked at the last start and never answered: `xess::answer`.)
    if let Some(step) = trials().ended(XESS, env!("CARGO_PKG_VERSION"), crate::process_alive) {
        leave_out(Method::Xess, &format!("its library gave no answer at the last start ({step})"));
    }
    let Some(now) = dlss::driver() else { return };
    if let Some(step) = trials().ended(DLSS, &format!("{now} {}", env!("CARGO_PKG_VERSION")), crate::process_alive) {
        leave_out(Method::Dlss, &format!("the last start with it ended in NVIDIA's driver ({step})"));
    } else if !crate::mem::has_room_for_dlss() {
        leave_out(Method::Dlss, "something else in this process, an overlay or a recorder, holds the memory NVIDIA's driver needs for it");
        crate::info!("memory: {}", crate::mem::low_places());
    }
}
/// It is made: noted for the launcher, which offers DLSS all the same and says that it didn't start.
pub fn after_the_device() {
    trials().lacks(DLSS, out(Method::Dlss).as_deref());
}

/// Why one can't be had now, where the player can do something about it: it stands in the lists all the same.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lack {
    /// NVIDIA's own file for DLSS isn't there, on a card that can do it.
    File,
    /// The device couldn't be made with it: the next start may try it again.
    Start,
}
pub fn lack(m: Method) -> Option<Lack> {
    match m {
        Method::Dlss if !rtx() || !dlss::has_ngx() => None,
        Method::Dlss if out(m).is_none() && !has_dlss_file() => Some(Lack::File),
        _ => out(m).map(|_| Lack::Start),
    }
}
/// The player has the next start try it again as if nothing had been. (Until then AMD's goes on in its place.)
static NEXT: AtomicU8 = AtomicU8::new(0);
pub fn next_time(m: Method) {
    NEXT.fetch_or(1 << m as u8, Ordering::Relaxed);
    match m {
        Method::Dlss => trials().again(DLSS),
        Method::Xess => trials().again(XESS),
        _ => {}
    }
}
pub fn waits_for_next(m: Method) -> bool {
    NEXT.load(Ordering::Relaxed) & (1 << m as u8) != 0
}

/// Whether a vendor's upscaler is chosen in the settings (the renderer's device is then made for them).
pub fn chosen() -> bool {
    Method::from_setting(crate::config::settings().upscaling) != Method::Game || std::env::var("SOTC_UPSCALER").is_ok()
}

/// Whether any vendor's library lies in the upscalers folders: the renderer's device is made for them then (a quarter of a
/// second), so that the player can choose one while playing.
pub fn any() -> bool {
    ["nvngx_dlss.dll", "amd_fidelityfx_upscaler_vk.dll", "libxess.dll"].iter().any(|n| folders().iter().any(|d| d.join(n).is_file()))
}

/// The renderer's device for the upscalers (once, before their first use).
pub fn use_device(v: Vkx) {
    if VKX.set(v).is_err() {
        crate::warn!("upscaler: a device was given twice");
    }
}

/// Whether a device is there for them.
fn has_device() -> bool {
    VKX.get().is_some()
}

pub(crate) fn ctx() -> &'static Vkx {
    VKX.get().expect("an upscaler without a device")
}

pub mod dlss;
pub mod fsr;
mod queues;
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

    pub fn from_setting(a: sotc_config::settings::Upscaling) -> Method {
        use sotc_config::settings::Upscaling;
        match a {
            Upscaling::Off => Method::Game,
            Upscaling::Dlss => Method::Dlss,
            Upscaling::Fsr => Method::Fsr,
            Upscaling::Xess => Method::Xess,
        }
    }

    /// The method's name for a backend's sizes: its native mode's, or the
    /// upscaling's with the render scale.
    pub fn name_for(self, k: Key) -> String {
        if k.render == k.output {
            return self.name().to_string();
        }
        let vendor = match self {
            Method::Game => "the game's TAA",
            Method::Dlss => "DLSS",
            Method::Fsr => "FSR",
            Method::Xess => "XeSS",
        };
        format!("{vendor} upscaling ({:.0}%)", k.render.0 as f32 * 100.0 / k.output.0.max(1) as f32)
    }

    pub fn vendor_name(self) -> &'static str {
        match self {
            Method::Game => "The game's TAA",
            Method::Dlss => "NVIDIA DLSS",
            Method::Fsr => "AMD FSR",
            Method::Xess => "Intel XeSS",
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

/// How large the scene is drawn, as a share of the picture's size (1: as large, or larger).
pub fn render_scale() -> f32 {
    let s = crate::window::sizes();
    (s.render.0 as f32 / s.output.0.max(1) as f32).min(1.0)
}

/// Whether it is drawn smaller.
pub fn upscaling() -> bool {
    crate::window::upscaling()
}

/// The texture LOD bias for the pixel shaders' implicit-LOD reads (f32
/// bits; 0 none): upscaling's log2(render / output), scaled by `tune
/// ups_lod_bias` (percent) -- the vendors' guides' bias, so textures keep
/// the output size's detail (`Spec::lod_bias`).
pub fn lod_bias_bits() -> u32 {
    if !upscaling() {
        return 0;
    }
    let pct = crate::tune::get(crate::tune::UPS_LOD_BIAS).clamp(0, 200) as f32 / 100.0;
    let b = render_scale().log2() * pct;
    if b.abs() < 0.01 { 0 } else { b.to_bits() }
}

/// The one the player has chosen, and the one at work: the same, or what stands in for it.
static CHOSEN: AtomicU8 = AtomicU8::new(0);
static METHOD: AtomicU8 = AtomicU8::new(0);
/// Methods that failed since they were chosen (bit per method).
static FAILED: AtomicU8 = AtomicU8::new(0);
/// None can work in this run (`install`).
static NONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_method(m: Method) {
    if CHOSEN.swap(m as u8, Ordering::Relaxed) != m as u8 {
        // (Chosen again, one that failed is tried again.)
        FAILED.fetch_and(!(1 << m as u8), Ordering::Relaxed);
    }
    settle();
}

/// The chosen one goes to work; where it can't be had AMD's in its place, which every card can do, else the game's own TAA. The player is told once (a notice over the picture).
fn settle() {
    static TOLD: Mutex<Option<(Method, Method)>> = Mutex::new(None);
    let works = |m: Method| m == Method::Game || FAILED.load(Ordering::Relaxed) & (1 << m as u8) == 0 && available(m).is_ok();
    let chosen = Method::from_u8(CHOSEN.load(Ordering::Relaxed));
    let m = [chosen, Method::Fsr, Method::Game].into_iter().find(|m| works(*m)).unwrap_or(Method::Game);
    if METHOD.swap(m as u8, Ordering::Relaxed) != m as u8 {
        let k = Key { render: crate::window::render_size(), output: crate::window::output_size() };
        crate::info!("upscaler: {}{}", m.name_for(k), if m == chosen { String::new() } else { format!(" in place of {}", chosen.vendor_name()) });
    }
    let told = (m != chosen).then_some((chosen, m));
    if std::mem::replace(&mut *TOLD.lock(), told) != told && m != chosen && !waits_for_next(chosen) {
        let instead = if m == Method::Fsr { format!("{} is used instead.", m.vendor_name()) } else { "It stays off for now.".into() };
        crate::achievements::notice(&format!("{} can't be used here.", chosen.vendor_name()), &instead);
    }
    update_jitter();
}

/// A method that failed: another takes its place until it is chosen again.
fn mark_failed(m: Method) {
    FAILED.fetch_or(1 << m as u8, Ordering::Relaxed);
    settle();
}

/// The one at work.
pub fn method() -> Method {
    Method::from_u8(METHOD.load(Ordering::Relaxed))
}

/// Whether the title's TAA is to be replaced now.
pub fn wanted() -> bool {
    method() != Method::Game && !NONE.load(Ordering::Relaxed)
}

/// The folders the vendors' libraries are looked for in.
fn folders() -> Vec<std::path::PathBuf> {
    sotc_config::paths::Paths::current().upscalers()
}

/// Whether a card of this maker and name can do DLSS (the driver has the last word, `available`).
pub fn is_rtx(vendor: u32, name: &str) -> bool {
    vendor == 0x10DE && name.contains("RTX")
}
/// The same of the renderer's card, once there is one.
pub fn rtx() -> bool {
    has_device() && {
        let c = ctx();
        // SAFETY: a plain question about the renderer's card.
        let p = unsafe { c.instance.get_physical_device_properties(c.pdev) };
        is_rtx(p.vendor_id, &p.device_name_as_c_str().unwrap_or_default().to_string_lossy())
    }
}

/// Whether NVIDIA's own file for DLSS is there.
pub fn has_dlss_file() -> bool {
    std::iter::once(sotc_config::paths::Paths::current().exe_dir.clone()).chain(folders()).any(|d| d.join("nvngx_dlss.dll").is_file())
}

/// Whether `m` can run on this PC as far as can be told before its first
/// use (the PC menu lists those): its libraries are present, and for DLSS
/// an NVIDIA graphics card whose driver has NGX. Err: why not.
pub fn available(m: Method) -> Result<(), String> {
    if m != Method::Game && !has_device() {
        return Err("the renderer started without the upscalers (chosen after the start: from the next start)".into());
    }
    if let Some(why) = out(m) {
        return Err(format!("{} was left out of this start: {why}", m.vendor_name()));
    }
    let has = |name: &str| folders().iter().any(|d| d.join(name).is_file());
    match m {
        Method::Game => Ok(()),
        Method::Fsr => {
            if has("amd_fidelityfx_loader_vk.dll") && has("amd_fidelityfx_upscaler_vk.dll") {
                microsofts().map_err(|n| format!("AMD FSR {n}"))
            } else {
                Err("AMD FSR's libraries are not in the upscalers folder".into())
            }
        }
        Method::Xess => if has("libxess.dll") { microsofts().map_err(|n| format!("Intel XeSS {n}")) } else { Err("Intel XeSS's libxess.dll is not in the upscalers folder".into()) },
        Method::Dlss => {
            let c = ctx();
            if unsafe { c.instance.get_physical_device_properties(c.pdev) }.vendor_id != 0x10DE {
                return Err("NVIDIA DLSS needs an NVIDIA RTX graphics card".into());
            }
            if !dlss::has_ngx() {
                return Err("this NVIDIA driver has no NGX (DLSS needs an RTX card and a recent driver)".into());
            }
            if has_dlss_file() { Ok(()) } else { Err("NVIDIA's nvngx_dlss.dll is not in the upscalers folder (see the readme: it is not included)".into()) }
        }
    }
}

/// What AMD's and Intel's libraries are built upon: Microsoft's runtime for C++, which nearly every PC has from some other program, but a fresh Windows doesn't. (After another port.
/// `SOTC_NO_RUNTIME=1`: as if it weren't there.)
fn microsofts() -> Result<(), String> {
    let system = std::env::var_os("SystemRoot").map(|r| std::path::Path::new(&r).join("System32"));
    let beside = sotc_config::paths::Paths::current().exe_dir.clone();
    let there = |n: &str| system.iter().chain([&beside]).chain(&folders()).any(|d| d.join(n).is_file());
    let without = std::env::var_os("SOTC_NO_RUNTIME").is_some();
    match ["msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"].into_iter().find(|n| without || !there(n)) {
        None => Ok(()),
        Some(n) => Err(format!("needs Microsoft's Visual C++ runtime, which this PC lacks ({n})")),
    }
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

/// `vmovlps [rbx+80h],xmm0`: the view's jitter stored (the call before it
/// returned it; its argument at [rbp-30h], the scale).
const SITE: (u64, &[u8]) = (0xbbbb1, &[0xc5, 0xf8, 0x13, 0x83, 0x80, 0x00, 0x00, 0x00]);

/// The jitter's caller (0xbbb00): `vmovss xmm0,[rcx+rax*4]` takes its scale
/// per pixel from {0.5, 1.0} at 0xfa06e0 by a mode byte (eax; 0 in this
/// build: +-0.25 px), and `mov rdi,r14; vdivss xmm0,xmm1,xmm0` follows its
/// phase count (`mov edx,8`; the jitter function takes up to 47 of its
/// 48-entry Halton (2,3) table, eboot 0xbb950).
const SCALE_SITE: (u64, &[u8]) = (0xbbb50, &[0xc5, 0xfa, 0x10, 0x04, 0x81]);
const PHASES_SITE: (u64, &[u8]) = (0xbbb96, &[0x4c, 0x89, 0xf7, 0xc5, 0xf2, 0x5e, 0xc0]);

/// A vendor upscaler's jitter (`update_jitter`): nonzero = the scale 1.0
/// (samples over the whole pixel, +-0.5 px) and `JITTER_PHASES` phases --
/// NVIDIA's guide: 8 x (output / render)^2 -- instead of the title's 0.5
/// and 8, which its own TAA keeps.
static JITTER_FULL: AtomicU8 = AtomicU8::new(0);
static JITTER_PHASES: AtomicU32 = AtomicU32::new(8);
/// Both jitter detours are in.
static JITTER_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The jitter for the method in use (its choice and failures) and the scene's size.
pub fn update_jitter() {
    if !JITTER_OK.load(Ordering::Relaxed) || crate::tune::get(crate::tune::UPSCALE_JITTER) & 8 != 0 {
        JITTER_FULL.store(0, Ordering::Relaxed);
        return;
    }
    let full = wanted();
    let s = render_scale().max(0.25);
    let phases = ((8.0 / (s * s)).round() as u32).clamp(8, 47);
    JITTER_PHASES.store(phases, Ordering::Relaxed);
    if JITTER_FULL.swap(full as u8, Ordering::Relaxed) != full as u8 {
        crate::info!("upscaler: the title's jitter {}", if full { format!("over the whole pixel in {phases} phases") } else { "as the title's (+-0.25 px, 8 phases)".into() });
    }
}

/// At load (title_patches::apply).
pub fn install(p: &mut crate::patch::Patcher) {
    let scale = p.detour(SCALE_SITE.0, SCALE_SITE.1, |at| {
        use iced_x86::code_asm::*;
        let ef = |e: IcedError| e.to_string();
        let mut a = CodeAssembler::new(64).map_err(ef)?;
        let mut keep = a.create_label();
        // (r11 is free here: the next call clobbers it.)
        a.mov(r11, JITTER_FULL.as_ptr() as u64).map_err(ef)?;
        a.cmp(byte_ptr(r11), 0).map_err(ef)?;
        a.je(keep).map_err(ef)?;
        a.mov(eax, 1).map_err(ef)?;
        a.set_label(&mut keep).map_err(ef)?;
        a.nop().map_err(ef)?;
        a.assemble(at).map_err(ef)
    });
    let phases = p.detour(PHASES_SITE.0, PHASES_SITE.1, |at| {
        use iced_x86::code_asm::*;
        let ef = |e: IcedError| e.to_string();
        let mut a = CodeAssembler::new(64).map_err(ef)?;
        let mut keep = a.create_label();
        a.mov(r11, JITTER_FULL.as_ptr() as u64).map_err(ef)?;
        a.cmp(byte_ptr(r11), 0).map_err(ef)?;
        a.je(keep).map_err(ef)?;
        a.mov(r11, JITTER_PHASES.as_ptr() as u64).map_err(ef)?;
        a.mov(edx, dword_ptr(r11)).map_err(ef)?;
        a.set_label(&mut keep).map_err(ef)?;
        a.nop().map_err(ef)?;
        a.assemble(at).map_err(ef)
    });
    match scale.and(phases) {
        Ok(_) => {
            JITTER_OK.store(true, Ordering::Relaxed);
            update_jitter();
        }
        // (Both or neither: the title's own jitter then.)
        Err(e) => crate::warn!("upscaler: the title's jitter not widened ({e}): its own for every method"),
    }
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
        NONE.store(true, Ordering::Relaxed);
    }
}

/// The latest jitter (NDC x, y as f32 bits), for the dispatch being recorded.
pub fn capture() -> u64 {
    JITTER[0].load(Ordering::Relaxed) as u64 | (JITTER[1].load(Ordering::Relaxed) as u64) << 32
}

/// A jitter (`capture`) in points at `size`, as the makers take it: where within a point the frame's samples lie (`tune ups_jitter` flips signs).
fn jitter_px_of(j: u64, size: (u32, u32)) -> (f32, f32) {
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
    /// What the game's own smoothing goes by where rain, smoke and the like lie over the scene (`native/programs/inputs.comp`).
    pub seen_through: vk::ImageView,
    /// The exposure's binding and its dword index there.
    pub exposure: vk::DescriptorBufferInfo,
    pub exposure_index: u32,
    pub output_view: vk::ImageView,
    /// Upscaling: the picture at the screen's size, which the frame's last steps go on with, and its size
    /// (`native::taa`); the title's output then gets it brought down.
    pub large: Option<(vk::ImageView, (u32, u32))>,
}

/// What a vendor upscaler gets each frame.
pub struct Frame<'a> {
    pub color: &'a Img,
    pub mv: &'a Img,
    /// The depth as R32F (the port's copy).
    pub depth: &'a Img,
    /// R8: how much the present picture counts more than the past (FSR's reactive mask, XeSS's responsive one, DLSS's bias towards the present colour).
    pub mask: &'a Img,
    /// The port's RGBA16F image it writes.
    pub output: &'a Img,
    /// The render size (the inputs' region) and the output size.
    pub size: (u32, u32),
    pub out_size: (u32, u32),
    pub jitter: (f32, f32),
    pub mv_scale: (f32, f32),
    pub reset: bool,
    pub dt_ms: f32,
}

/// What a backend is made for: the size it reads and the one it writes. (Its input is the lit scene before exposure, light without an upper end.)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Key {
    pub render: (u32, u32),
    pub output: (u32, u32),
}

/// How much of what the game says of rain, smoke and the like the upscalers are told, a share as f32 bits (`upscaler mask PERCENT`; 0: nothing, as before 2026-12-25).
pub static MASKS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0x3F80_0000);

trait Backend: Send {
    fn evaluate(&mut self, cb: vk::CommandBuffer, f: &Frame) -> Result<(), String>;
}

/// Held while a vendor's library makes something or lets it go: they aren't made for two threads at once (Intel's takes over a second to begin; in another port
///  port whoever went through the choices faster than that had it fault).
static ONE: Mutex<()> = Mutex::new(());

/// What an upscaler no longer uses: recordings made so far may still name it, sent or not.
enum Old {
    Backend(Box<dyn Backend>),
    Image(Own),
}
static OLD: Mutex<Vec<(gnm::gpu::Point, Old)>> = Mutex::new(Vec::new());

impl Old {
    fn gone(self) {
        match self {
            Old::Backend(b) => {
                let _one = ONE.lock();
                drop(b);
            }
            Old::Image(i) => i.destroy(),
        }
    }
}

/// Lets it go once the device is done with everything recorded so far (`sweep`).
fn let_go(x: Old) {
    match crate::native::card() {
        Some(g) => OLD.lock().push((g.point(), x)),
        None => x.gone(),
    }
}

/// Now and then: what is over of that, on a thread of its own (a library may take its time).
fn sweep() {
    let Some(g) = crate::native::card() else { return };
    let mut l = OLD.lock();
    if l.is_empty() {
        return;
    }
    let mut over = Vec::new();
    let mut i = 0;
    while i < l.len() {
        if g.passed(&mut l[i].0) { over.push(l.remove(i).1) } else { i += 1 }
    }
    drop(l);
    if !over.is_empty() {
        let _ = std::thread::Builder::new().name("upscaler gone".into()).spawn(move || over.into_iter().for_each(Old::gone));
    }
}

fn make(m: Method, k: Key) -> Result<Box<dyn Backend>, String> {
    let _one = ONE.lock();
    match m {
        Method::Fsr => Ok(Box::new(fsr::Fsr::new(k)?)),
        Method::Dlss => Ok(Box::new(dlss::Dlss::new(k)?)),
        Method::Xess => Ok(Box::new(xess::Xess::new(k)?)),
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
    _set_layout: vk::DescriptorSetLayout,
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
        Ok(Kernel { _set_layout: set_layout, layout, pipeline })
    }
}

struct Kernels {
    inputs: Kernel,
    picture: Kernel,
}

struct Images {
    /// The render size and the upscaler's output's.
    size: ((u32, u32), (u32, u32)),
    depth: Own,
    /// The scene and its motion without anything that is no number.
    color: Own,
    motion: Own,
    output: Own,
    /// Where the present picture counts more than the past.
    mask: Own,
    /// Not yet in GENERAL layout.
    fresh: bool,
}

#[derive(Default)]
struct State {
    kernels: Option<Kernels>,
    images: Option<Images>,
    backend: Option<(Method, Key, Box<dyn Backend>)>,
    /// GPU frame of the last replaced TAA, and when.
    last: Option<(u64, std::time::Instant)>,
    frames: u64,
    /// Milliseconds from the engine's frame before to its last.
    dt: f32,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// A backend being made on a thread of its own, and one made, not yet taken into use: a vendor's library starting and its context
/// being made take seconds (DLSS 3 to 5, FSR 1.9, XeSS 1.6 on this PC), which the first frame with the method stood still for. As
/// another port does with its upscalers, the game's own anti-aliasing runs until it is made.
/// (Answered with None: somebody chose another one before its turn came.)
type Making = std::sync::mpsc::Receiver<Option<Result<Box<dyn Backend>, String>>>;
type Made = Option<(Method, Key, Box<dyn Backend>)>;
static MAKING: Mutex<(Option<(Method, Key, Making)>, Made)> = Mutex::new((None, None));
/// The method and sizes the backend in use was made for (`code`; 0: none), read at each TAA without `STATE`'s lock.
static IN_USE: AtomicU64 = AtomicU64::new(0);

fn code(m: Method, k: Key) -> u64 {
    let d = |v: u32, at: u32| (v as u64 & 0x3FFF) << at;
    (m as u64 + 1) | d(k.render.0, 8) | d(k.render.1, 22) | d(k.output.0, 36) | d(k.output.1, 50)
}

/// The backend made for `m` and `k`, if one is waiting.
fn take_made(m: Method, k: Key) -> Option<Box<dyn Backend>> {
    let mut g = MAKING.lock();
    if g.1.as_ref().is_some_and(|x| x.0 == m && x.1 == k) { g.1.take().map(|x| x.2) } else { None }
}

/// Whether the chosen method's backend from `size` to `output` is made (at the game's TAA; the same size:
/// native anti-aliasing): if not, it is begun on a thread of its own, once, and the game's own anti-aliasing runs meanwhile.
pub fn ready_for(size: (u32, u32), output: (u32, u32)) -> bool {
    let m = method();
    let k = Key { render: size, output };
    if IN_USE.load(Ordering::Relaxed) == code(m, k) {
        return true;
    }
    let mut g = MAKING.lock();
    let answer = g.0.as_ref().map(|(mm, kk, rx)| (*mm, *kk, rx.try_recv()));
    match answer {
        Some((mm, kk, Ok(Some(Ok(b))))) => {
            crate::info!("upscaler: {} made on a thread of its own, in use from the next frame", mm.name_for(kk));
            // (One made and never taken into use: no recording names it.)
            if let Some((_, _, unused)) = g.1.replace((mm, kk, b)) {
                let _ = std::thread::Builder::new().name("upscaler gone".into()).spawn(move || Old::Backend(unused).gone());
            }
            g.0 = None;
        }
        Some((_, _, Ok(None))) => g.0 = None,
        Some((mm, _, Ok(Some(Err(e))))) => {
            crate::warn!("upscaler: {} could not be made ({e})", mm.vendor_name());
            mark_failed(mm);
            g.0 = None;
        }
        Some((mm, _, Err(std::sync::mpsc::TryRecvError::Disconnected))) => {
            mark_failed(mm);
            g.0 = None;
        }
        _ => {}
    }
    if g.1.as_ref().is_some_and(|x| x.0 == m && x.1 == k) {
        return true;
    }
    if g.0.as_ref().is_none_or(|x| x.0 != m || x.1 != k) {
        let (send, receive) = std::sync::mpsc::channel();
        let started = std::thread::Builder::new().name("upscaler".into()).spawn(move || {
            // (One after another; what is no longer wished for when its turn comes isn't made.)
            static TURN: Mutex<()> = Mutex::new(());
            let _turn = TURN.lock();
            if method() != m {
                let _ = send.send(None);
                return;
            }
            let t = std::time::Instant::now();
            // (The device is made for them only where their folder has any: a library beside the program alone isn't enough.)
            let r = if has_device() { make(m, k) } else { Err("the renderer started without the upscalers".into()) };
            crate::info!("upscaler: {} made in {} ms on a thread of its own{}", m.name_for(k), t.elapsed().as_millis(), if r.is_err() { " (failed)" } else { "" });
            if let Err(std::sync::mpsc::SendError(Some(Ok(b)))) = send.send(Some(r)) {
                // (Nobody waits for it any more.)
                Old::Backend(b).gone();
            }
        });
        match started {
            Ok(_) => g.0 = Some((m, k, receive)),
            Err(e) => {
                crate::warn!("upscaler: no thread to make {} on ({e})", m.vendor_name());
                mark_failed(m);
            }
        }
    }
    false
}

thread_local! {
    /// Which picture between two of the engine's frames is recorded on this thread (1 the first); 0: none, a frame of the engine's.
    static PICTURE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
/// How many of them the upscaler has made since the engine's last frame.
static SINCE: AtomicU32 = AtomicU32::new(0);

/// Records commands of picture `k` behind the engine's last frame (`native::between`).
pub fn for_picture(k: u32, f: impl FnOnce()) {
    PICTURE.set(k);
    f();
    PICTURE.set(0);
}

/// Which picture behind the engine's last frame is recorded now; 0: the frame itself.
pub fn picture() -> u32 {
    PICTURE.get()
}

/// Which part of the motion it is told an upscaler's own last picture hasn't seen yet. A picture between is told how far all has gone since the
/// engine's frame before it, but the one before it was already on that way; and so for the engine's next frame.
fn went() -> f32 {
    match PICTURE.get() {
        0 => 1.0 / (SINCE.swap(0, Ordering::Relaxed) + 1) as f32,
        k => {
            SINCE.store(k, Ordering::Relaxed);
            1.0 / k as f32
        }
    }
}

/// Where the game's TAA would have run: the chosen upscaler's frame into `cb` (`native::taa`), with the
/// jitter the game had stored when it recorded the dispatch (`capture`) and the method that was ready then (`m`: the player may have
/// chosen another since, which isn't made yet). If that one was given up since, the scene as it is.
pub fn run_native(cb: vk::CommandBuffer, m: Method, i: &Inputs, ndc: u64) {
    if FAILED.load(Ordering::Relaxed) & (1 << m as u8) == 0 {
        run(cb, m, i, jitter_px_of(ndc, i.size));
    } else {
        let mut g = STATE.lock();
        let st = g.get_or_insert_with(State::default);
        if let Err(e) = st.plain(cb, i) {
            crate::warn!("upscaler: the plain copy failed ({e})");
        }
    }
}

fn run(cb: vk::CommandBuffer, m: Method, i: &Inputs, jitter: (f32, f32)) {
    sweep();
    let mut g = STATE.lock();
    let st = g.get_or_insert_with(State::default);
    if let Err(e) = st.run(cb, m, i, jitter) {
        crate::warn!("upscaler: {} failed ({e})", m.vendor_name());
        mark_failed(m);
        if let Some(old) = st.backend.take() {
            let_go(Old::Backend(old.2));
        }
        IN_USE.store(0, Ordering::Relaxed);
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

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }
}

/// New images of the port's into GENERAL layout.
fn layout_general(cb: vk::CommandBuffer, images: &[vk::Image]) {
    let b: Vec<vk::ImageMemoryBarrier> = images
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
                .subresource_range(color_range())
        })
        .collect();
    unsafe { ctx().device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &b) };
}

fn image_info(view: vk::ImageView) -> vk::DescriptorImageInfo {
    vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::GENERAL }
}

impl State {
    fn kernels(&mut self) -> Result<&Kernels, String> {
        if self.kernels.is_none() {
            let (s, o) = (vk::DescriptorType::SAMPLED_IMAGE, vk::DescriptorType::STORAGE_IMAGE);
            let words = |b: &[u8]| -> Vec<u32> { b.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect() };
            // SAFETY: programs of the port's own, with the bindings they were written with.
            let (inputs, picture) = unsafe {
                (
                    kernel(&words(include_bytes!("../native/programs/inputs.spv")), &[s, s, s, o, o, o, s, o], 12)?,
                    kernel(&words(include_bytes!("../native/programs/picture.spv")), &[s, s, vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::STORAGE_IMAGE], 28)?,
                )
            };
            self.kernels = Some(Kernels { inputs, picture });
        }
        Ok(self.kernels.as_ref().unwrap())
    }

    fn images(&mut self, cb: vk::CommandBuffer, size: (u32, u32), out: (u32, u32)) -> Result<(), String> {
        if self.images.as_ref().is_some_and(|i| i.size == (size, out)) {
            return Ok(());
        }
        if let Some(old) = self.images.take() {
            // (A new size: the old ones may still be in flight.)
            for o in [old.depth, old.color, old.motion, old.output, old.mask] {
                let_go(Old::Image(o));
            }
        }
        let mut l = Vec::with_capacity(5);
        for (s, f) in [(size, vk::Format::R32_SFLOAT), (size, vk::Format::R16G16B16A16_SFLOAT), (size, vk::Format::R16G16_SFLOAT), (out, vk::Format::R16G16B16A16_SFLOAT), (size, vk::Format::R8_UNORM)] {
            match Own::new(s.0, s.1, f) {
                Ok(o) => l.push(o),
                Err(e) => {
                    l.into_iter().for_each(|o: Own| o.destroy());
                    return Err(e);
                }
            }
        }
        let [depth, color, motion, output, mask] = <[Own; 5]>::try_from(l).ok().expect("five pictures");
        self.images = Some(Images { size: (size, out), depth, color, motion, output, mask, fresh: true });
        self.layouts(cb);
        Ok(())
    }

    /// The new images into GENERAL layout.
    fn layouts(&mut self, cb: vk::CommandBuffer) {
        let Some(im) = self.images.as_mut().filter(|i| i.fresh) else { return };
        layout_general(cb, &[im.depth.img.image, im.color.img.image, im.motion.img.image, im.output.img.image, im.mask.img.image]);
        im.fresh = false;
    }

    /// The backend for `m` and `k`, made anew when either changed (history
    /// reset: true).
    fn backend(&mut self, m: Method, k: Key) -> Result<bool, String> {
        if self.backend.as_ref().is_some_and(|b| b.0 == m && b.1 == k) {
            return Ok(false);
        }
        if let Some(old) = self.backend.take() {
            let_go(Old::Backend(old.2));
        }
        let t0 = std::time::Instant::now();
        // (Made on a thread of its own already: `ready_for`.)
        let b = match take_made(m, k) {
            Some(b) => b,
            None => make(m, k)?,
        };
        IN_USE.store(code(m, k), Ordering::Relaxed);
        crate::info!("upscaler: {} from {}x{} to {}x{} ({:.0} ms to set up)", m.name_for(k), k.render.0, k.render.1, k.output.0, k.output.1, t0.elapsed().as_secs_f64() * 1e3);
        self.backend = Some((m, k, b));
        self.frames = 0;
        Ok(true)
    }

    /// The time since the last upscaled frame and whether the history is
    /// stale (a pause of the TAA: menus, loads).
    fn timing(&mut self) -> (f32, bool) {
        let frame = crate::picture::FRAMES.load(Ordering::Relaxed);
        let now = std::time::Instant::now();
        let r = match self.last {
            Some((f, t)) => ((now - t).as_secs_f32() * 1e3, frame > f + 4),
            None => (16.7, false),
        };
        self.last = Some((frame, now));
        self.frames += 1;
        (r.0.clamp(1.0, 100.0), r.1)
    }

    fn mv_scale(size: (u32, u32)) -> (f32, f32) {
        let mt = crate::tune::get(crate::tune::UPSCALE_MV);
        (if mt & 1 != 0 { size.0 as f32 } else { -(size.0 as f32) }, if mt & 2 != 0 { size.1 as f32 } else { -(size.1 as f32) })
    }

    /// What the upscaler gets, into pictures of the port's own: the depth as plain numbers, the scene and its motion without anything that is no number.
    fn inputs(&mut self, cb: vk::CommandBuffer, i: &Inputs) -> Result<(), String> {
        let (w, h) = i.size;
        let c = ctx();
        let k = &self.kernels()?.inputs;
        let (pipeline, layout) = (k.pipeline, k.layout);
        let im = self.images.as_ref().ok_or("no pictures for the inputs")?;
        barrier(cb);
        unsafe {
            c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            let src = [i.depth_view, i.color.view, i.mv.view].map(|v| [image_info(v)]);
            let dst = [im.depth.img.view, im.color.img.view, im.motion.img.view].map(|v| [image_info(v)]);
            let (through, mask) = ([image_info(i.seen_through)], [image_info(im.mask.img.view)]);
            let mut w0 = [vk::WriteDescriptorSet::default(); 8];
            w0[6] = vk::WriteDescriptorSet::default().dst_binding(6).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&through);
            w0[7] = vk::WriteDescriptorSet::default().dst_binding(7).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&mask);
            for k in 0..3 {
                w0[k] = vk::WriteDescriptorSet::default().dst_binding(k as u32).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&src[k]);
                w0[k + 3] = vk::WriteDescriptorSet::default().dst_binding(k as u32 + 3).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&dst[k]);
            }
            c.push_desc.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &w0);
            let pc: Vec<u8> = [w, h, MASKS.load(Ordering::Relaxed)].iter().flat_map(|v| v.to_le_bytes()).collect();
            c.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            c.device.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
        }
        barrier(cb);
        Ok(())
    }

    fn run(&mut self, cb: vk::CommandBuffer, m: Method, i: &Inputs, jitter: (f32, f32)) -> Result<(), String> {
        let (w, h) = i.size;
        let to = i.large.map_or(i.size, |l| l.1);
        let key = Key { render: i.size, output: to };
        self.kernels()?;
        self.images(cb, i.size, to)?;
        let mut reset = self.backend(m, key)?;
        let between = PICTURE.get() > 0;
        let went = went();
        // (A picture between follows the frame it was drawn from: its time is a part of that one's.)
        let (dt_ms, stale) = if between { (self.dt, false) } else { self.timing() };
        self.dt = dt_ms;
        let dt_ms = (dt_ms * went).max(1.0);
        reset |= stale;
        self.inputs(cb, i)?;
        let im = self.images.as_ref().unwrap();
        let s = Self::mv_scale(i.size);
        let f = Frame { color: &im.color.img, mv: &im.motion.img, depth: &im.depth.img, mask: &im.mask.img, output: &im.output.img, size: i.size, out_size: to, jitter, mv_scale: (s.0 * went, s.1 * went), reset, dt_ms };
        let out = im.output.img.view;
        let (_, _, b) = self.backend.as_mut().unwrap();
        b.evaluate(cb, &f)?;
        barrier(cb);
        match i.large {
            Some((large, size)) => {
                self.picture(cb, (out, to), (large, size), i, false)?;
                self.picture(cb, (out, to), (i.output_view, i.size), i, true)?;
                barrier(cb);
            }
            None => {
                self.picture(cb, (out, i.size), (i.output_view, i.size), i, true)?;
                barrier(cb);
            }
        }
        if self.frames <= 3 || self.frames % 3600 == 0 {
            let up = if i.large.is_some() { format!(" to {}x{}", to.0, to.1) } else { String::new() };
            crate::info!("upscaler: {} frame {} at {w}x{h}{up}, jitter ({:.3}, {:.3}) px{}", m.name_for(key), self.frames, jitter.0, jitter.1, if reset { ", history reset" } else { "" });
        }
        Ok(())
    }

    /// A picture times the frame's exposure into another, larger or smaller (`native/programs/picture.comp`); `marked`: with the
    /// title's per-pixel flags in the alpha. The caller waits for what comes after.
    fn picture(&mut self, cb: vk::CommandBuffer, from: (vk::ImageView, (u32, u32)), to: (vk::ImageView, (u32, u32)), i: &Inputs, marked: bool) -> Result<(), String> {
        let c = ctx();
        let k = &self.kernels()?.picture;
        let (w, h) = to.1;
        unsafe {
            c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, k.pipeline);
            let (a, s, e, o) = ([image_info(from.0)], [image_info(i.stencil_view)], [i.exposure], [image_info(to.0)]);
            let wr = [
                vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&a),
                vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&s),
                vk::WriteDescriptorSet::default().dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&e),
                vk::WriteDescriptorSet::default().dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&o),
            ];
            c.push_desc.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, k.layout, 0, &wr);
            // (Alpha's upper bits: the title's history counter, full.)
            let pc: Vec<u8> = [w, h, from.1.0, from.1.1, i.exposure_index, marked as u32, 0xF0].iter().flat_map(|v| v.to_le_bytes()).collect();
            c.device.cmd_push_constants(cb, k.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            c.device.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
        }
        Ok(())
    }

    /// The scene into the title's output without anti-aliasing (a failed
    /// upscaler's frame).
    fn plain(&mut self, cb: vk::CommandBuffer, i: &Inputs) -> Result<(), String> {
        barrier(cb);
        if let Some(large) = i.large {
            self.picture(cb, (i.color.view, i.size), large, i, false)?;
        }
        self.picture(cb, (i.color.view, i.size), (i.output_view, i.size), i, true)?;
        barrier(cb);
        Ok(())
    }
}
