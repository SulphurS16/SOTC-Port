//! The renderer: the game's graphics calls, textures and programs taken over where its engine makes them and drawn natively (`gnm` on `gpu`). What is replaced and why:
//! docs/native/PLAN.md, GNM.md, BACKEND.md, WAITS.md.

mod angles;
mod between;
mod view;
mod buffers;
mod calls;
mod decals;
mod eye;
mod drapes;
mod far;
mod fog;
mod film;
mod frame;
mod hitches;
mod hold;
mod hops;
pub mod hung;
pub mod hud;
pub mod latency;
pub mod lods;
pub mod loading;
mod look;
mod taa;
pub mod memory;
mod own;
pub mod rays;
mod particles;
pub mod pool;
pub mod patches;
pub(crate) mod patch;
mod room;
mod statics;
pub mod strands;
pub mod prepare;
pub mod targets;
mod textures;
pub mod camera;
mod shared;
mod showing;
mod moments;
mod sounds;
mod tendrils;
mod timeline;
mod watching;
mod water;
mod waves;
mod wishes;
pub mod heat;

use std::sync::OnceLock;

/// What the last word of a T# holds that has no texture: entries that name nothing.
const NO_TEXTURE: u32 = 0;

fn window(a: u64) -> usize {
    (a >> 32) as usize % gnm::shaders::WINDOWS as usize
}
/// What is read from this file waits for whatever others want from the disk, the game's own loading before all. (Another port has it so: `sys::thread::stand_back`.)
fn stands_back(f: &std::fs::File) {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::{FILE_IO_PRIORITY_HINT_INFO, FileIoPriorityHintInfo, IoPriorityHintLow, SetFileInformationByHandle};
        // (The system takes it at an address of eight only.)
        #[repr(align(8))]
        struct Hint(FILE_IO_PRIORITY_HINT_INFO);
        let h = Hint(FILE_IO_PRIORITY_HINT_INFO { PriorityHint: IoPriorityHintLow });
        // SAFETY: an open file of ours, and a structure of the size told.
        if unsafe { SetFileInformationByHandle(f.as_raw_handle(), FileIoPriorityHintInfo, (&raw const h.0).cast(), size_of::<FILE_IO_PRIORITY_HINT_INFO>() as u32) } == 0 {
            crate::info!("native: the kept programs are read like any file ({})", std::io::Error::last_os_error());
        }
    }
    #[cfg(not(windows))]
    let _ = f;
}

static CORE: OnceLock<&'static gnm::Core> = OnceLock::new();
/// The file that says for which card, driver and translator all known programs were prepared, and what goes into it.
static PREPARED: OnceLock<(std::path::PathBuf, String)> = OnceLock::new();
/// The file of kept programs is read once from beginning to end, so that the system has it at hand: what is brought ready lies all over it, some ten thousand places, for which a hard disk would
/// need a minute and more. (On this PC it is in the system's memory after the first start; after the PC itself was started it isn't.)
fn read_through(file: std::path::PathBuf) {
    let _ = std::thread::Builder::new().name("kept programs".into()).spawn(move || {
        use std::io::Read;
        let (t, mut b, mut n) = (std::time::Instant::now(), vec![0u8; 8 << 20], 0usize);
        let Ok(mut f) = std::fs::File::open(&file) else { return };
        stands_back(&f);
        while let Ok(k @ 1..) = f.read(&mut b) {
            n += k;
        }
        crate::info!("native: the kept programs were read through: {} MiB in {} ms", n >> 20, t.elapsed().as_millis());
    });
}
/// While programs are brought from the disk to be held ready: other programs may fill the PC meanwhile, and what isn't there yet stays on the disk then. (Every two seconds.)
fn memory_for_programs() {
    use std::sync::atomic::Ordering::Relaxed;
    let p = core().programs;
    if p.rests.load(Relaxed) || p.settled() {
        return;
    }
    let free = crate::hwprobe::memory_mib().1;
    if free < 2_500 {
        p.rests.store(true, Relaxed);
        crate::info!("native: only {free} MiB of memory are free: programs that aren't ready yet rest on the disk");
    }
}
/// The kept pipelines are there and couldn't be read at the start: they aren't written over.
static UNREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// All known programs are made (`hold`, `prepare`): later starts don't wait for them. `all`: those nobody was ever seen to use as well.
fn prepared(all: bool) {
    if let Some((file, stamp)) = PREPARED.get() {
        if let Err(e) = std::fs::write(file, format!("{stamp}{}", if all { "all\n" } else { "" })) {
            crate::warn!("native: {}: {e}", file.display());
        }
    }
}
fn core() -> &'static gnm::Core {
    CORE.get().expect("the renderer isn't started")
}
/// This renderer's device, where it is the one that draws.
/// A card over the picture for a while, at the top in the middle: a trophy's, a notice (`crate::achievements`).
pub fn show_card(size: (u32, u32), px: Vec<u8>, long: std::time::Duration) {
    showing::card(size, px, long);
}

/// A point of the menus' canvas (1920 by 1080) in the units their elements lie in (`hud`).
pub fn menu_point(x: f32, y: f32) -> (f32, f32) {
    hud::point(x, y)
}

/// How large the menus are, in percent of the game's.
pub fn menu_size() -> u32 {
    hud::MENUS.load(std::sync::atomic::Ordering::Relaxed)
}

/// How many of their units the picture is high.
pub fn menu_units() -> f32 {
    hud::units(menu_size()) as f32
}

/// Texture filtering at an angle by the player's choice (0: as the game asks).
pub fn texture_filtering(n: u32) {
    if let Some(Err(e)) = CORE.get().map(|c| c.g.least_anisotropy(n)) {
        crate::warn!("native: texture filtering: {e}");
    }
}

/// The window's display is set to HDR, and the player wants that.
pub fn takes_hdr() -> bool {
    showing::takes_hdr()
}

/// The game's pictures come and no place is being loaded: a notice is seen now.
pub fn pictures_come() -> bool {
    crate::picture::FRAMES.load(std::sync::atomic::Ordering::Relaxed) > 60 && !hold::loading()
}

/// Where the game's program lies (0: not yet).
pub fn game() -> u64 {
    patch::base()
}

pub fn card() -> Option<&'static gnm::gpu::Gpu> {
    CORE.get().map(|c| c.g)
}

/// Start arguments of the game this renderer needs: one queue (compute work recorded in its place among the draws).
pub fn title_args() -> Vec<String> {
    vec!["+enableAsyncCompute=0".into()]
}

fn log(level: u8, text: &str) {
    match level {
        0 => crate::info!("native: {text}"),
        1 => crate::warn!("native: {text}"),
        _ => {
            // (An error that comes with every draw says so a few times, not for ever.)
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 500 {
                crate::error!("native: {text}");
            }
        }
    }
}

/// A thread of the renderer's begins: its name; the helpers that translate and compile programs ahead go below the game's threads
/// (with the driver's own cache empty they compiled for a minute and more, and the game's frames took 10 to 30 ms meanwhile). The
/// crew does the frame's own work, which the frame builder waits for: above other programs' threads, as the frame builder (a
/// flight on 2026-12-21: another program took 80 % of the processor for ten seconds, the crew's pieces waited behind it, and
/// frames took 20 to 130 ms).
fn started(name: &str) {
    crate::log::set_thread_name(name);
    if name.starts_with("crew") {
        #[cfg(windows)]
        crate::thread::raise_priority();
    }
    if name.starts_with("programs") {
        crate::cores::away();
        #[cfg(windows)]
        // SAFETY: this thread's own priority.
        unsafe {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
}

/// The pipelines' helpers at an ordinary priority while a frame waits for one, below it otherwise (`gnm::crew::PRIORITY`).
fn priority(ordinary: bool) {
    #[cfg(windows)]
    // SAFETY: this thread's own priority.
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL};
        SetThreadPriority(GetCurrentThread(), if ordinary { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_BELOW_NORMAL });
    }
    #[cfg(not(windows))]
    let _ = ordinary;
}

/// A test of a first start as a player's (`GPU_COLD=1`, see `gpu`'s `module`): no cache knows the programs' words.
fn cold() -> bool {
    std::env::var("GPU_COLD").is_ok_and(|v| v == "1" || v == "2")
}

/// A test of a player's very first start (`GPU_COLD=2`): nothing earlier runs kept is read or added to either (the translations, the
/// pipelines made, the compute programs dispatched, the programs' images put right).
fn first() -> bool {
    std::env::var("GPU_COLD").is_ok_and(|v| v == "2")
}

/// Opens the card, shows it the game's memory, makes the window (`title`; None: no window).
pub fn start(title: Option<&str>) -> Result<(), String> {
    gnm::gpu::set_log(log);
    gnm::crew::STARTED.set(started).ok();
    gnm::crew::PRIORITY.set(priority).ok();
    let cache = crate::config::paths().cache.join("native-pipelines.bin");
    // (What the driver compiled, kept by us: its own cache is shared with every other program and gets full.)
    *gnm::gpu::BINARIES.lock() = Some((cache.with_file_name("native-binaries.bin"), true));
    // (`GPU_COLD=1`, a first start as a player's: the pipeline caches are neither read nor kept. Kept, they filled with what such runs
    // compiled, which no later run can use: 2.1 GB read at every start, 2026-12-22. And with a translator of another version, whose
    // words for every program are other ones, they are begun again with the kept translations: what they held of the old words
    // only filled them, and the driver adds nothing to a full cache, so for days later starts compiled thousands of parts again.)
    // (A file that can't be read just now is most likely this translator's.)
    let current = gnm::translations::current(&cache.with_file_name("native-translations.bin")).unwrap_or(true);
    if !current && !cold() && cache.exists() {
        crate::info!("native: the translator has changed: the pipeline caches are begun again");
    }
    let kept = || {
        if cold() || !current {
            return Vec::new();
        }
        sotc_config::files::read(&cache).map(Option::unwrap_or_default).unwrap_or_else(|e| {
            crate::warn!("native: the pipeline cache can't be read now ({e}): it stays as it is");
            UNREAD.store(true, std::sync::atomic::Ordering::Relaxed);
            Vec::new()
        })
    };
    // (The extensions and features the vendors' upscalers need, where their libraries are: one may be chosen while playing.)
    let ups = crate::upscale::chosen() || crate::upscale::any();
    let extras: Option<&dyn gnm::gpu::Extras> = if ups { Some(&crate::upscale::Extras) } else { None };
    // (`SOTC_BESIDE=1`: jobs the console runs beside its drawing in the card's own queue for that, `gnm::tape::BESIDE`.)
    let beside = std::env::var("SOTC_BESIDE").is_ok_and(|v| v == "1");
    gnm::gpu::QUEUES.store(beside, std::sync::atomic::Ordering::Relaxed);
    gnm::tape::BESIDE.store(beside, std::sync::atomic::Ordering::Relaxed);
    *gnm::gpu::DEVICE.lock() = crate::config::settings().gpu.clone();
    if ups {
        crate::upscale::before_the_device();
    } else {
        // (Nobody will need it.)
        crate::mem::with_room_for_dlss(true, || ());
    }
    // (`SOTC_VRAM=6144`: as on a card with so many MiB, for test runs.)
    let as_with = std::env::var("SOTC_VRAM").ok().and_then(|v| v.trim().parse::<u64>().ok());
    if let Some(m) = as_with {
        gnm::gpu::BUDGET.store((m << 20) / 100 * 93, std::sync::atomic::Ordering::Relaxed);
    }
    let g = gnm::gpu::Gpu::open(&kept, current && !cold(), std::env::var("SOTC_VALIDATION").is_ok_and(|v| v == "1"), extras)?;
    g.when_lost(crate::card_lost);
    g.binaries_from(gnm::translations::version());
    if ups {
        crate::upscale::after_the_device();
        let r = g.raw();
        crate::upscale::use_device(crate::upscale::Vkx::new(r.instance, r.physical, r.device, Box::new(move |f| g.alone(f))));
        // (NGX's own start, seconds long, behind the start's other work rather than in the first frame with DLSS.)
        if crate::upscale::method() == crate::upscale::Method::Dlss || std::env::var("SOTC_UPSCALER").is_ok_and(|v| v == "dlss") {
            crate::upscale::dlss::ready_or_start();
        }
    }
    if g.caps.import == 0 {
        return Err(format!("{} can't read the game's memory where it lies (VK_EXT_external_memory_host)", g.caps.name));
    }
    if prepare::LOOKS.load(std::sync::atomic::Ordering::Relaxed) {
        let there = noted(g, &cache).2;
        if there {
            prepare::say("ready");
        }
        return Err(if there { prepare::NOTHING } else { prepare::UNPREPARED }.into());
    }
    // (`SOTC_TEXTURE_DROP=N`: files' textures without their N largest levels, for test runs beside other programs.)
    if let Some(n) = std::env::var("SOTC_TEXTURE_DROP").ok().and_then(|v| v.trim().parse().ok()) {
        gnm::textures::DROP.store(n, std::sync::atomic::Ordering::Relaxed);
        crate::info!("native: files' textures without their {n} largest levels");
    }
    if std::env::var("SOTC_WHOLE_TEXTURES").is_ok_and(|v| v == "1") {
        gnm::textures::WHOLE.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // (Cards below 20 GB leave little memory lying empty between buffers and textures; larger ones take it in large pieces, which the driver is asked for less often. `SOTC_SPARING=0|1|2`.)
    // (A card in the processor lives on the PC's memory and is sparing with it too. Its memory comes at a gigabyte a second on a player's Arc, 120 to 670 ms for a large piece, and everybody who needed the driver meanwhile
    // waited.)
    let (size, chip) = (as_with.map_or(g.caps.video_memory, |m| m << 20), !g.caps.discrete || std::env::var("SOTC_CHIP").is_ok_and(|v| v == "1"));
    let sparing = match std::env::var("SOTC_SPARING").ok().and_then(|v| v.trim().parse::<u8>().ok()) {
        Some(n) => n,
        None if small(size) || chip => 1,
        None if size < 20 << 30 => 2,
        None => 0,
    };
    gnm::gpu::SPARING.store(sparing, std::sync::atomic::Ordering::Relaxed);
    // (Small cards also have nothing behind what isn't in use of the game's buffers, half a gigabyte less, which costs nothing; and their meshes lie where they are read, `gnm::still`, for 7 to 11 % of the card's time at
    // 1440p, `tools/run/cost.py`, 2027-01-02. `SOTC_SPREAD=0|1`, `SOTC_HEAT=0|1`.)
    let spread = match std::env::var("SOTC_SPREAD").as_deref() {
        Ok("0") => false,
        Ok("1") => g.spreads(),
        _ => small(size) && g.spreads(),
    };
    if sparing > 0 {
        crate::info!("native: sparing with the card's memory{}", if spread { ", which lies only behind what is in use of the game's buffers" } else { "" });
    }
    after_a_lost_card();
    let core = gnm::Core::new(g, window(memory::START)..=window(memory::SEEN_END), spread)?;
    CORE.set(core).map_err(|_| "started twice")?;
    texture_filtering(crate::picture::texture_filtering());
    pool::CHOSEN.store(crate::config::settings().texture_memory, std::sync::atomic::Ordering::Relaxed);
    // (The game's temporal anti-aliasing by an upscaler, when one is chosen.)
    gnm::context::INSTEAD.set(taa::instead).ok();
    gnm::context::AFTER.set(behind).ok();
    particles::begin();
    rays::begin();
    sizes_told();
    if first() {
        crate::info!("native: a very first start (GPU_COLD=2): nothing earlier runs kept is read or added to");
    } else {
        core.programs.remember(cache.with_file_name("native-images.txt"));
    }
    if std::env::var("SOTC_KEEP_TRANSLATIONS").map_or(true, |v| v != "0") && !std::env::var("SOTC_NO_KILL").is_ok_and(|v| v == "1") && !first() {
        let t = std::time::Instant::now();
        // (Of its own for programs that say which buffers they read, so that a run as on a small card doesn't begin the usual ones again.)
        core.programs.keep_translations(cache.with_file_name(if core.programs.heat() { "native-translations-heat.bin" } else { "native-translations.bin" }));
        if let Some(k) = core.programs.translations.get() {
            crate::info!("native: {} translations kept from earlier runs ({} ms)", k.len(), t.elapsed().as_millis());
        }
    }
    // (Vertex programs made for the formats their buffers really have; `SOTC_FORMATS=0`: read while running, as before 2026-12-24.)
    if std::env::var("SOTC_FORMATS").is_ok_and(|v| v == "0") {
        gnm::programs::FORMATS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    if std::env::var("SOTC_EVEN_STEPS").is_ok_and(|v| v == "0") {
        crate::bytime::EVEN_STEPS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // (One program for all that place their vertices alike, where only the depth counts; `SOTC_ALONE=0`: each material's own, as before that day.)
    if std::env::var("SOTC_ALONE").is_ok_and(|v| v == "0") {
        gnm::programs::ALONE.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // (Made again at the start, before draws need them: places seen before don't wait for pipelines.)
    if !first() {
        core.programs.keep_formats(cache.with_file_name("native-formats.txt"));
        core.programs.keep_pipelines(cache.with_file_name("native-pipelines.txt"));
        // (And the compute programs dispatched: at a start whose driver cache is empty, those are made right after what draws name.)
        core.programs.keep_computes(cache.with_file_name("native-computes.txt"));
        // (And what was drawn last, which a start has ready while the others rest on the disk.)
        core.programs.keep_recent(cache.with_file_name("native-recent.txt"));
    }
    // (What our test runs met everywhere: known on a player's first start already. `SOTC_PROGRAM_LIST=0`: without, to compare.)
    if !std::env::var("SOTC_PROGRAM_LIST").is_ok_and(|v| v == "0") {
        core.programs.know_first(include_bytes!("first.list"));
        core.programs.know(include_bytes!("programs.list"));
    }
    // (What no list names is compiled for the disk while the launcher prepares, `prepare`, `Programs::put_by`; in play never before something asks for it: until 2026-12-26 it was compiled
    // beside the first sessions' play and held up what was needed there. `SOTC_PREPARE=all`: in play as well.)
    let (ram, free) = crate::hwprobe::memory_mib();
    let all = prepare::ON.load(std::sync::atomic::Ordering::Relaxed) || std::env::var("SOTC_PREPARE").is_ok_and(|v| v == "all");
    core.programs.everything.store(all, std::sync::atomic::Ordering::Relaxed);
    // (What is known to be needed is brought from the disk right after the start as far as the PC has room for it: some 10,000 pipelines of 0.2 MiB each, 2 GB of its memory, beside the 5.5 GB the game
    // takes for itself. Resting there until it is drawn with, each takes a millisecond or so, and a new place wants a hundred at once: a player's first visit to each stood still for that, and only the
    // second didn't. `SOTC_RESTS=0|1`: ready, or resting.)
    let most = match std::env::var("SOTC_RESTS").as_deref() {
        Ok("0") => usize::MAX,
        Ok("1") => 0,
        _ if all => 0,
        _ if free >= 8_000 => usize::MAX,
        _ => (free.saturating_sub(5_500) * 5) as usize,
    };
    core.programs.rests.store(most == 0, std::sync::atomic::Ordering::Relaxed);
    core.programs.most.store(most, std::sync::atomic::Ordering::Relaxed);
    let said = match most {
        0 => "rest on the disk until they are".to_string(),
        usize::MAX => "are held ready".into(),
        n => format!("are held ready, {n} of them, the others rest on the disk"),
    };
    crate::info!("native: programs known to be needed {said} ({free} of {ram} MiB of memory free)");
    if most > 0 {
        read_through(cache.with_file_name("native-binaries.bin"));
    }
    if !all {
        crate::info!("native: programs that aren't known to be needed are made when they are ({} MiB of memory, {} MiB on the card)", ram, g.caps.video_memory >> 20);
    }
    // (Whether this driver compiled for this translator before: else the first loading screen waits for all the list names.)
    let (of, warm, whole) = noted(g, &cache);
    gnm::gpu::CACHE_READ.store(warm as u64, std::sync::atomic::Ordering::Relaxed);
    if !cold() {
        PREPARED.set(of).ok();
    }
    gnm::programs::WHOLE.store(whole, std::sync::atomic::Ordering::Relaxed);
    if prepare::ON.load(std::sync::atomic::Ordering::Relaxed) && whole {
        prepare::say("ready");
        return Err(prepare::NOTHING.into());
    }
    if !whole && prepare::ASKS.load(std::sync::atomic::Ordering::Relaxed) {
        return Err(prepare::UNPREPARED.into());
    }
    let counted = || g.video_memory().map_or(0, |x| x[1] >> 20);
    let before = counted();
    memory::hold(core)?;
    crate::info!("native: the system counts {before} MiB of the card's for this program before the game's memory is shown to it, {} after", counted());
    own::ready();
    // (`SOTC_NATIVE_DO="stall wait; arguments always"`: the renderer's test commands from the first frame on.)
    for l in std::env::var("SOTC_NATIVE_DO").unwrap_or_default().split(';').map(str::trim).filter(|l| !l.is_empty()) {
        crate::info!("native: at the start: {l}");
        look::control(l);
    }
    // (The engine's program for "update a buffer": into the view's constants above all, where programs find their targets.)
    core.copies.lock().follow(&[0xb09ba8b57722fd75]);
    if let Some(t) = title {
        use crate::window::{CLIENT_H, CLIENT_W};
        use std::sync::atomic::Ordering::Relaxed;
        let w = crate::window::create(t)?;
        // (`SOTC_BETWEEN=off|2x|3x|4x|auto` for test runs, or how many lie between two: 0 to 3.)
        in_between(std::env::var("SOTC_BETWEEN").ok().and_then(|v| sotc_config::settings::Between::parse(&v)).unwrap_or(crate::config::settings().in_between_frames));
        showing::show_in(g.surface(w.hinstance, w.hwnd)?, (CLIENT_W.load(Relaxed), CLIENT_H.load(Relaxed)))?;
    }
    Ok(())
}

/// A card with little memory, by its size in bytes.
///
/// **Its programs are of another form** (`shaders::Options::heat`), and what a player prepared is good for that form alone. Whoever moves this border, or lets it go by something else than the card, has to raise
/// `sotc_config::PREPARES` as well. On 2027-01-02 it nearly went out going by the picture's size too: every card of 8 GB would have begun 0.1.5 at 1080p without one prepared shader, with the launcher saying that all are
/// ready.
fn small(size: u64) -> bool {
    size <= 9 << 30
}

/// What a preparing holds for: the card, its driver, the translator and the port, by the version since which it makes the same (a later one may prepare more, or mend a program: what is kept already isn't
/// made again then), with the file that notes it; whether this driver compiled for all that before, and whether everything was made then.
fn noted(g: &gnm::gpu::Gpu, cache: &std::path::Path) -> ((std::path::PathBuf, String), bool, bool) {
    let stamp = format!("{} {} {:x} {}\n", g.caps.name, g.caps.driver, gnm::translations::version(), sotc_config::PREPARES);
    let file = cache.with_file_name("native-prepared.txt");
    let kept = sotc_config::files::read_text(&file).ok().flatten().unwrap_or_default();
    let warm = !cold() && kept.starts_with(&stamp);
    let whole = warm && kept[stamp.len()..].trim() == "all";
    ((file, stamp), warm, whole)
}

/// Other sizes are in force, or the first ones: drawn smaller than the screen, the frame's last steps are told by how much, and textures keep the detail of the screen's size.
fn sizes_told() {
    let s = crate::window::sizes();
    core().space.set_last(taa::share(s.render, s.output), 0, [u32::MAX; 2]);
    core().space.set_lod_bias(f32::from_bits(crate::upscale::lod_bias_bits()));
    crate::upscale::update_jitter();
}

/// Puts our functions in place of the game's, as its code is loaded.
pub fn install(p: &mut crate::patch::Patcher) {
    targets::install(p);
    let mut l = vec![calls::table(), textures::table(), targets::table(), waits::table(), memory::table(), buffers::table(), statics::table(), decals::table(), timeline::table(), hold::table(), between::table(), camera::table(), angles::table(), patches::table(), water::table(), fog::table(), loading::table(), wishes::table(), strands::table(), hung::table(), lods::table(), tendrils::table(), sounds::table()];
    if far::wanted() {
        l.push(far::table());
    }
    if std::env::var("SOTC_SHARED").is_ok_and(|v| v.trim() == "1") {
        l.push(shared::table());
    }
    water::TELL.store(std::env::var("SOTC_WATER").is_ok_and(|v| v.trim() == "1"), std::sync::atomic::Ordering::Relaxed);
    fog::TELL.store(std::env::var("SOTC_FOG").is_ok_and(|v| v.trim() == "1"), std::sync::atomic::Ordering::Relaxed);
    patches::TELL.store(std::env::var("SOTC_PATCHES").is_ok_and(|v| v.trim() == "1"), std::sync::atomic::Ordering::Relaxed);
    hung::install(p);
    patches::install(p);
    patches::set_reach(patches::percent(crate::config::settings().foliage));
    patches::set_shadows(crate::config::settings().foliage_shadows);
    lods::install(p);
    loading::install(p);
    let done: usize = l.iter().map(|t| patch::install(p, t)).sum();
    let (cuts, limits) = (angles::install(p), camera::install(p));
    hud::install(p);
    // What the engine takes memory of the card's kind for although the card, with textures and programs of its own, never looks
    // at it, comes from its other heap: pixels, program code, the backend's lists for a way of culling that stays off.
    let moved: usize = [(0x97a50, 0x98570), (0xb0ced0, 0xb0d250), (0x8f6f0, 0x90020)].iter().map(|r| patch::redirect(p, r.0, r.1, textures::CARD_HEAP, textures::PROCESSOR_HEAP)).sum();
    // What the culling of the static world and its decals answers is the card's alone now, and lies where the frame's other
    // memory does.
    let moved = moved + patch::redirect(p, 0x19c7e0, 0x19ce60, 0x2ed1f58, 0x2ed1f54) + patch::redirect(p, 0x19b760, 0x19c740, 0x2ed1f58, 0x2ed1f54);
    // And the other way round: what the card reads all the time, and the processor only writes while the world loads, comes from the
    // card's kind, which has its copy in video memory. The decals' tables, buffer descriptions and constants (0x1b32f0's second
    // block): every shader unit fetched them over the bus anew for each decal, 5.6 MB a frame at the plain, its pixels waiting
    // (Nsight GPU Trace, 2026-12-23). `SOTC_DECALS_FAR=1`: as the game has it.
    let near = std::env::var("SOTC_DECALS_FAR").map_or(true, |v| v != "1") && heap_number(p, 0x1b3943, 1, 5);
    crate::info!("native: {done} of {} functions of the game replaced, {moved} places take other memory, {cuts} keep their angles whole, {limits} of the camera's limits go by time; the decals' tables near the card: {near}", l.iter().map(|t| t.len()).sum::<usize>());
}

/// The heap's number in a call of the game's allocator (`mov esi, n`) changed. False: another one stands there.
fn heap_number(p: &mut crate::patch::Patcher, at: usize, from: u32, to: u32) -> bool {
    let there = p.image.get(at) == Some(&0xbe) && p.image.get(at + 1..at + 5).is_some_and(|b| b == from.to_le_bytes());
    if there {
        p.image[at + 1..at + 5].copy_from_slice(&to.to_le_bytes());
    }
    there
}

/// Pictures between the game's own frames (the PC page's row, settings.txt).
pub fn in_between(n: sotc_config::settings::Between) {
    use sotc_config::settings::Between;
    if CORE.get().is_some() {
        between::set(match n {
            Between::Off => 0,
            Between::Auto => between::AUTO,
            Between::Always(n) => n,
        });
    }
}

/// The control command `native ...`.
pub fn control(line: &str) {
    if CORE.get().is_some() { look::control(line) } else { crate::warn!("native: not on in this run") }
}

/// The processor touched memory that isn't there: whether that was ours, and can go on.
pub fn touched(address: u64, write: bool, at: String) -> bool {
    CORE.get().is_some() && buffers::touched(address, write, at)
}

/// No frame has come for a while (asked once a second): whether the card still answers. (A lost one is told, `card_lost`, instead of a picture that stands still.)
///
/// A thread of its own asks: a driver that never comes back from a call keeps whoever made it, and with it the game stood still for good, its window's button to close it too. One without an answer
/// at the thirtieth time counts as lost. (Times, not seconds: a PC that slept is no silent driver. After another port, bf1a8f1, and Another port, 2e92255.)
pub fn still_there() {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    const SILENT: u32 = 30;
    static ASKED: AtomicU32 = AtomicU32::new(0);
    let Some(c) = CORE.get() else { return };
    match ASKED.fetch_add(1, Relaxed) {
        0 => {
            let ask = move || {
                deaf();
                c.g.still_there();
                ASKED.store(0, Relaxed);
            };
            if std::thread::Builder::new().name("asks the card".into()).spawn(ask).is_err() {
                ASKED.store(0, Relaxed);
            }
        }
        SILENT => {
            crate::error!("the graphics driver doesn't answer any more");
            crate::card_lost();
        }
        _ => {}
    }
}

/// The game waits for a place behind its loading screen: then a picture may stand.
pub fn loads() -> bool {
    hold::loading()
}

/// For a test (`fault driver`): as if the driver never came back from a call again.
pub static DEAF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn deaf() {
    while DEAF.load(std::sync::atomic::Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_secs(1));
    }
}

/// What a run that stands still may be waiting for.
pub fn report() {
    if let Some(c) = CORE.get() {
        crate::info!("native: the card has finished {} of {} submissions; {} programs to translate", c.g.finished(), c.g.next_submission() - 1, c.programs.waiting());
        calls::report();
        for l in gnm::trail::on().map(|t| t.report()).unwrap_or_default() {
            crate::info!("native: {l}");
        }
        let t = std::time::Instant::now();
        for _ in 0..6 {
            let n = c.g.finished();
            if !c.g.wait(n + 1) {
                crate::warn!("native: the card doesn't go on");
                break;
            }
            crate::info!("native: submission {} done after {:.1} s", n + 1, t.elapsed().as_secs_f32());
        }
    }
}

/// Every two seconds: new translations go into the file once no more come, or there are many (a first start's take half a gigabyte of memory, and a game that stops badly would begin
/// anew). On a thread of its own.
pub fn keep_translations() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
    static LAST: AtomicUsize = AtomicUsize::new(0);
    static BUSY: AtomicBool = AtomicBool::new(false);
    let Some(k) = CORE.get().and_then(|c| c.programs.translations.get()) else { return };
    let n = k.unsaved();
    if n == 0 || LAST.swap(n, Relaxed) != n && n < 3000 || BUSY.swap(true, Acquire) {
        return;
    }
    let save = move || {
        let t = std::time::Instant::now();
        match k.save() {
            Ok((n, size)) => crate::info!("native: {n} new translations kept ({} MiB in all) in {} ms", size >> 20, t.elapsed().as_millis()),
            Err(e) => crate::warn!("native: new translations aren't kept: {e}"),
        }
        BUSY.store(false, Release);
    };
    if std::thread::Builder::new().name("translations".into()).spawn(save).is_err() {
        BUSY.store(false, Release);
    }
}

/// The program ends now: the card finishes what it is at first.
pub fn last() {
    if let Some(c) = CORE.get() {
        let t = std::time::Instant::now();
        let done = c.g.last(std::time::Duration::from_millis(1500));
        crate::info!("native: the card {} ({} ms)", if done { "is through" } else { "didn't get through what it had" }, t.elapsed().as_millis());
    }
}

/// Until when this start keeps the trail (ms since it began); 0: it doesn't.
static TRAIL_UNTIL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn lost_file() -> Option<std::path::PathBuf> {
    crate::config::try_paths().map(|p| p.cache.join("card-lost.txt"))
}
/// The start before this one lost the card in its first minutes: this one notes what the card does (`gnm::trail`) for as long as that took and half a minute more. A frame takes four times as long
/// meanwhile, but whoever sends the log then says at which program it stopped, on a card nobody here has.
fn after_a_lost_card() {
    let Some(f) = lost_file() else { return };
    let Some(s) = std::fs::read_to_string(&f).ok().and_then(|t| t.trim().parse::<f64>().ok()) else { return };
    let _ = std::fs::remove_file(&f);
    if cold() || !(0.0..300.0).contains(&s) {
        return;
    }
    let until = s + 30.0;
    crate::info!("native: the last start lost the card after {s:.0} s: what the card does is noted for the first {until:.0} s of this one, which is slower meanwhile");
    gnm::trail::WANTED.store(true, std::sync::atomic::Ordering::Relaxed);
    TRAIL_UNTIL.store((until * 1e3) as u64, std::sync::atomic::Ordering::Relaxed);
}
/// Called a few times a second.
pub fn trail_goes() {
    use std::sync::atomic::Ordering::Relaxed;
    let until = TRAIL_UNTIL.load(Relaxed);
    if until > 0 && crate::log::elapsed_ms() > until as f64 {
        TRAIL_UNTIL.store(0, Relaxed);
        gnm::trail::enough();
        crate::info!("native: the card goes on: nothing is noted any more");
    }
}
/// The card is lost: what it was at, if that was noted, and a word for the next start.
pub fn lost_card() {
    for l in gnm::trail::on().map(|t| t.report()).unwrap_or_default() {
        crate::error!("native: {l}");
    }
    if let Some(f) = lost_file() {
        let _ = std::fs::write(f, format!("{:.1}", crate::log::elapsed_ms() / 1e3));
    }
}

/// Should the program end now, no pipeline is at fault.
pub fn not_compiling() {
    if let Some(c) = CORE.get() {
        c.g.ended();
    }
}

/// Keeps the card's pipelines for the next start.
pub fn stop() {
    watching::finish();
    if let Some(c) = CORE.get() {
        // (What is still being compiled is no sign of a crash. It is waited for: a driver whose caches are asked for meanwhile faulted, `cache_data`.)
        c.g.ended();
        let t = std::time::Instant::now();
        if !c.programs.end(std::time::Duration::from_secs(3)) {
            crate::info!("native: something is still being compiled after {} ms: the program ends without it", t.elapsed().as_millis());
        }
        crate::exception::fault_if(crate::exception::FROM_END);
        let [found, compiled, us_found, us_compiled] = c.g.pipelines_made();
        crate::info!("native: graphics pipelines and parts made: {found} found in a cache ({} ms), {compiled} compiled ({} ms)", us_found / 1000, us_compiled / 1000);
        if gnm::kinds::on() {
            look::kinds();
        }
        let k = c.g.pipelines_by_kind();
        crate::info!("native: by kind, found/compiled: whole {}/{}, vertex input {}/{}, before the rasterizer {}/{}, pixel programs {}/{}, targets and blending {}/{}", k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8], k[9]);
        if let Some([kept, new, not]) = c.g.binaries() {
            let [refused, again] = c.g.binaries_refused();
            crate::info!("native: pipelines made from kept binaries {kept}, compiled and kept {new}, compiled without {not}; refused by the driver {refused}, taken when asked again {again}");
            if c.programs.settled() {
                let n = c.g.binaries_settled();
                if n > 0 {
                    crate::info!("native: {n} kept pipelines of earlier versions aren't asked for any more: left out");
                }
            }
        }
        if let Some(k) = c.programs.translations.get() {
            let [found, new, us] = [0, 1, 2].map(|i| k.counts[i].load(std::sync::atomic::Ordering::Relaxed));
            match k.save() {
                Ok((n, size)) => crate::info!("native: translations: {found} kept ones read ({} ms), {new} translated; {n} added, {} MiB", us / 1000, size >> 20),
                Err(e) => crate::warn!("native: translations aren't kept: {e}"),
            }
        }
        let path = crate::config::paths().cache.join("native-pipelines.bin");
        if cold() {
            crate::info!("native: the pipeline caches aren't kept (GPU_COLD)");
        } else if !UNREAD.load(std::sync::atomic::Ordering::Relaxed) {
            let d = c.g.cache_data();
            if d.is_empty() {
                // (The driver keeps its own: a file of ours, from before 2026-12-23, is of no use any more.)
                std::fs::remove_file(&path).ok();
            } else if let Err(e) = sotc_config::kv::write_atomic(&path, &d) {
                crate::warn!("native: the pipeline cache isn't kept: {e}");
            }
        }
    }
}

/// Whether something that may go wrong in every frame is said this time: the first three times and then every five thousandth. (A player's log had 55,000 lines of two such errors, issue 17.)
pub(crate) fn seldom(told: &std::sync::atomic::AtomicU32) -> bool {
    let n = told.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    n < 3 || n % 5000 == 0
}

/// What is done behind some of the game's programs: rays behind those that look the sun's shadows up and work out what lies in the corners, and what evens the blur.
fn behind(c: &mut gnm::Context, p: &'static gnm::programs::Program, user: &[u32; 16]) {
    if gnm::casters::ON.load(std::sync::atomic::Ordering::Relaxed) {
        rays::behind(c, p, user);
    }
    hops::behind(c, p);
    eye::behind(c, p, user);
}

/// The processor's waits for the card (docs/native/WAITS.md, part 2).
mod waits {
    use super::frame;
    use super::patch::{own, rd, wr};
    own! {
        frame_over(also): 0x90ea0, fn(u64, u64), frame_over;
        particle_size: 0x1038b0, fn(u64, u64, u8), particle_size;
    }
    /// Whether the translucent particles are drawn at half size. The console decides by how long the card took for those of the
    /// frame before, and waits for that; here they are drawn at full size unless the settings say half.
    extern "sysv64" fn particle_size(_particles: u64, params: u64, whole: u8) {
        // SAFETY: the engine's job parameters and its settings (the choice: 0 whole, 1 half, 2 by time).
        unsafe {
            let half = whole == 0 && rd::<u32>(rd::<u64>(params + 0x48) + 0x84) == 1;
            wr(params + 0xfc, rd::<u8>(params + 0xfc) & 0xfd | (half as u8) << 1);
        }
    }
    /// The end of a frame: the game's own code spins until the card has done the frame before; by then it has.
    extern "sysv64" fn frame_over(backend: u64, p: u64) {
        // SAFETY: the engine's backend: the two frames' labels, the numbers they get, which one is this frame's.
        super::timeline::mark("the frame is recorded", 0);
        unsafe {
            let next = ((rd::<u32>(backend + 0x7b0) + 1) & 1) as u64;
            frame::wait_frame(rd(backend + 0x770 + next * 8), rd(backend + 0x780 + next * 8));
        }
        super::timeline::mark("the frame before is done", 0);
        if let Some(f) = own::frame_over() {
            f(backend, p);
        }
        // (The engine's own memory of a frame has just moved on.)
        if let Some(f) = super::core().frames() {
            f.next();
        }
        super::statics::next_frame();
        super::rays::next_frame();
    }
}

#[cfg(test)]
mod tests {
    /// Which cards have programs of the small cards' form, in every version whose shaders are to stay good (`small`).
    #[test]
    fn the_small_cards_stay_the_same() {
        let of = |gib: f64| super::small((gib * 1073741824.0) as u64);
        assert_eq!([4.0, 6.0, 8.0, 9.0].map(of), [true; 4]);
        assert_eq!([10.0, 12.0, 16.0, 24.0].map(of), [false; 4]);
    }
}
