//! sotc: runs the PS4 Shadow of the Colossus executable natively on Windows x86-64
//! with high-level emulation of the PS4 system libraries.
//!
//! A windowed (GUI subsystem) program: no console window. Development runs
//! redirect stdout/stderr (tools/run.ps1, drive.ps1); the command-line tools
//! (--decode-at9, --probe-media) attach to the starting console.

#![windows_subsystem = "windows"]

#[macro_use]
use sotc_config::exit;

mod log;
mod addrlog;
mod falloc;
mod queueprobe;
mod sparseprobe;
mod achievements;
mod quality;
mod ask;
mod audio;
mod compile_bench;
mod selftest;
mod importtest;
mod faultbench;
mod config;
mod controllers;
mod cores;
mod debug_mem;
mod devcon;
mod sampler;
mod tune;
mod ehframe;
mod envmon;
mod overlay;
mod exception;
mod faulthost;
mod gpu;
mod hle;
mod input;
mod jobdump;
mod loader;
mod mem;
mod mouse;
mod native;
mod focus;
mod fov;
mod bytime;
mod hwprobe;
mod latency;
mod letters;
mod handlepool;
mod instcopy;
mod pacing;
mod particles;
mod patch;
mod pcmenu;
mod photo;
mod prompts;
mod sse4a;
mod testrun;
mod thread;
mod title_patches;
mod tls;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub struct Config {
    /// Where this build keeps settings, saves, caches and logs.
    pub paths: config::Paths,
    /// Game folders from the command line (else settings.txt, else the defaults).
    pub game: Option<PathBuf>,
    pub update: Option<PathBuf>,
    pub no_update: bool,
    pub seconds: Option<u64>,
    /// Development control channel (see `poll_control`).
    pub control: Option<PathBuf>,
    pub trace: bool,
    pub lenient: bool,
    pub debug: bool,
    pub headless: bool,
    /// Engine settings for the title's command line (see `title_args_layer`):
    /// port defaults (added unless the file sets them) and `--title-arg`s
    /// (replacing the file's setting of the same name).
    pub title_defaults: Vec<String>,
    pub title_args: Vec<String>,
    /// Default settings and bindings, the files left alone.
    pub safe_mode: bool,
    /// Started by the launcher (`--launcher`), which reports crashes itself.
    pub launcher: bool,
    /// Player-facing message boxes (off with `--no-dialogs` and in scripted
    /// or development runs).
    pub dialogs: bool,
}

pub static RUN_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// This run's directory (logs, screenshots, profiles).
pub fn run_dir() -> Option<&'static Path> {
    RUN_DIR.get().map(|p| p.as_path())
}

/// The user settings directory: `input.txt`, `settings.txt`, saves.
pub fn data_dir() -> Option<&'static Path> {
    config::try_paths().map(|p| p.user.as_path())
}

fn utc_stamp() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    // Civil-from-days (Howard Hinnant).
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{:04}{:02}{:02}-{:02}{:02}{:02}", y, m, d, rem / 3600, (rem / 60) % 60, rem % 60)
}

/// With the game window open, hides the console window Windows created for
/// this process when it was started detached with its output redirected (the
/// run scripts): that window stays empty. A console shared with a terminal
/// (or showing the output) is left alone.
fn hide_own_console() {
    use windows_sys::Win32::Storage::FileSystem::{FILE_TYPE_CHAR, GetFileType};
    use windows_sys::Win32::System::Console::{GetConsoleProcessList, GetConsoleWindow, GetStdHandle, STD_OUTPUT_HANDLE};
    use windows_sys::Win32::UI::WindowsAndMessaging::{SW_HIDE, ShowWindow};
    unsafe {
        let mut pids = [0u32; 4];
        let own = GetConsoleProcessList(pids.as_mut_ptr(), pids.len() as u32) == 1;
        let redirected = GetFileType(GetStdHandle(STD_OUTPUT_HANDLE)) != FILE_TYPE_CHAR;
        let hwnd = GetConsoleWindow();
        if own && redirected && !hwnd.is_null() {
            ShowWindow(hwnd, SW_HIDE);
        }
    }
}
/// Somebody reads what is printed: a script, a pipe, a file. Then no box goes up in front of whatever is on the screen.
/// (A program started from the desktop, a shortcut or the launcher has nowhere to print to.)
fn read_by_somebody() -> bool {
    use windows_sys::Win32::Storage::FileSystem::{FILE_TYPE_DISK, FILE_TYPE_PIPE, GetFileType};
    use windows_sys::Win32::System::Console::{GetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE};
    // SAFETY: plain questions about this process's own handles; none or a closed one has no type.
    [STD_OUTPUT_HANDLE, STD_ERROR_HANDLE].into_iter().any(|h| matches!(unsafe { GetFileType(GetStdHandle(h)) }, FILE_TYPE_DISK | FILE_TYPE_PIPE))
}

/// `--help`: what players and other programs may use; the rest is for tests (docs/native/TESTING.md).
const HELP: &str = "\
Shadow of the Colossus - an unofficial PC port. Start sotc-launcher.exe, or sotc.exe to go straight to the game.

  --game FOLDER                  the game's folder, for this start (otherwise the one in settings.txt)
  --safe-mode                    with settings that work anywhere, for this start
  --old-renderer                 with the renderer before the present one
  --no-dialogs                   no message boxes: what there is to say is printed, and told by the exit code
  --check-game FOLDER [--whole]  looks at a copy of the game (--whole: reads every byte) and ends; 0: all right
  --probe-hardware               says what a first start would choose for this PC, and ends
  --version, --help";

fn parse_args() -> Config {
    let mut paths = config::Paths::current();
    let mut game: Option<PathBuf> = None;
    let mut update: Option<PathBuf> = None;
    let mut no_update = false;
    let mut seconds = None;
    let mut trace = false;
    let mut lenient = false;
    let mut debug = false;
    let mut headless = false;
    let mut behind = false;
    let mut control = None;
    let mut xpr = true;
    let mut title_args = Vec::new();
    let mut safe_mode = false;
    let mut launcher = false;
    let mut no_dialogs = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--help" | "-h" | "/?" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "--version" => {
                println!("{}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "--probe-media" => {
                hle::libs::avplayer::probe(Path::new(&args.next().expect("--probe-media needs a file")));
                std::process::exit(0);
            }
            "--probe-hardware" => {
                // (What a first start would choose for this PC: `sotc_config::auto`.)
                let hw = hwprobe::probe();
                let (values, summary) = sotc_config::auto::choose(&hw);
                println!("{summary}");
                for (k, v) in values {
                    println!("{k} = {v}");
                }
                std::process::exit(0);
            }
            "--check-game" => {
                // (For whoever starts the port: one plain line, and the exit code that says the same. `--whole`: every byte read.)
                let dir = PathBuf::from(need(&mut args, "--check-game needs a folder"));
                let whole = args.next().is_some_and(|a| a == "--whole");
                let dir = sotc_config::game::find(&dir).unwrap_or(dir);
                let l = sotc_config::game::check(&dir, whole.then_some(&|_, _| true));
                let worst = sotc_config::game::state(&l);
                match l.iter().find(|p| p.state == worst && worst != sotc_config::game::State::Right) {
                    Some(p) => println!("{}: {}. {}", p.name, p.word, p.says),
                    None => println!("All right: {}", l[0].says),
                }
                std::process::exit(sotc_config::game::code(&l) as i32);
            }
            "--compile-bench" => {
                let rest: Vec<String> = args.by_ref().collect();
                std::process::exit(compile_bench::run(&rest));
            }
            "--gpu-selftest" => {
                let rest: Vec<String> = args.by_ref().collect();
                std::process::exit(selftest::run_all(&rest));
            }
            "--loop-cap-test" => {
                let rest: Vec<String> = args.by_ref().collect();
                std::process::exit(selftest::loop_cap(&rest));
            }
            "--lds-oob-test" => {
                let rest: Vec<String> = args.by_ref().collect();
                std::process::exit(selftest::lds_oob(&rest));
            }
            "--import-selftest" => {
                let rest: Vec<String> = args.by_ref().collect();
                std::process::exit(importtest::run(&rest));
            }
            "--queue-probe" => {
                let rest: Vec<String> = args.by_ref().collect();
                std::process::exit(queueprobe::run(&rest));
            }
            "--sparse-probe" => {
                let rest: Vec<String> = args.by_ref().collect();
                std::process::exit(sparseprobe::run(&rest));
            }
            "--fault-bench" => {
                let rest: Vec<String> = args.by_ref().collect();
                std::process::exit(faultbench::run(&rest));
            }
            "--ww-bench" => {
                let rest: Vec<String> = args.by_ref().collect();
                std::process::exit(faultbench::ww_bench(&rest));
            }
            "--decode-at9" => {
                let i = args.next().expect("--decode-at9 <in.at9> <out.wav>");
                let o = args.next().expect("--decode-at9 <in.at9> <out.wav>");
                match hle::libs::atrac9::decode_file(Path::new(&i), Path::new(&o)) {
                    Ok(()) => std::process::exit(0),
                    Err(e) => {
                        eprintln!("{e}");
                        std::process::exit(1)
                    }
                }
            }
            "--seconds" => seconds = args.next().and_then(|s| s.parse().ok()),
            "--trace" => trace = true,
            "--lenient" => lenient = true,
            "--debug" => debug = true,
            "--headless" => headless = true,
            "--behind" => behind = true,
            // The old renderer instead of the native one, to compare with (`native`, which looks for it by itself). `--native`: what it is anyway since 2026-12-24.
            "--old-renderer" | "--native" => {}
            // A development checkout's root (its `local\` holds everything).
            "--root" => {
                let local = PathBuf::from(need(&mut args, "--root needs a path")).join("local");
                paths = config::Paths { layout: config::Layout::Dev, exe_dir: paths.exe_dir.clone(), user: local.clone(), cache: local.clone(), game_root: local.join("game") };
            }
            "--game" => game = Some(PathBuf::from(need(&mut args, "--game needs a path"))),
            "--update" => update = Some(PathBuf::from(need(&mut args, "--update needs a path"))),
            // The base application alone (01.00), ignoring a prepared update overlay.
            "--no-update" => no_update = true,
            "--control" => control = Some(PathBuf::from(need(&mut args, "--control needs a path"))),
            "--xpr" => xpr = true,
            "--no-xpr" => xpr = false,
            "--title-arg" => {
                let a = need(&mut args, "--title-arg needs +name=value");
                if !a.starts_with('+') || !a.contains('=') {
                    early_failure(&format!("--title-arg expects +name=value, got '{a}' (check the game's launch options)."));
                }
                title_args.push(a);
            }
            "--safe-mode" => safe_mode = true,
            // Started by the port's launcher, which says what there is to say: by the exit code (`sotc_config::exit`).
            "--launcher" => (launcher, no_dialogs) = (true, true),
            "--no-dialogs" => no_dialogs = true,
            other => early_failure(&format!("Unknown argument '{other}' (check the game's launch options).")),
        }
    }
    testrun::set(behind, headless);
    let dialogs = !no_dialogs && !headless && !behind && control.is_none() && seconds.is_none() && paths.layout != config::Layout::Dev && !read_by_somebody();
    // The title's static-world renderer (XPR: GPU fragment/triangle culling
    // and indirect draws) is on as on the PS4: since its culling kernels'
    // ballots were fixed it draws the static world whole, and some game
    // paths have static geometry only as XPR sections (a stage jump's
    // Shrine). --no-xpr switches it off (the engine's regular mesh path;
    // A/B and the old default, docs/archive/STATUS-to-2026-11-07.md gap 1).
    // GPU index-buffer culling off (`doIndexBufferCulling`: a compute pass
    // per culled draw writing a compacted index buffer -- the commonest
    // dispatch, each costing the graphics CP descriptors and bindings): the
    // same image, ~1,300 fewer dispatches a frame in the Shrine, frame median
    // 160.7 -> 136.5 ms there and 165.5 -> 128.1 ms in Malus's arena, GPU time
    // 46 -> 39 ms a frame (runs 20261025-204402 against -203358 / -185817);
    // `--title-arg +doIndexBufferCulling=1` restores it.
    let mut title_defaults = vec!["+doIndexBufferCulling=0".to_string(), "+doSunShadowIndexBufferCulling=0".to_string()];
    if !xpr {
        title_defaults.push("+r_EnableXPR=0".to_string());
    }
    title_defaults.extend(native::title_args());
    Config { paths, game, update, no_update, seconds, trace, lenient, debug, headless, control, safe_mode, launcher, dialogs, title_defaults, title_args }
}

/// The folders mounted at /app0, highest priority first: an update over the
/// base application (CUSA08809 EU 1.01 has none). Command line, then
/// settings.txt, then the layout's default folders.
fn app_dirs(cfg: &Config, s: &config::Settings) -> Vec<PathBuf> {
    let base = cfg.game.clone().or_else(|| s.game_dir.clone()).unwrap_or_else(|| cfg.paths.default_base());
    let update = match (cfg.no_update, cfg.update.clone().or_else(|| s.update_dir.clone())) {
        (true, _) => None,
        (false, Some(u)) => Some(u),
        (false, None) => Some(cfg.paths.default_update()).filter(|u| u.join("eboot.bin").is_file()),
    };
    update.into_iter().chain([base]).collect()
}

/// Only one game process at a time (both would write the same saves).
fn single_instance() -> bool {
    use windows_sys::Win32::Foundation::{ERROR_ALREADY_EXISTS, GetLastError};
    use windows_sys::Win32::System::Threading::CreateMutexW;
    let name: Vec<u16> = "Local\\sotc-runtime".encode_utf16().chain([0]).collect();
    let h = unsafe { CreateMutexW(std::ptr::null(), 0, name.as_ptr()) };
    // (The handle stays open for the process lifetime.)
    !h.is_null() && unsafe { GetLastError() } != ERROR_ALREADY_EXISTS
}

/// The game's code runs on this CPU as it is, with instructions of the PS4's
/// CPU (sotcdis `--isa` over the 01.03 eboot: AVX ~714,000, BMI1 1,501, LZCNT
/// 78, POPCNT 19, MOVBE 17; SSE4a is emulated, sse4a.rs). Missing ones are
/// named for the player before the game starts; it goes on (code that uses
/// them may never run), but most likely stops with an error later.
fn cpu_check() {
    // (Test hook: `SOTC_CPU_PRETEND_MISSING=<name>` takes that one as missing.)
    let pretend = std::env::var("SOTC_CPU_PRETEND_MISSING").unwrap_or_default();
    let mut missing = exit::lacks();
    if let Some(n) = ["AVX", "BMI1", "LZCNT", "POPCNT", "MOVBE"].into_iter().find(|n| pretend.eq_ignore_ascii_case(n)) {
        missing.push(n);
    }
    if missing.is_empty() {
        info!("CPU: the instructions the game's code uses are all there (AVX, BMI1, LZCNT, POPCNT, MOVBE)");
        return;
    }
    config::user_error(
        "Shadow of the Colossus (sotc)",
        &format!(
            "This processor lacks instructions the game's own code uses: {}.\n\nThe game will most likely stop with an error or misbehave. Processors from Intel's Haswell generation (2013) or AMD's Zen (2017) on have them.",
            missing.join(", ")
        ),
    );
}

/// Per-monitor DPI awareness (v2): the window's pixels are the screen's,
/// not scaled by Windows.
fn dpi_aware() {
    use windows_sys::Win32::UI::HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext};
    unsafe {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
}

/// The title reads engine settings (`+name=value` lines) from
/// /app0/CommandLineArgs.txt. With settings to add, a copy of the topmost
/// one (update overlay first) is written to `dir` with them -- `defaults` only
/// where the file does not set that name, `explicit` replacing the file's
/// setting -- and `dir` becomes the top /app0 layer: the prepared game stays
/// untouched.
fn title_args_layer(app_dirs: &[PathBuf], dir: &Path, defaults: &[String], explicit: &[String]) -> Option<PathBuf> {
    if defaults.is_empty() && explicit.is_empty() {
        return None;
    }
    let name = |s: &str| s.trim().split('=').next().unwrap_or("").to_ascii_lowercase();
    let source = app_dirs.iter().map(|d| d.join("CommandLineArgs.txt")).find(|p| p.is_file());
    let text = source.as_ref().and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
    let mut lines: Vec<String> = text.lines().map(str::trim).filter(|l| !l.is_empty() && !explicit.iter().any(|a| name(a) == name(l))).map(String::from).collect();
    let added: Vec<String> = defaults.iter().filter(|d| !lines.iter().chain(explicit).any(|l| name(l) == name(d))).chain(explicit).cloned().collect();
    lines.extend(added.iter().cloned());
    hle::kernel::fs::ensure_dir(dir);
    if let Err(e) = std::fs::write(dir.join("CommandLineArgs.txt"), lines.join("\r\n")) {
        warn!("title settings {added:?} not applied: {e}");
        return None;
    }
    info!("title command line: {} (added {added:?}; source {})", lines.join(" "), source.map(|p| p.display().to_string()).unwrap_or_else(|| "none".into()));
    Some(dir.to_path_buf())
}

/// Keeps the newest run directories whole (and any containing a KEEP marker).
/// Older ones lose their bulk -- shader dumps, shots, raw captures -- and keep
/// their logs and reports while those stay within `slim_budget` bytes, the
/// newest first; past it, or with no budget, they go whole.
fn prune_runs(runs: &Path, keep: usize, slim_budget: u64) {
    let Ok(rd) = std::fs::read_dir(runs) else { return };
    let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    if dirs.len() <= keep {
        return;
    }
    let n = dirs.len() - keep;
    let mut used = 0u64;
    for d in dirs.into_iter().take(n).rev() {
        if d.join("KEEP").exists() {
            continue;
        }
        if slim_budget != 0 {
            slim_run(&d);
            used += dir_bytes(&d);
        }
        if slim_budget == 0 || used > slim_budget {
            let _ = std::fs::remove_dir_all(&d);
        }
    }
}

/// Leaves a run its logs and reports: top-level text, the title's logs.
fn slim_run(run: &Path) {
    let marker = run.join("SLIM");
    if marker.exists() {
        return;
    }
    let Ok(rd) = std::fs::read_dir(run) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if e.file_name() != "game-logs" {
                let _ = std::fs::remove_dir_all(&p);
            }
        } else if !matches!(p.extension().and_then(|x| x.to_str()), Some("log" | "txt" | "json" | "csv")) {
            let _ = std::fs::remove_file(&p);
        }
    }
    let _ = std::fs::write(marker, b"");
}

/// The bytes of a slimmed run: its files and `game-logs`.
fn dir_bytes(dir: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(dir) else { return 0 };
    rd.flatten().map(|e| match e.metadata() {
        Ok(m) if m.is_dir() => dir_bytes(&e.path()),
        Ok(m) => m.len(),
        Err(_) => 0,
    }).sum()
}

/// Development control channel (`--control <file>`): executes complete lines
/// appended to the file since the last poll.
///   press <buttons> [hold]   e.g. `press down`, `press cross 10`, `press ls_up+r1 30`
///   shot <name>              screenshot of the next presented flip -> shot_<name>.png
///   dump                     dump all GPU images at the next flip
///   trace                    log every draw/dispatch of an upcoming flip (FRAME lines)
///   loglevel trace|debug|info  change logging at run time (trace = every HLE call)
///   tune <name> <value>      change a run-time tunable (see `tune.rs`)
///   mark <text>              log a marker (scripts/session/ab.sh)
///   quit                     orderly shutdown
/// `con` commands waiting for the one armed before them (the title runs one
/// injected call at a time, at its next game update): armed in order by
/// `poll_control`. Refused before, the second of two commands sent together
/// was lost -- `tools/flyperf.sh`'s camera placements, 1,973 of 1,974 in run
/// 20261107-084005.
static CON_QUEUE: parking_lot::Mutex<std::collections::VecDeque<String>> = parking_lot::Mutex::new(std::collections::VecDeque::new());

/// Arms queued `con` commands while none is pending.
fn arm_queued_con() {
    let mut q = CON_QUEUE.lock();
    while let Some(text) = q.front() {
        match devcon::run(text) {
            Ok(()) => info!("console command armed: {text}"),
            Err(e) if e.contains("still pending") => return,
            Err(e) => warn!("control: 'con {text}': {e}"),
        }
        q.pop_front();
    }
}

/// SDL, loaded at the first call: beside the program, or (a build in its own folder) where `tools/sdl/build.sh` leaves it.
pub fn sdl() -> Result<&'static ::sdl::Sdl, String> {
    static LOADED: std::sync::OnceLock<Result<&'static ::sdl::Sdl, String>> = std::sync::OnceLock::new();
    LOADED
        .get_or_init(|| {
            let mut folders = Vec::new();
            if let Some(d) = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())) {
                folders.push(d.clone());
                folders.extend(d.ancestors().skip(1).take(4).map(|d| d.join("local").join("sdl3").join("out")));
            }
            let s = ::sdl::load(&folders)?;
            info!("SDL {}.{}.{} from {}", s.version.0, s.version.1, s.version.2, s.file.display());
            Ok(s)
        })
        .clone()
}

fn poll_control(path: &Path, offset: &mut u64) {
    use std::io::{Read, Seek, SeekFrom};
    arm_queued_con();
    let Ok(mut f) = std::fs::File::open(path) else { return };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    if len < *offset {
        *offset = 0; // truncated: start over
    }
    if len == *offset || f.seek(SeekFrom::Start(*offset)).is_err() {
        return;
    }
    let mut buf = String::new();
    if f.read_to_string(&mut buf).is_err() {
        return;
    }
    let Some(end) = buf.rfind('\n') else { return };
    *offset += end as u64 + 1;
    for line in buf[..end].lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let mut parts = line.split_whitespace();
        let cmd = parts.next().unwrap_or("");
        let flip = gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        let result = match cmd {
            "press" => {
                let names = parts.next().unwrap_or("");
                let hold = parts.next().and_then(|h| h.parse().ok()).unwrap_or(6);
                input::press_now(names, hold)
            }
            "pretend" => {
                // `pretend <n>`: the game's frames last exactly 1/n s from now on (0: as they take); `bytime`.
                match parts.next() {
                    // `pretend often [frames]`: calls per frame of the functions SOTC_OFTEN names (often.txt).
                    // `pretend track <frames> [name]`: Wander's place every frame (track_<name>.txt).
                    Some("track") => {
                        let n = parts.next().and_then(|v| v.parse().ok()).unwrap_or(120);
                        bytime::track(n, parts.next().unwrap_or("t"))
                    }
                    Some("pad") => bytime::pad(),
                    Some("anims") => bytime::anims(),
                    Some("convar") => bytime::convars(&parts.by_ref().filter_map(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok()).collect::<Vec<_>>()),
                    Some("often") => bytime::often(parts.next().and_then(|v| v.parse().ok()).unwrap_or(120)),
                    // `pretend steps [low] [high]`: what in memory goes by the frame (steps.txt).
                    Some("steps") => {
                        let mut n = |d: u32| parts.next().and_then(|v| v.parse().ok()).unwrap_or(d);
                        let (low, high) = (n(30), n(210));
                        bytime::search(low, high)
                    }
                    v => bytime::pretend(v.and_then(|v| v.parse().ok()).unwrap_or(0)),
                }
                Ok(())
            }
            // `pad plug|press|move|unplug ...`: a controller that isn't there (`controllers`).
            "pad" => controllers::command(&parts.by_ref().collect::<Vec<_>>()),
            // `ask on|off|try`: the player is asked in a test run too, or a question to try (`ask`).
            "ask" => ask::command(&parts.by_ref().collect::<Vec<_>>()),
            "prompts" => prompts::command(parts.next().unwrap_or("")),
            // `focus on|off|auto`: as if the window were in front, or another one (`focus`).
            "focus" => focus::pretend(parts.next().unwrap_or("")),
            "native" => {
                native::control(line.strip_prefix("native").unwrap_or("").trim());
                Ok(())
            }
            "release" => {
                // `release <names>`: end scheduled presses of those buttons now.
                input::release(parts.next().unwrap_or("")).map(|n| info!("release: {n} scheduled presses ended"))
            }
            // cores home|half|all: which of the processor's cores the game runs on (`cores`).
            "cores" => cores::How::parse(parts.next().unwrap_or("")).map(cores::settle).ok_or_else(|| "cores home|half|all".to_string()),
            "mash" => {
                // mash <buttons,...> <count> [every flips, 4] [hold flips, 2]
                let names = parts.next().unwrap_or("");
                let mut n = |d: u64| parts.next().and_then(|v| v.parse().ok()).unwrap_or(d);
                let (count, every, hold) = (n(0), n(4), n(2));
                input::mash(names, count, every, hold)
            }
            "shot" => {
                let name: String = parts.next().unwrap_or("x").chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
                *hle::libs::videoout::SHOT_REQUEST.lock() = Some(name);
                Ok(())
            }
            "playershot" => {
                // The player's screenshot key (`photo::screenshot`): into the screenshots folder beside the saves.
                photo::screenshot();
                Ok(())
            }
            "shots" => {
                // A burst: `shots <name> <count> [every]` (count <= 120).
                let name: String = parts.next().unwrap_or("b").chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
                let count = parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(8).clamp(1, 120);
                let every = parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(1).max(1);
                info!("shots {name}: {count} of the next flips, every {every}, from flip {flip}");
                *hle::libs::videoout::SHOT_BURST.lock() = Some((name, count, every, 0, 0));
                Ok(())
            }
            "dump" => {
                gpu::DUMP_REQUEST.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "report" => {
                gpu::REPORT_REQUEST.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "trace" => {
                gpu::render::TRACE_REQUEST.store(flip + 2, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "traceshot" => {
                // Traces the frame built after flip+2 and screenshots the image
                // that frame displays (its flip is tagged flip+3).
                let name: String = parts.next().unwrap_or("ts").chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
                gpu::render::TRACE_REQUEST.store(flip + 2, std::sync::atomic::Ordering::Relaxed);
                *hle::libs::videoout::SHOT_FRAME.lock() = Some((flip + 3, name.clone()));
                info!("traceshot {name}: tracing frame {} (displayed at flip tag {})", flip + 2, flip + 3);
                Ok(())
            }
            "call" => {
                // `call <hook eboot offset> <function eboot offset> [hex args]`:
                // the next thread at the hook calls the function first (see
                // exception::InjectedCall), e.g. `call 79ec10 7d26f0`.
                match loader::main_module() {
                    None => Err("no main module".to_string()),
                    Some(m) => (|| {
                        let hex = |t: &str| u64::from_str_radix(t.trim_start_matches("0x"), 16).map_err(|_| format!("'{t}' is not hex"));
                        let hook = hex(parts.next().unwrap_or(""))?;
                        let func = hex(parts.next().unwrap_or(""))?;
                        let args = parts.map(hex).collect::<Result<Vec<u64>, String>>()?;
                        exception::request_call(m.base + hook, m.base + func, &args, m.base)?;
                        info!("call of {} armed at {}", loader::describe_addr(m.base + func), loader::describe_addr(m.base + hook));
                        Ok(())
                    })(),
                }
            }
            "vsdebug" => {
                // `vsdebug <vs addr> [inst] [<pc>:v<N>,...]` / `vsdebug -`: that
                // vertex shader also stores its position export and the
                // captured registers per vertex; traced frames check them
                // (`inst`: per instance and vertex, each traced draw's slots
                // written to <run>/vsdebug/ instead).
                let first = parts.next().unwrap_or("");
                let mut d = gpu::shaders::VsDebug::default();
                if first != "-" {
                    match u64::from_str_radix(first.trim_start_matches("0x"), 16) {
                        Ok(a) => d.addrs.push(a),
                        Err(_) => {}
                    }
                    for p in parts {
                        if p == "inst" {
                            d.instanced = true;
                        } else {
                            d.captures = gpu::shaders::parse_vs_captures(p);
                        }
                    }
                }
                if first != "-" && d.addrs.is_empty() {
                    Err("vsdebug <vs addr> [inst] [<pc>:v<N>,...] | -".to_string())
                } else {
                    *gpu::shaders::VS_DEBUG.lock() = Some(d);
                    gpu::shaders::note_shader_debug();
                    Ok(())
                }
            }
            "addrlog" => {
                // addrlog <addr> <hex bytes> [max]: the events SOTC_ADDRLOG
                // kept over that range (`addrlog.rs`).
                let addr = debug_mem::parse_addr(parts.next().unwrap_or(""));
                let len = parts.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
                let max = parts.next().and_then(|v| v.parse().ok()).unwrap_or(200);
                match (addr, len) {
                    (Ok(a), Some(n)) if n > 0 => {
                        addrlog::report(a, a + n, max);
                        Ok(())
                    }
                    (Err(e), _) => Err(e),
                    _ => Err("addrlog <addr> <hex bytes> [max]".to_string()),
                }
            }
            "memfile" => {
                // memfile <addr> <hex bytes>: guest memory as the CPU sees it
                // (bytes not mapped read as zero) to <run>/memfile_<addr>.bin,
                // to compare with `gpuread`.
                let addr = debug_mem::parse_addr(parts.next().unwrap_or(""));
                let len = parts.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
                match (addr, len) {
                    (Ok(a), Some(n)) if n > 0 && n <= 1 << 30 => {
                        let mut b = vec![0u8; n as usize];
                        gpu::resources::copy_from_guest(&mut b, a);
                        match gpu::shader_dump::DIR.get().and_then(|d| d.parent()) {
                            Some(d) => std::fs::write(d.join(format!("memfile_{a:x}.bin")), &b).map_err(|e| format!("memfile: {e}")),
                            None => Err("memfile: no run directory".to_string()),
                        }
                    }
                    (Err(e), _) => Err(e),
                    _ => Err("memfile <addr> <hex bytes>".to_string()),
                }
            }
            "gpuread" => {
                // `gpuread <addr> <hex bytes>`: guest memory as the GPU sees it
                // (VRAM mirror pages included) to <run>/gpuread_<addr>_<flip>.bin
                // at the next flip (GPU-written buffers the CPU never reads are
                // not written back: `memdump` shows stale data there).
                let addr = debug_mem::parse_addr(parts.next().unwrap_or(""));
                let len = parts.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
                match (addr, len) {
                    (Ok(a), Some(n)) if n > 0 => {
                        gpu::GPU_READ_REQUESTS.lock().push((a, n));
                        Ok(())
                    }
                    (Err(e), _) => Err(e),
                    _ => Err("gpuread <addr> <hex bytes>".to_string()),
                }
            }
            "con" => {
                // `con <console command text>`: the title's own dev console
                // (e.g. `con setPlayerPos 100 20 -50`, `con printPlayerPos`,
                // `con shadow_jumpToBoss 0`) on its game update thread, in
                // gameplay (see devcon.rs).
                let text = parts.collect::<Vec<_>>().join(" ");
                let queued = !CON_QUEUE.lock().is_empty();
                match if queued { Err("queued behind others".to_string()) } else { devcon::run(&text) } {
                    Ok(()) => {
                        info!("console command armed: {text}");
                        Ok(())
                    }
                    Err(e) if queued || e.contains("still pending") => {
                        CON_QUEUE.lock().push_back(text);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            "mouse" => {
                // mouse <dx> <dy> [ms]: raw counts as if the captured mouse moved.
                let mut n = || parts.next().and_then(|v| v.parse::<i64>().ok());
                match (n(), n(), n()) {
                    (Some(dx), Some(dy), ms) => {
                        gpu::vk::window::inject_mouse(dx, dy, ms.unwrap_or(0).max(0) as u64);
                        Ok(())
                    }
                    _ => Err("mouse: expected <dx> <dy> [ms]".into()),
                }
            }
            "key" => {
                // key <input> [ms]: a key or mouse button by its input.txt
                // name (Space, LShift, E, MouseLeft, ...) held for ms (200 by
                // default) as if pressed in the window: the bindings decide
                // what the game sees.
                let name = parts.next().unwrap_or("");
                let ms = parts.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(200);
                match sotc_config::bindings::parse_input(name) {
                    Some(sotc_config::bindings::Input::Key(vk)) => {
                        gpu::vk::window::inject_input(Some(vk), None, ms);
                        Ok(())
                    }
                    Some(sotc_config::bindings::Input::Mouse(b)) => {
                        gpu::vk::window::inject_input(None, Some(b), ms);
                        Ok(())
                    }
                    _ => Err(format!("key: not a key or mouse button: {name:?}")),
                }
            }
            "hwwatch" => {
                // hwwatch <addr> [len] [w] | hwwatch off (see exception.rs).
                match parts.next().unwrap_or("") {
                    "off" => {
                        exception::hw_watch_off();
                        Ok(())
                    }
                    a => {
                        let len = parts.next().and_then(|v| v.parse().ok()).unwrap_or(4);
                        let write_only = parts.next() == Some("w");
                        debug_mem::parse_addr(a).and_then(|addr| exception::hw_watch(addr, len, write_only))
                    }
                }
            }
            "pointer" => {
                // `pointer <x> <y> [click|rclick]` / `pointer -`: the menu
                // pointer at that point of the 1920 x 1080 UI canvas.
                let a = parts.next().unwrap_or("-");
                if a == "-" {
                    gpu::vk::window::test_pointer(None, false, false);
                    Ok(())
                } else if a == "?" {
                    info!("menu marks: {}", pcmenu::pointer::marks());
                    Ok(())
                } else {
                    match (a.parse::<f32>(), parts.next().unwrap_or("").parse::<f32>()) {
                        (Ok(x), Ok(y)) => {
                            let c = parts.next().unwrap_or("");
                            gpu::vk::window::test_pointer(Some((x, y)), c == "click", c == "rclick");
                            info!("{}", pcmenu::pointer::describe(x, y));
                            Ok(())
                        }
                        _ => Err("pointer <x> <y> [click|rclick] or -".to_string()),
                    }
                }
            }
            "postshot" => {
                // `postshot <name>`: the presenter's post pass output (sharpening,
                // pop-ups) to <run>/shot_<name>.png.
                gpu::vk::post::request_capture(parts.next().unwrap_or("post"));
                Ok(())
            }
            "sharpen" => {
                // `sharpen <0-100>`: the sharpening (as the PC menu's row).
                match parts.next().and_then(|v| v.parse::<u32>().ok()) {
                    Some(p) => {
                        gpu::vk::post::set_sharpening(p);
                        info!("sharpening: {p}%");
                        Ok(())
                    }
                    None => Err("sharpen <0-100>".to_string()),
                }
            }
            "trophynames" => {
                // `trophynames <folder>`: the Achievements page's Trophy Names with this folder chosen.
                achievements::names_from(Path::new(&parts.collect::<Vec<_>>().join(" ")));
                Ok(())
            }
            "achievement" => {
                // `achievement <id>`: trophy id's pop-up, as at its unlock
                // (not recorded).
                match parts.next().and_then(|v| v.parse::<u32>().ok()) {
                    Some(id) => {
                        achievements::unlocked(id);
                        Ok(())
                    }
                    None => Err("achievement <id>".to_string()),
                }
            }
            "upscaler" => {
                // `upscaler <game|fsr|dlss|xess>`: the anti-aliasing (as the PC
                // menu's row; `tune ups_jitter`, `ups_mv` for its conventions).
                let a = parts.next().and_then(|v| sotc_config::settings::AntiAliasing::ALL.iter().find(|a| a.key() == v).copied());
                match a {
                    Some(a) => {
                        gpu::upscale::set_method(gpu::upscale::Method::from_setting(a));
                        Ok(())
                    }
                    None => Err("upscaler <game|fsr|dlss|xess>".to_string()),
                }
            }
            "fov" => {
                // `fov <percent>`: the field of view (as the PC menu's row).
                match parts.next().and_then(|v| v.parse::<u32>().ok()) {
                    Some(p) => {
                        fov::set(p);
                        info!("field of view: {p}%");
                        Ok(())
                    }
                    None => Err("fov <percent>".to_string()),
                }
            }
            "vsync" => {
                // `vsync on|off|fast` (as the PC menu's row: the swapchain made
                // again with the present mode).
                let v = match parts.next().unwrap_or("") {
                    "on" => Some(config::VSync::On),
                    "off" => Some(config::VSync::Off),
                    "fast" => Some(config::VSync::Fast),
                    _ => None,
                };
                match v {
                    Some(v) => {
                        config::set_vsync(v);
                        gpu::vk::window::RESIZED.store(true, std::sync::atomic::Ordering::SeqCst);
                        Ok(())
                    }
                    None => Err("vsync on|off|fast".to_string()),
                }
            }
            "framemode" => {
                // `framemode game|60|off`: the frame-rate mode (as the PC menu's
                // row: the title's mode stores, its ConVar and the flip cap).
                let cap = match parts.next().unwrap_or("") {
                    "game" | "30" => Some(config::FrameCap::Game),
                    "60" => Some(config::FrameCap::Fps60),
                    "off" | "unlocked" => Some(config::FrameCap::Off),
                    _ => None,
                };
                match cap {
                    Some(c) => {
                        // (On the control thread: the console command armed
                        // for the game update thread.)
                        title_patches::set_frame_mode(c, false);
                        Ok(())
                    }
                    None => Err("framemode game|60|off".to_string()),
                }
            }
            "latency" => {
                // `latency off|on|boost`: low latency's mode (as the PC menu's row); with the native renderer more (`native::latency::command`).
                let word = parts.next().unwrap_or("");
                match word {
                    _ if native::on() => {
                        let words: Vec<&str> = std::iter::once(word).filter(|w| !w.is_empty()).chain(parts.by_ref()).collect();
                        info!("{}", native::latency::command(&words));
                        Ok(())
                    }
                    "off" => Ok(latency::set_mode(sotc_config::settings::LowLatency::Off)),
                    "on" => Ok(latency::set_mode(sotc_config::settings::LowLatency::On)),
                    "boost" => Ok(latency::set_mode(sotc_config::settings::LowLatency::Boost)),
                    _ => Err("latency off|on|boost".to_string()),
                }
            }
            "saves" => {
                // `saves folder|import <path>`: the PC menu's save actions with
                // that folder picked, results logged; `saves <action>`: as the
                // menu's button (dialogs).
                let what = parts.next().unwrap_or("").to_string();
                let rest: Vec<&str> = parts.by_ref().collect();
                if rest.is_empty() {
                    pcmenu::saves::action(&what);
                    Ok(())
                } else {
                    pcmenu::saves::control(&what, std::path::Path::new(&rest.join(" ")))
                }
            }
            "breakwhen" => {
                // `breakwhen <expr> <mask> <v|lo-hi>,..` / `breakwhen -`: hits are
                // logged only when the expression's masked value matches.
                exception::parse_break_when(parts).map(|w| *exception::BREAK_WHEN.lock() = w)
            }
            "breaklog" => {
                let n = parts.next().and_then(|v| v.parse().ok()).unwrap_or(1000);
                exception::BREAK_VERBOSE.store(n, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "break" | "unbreak" => {
                // `break <eboot offset>[,<offset>...]`: logging breakpoints (see
                // exception::BREAKPOINTS); `unbreak` removes them.
                match loader::main_module() {
                    None => Err("no main module".to_string()),
                    Some(m) => {
                        let mut errs = Vec::new();
                        for tok in parts.next().unwrap_or("").split(',').map(str::trim).filter(|t| !t.is_empty()) {
                            let Ok(off) = u64::from_str_radix(tok.trim_start_matches("0x"), 16) else {
                                errs.push(format!("'{tok}' is not a hex offset"));
                                continue;
                            };
                            let r = if cmd == "break" { exception::install_breakpoint(m.base + off, m.base).map(|()| format!("breakpoint at {}", loader::describe_addr(m.base + off))) } else { exception::remove_breakpoint(m.base + off).map(|n| format!("breakpoint at {} removed after {n} hits", loader::describe_addr(m.base + off))) };
                            match r {
                                Ok(s) => info!("{s}"),
                                Err(e) => errs.push(e),
                            }
                        }
                        if errs.is_empty() { Ok(()) } else { Err(errs.join("; ")) }
                    }
                }
            }
            "breakpeek" => {
                // `breakpeek <expr>,<expr>...` (`-`: back to SOTC_BREAK_PEEK):
                // values logged with each breakpoint hit, e.g. `rdi+18*,r13+e0*`
                // (registers, + / - hex offsets, * loads a qword).
                let spec = line.trim_start().strip_prefix("breakpeek").unwrap_or("").trim().to_string();
                *exception::BREAK_PEEK.lock() = if spec.is_empty() || spec == "-" { None } else { Some(spec) };
                Ok(())
            }
            "breaksave" => {
                // `breaksave <ptr expr> <len expr> [match <text>] [follow <n>]
                // [max <n>]` / `breaksave -`: guest bytes saved at each
                // breakpoint hit (exception::BreakSave), default max 64.
                let rest: Vec<&str> = parts.collect();
                if rest.first().is_none_or(|p| *p == "-") {
                    *exception::BREAK_SAVE.lock() = None;
                    Ok(())
                } else {
                    match exception::parse_break_save(rest.into_iter()) {
                        Some(s) => {
                            info!("breaksave armed: [{}, +{}) match {:?} follow {} max {}", s.ptr, s.len, s.matching.as_deref().map(String::from_utf8_lossy), s.follow, s.max);
                            *exception::BREAK_SAVE.lock() = Some(s);
                            Ok(())
                        }
                        None => Err("breaksave <ptr expr> <len expr> [match <text>] [follow <n>] [max <n>]".into()),
                    }
                }
            }
            "watch" => {
                // `watch <addr> [hex len]` (address expressions as for peek;
                // default 8 bytes) or `watch -`: data watchpoint, see
                // exception::data_watch.
                let a = parts.next().unwrap_or("");
                let n = parts.next().unwrap_or("8");
                if a == "-" {
                    info!("{}", exception::set_data_watch(None));
                    Ok(())
                } else {
                    match (debug_mem::parse_addr(a), u64::from_str_radix(n.trim_start_matches("0x"), 16)) {
                        (Ok(addr), Ok(len)) => {
                            info!("{}", exception::set_data_watch(Some((addr, addr + len.max(1)))));
                            Ok(())
                        }
                        (Err(e), _) => Err(e),
                        (_, Err(_)) => Err(format!("bad length '{n}'")),
                    }
                }
            }
            "loglevel" => {
                let (lvl, hle) = match parts.next().unwrap_or("") {
                    "trace" => (log::Level::Debug, true),
                    "debug" => (log::Level::Debug, false),
                    "info" => (log::Level::Info, false),
                    other => {
                        warn!("control: unknown log level '{other}'");
                        (log::Level::Info, false)
                    }
                };
                log::LEVEL.store(lvl as u8, std::sync::atomic::Ordering::Relaxed);
                log::TRACE_HLE.store(hle, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "ime" => {
                // Text for a pending system IME dialog (e.g. the character name).
                let text = line.trim_start().strip_prefix("ime").unwrap_or("").trim().to_string();
                *hle::libs::ime_dialog::CONTROL_TEXT.lock() = Some(text);
                Ok(())
            }
            "pressms" => {
                let names = parts.next().unwrap_or("");
                let ms = parts.next().and_then(|h| h.parse().ok()).unwrap_or(100);
                input::press_ms(names, ms)
            }
            "peek" => {
                // Debug: `peek <addr> [bytes]`, addr like 0x10a0, main+55404f8
                // or [main+55404f8]+8 ([..] reads a pointer).
                let a = parts.next().unwrap_or("");
                let n = parts.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(64).min(4096);
                debug_mem::peek(a, n)
            }
            "poke" => {
                // Debug: `poke <addr> <hex u32>...` (code pages included).
                let a = parts.next().unwrap_or("").to_string();
                let words: Vec<String> = parts.map(|s| s.to_string()).collect();
                debug_mem::poke(&a, &words)
            }
            "vmas" => {
                // Debug: guest address space layout.
                let m = crate::mem::map_read();
                let mut s = format!("{} guest mappings:", m.vmas.len());
                for v in m.vmas.values() {
                    s.push_str(&format!("\n  {:#014x}-{:#014x} {:>10} KiB {:?} prot {:#x} phys {:#x} '{}'", v.start, v.end(), v.size >> 10, v.kind, v.prot, v.phys, v.name));
                }
                drop(m);
                info!("{s}");
                Ok(())
            }
            "mark" => {
                pacing::mark(parts.next().unwrap_or("?"));
                Ok(())
            }
            "audiodump" => {
                // `audiodump [seconds]`: every open AudioOut port's stereo stream
                // for that long (default 20 s) into <run>/audio-<flip>/portN.f32.
                let secs = parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(20).min(600);
                match run_dir() {
                    Some(d) => {
                        let dir = d.join(format!("audio-{flip}"));
                        audio::start_dump(&dir, secs as usize * audio::RATE as usize);
                        Ok(())
                    }
                    None => Err("no run directory".to_string()),
                }
            }
            "stacks" => {
                sampler::log_stacks("control", parts.next().unwrap_or("GPU-"));
                Ok(())
            }
            "threads" => {
                thread::dump_threads("control");
                info!("{}", gpu::render::stall_report());
                Ok(())
            }
            "fibers" => {
                // Guest fibers, with return addresses on idle ones' stacks.
                info!("{}", hle::libs::fiber::report());
                Ok(())
            }
            "jobs" => {
                // The game's job queues and arrays (as in the stall report).
                info!("{}", jobdump::report());
                Ok(())
            }
            "cpu" => {
                thread::cpu_report();
                Ok(())
            }
            "replay" => {
                // replay <iterations> [<tunable> <a> <b>]: one frame's GPU
                // work replayed (gpu/replay.rs), the tunable alternating.
                let n = parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(20).min(1000);
                let mut rest: Vec<&str> = parts.by_ref().collect();
                // (`cmp`: each iteration's displayed image compared with the
                // two before it; `tl`: a timeline of the iterations,
                // gpu/timeline.rs.)
                let cmp = rest.contains(&"cmp");
                let tl = rest.contains(&"tl");
                rest.retain(|w| *w != "cmp" && *w != "tl");
                match rest.as_slice() {
                    [] => gpu::replay::start(n, None, cmp, tl),
                    [name, a, b] => match (a.parse::<i64>(), b.parse::<i64>()) {
                        (Ok(a), Ok(b)) => gpu::replay::start(n, Some((name.to_string(), a, b)), cmp, tl),
                        _ => Err("replay <iterations> [<tunable> <a> <b>] [cmp] [tl]".into()),
                    },
                    _ => Err("replay <iterations> [<tunable> <a> <b>] [cmp] [tl]".into()),
                }
            }
            "timeline" => {
                // timeline <flips>: the command processors', recorder's and
                // GPU's spans over the next flips (gpu/timeline.rs;
                // tools/timeline.py, tools/critpath.py). timeline hitch <ms>:
                // from now on, each frame of that many ms or more with the
                // frames around it (tools/hitchmap.py; 0 stops).
                let first = parts.next();
                if first == Some("hitch") {
                    gpu::timeline::start_hitch(parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(100))
                } else {
                    let n = first.and_then(|v| v.parse::<u32>().ok()).unwrap_or(4).clamp(2, 600);
                    gpu::timeline::start(n)
                }
            }
            "display" => {
                // display windowed|borderless|fullscreen|toggle: as Alt+Enter / settings.
                let m = match parts.next().unwrap_or("") {
                    "windowed" => Some(Some(config::DisplayMode::Windowed)),
                    "borderless" => Some(Some(config::DisplayMode::Borderless)),
                    "fullscreen" => Some(Some(config::DisplayMode::Fullscreen)),
                    "toggle" => Some(None),
                    _ => None,
                };
                match m {
                    Some(m) => gpu::vk::window::request_mode(m),
                    None => Err("display: windowed, borderless, fullscreen or toggle".into()),
                }
            }
            // The title's particle systems once (`particles.rs`).
            "handles" => {
                handlepool::report();
                Ok(())
            }
            "particles" => particles::report(),
            // `markerhash <title marker name>`: the value `tune skip_marker` takes.
            "markerhash" => {
                let name = parts.by_ref().collect::<Vec<_>>().join(" ");
                info!("marker hash of '{name}': {}", gpu::render::marker_hash(&name));
                Ok(())
            }
            "sample" => {
                // sample <ms> [starved|hitch|gap]: only while the graphics CP
                // waits for the title's next submission / during frames over
                // SOTC_LONG_FRAME_MS (150) / both.
                let ms = parts.next().and_then(|v| v.parse().ok()).unwrap_or(3000);
                let mode = parts.next();
                thread::sample_threads(ms, mode == Some("starved"), mode == Some("hitch") || mode == Some("gap"), mode == Some("gap"));
                Ok(())
            }
            "tune" => {
                let name = parts.next().unwrap_or("");
                let r = tune::set(name, parts.next().unwrap_or(""));
                if r.is_ok() && name == "guest_prio" {
                    thread::reapply_guest_priorities();
                }
                r
            }
            "memmap" => {
                // memmap [MiB]: the process's memory by kind in the log
                // (`mem::report`); with a size, also how much the process's
                // commit grows for a device-local allocation of that size
                // (made, measured and freed).
                mem::report();
                if let Some(mib) = parts.next().and_then(|v| v.parse::<u64>().ok()).filter(|&m| m > 0) {
                    gpu::vk::commit_probe(mib << 20);
                }
                Ok(())
            }
            "memdump" => {
                // memdump <hex addr> [bytes]: guest memory as dwords (with
                // their float values) in the log, up to 4 KiB.
                let addr = parts.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0);
                let len = parts.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(64).clamp(4, 4096) & !3;
                // (Reserved: the title's streamed textures leave their finest
                // levels so -- a read here would be fatal.)
                let mapped = mem::map_read().find(addr).is_some_and(|v| v.kind != mem::VmaKind::Reserved && addr + len <= v.end());
                if addr == 0 || addr % 4 != 0 || !mem::is_guest(addr, len) || !mapped {
                    Err(format!("memdump: {addr:#x}+{len:#x} is not mapped guest memory"))
                } else {
                    for row in (0..len).step_by(32) {
                        let words: Vec<u32> = (row..(row + 32).min(len)).step_by(4).map(|o| unsafe { std::ptr::read_volatile((addr + o) as *const u32) }).collect();
                        let hex: Vec<String> = words.iter().map(|w| format!("{w:08x}")).collect();
                        let flt: Vec<String> = words.iter().map(|&w| format!("{:.4}", f32::from_bits(w))).collect();
                        info!("memdump {:#x}: {} | {}", addr + row, hex.join(" "), flt.join(" "));
                    }
                    Ok(())
                }
            }
            "dumpafter" => {
                // dumpafter <ps,...> [max]: in traced frames, dump the targets
                // of draws with these pixel shaders right after them.
                let ps = gpu::render::parse_hex_list(parts.next().unwrap_or(""));
                let max = parts.next().and_then(|v| v.parse().ok()).unwrap_or(12);
                *gpu::render::DUMP_AFTER.lock() = Some((ps, max, 0));
                Ok(())
            }
            "cmpinvert" => {
                // cmpinvert <shader>:<pc>[:<pc>...][;...] ("cmpinvert -" clears):
                // those compares give the opposite result.
                *gpu::shaders::CMP_INVERT.lock() = gpu::shaders::parse_cmp_invert(parts.next().unwrap_or(""));
                gpu::shaders::note_shader_debug();
                Ok(())
            }
            "skipps" => {
                // skipps <ps,...>: skip draws with these pixel (or vertex) shaders ("skipps -" clears).
                *gpu::render::SKIP_PS.lock() = gpu::render::parse_hex_list(parts.next().unwrap_or(""));
                gpu::render::SKIP_ANY.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "skipcs" => {
                // skipcs <cs,...>: skip dispatches of these compute shaders ("skipcs -" clears).
                *gpu::render::SKIP_CS.lock() = gpu::render::parse_hex_list(parts.next().unwrap_or(""));
                gpu::render::SKIP_ANY.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "tracefull" => {
                // tracefull <shader,...>: traces show these shaders' buffers whole.
                *gpu::render::TRACE_FULL_ADDRS.lock() = Some(gpu::render::parse_hex_list(parts.next().unwrap_or("")));
                Ok(())
            }
            "psdebug" => {
                // psdebug <ps>:<pc>:v<N>[:<pc>:v<M>][;...]: that pixel shader exports
                // v[N..N+2] as captured after pc instead of its colors ("psdebug -" clears).
                *gpu::shaders::DEBUG_CAPTURES.lock() = Some(gpu::shaders::parse_debug_capture(parts.next().unwrap_or("")));
                gpu::shaders::note_shader_debug();
                Ok(())
            }
            "dumpbases" => {
                // dumpbases <hex,...>: `dump` writes only images at these guest
                // bases, uploaded textures included ("dumpbases -": all
                // GPU-written images again).
                *gpu::render::DUMP_BASES.lock() = Some(gpu::render::parse_hex_list(parts.next().unwrap_or("")));
                Ok(())
            }
            "texlog" => {
                // texlog <n>: log the next n lookups of textures `SOTC_TEX_LOG`
                // selects (sizes and data formats).
                let n = parts.next().and_then(|v| v.parse().ok()).unwrap_or(100);
                gpu::render::TEX_LOG_LEFT.store(n, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "aliaslog" => {
                // aliaslog <n>: log the next n alias copies and texture
                // lookups of images at the `dumpbases` bases (all without).
                let n = parts.next().and_then(|v| v.parse().ok()).unwrap_or(200);
                gpu::render::ALIAS_LOG.store(n, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "evict" => {
                // evict [age]: an eviction pass now, of the CPU-sourced
                // textures and shadow copies unused for `age` frames (0, the
                // default: all of them), whatever `tune evict_images` says.
                let age = parts.next().and_then(|v| v.parse::<i64>().ok()).unwrap_or(0).max(0);
                gpu::render::EVICT_NOW.store(age, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "imagelist" => {
                // imagelist: the images in VRAM by kind at the next flip
                // (`Renderer::image_list`).
                gpu::render::IMAGE_LIST.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "movetest" => {
                // movetest <n>: the n most recently used movable textures
                // moved to new images at the next flip (a check that moved
                // textures render the same; `render::MOVE_TEST`).
                let n = parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(100);
                gpu::render::MOVE_TEST.store(n, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "compact" => {
                // compact [passes]: image-block move passes at the next flips
                // (4 by default) whatever the VRAM pressure says
                // (`render::MOVE_FORCE`, `tune block_move`).
                let n = parts.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(4);
                gpu::render::MOVE_FORCE.store(n, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "reupload" => {
                // reupload [n]: the n largest CPU-sourced textures in use (100
                // by default) uploaded again at the next frame -- an upload
                // burst without new images (`render::REUPLOAD_NOW`).
                let n = parts.next().and_then(|v| v.parse::<i64>().ok()).unwrap_or(100).max(0);
                gpu::render::REUPLOAD_NOW.store(n, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "dumpraw" => {
                // dumpraw <0|1>: image dumps also write raw texels (.bin).
                let on = parts.next().is_none_or(|v| v != "0");
                gpu::render::DUMP_RAW.store(on, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "nostencil" => {
                // nostencil <ps,...>: draws with these pixel shaders run without
                // their stencil test ("nostencil -" clears).
                *gpu::render::NOSTENCIL_PS.lock() = gpu::render::parse_hex_list(parts.next().unwrap_or(""));
                Ok(())
            }
            "quit" => {
                info!("control: quit at flip {flip}");
                shutdown(0);
            }
            _ => Err(format!("unknown command '{cmd}'")),
        };
        match result {
            Ok(()) => info!("control: '{line}' at flip {flip}, audio dump frame {}", audio::dumped_frames(0)),
            Err(e) => warn!("control: '{line}': {e}"),
        }
    }
}

pub fn fatal_report(text: &str) {
    crate::log::write(crate::log::Level::Error, format_args!("{text}"));
    if let Some(dir) = RUN_DIR.get() {
        let _ = std::fs::write(dir.join("crash.txt"), crate::log::redact(text).as_bytes());
    }
}

fn thread_summary() -> String {
    let mut s = String::new();
    if let Some(threads) = thread::THREADS.try_lock() {
        for t in threads.iter() {
            let state = match t.exited.try_lock() {
                Some(g) => match *g {
                    Some(v) => format!("exited({v:#x})"),
                    None => "running".into(),
                },
                None => "?".into(),
            };
            s.push_str(&format!("    thread {} '{}' host-tid {} {}\n", t.id, t.name(), t.host_tid.load(std::sync::atomic::Ordering::Relaxed), state));
        }
    }
    s
}

pub fn fatal_exit(code: u32, reason: &str) -> ! {
    crate::log::write(crate::log::Level::Error, format_args!("terminating: {reason}\n{}", thread_summary()));
    crate::log::try_flush();
    // (A save-data write in progress on another thread finishes first.)
    hle::libs::savedata::wait_writes(Duration::from_millis(1500));
    // (A display mode switched for exclusive fullscreen goes back.)
    gpu::vk::window::restore_display();
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code);
    }
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

/// The port's launcher beside this program takes over (a first start without the game's folder); false where there is none.
fn start_launcher(beside: &Path) -> bool {
    let p = beside.join(format!("sotc-launcher{}", std::env::consts::EXE_SUFFIX));
    p.is_file() && std::process::Command::new(&p).spawn().is_ok()
}

/// The game's folder chosen by the player (a first start finding none):
/// the folder holding eboot.bin, or one with the prepared copy's
/// `CUSA08809` inside; remembered in settings.txt `game_dir`. None:
/// cancelled.
fn choose_game_folder() -> Option<PathBuf> {
    for _ in 0..3 {
        let dir = pcmenu::saves::pick_folder(0, "Choose your Shadow of the Colossus game folder (the one holding eboot.bin)", None)?;
        let found = [dir.clone(), dir.join("CUSA08809")].into_iter().find(|d| d.join("eboot.bin").is_file());
        match found {
            Some(d) => {
                info!("game folder chosen: {}", d.display());
                config::persist("game_dir", &d.display().to_string());
                return Some(d);
            }
            None => config::user_error("Shadow of the Colossus (sotc)", &format!("{} holds no eboot.bin: choose the folder of the prepared game (sotc-prep extract's --out).", dir.display())),
        }
    }
    None
}

/// The previous start did not close properly: its marker is left
/// (`Paths::running_marker`, removed at a clean exit) and the program it
/// names no longer runs (a second start while the game runs is no crash).
/// Its log folder.
fn unclean_previous(paths: &config::Paths) -> Option<String> {
    let text = std::fs::read_to_string(paths.running_marker()).ok()?;
    let pid: u32 = text.lines().find_map(|l| l.strip_prefix("pid "))?.trim().parse().ok()?;
    if pid == std::process::id() || process_alive(pid) {
        return None;
    }
    Some(text.lines().find_map(|l| l.strip_prefix("run ")).unwrap_or("").trim().to_string())
}

fn process_alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return false;
        }
        let mut code = 0u32;
        let alive = GetExitCodeProcess(h, &mut code) != 0 && code == STILL_ACTIVE as u32;
        CloseHandle(h);
        alive
    }
}

/// Asks whether to start in safe mode (the default settings for this start;
/// settings.txt stays as it is). True: safe mode.
fn offer_safe_mode(log: &str) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging::{IDYES, MB_DEFBUTTON2, MB_ICONWARNING, MB_SETFOREGROUND, MB_YESNO, MessageBoxW};
    let wide = |s: &str| s.encode_utf16().chain(std::iter::once(0)).collect::<Vec<u16>>();
    let where_ = if log.is_empty() { String::new() } else { format!("\n\nIts log: {log}\\sotc.log") };
    let text = format!(
        "Shadow of the Colossus did not close properly the last time it ran.{where_}\n\nStart in safe mode this time? Safe mode uses the default settings for this one start; your own settings stay as they are for the next.\n\nYes: safe mode. No: your settings."
    );
    let (t, c) = (wide(&text), wide("Shadow of the Colossus (sotc)"));
    unsafe { MessageBoxW(std::ptr::null_mut(), t.as_ptr(), c.as_ptr(), MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2 | MB_SETFOREGROUND) == IDYES }
}

/// A value after a command-line option, or `early_failure`.
fn need(args: &mut impl Iterator<Item = String>, what: &str) -> String {
    args.next().unwrap_or_else(|| early_failure(&format!("{what} (check the game's launch options).")))
}

/// A failure before the log exists (the guest address range, the TLS slot,
/// the command line): saved as `startup-error.txt` in the logs folder and
/// shown, unless the command line turns dialogs off (scripted runs); then
/// exit. Players had seen nothing at all -- printed to a console a window
/// program does not have -- as another port's issue #14 reported (a crash at
/// the start under Proton, no log).
fn early_failure(text: &str) -> ! {
    fails_early(exit::ARGUMENTS, text)
}
fn fails_early(code: u32, text: &str) -> ! {
    eprintln!("{text}");
    let dir = config::Paths::current().logs();
    let file = dir.join("startup-error.txt");
    let saved = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&file, format!("{} sotc {}: {}\r\n", utc_stamp(), env!("CARGO_PKG_VERSION"), text.replace('\n', "\r\n")))).is_ok();
    let quiet = read_by_somebody() || std::env::args().any(|a| matches!(a.as_str(), "--no-dialogs" | "--launcher" | "--headless" | "--behind" | "--seconds" | "--control"));
    if !quiet {
        use windows_sys::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MB_OK, MB_SETFOREGROUND, MessageBoxW};
        let shown = if saved { format!("{text}\n\n(Saved in {})", file.display()) } else { text.to_string() };
        let wide = |s: &str| s.encode_utf16().chain(std::iter::once(0)).collect::<Vec<u16>>();
        let (t, c) = (wide(&shown), wide("Shadow of the Colossus (sotc)"));
        unsafe { MessageBoxW(std::ptr::null_mut(), t.as_ptr(), c.as_ptr(), MB_OK | MB_ICONERROR | MB_SETFOREGROUND) };
    }
    std::process::exit(code as i32);
}

/// Player-facing startup failure: logged, shown (with dialogs on), exit.
fn startup_failure(title: &str, text: &str, code: u32) -> ! {
    config::user_error(title, text);
    fatal_exit(code, title);
}

/// PGO training builds (`--cfg sotc_pgo_gen` with `-Cprofile-generate`,
/// tools/pgo.ps1): the process ends with TerminateProcess, which skips the
/// profiler runtime's exit handler, so the counters are written here.
#[cfg(sotc_pgo_gen)]
fn write_pgo_profile() {
    unsafe extern "C" {
        fn __llvm_profile_write_file() -> i32;
    }
    let r = unsafe { __llvm_profile_write_file() };
    info!("PGO profile written (status {r})");
}

#[cfg(not(sotc_pgo_gen))]
fn write_pgo_profile() {}

/// The process is shutting down (`shutdown`): waits that would hold it give up.
static SHUTTING_DOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn shutting_down() -> bool {
    SHUTTING_DOWN.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn shutdown(code: i32) -> ! {
    SHUTTING_DOWN.store(true, std::sync::atomic::Ordering::Relaxed);
    // A save being written finishes first.
    hle::libs::savedata::wait_writes(Duration::from_secs(3));
    gpu::vk::window::restore_display();
    if code == 0 {
        if native::on() {
            native::stop();
        } else {
            // (Pipelines compiling on workers go into the cache too.)
            gpu::pcompile::idle(Duration::from_secs(3));
            gpu::render::save_pipeline_cache(Duration::ZERO);
            gpu::manifest::flush();
        }
        if let Some(p) = config::try_paths() {
            let _ = std::fs::remove_file(p.running_marker());
        }
    }
    pacing::finish();
    write_pgo_profile();
    info!("shutdown with status {code}\n{}", thread_summary());
    crate::log::flush();
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code as u32);
    }
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

fn read_proc_param(m: &loader::LoadedModule) -> (u64, String, i32) {
    let mut stack = 0u64;
    let mut name = "GAME_MainThread".to_string();
    let mut prio = hle::kernel::pthread::PRIO_DEFAULT;
    if let Some(pp) = m.proc_param {
        unsafe {
            let size = *(pp as *const u64);
            let magic = *((pp + 8) as *const u32);
            let sdk = *((pp + 0x10) as *const u64);
            hle::kernel::misc::SDK_VERSION.store(sdk, std::sync::atomic::Ordering::Relaxed);
            info!("proc param at {pp:#x}: size {size:#x} magic {magic:#x} sdk {sdk:#x}");
            let field = |off: u64| if off + 8 <= size { *((pp + off) as *const u64) } else { 0 };
            let name_pp = field(0x20);
            if name_pp != 0 && *(name_pp as *const u64) != 0 {
                name = hle::cstr(*(name_pp as *const u64) as *const u8).to_string();
            }
            let prio_p = field(0x28);
            if prio_p != 0 {
                prio = *(prio_p as *const i32);
            }
            let stack_p = field(0x30);
            if stack_p != 0 {
                stack = *(stack_p as *const u32) as u64;
            }
        }
    }
    (stack, name, prio)
}

#[global_allocator]
static ALLOCATOR: falloc::Falloc = falloc::Falloc;

/// NVIDIA's driver keeps what it compiled in a disk cache that every program shares (a gigabyte or a few), which other games fill;
/// the port's shaders then had to be compiled again at the next start, and the world waited (2026-12-22: with an empty driver cache
/// a start held its loading screen 21.6 s, although the port's own pipeline cache, 592 MiB, was read: the driver doesn't put into it
/// what its disk cache served). So the driver keeps the port's in a folder of its own, in the port's cache folder (removed with it),
/// unless one is given (`__GL_SHADER_DISK_CACHE_PATH`, which the driver reads when it is loaded; other makers' drivers ignore it).
/// What was done, for the log (made later).
fn driver_cache(paths: &config::Paths) -> String {
    const VAR: &str = "__GL_SHADER_DISK_CACHE_PATH";
    if std::env::var_os(VAR).is_some() {
        return format!("the graphics driver's shader cache: as given ({VAR})");
    }
    let dir = paths.cache.join("nvcache");
    match std::fs::create_dir_all(&dir) {
        // SAFETY: before the graphics driver is loaded and before the game's threads begin; nothing reads the environment meanwhile.
        Ok(()) => {
            unsafe { std::env::set_var(VAR, &dir) };
            format!("the graphics driver's shader cache: {}", dir.display())
        }
        Err(e) => format!("the graphics driver's shader cache stays the shared one: {} can't be made ({e})", dir.display()),
    }
}

fn main() {
    // (The fault host -- this executable started by itself to answer title-code
    // faults off the red zone, faulthost.rs -- does nothing else.)
    if let Some(code) = faulthost::host_entry() {
        std::process::exit(code);
    }
    falloc::ON.store(tune::get(tune::FAST_ALLOC) != 0, std::sync::atomic::Ordering::Relaxed);
    // The guest address range must be reserved before the process grows.
    if let Err(e) = mem::reserve_guest_range() {
        fails_early(exit::ADDRESSES, &format!(
            "The game's memory could not be set up: {e}.\n\nThe PS4 program needs fixed addresses in this process, and something else is loaded there -- an overlay or other software that injects itself into games, or Wine/Proton's layout. Close such software and start the game again."
        ));
    }
    let slot = match tls::init_slot() {
        Ok(s) => s,
        Err(e) => fails_early(exit::ADDRESSES, &format!("Windows could not give the game the thread storage it needs: {e}.\n\nSoftware injected into the game may have taken it; close such software and start again.")),
    };
    if std::env::args().any(|a| a == "--decode-at9" || matches!(a.as_str(), "--probe-media" | "--probe-hardware" | "--check-game" | "--help" | "-h" | "/?" | "--version")) {
        unsafe { windows_sys::Win32::System::Console::AttachConsole(windows_sys::Win32::System::Console::ATTACH_PARENT_PROCESS) };
    }
    dpi_aware();
    let mut cfg = parse_args();
    // (The start after one that did not close properly -- a crash, or the
    // game ended from outside -- offers safe mode: with no launcher, the
    // player's way past settings that keep it from starting.)
    if cfg.dialogs && !cfg.safe_mode {
        if let Some(log) = unclean_previous(&cfg.paths) {
            cfg.safe_mode = offer_safe_mode(&log);
        }
    }
    // (A new version's first start without its launcher: settings and saves of the one before.)
    let taken = {
        let (paths, taken) = sotc_config::carry::take_over(&cfg.paths);
        cfg.paths = paths;
        taken
    };
    // (Before anything loads the graphics driver: a first start's settings ask the card what it is.)
    let driver_cache = driver_cache(&cfg.paths);
    let setting_errors = config::init(cfg.paths.clone(), cfg.safe_mode, cfg.dialogs);
    if !single_instance() {
        config::user_error("Shadow of the Colossus (sotc)", "The game is already running.");
        std::process::exit(exit::RUNNING as i32);
    }
    let paths = config::paths();
    let runs = paths.logs();
    prune_runs(&runs, paths.logs_kept(), paths.logs_slim_budget());
    let run_dir = runs.join(utc_stamp());
    if let Err(e) = std::fs::create_dir_all(&run_dir).and_then(|_| log::init(&run_dir.join("sotc.log"))) {
        config::user_error("Shadow of the Colossus (sotc)", &format!("Cannot write the log folder {}: {e}", run_dir.display()));
        std::process::exit(exit::FOLDER as i32);
    }
    RUN_DIR.set(run_dir.clone()).ok();
    log::set_thread_name("host");
    match taken {
        Some(Ok(s)) => info!("{s}"),
        Some(Err(s)) => warn!("{s}"),
        None => {}
    }
    if let Some(s) = config::first_start() {
        info!("first start: settings chosen for this PC: {s}");
    }
    // (Left behind if this run does not exit cleanly: the next start offers
    // safe mode, `unclean_previous`.)
    let _ = std::fs::write(paths.running_marker(), format!("pid {}\nrun {}\n", std::process::id(), run_dir.display()));
    let mut app_dirs = app_dirs(&cfg, config::settings());
    if cfg.debug || cfg.trace {
        log::LEVEL.store(log::Level::Debug as u8, std::sync::atomic::Ordering::Relaxed);
    }
    log::TRACE_HLE.store(cfg.trace, std::sync::atomic::Ordering::Relaxed);
    if let Some(ms) = std::env::var("SOTC_SLOW_HLE_MS").ok().and_then(|v| v.trim().parse::<f64>().ok()) {
        hle::SLOW_NS.store((ms * 1e6) as u64, std::sync::atomic::Ordering::Relaxed);
        info!("logging HLE calls of {ms} ms or more");
    }
    hle::LENIENT_IMPORTS.store(cfg.lenient, std::sync::atomic::Ordering::Relaxed);
    info!("sotc {} | run dir {} | TLS slot {}", env!("CARGO_PKG_VERSION"), run_dir.display(), slot);
    info!(
        "layout {:?}: settings and saves {}, caches {}{}{}",
        paths.layout,
        paths.user.display(),
        paths.cache.display(),
        if cfg.safe_mode { " | SAFE MODE (default settings)" } else { "" },
        if cfg.launcher { " | started by the launcher" } else { "" }
    );
    for e in &setting_errors {
        warn!("{e} (default used)");
    }
    info!("{driver_cache}");
    // (Before anything counts the logical processors: the settings line below
    // reports the automatic worker count, kept for the session.)
    // SOTC_CPU_AFFINITY=<hex mask>: run on those logical CPUs only (e.g. 0xfff:
    // six cores with SMT, to measure a smaller CPU than the host's).
    if let Some(mask) = std::env::var("SOTC_CPU_AFFINITY").ok().and_then(|v| usize::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()) {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessAffinityMask};
        if unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) } != 0 {
            info!("CPU affinity {mask:#x} ({} logical CPUs)", mask.count_ones());
        } else {
            warn!("SOTC_CPU_AFFINITY {mask:#x}: SetProcessAffinityMask failed");
        }
    }
    cores::begin();
    {
        let s = config::settings();
        info!(
            "settings: {:?} on {} (window {}x{}, fullscreen {:?} @ {} Hz), vsync {:?}, scaling {:?} {:?}, frame cap {:?}, new shaders {:?}, recording threads {}, gpu {}, volume {}",
            s.display_mode, s.monitor, s.window_width, s.window_height, s.resolution, s.refresh_rate, s.vsync, s.scaling, s.filter, s.frame_cap, s.new_shaders, s.recording_threads.map_or_else(|| format!("auto ({})", gpu::par::auto_workers()), |n| n.to_string()), s.gpu, s.volume
        );
    }
    cpu_check();
    exception::install();
    exception::red_zone_check();
    // (Shader programs into the run dir: development runs, unless
    // SOTC_SHADER_DUMP says otherwise.)
    let dump_programs = match std::env::var("SOTC_SHADER_DUMP").as_deref() {
        Ok("0") => false,
        Ok(_) => true,
        Err(_) => paths.layout == config::Layout::Dev,
    };
    gpu::shader_dump::init(run_dir.join("shaders"), dump_programs);
    if std::env::var_os("SOTC_TEST_FAULT").is_some() {
        info!("SOTC_TEST_FAULT: writing to an invalid address from host code");
        unsafe { std::ptr::write_volatile(0x32c3be8 as *mut u64, 1) };
    }
    hle::kernel::time::init();
    // Millisecond timeouts (GPU label waits, timed condvar waits) otherwise
    // round up to the 15.6 ms default scheduler tick. SOTC_TIMER_PERIOD=<ms>
    // (0: leave the system default) for A/B runs.
    let period = std::env::var("SOTC_TIMER_PERIOD").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(1);
    if period != 0 {
        let r = unsafe { windows_sys::Win32::Media::timeBeginPeriod(period) };
        info!("timer resolution {period} ms: {}", if r == 0 { "set" } else { "refused" });
    }
    {
        let n = thread::apply_cpu_budget();
        use tune::{COPY_SPIN_US, HRT_SPIN, MUTEX_SPINS, REC_SPIN_US, get};
        info!(
            "CPU budget: {n} logical processors: copy/record threads poll {}/{} us, guest mutexes spin {} pauses, timer spin {}",
            get(COPY_SPIN_US),
            get(REC_SPIN_US),
            get(MUTEX_SPINS),
            get(HRT_SPIN)
        );
    }
    // The renderer runs whether or not frames reach a window: headless runs (and a
    // window that could not be shown) render offscreen; screenshots still work.
    // The game files first: nothing else is worth starting without them.
    info!("game folders (highest priority first): {:?}", app_dirs);
    // (A first start without the game where the settings say: the player
    // chooses its folder, remembered in settings.txt `game_dir`.)
    if !app_dirs.iter().any(|d| d.join("eboot.bin").exists()) {
        if cfg.dialogs && start_launcher(&paths.exe_dir) {
            info!("no game files where the settings say: the launcher takes over");
            fatal_exit(exit::NO_GAME, "no game files");
        }
        if let Some(dir) = cfg.dialogs.then(choose_game_folder).flatten() {
            app_dirs = vec![dir];
        }
    }
    let Some(eboot_path) = app_dirs.iter().map(|d| d.join("eboot.bin")).find(|p| p.exists()) else {
        let dirs: Vec<String> = app_dirs.iter().map(|d| format!("  {}", d.display())).collect();
        startup_failure(
            "Game files not found",
            &format!(
                "No game files (eboot.bin) were found in:\n{}\n\nPrepare the game from your own PS4 package with sotc-prep (README.txt says how), then start again and choose its folder (or set game_dir in settings.txt).",
                dirs.join("\n")
            ),
            exit::NO_GAME,
        );
    };
    // The renderer runs whether or not frames reach a window: headless runs (and a
    // window that could not be shown) render offscreen; screenshots still work.
    let title = format!("Shadow of the Colossus - sotc {}{}", env!("CARGO_PKG_VERSION"), if cfg.safe_mode { " (safe mode)" } else { "" });
    if native::on() {
        if let Err(e) = native::start((!cfg.headless).then_some(title.as_str())) {
            startup_failure("Graphics unavailable", &format!("The renderer could not start:\n{e}\n\nIt needs a graphics card and driver with Vulkan 1.3 (update the graphics driver)."), exit::GRAPHICS);
        }
        hide_own_console();
    } else if !cfg.headless {
        match gpu::vk::present::init(&title) {
            Ok(()) => hide_own_console(),
            Err(e) => warn!("no presentation window ({e}): rendering offscreen"),
        }
    }
    if native::on() {
    } else if let Err(e) = gpu::vk::init().and_then(|_| {
        // (SOTC_PIPELINE_CACHE=0: none - pipelines compile afresh, e.g. to
        // measure compile times.)
        if std::env::var("SOTC_PIPELINE_CACHE").map_or(true, |v| v != "0") {
            gpu::render::set_pipeline_cache_path(paths.pipeline_cache());
            // (Earlier sessions' translations, then their pipelines compiled
            // again into it.)
            gpu::tcache::init(paths.pipeline_cache().with_file_name("translation-cache.bin"));
            gpu::acache::init(paths.pipeline_cache().with_file_name("analysis-cache.bin"));
            gpu::manifest::init(paths.pipeline_cache().with_file_name("pipeline-manifest.bin"));
        }
        gpu::render::init()
    }) {
        startup_failure(
            "Graphics unavailable",
            &format!("The Vulkan renderer could not start:\n{e}\n\nsotc needs a graphics card and driver with Vulkan 1.3 (NVIDIA, AMD or Intel; update the graphics driver)."),
            exit::GRAPHICS,
        );
    }
    gpu::vk::post::set_sharpening(crate::config::settings().sharpening);
    if !native::on() {
        latency::set_mode(crate::config::settings().low_latency);
        focus::set_pause(crate::config::settings().pause_unfocused);
        audio::set_mute_unfocused(crate::config::settings().mute_unfocused);
    }
    // (`SOTC_UPSCALER=dlss|fsr|xess` for test runs, which keep the settings as they are.)
    let aa = std::env::var("SOTC_UPSCALER").ok().and_then(|v| sotc_config::settings::AntiAliasing::ALL.iter().find(|a| a.key() == v).copied());
    gpu::upscale::set_method(gpu::upscale::Method::from_setting(aa.unwrap_or(crate::config::settings().anti_aliasing)));

    // Guest file system.
    let rt = paths.runtime();
    for d in ["temp0", "download0", "data", "savedata"] {
        hle::kernel::fs::ensure_dir(&rt.join(d));
    }
    let mut app_layers = app_dirs.clone();
    // The frame-rate limit (settings.txt `frame_cap`, `tune frame_cap`) is the
    // title's own mode, its `TargetFramesPerSeconds` ConVar (EFramesPerSecond:
    // 0 unlocked, 1 60 fps, 2 30 -- a base PS4's --, 3 20): its frame step
    // (0x25ae80) hands it to the video output (0x95ef0), which sets the flip
    // rate from it -- 60 Hz for 0 and 1 (`con TargetFramesPerSeconds 1` in
    // gameplay, run 20261027-224428: sceVideoOutSetFlipRate(0)). Menus run at
    // 60 Hz in every mode (the UI manager's override).
    let mut title_defaults = cfg.title_defaults.clone();
    match hle::libs::videoout::frame_cap() {
        config::FrameCap::Fps60 => title_defaults.push("+TargetFramesPerSeconds=1".to_string()),
        config::FrameCap::Off => title_defaults.push("+TargetFramesPerSeconds=0".to_string()),
        config::FrameCap::Game => {}
    }
    if pcmenu::enabled() {
        title_defaults.extend(pcmenu::title_args());
    }
    if let Some(l) = title_args_layer(&app_dirs, &rt.join("app0-args"), &title_defaults, &cfg.title_args) {
        app_layers.insert(0, l);
    }
    hle::kernel::fs::mount("/app0", app_layers.clone(), false);
    pcmenu::init();
    prompts::init();
    hle::kernel::fs::mount("/hostapp", app_layers, false);
    hle::kernel::fs::mount("/temp0", vec![rt.join("temp0")], true);
    hle::kernel::fs::mount("/temp", vec![rt.join("temp0")], true);
    hle::kernel::fs::mount("/download0", vec![rt.join("download0")], true);
    hle::kernel::fs::mount("/data", vec![rt.join("data")], true);
    // The title opens its own log under /app0/logs (refused on the read-only
    // package): kept in the run directory.
    if let Some(d) = crate::run_dir() {
        let logs = d.join("game-logs");
        hle::kernel::fs::ensure_dir(&logs);
        hle::kernel::fs::mount("/app0/logs", vec![logs], true);
    }
    let (saves, save_backups) = paths.save_dirs(crate::config::settings().save_dir.as_deref());
    hle::libs::savedata::init(saves, save_backups);

    // Modules.
    let t0 = Instant::now();
    let eboot = loader::load(&eboot_path, true).unwrap_or_else(|e| {
        startup_failure("Game files unusable", &format!("Loading {} failed: {e}\n\nCheck the game folder (settings.txt game_dir; empty it to choose again).", eboot_path.display()), exit::GAME_UNUSABLE);
    });
    let mut libs: Vec<Arc<loader::LoadedModule>> = Vec::new();
    // (Sony's file library only to compare with: `hle::libs::files` reads the game's files.)
    for name in ["libc.prx", "libSceFios2.prx"].into_iter().take(if hle::libs::files::how() == hle::libs::files::How::Ours { 1 } else { 2 }) {
        let p = app_dirs.iter().map(|d| d.join("sce_module").join(name)).find(|p| p.exists());
        match p {
            Some(p) => match loader::load(&p, false) {
                Ok(m) => libs.push(m),
                Err(e) => startup_failure("Game files unusable", &format!("Loading {} failed: {e}\n\nCheck the game folder (settings.txt game_dir; empty it to choose again).", p.display()), exit::GAME_UNUSABLE),
            },
            None => warn!("{name} not found in sce_module"),
        }
    }
    let _ = hle::registry();
    let modules: Vec<Arc<loader::LoadedModule>> = loader::MODULES.read().clone();
    for m in &modules {
        match loader::relocate(m) {
            Ok(s) => info!("{}: linked (lle {}, hle {}, unresolved {}, weak-null {})", m.name, s.lle, s.hle, s.unresolved, s.weak_null),
            Err(e) => {
                error!("relocating {} failed: {e}", m.name);
                fatal_exit(exit::GAME_UNUSABLE, "link failure");
            }
        }
    }
    for m in &modules {
        match loader::finalize(m) {
            Ok(s) => loader::report_patch(m, &s),
            Err(e) => {
                error!("finalizing {} failed: {e}", m.name);
                fatal_exit(exit::GAME_UNUSABLE, "patch failure");
            }
        }
    }
    let unresolved = hle::UNRESOLVED.read().len();
    info!("load+link+patch took {:.1} ms; {} distinct unresolved function imports", t0.elapsed().as_secs_f64() * 1000.0, unresolved);
    {
        // The full list (library, name or NID, importer) for triage: unresolved.txt.
        let mut lines: Vec<String> = hle::UNRESOLVED
            .read()
            .iter()
            .map(|u| format!("{:<28} {:<48} {}{}", u.lib, hle::describe_nid(&u.nid), u.importer, if u.is_data { " (data)" } else { "" }))
            .collect();
        lines.sort();
        lines.dedup();
        let _ = std::fs::write(run_dir.join("unresolved.txt"), lines.join("\n") + "\n");
    }

    // Guest main thread.
    let (stack, name, prio) = read_proc_param(&eboot);
    let stack = stack.max(8 << 20);
    let main_t = thread::new_thread(&name, eboot.entry, 0, stack, prio);
    let eboot2 = eboot.clone();
    thread::spawn_host(
        &name,
        stack as usize + (1 << 20),
        Box::new(move || {
            thread::enter(main_t);
            for m in &libs {
                if let Some(init) = m.init {
                    info!("starting module {} at {}", m.name, loader::describe_addr(init));
                    let r = thread::run_entry(main_t, init, 0, 0);
                    info!("module {} start returned {:#x}", m.name, r);
                }
            }
            let params = mem::arena_alloc(40, 8);
            unsafe {
                *(params as *mut u32) = 1;
                *((params + 8) as *mut u64) = mem::arena_cstr("eboot.bin");
            }
            exception::break_save_from_env();
            if let Ok(list) = std::env::var("SOTC_BREAK") {
                for tok in list.split(',').map(str::trim).filter(|t| !t.is_empty()) {
                    let Ok(off) = u64::from_str_radix(tok.trim_start_matches("0x"), 16) else {
                        warn!("SOTC_BREAK: '{tok}' is not a hex offset: ignored");
                        continue;
                    };
                    match exception::install_breakpoint(eboot2.base + off, eboot2.base) {
                        Ok(()) => info!("breakpoint at {}", loader::describe_addr(eboot2.base + off)),
                        Err(e) => warn!("breakpoint {off:#x}: {e}"),
                    }
                }
            }
            info!("entering {} at {}", eboot2.name, loader::describe_addr(eboot2.entry));
            let r = thread::run_entry(main_t, eboot2.entry, params, hle::kernel::misc::rtld_exit_fn());
            info!("eboot entry returned {r:#x}");
            shutdown(r as i32);
        }),
    )
    .expect("spawn main thread");

    let start = Instant::now();
    let mut control = cfg.control.clone().map(|p| (p, 0u64));
    let mut ticks = 0u64;
    // Hang report: once flips have started, a 10 s gap logs what every thread is in.
    let (mut last_flip, mut last_flip_at, mut hang_reported) = (0u64, Instant::now(), false);
    loop {
        std::thread::sleep(Duration::from_millis(250));
        ticks += 1;
        if ticks % 40 == 1 {
            envmon::report();
        }
        let flip = gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        if flip != last_flip {
            (last_flip, last_flip_at, hang_reported) = (flip, Instant::now(), false);
        } else if flip > 0 && !hang_reported && last_flip_at.elapsed() > Duration::from_secs(10) {
            hang_reported = true;
            warn!("no flip for 10 s (last flip {flip})");
            // (Each part written out before the next: a part that blocks on a lock a stuck thread holds kept the earlier parts in the
            // log's buffer too, run 20261222-160014.)
            thread::dump_threads("no flips");
            crate::log::try_flush();
            // (And where each fiber put aside waits: the game's jobs run on fibers, and a job that waits for another is one.)
            info!("{}", hle::libs::fiber::report());
            crate::log::try_flush();
            // (And the game's job queues: where each job array is, which counters jobs wait for.)
            info!("{}", jobdump::report());
            crate::log::try_flush();
            native::report();
            crate::log::try_flush();
            // (Where the port's own threads stand, the frame builder's above all: innermost first, as offsets in the modules;
            // `tools/profile.py` or llvm-symbolizer names them from the executable.)
            sampler::log_stacks("no flips", "");
            // (Diagnosing the starts that hung while loading: whether waking the game's sleeping job workers lets the game go on,
            // which would mean a wake-up was lost, not a start condition never met.)
            if std::env::var("SOTC_WAKE_ON_STALL").is_ok_and(|v| v == "1") {
                let n = hle::kernel::sync::wake_waiters("BPE JobWorkerThread");
                warn!("no flips: {n} sleeping job workers woken (SOTC_WAKE_ON_STALL)");
            }
        }
        if ticks % 8 == 0 && exception::break_stats_enabled() {
            exception::dump_break_stats();
        }
        crate::log::try_flush();
        if let Some((path, offset)) = control.as_mut() {
            poll_control(path, offset);
        }
        if gpu::vk::window::CLOSED.load(std::sync::atomic::Ordering::SeqCst) {
            info!("window closed by user");
            shutdown(0);
        }
        if let Some(s) = cfg.seconds {
            if start.elapsed() >= Duration::from_secs(s) {
                info!("time limit of {s}s reached");
                shutdown(0);
            }
        }
    }
}

#[cfg(test)]
mod prune_tests {
    use super::*;

    /// A run with a log, a shot, a shader dump and the title's log.
    fn make_run(runs: &Path, name: &str, log_bytes: usize) -> PathBuf {
        let d = runs.join(name);
        std::fs::create_dir_all(d.join("shaders")).unwrap();
        std::fs::create_dir_all(d.join("game-logs")).unwrap();
        std::fs::write(d.join("sotc.log"), vec![b'x'; log_bytes]).unwrap();
        std::fs::write(d.join("shot_a.png"), b"png").unwrap();
        std::fs::write(d.join("timeline-1.json"), b"{}").unwrap();
        std::fs::write(d.join("shaders").join("cs_1.bin"), b"code").unwrap();
        std::fs::write(d.join("game-logs").join("t.log"), b"title").unwrap();
        d
    }

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("sotc-prune-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn older_runs_keep_their_logs_within_the_budget() {
        let runs = scratch("slim");
        let (old, mid, new) = (make_run(&runs, "1", 100), make_run(&runs, "2", 100), make_run(&runs, "3", 100));
        // (One whole, room for one slimmed run: the older of the two goes.)
        prune_runs(&runs, 1, 150);
        assert!(new.join("shot_a.png").exists() && new.join("shaders").exists(), "the newest stays whole");
        assert!(mid.join("sotc.log").exists() && mid.join("timeline-1.json").exists() && mid.join("game-logs").join("t.log").exists());
        assert!(!mid.join("shaders").exists() && !mid.join("shot_a.png").exists() && mid.join("SLIM").exists());
        assert!(!old.exists(), "past the budget it goes");
        let _ = std::fs::remove_dir_all(&runs);
    }

    #[test]
    fn keep_marker_and_no_budget() {
        let runs = scratch("keep");
        let (kept, gone, new) = (make_run(&runs, "1", 10), make_run(&runs, "2", 10), make_run(&runs, "3", 10));
        std::fs::write(kept.join("KEEP"), b"").unwrap();
        // (A player's folder: no budget, as before.)
        prune_runs(&runs, 1, 0);
        assert!(kept.join("shaders").exists(), "KEEP protects a run whole");
        assert!(!gone.exists() && new.exists());
        let _ = std::fs::remove_dir_all(&runs);
    }
}

#[cfg(test)]
mod marker_tests {
    use super::*;

    #[test]
    fn a_start_after_an_unclean_exit_is_noticed() {
        let dir = std::env::temp_dir().join(format!("sotc-marker-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let paths = config::Paths { layout: config::Layout::Portable, exe_dir: dir.clone(), user: dir.clone(), cache: dir.clone(), game_root: dir.clone() };
        // No marker: the last run closed properly.
        assert_eq!(unclean_previous(&paths), None);
        // This process's own (a start of it still running): none.
        std::fs::write(paths.running_marker(), format!("pid {}\nrun X\n", std::process::id())).unwrap();
        assert_eq!(unclean_previous(&paths), None);
        // A program that has ended: its log folder.
        let mut child = std::process::Command::new("cmd").args(["/c", "exit"]).spawn().unwrap();
        let pid = child.id();
        child.wait().unwrap();
        std::fs::write(paths.running_marker(), format!("pid {pid}\nrun C:/logs/run1\n")).unwrap();
        assert_eq!(unclean_previous(&paths).as_deref(), Some("C:/logs/run1"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
