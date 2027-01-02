//! sotc: runs the PS4 Shadow of the Colossus executable natively on Windows x86-64
//! with high-level emulation of the PS4 system libraries.
//!
//! A windowed (GUI subsystem) program: no console window. Development runs
//! redirect stdout/stderr (tools/run.ps1, drive.ps1); the command-line tools
//! (--decode-at9, --probe-media) attach to the starting console.

#![windows_subsystem = "windows"]

use sotc_config::exit;

#[macro_use]
mod log;
mod addrlog;
mod falloc;
mod achievements;
mod quality;
mod ask;
mod audio;
#[cfg(windows)]
mod sound_windows;
mod config;
mod controllers;
mod cores;
mod debug_mem;
mod devcon;
mod regions;
mod sampler;
mod tune;
mod ehframe;
mod envmon;
mod wholecard;
mod overlay;
mod clibcheck;
mod exception;
mod fastmap;
mod hle;
mod input;
mod jobdump;
mod jolts;
mod loader;
mod mem;
mod mouse;
mod music;
mod native;
mod focus;
mod fov;
mod blows;
mod bytime;
mod hwprobe;
mod letters;
mod handlepool;
mod patch;
mod pcmenu;
mod photo;
mod picture;
mod playing;
mod places;
mod points;
mod png;
mod prompts;
mod shares;
mod sse4a;
mod testrun;
mod thread;
mod title_patches;
mod tls;
mod upscale;
mod window;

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
    /// Not to be played: compiles what play needs for this graphics card and ends (`--prepare`, `native::prepare`).
    pub prepare: bool,
    /// Not even that: says whether it is all there (`--prepared`).
    pub looks: bool,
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
  --no-dialogs                   no message boxes: what there is to say is printed, and told by the exit code
  --check-game FOLDER [--whole]  looks at a copy of the game (--whole: reads every byte) and ends; 0: all right
  --probe-hardware               says what a first start would choose for this PC, and ends
  --this-pc                      says what this PC offers, for the launcher, and ends
  --prepare                      compiles the game's shaders for this PC's graphics card and ends; says how far it is
  --prepared                     says `ready` if all of them are there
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
    let (mut prepare, mut looks) = (false, false);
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
            "--this-pc" => {
                // (What the launcher's lists offer on this PC.)
                print!("{}", hwprobe::here().text());
                std::process::exit(0);
            }
            "--check-game" => {
                // (For whoever starts the port: one plain line, and the exit code that says the same. `--whole`: every byte read.)
                let dir = PathBuf::from(need(&mut args, "--check-game needs a folder"));
                let whole = args.next().is_some_and(|a| a == "--whole");
                let l = sotc_config::game::check(&dir, whole.then_some(&|_, _| true));
                println!("{}", sotc_config::game::problems(&l).first().map_or("The game's files are fine.", String::as_str));
                std::process::exit(sotc_config::game::code(&l) as i32);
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
            // (What it is anyway since 2026-12-24.)
            "--native" => {}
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
                    early_failure(&format!("--title-arg expects +name=value, not '{a}'"));
                }
                title_args.push(a);
            }
            "--safe-mode" => safe_mode = true,
            // Started by the port's launcher, which says what there is to say: by the exit code (`sotc_config::exit`).
            "--launcher" => (launcher, no_dialogs) = (true, true),
            // (Its Play Now, with programs still to be made: the loading screen waits for them, `native::hold`.)
            "--unprepared" => {}
            "--prepare" => (prepare, headless, no_dialogs) = (true, true, true),
            "--prepared" => (looks, headless, no_dialogs) = (true, true, true),
            "--no-dialogs" => no_dialogs = true,
            other => early_failure(&format!("unknown argument '{other}'")),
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
    // per culled draw writing a compacted index buffer): the same image,
    // ~1,300 fewer dispatches a frame in the Shrine.
    // `--title-arg +doIndexBufferCulling=1` restores it.
    let mut title_defaults = vec!["+doIndexBufferCulling=0".to_string(), "+doSunShadowIndexBufferCulling=0".to_string()];
    if !xpr {
        title_defaults.push("+r_EnableXPR=0".to_string());
    }
    title_defaults.extend(native::title_args());
    Config { paths, game, update, no_update, seconds, trace, lenient, debug, headless, control, safe_mode, launcher, prepare, looks, dialogs, title_defaults, title_args }
}

/// The folders mounted at /app0, highest priority first: the game's update, where it lies in a folder of its own, over the game. The game's from the command line, then settings.txt, then
/// the layout's default folder; the update's named there too, else found beside the game (`game::find`).
fn app_dirs(cfg: &Config, s: &config::Settings) -> Vec<PathBuf> {
    let base = cfg.game.clone().or_else(|| s.game_dir.clone()).unwrap_or_else(|| cfg.paths.default_base());
    let named = cfg.update.clone().or_else(|| s.update_dir.clone()).filter(|u| u.join("eboot.bin").is_file());
    let mut l = match named {
        Some(u) => vec![u, base],
        None => Some(sotc_config::game::find(&base)).filter(|l| !l.is_empty()).unwrap_or_else(|| vec![base]),
    };
    if cfg.no_update && l.len() > 1 {
        l.remove(0);
    }
    l
}

/// Only one game process at a time (both would write the same saves), and one that prepares.
fn single_instance(name: &str) -> bool {
    use windows_sys::Win32::Foundation::{ERROR_ALREADY_EXISTS, GetLastError};
    use windows_sys::Win32::System::Threading::CreateMutexW;
    // (`SOTC_BESIDE=NAME`, in builds of ours only: a run for tests beside another, each with saves of its own.)
    let beside = std::env::var("SOTC_BESIDE").ok().filter(|_| option_env!("SOTC_RELEASE_BUILD").is_none()).unwrap_or_default();
    let name: Vec<u16> = name.encode_utf16().chain(beside.encode_utf16()).chain([0]).collect();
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
    config::user_error(exit::said(exit::PROCESSOR).unwrap_or_default(), &format!("(it lacks {})", missing.join(", ")));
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

/// Leaves a run its logs and reports.
fn slim_run(run: &Path) {
    let marker = run.join("SLIM");
    if marker.exists() {
        return;
    }
    let Ok(rd) = std::fs::read_dir(run) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            let _ = std::fs::remove_dir_all(&p);
        } else if !matches!(p.extension().and_then(|x| x.to_str()), Some("log" | "txt" | "json" | "csv")) {
            let _ = std::fs::remove_file(&p);
        }
    }
    let _ = std::fs::write(marker, b"");
}

/// The bytes of a slimmed run.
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
    buf[..end].lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).for_each(command);
}

/// One command of the control channel (or of a list played by the game's own time, `playing`).
fn command(line: &str) {
    let mut parts = line.split_whitespace();
    let cmd = parts.next().unwrap_or("");
    let flip = picture::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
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
                // `pretend play <file>`: commands by the game's own time (`playing`).
                Some("play") => playing::play(&parts.by_ref().collect::<Vec<_>>().join(" ")),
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
                // `pretend 90+300`, `pretend uneven`: frames of several lengths in turns.
                Some(v) if bytime::pretend_turns(v) => {}
                v => bytime::pretend(v.and_then(|v| v.parse().ok()).unwrap_or(0)),
            }
            Ok(())
        }
        // `pad plug|press|move|unplug ...`: a controller that isn't there (`controllers`).
        "pad" => controllers::command(&parts.by_ref().collect::<Vec<_>>()),
        // `blows NAME SECONDS`: what blows, grip and arrows come to, frame by frame (`blows`).
        "blows" => blows::command(&parts.by_ref().collect::<Vec<_>>()),
        // `clocks`: the game's clocks and who changes how fast they go (`bytime`).
        "clocks" => bytime::clocks(parts.next()),
        // `wet SECONDS`: how wet Wander and Agro are, twice a second of the game's time.
        "wet" => {
            bytime::wet(parts.next().and_then(|v| v.parse().ok()).unwrap_or(30.0));
            Ok(())
        }
        // `points [aim N]`: a colossus's points; the next arrow goes to one of them (`points`).
        "points" => points::command(&parts.by_ref().collect::<Vec<_>>()),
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
            // memfile <addr> <hex bytes>: guest memory (bytes not mapped
            // read as zero) to <run>/memfile_<addr>.bin.
            let addr = debug_mem::parse_addr(parts.next().unwrap_or(""));
            let len = parts.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
            match (addr, len) {
                (Ok(a), Some(n)) if n > 0 && n <= 1 << 30 => {
                    let mut b = vec![0u8; n as usize];
                    mem::copy_out(&mut b, a);
                    match run_dir() {
                        Some(d) => std::fs::write(d.join(format!("memfile_{a:x}.bin")), &b).map_err(|e| format!("memfile: {e}")),
                        None => Err("memfile: no run directory".to_string()),
                    }
                }
                (Err(e), _) => Err(e),
                _ => Err("memfile <addr> <hex bytes>".to_string()),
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
            // mouse <dx> <dy> [ms]: raw counts as if the captured mouse moved; mouse tell [steps]: what the game's cameras do with them.
            let first = parts.next().unwrap_or("");
            let mut n = || parts.next().and_then(|v| v.parse::<i64>().ok());
            match (first.parse::<i64>().ok(), n(), n()) {
                // (mouse turns <n> <dx>: so many counts in every n-th frame of the game's, as from a mouse that tells its way less often than there are frames; 0: no more.)
                (None, Some(n), dx) if first == "turns" => {
                    bytime::mouse_turns(n.max(0) as u32, dx.unwrap_or(0) as i32);
                    Ok(())
                }
                // (mouse hand <seconds> [seed]: as a hand moves it, for so long.)
                (None, Some(s), seed) if first == "hand" => {
                    window::by_hand(s as f64, seed.unwrap_or(1) as u64, 1000.0);
                    Ok(())
                }
                (None, steps, _) if first == "tell" => {
                    mouse::tell(steps.unwrap_or(200) as i32);
                    Ok(())
                }
                (Some(dx), Some(dy), ms) => {
                    window::inject_mouse(dx, dy, ms.unwrap_or(0).max(0) as u64);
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
                    window::inject_input(Some(vk), None, ms);
                    Ok(())
                }
                Some(sotc_config::bindings::Input::Mouse(b)) => {
                    window::inject_input(None, Some(b), ms);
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
            // `pointer <x> <y> [click|rclick|down|up]` / `pointer -`: the menu
            // pointer at that point of the 1920 x 1080 UI canvas, its left button
            // held from `down` to `up`; `pointer wheel <n>`; `pointer ?`: which entries
            // are marked; `pointer tree`: what the rows are made of.
            let a = parts.next().unwrap_or("-");
            if a == "-" {
                window::test_pointer(None, false, false);
                Ok(())
            } else if a == "?" {
                info!("menu marks: {}", pcmenu::pointer::marks());
                Ok(())
            } else if a == "wheel" {
                window::test_wheel(parts.next().and_then(|n| n.parse().ok()).unwrap_or(1));
                Ok(())
            } else if a == "tree" {
                info!("menu parts: {}", pcmenu::pointer::tree());
                Ok(())
            } else {
                match (a.parse::<f32>(), parts.next().unwrap_or("").parse::<f32>()) {
                    (Ok(x), Ok(y)) => {
                        let c = parts.next().unwrap_or("");
                        window::test_pointer(Some((x, y)), c == "click" || c == "down", c == "rclick");
                        if matches!(c, "down" | "up") {
                            window::test_hold(c == "down");
                        }
                        info!("{}", pcmenu::pointer::describe(x, y));
                        Ok(())
                    }
                    _ => Err("pointer <x> <y> [click|rclick|down|up], pointer wheel <n>, pointer ?, pointer tree or -".to_string()),
                }
            }
        }
        "sharpen" => {
            // `sharpen <0-100>`: the sharpening (as the PC menu's row).
            match parts.next().and_then(|v| v.parse::<u32>().ok()) {
                Some(p) => {
                    picture::set_sharpening(p);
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
        "set" => match (parts.next(), parts.next()) {
            (Some(k), Some(v)) => pcmenu::set(k, v),
            _ => Err("set <setting> <value>, as in settings.txt".to_string()),
        },
        "upscaler" => {
            // `upscaler <off|fsr|dlss|xess>`: which one (as the PC menu's row, but for
            // the scene's size; `tune ups_jitter`, `ups_mv` for its conventions).
            // `upscaler mask <percent>`: how much it is told of rain, smoke and the like.
            // `upscaler told`: how many of FSR's views were kept until the card was through.
            let v = parts.next().unwrap_or("");
            let a = sotc_config::settings::Upscaling::ALL.iter().find(|a| a.key() == v || a.key() == "off" && v == "game").copied();
            let mask = (v == "mask").then(|| parts.next().and_then(|p| p.parse::<f32>().ok())).flatten();
            match (a, mask) {
                _ if v == "told" => {
                    info!("upscaler: {} of FSR's views kept until the card was through with them", upscale::fsr::KEPT.load(std::sync::atomic::Ordering::Relaxed));
                    Ok(())
                }
                (Some(a), _) => {
                    upscale::set_method(upscale::Method::from_setting(a));
                    Ok(())
                }
                (_, Some(p)) => {
                    upscale::MASKS.store((p / 100.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
                    info!("upscaler: told {p} % of what lies over the scene");
                    Ok(())
                }
                _ => Err("upscaler <off|fsr|dlss|xess|told>, upscaler mask <percent>".to_string()),
            }
        }
        "fov" => {
            // `fov <degrees>`: the field of view (as the PC menu's row); `fov ?`: the game's own now.
            match (parts.next(), fov::seen()) {
                (Some("?"), (own, now)) => {
                    info!("field of view: {own:.1} degrees from side to side by the game, {now:.1} by the setting");
                    Ok(())
                }
                (v, _) => match v.and_then(|v| v.parse::<u32>().ok()) {
                    Some(d) => {
                        fov::set(d);
                        info!("field of view: {d} degrees");
                        Ok(())
                    }
                    None => Err("fov <degrees>|?".to_string()),
                },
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
                    window::resized("V-Sync");
                    Ok(())
                }
                None => Err("vsync on|off|fast".to_string()),
            }
        }
        "latency" => {
            // `latency own|reflex|antilag|off|auto`: low latency's mode (as the PC menu's row), and more (`native::latency::command`).
            info!("{}", native::latency::command(&parts.by_ref().collect::<Vec<_>>()));
            Ok(())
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
        // `fault library|hook|thread`: a crash as a graphics driver's would be, to see that it is told.
        "fault" => exception::fault(parts.next().unwrap_or("")),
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
        // `stall SECONDS`, `stall disk 10 100`: a disk that is late, or slow (what streams make of it).
        "stall" => {
            use crate::hle::kernel::fs;
            match parts.next() {
                Some("disk") => *fs::DISK.lock() = parts.next().and_then(|v| v.parse().ok()).zip(parts.next().and_then(|v| v.parse().ok())),
                s => fs::stall(s.and_then(|v| v.parse().ok()).unwrap_or(3.0)),
            }
            Ok(())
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
        // (A line in the log for the scripts, which every command gets anyway.)
        "mark" => Ok(()),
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
                Some(m) => window::request_mode(m),
                None => Err("display: windowed, borderless, fullscreen or toggle".into()),
            }
        }
        // The title's particle systems once (`particles.rs`).
        "handles" => {
            handlepool::report();
            Ok(())
        }
        "sample" => {
            // sample <ms>: where every thread of the game is (`thread::sample_threads`).
            thread::sample_threads(parts.next().and_then(|v| v.parse().ok()).unwrap_or(3000));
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
        // memmap: the process's memory by kind in the log (`mem::report`).
        "memmap" => {
            mem::report();
            Ok(())
        }
        // calls: what of the console's system the game has used so far (`hle::calls`).
        "calls" => {
            info!("the console's functions the game has called:\n{}", hle::calls());
            Ok(())
        }
        "memdump" => {
            // memdump <hex addr> [bytes]: guest memory as dwords (with
            // their float values) in the log, up to 4 KiB.
            let addr = parts.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0);
            let len = parts.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(64).clamp(4, 4096) & !3;
            // (Reserved: the title's streamed textures leave their finest
            // levels so -- a read here would be fatal.)
            let mapped = mem::map_read().find(addr).is_some_and(|v| !v.kind.empty() && addr + len <= v.end());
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
    window::restore_display();
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code);
    }
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

/// The graphics card stopped working for the game (`Gpu::when_lost`): the player is told, and the program ends. (Nothing that waits for the card goes on.)
pub fn card_lost() {
    // (Before anything else: what is being compiled right now had no part in it, and would be left out for good after a second time. 0.1.0 did that to players with an RX 9070.)
    native::not_compiling();
    native::lost_card();
    window::restore_display();
    config::user_error(sotc_config::exit::said(exit::CARD_LOST).unwrap_or_default(), "");
    fatal_exit(exit::CARD_LOST, "the graphics card stopped working for the game");
}

/// The port's launcher beside this program takes over (a first start without the game's folder); false where there is none.
fn start_launcher(beside: &Path, with: &[&str]) -> bool {
    let p = launcher(beside);
    p.is_file() && std::process::Command::new(&p).args(with).spawn().is_ok()
}
fn launcher(beside: &Path) -> PathBuf {
    beside.join(format!("sotc-launcher{}", std::env::consts::EXE_SUFFIX))
}
/// Held by the game while it runs.
const GAME_MUTEX: &str = "Local\\sotc-runtime";

/// The game's folder chosen by the player (a first start finding none): the folder with the game in it or below it; remembered in settings.txt `game_dir`. None: cancelled.
fn choose_game_folder() -> Option<PathBuf> {
    for _ in 0..3 {
        let dir = pcmenu::saves::pick_folder(0, "Choose the folder that holds the game and its update.", None)?;
        match sotc_config::game::base(&sotc_config::game::find(&dir)).map(Path::to_path_buf) {
            Some(d) => {
                info!("game folder chosen: {}", d.display());
                config::persist("game_dir", &d.display().to_string());
                return Some(d);
            }
            None => config::user_error("The game isn't in this folder.", &dir.display().to_string()),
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

pub fn process_alive(pid: u32) -> bool {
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
    let log = if log.is_empty() { String::new() } else { format!(" ({log})") };
    eprintln!("the last run didn't end properly{log}");
    let t = |s: &str| sotc_config::words::t(s);
    let text = format!("{}\n\n{}", t("The game didn't close properly last time. Safe Mode may help."), t("Start once with default settings?"));
    let (t, c) = (wide(&text), wide(config::TITLE));
    unsafe { MessageBoxW(std::ptr::null_mut(), t.as_ptr(), c.as_ptr(), MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2 | MB_SETFOREGROUND) == IDYES }
}

/// The language Windows is set to, by the name of the game's text file.
fn systems_language() -> &'static str {
    let mut b = [0u16; 85];
    // SAFETY: a buffer as long as it is said to be.
    let n = unsafe { windows_sys::Win32::Globalization::GetUserDefaultLocaleName(b.as_mut_ptr(), b.len() as i32) }.max(1) as usize;
    // (de-DE, zh-Hant-TW: the last part is the country.)
    let name = String::from_utf16_lossy(&b[..n - 1]);
    let mut l = name.split('-');
    let first = l.next().unwrap_or_default().to_string();
    sotc_config::words::of_system(&first, l.next_back().unwrap_or_default())
}

/// A value after a command-line option, or `early_failure`.
fn need(args: &mut impl Iterator<Item = String>, what: &str) -> String {
    args.next().unwrap_or_else(|| early_failure(what))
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
        let _ = saved;
        let wide = |s: &str| s.encode_utf16().chain(std::iter::once(0)).collect::<Vec<u16>>();
        let (t, c) = (wide(&sotc_config::words::t(sotc_config::exit::said(code).unwrap_or_default())), wide(config::TITLE));
        unsafe { MessageBoxW(std::ptr::null_mut(), t.as_ptr(), c.as_ptr(), MB_OK | MB_ICONERROR | MB_SETFOREGROUND) };
    }
    std::process::exit(code as i32);
}

/// The game can't start: the player is told why (with dialogs on), the log
/// what lies behind it.
fn startup_failure(code: u32, behind: &str) -> ! {
    config::user_error(sotc_config::exit::said(code).unwrap_or_default(), behind);
    fatal_exit(code, "it can't start");
}

/// The process is shutting down (`shutdown`): waits that would hold it give up.
static SHUTTING_DOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn shutting_down() -> bool {
    SHUTTING_DOWN.load(std::sync::atomic::Ordering::Relaxed)
}

/// Something faulted while the program ends (a graphics driver on its way out: Intel's did on a player's PC, 2026-12-30): nobody's crash any more. What is the player's is written first.
pub fn ends_anyway() -> ! {
    hle::libs::savedata::wait_writes(Duration::from_secs(3));
    if let Some(p) = config::try_paths().filter(|_| !native::prepare::ON.load(std::sync::atomic::Ordering::Relaxed)) {
        let _ = std::fs::remove_file(p.running_marker());
    }
    crate::log::try_flush();
    loop {
        // SAFETY: this program.
        unsafe { windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), 0) };
        std::thread::sleep(Duration::from_secs(1));
    }
}

pub fn shutdown(code: i32) -> ! {
    SHUTTING_DOWN.store(true, std::sync::atomic::Ordering::Relaxed);
    // (A graphics driver that never comes back from a call doesn't keep the program: `native::still_there`.)
    let _ = std::thread::Builder::new().name("the end".into()).spawn(move || {
        std::thread::sleep(Duration::from_secs(25));
        warn!("the program ends without waiting any longer");
        crate::log::try_flush();
        // SAFETY: this program.
        unsafe { windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code as u32) };
    });
    // A save being written finishes first.
    hle::libs::savedata::wait_writes(Duration::from_secs(3));
    window::restore_display();
    if code == 0 {
        native::stop();
        if let Some(p) = config::try_paths().filter(|_| !native::prepare::ON.load(std::sync::atomic::Ordering::Relaxed)) {
            let _ = std::fs::remove_file(p.running_marker());
        }
    }
    if let (Some(d), Some(config::Layout::Dev)) = (run_dir(), config::try_paths().map(|p| p.layout)) {
        // (What of the console's system the game used: what no run ever asks for can go.)
        let _ = std::fs::write(d.join("calls.txt"), hle::calls());
    }
    info!("shutdown with status {code}\n{}", thread_summary());
    native::last();
    crate::log::flush();
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code as u32);
    }
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

/// Nothing has been shown for ten seconds: what every thread is in, for the log.
fn standstill() {
    // (Each part written out before the next: a part that blocks on a lock a stuck thread holds kept the earlier parts in the log's buffer too, run 20261222-160014.)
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
    // (Where the port's own threads stand, the frame builder's above all: innermost first, as offsets in the modules; `tools/profile.py` or llvm-symbolizer names them from the executable.)
    sampler::log_stacks("no flips", "");
    // (Diagnosing the starts that hung while loading: whether waking the game's sleeping job workers lets the game go on, which would mean a wake-up was lost, not a start condition never met.)
    if std::env::var("SOTC_WAKE_ON_STALL").is_ok_and(|v| v == "1") {
        let n = hle::kernel::sync::wake_waiters("BPE JobWorkerThread");
        warn!("no flips: {n} sleeping job workers woken (SOTC_WAKE_ON_STALL)");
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

/// Where that is, once it is the port's own.
static DRIVER_CACHE: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
/// Everything was prepared for the driver there is now, which wrote into its folder last: what an older one left there goes, a gigabyte for each.
pub fn sweep_driver_cache() {
    fn all(d: &std::path::Path, l: &mut Vec<(std::time::SystemTime, std::path::PathBuf)>) {
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            match e.metadata() {
                Ok(m) if m.is_dir() => all(&e.path(), l),
                Ok(m) => l.extend(m.modified().ok().map(|t| (t, e.path()))),
                _ => {}
            }
        }
    }
    let Some(dir) = DRIVER_CACHE.get() else { return };
    let mut l = Vec::new();
    all(dir, &mut l);
    // (It keeps two files of one name together.)
    let Some(now) = l.iter().max().map(|x| x.1.with_extension("")) else { return };
    let n: u64 = l.iter().filter(|x| x.1.with_extension("") != now).map(|x| std::fs::metadata(&x.1).map_or(0, |m| m.len() * std::fs::remove_file(&x.1).is_ok() as u64)).sum();
    if n > 0 {
        info!("the graphics driver's shader cache: {} MiB of an earlier driver deleted", n >> 20);
    }
}
/// NVIDIA's driver keeps what it compiled in a disk cache that every program shares (a gigabyte or a few), which other games fill;
/// the port's shaders then had to be compiled again at the next start, and the world waited (2026-12-22: with an empty driver cache
/// a start held its loading screen 21.6 s, although the port's own pipeline cache, 592 MiB, was read: the driver doesn't put into it
/// what its disk cache served). So the driver keeps the port's in a folder of its own, in the port's cache folder (removed with it),
/// unless one is given (`__GL_SHADER_DISK_CACHE_PATH`, which the driver reads when it is loaded; other makers' drivers ignore it).
/// What was done, for the log (made later).
fn driver_cache(paths: &config::Paths) -> String {
    const VAR: &str = "__GL_SHADER_DISK_CACHE_PATH";
    const MOST: &str = "__GL_SHADER_DISK_CACHE_SIZE";
    if std::env::var_os(VAR).is_some() {
        return format!("the graphics driver's shader cache: as given ({VAR})");
    }
    let dir = paths.cache.join("nvcache");
    match std::fs::create_dir_all(&dir) {
        // SAFETY: before the graphics driver is loaded and before the game's threads begin; nothing reads the environment meanwhile.
        Ok(()) => {
            unsafe { std::env::set_var(VAR, &dir) };
            // (By itself it keeps to a gigabyte and lets the oldest go: with all prepared there is as much, and the oldest is what play needs first.)
            if std::env::var_os(MOST).is_none() {
                unsafe { std::env::set_var(MOST, (4u64 << 30).to_string()) };
            }
            let _ = DRIVER_CACHE.set(dir.clone());
            format!("the graphics driver's shader cache: {}", dir.display())
        }
        Err(e) => format!("the graphics driver's shader cache stays the shared one: {} can't be made ({e})", dir.display()),
    }
}

fn main() {
    // (A panic of the port's own ends the program at once, `panic = "abort"`: its words were lost with a console nobody sees, and the log just stopped. Seen on 2026-12-27.)
    std::panic::set_hook(Box::new(|i| crate::log::last_words(format_args!("the port stopped itself, it {i}"))));
    falloc::ON.store(tune::get(tune::FAST_ALLOC) != 0, std::sync::atomic::Ordering::Relaxed);
    // The guest address range must be reserved before the process grows.
    if let Err(e) = mem::reserve_guest_range() {
        fails_early(exit::ADDRESSES, &format!("the game's addresses are taken: {e}"));
    }
    let slot = match tls::init_slot() {
        Ok(s) => s,
        Err(e) => fails_early(exit::ADDRESSES, &format!("no thread storage for the game: {e}")),
    };
    if std::env::args().any(|a| a == "--decode-at9" || matches!(a.as_str(), "--probe-media" | "--probe-hardware" | "--this-pc" | "--check-game" | "--help" | "-h" | "/?" | "--version")) {
        unsafe { windows_sys::Win32::System::Console::AttachConsole(windows_sys::Win32::System::Console::ATTACH_PARENT_PROCESS) };
    }
    dpi_aware();
    // (Until the game says which language it is played in: the system's.)
    sotc_config::words::speak(systems_language());
    sotc_config::bindings::SIGN.set(window::key_sign).ok();
    sotc_config::bindings::PLACE.set(window::key_there).ok();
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
    if cfg.prepare {
        // (Somebody plays, or prepares already: whoever asked looks again later. Any other end without `ready` would count as prepared.)
        if !single_instance(GAME_MUTEX) || !single_instance(native::prepare::HELD) {
            std::process::exit(exit::RUNNING as i32);
        }
        native::prepare::ON.store(true, std::sync::atomic::Ordering::Relaxed);
        gnm::programs::NOBODY_PLAYS.store(true, std::sync::atomic::Ordering::Relaxed);
    } else if cfg.looks {
        native::prepare::LOOKS.store(true, std::sync::atomic::Ordering::Relaxed);
    } else {
        native::prepare::over_for_the_game();
    }
    if !cfg.prepare && !cfg.looks && !single_instance(GAME_MUTEX) {
        config::user_error(sotc_config::exit::said(exit::RUNNING).unwrap_or_default(), "");
        std::process::exit(exit::RUNNING as i32);
    }
    let paths = config::paths();
    let runs = paths.logs();
    prune_runs(&runs, paths.logs_kept(), paths.logs_slim_budget());
    // (What prepares keeps one log, apart from the game's, and what only asks whether that was done one beside it.)
    // (Two that start in the same second don't write into one folder.)
    let new = || std::iter::repeat_with(|| runs.join(utc_stamp())).find(|d| !d.exists() || { std::thread::sleep(std::time::Duration::from_millis(150)); false }).unwrap_or_default();
    let run_dir = if cfg.prepare || cfg.looks { paths.preparing() } else { new() };
    if let Err(e) = std::fs::create_dir_all(&run_dir).and_then(|_| log::init(&run_dir.join(if cfg.looks { "asked.log" } else { "sotc.log" }))) {
        config::user_error(sotc_config::exit::said(exit::FOLDER).unwrap_or_default(), &format!("{}: {e}", run_dir.display()));
        std::process::exit(exit::FOLDER as i32);
    }
    RUN_DIR.set(run_dir.clone()).ok();
    log::set_thread_name("host");
    match taken {
        Some(t) if t.whole => info!("{}", t.about),
        Some(t) => warn!("{}", t.about),
        None => {}
    }
    if let Some(s) = config::first_start() {
        info!("first start: settings chosen for this PC: {s}");
    }
    // (Left behind if this run does not exit cleanly: the next start offers
    // safe mode, `unclean_previous`.)
    if !cfg.prepare && !cfg.looks {
        let _ = std::fs::write(paths.running_marker(), format!("pid {}\nrun {}\n", std::process::id(), run_dir.display()));
    }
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
    for (a, n) in mem::around() {
        warn!("memory: something else in this process holds {a:#x}+{n:#x} of the game's ranges, which goes around it (an overlay, a recorder, a guard)");
    }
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
            "settings: {:?} on {} (window {}x{}, fullscreen {:?} @ {} Hz), vsync {:?}, limit {:?}, low latency {}, in-between frames {}, upscaling {} at {}, scaling {:?} {:?}, HDR {}, gpu {}, volume {}{}{}",
            s.display_mode,
            s.monitor,
            s.window_width,
            s.window_height,
            s.resolution,
            s.refresh_rate,
            s.vsync,
            s.frame_limit,
            s.low_latency.key(),
            s.in_between_frames.key(),
            s.upscaling.key(),
            if s.upscaling == sotc_config::settings::Upscaling::Off { format!("{} %", s.render_scale) } else { s.upscaling_quality.key().into() },
            s.scaling,
            s.filter,
            if s.hdr { "auto" } else { "off" },
            s.gpu,
            s.volume,
            if s.mute_unfocused { ", silent in the background" } else { "" },
            if s.pause_unfocused { ", waits in the background" } else { "" }
        );
    }
    cpu_check();
    exception::install();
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
        use tune::{HRT_SPIN, MUTEX_SPINS, get};
        info!("CPU budget: {n} logical processors: guest mutexes spin {} pauses, timer spin {}", get(MUTEX_SPINS), get(HRT_SPIN));
    }
    // The renderer runs whether or not frames reach a window: headless runs (and a
    // window that could not be shown) render offscreen; screenshots still work.
    // The game files first: nothing else is worth starting without them.
    info!("game folders (highest priority first): {:?}", app_dirs);
    // (A first start without the game where the settings say: the player
    // chooses its folder, remembered in settings.txt `game_dir`.)
    if !app_dirs.iter().any(|d| d.join("eboot.bin").exists()) {
        if cfg.dialogs && start_launcher(&paths.exe_dir, &[]) {
            info!("no game files where the settings say: the launcher takes over");
            fatal_exit(exit::NO_GAME, "no game files");
        }
        if let Some(dir) = cfg.dialogs.then(choose_game_folder).flatten() {
            app_dirs = vec![dir];
        }
    }
    let Some(eboot_path) = app_dirs.iter().map(|d| d.join("eboot.bin")).find(|p| p.exists()) else {
        startup_failure(exit::NO_GAME, &format!("no eboot.bin in {app_dirs:?}"));
    };
    // The renderer runs whether or not frames reach a window: headless runs (and a
    // window that could not be shown) render offscreen; screenshots still work.
    let title = format!("Shadow of the Colossus - sotc {}{}", env!("CARGO_PKG_VERSION"), if cfg.safe_mode { " (safe mode)" } else { "" });
    // (Started past the launcher on a PC that isn't prepared: the launcher asks the player, as it does when they press Play there.)
    let past = cfg.dialogs && !cfg.launcher && launcher(&paths.exe_dir).is_file();
    native::prepare::ASKS.store(past, std::sync::atomic::Ordering::Relaxed);
    match native::start((!cfg.headless).then_some(title.as_str())) {
        Ok(()) => {}
        Err(e) if e == native::prepare::NOTHING => shutdown(0),
        Err(e) if e == native::prepare::UNPREPARED && cfg.looks => {
            native::prepare::say("not");
            shutdown(0)
        }
        Err(e) if e == native::prepare::UNPREPARED => {
            info!("{e}: the launcher asks the player what to do");
            if start_launcher(&paths.exe_dir, &["--play"]) {
                shutdown(0);
            }
            native::prepare::ASKS.store(false, std::sync::atomic::Ordering::Relaxed);
            startup_failure(exit::START, "the launcher can't be started");
        }
        Err(e) => startup_failure(exit::GRAPHICS, &format!("the renderer: {e}")),
    }
    if cfg.prepare {
        native::prepare::listen(|| shutdown(exit::RUNNING as i32));
        // (Nobody sees its pictures.)
        config::set_frame_limit(config::FrameLimit::Fps(20));
    }
    hide_own_console();
    {
        let s = crate::config::settings();
        picture::set_sharpening(s.sharpening);
        native::latency::set_mode(s.low_latency);
        focus::set_pause(s.pause_unfocused);
        audio::set_mute_unfocused(s.mute_unfocused);
    }
    // (`SOTC_UPSCALER=off|dlss|fsr|xess` for test runs, which keep the settings as they are.)
    let by = std::env::var("SOTC_UPSCALER").ok().and_then(|v| sotc_config::settings::Upscaling::ALL.iter().find(|a| a.key() == v).copied());
    upscale::set_method(upscale::Method::from_setting(by.unwrap_or(crate::config::settings().upscaling)));

    // Guest file system.
    let rt = paths.runtime();
    for d in ["temp0", "download0", "data", "savedata"] {
        hle::kernel::fs::ensure_dir(&rt.join(d));
    }
    let mut app_layers = app_dirs.clone();
    // The game in its own unlocked mode, `TargetFramesPerSeconds` 0 (EFramesPerSecond: 0 unlocked, 1 60 fps, 2 30, a base PS4's, 3 20): the port holds the frame rate itself
    // (`native::frame`). Its frame step (0x25ae80) hands the mode to the video output (0x95ef0), which sets the flip rate from it.
    let mut title_defaults = cfg.title_defaults.clone();
    match hle::libs::videoout::frame_cap() {
        hle::libs::videoout::FrameCap::Fps60 => title_defaults.push("+TargetFramesPerSeconds=1".to_string()),
        hle::libs::videoout::FrameCap::Off => title_defaults.push("+TargetFramesPerSeconds=0".to_string()),
        hle::libs::videoout::FrameCap::Game => {}
    }
    if pcmenu::enabled() {
        title_defaults.extend(pcmenu::title_args());
    }
    if let Some(l) = title_args_layer(&app_dirs, &rt.join("app0-args"), &title_defaults, &cfg.title_args) {
        // (`SOTC_REGION=SCEA|SCEE|SCEJ|SCEAsia|SCEChina`, a test: the game takes itself for another region's, as that one's `gameversion.txt` has it.)
        let version = l.join("gameversion.txt");
        let _ = std::fs::remove_file(&version);
        if let (Ok(region), Some(own)) = (std::env::var("SOTC_REGION"), app_dirs.iter().map(|d| d.join("gameversion.txt")).find(|p| p.is_file())) {
            let text = std::fs::read_to_string(own).unwrap_or_default().replace("+titleskuid=SCEE", &format!("+titleskuid={region}"));
            warn!("the game takes itself for {region}'s (SOTC_REGION, a test): {:?}", std::fs::write(version, text));
        }
        app_layers.insert(0, l);
    }
    hle::kernel::fs::mount("/app0", app_layers.clone(), false);
    pcmenu::init();
    prompts::update();
    hle::kernel::fs::mount("/hostapp", app_layers, false);
    hle::kernel::fs::mount("/temp0", vec![rt.join("temp0")], true);
    hle::kernel::fs::mount("/temp", vec![rt.join("temp0")], true);
    hle::kernel::fs::mount("/download0", vec![rt.join("download0")], true);
    hle::kernel::fs::mount("/data", vec![rt.join("data")], true);
    // The game opens its own log under /app0/logs (refused on the read-only package). All it writes there stands in ours too ("[the game]"), so only the last start's is kept, out of the
    // run's folder: there it was the one folder to be seen, and players sent it in place of `sotc.log`.
    {
        let logs = rt.join("game-logs");
        let _ = std::fs::remove_dir_all(&logs);
        hle::kernel::fs::ensure_dir(&logs);
        hle::kernel::fs::mount("/app0/logs", vec![logs], true);
    }
    // (What prepares has a folder of its own for the saves the game makes: the player's stay as they are.)
    let (saves, save_backups) = if cfg.prepare { (run_dir.join("saves"), run_dir.join("save-backups")) } else { paths.save_dirs(crate::config::settings().save_dir.as_deref()) };
    hle::libs::savedata::init(saves, save_backups);

    // Modules.
    let t0 = Instant::now();
    {
        // Which release it is, for the log; the add-ons the player owns, for the game.
        let of = sotc_config::game::title(&app_dirs[0]);
        info!("the game: {} {} in {} folder(s){}", if of.id.is_empty() { "?" } else { &of.id }, of.version, app_dirs.len(), if of.id == sotc_config::game::TITLE_ID { "" } else { ", a release the port was never tried with" });
        let l = sotc_config::game::add_ons(app_dirs.last().unwrap_or(&eboot_path));
        info!("the player's add-ons: {}", if l.is_empty() { "none".into() } else { l.iter().map(|n| sotc_config::game::add_on_name(n)).collect::<Vec<_>>().join(", ") });
        hle::libs::app::set_add_ons(l);
    }
    let eboot = loader::load(&eboot_path, true).unwrap_or_else(|e| {
        if loader::ANOTHER.load(std::sync::atomic::Ordering::Relaxed) {
            // (The release this port was made for in an older version; or another release's program, laid out otherwise.)
            let ours = app_dirs.first().is_some_and(|d| sotc_config::game::title(d).id == sotc_config::game::TITLE_ID);
            startup_failure(if ours { exit::GAME_VERSION } else { exit::OTHER_PROGRAM }, &format!("{e} (its fingerprint: {})", sotc_config::game::fingerprint(&eboot_path).unwrap_or_default()));
        }
        startup_failure(exit::GAME_UNUSABLE, &format!("{}: {e}", eboot_path.display()));
    });
    let mut libs: Vec<Arc<loader::LoadedModule>> = Vec::new();
    // (Sony's file library only to compare with: `hle::libs::files` reads the game's files.)
    // (Sony's C library and file library, only to compare with: the port has its own, `hle/libs/clib.rs` and `files.rs`.)
    let theirs = [("libc.prx", hle::libs::clib::sony()), ("libSceFios2.prx", hle::libs::files::how() != hle::libs::files::How::Ours)];
    for name in theirs.into_iter().filter(|t| t.1).map(|t| t.0) {
        let p = app_dirs.iter().map(|d| d.join("sce_module").join(name)).find(|p| p.exists());
        match p {
            Some(p) => match loader::load(&p, false) {
                Ok(m) => libs.push(m),
                Err(e) => startup_failure(exit::GAME_UNUSABLE, &format!("{}: {e}", p.display())),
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
        // The full list (library, name or NID, importer), for triage. (In the log: a player's folder holds nothing but that.)
        let mut lines: Vec<String> = hle::UNRESOLVED
            .read()
            .iter()
            .map(|u| format!("{} {} {}{}", u.lib, hle::describe_nid(&u.nid), u.importer, if u.is_data { " (data)" } else { "" }))
            .collect();
        lines.sort();
        lines.dedup();
        info!("unresolved: {}", lines.join(", "));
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
            if !hle::libs::clib::sony() {
                hle::libs::clib::begin();
            }
            for m in &libs {
                if let Some(init) = m.init {
                    info!("starting module {} at {}", m.name, loader::describe_addr(init));
                    let r = thread::run_entry(main_t, init, 0, 0);
                    info!("module {} start returned {:#x}", m.name, r);
                }
            }
            // (The port's C library against Sony's, on the same inputs: then the game isn't begun.)
            if std::env::var("SOTC_CLIB").is_ok_and(|v| v == "check") {
                clibcheck::run(&libs[0]);
                shutdown(0);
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
    // (And a picture that stands for a second and a half while one plays or is in a menu: where the threads that make it are at that moment, a few times in a session.)
    let (mut stands, mut told) = (0u32, false);
    loop {
        std::thread::sleep(Duration::from_millis(250));
        ticks += 1;
        if ticks % 40 == 1 {
            envmon::report();
        }
        let flip = picture::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        if flip == last_flip && ticks % 4 == 0 && last_flip_at.elapsed() > Duration::from_secs(2) {
            native::still_there();
        }
        // (A thread sent back out of a driver that crashed while it compiled may have left a lock of the driver's behind, `gpu::guard`: then nothing goes on any more, and the player is told.)
        if flip > 0 && flip == last_flip && last_flip_at.elapsed() > Duration::from_secs(120) && gnm::gpu::guard::RECOVERED.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            error!("no picture for two minutes after the driver crashed in a compile");
            card_lost();
        }
        if flip != last_flip {
            (last_flip, last_flip_at, hang_reported, told) = (flip, Instant::now(), false, false);
        } else if flip > 0 && !hang_reported && last_flip_at.elapsed() > Duration::from_secs(10) {
            hang_reported = true;
            warn!("no flip for 10 s (last flip {flip})");
            // (By a thread of its own: a driver that never comes back from a call would keep this one, `native::still_there`.)
            let _ = std::thread::Builder::new().name("report".into()).spawn(standstill);
        } else if flip > 200 && !told && stands < 6 && last_flip_at.elapsed() > Duration::from_millis(1500) && !native::loads() && !focus::paused() {
            (stands, told) = (stands + 1, true);
            let _ = std::thread::Builder::new().name("report".into()).spawn(|| sampler::log_stacks("the picture stands", "frame builder|Game Render|GAME_MainThread|Shadow Game Update|RenderFlip|crew"));
        }
        if ticks % 8 == 0 && exception::break_stats_enabled() {
            exception::dump_break_stats();
        }
        music::look();
        native::trail_goes();
        crate::log::try_flush();
        if let Some((path, offset)) = control.as_mut() {
            poll_control(path, offset);
        }
        if window::CLOSED.load(std::sync::atomic::Ordering::SeqCst) {
            info!("window closed by user");
            shutdown(0);
        }
        if cfg.prepare && native::prepare::tick() {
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

    /// A run with a log, a shot and a shader dump.
    fn make_run(runs: &Path, name: &str, log_bytes: usize) -> PathBuf {
        let d = runs.join(name);
        std::fs::create_dir_all(d.join("shaders")).unwrap();
        std::fs::write(d.join("sotc.log"), vec![b'x'; log_bytes]).unwrap();
        std::fs::write(d.join("shot_a.png"), b"png").unwrap();
        std::fs::write(d.join("timeline-1.json"), b"{}").unwrap();
        std::fs::write(d.join("shaders").join("cs_1.bin"), b"code").unwrap();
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
        assert!(mid.join("sotc.log").exists() && mid.join("timeline-1.json").exists());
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
