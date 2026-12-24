//! What takes its time, on threads of its own: the game's files read, the PC measured, the game played. The answers come back as `Told`.

use sotc_config::game::{self, Part};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, Sender, channel};

pub enum Told {
    /// The game's folder was looked at, or read whole.
    Checked { dir: PathBuf, parts: Vec<Part>, whole: bool },
    SoFar(f32),
    /// What suits this PC: settings and a line about it.
    Measured(Result<(Vec<(String, String)>, String), String>),
    /// The game's program ended, with this code.
    Ended(u32),
    /// The player chose a folder, or none.
    Folder(Option<PathBuf>),
}

pub struct Work {
    pub to: Sender<Told>,
    from: Receiver<Told>,
    stop: Arc<AtomicBool>,
    /// Wakes whoever waits for the answers.
    pub wake: Arc<dyn Fn() + Send + Sync>,
    /// Nobody sits in front of it: the game is only started where it is told to stay out of the way (`SOTC_LAUNCHER_ARGS` with `--behind`).
    pub test: bool,
}

/// The game's program, without a console window where the system would open one.
fn program(path: &Path) -> Command {
    let mut c = Command::new(path);
    if let Some(d) = path.parent() {
        c.current_dir(d);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    c
}

impl Work {
    pub fn new(wake: Arc<dyn Fn() + Send + Sync>) -> Work {
        let (to, from) = channel();
        Work { to, from, stop: Arc::default(), wake, test: false }
    }
    pub fn next(&self) -> Option<Told> {
        self.from.try_recv().ok()
    }
    /// Waits for an answer (a test without a window).
    pub fn wait(&self, ms: u64) -> Option<Told> {
        self.from.recv_timeout(std::time::Duration::from_millis(ms)).ok()
    }
    fn run(&self, f: impl FnOnce(&dyn Fn(Told)) + Send + 'static) {
        let (to, wake) = (self.to.clone(), self.wake.clone());
        std::thread::spawn(move || {
            f(&|t| {
                let _ = to.send(t);
                wake();
            })
        });
    }
    pub fn stop(&self) {
        self.stop.store(true, Relaxed);
    }
    /// Looks at the game's folder; `whole`: reads all of it.
    pub fn check(&self, dir: PathBuf, whole: bool) {
        self.stop.store(false, Relaxed);
        let stop = self.stop.clone();
        self.run(move |tell| {
            let last = std::cell::Cell::new(-1.0f32);
            let told = |n: u64, of: u64| {
                let part = n as f32 / of.max(1) as f32;
                if part - last.get() >= 0.002 {
                    last.set(part);
                    tell(Told::SoFar(part));
                }
                !stop.load(Relaxed)
            };
            let parts = game::check(&dir, whole.then_some(&told as game::Told));
            let whole = whole && !stop.load(Relaxed);
            tell(Told::Checked { dir, parts, whole });
        });
    }
    /// Asks the game's program what suits this PC (it knows the graphics card; the launcher doesn't).
    pub fn measure(&self, sotc: PathBuf) {
        self.run(move |tell| {
            let r = program(&sotc).arg("--probe-hardware").stdin(Stdio::null()).output();
            tell(Told::Measured(match r {
                Err(e) => Err(format!("The game's program ({}) can't be started: {e}.", sotc.display())),
                Ok(o) => {
                    let text = String::from_utf8_lossy(&o.stdout).into_owned();
                    let mut l = text.lines().map(str::trim).filter(|l| !l.is_empty());
                    let about = l.next().unwrap_or_default().to_string();
                    let set: Vec<(String, String)> = l.filter_map(|l| l.split_once(" = ")).map(|(k, v)| (k.into(), v.into())).collect();
                    if o.status.success() && !set.is_empty() { Ok((set, about)) } else { Err("The graphics card didn't answer. The game starts with settings as on a PS4.".into()) }
                }
            }));
        });
    }
    /// Plays; `Ended` when it is over.
    pub fn play(&self, sotc: PathBuf, safe: bool) {
        // (For tests: to keep its window behind the others, silent, and for how long.)
        let more: Vec<String> = std::env::var("SOTC_LAUNCHER_ARGS").unwrap_or_default().split_whitespace().map(str::to_string).collect();
        if self.test && !more.iter().any(|a| a == "--behind") {
            let _ = self.to.send(Told::Ended(sotc_config::exit::FINE));
            return (self.wake)();
        }
        self.run(move |tell| {
            let mut c = program(&sotc);
            c.arg("--launcher").stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
            if safe {
                c.arg("--safe-mode");
            }
            c.args(&more);
            tell(Told::Ended(match c.status() {
                Ok(s) => s.code().map_or(sotc_config::exit::CRASH, |c| c as u32),
                Err(_) => NOT_THERE,
            }));
        });
    }
}

/// The game's program isn't where it belongs.
pub const NOT_THERE: u32 = 0xFFFF;
