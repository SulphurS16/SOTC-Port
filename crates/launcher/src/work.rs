//! What takes its time, on threads of its own; what comes of it goes to the window's thread, which is woken for it.

use crate::update::{self, Offer};
use sotc_config::game::{self, Part};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

/// What a folder was picked for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum For {
    Game,
    Saves,
    Import,
}

#[derive(Debug)]
pub enum Told {
    Picked(For, Option<PathBuf>),
    /// The game's folder was looked at, or read whole.
    Checked { dir: PathBuf, parts: Vec<Part>, whole: bool, add_ons: Vec<&'static str> },
    /// How far reading it whole is.
    Reading(f32),
    /// What suits this PC: settings, and a line about it for the file.
    Measured(Option<(Vec<(String, String)>, String)>),
    /// What this PC offers, as the game says it.
    ThisPc(String),
    /// The game has ended, with this code.
    Ended(u32),
    Release(Result<Option<Offer>, String>),
    /// How far a download is.
    Far(f32),
    Fetched(Offer, Result<Vec<String>, String>),
    Installed(Result<(), String>),
    Dlss(Result<(), String>),
}

#[derive(Clone)]
pub struct Tell {
    to: Sender<Told>,
    wake: Arc<dyn Fn() + Send + Sync>,
}
impl Tell {
    pub fn tell(&self, t: Told) {
        let _ = self.to.send(t);
        (self.wake)();
    }
}

pub struct Work {
    pub tell: Tell,
    from: Receiver<Told>,
    stop: Arc<AtomicBool>,
    /// Nobody sits in front of it: the game is only started where it is told to stay out of the way (`SOTC_LAUNCHER_ARGS` with `--behind`).
    pub test: bool,
}

/// The game's program with these arguments: no console window, nothing said into ours.
fn game(program: &Path, args: &[&str]) -> Command {
    let mut c = Command::new(program);
    c.current_dir(program.parent().unwrap_or(Path::new("."))).args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    update::quiet(&mut c);
    c
}

impl Work {
    pub fn new(wake: Arc<dyn Fn() + Send + Sync>) -> Work {
        let (to, from) = channel();
        Work { tell: Tell { to, wake }, from, stop: Arc::default(), test: false }
    }
    pub fn next(&self) -> Option<Told> {
        self.from.try_recv().ok()
    }
    /// For tests: waits for it.
    pub fn wait(&self, ms: u64) -> Option<Told> {
        self.from.recv_timeout(Duration::from_millis(ms)).ok()
    }
    fn on(&self, f: impl FnOnce(&Tell) + Send + 'static) {
        let tell = self.tell.clone();
        std::thread::spawn(move || f(&tell));
    }

    /// Looks at the game's folder; `whole`: reads all of it.
    pub fn check(&self, dir: PathBuf, whole: bool) {
        self.stop.store(false, Relaxed);
        let stop = self.stop.clone();
        self.on(move |t| {
            // (Several threads read: each hundredth is told once, by whoever comes to it.)
            let last = std::sync::atomic::AtomicU64::new(u64::MAX);
            let told = |n: u64, of: u64| {
                let part = n * 100 / of.max(1);
                if last.fetch_update(Relaxed, Relaxed, |l| (l == u64::MAX || part > l).then_some(part)).is_ok() {
                    t.tell(Told::Reading(part as f32 / 100.0));
                }
                !stop.load(Relaxed)
            };
            let parts = game::check(&dir, whole.then_some(&told as game::Told));
            let whole = whole && !stop.load(Relaxed);
            let add_ons = game::add_ons(&dir);
            t.tell(Told::Checked { dir, parts, whole, add_ons });
        });
    }
    /// Reading the game whole ends.
    pub fn stop(&self) {
        self.stop.store(true, Relaxed);
    }
    /// Asks the game's program what suits this PC (it knows the graphics card; the launcher doesn't).
    pub fn measure(&self, program: &Path) {
        let mut c = game(program, &["--probe-hardware"]);
        c.stdout(Stdio::piped());
        self.on(move |t| {
            let text = c.output().ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
            let mut l = text.lines().map(str::trim).filter(|l| !l.is_empty());
            let about = l.next().unwrap_or_default().to_string();
            let set: Vec<(String, String)> = l.filter_map(|l| l.split_once(" = ")).map(|(k, v)| (k.into(), v.into())).collect();
            t.tell(Told::Measured((!set.is_empty()).then_some((set, about))));
        });
    }
    /// Asks it what this PC offers.
    pub fn this_pc(&self, program: &Path) {
        let mut c = game(program, &["--this-pc"]);
        c.stdout(Stdio::piped());
        self.on(move |t| {
            if let Some(o) = c.output().ok().filter(|o| o.status.success()) {
                t.tell(Told::ThisPc(String::from_utf8_lossy(&o.stdout).into_owned()));
            }
        });
    }
    /// Starts the game; `Ended` comes when it has ended.
    pub fn play(&self, program: &Path, safe: bool) -> Result<(), String> {
        // (For tests: to keep its window behind the others, silent, and for how long.)
        let more = std::env::var("SOTC_LAUNCHER_ARGS").unwrap_or_default();
        let more: Vec<&str> = more.split_whitespace().collect();
        if self.test && !more.contains(&"--behind") {
            self.tell.tell(Told::Ended(sotc_config::exit::FINE));
            return Ok(());
        }
        let mut child = game(program, &[&["--launcher"][..], if safe { &["--safe-mode"] } else { &[] }, &more[..]].concat()).spawn().map_err(|e| e.to_string())?;
        self.on(move |t| t.tell(Told::Ended(child.wait().ok().and_then(|s| s.code()).map_or(sotc_config::exit::CRASH, |c| c as u32))));
        Ok(())
    }
    /// The game runs already: `Ended` comes when it has.
    pub fn watch(&self, pid: u32) {
        self.on(move |t| t.tell(Told::Ended(crate::sys::wait_for(pid))));
    }

    pub fn release(&self) {
        self.on(|t| t.tell(Told::Release(update::check())));
    }
    pub fn fetch(&self, root: &Path, o: &Offer) {
        let (root, o) = (root.to_path_buf(), o.clone());
        self.on(move |t| {
            let r = update::fetch(&root, &o, |f| t.tell(Told::Far(f)));
            t.tell(Told::Fetched(o, r));
        });
    }
    pub fn install(&self, root: &Path, names: Vec<String>, o: &Offer) {
        let (root, o) = (root.to_path_buf(), o.clone());
        self.on(move |t| t.tell(Told::Installed(update::install(&root, &names, &o))));
    }
    /// Fetches NVIDIA's file.
    pub fn dlss(&self, dir: PathBuf) {
        self.on(move |t| {
            let r = crate::dlss::fetch(&dir, |f| t.tell(Told::Far(f)));
            t.tell(Told::Dlss(r));
        });
    }
}
