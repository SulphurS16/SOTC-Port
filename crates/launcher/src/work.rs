//! What takes its time, on threads of its own: the game's files read, the PC looked at, the game prepared and played, updates. What comes of it goes to the window's thread, which is woken
//! for it. (The preparing is another port's, `crates/launcher/src/work.rs` there.)

use crate::update::{self, Offer};
use sotc_config::game::{self, Part};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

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
    /// How far that is, 0 to 1.
    Reading(f32),
    /// What suits this PC: settings, and a line about it for the file.
    Measured(Option<(Vec<(String, String)>, String)>),
    /// What this PC offers, as the game says it.
    ThisPc(String),
    /// So much of what the graphics driver has to make is there (0 to 1), and: all of it, or as much as there will be. (Which time it was asked for: an earlier one says nothing any more.)
    Preparing(u32, f32),
    Prepared(u32),
    /// The game was started; it has ended, with this code; it couldn't even be started.
    Started,
    Ended(u32),
    NotStarted(String),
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

/// The game's program while it prepares. It goes on for as long as its standard input is open, so it also ends when the launcher goes down.
struct Preparer {
    turn: u32,
    program: Child,
    open: Option<ChildStdin>,
}
/// How long it may take to end by itself. (Killed at once, the graphics driver would be cut off while it compiles, and what it was at would count as what crashed it.)
const PATIENCE: Duration = Duration::from_secs(5);
#[derive(Default)]
struct Prepares {
    now: Mutex<Option<Preparer>>,
    /// Held by whoever ends one or begins another: never two at once.
    order: Mutex<()>,
    /// Which time it was asked for last, and which of them is still wanted (0: none).
    turns: AtomicU32,
    wanted: AtomicU32,
}
impl Prepares {
    /// Ends the one that is at it: what it has made by then is kept.
    fn end(&self) {
        let Some(mut p) = self.now.lock().unwrap().take() else { return };
        drop(p.open.take());
        let since = Instant::now();
        while since.elapsed() < PATIENCE {
            if !matches!(p.program.try_wait(), Ok(None)) {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = p.program.kill();
        let _ = p.program.wait();
    }
    /// None goes on after this.
    fn leave(&self) {
        self.wanted.store(0, Relaxed);
        let _order = self.order.lock().unwrap();
        self.end();
    }
    /// Begins one, once the one before has ended: what it says. Err: it can't, or nobody wants it any more.
    fn begin(&self, turn: u32, c: &mut Command) -> Result<ChildStdout, ()> {
        let _order = self.order.lock().unwrap();
        self.end();
        if self.wanted.load(Relaxed) != turn {
            return Err(());
        }
        let mut program = c.spawn().map_err(|_| ())?;
        let (open, out) = (program.stdin.take(), program.stdout.take());
        *self.now.lock().unwrap() = Some(Preparer { turn, program, open });
        out.ok_or(())
    }
    /// It ended by itself, with this code. None: it was ended.
    fn over(&self, turn: u32) -> Option<u32> {
        let mut p = self.now.lock().unwrap().take_if(|p| p.turn == turn)?;
        Some(p.program.wait().ok().and_then(|s| s.code()).unwrap_or(-1) as u32)
    }
}

pub struct Work {
    pub tell: Tell,
    from: Receiver<Told>,
    stop: Arc<AtomicBool>,
    prepares: Arc<Prepares>,
    /// Nobody sits in front of it: the game is only prepared and started where it is told to stay out of the way (`SOTC_LAUNCHER_ARGS` with `--behind`).
    pub test: bool,
}

/// What a test gives the game along: to keep its window behind the others, silent, and for how long.
fn more() -> Vec<String> {
    std::env::var("SOTC_LAUNCHER_ARGS").unwrap_or_default().split_whitespace().map(str::to_string).collect()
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
        Work { tell: Tell { to, wake }, from, stop: Arc::default(), prepares: Arc::default(), test: false }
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
            let parts = if whole { game::check(&dir, Some(&told)) } else { game::look(&dir, &told) };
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
    /// Has the game's program get everything ready for this graphics card (`sotc --prepare`), instead of what it may be at already; which time that is. With everything there it says so in a
    /// moment. Then it goes on with what play was never seen to need, and is left at that until the game begins or the launcher ends. (One that can't, or ends before it says so, counts as done:
    /// the game itself tells what is wrong.)
    pub fn prepare(&self, program: &Path) -> u32 {
        let l = self.prepares.clone();
        let turn = l.turns.fetch_add(1, Relaxed) + 1;
        l.wanted.store(turn, Relaxed);
        if self.idle() {
            self.tell.tell(Told::Prepared(turn));
            return turn;
        }
        let mut c = game(program, &["--prepare"]);
        c.stdin(Stdio::piped()).stdout(Stdio::piped());
        self.on(move |t| {
            use std::io::BufRead;
            for tries in 0.. {
                let mut told = false;
                let out = l.begin(turn, &mut c);
                if out.is_err() && l.wanted.load(Relaxed) != turn {
                    return;
                }
                let can = out.is_ok();
                for l in out.into_iter().flat_map(|o| std::io::BufReader::new(o).lines()).map_while(Result::ok) {
                    if l.trim() == "ready" {
                        told = true;
                        t.tell(Told::Prepared(turn));
                    } else if let Some((n, of)) = l.split_once(' ').and_then(|(n, of)| Some((n.parse::<f32>().ok()?, of.trim().parse::<f32>().ok()?))) {
                        t.tell(Told::Preparing(turn, n / of.max(1.0)));
                    }
                }
                match l.over(turn) {
                    // (Ended by `leave`, and nothing is told.)
                    None if can => return,
                    // (Another launcher has one at it, whose work is kept for all, or the game was started past this one: it looks again after that.)
                    Some(sotc_config::exit::RUNNING) if !told => std::thread::sleep(Duration::from_secs(if tries < 10 { 1 } else { 15 })),
                    _ if told => return,
                    _ => return t.tell(Told::Prepared(turn)),
                }
            }
        });
        turn
    }
    /// Ends that, if it goes on.
    pub fn leave(&self) {
        self.prepares.leave();
    }
    /// A test that doesn't want the game itself.
    fn idle(&self) -> bool {
        self.test && !more().iter().any(|a| a == "--behind")
    }
    /// Starts the game, once nothing prepares any more; `Ended` comes when it has ended. `unprepared`: the player wouldn't wait.
    pub fn play(&self, program: &Path, safe: bool, unprepared: bool) {
        let none = self.idle();
        let mut c = game(program, &[&["--launcher"][..], if safe { &["--safe-mode"] } else { &[] }, if unprepared { &["--unprepared"] } else { &[] }].concat());
        c.args(more());
        let prepares = self.prepares.clone();
        self.on(move |t| {
            prepares.leave();
            if none {
                t.tell(Told::Started);
                return t.tell(Told::Ended(sotc_config::exit::FINE));
            }
            t.tell(match c.spawn() {
                Ok(mut c) => {
                    crate::sys::let_in_front(c.id());
                    t.tell(Told::Started);
                    Told::Ended(c.wait().ok().and_then(|s| s.code()).map_or(sotc_config::exit::CRASH, |c| c as u32))
                }
                Err(e) => Told::NotStarted(e.to_string()),
            });
        });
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
        let (root, o, prepares) = (root.to_path_buf(), o.clone(), self.prepares.clone());
        self.on(move |t| {
            // (A program that runs can't be replaced.)
            prepares.leave();
            t.tell(Told::Installed(update::install(&root, &names, &o)));
        });
    }
    /// Fetches NVIDIA's file.
    pub fn dlss(&self, dir: PathBuf) {
        self.on(move |t| {
            let r = crate::dlss::fetch(&dir, |f| t.tell(Told::Far(f)));
            t.tell(Told::Dlss(r));
        });
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        self.leave();
    }
}
