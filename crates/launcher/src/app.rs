//! What the launcher knows and does, and its pages: tabs, the page's controls, a line that says what there is to say, and the buttons every page has. Pages, names, texts and what each of them does are
//! those of another port's launcher, which their other ports take over (2026-12-28; `crates/launcher/src/app.rs` there); what this port has besides, such as the trophy key and add-ons,
//! stands among them. Everything it changes is in the files the game reads itself; what the game changes while it runs is read again. All texts are short, without colons and semicolons, and go
//! through `words` into the player's language.

use crate::letters;
use crate::sys::{self, Where};
use crate::ui::{BAD, DIM, TEXT, Ui, id};
use crate::update::{self, Offer};
use crate::work::{For, Told, Work};
use crate::{dlss, remove};
use sotc_config::bindings::{self, Bindings, CONTROLS, Input as Key, PAD_INPUTS, PadInput, pad_control};
use sotc_config::game::{self, Part, State as Whole};
use sotc_config::kv::KvFile;
use sotc_config::paths::{Layout, Paths};
use sotc_config::saves::{self, Backup, Moved, Why};
use sotc_config::settings::{self, Settings};
use sotc_config::table::{self, Here, OWN};
use sotc_config::{carry, exit, languages, words};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

/// Where the launcher leads, and what stands above the buttons while the pointer is over one.
const LINKS: [(&str, &str, &str); 2] = [
    ("Join the Discord", "https://discord.gg/rSr5JhxxtZ", ""),
    // (The owner's one launcher for all of their ports. Its button is hidden until that one is out: `App::links`.)
    (RESHELVE, "https://github.com/SulphurS16/Reshelve-Launcher", "One launcher for all of SulphurS16's ports."),
];
const RESHELVE: &str = "Reshelve Launcher";
/// That it is out was seen once: with this file in the player's folder nobody is asked for it again. (All of the owner's ports call it so.)
pub const RESHELVE_OUT: &str = "reshelve.txt";

/// While this file is there the launcher doesn't look for new versions.
pub const NO_CHECK: &str = "no-update-check.txt";
const TABS: [&str; 9] = ["Game", "Display", "Graphics", "Effects", "Audio", "Interface", "Controls", "Key Bindings", "Saves"];
/// What a reset leaves: where the player's things are, and the language.
const KEPT: [&str; 4] = ["game_dir", "update_dir", "save_dir", "language"];

/// Where a page's controls begin, and how wide they can be.
const LEFT: f32 = 16.0;
const WIDE: f32 = 748.0;
/// The lists beside their names.
const LIST: (f32, f32) = (220.0, 340.0);
const FIRST: f32 = 62.0;
/// From row to row, and how far down a page's rows go: where there are more than fit so they stand closer.
const STEP: f32 = 40.0;
const DOWN_TO: f32 = 510.0;

/// As long as Play waits for the word whether the shaders are prepared. (It is there in a second or two. A driver that doesn't answer keeps nobody from playing.)
const A_MOMENT: Duration = Duration::from_secs(6);
/// As long as a quick look at the game's files may take before it is said that they are looked at.
const LONG: Duration = Duration::from_millis(800);
/// So many files that are missing or damaged are named on the page, and where all of them are named if there are more.
const NAMED: usize = 5;
const FILES_LIST: &str = "game-files.txt";

/// What the window has to do for the launcher.
#[derive(Debug, PartialEq)]
pub enum Act {
    Close,
    Hide,
    Show,
    Open(String),
    /// Its folder, with the file marked in it.
    File(PathBuf),
    Pick(For, Option<PathBuf>),
}

/// What is known of the graphics card: whether all is made that the game needs of it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Card {
    Unknown,
    /// The game's program looks at it now. (Nothing is made by that.)
    LookedAt,
    Bare,
    Prepared,
    /// It can't be prepared any further: what is missing is made while the game runs.
    AsFarAsItGoes,
    /// It can't run the game at all.
    Unable,
}

/// Why the launcher was opened.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Opened {
    ByThePlayer,
    /// The game was started past it and wants to be prepared first.
    ToPlay,
    /// The game ended with this code.
    Ended(u32),
}

/// A question over the page.
struct Ask {
    text: String,
    buttons: Vec<&'static str>,
    tick: Option<(&'static str, bool)>,
    then: Then,
}
#[derive(Clone, Copy, PartialEq)]
enum Then {
    Reset,
    Remove,
    PlayAnyway,
    Dlss,
    Import,
    Nothing,
    Close,
    Logs,
}
fn asks(text: impl Into<String>, buttons: &[&'static str], then: Then) -> Option<Ask> {
    Some(Ask { text: text.into(), buttons: buttons.to_vec(), tick: None, then })
}

enum Release {
    None,
    Offered(Offer),
    Fetching(String, f32),
    Installing,
}

pub struct App {
    pub paths: Paths,
    /// The launcher's own program, and the game's beside it.
    own: PathBuf,
    program: PathBuf,
    /// settings.txt and input.txt as they are, and when they were written.
    files: [KvFile; 2],
    stamps: [Option<SystemTime>; 2],
    /// One of them is there and can't be read now: nothing is written over it.
    unread: bool,
    /// The graphics card is being measured for the settings that suit it, and whether there were none before.
    measuring: bool,
    first: bool,
    /// The game's program wasn't there the last time it was looked for.
    gone: bool,
    here: Here,
    tab: usize,
    /// Another page is shown: nothing stays open of the last one.
    pub turned: bool,
    game: PathBuf,
    parts: Vec<Part>,
    /// The add-ons the player has beside the game, by the game's names for them.
    add_ons: Vec<&'static str>,
    /// Every byte of the game's was read and is right; how far reading it is.
    whole: bool,
    reading: Option<f32>,
    /// The same for the quick look, and since when: said only where that takes its time, as on a slow disk.
    looking: Option<(f32, Instant)>,
    /// Whether the shaders are prepared for the graphics card; how far that is while it goes on, and which time it was asked for.
    card: Card,
    preparing: Option<f32>,
    turn: u32,
    /// When Play was pressed before it was known whether they are.
    pressed: Option<Instant>,
    running: bool,
    safe: bool,
    custom_rate: bool,
    /// The player's PS4 trophy key is kept (it is never shown).
    trophy_key: bool,
    status: (String, bool),
    ask: Option<Ask>,
    backups: Vec<Backup>,
    /// Saves about to be imported, with the folder they are in, and which folder the last ones came from.
    found: (PathBuf, Vec<(PathBuf, String)>),
    imported: String,
    release: Release,
    /// The Reshelve Launcher is out.
    reshelve: bool,
    /// How far NVIDIA's file is.
    dlss: Option<f32>,
    /// DLSS didn't start the last time (`sotc_config::trials`).
    no_dlss: bool,
    /// The control whose new key (false) or button (true) is waited for.
    catching: Option<(usize, bool)>,
    /// A PlayStation controller is connected: its buttons' names are shown.
    pub playstation: bool,
    /// What stands above the buttons in the last picture.
    pub above: String,
    pub work: Work,
    pub acts: Vec<Act>,
}

/// The upscaler that may not start, by the settings' name for it, which the notes about it have too.
const DLSS: &str = "dlss";

fn stamp(f: &Path) -> Option<SystemTime> {
    std::fs::metadata(f).and_then(|m| m.modified()).ok()
}
fn percent(part: f32) -> u32 {
    (part * 100.0) as u32
}
/// The processor lacks what the game's program is built for: it can't even say so itself.
fn too_old() -> bool {
    exit::lacks().contains(&"AVX")
}

impl App {
    pub fn new(paths: Paths, own: PathBuf, opened: Opened, work: Work) -> App {
        // (An update by hand is unzip and play: what the version before left is taken over.)
        let (paths, taken) = carry::take_over(&paths);
        let program = update::program(own.parent().unwrap_or(&paths.exe_dir), update::GAME);
        let reshelve = paths.user.join(RESHELVE_OUT).is_file();
        let gone = !program.is_file();
        let mut a = App {
            paths, own, program, files: Default::default(), stamps: [None; 2], unread: false, measuring: false, first: false, gone, here: Here::default(), tab: 0, turned: false, game: PathBuf::new(), parts: Vec::new(),
            add_ons: Vec::new(), whole: false, reading: None, looking: None, card: Card::Unknown, preparing: None, turn: 0, pressed: None, running: false, safe: false, custom_rate: false, trophy_key: false,
            status: Default::default(), ask: None, backups: Vec::new(), found: Default::default(), imported: String::new(), release: Release::None, reshelve, dlss: None, no_dlss: false, catching: None, playstation: false,
            above: String::new(), work, acts: Vec::new(),
        };
        a.work.notes(a.paths.trials());
        a.read_again();
        a.this_pc();
        a.look();
        if !a.paths.settings_file().is_file() && !a.unread {
            // (A first start: what suits this PC is chosen before anything is played.)
            a.first = true;
            // (Without the game's program nobody can say; the page says that it is missing.)
            if !a.gone {
                a.measure();
            }
        }
        let marker = std::fs::read_to_string(a.paths.running_marker()).unwrap_or_default();
        let pid = marker.lines().find_map(|l| l.strip_prefix("pid ")).and_then(|p| p.trim().parse::<u32>().ok());
        if let Some(t) = taken {
            if t.whole { a.say(&t.said()) } else { a.fail(&t.said()) }
        }
        match pid {
            Some(p) if sys::alive(p) => {
                a.running = true;
                a.say("The game is running.");
                a.work.watch(p);
            }
            Some(_) => {
                // (Told once: the game itself asks about it as well when it is started without the launcher.)
                let _ = std::fs::remove_file(a.paths.running_marker());
                a.say("The game didn't close properly last time. Safe Mode may help.");
            }
            None => {}
        }
        match opened {
            Opened::Ended(code) => a.ended(code),
            // (The game was started past the launcher: that is as good as Play.)
            Opened::ToPlay => a.pressed = Some(Instant::now()),
            Opened::ByThePlayer => {}
        }
        if a.updates() && update::possible(&a.paths.exe_dir) {
            a.work.release();
            if !a.reshelve {
                a.work.reshelve();
            }
        }
        a
    }

    /// A text in the player's language.
    fn t(&self, text: &str) -> String {
        words::t(text)
    }
    fn say(&mut self, t: &str) {
        self.status = (t.to_string(), false);
    }
    fn fail(&mut self, t: &str) {
        self.status = (t.to_string(), true);
    }

    // ---- What is on the disk -----------------------------------------------------------------------------------------------------------------------------

    /// The screens as they are now.
    pub fn screens(&mut self, h: Here) {
        (self.here.monitors, self.here.sizes, self.here.rates, self.here.screen, self.here.hz, self.here.hdr) = (h.monitors, h.sizes, h.rates, h.screen, h.hz, h.hdr);
    }
    pub fn sound(&mut self, devices: Vec<String>) {
        self.here.sound = devices;
    }
    fn this_pc(&mut self) {
        let f = self.paths.this_pc();
        if let Ok(Some(t)) = sotc_config::files::read_text(&f) {
            self.offers(&t);
        }
        // (Asked for where it isn't known, or another version of the game would say more.)
        if self.program.is_file() && stamp(&f) < stamp(&self.program) && !self.running {
            self.work.this_pc(&self.program);
        }
    }
    fn offers(&mut self, text: &str) {
        let h = Here::read(text);
        let mine = std::mem::take(&mut self.here);
        // (The screens and the sound's devices come from the window's side; those the game found are all there is without one. The languages are the copy's.)
        self.here = Here { sound: if mine.sound.is_empty() { h.sound } else { mine.sound }, dlss: h.dlss, fsr: h.fsr, xess: h.xess, reflex: h.reflex, anti_lag: h.anti_lag, rtx: h.rtx, rays: h.rays, known: h.known, ..mine };
    }
    /// The settings, keys and saves as their files have them.
    pub fn read_again(&mut self) {
        self.unread = false;
        for (i, f) in [self.paths.settings_file(), self.paths.input_file()].into_iter().enumerate() {
            let now = stamp(&f);
            if now == self.stamps[i] && now.is_some() {
                continue;
            }
            // (What the file doesn't say is as the game has it.)
            let mut all = KvFile::parse("");
            if i == 0 { Settings::default().store(&mut all) } else { Bindings::default().store(&mut all) }
            match KvFile::load(&f).map(|mut k| {
                settings::renew(&mut k);
                k
            }) {
                Ok(k) => k.entries().for_each(|(_, k, v)| all.set(&k, sotc_config::kv::strip_comment(v))),
                Err(_) => {
                    self.unread = true;
                    self.fail("The settings can't be read.");
                    continue;
                }
            }
            (self.files[i], self.stamps[i]) = (all, now);
        }
        self.speak();
        self.no_dlss = self.paths.trials().lacked(DLSS);
        self.backups = saves::backups(&self.save_dirs().1);
        self.trophy_key = sotc_trophy::read_key(&self.paths.user).is_some();
        let set = self.get("game_dir");
        // (Nothing chosen: where the port itself would have it, if it is there.)
        let game = if set.is_empty() { Some(self.paths.default_base()).filter(|d| d.join("eboot.bin").is_file()).unwrap_or_default() } else { PathBuf::from(set) };
        if game != self.game {
            (self.game, self.whole) = (game, false);
        }
    }
    fn get(&self, key: &str) -> String {
        let input = table::def(key).is_some_and(|d| d.input);
        self.files[input as usize].get(key).unwrap_or_default().trim().to_string()
    }
    /// The launcher speaks the game's language: the one that was chosen, else the system's. (`SOTC_LAUNCHER_LANGUAGE`, for tests, has the last word.)
    fn speak(&mut self) {
        static TESTS: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let told = TESTS.get_or_init(|| std::env::var("SOTC_LAUNCHER_LANGUAGE").ok());
        words::speak(told.as_deref().or(languages::of(&self.get(table::LANGUAGE)).map(|l| l.code)).unwrap_or(sys::language()));
    }
    fn save_dirs(&self) -> (PathBuf, PathBuf) {
        let own = self.get("save_dir");
        self.paths.save_dirs((!own.is_empty()).then(|| PathBuf::from(own)).as_deref())
    }
    /// Looks at the game's folder.
    fn look(&mut self) {
        self.looking = Some((0.0, Instant::now()));
        self.work.check(self.game.clone(), false);
    }
    /// The game's program is there, in the folder that was chosen.
    fn there(&self) -> bool {
        !self.game.as_os_str().is_empty() && self.game.join("eboot.bin").is_file()
    }
    fn ready(&self) -> bool {
        !self.parts.is_empty() && game::state(&self.parts) != Whole::Wrong
    }
    /// Has the game's program find what suits this PC. (It knows the graphics card; the launcher doesn't.)
    fn measure(&mut self) {
        self.measuring = true;
        self.work.measure(&self.program);
    }
    fn can_prepare(&self) -> bool {
        self.ready() && !self.measuring && !self.running && self.program.is_file() && !matches!(self.release, Release::Installing)
    }
    /// The game's files are right, and nobody else needs the graphics card: are the shaders prepared? (Only the game's program can say so, going by the card, its driver and itself. It makes nothing for
    /// that.)
    fn look_at_card(&mut self) {
        if self.card == Card::Unknown && self.preparing.is_none() && self.can_prepare() {
            self.card = Card::LookedAt;
            self.work.is_prepared(&self.program);
        }
    }
    /// Its driver makes all the game needs. Only the player has that begun, by a button, never the launcher by itself (the owner, 2026-12-28).
    fn prepare(&mut self) {
        if self.preparing.is_none() && self.can_prepare() {
            self.preparing = Some(0.0);
            self.say("");
            self.turn = self.work.prepare(&self.program);
        }
    }
    /// Nothing is prepared any more, nor waited for: the player stopped it, or its programs are about to be replaced or removed.
    fn no_more(&mut self) {
        (self.preparing, self.pressed, self.turn) = (None, None, 0);
        if self.card == Card::LookedAt {
            self.card = Card::Unknown;
        }
    }

    /// Writes some settings into their file; the rest of it stays as it is.
    fn write(&mut self, i: usize, set: &[(String, String)]) {
        if self.unread {
            return self.fail("The settings can't be read.");
        }
        let f = [self.paths.settings_file(), self.paths.input_file()][i].clone();
        let r = KvFile::load(&f).and_then(|mut k| {
            if k.entries().next().is_none() {
                k = KvFile::parse([settings::TEMPLATE, bindings::defaults()][i]);
            }
            if i == 0 {
                settings::renew(&mut k);
            }
            set.iter().for_each(|(a, b)| k.set(a, b));
            k.save(&f)
        });
        match r {
            Ok(()) => {
                set.iter().for_each(|(a, b)| self.files[i].set(a, b));
                self.stamps[i] = stamp(&f);
            }
            Err(e) => self.fail(&format!("The settings can't be saved. {e}")),
        }
    }
    fn set(&mut self, key: &str, value: &str) {
        let input = table::def(key).is_some_and(|d| d.input);
        let l: Vec<(String, String)> = if table::def(key).is_some() { table::sets(key, value).into_iter().map(|(k, v)| (k.into(), v)).collect() } else { vec![(key.into(), value.into())] };
        // (What the game's reader wouldn't take isn't written.)
        let text: String = l.iter().map(|(k, v)| format!("{k} = {v}\n")).collect();
        let errs = if input { Bindings::parse(&text, None).1 } else { Settings::parse(&text).1 };
        if errs.is_empty() {
            self.write(input as usize, &l);
            if key == table::LANGUAGE {
                // (What stood at the bottom was said in the last one.)
                self.status = Default::default();
                self.speak();
            }
        }
    }
    fn bindings(&self) -> Bindings {
        Bindings::parse(&self.files[1].text(), None).0
    }
    fn bind(&mut self, b: &Bindings) {
        let mut k = KvFile::parse("");
        b.store(&mut k);
        let l: Vec<(String, String)> = k.entries().map(|(_, k, v)| (k, v.to_string())).collect();
        self.write(1, &l);
    }

    /// The launcher's own switch: the check for a new version.
    fn updates(&self) -> bool {
        !self.paths.user.join(NO_CHECK).is_file()
    }
    /// A copy as players have it, not a build in its project: only of that anything is replaced or removed.
    fn package(&self) -> bool {
        self.paths.layout != Layout::Dev && self.paths.exe_dir.join(update::LIST).is_file()
    }

    // ---- What comes from outside -------------------------------------------------------------------------------------------------------------------------

    pub fn told(&mut self, t: Told) {
        // (Both open the card as the game does.)
        if matches!(t, Told::There(_) | Told::Prepared(..)) {
            self.no_dlss = self.paths.trials().lacked(DLSS);
        }
        match t {
            Told::Picked(_, None) => {}
            Told::Picked(For::Game, Some(p)) => {
                let l = game::find(&p);
                // (A folder without the game is taken too: the page says what is wrong with it.)
                let g = game::base(&l).map_or(p, Path::to_path_buf);
                // (The update is looked for beside the game at every start; where it isn't found from there, it is remembered too.)
                let apart = (l.len() > 1 && game::find(&g) != l).then(|| l[0].display().to_string()).unwrap_or_default();
                self.game_at(g);
                if self.get("update_dir") != apart {
                    self.set("update_dir", &apart);
                }
            }
            Told::Picked(For::Saves, Some(p)) => self.saves_to(Some(p)),
            Told::Picked(For::Import, Some(p)) => {
                let (l, notes) = saves::find(&p);
                if l.is_empty() {
                    return self.fail(notes.first().map_or("There is no PS4 save in that folder.", String::as_str));
                }
                self.found = (p, l);
                self.ask = asks("Import these saves? The ones they replace are backed up first.", &["Import", "Cancel"], Then::Import);
            }
            Told::Checked { dir, parts, whole, add_ons, languages } if dir == self.game => {
                (self.add_ons, self.here.languages, self.looking) = (add_ons, languages, None);
                let read = self.reading.take().is_some();
                if !read || whole {
                    // (Else it was ended before it was through: what was known before still holds.)
                    (self.parts, self.whole) = (parts, whole && read);
                    self.list_files();
                }
                self.look_at_card();
            }
            // (Of a folder that isn't the chosen one any more.)
            Told::Checked { .. } => {}
            Told::Reading(f) => (self.reading, self.looking) = (self.reading.map(|_| f), self.looking.map(|l| (f, l.1))),
            Told::Measured(r) => {
                self.measured(r);
                self.look_at_card();
            }
            // (On a slow PC it may come after Play has given up waiting for it and asked. With everything there the question has its answer.)
            Told::There(Ok(true)) if self.card == Card::Bare && self.preparing.is_none() => {
                self.card = Card::Prepared;
                if self.ask.as_ref().is_some_and(|a| a.then == Then::PlayAnyway) {
                    self.ask = None;
                    self.start();
                }
            }
            // (Something else has come meanwhile.)
            Told::There(_) if self.card != Card::LookedAt => {}
            // (A card that can't do it is better known now than at Play.)
            Told::There(Err(exit::GRAPHICS)) => {
                (self.card, self.pressed) = (Card::Unable, None);
                self.fail(exit::said(exit::GRAPHICS).unwrap_or_default());
            }
            Told::There(r) => self.card_is(if r == Ok(true) { Card::Prepared } else { Card::Bare }),
            // (Whole it is only once that is said.)
            Told::Preparing(turn, f) if turn == self.turn => self.preparing = self.preparing.map(|_| f.min(0.99)),
            Told::Prepared(turn, code) if turn == self.turn && self.preparing.is_some() => match code {
                exit::FINE => self.is_prepared(Card::Prepared),
                exit::GRAPHICS => {
                    (self.card, self.preparing, self.pressed) = (Card::Unable, None, None);
                    self.fail(exit::said(code).unwrap_or_default());
                }
                // (No room on the disk for them, or the card was lost on the way: said as in the game. With some made the player can go on from there.)
                exit::FOLDER | exit::CARD_LOST => {
                    (self.card, self.preparing, self.pressed) = (Card::Bare, None, None);
                    self.fail(exit::said(code).unwrap_or_default());
                }
                // (However it went, nothing keeps the player from playing: what is missing is made then.)
                _ => self.is_prepared(Card::AsFarAsItGoes),
            },
            Told::Preparing(..) | Told::Prepared(..) => {}
            Told::ThisPc(t) => {
                self.offers(&t);
                let _ = sotc_config::kv::write_atomic(&self.paths.this_pc(), t.as_bytes());
            }
            // (The window goes once the game's is there.)
            Told::Started => self.acts.push(Act::Hide),
            Told::Ended(code) => self.ended(code),
            Told::NotStarted(e) => {
                self.running = false;
                self.acts.push(Act::Show);
                self.fail(&format!("The game can't be started. {e}"));
                self.look_at_card();
            }
            Told::Release(Ok(Some(o))) => {
                if !matches!(self.release, Release::Fetching(..) | Release::Installing) {
                    self.release = Release::Offered(o);
                }
            }
            Told::Release(_) => {}
            Told::Reshelve(false) => {}
            Told::Reshelve(true) => {
                self.reshelve = true;
                let _ = sotc_config::kv::write_atomic(&self.paths.user.join(RESHELVE_OUT), b"The Reshelve Launcher is out.\r\n");
            }
            Told::Far(f) => match &mut self.release {
                Release::Fetching(_, far) => *far = f,
                _ => self.dlss = self.dlss.map(|_| f),
            },
            Told::Fetched(o, Ok(names)) if !self.running => {
                self.release = Release::Installing;
                self.no_more();
                self.work.install(&self.paths.exe_dir, names, &o);
            }
            Told::Fetched(o, r) => {
                self.release = Release::Offered(o);
                self.fail(&r.err().unwrap_or_else(|| "Close the game first.".into()));
            }
            Told::Installed(Ok(())) => self.acts.push(Act::Close),
            Told::Installed(Err(e)) => {
                self.release = Release::None;
                self.fail(&e);
                self.acts.push(Act::Show);
                self.look_at_card();
            }
            Told::Dlss(r) => {
                self.dlss = None;
                match r {
                    // (Whoever fetched it had chosen it. Noted among what the card can do, for the launcher the next time.)
                    Ok(()) => {
                        self.here.dlss = true;
                        let known = Here { sound: Vec::new(), ..self.here.clone() };
                        let _ = sotc_config::kv::write_atomic(&self.paths.this_pc(), known.text().as_bytes());
                        self.choose("upscaling", "dlss");
                        self.say("DLSS is ready.");
                    }
                    Err(e) => self.fail(&e),
                }
            }
        }
    }

    /// What suits this PC: a first settings file, or, after a reset, the settings again.
    fn measured(&mut self, r: Option<(Vec<(String, String)>, String)>) {
        self.measuring = false;
        let f = self.paths.settings_file();
        let Some((set, about)) = r else {
            // (Taken away meanwhile: that is said on the page, and the card is no part of it.)
            if self.lacks_program().is_some() {
                (self.gone, self.status) = (true, Default::default());
                return;
            }
            // (What is wrong with the card or its driver, the game would say too.)
            return self.fail(exit::said(if too_old() { exit::PROCESSOR } else { exit::GRAPHICS }).unwrap_or_default());
        };
        let l = set;
        self.first = false;
        if !f.is_file() {
            let text = sotc_config::auto::first_file(l.iter().map(|(k, v)| (k.as_str(), v.as_str())), &about);
            if let Err(e) = sotc_config::kv::write_atomic(&f, text.as_bytes()) {
                return self.fail(&format!("The settings can't be saved. {e}"));
            }
            self.stamps[0] = None;
            self.read_again();
        } else {
            self.write(0, &l);
        }
        // (The card's name, which what is known of the PC begins with.)
        let card = about.split(" (").next().unwrap_or_default().trim();
        if self.status.0.is_empty() && !card.is_empty() {
            self.say(&format!("Settings chosen for your {card}."));
        }
    }
    /// The game's folder is this one from now on.
    fn game_at(&mut self, g: PathBuf) {
        self.work.stop();
        if self.preparing.is_some() {
            self.work.stop_preparing();
        }
        self.no_more();
        (self.game, self.whole, self.reading) = (g, false, None);
        self.parts.clear();
        self.set("game_dir", &self.game.display().to_string());
        self.look();
    }
    /// More names than there is room for on the page: all of them lie with the logs, until the files are right.
    fn list_files(&self) {
        let (l, list) = (game::told(&self.parts), self.paths.logs().join(FILES_LIST));
        if l.iter().any(|s| s.files.len() > NAMED) {
            let text: String = l.iter().map(|s| format!("{}\r\n{}\r\n", self.t(&s.text), s.files.iter().map(|f| format!("  {f}\r\n")).collect::<String>())).collect();
            let _ = std::fs::create_dir_all(self.paths.logs()).and_then(|()| sotc_config::kv::write_atomic(&list, text.as_bytes()));
        } else {
            let _ = std::fs::remove_file(list);
        }
    }

    fn ended(&mut self, code: u32) {
        (self.running, self.safe) = (false, false);
        self.acts.push(Act::Show);
        // (Whatever it was at when somebody ended it isn't what ended it.)
        if exit::outside(code) {
            self.paths.trials().stopped();
        }
        self.stamps = [None; 2];
        self.read_again();
        self.this_pc();
        self.status = Default::default();
        // (A driver may be new since, and what was missing made while the game ran.)
        self.card = Card::Unknown;
        let Some(said) = exit::said(code) else {
            update::played(&self.paths.exe_dir);
            return self.look_at_card();
        };
        // (Its mark that it ran: this end is told here, once.)
        let _ = std::fs::remove_file(self.paths.running_marker());
        self.look();
        if matches!(code, exit::NO_GAME | exit::GAME_UNUSABLE | exit::GAME_VERSION | exit::OTHER_PROGRAM) {
            (self.tab, self.turned) = (0, true);
            return self.fail(said);
        }
        let logs = !exit::outside(code) && !matches!(code, exit::ARGUMENTS | exit::RUNNING | exit::GRAPHICS | exit::FOLDER | exit::ADDRESSES | exit::PROCESSOR | exit::MEMORY);
        self.ask = if logs { asks(said, &["Open Logs", "Close"], Then::Logs) } else { asks(said, &["Close"], Then::Nothing) };
    }

    /// Play was pressed.
    pub fn play(&mut self) {
        if !self.can_play() {
            return;
        }
        match self.card {
            // (Where the card can't, the game says so once more.)
            Card::Prepared | Card::AsFarAsItGoes | Card::Unable => self.start(),
            Card::Bare => {
                self.pressed = None;
                self.ask = asks("The shaders aren't prepared yet. The game may stutter without them.", &["Prepare Shaders", "Play Anyway", "Cancel"], Then::PlayAnyway);
            }
            // (Right after the launcher opened. As soon as it is known the game starts, or the player is asked.)
            _ if self.pressed.get_or_insert_with(Instant::now).elapsed() <= A_MOMENT => self.look_at_card(),
            _ => self.card_is(Card::Bare),
        }
    }
    /// It is known now whether the shaders are prepared: whoever pressed Play before that has their answer.
    fn card_is(&mut self, c: Card) {
        self.card = c;
        if self.pressed.is_some() {
            self.play();
        }
    }
    /// All that play needs is there. That is only said, and answers the question whether to play without it: the game starts when the player presses Play, never by itself (the owner, 2026-12-28).
    fn is_prepared(&mut self, c: Card) {
        (self.card, self.preparing) = (c, None);
        if self.ask.as_ref().is_some_and(|a| a.then == Then::PlayAnyway) {
            self.ask = None;
        }
        // (The first page has a line of its own for it.)
        if c == Card::Prepared && self.tab != 0 {
            self.say("The shaders are ready.");
        }
    }
    fn start(&mut self) {
        let prepared = self.card == Card::Prepared;
        self.no_more();
        self.work.stop();
        // (The game's program is made for processors with all it needs, and can't say so itself on another.)
        if too_old() {
            return self.fail(exit::said(exit::PROCESSOR).unwrap_or_default());
        }
        self.work.play(&self.program, self.safe, !prepared);
        self.running = true;
        self.say("The game is running.");
    }
    fn can_play(&self) -> bool {
        !self.running && !self.measuring && self.ready() && self.program.is_file() && !matches!(self.release, Release::Installing)
    }
    pub fn closing(&self) -> bool {
        // (Not while files are being replaced.)
        !matches!(self.release, Release::Installing)
    }
    /// This launcher is the new one after an update.
    pub fn updated(&mut self) {
        let changes = update::came_up(&self.paths.exe_dir);
        let text = format!("{}\n\n{changes}", self.t(&format!("Version {} is installed.", sotc_config::VERSION)));
        self.ask = asks(text.trim(), &["OK"], Then::Nothing);
    }
    pub fn recovered(&mut self) {
        self.say("The update was interrupted. The old version is back.");
    }
    /// Something moves by itself: another picture is wanted soon.
    pub fn busy(&self) -> bool {
        self.pressed.is_some() || self.looking.is_some()
    }

    /// The saves get another place (None: the port's own).
    fn saves_to(&mut self, picked: Option<PathBuf>) {
        // (The folder that holds the saves' folder, whichever of the two was picked.)
        let picked = picked.map(|p| if p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("saves")) { p.parent().map(Path::to_path_buf).unwrap_or(p) } else { p }).filter(|p| *p != self.paths.user);
        let (from, to) = (self.save_dirs(), self.paths.save_dirs(picked.as_deref()));
        match saves::move_to((&from.0, &from.1), (&to.0, &to.1)) {
            Ok(m) => {
                self.set("save_dir", &picked.map(|p| p.display().to_string()).unwrap_or_default());
                self.backups = saves::backups(&self.save_dirs().1);
                self.say(match m {
                    Moved::Same => "",
                    Moved::Others => "The saves in that folder are used from now on.",
                    Moved::Copied => "The saves were copied there.",
                });
            }
            Err(_) => self.fail("The saves can't be copied there."),
        }
    }
    // ---- A new key or button -----------------------------------------------------------------------------------------------------------------------------

    /// The kind of input waited for now: keys and the mouse (false), or a controller's (true).
    pub fn catching(&self) -> Option<bool> {
        self.catching.map(|c| c.1)
    }
    /// The key the player gave (None: left as it was).
    pub fn caught(&mut self, input: Option<Key>) {
        let Some((i, _)) = self.catching.take() else { return };
        self.status = Default::default();
        if let Some(k) = input {
            let (mut b, c) = (self.bindings(), CONTROLS[i].control);
            b.unbind_elsewhere(k, c);
            b.set_slot(c, 0, Some(k));
            self.bind(&b);
        }
    }
    pub fn caught_button(&mut self, input: Option<PadInput>) {
        let Some((i, _)) = self.catching.take() else { return };
        self.status = Default::default();
        if let Some(k) = input {
            let mut b = self.bindings();
            b.set_pad(CONTROLS[i].control, Some(k));
            self.bind(&b);
        }
    }
    /// A controller's button as it is called on the one in use.
    fn button_name(&self, b: PadInput) -> &'static str {
        PAD_INPUTS.iter().find(|p| p.0 == b).map_or("", |p| if self.playstation { p.3 } else { p.2 })
    }
    /// A control's keys, or its controller's buttons, as the player reads them.
    fn bound(&self, b: &Bindings, i: usize, pad: bool) -> String {
        let c = CONTROLS[i].control;
        let l: Vec<String> = if pad { b.pad_inputs(c).iter().map(|i| self.t(self.button_name(*i))).collect() } else { b.inputs(c).iter().map(|i| self.t(&bindings::input_label(*i))).collect() };
        l.join(", ")
    }

    // ---- The pages ---------------------------------------------------------------------------------------------------------------------------------------

    /// Draws the window's picture and does what the player did in it. Whether another picture has to follow at once.
    pub fn draw(&mut self, mut ui: Ui) -> bool {
        // (Pressed before it was known whether the shaders are prepared.)
        if self.pressed.is_some() {
            if self.can_play() {
                self.play();
            } else if !self.parts.is_empty() && !self.measuring {
                self.pressed = None;
            }
        }
        ui.deaf = self.ask.is_some() || self.catching.is_some();
        let names: Vec<String> = TABS.iter().map(|n| self.t(n)).collect();
        if let Some(n) = ui.tabs((12.0, 10.0, 756.0, 30.0), &names, self.tab) {
            (self.tab, self.custom_rate, self.turned) = (n, false, true);
            if !self.running {
                self.status = Default::default();
            }
        }
        match TABS[self.tab] {
            "Game" => self.game_page(&mut ui),
            "Key Bindings" => self.bindings_page(&mut ui),
            "Saves" => self.saves_page(&mut ui),
            t => self.settings_page(&mut ui, t),
        }
        self.bottom(&mut ui);
        if self.ask.is_some() {
            ui.deaf = false;
            self.question(&mut ui);
        }
        ui.end()
    }

    /// What there is to say, or what the control under the pointer is for: in English, and how it is written.
    fn line(&self) -> (String, canvas::Colour) {
        if let Some((i, pad)) = self.catching {
            let now = Some(self.bound(&self.bindings(), i, pad)).filter(|n| !n.is_empty()).unwrap_or("-".into());
            let name = self.t(CONTROLS[i].label);
            return (if pad { format!("Press the new button for {name}. Esc keeps {now}.") } else { format!("Press the new key for {name}. Esc keeps {now}.") }, TEXT);
        }
        let looking = self.looking.filter(|l| l.1.elapsed() > LONG).map(|l| l.0);
        let goes = match (&self.release, self.dlss, self.reading.or(looking), self.preparing) {
            (Release::Fetching(v, f), ..) => format!("Downloading version {v}, {} %", percent(*f)),
            (Release::Installing, ..) => "Installing...".into(),
            (_, Some(f), ..) => format!("Downloading DLSS, {} %", percent(f)),
            (_, _, Some(f), _) => format!("Checking the game's files, {} %", percent(f)),
            // (The first page has a row for that.)
            (_, _, _, Some(f)) if !self.status.1 && self.tab != 0 => format!("Preparing shaders, {} %", percent(f)),
            _ => String::new(),
        };
        match &self.release {
            _ if !goes.is_empty() => (goes, TEXT),
            _ if self.measuring => ("Choosing settings for this PC...".into(), TEXT),
            Release::Offered(o) if self.status.0.is_empty() => (format!("Version {} is out.", o.version), TEXT),
            _ => (self.status.0.clone(), if self.status.1 { BAD } else { TEXT }),
        }
    }
    /// The links that have a button now.
    fn links(&self) -> Vec<(&'static str, &'static str, &'static str)> {
        LINKS.into_iter().filter(|l| l.0 != RESHELVE || self.reshelve).collect()
    }
    /// The buttons every page has, and that line above them.
    fn bottom(&mut self, ui: &mut Ui) {
        let busy = matches!(self.release, Release::Fetching(..) | Release::Installing);
        let mut l: Vec<(&str, String, f32, bool)> =
            vec![("play", self.t("Play"), 120.0, self.can_play()), ("reset", self.t("Reset Settings..."), 130.0, !self.running && !self.measuring), ("logs", self.t("Open Logs"), 100.0, true)];
        if self.package() {
            l.push(("remove", self.t("Uninstall..."), 110.0, !self.running && !busy));
        }
        match &self.release {
            Release::Offered(_) => l.push(("update", self.t("Update"), 88.0, !self.running)),
            Release::None if self.package() && update::earlier(&self.paths.exe_dir).is_some() => l.push(("back", self.t("Undo Update"), 100.0, !self.running)),
            _ => {}
        }
        // (At the row's right end. Two of them are as wide as leaves the others their places.)
        let links = self.links();
        let (first, each) = (l.len(), if links.len() > 1 { 124.0 } else { 150.0 });
        l.extend(links.iter().map(|(n, ..)| (*n, self.t(n), each, true)));
        let words: Vec<(f32, f32)> = l.iter().enumerate().map(|(i, (_, n, w, _))| (if i == 0 { ui.width_large(n) } else { ui.width(n) }, *w)).collect();
        let (wide, gap) = row(&words, WIDE);
        let (mut x, mut pressed) = (LEFT, None);
        for (i, ((k, n, _, works), w)) in l.iter().zip(&wide).enumerate() {
            if i == first {
                x = x.max(LEFT + WIDE - wide[first..].iter().sum::<f32>() - gap * (links.len() - 1) as f32);
            }
            let help = if i < first { String::new() } else { self.t(links[i - first].2) };
            if ui.button_for(id(k), (x, 548.0, *w, 36.0), n, i == 0, *works, &help) {
                pressed = Some(*k);
            }
            x += w + gap;
        }
        // (After the buttons: one of them may have something to say.)
        let (said, colour) = match ui.hint.clone().filter(|_| self.catching.is_none()) {
            Some(h) => (h, DIM),
            None => {
                let (t, c) = self.line();
                (self.t(&t), c)
            }
        };
        ui.label((LEFT, 518.0, WIDE, 20.0), &said, colour);
        self.above = said;
        if let Some(k) = pressed {
            self.pressed(k);
        }
    }

    fn pressed(&mut self, k: &str) {
        match k {
            "play" => self.play(),
            "prepare" if self.preparing.is_some() => {
                // (What is made by then is kept.)
                self.no_more();
                self.work.stop_preparing();
                self.say("");
            }
            "prepare" => self.prepare(),
            "reset" => self.ask = asks("Put all settings back to default?", &["Reset", "Cancel"], Then::Reset),
            "logs" => self.logs(),
            "dlss" if self.dlss.is_some() => {}
            "dlss" => self.ask = asks("DLSS needs a file from NVIDIA. Download it now? By doing so you accept NVIDIA's license.", &["Download", "License", "Cancel"], Then::Dlss),
            "remove" => {
                self.ask = asks("Remove the port from this PC? The game's files stay.", &["Uninstall", "Cancel"], Then::Remove);
                self.ask.as_mut().unwrap().tick = Some(("Delete saves too", false));
            }
            "update" => {
                if let Release::Offered(o) = std::mem::replace(&mut self.release, Release::None) {
                    self.release = Release::Fetching(o.version.clone(), 0.0);
                    self.say("");
                    self.work.fetch(&self.paths.exe_dir, &o);
                }
            }
            "back" => {
                // (A program that runs can't be replaced.)
                self.no_more();
                self.work.leave();
                match update::go_back(&self.paths.exe_dir) {
                    Ok(()) => self.acts.push(Act::Close),
                    Err(e) => {
                        self.fail(&e);
                        self.look_at_card();
                    }
                }
            }
            _ => {
                if let Some((_, to, _)) = LINKS.iter().find(|l| l.0 == k) {
                    self.acts.push(Act::Open(to.to_string()));
                }
            }
        }
    }
    /// The newest run's `sotc.log`, marked in its folder, for it is what a report needs; or the list of what is wrong with the game's files.
    fn logs(&mut self) {
        let all = self.paths.logs();
        let newest = || std::fs::read_dir(&all).into_iter().flatten().flatten().map(|e| e.path().join("sotc.log")).filter(|p| p.is_file()).max();
        match Some(all.join(FILES_LIST)).filter(|p| p.is_file()).or_else(newest) {
            Some(p) => self.acts.push(Act::File(p)),
            None => self.say("There are no logs yet."),
        }
    }
    fn open(&mut self, d: &Path) {
        let _ = std::fs::create_dir_all(d);
        self.acts.push(Act::Open(d.to_string_lossy().into_owned()));
    }

    fn question(&mut self, ui: &mut Ui) {
        let (w, h) = ui.size();
        let a = self.ask.as_ref().unwrap();
        let text = a.text.split("\n\n").map(|p| self.t(p)).collect::<Vec<_>>().join("\n\n");
        let wide = (ui.width(text.lines().max_by_key(|l| l.len()).unwrap_or("")) + 60.0).clamp(300.0, 480.0);
        // (Measured first, by writing it outside of the picture.)
        let high = ui.paragraph(0.0, -4000.0, wide - 40.0, &text, TEXT) + 4000.0 + if a.tick.is_some() { 30.0 } else { 0.0 } + 44.0 + 46.0;
        let (x, y) = (((w - wide) / 2.0).round(), ((h - high) / 2.0).max(8.0).round());
        ui.sheet((x, y, wide, high), 46.0);
        let at = ui.paragraph(x + 20.0, y + 22.0, wide - 40.0, &text, TEXT) + 8.0;
        // (Enter does what was asked for, but for what can't be undone.)
        let first = if a.then == Then::Remove { a.buttons.len() - 1 } else { 0 };
        let mut ids: Vec<_> = (0..a.buttons.len()).map(|i| id(&format!("ask {i}"))).collect();
        ids.swap(0, first);
        ids.push(id("ask tick"));
        ui.keys_on(&ids);
        let turned = a.tick.and_then(|(t, on)| ui.check(id("ask tick"), (x + 20.0, at, wide - 40.0, 20.0), &self.t(t), on, ""));
        // (At the right end, and drawn from the left: in that order Tab goes through them.)
        let mut chosen = None;
        let l: Vec<(String, f32)> = a.buttons.iter().map(|b| self.t(b)).map(|t| (t.clone(), (ui.width(&t) + 28.0).max(88.0))).collect();
        let mut bx = x + wide - 14.0 - l.iter().map(|b| b.1 + 6.0).sum::<f32>() + 6.0;
        for (i, (t, bw)) in l.iter().enumerate() {
            if ui.button(id(&format!("ask {i}")), (bx, y + high - 36.0, *bw, 26.0), t, false, true) {
                chosen = Some(i);
            }
            bx += bw + 6.0;
        }
        if ui.input.key == Some(crate::ui::Key::Back) {
            chosen = Some(a.buttons.len() - 1);
        }
        if let (Some(on), Some(a)) = (turned, self.ask.as_mut()) {
            a.tick.as_mut().unwrap().1 = on;
        }
        if let Some(i) = chosen {
            let a = self.ask.take().unwrap();
            self.answered(&a, i);
        }
    }
    fn answered(&mut self, a: &Ask, i: usize) {
        match (a.then, i) {
            (Then::Close, _) => self.acts.push(Act::Close),
            (Then::Logs, 0) => self.logs(),
            // (Or they go on being prepared.)
            (Then::PlayAnyway, 0) => self.prepare(),
            (Then::PlayAnyway, 1) => self.start(),
            (Then::Dlss, 0) => {
                self.dlss = Some(0.0);
                self.say("");
                // (Among the player's things: every later version finds it there.)
                self.work.dlss(dlss::place(&self.paths));
            }
            (Then::Dlss, 1) => {
                // (The question stays: the license is read first.)
                self.acts.push(Act::Open(dlss::LICENSE.into()));
                self.pressed("dlss");
            }
            (Then::Import, 0) => {
                let (s, b) = self.save_dirs();
                let (from, found) = std::mem::take(&mut self.found);
                match saves::bring(&found, "import", &s, &b, &saves::utc_stamp(SystemTime::now())) {
                    Ok(n) => {
                        self.imported = from.display().to_string();
                        // (One by where it was saved.)
                        let one = saves::describe(&saves::own(&s).join(&found[0].1)).map(|s| s.place).filter(|p| !p.is_empty()).unwrap_or_else(|| found[0].1.clone()).replace([':', ';'], "");
                        self.say(&if n == 1 { format!("{one} is imported.") } else { format!("{n} saves are imported.") });
                    }
                    Err(e) => self.fail(&format!("The save can't be imported. {e}")),
                }
                self.backups = saves::backups(&b);
            }
            (Then::Reset, 0) => self.reset(),
            (Then::Remove, 0) => {
                self.no_more();
                self.work.leave();
                let saves = a.tick.is_some_and(|t| t.1).then(|| self.save_dirs());
                let short: Vec<PathBuf> = [Where::Desktop, Where::Menu].into_iter().filter(|w| sys::has(*w)).filter_map(sys::place).collect();
                let left = remove::remove(&self.paths, &short, saves);
                let text = if left.is_empty() { "The port is removed.".to_string() } else { format!("The port is removed. Delete the rest by hand. {}", left.join(", ")) };
                self.ask = asks(text, &["OK"], Then::Close);
            }
            _ => {}
        }
    }
    /// All settings and keys as they come and as they suit this PC; the old files are kept beside them.
    fn reset(&mut self) {
        let kept: Vec<(String, String)> = KEPT.iter().map(|k| (k.to_string(), self.get(k))).collect();
        for f in [self.paths.settings_file(), self.paths.input_file()].iter().filter(|f| f.is_file()) {
            if let Err(e) = std::fs::rename(f, format!("{}.bak", f.display())) {
                return self.fail(&format!("The settings can't be saved. {e}"));
            }
        }
        self.write(0, &kept);
        self.stamps = [None; 2];
        self.read_again();
        self.say("All settings are back to default.");
        // (What suits this PC is chosen anew.)
        self.measure();
    }

    // ---- What the pages are made of -------------------------------------------------------------------------------------------------------------------------

    /// A setting: a tick, or its name and what it is set to. What does nothing as things are is grey, and says why.
    fn row(&mut self, ui: &mut Ui, y: f32, key: &'static str) {
        let Some(d) = table::def(key) else { return };
        let now = table::now(key, |k| Some(self.get(k)));
        // (DLSS didn't start: said here, and chosen once more it is tried again.)
        let again = key == "upscaling" && self.no_dlss && self.here.dlss;
        let help = if again { self.t("DLSS couldn't start. Choose it again to try it once more.") } else { self.t(table::help(d, &self.here)) + &if d.later { format!(" {}", self.t(table::RESTART)) } else { String::new() } };
        let name = self.t(d.label);
        let mut v = table::values(key, &self.here, &now);
        ui.off = table::idle(key, |k| Some(self.get(k)), &self.here).map(|why| self.t(why));
        // (One that can't be here has nothing to tick: it is shown, and says why.)
        if let Some([no, yes]) = d.switch.filter(|_| v.len() > 1 || ui.off.is_some()) {
            if let Some(on) = ui.check(id(key), (LEFT, y + 1.0, 540.0, 22.0), &name, now == yes, &help) {
                self.set(key, if on { yes } else { no });
            }
            ui.off = None;
            return;
        }
        ui.label((LEFT, y, LIST.0 - LEFT - 8.0, 23.0), &name, TEXT);
        // (The best first.)
        if key == "render_scale" {
            v.reverse();
        }
        if key == "frame_limit" {
            // (Here a number can be written.)
            v.push((OWN.to_string(), "Custom...".to_string()));
        }
        let names: Vec<String> = v.iter().map(|(_, n)| self.t(n)).collect();
        let at = if key == "frame_limit" && self.custom_rate { v.len() - 1 } else { table::index(&v, &now).unwrap_or(0) };
        ui.again = again;
        let chosen = ui.combo(id(key), (LIST.0, y, LIST.1, 26.0), &names, at, &help).filter(|i| *i != at || v[*i].0 == DLSS);
        (ui.off, ui.again) = (None, false);
        if let Some(i) = chosen {
            let to = v[i].0.clone();
            if to == OWN {
                self.custom_rate = true;
            } else {
                self.custom_rate &= key != "frame_limit";
                self.choose(key, &to);
            }
        }
        if key == "frame_limit" && self.custom_rate {
            let help = self.t("Enter a number from 20 to 1000.");
            let shown = if now.parse::<u32>().is_ok() { now } else { String::new() };
            if let Some(t) = ui.edit(id("own rate"), (LIST.0 + LIST.1 + 8.0, y, 60.0, 24.0), &shown, 4, &help) {
                self.custom_rate = false;
                if t.trim().parse::<u32>().is_ok_and(|n| (20..=1000).contains(&n)) {
                    self.set(key, t.trim());
                } else {
                    self.fail("Enter a number from 20 to 1000.");
                }
            }
        }
    }
    /// A value was chosen from its list.
    pub fn choose(&mut self, key: &str, to: &str) {
        match (key, to) {
            // (The player's own mix is no step to go to.)
            (table::PRESET, table::CUSTOM) => {}
            // (NVIDIA's file for it isn't here: it is offered right away, and DLSS is chosen once it is.)
            ("upscaling", DLSS) if self.here.lacks_dlss() => self.pressed("dlss"),
            // (It didn't start: tried as if nothing had been, right away by the look at the card, which nobody sees.)
            ("upscaling", DLSS) if self.no_dlss => {
                self.paths.trials().again(DLSS);
                self.no_dlss = false;
                self.set(key, to);
                if self.preparing.is_none() && self.card != Card::LookedAt {
                    self.card = Card::Unknown;
                    self.look_at_card();
                }
            }
            _ => self.set(key, to),
        }
    }
    /// A folder: its name, its place, and what can be done with it. Which button was pressed.
    fn folder(&mut self, ui: &mut Ui, y: f32, label: &str, shown: &str, buttons: &[(&'static str, bool)]) -> Option<&'static str> {
        let name = self.t(label);
        let from = LEFT + (ui.width(&name) + 12.0).max(100.0);
        ui.label((LEFT, y, from - LEFT, 24.0), &name, TEXT);
        let mut right = LEFT + WIDE;
        let mut pressed = None;
        for (b, works) in buttons.iter().rev() {
            let t = self.t(b);
            let w = (ui.width(&t) + 20.0).max(96.0);
            if ui.button(id(&format!("{label} {b}")), (right - w, y - 1.0, w, 26.0), &t, false, *works) {
                pressed = Some(*b);
            }
            right -= w + 8.0;
        }
        ui.shown((from, y, right - from, 24.0), shown);
        pressed
    }
    fn switch(&mut self, ui: &mut Ui, y: f32, label: &str, on: bool, help: &str) -> Option<bool> {
        ui.check(id(label), (LEFT, y, WIDE, 22.0), &self.t(label), on, &self.t(help))
    }
    /// Buttons in a row: name, and whether it does anything now. Which was pressed.
    fn buttons(&mut self, ui: &mut Ui, x: f32, y: f32, l: &[(&'static str, String, bool)]) -> Option<&'static str> {
        let (mut x, mut pressed) = (x, None);
        for (k, n, works) in l {
            let w = (ui.width(n) + 28.0).max(100.0);
            if ui.button(id(k), (x, y, w, 28.0), n, false, *works) {
                pressed = Some(*k);
            }
            x += w + 8.0;
        }
        pressed
    }

    fn settings_page(&mut self, ui: &mut Ui, name: &str) {
        let keys = table::page(name).map_or(&[][..], |p| p.keys);
        // (A long page's rows stand closer.)
        let step = STEP.min((DOWN_TO - FIRST) / keys.len().max(1) as f32).floor();
        for (i, k) in keys.iter().enumerate() {
            self.row(ui, FIRST + i as f32 * step, k);
        }
    }

    /// The player's own PS4 trophy key, which opens the names of the game's trophies: written or pasted in, checked, and never shown again. (As in Another launcher.)
    fn trophy_row(&mut self, ui: &mut Ui, y: f32) {
        ui.label((LEFT, y, LIST.0 - LEFT - 8.0, 24.0), &self.t("PS4 Trophy Key (optional)"), TEXT);
        if self.trophy_key {
            ui.shown((LIST.0, y, LIST.1, 24.0), &self.t("Saved"));
            let t = self.t("Clear");
            let w = (ui.width(&t) + 20.0).max(96.0);
            if ui.button(id("clear key"), (LIST.0 + LIST.1 + 8.0, y - 1.0, w, 26.0), &t, false, true) {
                match std::fs::remove_file(sotc_trophy::key_path(&self.paths.user)) {
                    Ok(()) => self.trophy_key = false,
                    Err(e) => self.fail(&format!("The trophy key can't be saved. {e}")),
                }
            }
            return;
        }
        let help = self.t("Shows the real names of the trophies. The key has 32 digits.");
        let Some(t) = ui.edit(id("trophy key"), (LIST.0, y, LIST.1, 24.0), "", 200, &help) else { return };
        let Some(key) = sotc_trophy::key_in(&t) else { return self.fail("This isn't a trophy key. It has 32 digits from 0 to F.") };
        let l = if self.there() { game::find(&self.game) } else { Vec::new() };
        let dirs: Vec<&Path> = l.iter().map(PathBuf::as_path).collect();
        match if dirs.is_empty() { Ok(()) } else { sotc_trophy::opens(&dirs, &key) } {
            Err(e) => self.fail(e),
            Ok(()) => match sotc_trophy::write_key(&self.paths.user, &key) {
                Ok(()) => {
                    self.trophy_key = true;
                    self.say("The trophy key is saved.");
                }
                Err(e) => self.fail(&format!("The trophy key can't be saved. {e}")),
            },
        }
    }

    /// What there is to say where the game's program isn't beside the launcher (a virus scanner may have taken it): there is nothing to play then, and Play stays grey.
    fn lacks_program(&self) -> Option<String> {
        (!self.program.is_file()).then(|| format!("{} is missing. Unzip the whole download again.", self.program.file_name().unwrap_or_default().to_string_lossy()))
    }
    /// It is back: what couldn't be asked of it is asked now.
    pub fn look_at_program(&mut self) {
        let gone = !self.program.is_file();
        if std::mem::replace(&mut self.gone, gone) && !gone && !self.measuring {
            self.this_pc();
            if self.first { self.measure() } else { self.look_at_card() }
        }
    }

    fn game_page(&mut self, ui: &mut Ui) {
        let (there, shown) = (self.there(), self.game.display().to_string());
        match self.folder(ui, 64.0, "Game Folder", &shown, if there { &[("Choose...", true), ("Open", true)] } else { &[("Choose...", true)] }) {
            Some("Open") => self.acts.push(Act::Open(shown)),
            Some(_) => self.acts.push(Act::Pick(For::Game, Some(self.game.clone()).filter(|g| g.is_dir()))),
            None => {}
        }
        // What is wrong with it, or that nothing is; and the slow look at every byte.
        let reading = self.reading.is_some();
        let check = self.t(if reading { "Stop" } else { "Check Files" });
        let wide = (ui.width(&check) + 20.0).max(96.0);
        let there = there && !self.parts.is_empty() && !self.running;
        if there && ui.button(id("check"), (LEFT + WIDE - wide, 97.0, wide, 26.0), &check, false, true) {
            if reading {
                self.work.stop();
            } else {
                (self.whole, self.reading) = (false, Some(0.0));
                self.work.check(self.game.clone(), true);
            }
        }
        let mut y = 102.0;
        let room = if there { WIDE - wide - 12.0 } else { WIDE };
        let l = game::told(&self.parts);
        if self.parts.is_empty() {
            y += 16.0;
        } else if l.is_empty() {
            let t = self.t(&if self.whole { "Every file is intact.".to_string() } else { format!("Game found, version {}", game::VERSION) });
            y = ui.paragraph(LEFT, y, room, &t, TEXT);
        }
        for s in l {
            y = ui.paragraph(LEFT, y, room, &self.t(&s.text), if s.wrong { BAD } else { DIM }) + 2.0;
            for f in s.files.iter().take(NAMED) {
                y = ui.paragraph(LEFT + 12.0, y, WIDE - 12.0, f, TEXT);
            }
            if s.files.len() > NAMED {
                y = ui.paragraph(LEFT + 12.0, y, WIDE - 12.0, &self.t("The logs list all of them."), TEXT);
            }
        }
        if self.there() && !self.add_ons.is_empty() {
            let names = self.add_ons.iter().map(|n| game::add_on_name(n)).collect::<Vec<_>>().join(", ");
            let t = self.t(&format!("DLC found. {names}"));
            y = ui.paragraph(LEFT, y + 2.0, room, &t, DIM);
        }
        if let Some(t) = self.lacks_program() {
            y = ui.paragraph(LEFT, y + 2.0, room, &self.t(&t), BAD);
        }
        // (The game in an older version's folder would go with it.)
        if self.there() && let Some(_) = carry::other_version(&self.game, &self.paths.exe_dir).filter(|_| self.package()) {
            let t = self.t("The game is in the folder of an older version.");
            y = ui.paragraph(LEFT, y, room, &t, TEXT) + 6.0;
            if self.buttons(ui, LEFT, y, &[("move", self.t("Move It Here"), !self.running)]).is_some() {
                // (Nothing may hold a file of it.)
                self.no_more();
                self.work.stop();
                self.work.leave();
                match carry::move_into(&self.game, &self.paths.exe_dir) {
                    Ok(p) => self.game_at(p),
                    Err(e) => {
                        self.fail(&format!("The game can't be moved. {e}"));
                        self.look_at_card();
                    }
                }
            }
            y += 34.0;
        }
        y = (y + 10.0).max(136.0);
        self.row(ui, y, table::LANGUAGE);
        y = self.about_shaders(ui, y + STEP) + 14.0;
        // (With more to say of the game's files there is less room for what follows.)
        let step = 30f32.min((DOWN_TO - 34.0 - y) / 4.0);
        if let Some(on) = self.switch(ui, y, "Safe Mode", self.safe, "Starts once in a window with default settings.") {
            self.safe = on;
        }
        y += step;
        if update::possible(&self.paths.exe_dir) {
            if let Some(on) = self.switch(ui, y, "Check for Updates", self.updates(), "Looks for a new version when the launcher starts.") {
                let f = self.paths.user.join(NO_CHECK);
                let _ = if on { std::fs::remove_file(f) } else { sotc_config::kv::write_atomic(&f, b"") };
            }
            y += step;
        }
        for w in [Where::Desktop, Where::Menu] {
            let Some(label) = w.name() else { continue };
            if let Some(on) = self.switch(ui, y, label, sys::has(w), "") {
                let own = self.own.clone();
                // (The system's own objects make them: on a thread of their own.)
                if let Ok(Err(e)) = std::thread::spawn(move || sys::set(w, on, &own)).join() {
                    self.fail(&format!("The shortcut can't be changed. {e}"));
                }
            }
            y += step;
        }
        self.trophy_row(ui, y + 6.0);
    }
    /// Whether the shaders are prepared, and the button that has it done, or stopped. How far down that goes.
    fn about_shaders(&mut self, ui: &mut Ui, y: f32) -> f32 {
        if !self.ready() {
            return y;
        }
        ui.label((LEFT, y, LIST.0 - LEFT - 8.0, 23.0), &self.t("Shaders"), TEXT);
        let (text, button) = match (self.preparing, self.card) {
            (Some(f), _) => (format!("Preparing shaders, {} %", percent(f)), Some("Stop")),
            (_, Card::Bare) => ("Not prepared yet, takes a few minutes".to_string(), Some("Prepare Shaders")),
            (_, Card::Prepared) => ("Ready".into(), None),
            (_, Card::AsFarAsItGoes) => ("Ready, except for some shaders".into(), None),
            _ => (String::new(), None),
        };
        let mut wide = 0.0;
        if let Some(b) = button {
            let b = self.t(b);
            wide = (ui.width(&b) + 20.0).max(96.0);
            if ui.button(id("prepare"), (LEFT + WIDE - wide, y - 1.0, wide, 26.0), &b, false, self.preparing.is_some() || self.can_prepare()) {
                self.pressed("prepare");
            }
        }
        ui.label((LIST.0, y, WIDE + LEFT - LIST.0 - wide - 12.0, 23.0), &self.t(&text), TEXT);
        y + 26.0
    }

    fn saves_page(&mut self, ui: &mut Ui) {
        let own = self.get("save_dir");
        let (folder, backups) = self.save_dirs();
        let works = !self.running;
        let buttons: &[(&str, bool)] = if own.is_empty() { &[("Choose...", works), ("Open", true)] } else { &[("Default", works), ("Choose...", works), ("Open", true)] };
        match self.folder(ui, 64.0, "Save Folder", &folder.display().to_string(), buttons) {
            Some("Open") => self.open(&folder),
            Some("Default") => self.saves_to(None),
            Some(_) => self.acts.push(Act::Pick(For::Saves, Some(folder.clone()))),
            None => {}
        }
        let imported = self.imported.clone();
        if self.folder(ui, 100.0, "Import PS4 Save", &imported, &[("Choose...", works)]).is_some() {
            self.acts.push(Act::Pick(For::Import, None));
        }
        self.row(ui, 138.0, "save_backups");
        let rows: Vec<Vec<String>> = self
            .backups
            .iter()
            .map(|b| {
                let newest = b.saves.iter().filter(|s| !s.is_profile()).max_by_key(|s| s.time);
                let why = match b.why { Why::Playing => "While Playing", Why::ByHand => "By Hand", Why::BeforeImport => "Before an Import", Why::BeforeRestore => "Before a Restore" };
                vec![self.t(&format!("Backup of {}", when(b.time))), newest.map_or(String::new(), |s| if s.place.is_empty() { s.name.clone() } else { s.place.replace([':', ';'], "") }), self.t(why)]
            })
            .collect();
        let heads: &[(&str, f32)] = if rows.is_empty() { &[("No Backup", 500.0)] } else { &[("Backups", 220.0), ("Location", 330.0), ("", 160.0)] };
        let heads: Vec<(String, f32)> = heads.iter().map(|(h, w)| (self.t(h), *w)).collect();
        let table = ui.table(id("backups"), (LEFT, 176.0, WIDE, 284.0), &heads, &rows, None);
        let some = works && !self.backups.is_empty();
        let mut back = table.opened.filter(|_| some).map(|(i, _)| i);
        let l = [("restore", self.t("Restore"), some), ("back up", self.t("Back Up Now"), works), ("backups folder", self.t("Open"), true)];
        match self.buttons(ui, LEFT, 470.0, &l) {
            Some("restore") => back = Some(table.chosen),
            Some("back up") => {
                match saves::back_up(&folder, &backups, &saves::utc_stamp(SystemTime::now())) {
                    Ok(_) => self.say("All saves are backed up."),
                    Err(e) => self.fail(&e.to_string()),
                }
                self.backups = saves::backups(&backups);
            }
            Some(_) => self.open(&backups),
            None => {}
        }
        if let Some(b) = back.and_then(|i| self.backups.get(i)) {
            let time = when(b.time);
            match saves::restore(b, &folder, &backups, &saves::utc_stamp(SystemTime::now())) {
                Ok(_) => self.say(&format!("Restored the backup of {time}.")),
                Err(e) => self.fail(&format!("The backup can't be restored. Nothing was changed. {e}")),
            }
            self.backups = saves::backups(&backups);
        }
    }

    /// Every control with its keys and its controller's buttons.
    fn bindings_page(&mut self, ui: &mut Ui) {
        let b = self.bindings();
        let rows: Vec<Vec<String>> = CONTROLS
            .iter()
            .enumerate()
            .map(|(i, c)| vec![self.t(c.label), self.bound(&b, i, false), self.bound(&b, i, true)])
            .collect();
        let heads = [(String::new(), 220.0), (self.t("Keyboard & Mouse"), 290.0), (self.t("Controller"), 200.0)];
        let table = ui.table(id("keys"), (LEFT, 58.0, WIDE, 402.0), &heads, &rows, None);
        let button = |i: usize| pad_control(CONTROLS[i].control);
        let c = table.chosen;
        let mut catch = table.opened.map(|(i, column)| (i, column == 2)).filter(|(i, pad)| !pad || button(*i));
        let l = [("change key", self.t("Change Key..."), true), ("change button", self.t("Change Button..."), button(c)), ("reset keys", self.t("Reset Bindings"), true)];
        match self.buttons(ui, LEFT, 470.0, &l) {
            Some("change key") => catch = Some((c, false)),
            Some("change button") => catch = Some((c, true)),
            Some(_) => {
                let (d, now) = (Bindings::default(), b);
                self.bind(&Bindings { map: d.map, pad: d.pad, ..now });
                self.say("All keys and buttons are back to default.");
            }
            None => {}
        }
        self.catching = catch.or(self.catching.take());
    }

    // ---- For tests ----------------------------------------------------------------------------------------------------------------------------------------

    /// A page by its name.
    pub fn turn_to(&mut self, tab: &str) {
        self.tab = TABS.iter().position(|t| t.starts_with(tab)).unwrap_or(0);
        self.turned = true;
    }
    /// What a row is at.
    pub fn value(&self, key: &str) -> String {
        table::now(key, |k| Some(self.get(k)))
    }
    /// What is said at the bottom, and what is asked.
    pub fn said(&self) -> String {
        format!("{}{}", self.line().0, self.ask.as_ref().map_or(String::new(), |a| format!(" [{}]", a.text.replace('\n', " / "))))
    }
    /// How the game's files stand.
    pub fn files(&self) -> String {
        let l = game::problems(&self.parts);
        let said = if self.parts.is_empty() { "not looked at".into() } else if l.is_empty() { format!("fine{}", if self.whole { ", every byte" } else { "" }) } else { l.join(" / ") };
        self.lacks_program().map_or(said.clone(), |p| format!("{said} / {p}"))
    }
}

/// How wide the buttons of a row are, and how far apart, from their words and the width each is meant to have. Wider where a language's words are longer. Where all of them don't fit then, each gives up
/// its part of what it has beside its words, so that the row looks as before; at last they stand closer. The words stay whole as long as there is room for them at all.
fn row(l: &[(f32, f32)], most: f32) -> (Vec<f32>, f32) {
    let room = |gap: f32| most - gap * l.len().saturating_sub(1) as f32;
    let wide: Vec<f32> = l.iter().map(|(words, w)| w.max(words + 24.0)).collect();
    let all: f32 = wide.iter().sum();
    if all <= room(8.0) {
        return (wide, 8.0);
    }
    // (What a button takes for itself: `Ui::button_for`.)
    let least: Vec<f32> = l.iter().map(|b| b.0 + 9.0).collect();
    let need: f32 = least.iter().sum();
    let gap = if need <= room(8.0) { 8.0 } else { 4.0 };
    let left = (room(gap) - need) / (all - need);
    (least.iter().zip(&wide).map(|(l, w)| if left >= 0.0 { l + (w - l) * left } else { l * room(gap) / need }).collect(), gap)
}

/// A time as the player's clock had it, for a list: `2026-12-24 17:29`.
fn when(t: i64) -> String {
    if t <= 0 {
        return String::new();
    }
    let s = saves::utc_stamp(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs((t + sys::ahead(t)).max(0) as u64));
    format!("{}-{}-{} {}:{}", &s[..4], &s[4..6], &s[6..8], &s[9..11], &s[11..13])
}

/// The letters for the player's language.
pub fn letters() -> Box<dyn letters::Words> {
    letters::best(words::spoken())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_keeps_its_words_whole() {
        // As wanted where there is room, to the last point of it.
        let l = [(20.0, 120.0), (80.0, 130.0), (60.0, 100.0)];
        assert_eq!(row(&l, 366.0), (vec![120.0, 130.0, 100.0], 8.0));
        // Narrower: the widest gives up the most, and all of the room is used.
        let (w, gap) = row(&l, 330.0);
        assert!(gap == 8.0 && w[0] > 95.0 && w[0] < 110.0 && w[1] > 115.0 && (w.iter().sum::<f32>() + 16.0 - 330.0).abs() < 0.01, "{w:?}");
        // Closer together, and never beyond its end, whatever there is to say.
        let (w, gap) = row(&l, 200.0);
        assert!(gap == 4.0 && l.iter().zip(&w).all(|(l, w)| *w >= l.0 + 8.0) && w.iter().sum::<f32>() + 8.0 <= 200.01, "{w:?}");
        assert!((row(&l, 100.0).0.iter().sum::<f32>() + 8.0 - 100.0).abs() < 0.01);
    }

    /// With an update waiting, or one to undo, and both links the row is full: every word of it stays whole in every language, at the sizes Windows has for its desktop.
    #[test]
    fn the_buttons_fit_in_every_language() {
        let all: Vec<&str> = include_str!("../../config/src/words/en.txt").lines().collect();
        for n in ["Play", "Reset Settings...", "Open Logs", "Uninstall...", "Update", "Undo Update", LINKS[0].0, LINKS[1].0, LINKS[1].2] {
            assert!(all.contains(&n), "{n}");
        }
        let mut bad = Vec::new();
        for language in ["en", "ar", "da", "de", "es-419", "es", "fi", "fr", "it", "ja", "ko", "nl", "no", "pl", "pt-br", "pt", "ru", "sv", "th", "tr", "zh-mo", "zh"] {
            let (words, t) = (letters::best(language), |n: &str| words::say(language, n));
            assert_eq!(t(RESHELVE), RESHELVE);
            for k in [1.0f32, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0] {
                let wide = |n: &str, large: bool| words.width(&t(n), k, large) / k;
                for more in ["Update", "Undo Update"] {
                    let l = [("Play", 120.0), ("Reset Settings...", 130.0), ("Open Logs", 100.0), ("Uninstall...", 110.0), (more, 100.0), (LINKS[0].0, 124.0), (LINKS[1].0, 124.0)];
                    let l: Vec<(f32, f32)> = l.iter().enumerate().map(|(i, (n, w))| (wide(n, i == 0), *w)).collect();
                    let (w, gap) = row(&l, WIDE);
                    let end = w.iter().sum::<f32>() + gap * (w.len() - 1) as f32;
                    // (A point too little is what `Ui::text` lets pass.)
                    if end > WIDE + 0.01 || l.iter().zip(&w).any(|(l, w)| l.0 > w - 8.0 + 1.0 / k) {
                        bad.push(format!("{language} at {k} with {more}: words {:.0}, to {end:.0}", l.iter().map(|b| b.0).sum::<f32>()));
                    }
                }
                if wide(LINKS[1].2, false) > WIDE {
                    bad.push(format!("{language} at {k}: the line"));
                }
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }
}
