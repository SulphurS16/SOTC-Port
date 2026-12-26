//! What the launcher knows and does, and its pages, laid out as another launcher is (`crates/launcher` there) and another port's after it: tabs, the page's
//! controls, a line that says what there is to say, and the buttons every page has. Everything it changes is in the files the game reads itself; what the game changes while it runs
//! is read again. All texts are short, without colons and semicolons, and go through `words` into the player's language.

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
use sotc_config::table::{self, Here, OWN, PAGES};
use sotc_config::{carry, exit, words};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

const LINKS: [(&str, &str); 1] = [("Join the Discord", "https://discord.gg/rSr5JhxxtZ")];

/// While this file is there the launcher doesn't look for new versions.
pub const NO_CHECK: &str = "no-update-check.txt";
const TABS: [&str; 9] = ["Game", "Display", "Graphics", "Image", "Effects", "Controls", "Keys and Buttons", "General", "Saves"];
/// The pages of `table` a tab shows.
const PAGES_OF: [&[usize]; 9] = [&[], &[table::DISPLAY], &[table::GRAPHICS], &[table::IMAGE], &[table::EFFECTS], &[table::KEYBOARD, table::CONTROLLER], &[], &[table::GENERAL], &[]];
/// What a reset leaves: where the player's things are, and the language.
const KEPT: [&str; 4] = ["game_dir", "update_dir", "save_dir", "language"];

/// Where a page's controls begin, and how wide they can be.
const LEFT: f32 = 16.0;
const WIDE: f32 = 748.0;
/// The lists beside their names.
const LIST: (f32, f32) = (220.0, 340.0);
const FIRST: f32 = 62.0;

/// What the window has to do for the launcher.
#[derive(Debug, PartialEq)]
pub enum Act {
    Close,
    Hide,
    Show,
    Open(String),
    Pick(For, Option<PathBuf>),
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
    Dlss,
    Import,
    Nothing,
    Close,
    Logs,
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
    /// There are no settings yet: the graphics card is being measured for them.
    measuring: bool,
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
    running: bool,
    safe: bool,
    custom_rate: bool,
    /// The player's PS4 trophy key is kept (it is never shown).
    trophy_key: bool,
    status: (String, bool),
    ask: Option<Ask>,
    backups: Vec<Backup>,
    found: Vec<(PathBuf, String)>,
    release: Release,
    /// How far NVIDIA's file is.
    dlss: Option<f32>,
    /// The control whose new key (false) or button (true) is waited for.
    catching: Option<(usize, bool)>,
    /// A PlayStation controller is connected: its buttons' names are shown.
    pub playstation: bool,
    pub work: Work,
    pub acts: Vec<Act>,
}

fn stamp(f: &Path) -> Option<SystemTime> {
    std::fs::metadata(f).and_then(|m| m.modified()).ok()
}

impl App {
    pub fn new(paths: Paths, own: PathBuf, work: Work) -> App {
        // (An update by hand is unzip and play: what the version before left is taken over.)
        let (paths, taken) = carry::take_over(&paths);
        let program = update::program(own.parent().unwrap_or(&paths.exe_dir), update::GAME);
        let mut a = App {
            paths, own, program, files: Default::default(), stamps: [None; 2], unread: false, measuring: false, here: Here::default(), tab: 0, turned: false, game: PathBuf::new(), parts: Vec::new(), add_ons: Vec::new(),
            whole: false, reading: None, running: false, safe: false, custom_rate: false, trophy_key: false, status: Default::default(), ask: None, backups: Vec::new(), found: Vec::new(), release: Release::None, dlss: None,
            catching: None, playstation: false, work, acts: Vec::new(),
        };
        a.read_again();
        a.this_pc();
        a.look();
        if !a.paths.settings_file().is_file() && !a.unread {
            // (A first start: what suits this PC is chosen before anything is played.)
            a.measuring = true;
            a.work.measure(&a.program);
        }
        let marker = std::fs::read_to_string(a.paths.running_marker()).unwrap_or_default();
        let pid = marker.lines().find_map(|l| l.strip_prefix("pid ")).and_then(|p| p.trim().parse::<u32>().ok());
        if let Some(t) = taken {
            if t.whole { a.say(t.said()) } else { a.fail(t.said()) }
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
                a.say("The game didn't end properly last time. Safe Mode may help.");
            }
            None => {}
        }
        if a.updates() && update::possible(&a.paths.exe_dir) {
            a.work.release();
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
    pub fn screens(&mut self, names: Vec<String>, rates: Vec<u32>, screen: Option<(u32, u32)>, hz: Option<u32>) {
        (self.here.monitors, self.here.rates, self.here.screen, self.here.hz) = (names, rates, screen, hz);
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
        // (The screens and the sound's devices come from the window's side; those the game found are all there is without one.)
        self.here = Here { monitors: mine.monitors, rates: mine.rates, screen: mine.screen, hz: mine.hz, sound: if mine.sound.is_empty() { h.sound } else { mine.sound }, ..h };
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
            match KvFile::load(&f) {
                Ok(k) => k.entries().for_each(|(_, k, v)| all.set(&k, sotc_config::kv::strip_comment(v))),
                Err(e) => {
                    self.unread = true;
                    self.fail(&format!("The settings can't be read. {e}"));
                    continue;
                }
            }
            (self.files[i], self.stamps[i]) = (all, now);
        }
        self.backups = saves::backups(&self.save_dirs().1);
        self.trophy_key = sotc_trophy::read_key(&self.paths.user).is_some();
        let set = self.get("game_dir");
        let game = if set.is_empty() { self.paths.default_base() } else { PathBuf::from(set) };
        if game != self.game {
            (self.game, self.whole) = (game, false);
        }
    }
    fn get(&self, key: &str) -> String {
        let input = table::def(key).is_some_and(|d| d.input);
        self.files[input as usize].get(key).unwrap_or_default().trim().to_string()
    }
    fn save_dirs(&self) -> (PathBuf, PathBuf) {
        let own = self.get("save_dir");
        self.paths.save_dirs((!own.is_empty()).then(|| PathBuf::from(own)).as_deref())
    }
    /// Looks at the game's folder.
    fn look(&mut self) {
        self.work.check(self.game.clone(), false);
    }
    fn ready(&self) -> bool {
        !self.parts.is_empty() && game::state(&self.parts) != Whole::Wrong
    }
    /// What isn't as it should be, a line each.
    fn wrong(&self) -> Vec<String> {
        game::problems(&self.parts)
    }

    /// Writes some settings into their file; the rest of it stays as it is.
    fn write(&mut self, i: usize, set: &[(String, String)]) {
        if self.unread {
            return self.fail("The settings can't be read now.");
        }
        let f = [self.paths.settings_file(), self.paths.input_file()][i].clone();
        let r = KvFile::load(&f).and_then(|mut k| {
            if k.entries().next().is_none() {
                k = KvFile::parse([settings::TEMPLATE, bindings::defaults()][i]);
            }
            set.iter().for_each(|(a, b)| k.set(a, b));
            k.save(&f)
        });
        match r {
            Ok(()) => {
                set.iter().for_each(|(a, b)| self.files[i].set(a, b));
                self.stamps[i] = stamp(&f);
            }
            Err(e) => self.fail(&format!("The settings can't be written. {e}")),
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
        match t {
            Told::Picked(_, None) => {}
            Told::Picked(For::Game, Some(p)) => {
                let l = game::find(&p);
                match game::base(&l).map(Path::to_path_buf) {
                    Some(g) => {
                        // (The update is looked for beside the game at every start; where it isn't found from there, it is remembered too.)
                        let apart = (l.len() > 1 && game::find(&g) != l).then(|| l[0].display().to_string()).unwrap_or_default();
                        (self.game, self.whole) = (g, false);
                        self.parts.clear();
                        self.set("game_dir", &self.game.display().to_string());
                        if self.get("update_dir") != apart {
                            self.set("update_dir", &apart);
                        }
                        self.look();
                    }
                    None => self.fail("There is no game in that folder."),
                }
            }
            Told::Picked(For::Saves, Some(p)) => self.saves_to(Some(p)),
            Told::Picked(For::Import, Some(p)) => {
                let (l, notes) = saves::find(&p);
                if l.is_empty() {
                    return self.fail(notes.first().map_or("There is no save in that folder.", String::as_str));
                }
                self.found = l;
                self.ask = Some(Ask { text: "Import these saves? The ones they replace are backed up first.".into(), buttons: vec!["Import", "Cancel"], tick: None, then: Then::Import });
            }
            Told::Checked { dir, parts, whole, add_ons } if dir == self.game => {
                self.add_ons = add_ons;
                let read = self.reading.take().is_some();
                if read && !whole {
                    // (Ended before it was through: what was known before still holds.)
                    return self.say("");
                }
                (self.parts, self.whole) = (parts, whole && read);
            }
            Told::Checked { .. } => {}
            Told::Reading(f) => self.reading = self.reading.map(|_| f),
            Told::Measured(r) => self.measured(r),
            Told::ThisPc(t) => {
                self.offers(&t);
                let _ = sotc_config::kv::write_atomic(&self.paths.this_pc(), t.as_bytes());
            }
            Told::Ended(code) => self.ended(code),
            Told::Release(Ok(Some(o))) => {
                if !matches!(self.release, Release::Fetching(..) | Release::Installing) {
                    self.release = Release::Offered(o);
                }
            }
            Told::Release(_) => {}
            Told::Far(f) => match &mut self.release {
                Release::Fetching(_, far) => *far = f,
                _ => self.dlss = self.dlss.map(|_| f),
            },
            Told::Fetched(o, Ok(names)) if !self.running => {
                self.release = Release::Installing;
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
            }
            Told::Dlss(r) => {
                self.dlss = None;
                match r {
                    Ok(()) => {
                        self.here.dlss = self.here.rtx;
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
        let Some((set, about)) = r else { return };
        let mut l = set;
        if !f.is_file() {
            if let Some(g) = sys::games_language() {
                l.push(("language".into(), g.into()));
            }
            // (What the player has chosen here meanwhile.)
            let own = self.get("game_dir");
            if !own.is_empty() {
                l.push(("game_dir".into(), own));
            }
            let text = sotc_config::auto::first_file(l.iter().map(|(k, v)| (k.as_str(), v.as_str())), &about);
            if let Err(e) = sotc_config::kv::write_atomic(&f, text.as_bytes()) {
                return self.fail(&format!("The settings can't be written. {e}"));
            }
            self.stamps[0] = None;
            self.read_again();
        } else {
            self.write(0, &l);
        }
        if self.status.0.is_empty() {
            self.say("The settings suit this PC.");
        }
    }

    fn ended(&mut self, code: u32) {
        (self.running, self.safe) = (false, false);
        self.acts.push(Act::Show);
        self.stamps = [None; 2];
        self.read_again();
        self.this_pc();
        self.status = Default::default();
        let Some(said) = exit::said(code) else { return update::played(&self.paths.exe_dir) };
        // (Its mark that it ran: this end is told here, once.)
        let _ = std::fs::remove_file(self.paths.running_marker());
        self.look();
        match code {
            exit::NO_GAME | exit::GAME_UNUSABLE | exit::GAME_VERSION => {
                (self.tab, self.turned) = (0, true);
                self.fail(said);
            }
            exit::ENDED | exit::RUNNING | exit::ARGUMENTS => self.say(said),
            _ => self.ask = Some(Ask { text: said.to_string(), buttons: vec!["Open logs", "Close"], tick: None, then: Then::Logs }),
        }
    }

    pub fn play(&mut self) {
        if !self.can_play() {
            return;
        }
        self.work.stop();
        match self.work.play(&self.program, self.safe) {
            Ok(()) => {
                self.running = true;
                self.say("The game is running.");
                self.acts.push(Act::Hide);
            }
            Err(e) => self.fail(&format!("The game can't be started. {e}")),
        }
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
        self.ask = Some(Ask { text: text.trim().to_string(), buttons: vec!["OK"], tick: None, then: Then::Nothing });
    }
    pub fn recovered(&mut self) {
        self.say("The update was interrupted. The old version is back.");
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
            Err(e) => self.fail(&format!("The saves can't be copied there. {e}")),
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

    // ---- The pages ---------------------------------------------------------------------------------------------------------------------------------------

    /// Draws the window's picture and does what the player did in it. Whether another picture has to follow at once.
    pub fn draw(&mut self, mut ui: Ui) -> bool {
        ui.deaf = self.ask.is_some() || self.catching.is_some();
        let names: Vec<String> = TABS.iter().map(|n| self.t(n)).collect();
        if let Some(n) = ui.tabs((12.0, 10.0, 756.0, 30.0), &names, self.tab) {
            (self.tab, self.custom_rate, self.turned) = (n, false, true);
            if !self.running {
                self.status = Default::default();
            }
        }
        match self.tab {
            0 => self.game_page(&mut ui),
            6 => self.bindings_page(&mut ui),
            8 => self.saves_page(&mut ui),
            t => self.settings_page(&mut ui, t),
        }
        self.bottom(&mut ui);
        if self.ask.is_some() {
            ui.deaf = false;
            self.question(&mut ui);
        }
        ui.end()
    }

    /// What there is to say, or what the control under the pointer is for; and the buttons every page has.
    fn bottom(&mut self, ui: &mut Ui) {
        let hundred = |f: f32| (f * 100.0) as u32;
        let (said, colour) = match (&self.catching, &ui.hint) {
            (Some((i, pad)), _) => {
                let name = self.t(CONTROLS[*i].label);
                (self.t(&if *pad { format!("Press the new button for {name}. Escape keeps the old one.") } else { format!("Press the new key for {name}. Escape keeps the old one.") }), TEXT)
            }
            (None, Some(h)) => (h.clone(), DIM),
            (None, None) => match (&self.release, self.dlss, self.reading) {
                (Release::Fetching(v, f), ..) => (self.t(&format!("Downloading version {v}, {} %", hundred(*f))), TEXT),
                (Release::Installing, ..) => (self.t("Installing..."), TEXT),
                (_, Some(f), _) => (self.t(&format!("Downloading DLSS, {} %", hundred(f))), TEXT),
                (_, _, Some(f)) => (self.t(&format!("Checking the game's files, {} %", hundred(f))), TEXT),
                _ if self.measuring => (self.t("Finding the settings that suit this PC..."), TEXT),
                (Release::Offered(o), ..) if self.status.0.is_empty() => (self.t(&format!("Version {} is out.", o.version)), TEXT),
                _ => (self.t(&self.status.0), if self.status.1 { BAD } else { TEXT }),
            },
        };
        ui.label((LEFT, 518.0, WIDE, 20.0), &said, colour);
        let busy = matches!(self.release, Release::Fetching(..) | Release::Installing);
        let mut l: Vec<(&str, String, f32, bool)> =
            vec![("play", self.t("Play"), 120.0, self.can_play()), ("reset", self.t("Reset settings") + "...", 130.0, !self.running && !self.measuring), ("logs", self.t("Open logs"), 110.0, true)];
        if self.package() {
            l.push(("remove", self.t("Uninstall") + "...", 110.0, !self.running && !busy));
        }
        match &self.release {
            Release::Offered(_) => l.push(("update", self.t("Update"), 88.0, !self.running)),
            Release::None if self.package() && update::earlier(&self.paths.exe_dir).is_some() => l.push(("back", self.t("Undo Update"), 100.0, !self.running)),
            _ => {}
        }
        // (At the row's right end.)
        l.extend(LINKS.iter().map(|(n, _)| (*n, self.t(n), 150.0, true)));
        // (Wider where a language's words are longer, narrower where they then don't fit in the row.)
        let mut wide: Vec<f32> = l.iter().map(|(_, n, w, _)| w.max(ui.width(n) + 24.0)).collect();
        let (room, all) = (WIDE - 8.0 * (l.len() - 1) as f32, wide.iter().sum::<f32>());
        if all > room {
            let words: Vec<f32> = l.iter().map(|(_, n, ..)| ui.width(n) + 12.0).collect();
            let spare = (room - words.iter().sum::<f32>()).max(0.0) / l.len() as f32;
            wide = words.iter().map(|w| w + spare).collect();
        }
        let mut x = LEFT;
        let links = l.len() - LINKS.len();
        for (i, ((k, n, _, works), w)) in l.iter().zip(&wide).enumerate() {
            if i == links {
                x = x.max(LEFT + WIDE - wide[links..].iter().sum::<f32>() - 8.0 * (LINKS.len() - 1) as f32);
            }
            if ui.button(id(k), (x, 548.0, *w, 36.0), n, i == 0, *works) {
                self.pressed(k);
            }
            x += w + 8.0;
        }
    }

    fn pressed(&mut self, k: &str) {
        match k {
            "play" => self.play(),
            "reset" => self.ask = Some(Ask { text: "Put all settings and keys back to default?".into(), buttons: vec!["Reset", "Cancel"], tick: None, then: Then::Reset }),
            "logs" => self.logs(),
            "dlss" => self.ask = Some(Ask { text: "Download DLSS from NVIDIA? By doing so you accept NVIDIA's license.".into(), buttons: vec!["Download", "License", "Cancel"], tick: None, then: Then::Dlss }),
            "remove" => self.ask = Some(Ask { text: "Remove the port from this PC? The game's files stay.".into(), buttons: vec!["Uninstall", "Cancel"], tick: Some(("Delete saves too", false)), then: Then::Remove }),
            "update" => {
                if let Release::Offered(o) = std::mem::replace(&mut self.release, Release::None) {
                    self.release = Release::Fetching(o.version.clone(), 0.0);
                    self.say("");
                    self.work.fetch(&self.paths.exe_dir, &o);
                }
            }
            "back" => match update::go_back(&self.paths.exe_dir) {
                Ok(()) => self.acts.push(Act::Close),
                Err(e) => self.fail(&e),
            },
            _ => {
                if let Some((_, to)) = LINKS.iter().find(|(n, _)| *n == k) {
                    self.acts.push(Act::Open(to.to_string()));
                }
            }
        }
    }
    /// The newest run's folder.
    fn logs(&mut self) {
        let l = std::fs::read_dir(self.paths.logs()).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.join("sotc.log").is_file()).max();
        match l {
            Some(p) => self.acts.push(Act::Open(p.to_string_lossy().into_owned())),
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
        let mut right = x + wide - 14.0;
        let mut chosen = None;
        for (i, b) in a.buttons.iter().enumerate().rev() {
            let t = self.t(b);
            let bw = (ui.width(&t) + 28.0).max(88.0);
            if ui.button(id(&format!("ask {i}")), (right - bw, y + high - 36.0, bw, 26.0), &t, false, true) {
                chosen = Some(i);
            }
            right -= bw + 6.0;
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
            (Then::Dlss, 0) => {
                self.dlss = Some(0.0);
                self.say("");
                self.work.dlss(self.paths.upscalers()[0].clone());
            }
            (Then::Dlss, 1) => {
                // (The question stays: the license is read first.)
                self.acts.push(Act::Open(dlss::LICENSE.into()));
                self.pressed("dlss");
            }
            (Then::Import, 0) => {
                let (s, b) = self.save_dirs();
                let found = std::mem::take(&mut self.found);
                match saves::bring(&found, "import", &s, &b, &saves::utc_stamp(SystemTime::now())) {
                    Ok(n) => self.say(&if n == 1 { "One save was imported.".to_string() } else { format!("{n} saves were imported.") }),
                    Err(e) => self.fail(&format!("Not all saves could be imported. {e}")),
                }
                self.backups = saves::backups(&b);
            }
            (Then::Reset, 0) => self.reset(),
            (Then::Remove, 0) => {
                let saves = a.tick.is_some_and(|t| t.1).then(|| self.save_dirs());
                let short: Vec<PathBuf> = [Where::Desktop, Where::Menu].into_iter().filter(|w| sys::has(*w)).filter_map(sys::place).collect();
                let left = remove::remove(&self.paths, &short, saves);
                let text = if left.is_empty() { "The port is removed.".to_string() } else { format!("The port is removed. Delete what is left by hand. {}", left.join(", ")) };
                self.ask = Some(Ask { text, buttons: vec!["OK"], tick: None, then: Then::Close });
            }
            _ => {}
        }
    }
    /// All settings and keys as they come and as they suit this PC; the old files are kept beside them.
    fn reset(&mut self) {
        let kept: Vec<(String, String)> = KEPT.iter().map(|k| (k.to_string(), self.get(k))).collect();
        for f in [self.paths.settings_file(), self.paths.input_file()].iter().filter(|f| f.is_file()) {
            if let Err(e) = std::fs::rename(f, format!("{}.bak", f.display())) {
                return self.fail(&format!("The settings can't be written. {e}"));
            }
        }
        self.write(0, &kept);
        self.stamps = [None; 2];
        self.read_again();
        self.say("All settings are back to default.");
        self.measuring = true;
        self.work.measure(&self.program);
    }

    // ---- What the pages are made of -------------------------------------------------------------------------------------------------------------------------

    /// A setting: a tick, or its name and what it is set to. How much further down the next one is.
    fn row(&mut self, ui: &mut Ui, y: f32, key: &'static str) -> f32 {
        let Some(d) = table::def(key) else { return 0.0 };
        let now = table::now(key, |k| Some(self.get(k)));
        let help = self.t(d.help);
        let name = self.t(d.label);
        let v = table::values(key, &self.here, &now);
        if let Some([no, yes]) = d.switch {
            if let Some(on) = ui.check(id(key), (LEFT, y + 1.0, 540.0, 22.0), &name, now == yes, &help) {
                self.set(key, if on { yes } else { no });
            }
            return 36.0;
        }
        ui.label((LEFT, y, LIST.0 - LEFT - 8.0, 23.0), &name, TEXT);
        let mut v = v;
        if key == "frame_limit" {
            // (Here a number can be written.)
            v.push((OWN.to_string(), "Custom...".to_string()));
        }
        let names: Vec<String> = v.iter().map(|(_, n)| self.t(n)).collect();
        let at = if key == "frame_limit" && self.custom_rate { v.len() - 1 } else { table::index(&v, &now).unwrap_or(0) };
        if let Some(i) = ui.combo(id(key), (LIST.0, y, LIST.1, 26.0), &names, at, &help) {
            let to = v[i].0.clone();
            if to == OWN {
                self.custom_rate = true;
            } else if to != table::CUSTOM {
                self.custom_rate &= key != "frame_limit";
                self.set(key, &to);
            }
        }
        if key == "frame_limit" && self.custom_rate {
            let help = self.t("Enter a number from 20 to 1000.");
            let shown = if now.parse::<u32>().is_ok() { now } else { String::new() };
            if let Some(t) = ui.edit(id("own rate"), (LIST.0 + LIST.1 + 8.0, y, 60.0, 24.0), &shown, 4, &help) {
                self.custom_rate = false;
                self.set(key, t.trim());
            }
        }
        40.0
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

    fn settings_page(&mut self, ui: &mut Ui, tab: usize) {
        let mut keys: Vec<&'static str> = PAGES_OF[tab].iter().flat_map(|p| PAGES[*p].keys).copied().filter(|k| table::there(k, &self.here, &self.value(k))).collect();
        if PAGES_OF[tab] == [table::GENERAL] {
            keys.push("hidden_trophies");
        }
        // (A long page's rows stand closer.)
        let high: f32 = keys.iter().filter_map(|k| table::def(k)).map(|d| if d.switch.is_some() { 36.0 } else { 40.0 }).sum();
        let part = (444.0 / high).min(1.0);
        let mut y = FIRST;
        for k in keys {
            // (A card that could do DLSS, without NVIDIA's file for it.)
            if k == "anti_aliasing" && self.here.rtx && !dlss::there(&self.paths.upscalers()) {
                let button = self.t("Download DLSS") + "...";
                if self.buttons(ui, LIST.0 + LIST.1 + 12.0, y - 3.0, &[("dlss", button, self.dlss.is_none() && !self.running)]).is_some() {
                    self.pressed("dlss");
                }
            }
            y += self.row(ui, y, k) * part;
        }
    }

    /// The player's own PS4 trophy key, which opens the names of the game's trophies: written or pasted in, checked, and never shown again. (As in Another launcher.)
    fn trophy_row(&mut self, ui: &mut Ui, y: f32) {
        ui.label((LEFT, y, LIST.0 - LEFT - 8.0, 24.0), &self.t("Trophy Key"), TEXT);
        if self.trophy_key {
            ui.shown((LIST.0, y, LIST.1, 24.0), &self.t("Saved"));
            let t = self.t("Clear");
            let w = (ui.width(&t) + 20.0).max(96.0);
            if ui.button(id("clear key"), (LIST.0 + LIST.1 + 8.0, y - 1.0, w, 26.0), &t, false, true) {
                match std::fs::remove_file(sotc_trophy::key_path(&self.paths.user)) {
                    Ok(()) => self.trophy_key = false,
                    Err(e) => self.fail(&format!("The trophy key can't be written. {e}")),
                }
            }
            return;
        }
        let help = self.t("Your PS4 trophy key, 32 digits. With it the game names its trophies.");
        let Some(t) = ui.edit(id("trophy key"), (LIST.0, y, LIST.1, 24.0), "", 200, &help) else { return };
        let Some(key) = sotc_trophy::key_in(&t) else { return self.fail("That is no trophy key. One has 32 digits from 0 to F.") };
        let l = if self.game.join("eboot.bin").is_file() { game::find(&self.game) } else { Vec::new() };
        let dirs: Vec<&Path> = l.iter().map(PathBuf::as_path).collect();
        match if dirs.is_empty() { Ok(()) } else { sotc_trophy::opens(&dirs, &key) } {
            Err(e) => self.fail(e),
            Ok(()) => match sotc_trophy::write_key(&self.paths.user, &key) {
                Ok(()) => {
                    self.trophy_key = true;
                    self.say("The trophy key is saved.");
                }
                Err(e) => self.fail(&format!("The trophy key can't be written. {e}")),
            },
        }
    }

    fn game_page(&mut self, ui: &mut Ui) {
        let there = self.game.join("eboot.bin").is_file();
        let shown = if there { self.game.display().to_string() } else { String::new() };
        match self.folder(ui, 64.0, "Game Folder", &shown, if there { &[("Choose...", true), ("Open", true)] } else { &[("Choose...", true)] }) {
            Some("Open") => self.acts.push(Act::Open(shown)),
            Some(_) => self.acts.push(Act::Pick(For::Game, there.then(|| self.game.clone()))),
            None => {}
        }
        let mut y = 102.0;
        let wrong = self.wrong();
        if !there {
            let t = self.t("Choose the folder with your own copy of the game, decrypted, with its update 1.01.");
            y = ui.paragraph(LEFT, y, WIDE, &t, TEXT);
        } else if wrong.is_empty() && !self.parts.is_empty() {
            let t = self.t(if self.whole { "The game's files are complete and undamaged." } else { "The game's files are fine." });
            y = ui.paragraph(LEFT, y, WIDE, &t, TEXT);
        } else {
            for l in wrong {
                let l = self.t(&l);
                y = ui.paragraph(LEFT, y, WIDE, &l, if self.ready() { DIM } else { BAD }) + 2.0;
            }
        }
        if there && !self.add_ons.is_empty() {
            let names = self.add_ons.iter().map(|n| game::add_on_name(n)).collect::<Vec<_>>().join(", ");
            let t = self.t(&format!("DLC found. {names}"));
            y = ui.paragraph(LEFT, y + 2.0, WIDE, &t, DIM);
        }
        // (The game in an older version's folder would go with it.)
        if there && let Some(_) = carry::other_version(&self.game, &self.paths.exe_dir).filter(|_| self.package()) {
            let t = self.t("The game is in the folder of an older version.");
            y = ui.paragraph(LEFT, y, WIDE, &t, TEXT) + 6.0;
            if self.buttons(ui, LEFT, y, &[("move", self.t("Move It Here"), !self.running)]).is_some() {
                match carry::move_into(&self.game, &self.paths.exe_dir) {
                    Ok(p) => {
                        self.game = p;
                        self.set("game_dir", &self.game.display().to_string());
                        self.look();
                    }
                    Err(e) => self.fail(&format!("The game can't be moved. {e}")),
                }
            }
            y += 34.0;
        }
        y = (y + 16.0).max(140.0);
        if there {
            let reading = self.reading.is_some();
            let name = self.t(if reading { "Cancel" } else { "Check Every File" });
            if self.buttons(ui, LEFT, y, &[("whole", name, !self.running && !self.whole)]).is_some() {
                if reading {
                    self.work.stop();
                } else {
                    self.reading = Some(0.0);
                    self.work.check(self.game.clone(), true);
                }
            }
            y += 46.0;
        }
        self.trophy_row(ui, y);
        y += 38.0;
        if let Some(on) = self.switch(ui, y, "Safe Mode", self.safe, "Starts once with default settings.") {
            self.safe = on;
        }
        y += 30.0;
        if update::possible(&self.paths.exe_dir) {
            if let Some(on) = self.switch(ui, y, "Check for Updates", self.updates(), "Looks for a new version at every start.") {
                let f = self.paths.user.join(NO_CHECK);
                let _ = if on { std::fs::remove_file(f) } else { sotc_config::kv::write_atomic(&f, b"") };
            }
            y += 30.0;
        }
        for w in [Where::Desktop, Where::Menu] {
            let Some(label) = w.name() else { continue };
            if let Some(on) = self.switch(ui, y, label, sys::has(w), "") {
                let own = self.own.clone();
                // (The system's own objects make them: on a thread of their own.)
                if let Ok(Err(e)) = std::thread::spawn(move || sys::set(w, on, &own)).join() {
                    self.fail(&e);
                }
            }
            y += 30.0;
        }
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
        if self.folder(ui, 100.0, "Import PS4 Save", "", &[("Choose...", works)]).is_some() {
            self.acts.push(Act::Pick(For::Import, None));
        }
        self.row(ui, 138.0, "save_backups");
        let rows: Vec<Vec<String>> = self
            .backups
            .iter()
            .map(|b| {
                let newest = b.saves.iter().filter(|s| !s.is_profile()).max_by_key(|s| s.time);
                let why = match b.why { Why::Playing => "While Playing", Why::ByHand => "By Hand", Why::BeforeImport => "Before an Import", Why::BeforeRestore => "Before a Restore" };
                vec![when(b.time), newest.map_or(String::new(), |s| if s.place.is_empty() { s.name.clone() } else { s.place.replace([':', ';'], "") }), self.t(why)]
            })
            .collect();
        let head = if rows.is_empty() { [self.t("There is no backup yet."), String::new(), String::new()] } else { [self.t("Backup"), self.t("Place"), String::new()] };
        let table = ui.table(id("backups"), (LEFT, 176.0, WIDE, 284.0), &[(head[0].clone(), if rows.is_empty() { 500.0 } else { 170.0 }), (head[1].clone(), 330.0), (head[2].clone(), 190.0)], &rows, None);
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
            match saves::restore(b, &folder, &backups, &saves::utc_stamp(SystemTime::now())) {
                Ok(_) => self.say("The backup is back. What it replaced was backed up."),
                Err(e) => self.fail(&format!("The backup can't be put back. {e}")),
            }
            self.backups = saves::backups(&backups);
        }
    }

    /// Every control with its keys and its controller's buttons.
    fn bindings_page(&mut self, ui: &mut Ui) {
        let b = self.bindings();
        let rows: Vec<Vec<String>> = CONTROLS
            .iter()
            .map(|c| {
                let keys: Vec<String> = b.inputs(c.control).iter().map(|i| self.t(&bindings::input_label(*i))).collect();
                let buttons: Vec<String> = b.pad_inputs(c.control).iter().map(|i| self.t(self.button_name(*i))).collect();
                vec![self.t(c.label), keys.join(", "), buttons.join(", ")]
            })
            .collect();
        let heads = [(String::new(), 220.0), (self.t("Keyboard & Mouse"), 290.0), (self.t("Controller"), 200.0)];
        let table = ui.table(id("keys"), (LEFT, 58.0, WIDE, 402.0), &heads, &rows, None);
        let button = |i: usize| pad_control(CONTROLS[i].control);
        let c = table.chosen;
        let mut catch = table.opened.map(|(i, column)| (i, column == 2)).filter(|(i, pad)| !pad || button(*i));
        let l = [("change key", self.t("Keyboard & Mouse") + "...", true), ("change button", self.t("Controller") + "...", button(c)), ("reset keys", self.t("Reset"), true)];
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
        format!("{}{}", self.status.0, self.ask.as_ref().map_or(String::new(), |a| format!(" [{}]", a.text.replace('\n', " / "))))
    }
    /// How the game's files stand.
    pub fn files(&self) -> String {
        if self.parts.is_empty() { "not looked at".into() } else if self.wrong().is_empty() { format!("fine{}", if self.whole { ", every byte" } else { "" }) } else { self.wrong().join(" / ") }
    }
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
