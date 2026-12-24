//! The launcher's pages, and what each of their rows does. Nothing here draws or knows of windows: `page` says what there is now, `done` takes what the player
//! did, `told` what the work in the background came to; what only the program can do (ask for a folder, play, end) comes back as `Act`.

use crate::look::Around;
use crate::sys::{self, Where};
use crate::work::{NOT_THERE, Told, Work};
use pages::{Book, Done, Page, Row, What};
use sotc_config::game::{self, Part, State as Whole};
use sotc_config::kv::KvFile;
use sotc_config::paths::Paths;
use sotc_config::saves::{self, Backup, Save, Why};
use sotc_config::{exit, presets};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// What only the program can do.
#[derive(Clone, Debug, PartialEq)]
pub enum Act {
    /// Ask for a folder, beginning at this one.
    Folder(Option<PathBuf>),
    /// The window goes until the game has ended.
    Play,
    Open(PathBuf),
    Quit,
}

#[derive(Clone, Debug, PartialEq)]
enum At {
    Home,
    /// The game's files; within the first start or by itself.
    Game,
    Display,
    Shortcuts,
    Saves,
    Backups,
    /// This backup, asked about.
    Restore(usize),
    /// Saves found in a folder, asked about.
    Import(Vec<(PathBuf, String)>),
    Help,
    Reset,
    Remove,
    RemoveNow,
    Removed,
    /// The game ended other than it should.
    Stopped(u32),
}
/// The first start's steps.
const STEPS: [At; 3] = [At::Game, At::Display, At::Shortcuts];

/// What the launcher can take away: what it is, where, whether it goes unless the player says otherwise.
struct Thing {
    id: &'static str,
    label: &'static str,
    help: String,
    paths: Vec<PathBuf>,
    bytes: u64,
    goes: bool,
}

pub struct State {
    paths: Paths,
    /// The game's program and this one.
    sotc: PathBuf,
    own: PathBuf,
    file: KvFile,
    /// There is a settings file (else the first start hasn't been).
    there: bool,
    /// It can't be read: then nothing is written over it.
    unread: bool,
    game: PathBuf,
    parts: Vec<Part>,
    whole: bool,
    checking: Option<f32>,
    looking: bool,
    measuring: bool,
    about: String,
    saves: Vec<Save>,
    backups: Vec<Backup>,
    things: Vec<Thing>,
    /// The first start: which step.
    step: Option<usize>,
    at: At,
    book: Book,
    /// Where back leads, with the row that was chosen there.
    before: Vec<(At, usize)>,
    note: String,
    wrong: bool,
    /// What the folder asked for is for.
    asked: Asked,
}
#[derive(Clone, Copy, PartialEq)]
enum Asked {
    Game,
    Import,
}

fn press(id: &str, label: &str, help: impl Into<String>, word: &str) -> Row {
    Row::new(id, label, &help.into(), What::Press(word.into()))
}
fn off(mut r: Row, why: &str) -> Row {
    r.off = Some(why.into());
    r
}
/// A row with several values (`now` one of them, or what the file has).
fn choice(id: &str, label: &str, help: &str, values: &[(String, String)], now: &str) -> Row {
    let k = values.iter().position(|v| v.0.eq_ignore_ascii_case(now));
    let text = k.map_or(now.to_string(), |k| values[k].1.clone());
    Row::new(id, label, help, What::Choice { text, before: k != Some(0), after: k != Some(values.len() - 1) })
}
fn vals(l: &[(&str, &str)]) -> Vec<(String, String)> {
    l.iter().map(|v| (v.0.into(), v.1.into())).collect()
}
fn size(bytes: u64) -> String {
    match bytes {
        0 => "nothing".into(),
        1..1_048_576 => format!("{} KB", bytes.div_ceil(1024)),
        1_048_576..1_073_741_824 => format!("{} MB", bytes >> 20),
        _ => format!("{:.1} GB", bytes as f64 / 1_073_741_824.0),
    }
}
fn weigh(p: &Path) -> u64 {
    if p.is_file() {
        return std::fs::metadata(p).map_or(0, |m| m.len());
    }
    std::fs::read_dir(p).into_iter().flatten().flatten().map(|e| if e.file_type().is_ok_and(|t| t.is_dir()) { weigh(&e.path()) } else { e.metadata().map_or(0, |m| m.len()) }).sum()
}
/// A time in the player's own: "24 December 2026, 03:41".
fn when(t: i64) -> String {
    const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    if t <= 0 {
        return String::new();
    }
    let s = saves::utc_stamp(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs((t + sys::ahead(t)).max(0) as u64));
    let n = |r: std::ops::Range<usize>| s[r].parse::<usize>().unwrap_or(1);
    format!("{} {} {}, {}:{}", n(6..8), MONTHS[(n(4..6) - 1).min(11)], n(0..4), &s[9..11], &s[11..13])
}

/// The same for a list: "9 Nov, 15:11" of this year, "9 Nov 2025" of another.
fn shortly(t: i64) -> String {
    let (long, now) = (when(t), when(SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)));
    let mut w = long.splitn(4, ' ');
    let (Some(day), Some(month), Some(year), Some(time)) = (w.next(), w.next(), w.next(), w.next()) else { return long };
    let month = &month[..3];
    let year = year.trim_end_matches(',');
    if now.split(' ').nth(2) == Some(&format!("{year},")) { format!("{day} {month}, {time}") } else { format!("{day} {month} {year}") }
}

impl State {
    pub fn new(paths: Paths, own: PathBuf, work: &Work) -> State {
        // (An update is unzip and play: what the version before left is taken over.)
        let (paths, taken) = sotc_config::carry::take_over(&paths);
        let sotc = own.with_file_name(format!("sotc{}", std::env::consts::EXE_SUFFIX));
        let there = paths.settings_file().is_file();
        // (A system without memory left, or a virus scanner, may refuse it for a moment.)
        let read = (0..10).find_map(|k| {
            std::thread::sleep(std::time::Duration::from_millis(if k == 0 { 0 } else { 30 }));
            KvFile::load(&paths.settings_file()).ok()
        });
        let unread = there && read.is_none();
        let file = read.filter(|_| there).unwrap_or_else(|| KvFile::parse(sotc_config::settings::TEMPLATE));
        let set = file.get("game_dir").map(str::trim).filter(|d| !d.is_empty()).map(PathBuf::from);
        let game = set.unwrap_or_else(|| paths.default_base());
        let mut s = State {
            paths,
            sotc,
            own,
            file,
            there,
            unread,
            parts: Vec::new(),
            whole: false,
            checking: None,
            looking: false,
            measuring: false,
            about: String::new(),
            saves: Vec::new(),
            backups: Vec::new(),
            things: Vec::new(),
            step: None,
            at: At::Home,
            book: Book::default(),
            before: Vec::new(),
            note: String::new(),
            wrong: false,
            asked: Asked::Game,
            game,
        };
        s.look(work, false);
        s.gather();
        if !s.there || !s.game.join("eboot.bin").is_file() {
            s.begin(0, work);
        }
        s.open();
        match taken {
            Some(Ok(t)) => s.say(t, false),
            Some(Err(t)) => s.say(t, true),
            None => {}
        }
        s
    }
    /// Looks at the game's folder in the background.
    fn look(&mut self, work: &Work, whole: bool) {
        self.looking = !whole;
        self.checking = whole.then_some(0.0);
        work.check(self.game.clone(), whole);
    }
    fn dirs(&self) -> (PathBuf, PathBuf) {
        let own = self.file.get("save_dir").map(str::trim).filter(|d| !d.is_empty()).map(PathBuf::from);
        self.paths.save_dirs(own.as_deref())
    }
    /// The saves and backups there are.
    fn gather(&mut self) {
        let (s, b) = self.dirs();
        self.saves = saves::list(&saves::own(&s));
        self.backups = saves::backups(&b);
    }
    fn ready(&self) -> bool {
        !self.parts.is_empty() && game::state(&self.parts) != Whole::Wrong
    }
    fn begin(&mut self, step: usize, work: &Work) {
        self.step = Some(step);
        self.at = STEPS[step].clone();
        self.before.clear();
        if STEPS[step] == At::Display && !self.there && !self.measuring {
            self.measuring = true;
            work.measure(self.sotc.clone());
        }
    }
    /// The page was opened: at its first row that does something.
    fn open(&mut self) {
        let p = self.page();
        self.book = Book::new(&p);
    }
    fn go(&mut self, to: At) {
        self.before.push((std::mem::replace(&mut self.at, to), self.book.row));
        (self.note, self.wrong) = Default::default();
        self.open();
    }
    fn back(&mut self) -> Option<Act> {
        (self.note, self.wrong) = Default::default();
        match self.before.pop() {
            Some((at, row)) => {
                self.at = at;
                self.open();
                self.book.row = row;
            }
            None if self.step.is_some_and(|s| s > 0) => {
                let s = self.step.unwrap() - 1;
                self.step = Some(s);
                self.at = STEPS[s].clone();
                self.open();
            }
            None if self.at == At::Home || self.step.is_some() => return Some(Act::Quit),
            None => {
                self.at = At::Home;
                self.open();
            }
        }
        None
    }
    fn say(&mut self, note: impl Into<String>, wrong: bool) {
        (self.note, self.wrong) = (note.into(), wrong);
    }

    /// The settings file as it is now, written.
    fn write(&mut self) {
        if let Some(d) = self.paths.settings_file().parent() {
            let _ = std::fs::create_dir_all(d);
        }
        if self.unread {
            return self.say(format!("Your settings in {} can't be read now, so nothing is written there. Close the launcher and start it again.", self.paths.settings_file().display()), true);
        }
        match self.file.save(&self.paths.settings_file()) {
            Ok(()) => self.there = true,
            Err(e) => self.say(format!("The settings can't be written to {}: {e}.", self.paths.settings_file().display()), true),
        }
    }
    fn get(&self, key: &str) -> String {
        self.file.get(key).unwrap_or_default().trim().to_string()
    }

    // --- The pages ---------------------------------------------------------------------------------------------------------------

    /// The game's settings that are here too, for before the game starts: what each may be.
    fn settings(&self) -> Vec<(&'static str, &'static str, &'static str, Vec<(String, String)>)> {
        let numbers = |l: &[u32], unit: &str| l.iter().map(|n| (n.to_string(), format!("{n}{unit}"))).collect::<Vec<_>>();
        let mut limits = vals(&[("display", "The Display's"), ("none", "None")]);
        limits.extend(numbers(&[30, 60, 90, 120, 144, 165, 240], " FPS"));
        let mut preset = vals(&[("custom", "Custom")]);
        preset.extend(vals(&presets::NAMES));
        vec![
            ("display_mode", "Display Mode", "Windowed, borderless (the whole screen) or exclusive full screen.", vals(&[("windowed", "Windowed"), ("borderless", "Borderless"), ("fullscreen", "Full Screen")])),
            (
                "render_resolution",
                "Resolution",
                "How large the picture is drawn. The display's own is the sharpest; smaller is faster.",
                vals(&[("display", "The Display's"), ("1280x720", "1280 x 720"), ("1600x900", "1600 x 900"), ("1920x1080", "1920 x 1080"), ("2560x1440", "2560 x 1440"), ("3840x2160", "3840 x 2160")]),
            ),
            (
                "upscaling",
                "Upscaling",
                "Draws the picture smaller and brings it up to size: faster, a little softer. Menus stay sharp.",
                vals(&[("native", "Off"), ("ultra_quality", "Ultra Quality"), ("quality", "Quality"), ("balanced", "Balanced"), ("performance", "Performance"), ("ultra_performance", "Ultra Performance")]),
            ),
            ("preset", "Graphics", "How fine the picture is: models, shadows, plants and textures together.", preset),
            ("vsync", "V-Sync", "On: no torn pictures. Off: the least delay. Fast: neither torn nor waiting, where the driver can.", vals(&[("on", "On"), ("off", "Off"), ("fast", "Fast")])),
            ("frame_limit", "Frame Rate Limit", "How many pictures a second at most. The game keeps its speed at any rate.", limits),
        ]
    }
    fn setting(&self, key: &str) -> String {
        match key {
            "preset" => presets::at(|k| Some(self.get(k))).map_or("custom", |k| presets::NAMES[k].0).into(),
            k => self.get(k),
        }
    }

    pub fn page(&self) -> Page {
        let mut rows = Vec::new();
        let title;
        match &self.at {
            At::Home => {
                title = "Shadow of the Colossus";
                let play = press("play", "Play", "Starts the game.", "");
                let lacks = exit::lacks();
                rows.push(if lacks.contains(&"AVX") { off(play, &format!("{} (It lacks {}.)", exit::says(exit::PROCESSOR).0, lacks.join(", "))) } else if self.ready() { play } else if self.looking { off(play, "The game's files are being looked at.") } else { off(play, "The game's files aren't right. See Game Files.") });
                rows.push(press("game", "Game Files", format!("{}\n\nIn {}.", self.verdict(), self.game.display()), &self.word()));
                rows.push(press("display", "Display", "What the game needs to know before it starts. Everything else is in the game itself: Settings, PC.", ""));
                let n = self.saves.iter().filter(|s| !s.is_profile()).count();
                rows.push(press("saves", "Saves", "Back them up, bring a backup back, or import saves from elsewhere.", &match n { 0 => "none yet".into(), 1 => "1".to_string(), n => n.to_string() }));
                rows.push(press("help", "Help", "When something is wrong: safe mode, new settings, the logs. Shortcuts, and taking everything off this PC.", ""));
                rows.push(press("quit", "Quit", "Closes this window.", ""));
            }
            At::Game => {
                title = if self.step.is_some() { "Your Copy of the Game" } else { "Game Files" };
                let none = !self.game.join("eboot.bin").is_file();
                rows.push(press("folder", if none { "Choose the Folder" } else { "Choose Another Folder" }, "The folder of your dump, the one with eboot.bin in it. Nothing is copied or changed: the game is played from there.", ""));
                if self.step.is_some() {
                    let next = press("next", "Continue", "The game's files are there and can be played.", "");
                    rows.push(if self.ready() { next } else { off(next, if self.looking { "The files are being looked at." } else { "First the game's files have to be right." }) });
                }
                if !none {
                    let whole = if self.checking.is_some() { "press to stop" } else if self.whole { "done" } else { "" };
                    rows.push(press("whole", "Read Every Byte", "Compares all 14 GB with how they should be. It takes a minute or a few, by how fast the disk is. Worth it when the game stops at the same place again and again.", whole));
                    rows.push(Row::heading("What is there"));
                    for (i, p) in self.parts.iter().enumerate() {
                        rows.push(press(&format!("part{i}"), &p.name, p.says.clone(), &p.word));
                    }
                }
            }
            At::Display => {
                title = "Display";
                if self.step.is_some() {
                    let next = press("next", "Continue", "All of this can be changed at any time, here or in the game.", "");
                    rows.push(if self.measuring { off(next, "A moment: the graphics card is being measured.") } else { next });
                }
                for (id, label, help, values) in self.settings() {
                    let r = choice(id, label, help, &values, &self.setting(id));
                    rows.push(if self.measuring { off(r, "A moment: the graphics card is being measured.") } else { r });
                }
                rows.push(press("measure", "Choose for This PC", "Measures the graphics card for a moment and sets all of this by it.", if self.measuring { "measuring" } else { "" }));
            }
            At::Shortcuts => {
                title = "Shortcuts";
                rows.push(press("next", "Finish", "The first start prepares the game for your graphics card. That takes a minute or two, once; the loading screen says how far it is.", ""));
                self.shortcuts(&mut rows);
            }
            At::Saves => {
                title = "Saves";
                rows.push(press("backup", "Back Up Now", "Copies all saves beside them, with the time. Backups you make stay until you delete them.", ""));
                rows.push(press("backups", "Bring a Backup Back", "Backups made by you, and those the game makes by itself while you play.", &self.backups.len().to_string()));
                rows.push(press("import", "Import Saves", "Saves of the European version from a PS4 (decrypted there with a save tool) or from another copy of this port. What they replace is backed up first.", ""));
                rows.push(press("opensaves", "Open the Folder", self.dirs().0.display().to_string(), ""));
                if !self.saves.is_empty() {
                    rows.push(Row::heading("Your saves"));
                    for (i, s) in self.saves.iter().enumerate() {
                        rows.push(saved(&format!("save{i}"), s));
                    }
                }
            }
            At::Backups => {
                title = "Bring a Backup Back";
                for (i, b) in self.backups.iter().enumerate() {
                    let why = match b.why { Why::Playing => "while playing", Why::ByHand => "by you", Why::BeforeImport => "before an import", Why::BeforeRestore => "before another came back" };
                    rows.push(press(&format!("back{i}"), &when(b.time), told_of(&b.saves), why));
                }
                if rows.is_empty() {
                    rows.push(off(press("none", "There are none yet", "Back Up Now makes one; the game makes them by itself while you play.", ""), ""));
                }
            }
            At::Restore(i) => {
                title = "Bring a Backup Back";
                let b = self.backups.get(*i);
                rows.push(press("no", "Leave It", "Everything stays as it is.", ""));
                rows.push(press("restore", "Bring It Back", b.map_or(String::new(), |b| format!("{}\n\nThe saves it replaces are backed up first.", told_of(&b.saves))), ""));
            }
            At::Import(l) => {
                title = "Import Saves";
                rows.push(press("no", "Leave It", "Everything stays as it is.", ""));
                let new = told_of(&l.iter().filter_map(|(d, _)| saves::describe(d)).collect::<Vec<_>>());
                rows.push(press("bring", "Import Them", format!("{new}\n\nThe saves they replace are backed up first."), &l.len().to_string()));
            }
            At::Help => {
                title = "Help";
                rows.push({
                    let r = press("safe", "Start in Safe Mode", "Starts the game once with the settings of a PS4, in a window. Your own settings stay as they are. For when a setting keeps the game from starting.", "");
                    if self.ready() { r } else { off(r, "The game's files aren't right. See Game Files.") }
                });
                rows.push(press("game", "Check the Game's Files", "Whether they are all there, and undamaged.", &self.word()));
                rows.push(press("reset", "Reset the Settings", "All settings and keys as they come. The old ones are kept beside them.", ""));
                rows.push(press("logs", "Open the Logs", "What the game wrote down each time it ran, the newest last. They hold no names and no personal folders.", ""));
                self.shortcuts(&mut rows);
                let r = press("remove", "Remove from This PC", "Takes away what the port has put on this PC: settings, prepared files, logs, shortcuts, and the saves only if you say so.", "");
                rows.push(if self.paths.layout == sotc_config::paths::Layout::Dev { off(r, "Not in a checkout of the source.") } else { r });
            }
            At::Reset => {
                title = "Reset the Settings";
                rows.push(press("no", "Leave Them", "Everything stays as it is.", ""));
                rows.push(press("resetnow", "Reset Them", "The game chooses anew for this PC at its next start. The old settings and keys are kept as settings.txt.bak and input.txt.bak.", ""));
            }
            At::Remove => {
                title = "Remove from This PC";
                for t in &self.things {
                    let r = choice(t.id, t.label, &t.help, &vals(&[("off", "stays"), ("on", "goes")]), if t.goes { "on" } else { "off" });
                    rows.push(if t.bytes == 0 { off(r, "There is none.") } else { r });
                }
                let n = self.things.iter().filter(|t| t.goes && t.bytes > 0).count();
                let r = press("removing", "Remove These", "Asks once more.", &size(self.things.iter().filter(|t| t.goes).map(|t| t.bytes).sum()));
                rows.push(if n > 0 { r } else { off(r, "Nothing is chosen.") });
            }
            At::RemoveNow => {
                title = "Remove from This PC";
                rows.push(press("no", "Leave It", "Everything stays as it is.", ""));
                let l: Vec<String> = self.things.iter().filter(|t| t.goes && t.bytes > 0).map(|t| t.label.to_string()).collect();
                rows.push(press("removenow", "Remove", format!("{}.\n\nThis can't be undone. Your copy of the game stays where it is.", l.join(", ")), ""));
            }
            At::Removed => {
                title = "Removed";
                rows.push(press("openown", "Open This Program's Folder", "Delete it, and nothing of the port is left on this PC. Your copy of the game is where you put it.", ""));
                rows.push(press("quit", "Quit", "Closes this window.", ""));
            }
            At::Stopped(code) => {
                title = "The Game Stopped";
                rows.push(press("play", "Start It Again", "Starts the game.", ""));
                rows.push(press("safe", "Start in Safe Mode", "Once with the settings of a PS4, in a window. Your own settings stay as they are.", ""));
                if matches!(*code, exit::NO_GAME | exit::GAME_UNUSABLE | exit::GAME_VERSION) {
                    rows.insert(0, press("game", "Look at the Game's Files", "Which of them are missing or wrong, and what to do.", ""));
                }
                if matches!(*code, exit::CRASH | exit::CARD_LOST) {
                    rows.push(press("game", "Check the Game's Files", "A damaged file can stop the game at the same place each time.", ""));
                }
                rows.push(press("lastlog", "Open Its Log", "The folder with what the game wrote down this time: sotc.log, and crash.txt if it crashed. Send both when you report it.", ""));
                rows.push(press("home", "Back to the Start", "", ""));
            }
        }
        Page { name: format!("{:?}", std::mem::discriminant(&self.at)), title: title.into(), rows }
    }
    fn shortcuts(&self, rows: &mut Vec<Row>) {
        for (id, w) in [("desk", Where::Desktop), ("menu", Where::Menu)] {
            if let Some(name) = w.name() {
                rows.push(choice(id, name, "Leads to this window.", &vals(&[("off", "Off"), ("on", "On")]), if sys::has(w) { "on" } else { "off" }));
            }
        }
    }
    /// How the game's files stand, in a word and in a line.
    fn word(&self) -> String {
        if let Some(p) = self.checking {
            return format!("{:.0} %", p * 100.0);
        }
        match (self.parts.is_empty(), self.parts.is_empty() || game::state(&self.parts) != Whole::Wrong) {
            (true, _) => "looking".into(),
            (_, true) => if self.whole { "undamaged".into() } else { "all there".into() },
            _ => "not right".into(),
        }
    }
    fn verdict(&self) -> String {
        match self.parts.iter().find(|p| p.state == Whole::Wrong) {
            Some(p) => format!("{}: {}. {}", p.name, p.word, p.says),
            None if self.parts.is_empty() => "They are being looked at.".into(),
            None => self.parts[0].says.clone(),
        }
    }

    pub fn around(&self) -> Around {
        let note = if !self.note.is_empty() {
            self.note.clone()
        } else {
            match &self.at {
                At::Game if self.step.is_some() && !self.game.join("eboot.bin").is_file() => {
                    "This port plays your own copy of the game: the European version, CUSA08809, with its update 1.01, dumped from your PS4 and decrypted with your own tools. It comes with nothing of the game.".into()
                }
                At::Game if !self.ready() && !self.parts.is_empty() => self.verdict(),
                // (The program's line begins with the card's name.)
                At::Display if self.step.is_some() && !self.about.is_empty() => format!("Chosen for this PC and its {}. Change what you like.", self.about.split(" (").next().unwrap_or("graphics card")),
                At::Shortcuts => "The game is ready to play.".into(),
                At::Restore(i) => self.backups.get(*i).map_or(String::new(), |b| format!("The backup of {}.", when(b.time))),
                At::Import(l) => format!("{} found.", if l.len() == 1 { "One save was".to_string() } else { format!("{} saves were", l.len()) }),
                At::Remove => "Choose what goes. Your copy of the game is never touched.".into(),
                At::Stopped(code) => stopped(*code),
                _ => String::new(),
            }
        };
        let wrong = self.wrong || matches!(self.at, At::Game if !self.ready() && !self.parts.is_empty() && self.game.join("eboot.bin").is_file());
        Around { note, wrong, step: self.step.map(|s| (s + 1, STEPS.len())), done: self.checking, buttons: Vec::new(), version: format!("Version {}", sotc_config::VERSION) }
    }
    pub fn book(&mut self) -> &mut Book {
        &mut self.book
    }
    /// Something moves by itself (a bar that fills).
    pub fn busy(&self) -> bool {
        self.checking.is_some()
    }

    // --- What the player does ----------------------------------------------------------------------------------------------------

    pub fn done(&mut self, d: Done, work: &Work) -> Option<Act> {
        match d {
            Done::Back => return self.back(),
            Done::Turn(id, by) => self.turn(&id, by),
            Done::Press(id) => return self.press(&id, work),
            _ => {}
        }
        None
    }
    fn turn(&mut self, id: &str, by: i32) {
        // (Shortcuts and what is to go: on or off.)
        for (name, w) in [("desk", Where::Desktop), ("menu", Where::Menu)] {
            if id == name {
                if let Err(e) = sys::set(w, !sys::has(w), &self.own) {
                    self.say(format!("The shortcut couldn't be changed: {e}"), true);
                }
                return;
            }
        }
        if let Some(t) = self.things.iter_mut().find(|t| t.id == id) {
            t.goes = !t.goes;
            return;
        }
        let Some((_, _, _, values)) = self.settings().into_iter().find(|s| s.0 == id) else { return };
        let now = self.setting(id);
        let k = values.iter().position(|v| v.0.eq_ignore_ascii_case(&now)).map_or(0, |k| (k as i32 + by).rem_euclid(values.len() as i32)) as usize;
        match id {
            // (Custom isn't one to choose: past it.)
            "preset" => {
                let k = if k == 0 { if by < 0 { values.len() - 1 } else { 1 } } else { k };
                presets::sets(&values[k].0).into_iter().for_each(|(k, v)| self.file.set(k, &v));
            }
            _ => self.file.set(id, &values[k].0),
        }
        self.write();
    }
    fn press(&mut self, id: &str, work: &Work) -> Option<Act> {
        let stamp = saves::utc_stamp(SystemTime::now());
        match id {
            "play" | "safe" => {
                work.stop();
                (self.note, self.wrong) = Default::default();
                work.play(self.sotc.clone(), id == "safe");
                return Some(Act::Play);
            }
            "quit" => return Some(Act::Quit),
            "no" => return self.back(),
            "home" => {
                self.before.clear();
                self.at = At::Home;
                self.open();
            }
            "game" => self.go(At::Game),
            "display" => self.go(At::Display),
            "saves" => {
                self.gather();
                self.go(At::Saves);
            }
            "help" => self.go(At::Help),
            "next" => {
                let s = self.step? + 1;
                (self.note, self.wrong) = Default::default();
                if s < STEPS.len() {
                    self.begin(s, work);
                } else {
                    self.step = None;
                    self.at = At::Home;
                    if !self.there {
                        self.write();
                    }
                }
                self.open();
            }
            "folder" => {
                self.asked = Asked::Game;
                return Some(Act::Folder(Some(self.game.clone()).filter(|d| d.is_dir())));
            }
            "whole" => {
                if self.checking.is_some() {
                    work.stop();
                } else {
                    self.look(work, true);
                }
            }
            "measure" if !self.measuring => {
                self.measuring = true;
                work.measure(self.sotc.clone());
            }
            "backup" => {
                let (s, b) = self.dirs();
                match saves::back_up(&s, &b, &stamp) {
                    Ok(_) => self.say("All saves are backed up.", false),
                    Err(e) => self.say(format!("Nothing was backed up: {e}."), true),
                }
                self.gather();
            }
            "backups" => self.go(At::Backups),
            "import" => {
                self.asked = Asked::Import;
                return Some(Act::Folder(None));
            }
            "opensaves" => {
                let d = self.dirs().0;
                let _ = std::fs::create_dir_all(&d);
                return Some(Act::Open(d));
            }
            "restore" => {
                let At::Restore(i) = self.at else { return None };
                let (s, b) = self.dirs();
                let r = self.backups.get(i).map(|x| saves::restore(x, &s, &b, &stamp));
                self.before.pop();
                self.back();
                match r {
                    Some(Ok(_)) => self.say("The backup is back. What it replaced is among the backups.", false),
                    Some(Err(e)) => self.say(format!("It didn't come back whole: {e}. What was there before is among the backups."), true),
                    None => {}
                }
                self.gather();
            }
            "bring" => {
                let At::Import(l) = self.at.clone() else { return None };
                let (s, b) = self.dirs();
                let r = saves::bring(&l, "import", &s, &b, &stamp);
                self.back();
                match r {
                    Ok(1) => self.say("One save was imported.", false),
                    Ok(n) => self.say(format!("{n} saves were imported."), false),
                    Err(e) => self.say(format!("They weren't all imported: {e}. What was there before is among the backups."), true),
                }
                self.gather();
            }
            "reset" => self.go(At::Reset),
            "resetnow" => {
                let mut bad = None;
                for f in [self.paths.settings_file(), self.paths.input_file()] {
                    if f.is_file() {
                        let to = PathBuf::from(format!("{}.bak", f.display()));
                        let _ = std::fs::remove_file(&to);
                        bad = std::fs::rename(&f, &to).err().or(bad);
                    }
                }
                // (What isn't a matter of taste stays: where the game and the saves are.)
                let kept = [("game_dir", self.get("game_dir")), ("save_dir", self.get("save_dir")), ("language", self.get("language"))];
                self.file = KvFile::parse(sotc_config::settings::TEMPLATE);
                kept.iter().for_each(|(k, v)| self.file.set(k, v));
                self.back();
                self.measuring = true;
                work.measure(self.sotc.clone());
                match bad {
                    None => self.say("The settings are as they come, chosen for this PC.", false),
                    Some(e) => self.say(format!("Not all of them could be reset: {e}."), true),
                }
            }
            "logs" => {
                let d = self.paths.logs();
                let _ = std::fs::create_dir_all(&d);
                return Some(Act::Open(d));
            }
            "lastlog" => {
                let d = self.paths.logs();
                let last = std::fs::read_dir(&d).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.join("sotc.log").is_file()).max();
                return Some(Act::Open(last.unwrap_or(d)));
            }
            "remove" => {
                self.things = self.things();
                self.go(At::Remove);
            }
            "removing" => self.go(At::RemoveNow),
            "removenow" => {
                let mut bad = Vec::new();
                for t in self.things.iter().filter(|t| t.goes) {
                    for p in &t.paths {
                        let r = if p.is_dir() { std::fs::remove_dir_all(p) } else if p.exists() { std::fs::remove_file(p) } else { Ok(()) };
                        if let Err(e) = r {
                            bad.push(format!("{} ({e})", p.display()));
                        }
                    }
                }
                // (The folders themselves, where nothing is left in them.)
                for d in [&self.paths.user, &self.paths.cache] {
                    let _ = std::fs::remove_dir(d);
                }
                self.before.clear();
                self.at = At::Removed;
                self.open();
                if bad.is_empty() { self.say("What you chose is gone.", false) } else { self.say(format!("Some of it couldn't be removed: {}.", bad.join(", ")), true) }
            }
            "openown" => return self.own.parent().map(|d| Act::Open(d.to_path_buf())),
            _ => {
                if let Some(i) = id.strip_prefix("back").and_then(|n| n.parse().ok()).filter(|i| *i < self.backups.len()) {
                    self.go(At::Restore(i));
                }
            }
        }
        None
    }
    /// What the port has put on this PC.
    fn things(&self) -> Vec<Thing> {
        let (saves, backups) = self.dirs();
        let p = &self.paths;
        let short: Vec<PathBuf> = [Where::Desktop, Where::Menu].into_iter().filter(|w| sys::has(*w)).filter_map(sys::place).collect();
        let mut files: Vec<PathBuf> = [p.settings_file(), p.input_file()].into_iter().flat_map(|f| [PathBuf::from(format!("{}.bak", f.display())), f]).collect();
        files.retain(|f| f.exists());
        let thing = |id, label, help: String, paths: Vec<PathBuf>, goes| Thing { id, label, help, bytes: paths.iter().map(|p| weigh(p)).sum(), paths, goes };
        let mut l = vec![
            thing("t_made", "Prepared Files and Logs", format!("What the game makes again when it is needed. In {}.", p.cache.display()), p.made(), true),
            thing("t_set", "Settings and Keys", format!("In {}.", p.user.display()), files, true),
            thing("t_short", "Shortcuts", "On the desktop and in the menu.".into(), short, true),
            thing("t_pics", "Screenshots", format!("The pictures you took. In {}.", p.screenshots().display()), vec![p.screenshots()], false),
            thing("t_saves", "Saves, Backups and Achievements", format!("Everything you have played. In {} and {}.", saves.display(), backups.display()), vec![saves, backups], false),
        ];
        l.iter_mut().for_each(|t| t.goes &= t.bytes > 0);
        l
    }

    // --- What the work came to ---------------------------------------------------------------------------------------------------

    pub fn told(&mut self, t: Told, work: &Work) -> Option<Act> {
        match t {
            Told::SoFar(p) => self.checking = self.checking.map(|_| p),
            Told::Checked { dir, parts, whole } => {
                if dir != self.game {
                    return None;
                }
                self.looking = false;
                let read = self.checking.take().is_some();
                if read && !whole {
                    // (Ended before it was through: what was known before still holds.)
                    self.say("Reading was stopped.", false);
                    return None;
                }
                (self.parts, self.whole) = (parts, whole);
                if whole {
                    let bad = self.parts.iter().filter(|p| p.state == Whole::Wrong).count();
                    if bad == 0 { self.say("Every byte is as it should be.", false) } else { self.say(format!("{bad} of them aren't as they should be. Copy them from your dump again."), true) }
                }
            }
            Told::Measured(r) => {
                self.measuring = false;
                match r {
                    Ok((set, about)) => {
                        let game = self.get("game_dir");
                        if !self.there {
                            let text = sotc_config::auto::first_file(set.iter().map(|(k, v)| (k.as_str(), v.as_str())), &about);
                            self.file = KvFile::parse(&text);
                            if !game.is_empty() {
                                self.file.set("game_dir", &game);
                            }
                            if let Some(l) = sys::language() {
                                self.file.set("language", l);
                            }
                        } else {
                            set.iter().for_each(|(k, v)| self.file.set(k, v));
                        }
                        self.about = about;
                        self.write();
                    }
                    Err(e) => self.say(e, true),
                }
            }
            Told::Ended(code) => {
                self.gather();
                if code == exit::FINE {
                    return Some(Act::Quit);
                }
                self.before.clear();
                self.step = None;
                self.at = At::Stopped(code);
                (self.note, self.wrong) = Default::default();
                self.look(work, false);
                self.open();
            }
            Told::Folder(None) => {}
            Told::Folder(Some(d)) => match self.asked {
                Asked::Game => {
                    (self.note, self.wrong) = Default::default();
                    match game::find(&d) {
                        Some(g) => {
                            self.game = g;
                            self.parts.clear();
                            self.whole = false;
                            self.file.set("game_dir", &self.game.display().to_string());
                            if self.there {
                                self.write();
                            }
                            self.look(work, false);
                            // (On to the row that goes on.)
                            let p = self.page();
                            self.book.row = p.rows.iter().position(|r| r.id == "next").unwrap_or(0);
                        }
                        None => self.say(format!("There is no game in {}: neither it nor a folder in it has an eboot.bin.", d.display()), true),
                    }
                }
                Asked::Import => {
                    let (l, notes) = saves::find(&d);
                    if l.is_empty() {
                        self.say(format!("There is no save of this game in {}. {}", d.display(), notes.join(" ")), true);
                    } else {
                        self.go(At::Import(l));
                    }
                }
            },
        }
        None
    }
}

fn stopped(code: u32) -> String {
    if code == NOT_THERE {
        return "The game's program (sotc) isn't beside this one. Unzip the whole download into one folder.".into();
    }
    let (what, todo) = exit::says(code);
    format!("{what} {todo}")
}
/// A save as a row.
fn saved(id: &str, s: &Save) -> Row {
    let label = if s.is_profile() { "Settings and what is unlocked".to_string() } else if s.place.is_empty() { s.name.clone() } else { s.place.clone() };
    press(id, &label, if s.is_profile() { "The game's own profile.".to_string() } else { format!("{}\n{}", s.detail, when(s.time)) }, &shortly(s.time))
}
/// Several saves in words.
fn told_of(l: &[Save]) -> String {
    let mut t: Vec<String> = l.iter().filter(|s| !s.is_profile()).map(|s| format!("{}\n{}", if s.place.is_empty() { &s.name } else { &s.place }, when(s.time))).collect();
    if l.iter().any(|s| s.is_profile()) {
        t.push("The game's profile (its settings, what is unlocked)".into());
    }
    t.join("\n")
}
