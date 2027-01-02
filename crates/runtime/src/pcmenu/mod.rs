//! The PC settings menu inside the title's own Settings (docs/PC-SETTINGS.md): the
//! title's UI scene and string tables, rewritten on the player's machine from the
//! player's files when the title opens its archives (`hle::kernel::vpak`), and the
//! title's Settings machinery extended to the port's options (`hooks`).
//! `SOTC_PCMENU=0` leaves the title's files and code as they are.
//!
//! The rows are the port's settings as `sotc_config::table` has them, for the launcher too: their names, help, values and pages, those of another port
//! port. Each text goes into the title's string tables under a key of the menu's own, in the table's language (`sotc_config::words`); On and Off are the title's
//! own. A change is saved at once and applied while the game runs. A row that does nothing as things are is grey, can't be changed, and its help says why
//! (`table::idle`): its texts are looked up under other keys then (`REDIRECTS`), where they stand in grey.

pub mod fetch;
pub mod fonts;
pub mod hooks;
pub mod oodle;
pub mod pointer;
pub mod saves;
pub mod scene;

use crate::hle::kernel::vpak;
use parking_lot::Mutex;
use sotc_config::kv::KvFile;
use sotc_config::table;
use sotc_config::words;
use std::sync::OnceLock;

/// The title's UI string tables (`text/common/_cmn/ui.<lang>.ctxt`, pakN).
pub const LANGUAGES: [&str; 23] = [
    "ar", "da", "de", "en-gb", "en", "es-419", "es", "fi", "fr", "it", "ja", "ko", "nl", "no", "pl", "pt-br", "pt", "ru", "sv", "th", "tr", "zh-mo",
    "zh",
];

const OPTIONS_SCENE: &str = "scripts/shadow/ui/_cmn/options.cgpr";
const MAIN_SCENE: &str = "scripts/shadow/ui/_cmn/mainmenu.cgpr";
/// What is shown before the first game: language, the first settings, brightness.
const BOOT_SCENE: &str = "scripts/shadow/ui/_cmn/uiboot.cgpr";
/// The PS4 Pro's choice between 60 pictures a second and a finer picture ("Graphics Mode"): here the resolution and the frame rate have rows of their own, and it does nothing.
const PRO_ROW: &str = "PS4ProMode";
/// The main menu's last entry, which ends the program: the words are the pause menu's own ("Quit Game", in every language).
const QUIT: &str = "quit_game";
const QUIT_LABEL: &str = "UI_RETURN_TO_TITLE_MENU";

pub enum Kind {
    /// Left/right through values: (the setting's value, its text's key).
    Choice(Vec<(String, String)>),
    /// Opens a page (index into `Menu::pages`).
    Page(usize),
    /// A button doing something (`saves::action`).
    Action,
}

/// Where a row's value lives.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Store {
    Settings,
    /// input.txt (the mouse's settings).
    Input,
    /// A control's binding (index into `bindings::CONTROLS`): value 0 shows its
    /// key, value 1 waits for a new one (`capture_input`).
    Binding(usize),
    /// The same of a controller's buttons (`capture_pad`).
    PadBinding(usize),
    /// A trophy's state (read-only: 0 locked, 1 unlocked; `achievements`).
    Trophy(u32),
}

pub struct Row {
    /// The settings.txt or input.txt key (rows that open a page: the page's
    /// name; binding rows: the control's name).
    pub id: String,
    pub label: String,
    pub tooltip: Option<String>,
    pub kind: Kind,
    pub store: Store,
    /// The keys of its label and its values in grey, for one that may do nothing.
    pub grey: Option<(String, Vec<String>)>,
}

pub struct Page {
    /// The scene object's name, which the page opens by.
    pub name: String,
    pub title: String,
    pub rows: Vec<usize>,
}

pub struct Menu {
    /// The settings as they are now, by their keys in settings.txt.
    now: Mutex<KvFile>,
    pub rows: Vec<Row>,
    pub pages: Vec<Page>,
    /// The menu's strings (key, English text; `words` has the other languages).
    pub strings: Vec<(String, String)>,
    values: Mutex<Vec<u32>>,
    /// Each input's text key, by its input.txt name.
    input_keys: std::collections::HashMap<String, String>,
    /// Hidden trophies' rows: (trophy, label key, tooltip key); each key's
    /// shown text under the same key + `_SHOWN`.
    hidden: Vec<(u32, String, String)>,
    /// How many trophies there are: how many are earned is said under
    /// `EARNED` + `_<number>` for each number.
    trophies: usize,
    /// What this PC offers, as the rows have it.
    here: Mutex<table::Here>,
}

/// The key of the text on the trophies' entry: "3 of 38 trophies earned."
const EARNED: &str = "PC_T_TROPHIES";

/// String keys the title's text lookup answers with another key's text
/// (`hooks`: its entry compares the key hash with each pair's first and
/// takes the second): how many trophies are earned; a hidden trophy's label
/// and tooltip, the hidden text's key while hidden, its shown text's once
/// unlocked or with `hidden_trophies = show`; the label and help of a row that
/// does nothing now. [count, (from, to)...].
pub static REDIRECTS: [std::sync::atomic::AtomicU32; 1 + 2 * MAX_REDIRECTS] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 + 2 * MAX_REDIRECTS];
pub const MAX_REDIRECTS: usize = 128;

/// `hidden_trophies` as the menu last set it.
static SHOW_HIDDEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What stands in front of a text's grey twin in the menu's strings, for `said`; how the title's own texts have a colour in them (light, not what a screen is told: 60 is a middle grey, as its own
/// hints that do nothing).
const IN_GREY: char = '\u{1}';
const GREY: &str = "#c60:60:60:255:1#";
/// The key of a reason's text.
fn reason_key(why: &str) -> String {
    format!("PC_I_{:08X}", bpdata::ctxt::fnv1a(why))
}

/// How many are earned, the hidden rows' texts and those of the rows that do nothing now, for the trophies unlocked and the settings as they are: after an unlock, a
/// change of a setting, as a page opens, and once at the start.
pub fn texts_changed() {
    use std::sync::atomic::Ordering;
    let Some(m) = menu() else { return };
    let unlocked = crate::hle::libs::online::trophies_unlocked();
    let show = SHOW_HIDDEN.load(Ordering::Relaxed);
    let mut l = vec![(EARNED.to_string(), format!("{EARNED}_{}", earned(&unlocked, m.trophies)))];
    for r in &m.rows {
        if let (Some((label, _)), Some(why)) = (&r.grey, idle(m, r)) {
            l.push((r.label.clone(), label.clone()));
            l.extend(r.tooltip.clone().map(|t| (t, reason_key(why))));
        }
    }
    for (id, label, tip) in &m.hidden {
        let open = show || unlocked.contains(&(*id as i32));
        l.extend([label, tip].map(|key| (key.clone(), if open { format!("{key}_SHOWN") } else { key.clone() })));
    }
    l.truncate(MAX_REDIRECTS);
    // (The title's threads look meanwhile: fewer pairs first, then what they are.)
    static WRITING: Mutex<()> = Mutex::new(());
    let _alone = WRITING.lock();
    REDIRECTS[0].store(0, Ordering::Release);
    for (n, (from, to)) in l.iter().enumerate() {
        REDIRECTS[1 + 2 * n].store(bpdata::ctxt::fnv1a(from), Ordering::Relaxed);
        REDIRECTS[2 + 2 * n].store(bpdata::ctxt::fnv1a(to), Ordering::Release);
    }
    REDIRECTS[0].store(l.len() as u32, Ordering::Release);
}
/// Why a row does nothing now; None: it counts.
fn idle(m: &Menu, r: &Row) -> Option<&'static str> {
    r.grey.as_ref()?;
    let now = m.now.lock();
    table::idle(&r.id, |k| now.get(k).map(str::to_string), &m.here.lock())
}
/// How many of so many trophies are among those unlocked.
fn earned(unlocked: &[i32], all: usize) -> usize {
    crate::achievements::set().trophies.iter().filter(|t| unlocked.contains(&(t.id as i32))).count().min(all)
}

static MENU: OnceLock<Menu> = OnceLock::new();

fn menu() -> Option<&'static Menu> {
    MENU.get()
}

/// The Settings list's entry opens the first page.
const ENTRY_LABEL: &str = "PC_O_ENTRY";

struct Builder {
    rows: Vec<Row>,
    strings: Vec<(String, String)>,
    /// settings.txt's and input.txt's values as they are.
    files: [KvFile; 2],
    values: Vec<u32>,
}

/// The title's own words for these two.
fn own_text(t: &str) -> Option<&'static str> {
    match t {
        "On" => Some("UI_TOGGLE_ON"),
        "Off" => Some("UI_TOGGLE_OFF"),
        _ => None,
    }
}

impl Builder {
    fn text(&mut self, key: String, text: &str) -> String {
        if !self.strings.iter().any(|s| s.0 == key) {
            self.strings.push((key.clone(), text.to_string()));
        }
        key
    }
    fn push(&mut self, id: String, label: String, tooltip: Option<String>, kind: Kind, store: Store, value: u32) -> usize {
        self.rows.push(Row { id, label, tooltip, kind, store, grey: None });
        self.values.push(value);
        self.rows.len() - 1
    }

    /// A row left and right go through: values (the setting's, the text shown), and which it is at.
    fn choice(&mut self, id: &str, label: &str, tooltip: Option<&str>, values: &[(String, String)], at: u32, store: Store) -> usize {
        let up = id.to_ascii_uppercase();
        let label = self.text(format!("PC_O_{up}"), label);
        let tooltip = tooltip.map(|t| self.text(format!("PC_T_{up}"), t));
        let l = values.iter().enumerate().map(|(i, (v, t))| (v.clone(), own_text(t).map_or_else(|| self.text(format!("PC_V_{up}_{i}"), t), str::to_string))).collect();
        self.push(id.into(), label, tooltip, Kind::Choice(l), store, at)
    }

    /// The row of a setting of the table's.
    fn setting(&mut self, key: &str, here: &table::Here) -> usize {
        let d = table::def(key).expect("a setting of the table");
        let now = table::now(key, |k| self.files[d.input as usize].get(k).map(str::to_string));
        // (The preset's row is named "Custom" as soon as one of its settings is changed alone: the name has to be there.)
        let v = table::values(key, here, if key == table::PRESET { table::CUSTOM } else { &now });
        let at = table::index(&v, &now).unwrap_or(0) as u32;
        let row = self.choice(key, d.label, Some(d.help), &v, at, if d.input { Store::Input } else { Store::Settings });
        if table::IDLE.contains(&key) {
            let up = key.to_ascii_uppercase();
            let label = self.text(format!("PC_O_{up}_GREY"), &format!("{IN_GREY}{}", d.label));
            let values = v.iter().enumerate().map(|(i, x)| self.text(format!("PC_V_{up}_{i}_GREY"), &format!("{IN_GREY}{}", x.1))).collect();
            self.rows[row].grey = Some((label, values));
        }
        row
    }

    /// A row opening a page.
    fn page_row(&mut self, page: usize, name: &str, label: &str, tooltip: &str) -> usize {
        let up = name.to_ascii_uppercase();
        let (label, tooltip) = (self.text(format!("PC_O_{up}"), label), self.text(format!("PC_T_{up}"), tooltip));
        self.push(name.into(), label, Some(tooltip), Kind::Page(page), Store::Settings, 0)
    }

    /// A button row (`Kind::Action`, its id the action's).
    fn action(&mut self, id: &str, label: &str, tooltip: &str) -> usize {
        let up = id.to_ascii_uppercase();
        let (label, tooltip) = (self.text(format!("PC_O_{up}"), label), self.text(format!("PC_T_{up}"), tooltip));
        self.push(id.into(), label, Some(tooltip), Kind::Action, Store::Settings, 0)
    }

    /// A control's row: a key (`pad`: a controller's button), which is waited for once left or right is pressed.
    fn binding(&mut self, ci: usize, pad: bool) -> usize {
        let c = &sotc_config::bindings::CONTROLS[ci];
        let label = self.text(format!("PC_O_BIND_{}", c.name.to_ascii_uppercase()), c.label);
        let (id, tip, wait) = if pad { (format!("pad.{}", c.name), "PC_T_PADBIND", "PC_V_PADCAPTURE") } else { (c.name.to_string(), "PC_T_BIND", "PC_V_CAPTURE") };
        let l = vec![(String::new(), String::new()), ("capture".to_string(), wait.to_string())];
        self.push(id, label, Some(tip.into()), Kind::Choice(l), if pad { Store::PadBinding(ci) } else { Store::Binding(ci) }, 0)
    }
}

/// What this PC offers, for the rows' values (the launcher gets it from here too).
pub fn here() -> table::Here {
    let can = |a| crate::upscale::available(crate::upscale::Method::from_setting(a));
    use sotc_config::settings::Upscaling as A;
    for why in [A::Dlss, A::Fsr, A::Xess].into_iter().filter_map(|a| can(a).err()) {
        crate::info!("PC menu: upscaling: {why}");
    }
    table::Here {
        monitors: crate::window::monitors(),
        sizes: crate::window::screen_sizes(),
        rates: crate::window::screen_rates(),
        screen: crate::window::screen_size(),
        hz: crate::window::screen_hz(),
        hdr: Some(crate::window::hdr()),
        // (The game has a page of its own for them.)
        languages: Vec::new(),
        sound: if crate::testrun::no_devices() { Vec::new() } else { crate::audio::device_names() },
        // (NVIDIA's file for it is there; whether it started is another question.)
        dlss: crate::upscale::rtx() && crate::upscale::has_dlss_file(),
        fsr: can(A::Fsr).is_ok(),
        xess: can(A::Xess).is_ok() || crate::upscale::lack(crate::upscale::Method::Xess).is_some(),
        reflex: crate::native::latency::has_reflex(),
        anti_lag: crate::native::latency::has_anti_lag(),
        rtx: crate::upscale::rtx(),
        rays: crate::native::rays::can(),
        known: true,
    }
}

/// Names of this PC's devices that stand in the menu: their letters aren't the port's to choose.
pub fn names() -> Vec<String> {
    let rows = ["PC_V_AUDIO_DEVICE_", "PC_V_MONITOR_"];
    menu().map(|m| m.strings.iter().filter(|s| rows.iter().any(|r| s.0.starts_with(r))).map(|s| s.1.clone()).collect()).unwrap_or_default()
}

/// The pages' names in the scene behind the first one, `PCSettings`: in the order of `table::PAGES`, then the two lists of keys and buttons, the saves and the trophies.
const NAMES: [&str; table::PAGES.len() + 4] = ["PCDisplay", "PCGraphics", "PCEffects", "PCAudio", "PCInterface", "PCControls", "PCKeys", "PCButtons", "PCSaves", "PCTrophies"];
/// Where a page is among all of them.
fn page_at(name: &str) -> usize {
    1 + NAMES.iter().position(|n| *n == name).expect("one of the pages")
}
/// Buttons at the end of the two lists.
const RESET_KEYS: &str = "reset_keys";
const RESET_BUTTONS: &str = "reset_buttons";

fn build() -> Menu {
    let s = crate::config::settings();
    let mut files = [KvFile::parse(""), KvFile::parse("")];
    s.store(&mut files[0]);
    crate::input::bindings().store(&mut files[1]);
    let mut b = Builder { rows: Vec::new(), strings: Vec::new(), files, values: Vec::new() };
    b.text(ENTRY_LABEL.into(), "PC Settings");
    let here = here();
    if let Some(p) = crate::config::try_paths().filter(|_| !crate::testrun::behind()) {
        let _ = sotc_config::kv::write_atomic(&p.this_pc(), here.text().as_bytes());
    }
    // (What a row that does nothing says instead of what it is for.)
    for why in table::REASONS {
        b.text(reason_key(why), why);
    }
    // The first page leads to the others.
    let mut first = Vec::new();
    for (k, p) in table::PAGES.iter().enumerate() {
        first.push(b.page_row(k + 1, &NAMES[k][2..].to_ascii_lowercase(), p.name, p.help));
    }
    first.push(b.page_row(page_at("PCKeys"), "rebind_keys", "Key Bindings", "Choose an action, then press its new key or mouse button."));
    first.push(b.page_row(page_at("PCButtons"), "rebind_buttons", "Controller Buttons", "Choose an action, then press its new controller button."));
    first.push(b.page_row(page_at("PCSaves"), "saves", "Saves", "Save folder, backups and PS4 saves."));
    // (How many are earned changes while playing: a text for each number, `trophies_changed`.)
    let trophies_there = crate::achievements::set().trophies.len();
    let count = |n: usize| format!("{n} of {trophies_there} trophies earned.");
    first.push(b.page_row(page_at("PCTrophies"), "trophies", "Trophies", &count(0)));
    (0..=trophies_there).for_each(|n| drop(b.text(format!("{EARNED}_{n}"), &count(n))));
    let title = b.text("PC_TITLE".into(), "PC Settings");
    let mut pages = vec![Page { name: "PCSettings".into(), title, rows: first }];

    b.text("PC_T_BIND".into(), "Press left or right, then the new key. Esc cancels.");
    b.text("PC_V_CAPTURE".into(), "Press a key");
    b.text("PC_T_PADBIND".into(), "Press left or right, then the new button. Wait to cancel.");
    b.text("PC_V_PADCAPTURE".into(), "Press a button");
    for (k, p) in table::PAGES.iter().enumerate() {
        let rows: Vec<usize> = p.keys.iter().map(|key| b.setting(key, &here)).collect();
        let title = b.text(format!("PC_TITLE_{k}"), p.name);
        pages.push(Page { name: NAMES[k].into(), title, rows });
    }
    // Every input's name as a string (the binding rows show them).
    use sotc_config::bindings::{Input, PAD_INPUTS, input_label, input_name};
    let mut input_keys = std::collections::HashMap::new();
    let mut inputs: Vec<Input> = (1..=254u8).map(Input::Key).collect();
    inputs.extend((0..5).map(Input::Mouse));
    inputs.extend([Input::WheelUp, Input::WheelDown]);
    for i in inputs {
        let name = input_name(i);
        let key = b.text(format!("PC_KEY_{}", name.to_ascii_uppercase()), &input_label(i));
        input_keys.insert(name, key);
    }
    input_keys.insert(String::new(), b.text("PC_KEY_NONE".into(), "-"));
    // (A controller's buttons by what they are called on it: Xbox's, PlayStation's.)
    for &(_, name, xbox, playstation) in PAD_INPUTS {
        for (kind, label) in [("X", xbox), ("P", playstation)] {
            let key = b.text(format!("PC_PAD_{kind}_{}", name.to_ascii_uppercase()), label);
            input_keys.insert(format!("{kind}:{name}"), key);
        }
    }

    // (Both count from the next start: the title holds its profile from its start on.)
    let later = |t: &str| format!("{t} {}", table::RESTART);
    let saves = vec![
        b.action("save_folder", "Save Folder", "Where your saves are kept."),
        b.setting("save_backups", &here),
        b.action("restore", "Restore a Backup", &later("Restores your saves from a backup.")),
        b.action("import_saves", "Import PS4 Save", &later("Choose a decrypted PS4 save.")),
    ];
    let title = b.text("PC_TITLE_SAVES".into(), "Saves");
    pages.push(Page { name: "PCSaves".into(), title, rows: saves });

    // The trophies' page: whether hidden ones show, then a row per trophy, its state read live; a hidden one's name and details come through the text
    // lookup's redirects (`trophies_changed`) once it is unlocked or shown.
    // (Names come with the player's PS4 trophy key, entered in the launcher; without it, from files they decrypted themselves.)
    let mut trophies = vec![];
    if crate::achievements::set().trophies.iter().any(|t| t.name.is_none()) {
        trophies.push(b.action("trophy_names", "Trophy Names", "Choose the folder with your decrypted trophy files."));
    }
    trophies.push(b.setting("hidden_trophies", &here));
    let state = [("locked".to_string(), "Locked".to_string()), ("unlocked".to_string(), "Unlocked".to_string())];
    let mut hidden = Vec::new();
    for t in &crate::achievements::set().trophies {
        let name = t.name.clone().unwrap_or_else(|| format!("Trophy {}", t.id + 1));
        let grade = crate::achievements::grade_name(t.grade);
        // (The player's own files have the details in the language they play in; only the grade is ours.)
        let tip = match &t.detail {
            Some(d) if grade.is_empty() => d.clone(),
            Some(d) => format!("{grade}. {d}"),
            None => "Its name needs your PS4 trophy key.".to_string(),
        };
        let id = format!("trophy_{}", t.id);
        if t.hidden && t.name.is_some() {
            let row = b.choice(&id, "Hidden Trophy", Some("Its name shows once you earn it."), &state, 0, Store::Trophy(t.id));
            let (label, tooltip) = (b.rows[row].label.clone(), b.rows[row].tooltip.clone().unwrap_or_default());
            b.text(format!("{label}_SHOWN"), &name);
            b.text(format!("{tooltip}_SHOWN"), &tip);
            hidden.push((t.id, label, tooltip));
            trophies.push(row);
        } else {
            trophies.push(b.choice(&id, &name, Some(&tip), &state, 0, Store::Trophy(t.id)));
        }
    }
    let title = b.text("PC_TITLE_TROPHIES".into(), "Trophies");
    pages.push(Page { name: "PCTrophies".into(), title, rows: trophies });
    // Every control with its key, and those a controller has a button for.
    let controls = 0..sotc_config::bindings::CONTROLS.len();
    let mut keys: Vec<usize> = controls.clone().map(|c| b.binding(c, false)).collect();
    keys.push(b.action(RESET_KEYS, "Reset Bindings", "Puts all keys and mouse buttons back to default."));
    let title = b.text("PC_TITLE_KEYS".into(), "Key Bindings");
    let keys = Page { name: "PCKeys".into(), title, rows: keys };
    let mut buttons: Vec<usize> = controls.filter(|c| sotc_config::bindings::pad_control(sotc_config::bindings::CONTROLS[*c].control)).map(|c| b.binding(c, true)).collect();
    buttons.push(b.action(RESET_BUTTONS, "Reset Bindings", "Puts all controller buttons back to default."));
    let title = b.text("PC_TITLE_BUTTONS".into(), "Controller Buttons");
    let buttons = Page { name: "PCButtons".into(), title, rows: buttons };
    pages.splice(1 + table::PAGES.len()..1 + table::PAGES.len(), [keys, buttons]);
    debug_assert!(pages[1..].iter().map(|p| p.name.as_str()).eq(NAMES));
    // (In the main menu, not on a page.)
    b.action(QUIT, "Quit Game", "");
    SHOW_HIDDEN.store(s.hidden_trophies, std::sync::atomic::Ordering::Relaxed);
    let [now, _] = b.files;
    Menu { now: Mutex::new(now), rows: b.rows, pages, strings: b.strings, values: Mutex::new(b.values), input_keys, hidden, trophies: trophies_there, here: Mutex::new(here) }
}

/// A text of the menu's in a language, as the game's own texts have it (`words::for_game`): what stands together in one string is said piece by piece.
fn said(language: &str, text: &str) -> String {
    if let Some(t) = text.strip_prefix(IN_GREY) {
        return format!("{GREY}{}", said(language, t));
    }
    let t = in_words(language, text);
    if language == "ar" { words::for_game(&t) } else { t }
}
fn in_words(language: &str, text: &str) -> String {
    if let Some((grade, rest)) = text.split_once(". ").filter(|g| matches!(g.0, "Platinum" | "Gold" | "Silver" | "Bronze")) {
        return format!("{}. {rest}", words::say(language, grade));
    }
    if let Some(what) = text.strip_suffix(table::RESTART).map(str::trim_end).filter(|t| !t.is_empty()) {
        return format!("{} {}", words::say(language, what), words::say(language, table::RESTART));
    }
    words::say(language, text)
}

/// The option ids' hashes in rows (and the pages' events'): CRC-32 of a name in
/// the PC menu's own namespace, so no title hash is taken.
pub fn option_hash(id: &str) -> u32 {
    bpdata::scene::crc32(&format!("pcmenu/option/{id}"))
}

pub fn event_hash(page: &str) -> u32 {
    bpdata::scene::crc32(&format!("pcmenu/page/{page}"))
}

pub fn action_hash(id: &str) -> u32 {
    bpdata::scene::crc32(&format!("pcmenu/action/{id}"))
}

/// The action rows, in event order (after the pages').
fn actions(m: &Menu) -> impl Iterator<Item = &Row> {
    m.rows.iter().filter(|r| matches!(r.kind, Kind::Action))
}

pub fn option_for_hash(h: u32) -> Option<u32> {
    menu()?.rows.iter().position(|r| matches!(r.kind, Kind::Choice(_)) && option_hash(&r.id) == h).map(|i| i as u32)
}

/// Events: the pages', then the action rows'.
pub fn event_for_hash(h: u32) -> Option<u32> {
    let m = menu()?;
    let page = m.pages.iter().position(|p| event_hash(&p.name) == h);
    page.or_else(|| actions(m).position(|r| action_hash(&r.id) == h).map(|i| m.pages.len() + i)).map(|i| i as u32)
}

pub fn value(i: u32) -> u32 {
    let Some(m) = menu() else { return 0 };
    if let Some(Store::Trophy(id)) = m.rows.get(i as usize).map(|r| r.store) {
        return crate::hle::libs::online::trophies_unlocked().contains(&(id as i32)) as u32;
    }
    m.values.lock().get(i as usize).copied().unwrap_or(0)
}

/// Rows showing a state the menu cannot change: a trophy's, or a setting there is one value of on this PC; or one that does nothing now.
pub fn read_only(i: u32) -> bool {
    menu().is_some_and(|m| m.rows.get(i as usize).is_some_and(|r| is_state(r) || idle(m, r).is_some()))
}
fn is_state(r: &Row) -> bool {
    matches!(r.store, Store::Trophy(_)) || matches!(&r.kind, Kind::Choice(v) if v.len() == 1)
}

pub fn count(i: u32) -> u32 {
    match menu().and_then(|m| m.rows.get(i as usize)).map(|r| &r.kind) {
        // (The player's own mix of settings has a name where it is one, but is no step to go to.)
        Some(Kind::Choice(v)) if v.last().is_some_and(|x| x.0 == table::CUSTOM) && value(i) as usize + 1 < v.len() => v.len() as u32 - 1,
        Some(Kind::Choice(v)) => v.len() as u32,
        _ => 0,
    }
}

/// The key of a row's value's text (a binding row's value 0: its control's
/// first input's).
pub fn value_key(i: u32, v: u32) -> Option<&'static str> {
    let m = menu()?;
    let r = m.rows.get(i as usize)?;
    if let (Store::Binding(ci), 0) = (r.store, v) {
        let c = sotc_config::bindings::CONTROLS[ci].control;
        let b = crate::input::bindings();
        let name = b.inputs(c).first().map(|i| sotc_config::bindings::input_name(*i)).unwrap_or_default();
        return m.input_keys.get(&name).map(String::as_str);
    }
    if let (Store::PadBinding(ci), 0) = (r.store, v) {
        let b = crate::input::bindings();
        let kind = if crate::controllers::connected() == Some(crate::controllers::Kind::PlayStation) { "P" } else { "X" };
        let name = b.pad_inputs(sotc_config::bindings::CONTROLS[ci].control).first().map(|i| format!("{kind}:{}", sotc_config::bindings::pad_input_name(*i))).unwrap_or_default();
        return m.input_keys.get(&name).map(String::as_str);
    }
    match &r.kind {
        Kind::Choice(vals) if vals.len() > v as usize => match &r.grey {
            Some((_, grey)) if idle(m, r).is_some() => grey.get(v as usize).map(String::as_str),
            _ => vals.get(v as usize).map(|(_, k)| k.as_str()),
        },
        Kind::Choice(_) => None,
        Kind::Page(_) | Kind::Action => None,
    }
}

/// The binding row waiting for a new input (row index + 1; 0: none).
static CAPTURE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A key or mouse button pressed in the game window (window.rs): taken as the
/// waiting binding row's new input (Escape cancels). True: the input is used up.
pub fn capture_input(input: sotc_config::bindings::Input) -> bool {
    use std::sync::atomic::Ordering;
    let row = CAPTURE.load(Ordering::Relaxed);
    if row == 0 || CAPTURE.compare_exchange(row, 0, Ordering::AcqRel, Ordering::Relaxed).is_err() {
        return false;
    }
    let Some(m) = menu() else { return false };
    let i = row - 1;
    let ci = match m.rows[i].store {
        Store::Binding(ci) => ci,
        // (A key while a controller's button is waited for: only Escape means anything.)
        _ if input != sotc_config::bindings::Input::Key(0x1B) => {
            CAPTURE.store(row, Ordering::Relaxed);
            return false;
        }
        _ => 0,
    };
    m.values.lock()[i] = 0;
    if input == sotc_config::bindings::Input::Key(0x1B) {
        crate::info!("PC menu: binding of {} kept", m.rows[i].id);
        return true;
    }
    let c = sotc_config::bindings::CONTROLS[ci].control;
    let mut b = (*crate::input::bindings()).clone();
    b.unbind_elsewhere(input, c);
    b.set_slot(c, 0, Some(input));
    crate::info!("PC menu: {} bound to {}", m.rows[i].id, sotc_config::bindings::input_name(input));
    crate::input::set_bindings(b);
    true
}

/// A button newly pressed on a controller: the waiting row's new one. True: it is used up.
pub fn capture_pad(input: sotc_config::bindings::PadInput) -> bool {
    use std::sync::atomic::Ordering;
    let row = CAPTURE.load(Ordering::Relaxed);
    let Some(m) = menu().filter(|_| row != 0) else { return false };
    let Store::PadBinding(ci) = m.rows[row - 1].store else { return false };
    if CAPTURE.compare_exchange(row, 0, Ordering::AcqRel, Ordering::Relaxed).is_err() {
        return false;
    }
    m.values.lock()[row - 1] = 0;
    let mut b = (*crate::input::bindings()).clone();
    b.set_pad(sotc_config::bindings::CONTROLS[ci].control, Some(input));
    crate::info!("PC menu: {} on the controller: {}", m.rows[row - 1].id, sotc_config::bindings::pad_input_name(input));
    crate::input::set_bindings(b);
    true
}

/// A controller's button waited for in vain (`apply`): the row is as it was.
fn capture_ends(row: usize, turn: u32) {
    use std::sync::atomic::Ordering;
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(10));
        let Some(m) = menu() else { return };
        if TURN.load(Ordering::Relaxed) == turn && CAPTURE.compare_exchange(row, 0, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            m.values.lock()[row - 1] = 0;
            crate::info!("PC menu: {} kept", m.rows[row - 1].id);
        }
    });
}
/// Counts the times a new input was waited for.
static TURN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// An event: a page's NUL-terminated name, or 0 (an action row's, done here).
pub fn event(ev: u32) -> u64 {
    static NAMES: OnceLock<Vec<std::ffi::CString>> = OnceLock::new();
    let Some(m) = menu() else { return 0 };
    let names = NAMES.get_or_init(|| m.pages.iter().map(|p| std::ffi::CString::new(p.name.as_str()).unwrap()).collect());
    if let Some(n) = names.get(ev as usize) {
        // (Another screen, or its HDR switched, since the last one was open.)
        {
            let mut h = m.here.lock();
            (h.hdr, h.screen) = (Some(crate::window::hdr()), crate::window::screen_size());
        }
        texts_changed();
        return n.as_ptr() as u64;
    }
    if let Some(r) = actions(m).nth(ev as usize - m.pages.len()) {
        crate::info!("PC menu: {}", r.id);
        match r.id.as_str() {
            QUIT => quit(),
            RESET_KEYS | RESET_BUTTONS => reset(r.id == RESET_BUTTONS),
            id => saves::action(id),
        }
    }
    0
}

/// All keys, or all of a controller's buttons, as they come. (The rows read them from there.)
fn reset(buttons: bool) {
    let (mut b, d) = ((*crate::input::bindings()).clone(), sotc_config::bindings::Bindings::default());
    if buttons { b.pad = d.pad } else { b.map = d.map }
    crate::input::set_bindings(b);
}

/// A row's new value (the title's SetValue on its UI thread, or its apply on
/// the game update thread): saved, and applied where it takes effect at once.
pub fn apply(i: u32, v: u32) {
    let Some(m) = menu() else { return };
    let Some(r) = m.rows.get(i as usize) else { return };
    let Kind::Choice(vals) = &r.kind else { return };
    let Some((setting, _)) = vals.get(v as usize) else {
        crate::warn!("PC menu: {}: no value {v}", r.id);
        return;
    };
    // (A trophy's state is the game's to change.)
    if matches!(r.store, Store::Trophy(_)) || idle(m, r).is_some() {
        return;
    }
    let old = m.values.lock()[i as usize];
    if old == v {
        return;
    }
    // (NVIDIA's file for DLSS isn't there: whoever comes to it is asked whether to fetch it, and it is chosen once it is. Or an upscaler didn't start: whether the next start shall try it again. Whoever
    // doesn't want that now goes on past it.)
    let mut v = v;
    if r.id == "upscaling"
        && let Some(m) = sotc_config::settings::Upscaling::ALL.iter().find(|a| a.key() == setting).map(|a| crate::upscale::Method::from_setting(*a))
        && crate::upscale::available(m).is_err()
        && !crate::upscale::waits_for_next(m)
    {
        if fetch::asks(m) {
            return;
        }
        let on = v as i64 + if v == old + 1 || v == 0 { 1 } else { -1 };
        v = on.rem_euclid(vals.len() as i64) as u32;
    }
    let setting = &vals[v as usize].0;
    m.values.lock()[i as usize] = v;
    match r.store {
        Store::Binding(_) | Store::PadBinding(_) => {
            use std::sync::atomic::Ordering;
            if v == 1 {
                let turn = TURN.fetch_add(1, Ordering::Relaxed) + 1;
                CAPTURE.store(i as usize + 1, Ordering::Relaxed);
                crate::info!("PC menu: {}: waiting for a {}", r.id, if matches!(r.store, Store::Binding(_)) { "key" } else { "controller's button" });
                if matches!(r.store, Store::PadBinding(_)) {
                    capture_ends(i as usize + 1, turn);
                }
            } else {
                let _ = CAPTURE.compare_exchange(i as usize + 1, 0, Ordering::AcqRel, Ordering::Relaxed);
            }
            return;
        }
        Store::Input => {
            let (b, errs) = sotc_config::bindings::Bindings::parse(&format!("{} = {setting}", r.id), Some(&crate::input::bindings()));
            if !errs.is_empty() {
                crate::warn!("PC menu: {}: {errs:?}", r.id);
                return;
            }
            crate::info!("PC menu: {} = {setting} (input.txt)", r.id);
            crate::input::set_bindings(b);
            return;
        }
        Store::Settings => {}
        Store::Trophy(_) => return,
    }
    crate::info!("PC menu: {} = {setting}", r.id);
    for (key, value) in table::sets(&r.id, setting) {
        change(m, key, &value);
    }
}

/// For test runs (control `set <setting> <value>`): as if the player chose it in the menu, and on the game's thread that would do it (`orders`): some of it goes through the game's own console, which
/// crashes on any other.
pub fn set(id: &str, setting: &str) -> Result<(), String> {
    if menu().is_none() || table::def(id).is_none() {
        return Err(format!("the menus aren't there yet, or no setting is called {id}"));
    }
    ORDERS.lock().push((id.to_string(), setting.to_string()));
    ORDERED.store(true, std::sync::atomic::Ordering::Release);
    Ok(())
}
static ORDERS: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());
static ORDERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Called in every frame where the game steps its objects or a menu.
pub fn orders() {
    use std::sync::atomic::Ordering;
    if !ORDERED.load(Ordering::Acquire) || crate::log::thread_name() != "Shadow Game Update" {
        return;
    }
    ORDERED.store(false, Ordering::Release);
    for (id, setting) in std::mem::take(&mut *ORDERS.lock()) {
        if let Err(e) = ordered(&id, &setting) {
            crate::warn!("PC menu: {id} = {setting}: {e}");
        }
    }
}
fn ordered(id: &str, setting: &str) -> Result<(), String> {
    let m = menu().ok_or("the menus aren't there yet")?;
    let d = table::def(id).ok_or(format!("no setting is called {id}"))?;
    if d.input {
        let (b, errs) = sotc_config::bindings::Bindings::parse(&format!("{id} = {setting}"), Some(&crate::input::bindings()));
        if !errs.is_empty() {
            return Err(format!("{errs:?}"));
        }
        crate::input::set_bindings(b);
        return Ok(());
    }
    crate::info!("PC menu: {id} = {setting}");
    for (key, value) in table::sets(id, setting) {
        change(m, key, &value);
    }
    Ok(())
}

/// A setting that is the game's own as well, changed there: written, and known from now on.
pub fn keep(key: &str, setting: &str) {
    if let Some(m) = menu() {
        let mut now = m.now.lock();
        now.set(key, setting);
        crate::config::set_now(crate::config::Settings::parse(&now.text()).0);
    }
    crate::config::persist(key, setting);
}

/// One setting of settings.txt gets another value: written, put into effect, and shown by every row it belongs to.
fn change(m: &Menu, key: &str, setting: &str) {
    {
        let mut now = m.now.lock();
        now.set(key, setting);
        crate::config::set_now(crate::config::Settings::parse(&now.text()).0);
    }
    crate::config::persist(key, setting);
    let rows: Vec<(usize, u32)> = {
        let now = m.now.lock();
        let at = |id: &str| table::now(id, |k| now.get(k).map(str::to_string));
        let of = |r: &Row| match &r.kind {
            Kind::Choice(v) if r.store == Store::Settings && table::def(&r.id).is_some_and(|d| !d.input) => table::index(v, &at(&r.id)).map(|k| k as u32),
            _ => None,
        };
        m.rows.iter().enumerate().filter_map(|(i, r)| Some((i, of(r)?))).collect()
    };
    {
        let mut values = m.values.lock();
        rows.into_iter().for_each(|(i, k)| values[i] = k);
    }
    let on = setting == "on";
    // (Depth of field: `r_dofEnable` leaves the title's ApplyDOF pass as it is,
    // run 20261101-165346; its override with zero amounts takes the blur
    // out. Motion blur and bloom: their passes go, the same run.)
    let con: Vec<String> = match key {
        "motion_blur" => vec![format!("r_motionBlurEnable {}", on as u32)],
        "film_grain" => vec![format!("filmGrain_enable {}", on as u32)],
        "depth_of_field" if on => vec!["r_dofEnable 1".into(), "r_dofOverrideEnable 0".into()],
        "depth_of_field" => vec!["r_dofEnable 0".into(), "r_dofNearAmount 0".into(), "r_dofFarAmount 0".into(), "r_dofOverrideEnable 1".into()],
        "bloom" => vec![format!("r_bloomEnable {}", on as u32)],
        "vignette" => vec![format!("r_vignetteEnable {}", on as u32)],
        // (Both levels' variables: the other as it is.)
        "detail" => crate::quality::commands(crate::quality::detail(setting), crate::quality::parse(&setting_of(m, "shadows"))),
        "shadows" => crate::quality::commands(crate::quality::detail(&setting_of(m, "detail")), crate::quality::parse(setting)),
        _ => Vec::new(),
    };
    for c in con {
        match crate::devcon::run_now(&c) {
            Ok(r) => crate::info!("PC menu: '{c}' returned {r}"),
            Err(e) => crate::warn!("PC menu: '{c}': {e}"),
        }
    }
    live(m, key, setting);
    texts_changed();
}

/// Another setting as it is now.
fn setting_of(m: &Menu, key: &str) -> String {
    m.now.lock().get(key).unwrap_or_default().to_string()
}

/// Settings the port applies while the game runs.
fn live(_: &Menu, id: &str, setting: &str) {
    use crate::config::{Filter, Scaling, VSync};
    match id {
        "frame_limit" => crate::config::set_frame_limit(match setting {
            "none" => crate::config::FrameLimit::None,
            "display" => crate::config::FrameLimit::Display,
            v => v.parse().ok().filter(|n| (20..=1000).contains(n)).map_or(crate::config::FrameLimit::Display, crate::config::FrameLimit::Fps),
        }),
        "perf_overlay" => crate::overlay::set(sotc_config::settings::Overlay::parse(setting).unwrap_or(sotc_config::settings::Overlay::Off)),
        "in_between_frames" => crate::native::in_between(sotc_config::settings::Between::parse(setting).unwrap_or(sotc_config::settings::Between::Auto)),
        "vsync" => {
            crate::config::set_vsync(match setting {
                "off" => VSync::Off,
                "fast" => VSync::Fast,
                _ => VSync::On,
            });
            // (The swapchain is made again with the new present mode.)
            crate::window::resized("V-Sync");
        }
        "scaling" => crate::config::set_scaling(if setting == "stretch" { Scaling::Stretch } else { Scaling::Fit }),
        "filter" => crate::config::set_filter(match setting {
            "sharp" => Filter::Sharp,
            "smooth" => Filter::Smooth,
            _ => Filter::Bicubic,
        }),
        "save_backups" => crate::hle::libs::savedata::set_backups(setting.parse().unwrap_or(0)),
        "hidden_trophies" => {
            SHOW_HIDDEN.store(setting == "show", std::sync::atomic::Ordering::Relaxed);
        }
        "audio_channels" => crate::audio::set_channels(match setting {
            "stereo" => sotc_config::settings::AudioChannels::Stereo,
            "5.1" => sotc_config::settings::AudioChannels::Six,
            "7.1" => sotc_config::settings::AudioChannels::Surround,
            _ => sotc_config::settings::AudioChannels::Auto,
        }),
        "audio_device" => crate::audio::set_device(setting),
        "volume" => crate::audio::set_master(setting.parse().unwrap_or(100)),
        "mute_unfocused" => crate::audio::set_mute_unfocused(setting == "on"),
        "pause_unfocused" => crate::focus::set_pause(setting == "on"),
        "button_prompts" => {
            use sotc_config::settings::ButtonPrompts;
            crate::config::set_button_prompts(match setting {
                "playstation" => ButtonPrompts::Controller,
                "xbox" => ButtonPrompts::Xbox,
                "keyboard" => ButtonPrompts::Keyboard,
                _ => ButtonPrompts::Auto,
            });
            crate::prompts::update();
        }
        "low_latency" => crate::native::latency::set_mode(match setting {
            "on" => sotc_config::settings::LowLatency::On,
            "reflex" => sotc_config::settings::LowLatency::Reflex,
            "boost" => sotc_config::settings::LowLatency::Boost,
            "antilag" => sotc_config::settings::LowLatency::AntiLag,
            _ => sotc_config::settings::LowLatency::Off,
        }),
        "monitor" => crate::window::set_monitor(setting),
        table::LANGUAGE => crate::regions::live(),
        "field_of_view" => crate::fov::set(setting.parse().unwrap_or(sotc_config::settings::FOV)),
        "camera_distance" => crate::native::camera::set_distance(setting.parse().unwrap_or(100)),
        "auto_center_camera" => crate::native::camera::set_centers(setting != "off"),
        "hud_size" | "menu_size" | "edge_distance" | "hud_width" | "cutscene_bars" => crate::native::hud::set(id, setting),
        "foliage" => {
            use sotc_config::settings::{FOLIAGE, Quality, Reach};
            crate::native::patches::set_reach(crate::native::patches::percent(Reach::of(setting, FOLIAGE).unwrap_or(Reach::Step(Quality::Ps4))))
        }
        "foliage_shadows" => crate::native::patches::set_shadows(setting == "pro"),
        "texture_memory" => crate::native::pool::CHOSEN.store(setting.parse().unwrap_or(0), std::sync::atomic::Ordering::Relaxed),
        "ray_traced_shadows" => crate::native::rays::SHADOWS.store(setting == "on", std::sync::atomic::Ordering::Relaxed),
        "ray_traced_occlusion" => crate::native::rays::OCCLUSION.store(setting == "on", std::sync::atomic::Ordering::Relaxed),
        "sharpening" => crate::picture::set_sharpening(setting.parse().unwrap_or(0)),
        "hdr" => crate::picture::set_hdr(Some(setting != "off"), None),
        "hdr_white" => crate::picture::set_hdr(None, Some(setting.parse().unwrap_or(0))),
        "upscaling" => {
            if let Some(&a) = sotc_config::settings::Upscaling::ALL.iter().find(|a| a.key() == setting) {
                crate::upscale::set_method(crate::upscale::Method::from_setting(a));
            }
            // (The scene's size goes by its quality now, or by the render scale.)
            crate::window::sizes_changed();
        }
        "texture_filtering" => {
            let _ = crate::tune::set("aniso", if setting == "game" { "0" } else { setting.trim_end_matches('x') });
            crate::native::texture_filtering(crate::picture::texture_filtering());
        }
        // (The game makes its targets anew at the next frame: `native::targets`.)
        "aspect_ratio" | "render_scale" | "upscaling_quality" | "shadow_maps" => crate::window::sizes_changed(),
        // (A window in a frame gets that size too.)
        "render_resolution" => {
            crate::window::sizes_changed();
            crate::window::set_window_size();
        }
        "window_width" | "window_height" => crate::window::set_window_size(),
        "refresh_rate" => {
            if let Err(e) = crate::window::set_exclusive_rate(setting.parse().unwrap_or(0)) {
                crate::warn!("PC menu: exclusive mode: {e}");
            }
        }
        "display_mode" => {
            let mode = match setting {
                "borderless" => sotc_config::settings::DisplayMode::Borderless,
                "fullscreen" => sotc_config::settings::DisplayMode::Fullscreen,
                _ => sotc_config::settings::DisplayMode::Windowed,
            };
            if let Err(e) = crate::window::request_mode(Some(mode)) {
                crate::warn!("PC menu: display mode: {e}");
            }
        }
        _ => {}
    }
}

/// Title arguments for the effects the player switched off (the game starts
/// with them on).
pub fn title_args() -> Vec<String> {
    let s = crate::config::settings();
    let mut a = Vec::new();
    for (on, var) in [(s.motion_blur, "r_motionBlurEnable"), (s.film_grain, "filmGrain_enable"), (s.depth_of_field, "r_dofEnable"), (s.bloom, "r_bloomEnable"), (s.vignette, "r_vignetteEnable")] {
        if !on {
            a.push(format!("+{var}=0"));
        }
    }
    if !s.depth_of_field {
        a.extend(["+r_dofNearAmount=0", "+r_dofFarAmount=0", "+r_dofOverrideEnable=1"].map(String::from));
    }
    a.extend(crate::quality::title_args(s.detail, s.shadows));
    if s.skip_logos {
        a.push("+skipSplash=1".into());
    }
    a
}

fn build_scene(orig: &[u8]) -> Result<Vec<u8>, String> {
    if !INSTALLED.load(std::sync::atomic::Ordering::Relaxed) {
        return Err("the hooks are not in".into());
    }
    let m = menu().ok_or("no menu")?;
    let (dec, footer) = bpdata::resource::contents(orig, &|p, n, k| oodle::decompress(p, n, k))?;
    let mut s = bpdata::scene::Scene::parse(&dec)?;
    let entry = scene::EntrySpec { name: m.pages[0].name.clone(), label: ENTRY_LABEL.into(), event_hash: event_hash(&m.pages[0].name) };
    let pages: Vec<scene::PageSpec> = m
        .pages
        .iter()
        .map(|p| scene::PageSpec {
            name: p.name.clone(),
            title: p.title.clone(),
            rows: p
                .rows
                .iter()
                .map(|&i| {
                    let r = &m.rows[i];
                    let (kind, hash) = match r.kind {
                        Kind::Choice(_) if is_state(r) => (scene::RowKind::Status, option_hash(&r.id)),
                        Kind::Choice(_) => (scene::RowKind::Choice, option_hash(&r.id)),
                        Kind::Page(pg) => (scene::RowKind::Button, event_hash(&m.pages[pg].name)),
                        Kind::Action => (scene::RowKind::Button, action_hash(&r.id)),
                    };
                    scene::RowSpec { name: format!("PC_{}", r.id), kind, label: r.label.clone(), tooltip: r.tooltip.clone(), hash }
                })
                .collect(),
        })
        .collect();
    scene::build(&mut s, &entry, &pages)?;
    scene::without(&mut s.tops, PRO_ROW);
    let out = s.to_bytes();
    crate::info!("PC menu: {OPTIONS_SCENE}: {} -> {} bytes, {} page(s), {} rows", dec.len(), out.len(), pages.len(), m.rows.len());
    Ok(bpdata::resource::stored(&out, &footer))
}

fn build_main(orig: &[u8]) -> Result<Vec<u8>, String> {
    if !INSTALLED.load(std::sync::atomic::Ordering::Relaxed) {
        return Err("the hooks are not in".into());
    }
    let (dec, footer) = bpdata::resource::contents(orig, &|p, n, k| oodle::decompress(p, n, k))?;
    let mut s = bpdata::scene::Scene::parse(&dec)?;
    scene::main_menu(&mut s, &scene::EntrySpec { name: "PCQuitGame".into(), label: QUIT_LABEL.into(), event_hash: action_hash(QUIT) })?;
    crate::info!("PC menu: {MAIN_SCENE}: Quit Game");
    Ok(bpdata::resource::stored(&s.to_bytes(), &footer))
}

fn build_boot(orig: &[u8]) -> Result<Vec<u8>, String> {
    let (dec, footer) = bpdata::resource::contents(orig, &|p, n, k| oodle::decompress(p, n, k))?;
    let mut s = bpdata::scene::Scene::parse(&dec)?;
    let n = scene::without(&mut s.tops, PRO_ROW);
    crate::info!("PC menu: {BOOT_SCENE}: {n} rows of the PS4 Pro's taken out");
    if n == 0 { Err("it has none".into()) } else { Ok(bpdata::resource::stored(&s.to_bytes(), &footer)) }
}

/// The game's own end of the program: asked first where there is a picture to ask in.
fn quit() {
    if !crate::ask::can() {
        return crate::window::close();
    }
    let mut b = crate::ask::empty();
    crate::ask::answers(&mut b, String::new(), true);
    b.title = hooks::game_text(QUIT_LABEL).unwrap_or_else(|| words::t("Quit Game"));
    b.at = 1;
    b.done = Box::new(|a| if a == Some(0) { crate::window::close() });
    crate::ask::open(b);
}

pub fn enabled() -> bool {
    !std::env::var("SOTC_PCMENU").is_ok_and(|v| v == "0")
}

/// Whether the hooks are in (the scene gets the PC pages only then).
static INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The hooks in the title's code (title_patches::apply, at load).
pub fn install(p: &mut crate::patch::Patcher) {
    if !enabled() {
        return;
    }
    match hooks::install(p) {
        Ok(()) => {
            INSTALLED.store(true, std::sync::atomic::Ordering::Relaxed);
            crate::info!("PC menu: the title's Settings answer the port's rows");
        }
        Err(e) => crate::warn!("PC menu: not installed: {e}"),
    }
}

pub fn init() {
    if !enabled() {
        crate::info!("PC menu: off (SOTC_PCMENU=0): the title's menus as they are");
        return;
    }
    let m = MENU.get_or_init(build);
    texts_changed();
    crate::info!("PC menu: {} rows on {} page(s), {} strings, {} hidden trophies", m.rows.len(), m.pages.len(), m.strings.len(), m.hidden.len());
    // (For `tools/run/rows.py`, which goes through them: = a choice, - one there is nothing to choose in, * a key or button, > a page, ! a button.)
    for p in &m.pages {
        let sign = |r: &Row| match r.kind {
            _ if matches!(r.store, Store::Binding(_) | Store::PadBinding(_)) => '*',
            _ if is_state(r) => '-',
            Kind::Choice(_) => '=',
            Kind::Page(_) => '>',
            Kind::Action => '!',
        };
        let l: Vec<String> = p.rows.iter().map(|&i| format!("{}{}", sign(&m.rows[i]), m.rows[i].id)).collect();
        crate::info!("PC menu: rows of {}: {}", p.name, l.join(" "));
    }
    for lang in LANGUAGES {
        vpak::register(
            &format!("text/common/_cmn/ui.{lang}.ctxt"),
            Box::new(move |orig| {
                let m = menu().ok_or("no menu")?;
                let l: Vec<(&str, String)> = m.strings.iter().map(|(k, t)| (k.as_str(), said(lang, t))).collect();
                let items: Vec<(&str, &str)> = l.iter().map(|(k, t)| (*k, t.as_str())).collect();
                Ok(bpdata::ctxt::set(orig, &items))
            }),
        );
    }
    vpak::register(OPTIONS_SCENE, Box::new(build_scene));
    vpak::register(MAIN_SCENE, Box::new(build_main));
    vpak::register(BOOT_SCENE, Box::new(build_boot));
}
