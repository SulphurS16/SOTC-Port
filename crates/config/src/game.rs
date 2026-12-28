//! The player's copy of the game: which release it is, whether it is all there, decrypted and undamaged, with its update in the same folder or in one of its own, and which add-ons are
//! there. What is wrong is said in short lines, in the words of another port where both say the same (`words` has them in other languages).
//!
//! The game was sold as five: their numbers stand in its program, which is one for all of them (0x52ec10; a line in `gameversion.txt` says whose it is: `+titleskuid=SCEE`). Only the
//! European one could ever be tried here. So a copy is told by its program, not by its number, and its archives are held against their own tables. No sum or list of the game's files comes with
//! the port (the owner, 2026-12-26). (Finding update and add-ons: after another port, its `crates/config/src/game.rs` of 2026-12-26.)

use crate::sfo;
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// The release the port was made with.
pub const TITLE_ID: &str = "CUSA08809";
/// All of them: Europe, America, Japan, Asia, China.
pub const RELEASES: [&str; 5] = [TITLE_ID, "CUSA08034", "CUSA06648", "CUSA08804", "CUSA08805"];
/// The game's newest update: seen for the first two and the fourth, taken for the others too.
pub const VERSION: &str = "1.01";
/// Those whose newest update nobody here has seen a list of: another number doesn't refuse them.
const UNSURE: [&str; 2] = ["CUSA06648", "CUSA08805"];
/// The add-ons by the names the game asks for them (0x52fe50), and what a player knows them by. They hold nothing: what they are lies in every copy.
pub const ADD_ONS: [(&str, &str); 6] = [
    ("ANCIENTBOW000001", "Ancient Bow"),
    ("CLOAKOFFATE00001", "Cloak of Fate"),
    ("KNABSTRUPSTEED01", "Knabstrup Steed"),
    ("LIFESWORD0000001", "Life Sword"),
    ("RACKINGSTEED0001", "Racking Steed"),
    ("SPOTTEDSTEED0001", "Spotted Steed"),
];

/// What a file is to the game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum What {
    /// The program.
    Program,
    Data,
    /// Little text files.
    Small,
    /// For the achievements' pictures only.
    Trophies,
}
struct Want {
    path: &'static str,
    what: What,
}
const fn want(path: &'static str, what: What) -> Want {
    Want { path, what }
}
/// The files the port looks for. (No sum of any of them stands here: what a copy lacks is told by the copy itself. The program is held against where the port knows its functions to be,
/// `places`, the archives against their own tables, and read whole each of their packed pieces has a sum of its own.)
const WANTS: [Want; 12] = [
    want(PROGRAM, What::Program),
    want("pakN.psarc", What::Data),
    want("pak0.psarc", What::Data),
    want("pak1.psarc", What::Data),
    want("pak2.psarc", What::Data),
    want("pak3.psarc", What::Data),
    want("cachedfiles.psarc", What::Data),
    want("CommandLineArgs.txt", What::Small),
    want("gameversion.txt", What::Small),
    want("misc/GameCommandLineArgs.txt", What::Small),
    want("coredata/enginesupport/DefaultCmdLineArgs.txt", What::Small),
    want("sce_sys/trophy/trophy00.trp", What::Trophies),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum State {
    Right,
    /// It can be played, but something isn't as it should be.
    Odd,
    /// It can't be played like this.
    Wrong,
}
/// One part of the game: what it is, how it stands, and what a player is told about it where something is wrong.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub name: String,
    pub state: State,
    pub says: String,
}
fn part(name: &str, state: State, says: impl Into<String>) -> Part {
    Part { name: name.into(), state, says: says.into() }
}
fn is_missing(file: &str) -> String {
    format!("{file} is missing.")
}
fn is_damaged(file: &str) -> String {
    format!("{file} is damaged.")
}
/// What a player is told: a line, and the files it is about if there are several.
#[derive(Clone, Debug, PartialEq)]
pub struct Said {
    pub text: String,
    pub files: Vec<String>,
    /// The game can't be played like this.
    pub wrong: bool,
}
/// Everything that is wrong, or odd; the wrong things first. (Of another game, or without its update, nothing more: the rest follows from that.)
pub fn told(l: &[Part]) -> Vec<Said> {
    let one = |p: &Part| Said { text: p.says.clone(), files: Vec::new(), wrong: p.state == State::Wrong };
    if let Some(p) = l.iter().find(|p| p.name == GAME && p.state == State::Wrong) {
        return vec![one(p)];
    }
    // (The program by itself; of the other files those that lack the same share a line.)
    let (mut out, mut missing, mut damaged) = (Vec::new(), Vec::new(), Vec::new());
    for p in l.iter().filter(|p| p.state == State::Wrong) {
        match () {
            _ if p.name != PROGRAM && p.says == is_missing(&p.name) => missing.push(p.name.clone()),
            _ if p.name != PROGRAM && p.says == is_damaged(&p.name) => damaged.push(p.name.clone()),
            _ => out.push(one(p)),
        }
    }
    let (some_missing, some_damaged) = (format!("{} files are missing.", missing.len()), format!("{} files are damaged.", damaged.len()));
    for (files, says, some) in [(missing, is_missing as fn(&str) -> String, some_missing), (damaged, is_damaged, some_damaged)] {
        match &files[..] {
            [] => {}
            [f] => out.push(Said { text: says(f), files: Vec::new(), wrong: true }),
            _ => out.push(Said { text: some, files, wrong: true }),
        }
    }
    out.extend(l.iter().filter(|p| p.state == State::Odd && !p.says.is_empty()).map(one));
    out
}
/// The same, only the lines.
pub fn problems(l: &[Part]) -> Vec<String> {
    told(l).into_iter().map(|s| s.text).collect()
}

/// How the whole stands: the worst of its parts.
pub fn state(l: &[Part]) -> State {
    l.iter().map(|p| p.state).max().unwrap_or(State::Wrong)
}
/// The exit code that says the same (`exit`).
pub fn code(l: &[Part]) -> u32 {
    let bad = |name: &str| l.iter().any(|p| p.name == name && p.state == State::Wrong);
    match state(l) {
        State::Right | State::Odd => crate::exit::FINE,
        State::Wrong if bad(GAME) && l.len() == 1 => crate::exit::NO_GAME,
        State::Wrong if bad(GAME) => crate::exit::GAME_VERSION,
        State::Wrong if l.iter().any(|p| p.name == PROGRAM && Some(&p.says[..]) == crate::exit::said(crate::exit::OTHER_PROGRAM)) => crate::exit::OTHER_PROGRAM,
        State::Wrong => crate::exit::GAME_UNUSABLE,
    }
}

const GAME: &str = "The game";
const PROGRAM: &str = "eboot.bin";

/// What a folder says it is.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Title {
    /// The game's number, `CUSA08809`.
    pub id: String,
    pub name: String,
    /// "1.01"
    pub version: String,
    /// "gp": an update, "gd": the game itself, "ac": an add-on.
    kind: String,
}
pub fn title(dir: &Path) -> Title {
    let m = std::fs::read(dir.join("sce_sys").join("param.sfo")).ok().and_then(|b| sfo::parse_sfo(&b)).unwrap_or_default();
    let of = |k: &str| sfo::text(&m, k).trim().to_string();
    // (Without that card: by the folder's name, "CUSA08809-patch" and the like.)
    let named = || dir.file_name().and_then(|n| n.to_str()).and_then(|n| n.get(..9)).filter(|n| n.starts_with("CUSA") && n[4..].bytes().all(|b| b.is_ascii_digit())).unwrap_or_default().to_string();
    // (Two numbers: the disc's, and the update's. A copy with the update put into it may have it in either. "01.01" is 1.01 to everybody.)
    let version = of("VERSION").max(of("APP_VER")).trim_start_matches('0').to_string();
    Title { id: Some(of("TITLE_ID")).filter(|t| !t.is_empty()).unwrap_or_else(named), name: of("TITLE").replace(['\u{2122}', '\u{ae}', '\u{fffd}', ':', ';'], ""), version, kind: of("CATEGORY") }
}
fn is_update(dir: &Path, t: &Title) -> bool {
    match t.kind.as_str() {
        "gp" => true,
        "gd" => false,
        // ("CUSA08809-patch", "CUSA08809-UPDATE" and the like; a name by itself is the game.)
        _ => dir.file_name().and_then(|n| n.to_str()).map(str::to_lowercase).is_some_and(|n| n.contains("patch") || n.contains("update")),
    }
}

fn below(d: &Path) -> Vec<PathBuf> {
    let mut l: Vec<PathBuf> = std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).take(400).collect();
    l.sort();
    l
}
fn has(d: &Path) -> bool {
    d.join("eboot.bin").is_file()
}
/// (A file in it was meant.)
fn folder(p: &Path) -> &Path {
    if p.is_file() { p.parent().unwrap_or(p) } else { p }
}

/// The folders the game lies in, for a folder the player chose, the update's first: that folder itself, folders in it (two deep), or for one of the two the other beside it, also where games
/// and updates lie in folders of their own (`app/CUSA08809`, `patch/CUSA08809`). A game and its update put together in one folder are that one alone. Nothing: there is no game.
pub fn find(dir: &Path) -> Vec<PathBuf> {
    let dir = folder(dir);
    let mut l: Vec<PathBuf> = Vec::new();
    let own = if has(dir) { title(dir).id } else { String::new() };
    if has(dir) {
        l.push(dir.into());
        let named = dir.file_name().unwrap_or_default();
        let apart = dir.parent().and_then(Path::parent).map(below).unwrap_or_default().into_iter().map(|d| d.join(named));
        l.extend(dir.parent().map(below).unwrap_or_default().into_iter().chain(apart).filter(|d| d != dir && !own.is_empty() && has(d) && title(d).id == own));
    }
    let first = below(dir);
    l.extend(first.iter().filter(|d| has(d)).cloned());
    l.extend(first.iter().filter(|d| !has(d)).flat_map(|d| below(d)).filter(|d| has(d)));
    let mut l: Vec<(PathBuf, Title)> = l.into_iter().map(|d| (d.clone(), title(&d))).collect();
    // (Of several games this one, and of several releases the one that was meant, else the one that was tried.)
    if let Some(id) = RELEASES.iter().filter(|r| **r == own).chain(&RELEASES).find(|r| l.iter().any(|x| x.1.id == **r)) {
        l.retain(|x| x.1.id == *id);
    }
    let game = l.iter().find(|x| !is_update(&x.0, &x.1)).cloned();
    let id = game.as_ref().or(l.first()).map(|x| x.1.id.clone()).unwrap_or_default();
    // (The newest update; of two alike the one nearest.)
    let update = l.iter().filter(|x| is_update(&x.0, &x.1) && x.1.id == id).rev().max_by(|a, b| a.1.version.cmp(&b.1.version)).cloned();
    update.into_iter().chain(game).map(|x| x.0).collect()
}

/// The game's own folder of those, the last one: what is remembered as where the game is.
pub fn base(dirs: &[PathBuf]) -> Option<&Path> {
    dirs.last().map(PathBuf::as_path)
}

/// The add-ons the player owns, by the names the game asks for, for the game's folder: beside the game and its update, in folders of any names or as the packages they were bought as
/// (whose name stands open at their beginning: nothing is decrypted). One that is there is owned, whichever release it was sold for.
pub fn add_ons(dir: &Path) -> Vec<&'static str> {
    // (`EP9000-CUSA08809_00-ANCIENTBOW000001`: what one was sold as.)
    let known = |sold: &str| ADD_ONS.iter().map(|a| a.0).find(|n| sold.rsplit('-').next() == Some(n));
    let one = |p: &Path| -> Option<&'static str> {
        if p.is_dir() {
            let m = std::fs::read(p.join("sce_sys").join("param.sfo")).ok().and_then(|b| sfo::parse_sfo(&b)).unwrap_or_default();
            return known(&sfo::text(&m, "CONTENT_ID")).or_else(|| known(p.file_name()?.to_str()?));
        }
        if !p.extension().is_some_and(|e| e.eq_ignore_ascii_case("pkg")) {
            return None;
        }
        let mut b = [0u8; 0x70];
        std::fs::File::open(p).ok()?.read_exact(&mut b).ok()?;
        known(std::str::from_utf8(&b[0x40..0x64]).ok().filter(|_| b[..4] == *b"\x7fCNT")?.trim_end_matches('\0'))
    };
    // (So many folders at most, the nearest first: the game may lie among everything else a player has.)
    let look = |at: &Path, deep: u32, found: &mut Vec<&'static str>| {
        let (mut next, mut left) = (std::collections::VecDeque::from([(at.to_path_buf(), deep)]), 300);
        while let Some((d, deeper)) = next.pop_front().filter(|_| left > 0) {
            left -= 1;
            for p in std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path()).take(400) {
                match one(&p) {
                    Some(n) => found.push(n),
                    None if deeper > 0 && p.is_dir() && !has(&p) => next.push_back((p, deeper - 1)),
                    None => {}
                }
            }
        }
    };
    let dir = folder(dir);
    let mut l = Vec::new();
    if has(dir) {
        // (They lie beside the game, or beside the folder of all games.)
        if let Some(p) = dir.parent() {
            look(p, 2, &mut l);
            let apart = |n: &str| ["addcont", "dlc", "addon", "add-on"].iter().any(|w| n.to_lowercase().contains(w));
            let beside = p.parent().map(below).unwrap_or_default().into_iter().filter(|d| d.file_name().and_then(|n| n.to_str()).is_some_and(apart));
            beside.for_each(|d| look(&d, 2, &mut l));
        }
    } else {
        look(dir, 3, &mut l);
    }
    l.sort();
    l.dedup();
    l
}
/// What a player knows them by.
pub fn add_on_name(name: &str) -> &'static str {
    ADD_ONS.iter().find(|a| a.0 == name).map_or("", |a| a.1)
}

/// What a program of the game's is to the port.
enum Seen {
    /// Laid out as the one the port was made with (`places`).
    Known,
    /// Another one.
    New,
    Encrypted,
    Damaged,
}
fn read_program(path: &Path) -> Result<sce_elf::Module, Seen> {
    let m = std::fs::read(path).ok().and_then(|b| sce_elf::Module::parse(b).ok()).ok_or(Seen::Damaged)?;
    if m.self_entries.iter().any(|e| e.is_encrypted() || e.is_compressed()) {
        return Err(Seen::Encrypted);
    }
    // (What is loaded: code, constants, data. All of it has to be there.)
    if loaded(&m).any(|i| m.segment_data(i).is_none()) {
        return Err(Seen::Damaged);
    }
    Ok(m)
}
fn loaded(m: &sce_elf::Module) -> impl Iterator<Item = usize> + '_ {
    m.phdrs.iter().enumerate().filter(|(_, p)| (p.p_type == 1 || p.p_type == 0x6100_0010) && p.p_filesz > 0).map(|x| x.0)
}
fn program(path: &Path) -> Seen {
    match read_program(path) {
        Ok(m) if crate::places::check(&m).is_ok() => Seen::Known,
        Ok(_) => Seen::New,
        Err(e) => e,
    }
}
fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
/// By what one program is told from another in a log: the first sixteen signs of the SHA-256 of what it loads, whatever it is wrapped in. None: it can't be read.
pub fn fingerprint(path: &Path) -> Option<String> {
    let m = read_program(path).ok()?;
    let mut h = Sha256::new();
    loaded(&m).for_each(|i| h.update(m.segment_data(i).unwrap_or_default()));
    Some(hex(&h.finalize())[..16].to_string())
}

/// An archive's own table.
fn table(path: &Path) -> Option<bpdata::psarc::Toc> {
    let mut f = std::fs::File::open(path).ok()?;
    let mut head = vec![0u8; bpdata::psarc::HEADER];
    f.read_exact(&mut head).ok()?;
    let long = bpdata::psarc::Toc::table_len(&head).ok().filter(|n| (32..1 << 28).contains(n))?;
    head.resize(long as usize, 0);
    f.read_exact(&mut head[32..]).ok()?;
    bpdata::psarc::Toc::parse(&head).ok()
}
/// The languages the player's copy holds texts in, by the names of their files: what its archives' own tables say. Nothing: that can't be told.
pub fn languages(dir: &Path) -> Vec<&'static str> {
    let dirs = find(dir);
    let there = |p: &str| dirs.iter().map(|d| d.join(p)).find(|p| p.is_file());
    let names: Vec<[u8; 16]> = crate::languages::ALL.iter().map(|l| bpdata::md5::md5(format!("text/common/_cmn/ui.{}.ctxt", l.code).as_bytes())).collect();
    let mut found = [false; crate::languages::ALL.len()];
    for t in WANTS.iter().filter(|w| w.what == What::Data).filter_map(|w| table(&there(w.path)?)) {
        names.iter().zip(&mut found).for_each(|(n, f)| *f |= t.find(n).is_some());
    }
    crate::languages::ALL.iter().zip(found).filter(|x| x.1).map(|x| x.0.code).collect()
}
/// Whether an archive is as long as its own table says.
fn is_whole(path: &Path, long: u64) -> bool {
    table(path).and_then(|t| t.length()) == Some(long)
}
/// Reads everything in an archive and unpacks what is packed, whose pieces each have a sum of their own; `told` hears how much more was read, and ends it by false. Ok(false): something in it
/// can't be read or doesn't unpack; None: it was ended.
fn reads(path: &Path, told: &(dyn Fn(u64) -> bool + Sync)) -> Option<bool> {
    let Some(t) = table(path) else { return Some(false) };
    let (next, bad, ended) = (AtomicUsize::new(0), AtomicBool::new(false), AtomicBool::new(false));
    let one = || {
        let Ok(mut f) = std::fs::File::open(path) else { return bad.store(true, Relaxed) };
        loop {
            let i = next.fetch_add(1, Relaxed);
            if i >= t.entries.len() || bad.load(Relaxed) || ended.load(Relaxed) {
                return;
            }
            let mut read = |at: u64, n: usize| {
                let mut b = vec![0u8; n];
                f.seek(SeekFrom::Start(at))?;
                f.read_exact(&mut b)?;
                if !told(n as u64) {
                    ended.store(true, Relaxed);
                    return Err(std::io::ErrorKind::Interrupted.into());
                }
                Ok(b)
            };
            if t.checks(i, &mut read).is_err() && !ended.load(Relaxed) {
                bad.store(true, Relaxed);
            }
        }
    };
    // (A few at a time: a quick disk has more to give than one, unpacking takes a processor each.)
    std::thread::scope(|s| (0..4).for_each(|_| drop(s.spawn(one))));
    (!ended.load(Relaxed)).then(|| !bad.load(Relaxed))
}

/// How far `check` is: bytes read of so many; false ends it.
pub type Told<'a> = &'a (dyn Fn(u64, u64) -> bool + Sync);

/// Looks at the game in the folder the player chose (and its update beside it). Quick: what is there, how long, whether the program is the right one. With `whole` every archive is read and
/// unpacked too.
pub fn check(dir: &Path, whole: Option<Told>) -> Vec<Part> {
    looked(dir, whole, &|_, _| true)
}
/// The quick look, saying how far it is: on a slow disk it takes its time. (It isn't ended.)
pub fn look(dir: &Path, told: Told) -> Vec<Part> {
    looked(dir, None, told)
}
fn looked(dir: &Path, whole: Option<Told>, quick: Told) -> Vec<Part> {
    if dir.as_os_str().is_empty() {
        return vec![part(GAME, State::Wrong, "Choose the folder that holds the game and its update.")];
    }
    let dirs = find(dir);
    let Some(first) = dirs.first() else { return vec![part(GAME, State::Wrong, "The game isn't in this folder.")] };
    let steps = WANTS.len() as u64 + 1;
    let t = title(first);
    // (The update's files count before the game's.)
    let there = |p: &str| dirs.iter().map(|d| d.join(p)).find(|p| p.is_file());
    let seen = there(PROGRAM).map(|p| program(&p));
    quick(1, steps);
    let known = matches!(&seen, Some(Seen::Known));
    let ours = t.id == TITLE_ID || t.id.is_empty();
    let sure = !UNSURE.contains(&t.id.as_str());
    let updated = dirs.iter().any(|d| is_update(d, &title(d)));
    let mut l = Vec::new();
    // (Its program tells for sure which it is; what the folder says of itself may be missing, or be another's.)
    l.push(match () {
        _ if known && t.id.is_empty() => part(GAME, State::Odd, "sce_sys/param.sfo is missing."),
        _ if known && ours => part(GAME, State::Right, ""),
        _ if !t.id.is_empty() && !RELEASES.contains(&t.id.as_str()) => part(GAME, State::Wrong, format!("This is {}. The port needs Shadow of the Colossus.", format_args!("{} {}", t.name, t.id).to_string().trim())),
        _ if known => part(GAME, State::Odd, format!("{} is untested but should work.", t.id)),
        // (Of those the program decides as it starts: every place the port changes is looked at first, `places`.)
        _ if !t.version.is_empty() && t.version.as_str() < VERSION && !updated => {
            part(GAME, if sure { State::Wrong } else { State::Odd }, format!("Update {VERSION} is missing. Put it in a folder named {}.", format_args!("{}-patch", if t.id.is_empty() { TITLE_ID } else { &t.id })))
        }
        _ if !t.version.is_empty() && t.version != VERSION => part(GAME, if sure { State::Wrong } else { State::Odd }, format!("The update is version {}. The port needs {VERSION}.", t.version)),
        _ => part(GAME, if t.id.is_empty() { State::Odd } else { State::Right }, if t.id.is_empty() { "sce_sys/param.sfo is missing." } else { "" }),
    });
    let sizes: Vec<u64> = WANTS.iter().map(|w| there(w.path).and_then(|p| std::fs::metadata(p).ok()).map_or(0, |m| m.len())).collect();
    let all: u64 = WANTS.iter().zip(&sizes).filter(|(w, _)| w.what == What::Data).map(|(_, n)| n).sum();
    let read = AtomicU64::new(0);
    for (i, (w, &long)) in WANTS.iter().zip(&sizes).enumerate() {
        let damaged = || part(w.path, State::Wrong, is_damaged(w.path));
        let p = match (w.what, there(w.path)) {
            (What::Trophies, None) => part(w.path, State::Odd, format!("{} is missing. Trophies have no pictures without it.", w.path)),
            // (Another release may have none of these little ones.)
            (What::Small, None) if !ours => part(w.path, State::Right, ""),
            (_, None) => part(w.path, State::Wrong, is_missing(w.path)),
            (What::Program, Some(_)) => match seen.as_ref().unwrap_or(&Seen::Damaged) {
                Seen::Damaged => damaged(),
                Seen::Encrypted => part(w.path, State::Wrong, format!("{} is still encrypted. The port needs decrypted files.", w.path)),
                Seen::Known => part(w.path, State::Right, ""),
                // (Its start is refused as well, `places`.)
                Seen::New if !ours => part(w.path, State::Wrong, crate::exit::said(crate::exit::OTHER_PROGRAM).unwrap_or_default()),
                // (Which version it is of stands on the card.)
                Seen::New if t.version.is_empty() => part(w.path, State::Wrong, format!("{} is from another version, or was changed.", w.path)),
                Seen::New => part(w.path, State::Wrong, format!("{} was changed. The port needs the original file.", w.path)),
            },
            (What::Small | What::Trophies, Some(_)) => part(w.path, State::Right, ""),
            (What::Data, Some(path)) => {
                let before = read.load(Relaxed);
                let mut p = if is_whole(&path, long) { part(w.path, State::Right, "") } else { damaged() };
                if let Some(told) = whole.filter(|_| p.state == State::Right) {
                    match reads(&path, &|n| told((read.fetch_add(n, Relaxed) + n).min(all), all)) {
                        Some(true) => {}
                        Some(false) => p = damaged(),
                        None => return l,
                    }
                }
                read.store(before + long, Relaxed);
                p
            }
        };
        l.push(p);
        quick(i as u64 + 2, steps);
    }
    l
}

/// The SHA-256 of a file.
pub fn sum_of(path: &Path) -> std::io::Result<String> {
    Ok(sum(path, &mut |_| true)?.unwrap_or_default())
}
/// The SHA-256 of a file, saying now and then how far it is; None: it was ended.
fn sum(path: &Path, told: &mut dyn FnMut(u64) -> bool) -> std::io::Result<Option<String>> {
    let mut f = std::fs::File::open(path)?;
    let (mut h, mut b, mut n) = (Sha256::new(), vec![0u8; 8 << 20], 0u64);
    loop {
        let k = f.read(&mut b)?;
        if k == 0 {
            return Ok(Some(hex(&h.finalize())));
        }
        h.update(&b[..k]);
        n += k as u64;
        if !told(n) {
            return Ok(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of its own for a test, gone afterwards.
    struct Folder(PathBuf);
    impl Folder {
        fn new(name: &str) -> Folder {
            let d = std::env::temp_dir().join(format!("sotc-game-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&d);
            std::fs::create_dir_all(&d).unwrap();
            Folder(d)
        }
        fn put(&self, path: &str, bytes: &[u8]) -> PathBuf {
            let p = self.0.join(path);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, bytes).unwrap();
            p
        }
        /// A game, an update or an add-on by its card.
        fn copy(&self, at: &str, card: &[(&str, &str)], program: bool) {
            self.put(&format!("{at}/sce_sys/param.sfo"), &sfo::of(card));
            if program {
                self.put(&format!("{at}/eboot.bin"), b"nothing");
            }
        }
    }
    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    const GAME_CARD: &[(&str, &str)] = &[("TITLE_ID", "CUSA08034"), ("CATEGORY", "gd"), ("VERSION", "01.00"), ("APP_VER", "01.00"), ("TITLE", "SHADOW OF THE COLOSSUS")];
    const UPDATE_CARD: &[(&str, &str)] = &[("TITLE_ID", "CUSA08034"), ("CATEGORY", "gp"), ("VERSION", "01.01"), ("APP_VER", "01.01"), ("TITLE", "SHADOW OF THE COLOSSUS")];

    #[test]
    fn a_folder_without_a_game_says_so() {
        let d = Folder::new("none");
        std::fs::create_dir_all(d.0.join("a").join("CUSA08809")).unwrap();
        let l = check(&d.0, None);
        assert_eq!((l.len(), state(&l), code(&l)), (1, State::Wrong, crate::exit::NO_GAME));
        assert!(find(&d.0).is_empty());
        // A program that is none, two folders down.
        d.put("a/CUSA08809/eboot.bin", b"nothing");
        let g = find(&d.0);
        assert!(g.len() == 1 && g[0].ends_with("CUSA08809"));
        let l = check(&d.0, None);
        assert_eq!(code(&l), crate::exit::GAME_UNUSABLE);
        assert!(l.iter().any(|p| p.says == "pakN.psarc is missing.") && l.iter().all(|p| !p.says.contains([':', ';'])));
        // Its program by itself, the files that are missing in one line; one alone is named in it.
        let said = told(&l);
        assert_eq!((said[0].text.as_str(), said[1].text.as_str(), said[1].files.len()), ("eboot.bin is damaged.", "10 files are missing.", 10), "{said:?}");
        assert!(said[..2].iter().all(|s| s.wrong) && said[2..].iter().all(|s| !s.wrong && s.files.is_empty()));
        for w in &WANTS[2..] {
            d.put(&format!("a/CUSA08809/{}", w.path), b"nothing");
        }
        let said = told(&check(&d.0, None));
        assert_eq!(said.iter().map(|s| (s.text.as_str(), s.files.len())).collect::<Vec<_>>()[..3], [("eboot.bin is damaged.", 0), ("pakN.psarc is missing.", 0), ("5 files are damaged.", 5)]);
        // Nothing chosen yet.
        let l = check(Path::new(""), None);
        assert_eq!((code(&l), problems(&l)), (crate::exit::NO_GAME, vec!["Choose the folder that holds the game and its update.".to_string()]));
        // The quick look says how far it is, to its end.
        let far = std::sync::Mutex::new(Vec::new());
        look(&d.0, &|n, of| { far.lock().unwrap().push((n, of)); true });
        let far = far.into_inner().unwrap();
        assert!(far.len() == 13 && far.windows(2).all(|w| w[0].0 < w[1].0) && far.last() == Some(&(13, 13)), "{far:?}");
    }

    /// The game with its update beside it is found from either of the two, from the folder about them, and where games and updates lie in folders of their own.
    #[test]
    fn an_update_in_a_folder_of_its_own() {
        let names = |l: Vec<PathBuf>| l.iter().map(|p| p.file_name().unwrap().to_str().unwrap().to_string()).collect::<Vec<_>>();
        let d = Folder::new("beside");
        d.copy("CUSA08034", GAME_CARD, true);
        d.copy("CUSA08034-patch", UPDATE_CARD, true);
        d.copy("CUSA08034-old", &[("TITLE_ID", "CUSA08034"), ("CATEGORY", "gp"), ("APP_VER", "01.00")], true);
        d.copy("CUSA00900", &[("TITLE_ID", "CUSA00900"), ("CATEGORY", "gd")], true);
        for from in ["", "CUSA08034", "CUSA08034-patch", "CUSA08034/eboot.bin"] {
            assert_eq!(names(find(&d.0.join(from))), ["CUSA08034-patch", "CUSA08034"], "{from}");
        }
        assert!(base(&find(&d.0)).unwrap().ends_with("CUSA08034"));
        let d = Folder::new("apart");
        d.copy("app/CUSA08034", GAME_CARD, true);
        d.copy("patch/CUSA08034", UPDATE_CARD, true);
        for from in ["", "app/CUSA08034", "patch/CUSA08034"] {
            let l = find(&d.0.join(from));
            assert!(l.len() == 2 && l[0].ends_with("patch/CUSA08034") && l[1].ends_with("app/CUSA08034"), "{from}: {l:?}");
        }
        // Without a card the name tells.
        let d = Folder::new("names");
        d.put("CUSA08804/eboot.bin", b"nothing");
        d.put("CUSA08804-UPDATE/eboot.bin", b"nothing");
        assert_eq!(names(find(&d.0)), ["CUSA08804-UPDATE", "CUSA08804"]);
        // Of two releases the one that was meant, else the one that was tried.
        d.put("CUSA08809/eboot.bin", b"nothing");
        assert_eq!(names(find(&d.0.join("CUSA08804"))), ["CUSA08804-UPDATE", "CUSA08804"]);
        assert_eq!(names(find(&d.0)), ["CUSA08809"]);
    }

    /// What a player is told of the game without its update, of another game, of a release that couldn't be tried.
    #[test]
    fn what_is_said_of_other_versions() {
        let d = Folder::new("said");
        d.copy("CUSA08034", GAME_CARD, true);
        let l = check(&d.0, None);
        assert_eq!((code(&l), problems(&l)), (crate::exit::GAME_VERSION, vec!["Update 1.01 is missing. Put it in a folder named CUSA08034-patch.".to_string()]));
        d.copy("CUSA08034-patch", UPDATE_CARD, false);
        d.put("CUSA08034-patch/eboot.bin", b"nothing");
        let l = check(&d.0, None);
        assert_eq!(l[0].state, State::Right, "{:?}", l[0]);
        assert!(problems(&l).contains(&"eboot.bin is damaged.".to_string()));
        assert!(!l.iter().any(|p| p.says.starts_with("gameversion.txt")), "another release may have no such file");
        // (Japan's and China's newest number isn't known: said, not refused.)
        let d = Folder::new("unsure");
        d.copy("CUSA06648", &[("TITLE_ID", "CUSA06648"), ("CATEGORY", "gd"), ("VERSION", "01.00")], true);
        assert_eq!(check(&d.0, None)[0].state, State::Odd);
        let d = Folder::new("another");
        d.copy("x", &[("TITLE_ID", "CUSA03627"), ("TITLE", "Another port\u{2122}"), ("CATEGORY", "gd"), ("VERSION", "01.03")], true);
        let l = check(&d.0, None);
        assert_eq!((code(&l), problems(&l)), (crate::exit::GAME_VERSION, vec!["This is Another port CUSA03627. The port needs Shadow of the Colossus.".to_string()]));
        // A program the port doesn't know: of another release that is all there is to say of it.
        let l = [part(GAME, State::Right, ""), part(PROGRAM, State::Wrong, crate::exit::said(crate::exit::OTHER_PROGRAM).unwrap())];
        assert_eq!(code(&l), crate::exit::OTHER_PROGRAM);
        assert_eq!(code(&[part(GAME, State::Right, ""), part(PROGRAM, State::Wrong, "eboot.bin was changed. The port needs the original file.")]), crate::exit::GAME_UNUSABLE);
    }

    /// Four bytes as zlib keeps them unpacked: its head, one stored piece, its sum.
    fn miniz(b: &[u8; 4]) -> Vec<u8> {
        let (mut x, mut y) = (1u32, 0u32);
        for c in b {
            x = (x + *c as u32) % 65521;
            y = (y + x) % 65521;
        }
        [&[0x78, 0x01, 1, 4, 0, 0xFB, 0xFF][..], b, &(y << 16 | x).to_be_bytes()].concat()
    }

    /// An archive is held against its own table.
    #[test]
    fn archives_by_their_own_table() {
        let d = Folder::new("archives");
        let mut a = b"PSAR\0\x01\0\x04oodl".to_vec();
        for v in [32 + 30 + 2 * 2u32, 30, 1, 0x1_0000, 0] {
            a.extend(v.to_be_bytes());
        }
        // (One file of 65,540 bytes in two blocks: a whole one stored as it is, four bytes stored in three.)
        a.extend([0u8; 16]);
        a.extend(0u32.to_be_bytes());
        a.extend(&65_540u64.to_be_bytes()[3..]);
        a.extend(&66u64.to_be_bytes()[3..]);
        a.extend([0, 0, 0, 3]);
        a.resize(66 + 65_536 + 3, 7);
        let p = d.put("pak0.psarc", &a);
        assert!(is_whole(&p, a.len() as u64));
        assert!(!is_whole(&d.put("pak1.psarc", &a[..a.len() - 1]), a.len() as u64 - 1));
        assert!(!is_whole(&d.put("pak2.psarc", b"nothing"), 7));
        // Read whole: the second block is packed, and this one isn't what a packer makes.
        assert_eq!(reads(&p, &|_| true), Some(false));
        assert_eq!(reads(&p, &|_| false), None);
        let mut packed = miniz(b"four");
        a.truncate(66 + 65_536);
        a[62..66].copy_from_slice(&[0, 0, 0, packed.len() as u8]);
        a.append(&mut packed);
        let p = d.put("pak3.psarc", &a);
        assert!(is_whole(&p, a.len() as u64));
        assert_eq!(reads(&p, &|_| true), Some(true));
    }

    /// Add-ons are known by what they say of themselves, by their folder's name, or as the packages they were bought as.
    #[test]
    fn add_ons_the_player_has() {
        let d = Folder::new("dlc");
        d.copy("CUSA08809", &[("TITLE_ID", "CUSA08809"), ("CATEGORY", "gd")], true);
        assert!(add_ons(&d.0.join("CUSA08809")).is_empty());
        d.copy("DLC/bow", &[("CONTENT_ID", "EP9000-CUSA08809_00-ANCIENTBOW000001"), ("CATEGORY", "ac")], false);
        d.put("addcont/CUSA08809/LIFESWORD0000001/anything", b"");
        let mut pkg = vec![0u8; 0x100];
        pkg[..4].copy_from_slice(b"\x7fCNT");
        pkg[0x40..0x64].copy_from_slice(b"UP9000-CUSA08034_00-SPOTTEDSTEED0001");
        d.put("Agro.pkg", &pkg);
        d.put("other.pkg", &[1u8; 0x100]);
        d.copy("DLC/vest", &[("CONTENT_ID", "EP9000-CUSA00004_00-UNLOCKVESTJOS000"), ("CATEGORY", "ac")], false);
        for from in ["", "CUSA08809", "CUSA08809/eboot.bin"] {
            assert_eq!(add_ons(&d.0.join(from)), ["ANCIENTBOW000001", "LIFESWORD0000001", "SPOTTEDSTEED0001"], "{from}");
        }
        assert_eq!(add_on_name("SPOTTEDSTEED0001"), "Spotted Steed");
        assert!(ADD_ONS.iter().all(|a| a.0.len() == 16));
    }

    /// (`cargo test -p sotc-config -- --ignored prepared`, with the prepared copy: prints what its program loads comes to.)
    #[test]
    #[ignore]
    fn prepared_copy() {
        let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../local/game/CUSA08809");
        println!("{}", fingerprint(&d.join("eboot.bin")).unwrap_or_default());
        for p in check(&d, None) {
            println!("{:?} {} {}", p.state, p.name, p.says);
        }
    }
}
