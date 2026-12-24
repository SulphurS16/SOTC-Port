//! The player's copy of the game: whether it is all there, decrypted, the version the port is for, and undamaged. Said in plain words, a line for each part.

use crate::sfo;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};

pub const TITLE_ID: &str = "CUSA08809";
pub const VERSION: &str = "01.01";

/// What a file is to the game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum What {
    /// The program and its two libraries: read as programs.
    Program,
    Data,
    /// Little text files and what the console knows the game by.
    Small,
    /// For the achievements' pictures only.
    Trophies,
}
struct Want {
    path: &'static str,
    bytes: u64,
    /// SHA-256 of the whole file; of a program: of what it loads, whatever it is wrapped in.
    sum: &'static str,
    what: What,
}
const fn want(path: &'static str, bytes: u64, sum: &'static str, what: What) -> Want {
    Want { path, bytes, sum, what }
}
#[rustfmt::skip]
const WANTS: [Want; 14] = [
    want("eboot.bin", 65_314_052, "", What::Program),
    want("sce_module/libc.prx", 1_069_730, "", What::Program),
    want("sce_module/libSceFios2.prx", 446_089, "", What::Program),
    want("pakN.psarc", 12_838_532_222, "", What::Data),
    want("pak0.psarc", 364_098_725, "", What::Data),
    want("pak1.psarc", 464_260_479, "", What::Data),
    want("pak2.psarc", 16_557_548, "", What::Data),
    want("pak3.psarc", 720_294_074, "", What::Data),
    want("cachedfiles.psarc", 37_274_125, "", What::Data),
    want("CommandLineArgs.txt", 28, "", What::Small),
    want("gameversion.txt", 66, "", What::Small),
    want("misc/GameCommandLineArgs.txt", 425, "", What::Small),
    want("coredata/enginesupport/DefaultCmdLineArgs.txt", 1269, "", What::Small),
    want("sce_sys/trophy/trophy00.trp", 7_653_472, "", What::Trophies),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum State {
    Right,
    /// It can be played, but something isn't as it should be.
    Odd,
    /// It can't be played like this.
    Wrong,
}
/// One part of the game: what it is, how it stands, and what that means to the player.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub name: String,
    pub state: State,
    /// In a word or two, for a list.
    pub word: String,
    pub says: String,
}
fn part(name: &str, state: State, word: &str, says: impl Into<String>) -> Part {
    Part { name: name.into(), state, word: word.into(), says: says.into() }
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
        State::Wrong => crate::exit::GAME_UNUSABLE,
    }
}

const GAME: &str = "The game";

/// The game's folder, for a folder the player chose: itself, or one with it inside (one or two down).
pub fn find(dir: &Path) -> Option<PathBuf> {
    let has = |d: &Path| d.join("eboot.bin").is_file();
    let below = |d: &Path| -> Vec<PathBuf> { std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).take(200).collect() };
    if has(dir) {
        return Some(dir.to_path_buf());
    }
    // (A file in it was meant.)
    if let Some(d) = dir.parent().filter(|_| dir.is_file()).filter(|d| has(d)) {
        return Some(d.to_path_buf());
    }
    let first = below(dir);
    // (Of several the one that is this game.)
    let all: Vec<PathBuf> = first.iter().filter(|d| has(d)).cloned().chain(first.iter().flat_map(|d| below(d)).filter(|d| has(d))).collect();
    all.iter().find(|d| title(d).0 == TITLE_ID).or(all.first()).cloned()
}

/// What the folder says it is: the game's number, its name, its version.
fn title(dir: &Path) -> (String, String, String) {
    let m = std::fs::read(dir.join("sce_sys").join("param.sfo")).ok().and_then(|b| sfo::parse_sfo(&b)).unwrap_or_default();
    (sfo::text(&m, "TITLE_ID"), sfo::text(&m, "TITLE"), sfo::text(&m, "VERSION"))
}

/// The SHA-256 of what a program loads: its segments' bytes one after the other. `Err`: why it can't be used.
fn program(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("It can't be read ({e})."))?;
    let magic = bytes.get(..4).unwrap_or_default().to_vec();
    if magic != [0x4F, 0x15, 0x3D, 0x1D] && magic != *b"\x7FELF" {
        return Err("This isn't a PS4 program.".into());
    }
    let m = sce_elf::Module::parse(bytes).map_err(|e| format!("It isn't whole ({}).", e.0))?;
    if m.self_entries.iter().any(|e| e.is_encrypted()) {
        return Err("It is still encrypted. Decrypt your dump with your own tools first.".into());
    }
    if m.self_entries.iter().any(|e| e.is_compressed()) {
        return Err("Its parts are still compressed. Your decryption tool can write it unpacked.".into());
    }
    let mut h = Sha256::new();
    for (i, p) in m.phdrs.iter().enumerate() {
        // (What is loaded: code, constants, data.)
        if (p.p_type == 1 || p.p_type == 0x6100_0010) && p.p_filesz > 0 {
            h.update(m.segment_data(i).ok_or("It isn't whole: a part of it is missing.")?);
        }
    }
    Ok(hex(&h.finalize()))
}
fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
fn size(bytes: u64) -> String {
    match bytes {
        0..1024 => format!("{bytes} bytes"),
        1024..1_048_576 => format!("{} KB", bytes >> 10),
        1_048_576..1_073_741_824 => format!("{} MB", bytes >> 20),
        _ => format!("{:.1} GB", bytes as f64 / 1_073_741_824.0),
    }
}

/// How far `check` is: bytes read of so many; false ends it.
pub type Told<'a> = &'a dyn Fn(u64, u64) -> bool;

/// Looks at the game in `dir`. Quick: what is there, how long, whether the programs are the right ones. With `whole` every file is read and compared.
pub fn check(dir: &Path, whole: Option<Told>) -> Vec<Part> {
    let (id, name, version) = title(dir);
    if !dir.is_dir() || (!dir.join("eboot.bin").exists() && id.is_empty()) {
        let says = if dir.as_os_str().is_empty() { "No folder is chosen yet.".to_string() } else { format!("There is no game in {}: it has no eboot.bin.", dir.display()) };
        return vec![part(GAME, State::Wrong, "not found", says)];
    }
    let mut l = Vec::new();
    l.push(match (id.as_str(), version.as_str()) {
        (TITLE_ID, VERSION) => part(GAME, State::Right, "right", format!("{name}, {id}, version {version}: the one this port is for.")),
        (TITLE_ID, v) => part(GAME, State::Wrong, "other version", format!("This is version {v}. The port needs {VERSION}: the game with its update.")),
        ("", _) => part(GAME, State::Odd, "unknown", "The file that says which game this is (sce_sys/param.sfo) is missing. The programs below tell."),
        (o, _) => part(GAME, State::Wrong, "another game", format!("This is {name} ({o}). The port needs the European version of Shadow of the Colossus, {TITLE_ID}.")),
    });
    let all: u64 = WANTS.iter().filter(|w| w.what != What::Program).map(|w| w.bytes).sum();
    let mut read = 0u64;
    let mut small: Vec<&str> = Vec::new();
    for w in &WANTS {
        let path = dir.join(w.path);
        let long = std::fs::metadata(&path).ok().filter(|m| m.is_file()).map(|m| m.len());
        let p = match (w.what, long) {
            (What::Trophies, None) => part(w.path, State::Odd, "missing", "Achievements have no pictures without it. Everything else works."),
            (What::Small, None) => {
                small.push(w.path);
                continue;
            }
            (_, None) => part(w.path, State::Wrong, "missing", format!("It should be {} long. Your dump isn't complete.", size(w.bytes))),
            (What::Program, _) => match program(&path) {
                Err(e) => part(w.path, State::Wrong, "can't be used", e),
                Ok(s) if s == w.sum => part(w.path, State::Right, "right", "Decrypted, and the version this port is for."),
                Ok(_) => part(w.path, State::Wrong, "other version", format!("It is decrypted, but not the program of version {VERSION}, or it was changed (a cheat or a patch).")),
            },
            (What::Small | What::Trophies, _) => continue,
            (What::Data, Some(n)) if n < w.bytes => part(w.path, State::Wrong, "cut short", format!("It is {} long and should be {}. Copy it again.", size(n), size(w.bytes))),
            (What::Data, Some(n)) if n > w.bytes => part(w.path, State::Wrong, "wrong size", format!("It is {n} bytes long and should be {}. Copy it again.", w.bytes)),
            (What::Data, _) => {
                let mut says = part(w.path, State::Right, "there", format!("{}, as long as it should be.", size(w.bytes)));
                if let Some(told) = whole {
                    match sum(&path, &mut |n| told((read + n).min(all), all)) {
                        Ok(Some(s)) if s == w.sum => says = part(w.path, State::Right, "undamaged", format!("{}, read whole: every byte is right.", size(w.bytes))),
                        Ok(Some(_)) => says = part(w.path, State::Wrong, "damaged", "It is as long as it should be, but not the same. Copy it again."),
                        Ok(None) => return l,
                        Err(e) => says = part(w.path, State::Wrong, "can't be read", format!("The disk couldn't read it: {e}.")),
                    }
                }
                read += w.bytes;
                says
            }
        };
        l.push(p);
    }
    if !small.is_empty() {
        l.push(part("Small files", State::Wrong, "missing", format!("Your dump isn't complete. Missing: {}.", small.join(", "))));
    }
    l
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

    #[test]
    fn a_folder_without_a_game_says_so() {
        let d = std::env::temp_dir().join(format!("sotc-game-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("a").join("CUSA08809")).unwrap();
        let l = check(&d, None);
        assert_eq!((l.len(), state(&l), code(&l)), (1, State::Wrong, crate::exit::NO_GAME));
        assert_eq!(find(&d), None);
        // A program that is none, two folders down.
        std::fs::write(d.join("a").join("CUSA08809").join("eboot.bin"), b"nothing").unwrap();
        let g = find(&d).unwrap();
        assert!(g.ends_with("CUSA08809"));
        let l = check(&g, None);
        assert_eq!(code(&l), crate::exit::GAME_UNUSABLE);
        assert!(l.iter().any(|p| p.name == "eboot.bin" && p.says.contains("isn't a PS4 program")));
        assert!(l.iter().any(|p| p.name == "pakN.psarc" && p.word == "missing"));
        assert!(l.iter().any(|p| p.name == "Small files"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// (`cargo test -p sotc-config -- --ignored prepared`, with the prepared copy: prints what its programs load comes to.)
    #[test]
    #[ignore]
    fn prepared_copy() {
        let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../local/game/CUSA08809");
        for w in WANTS.iter().filter(|w| w.what == What::Program) {
            println!("{} {:?}", w.path, program(&d.join(w.path)));
        }
        for p in check(&d, None) {
            println!("{:?} {}: {} - {}", p.state, p.name, p.word, p.says);
        }
    }
}
