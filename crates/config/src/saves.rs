//! The game's saves and their backups, for the runtime, the launcher and the PC pages alike.
//!
//! A save is a folder, `saves\1\CUSA08809\SAVEDATA0Shadow...`: the profile (settings, what was unlocked), and one for each place the player saved at
//! (`SAVEDATA0ShadowProgress0`, `1`, ...), with the game's file `USR-DATA`, and in `sce_sys` what it says of itself (`param.bin`, or a console's
//! `param.sfo`) and its picture. A backup is a folder named by the time it was made (UTC) with such folders in it: one that the game had just written
//! (the runtime makes these while playing, at most one of each every five minutes), or all of them (`-by-hand`), or those something else took the place
//! of (`-before-import`, `-before-restore`).

use crate::sfo;
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub const TITLE: &str = "CUSA08809";
/// The console's number for the one player there is.
pub const USER: &str = "1";
/// Backups kept where the player chose no other number (`Settings::save_backups`), and the most there can be.
pub const KEEP: u32 = 20;
pub const KEEP_MAX: u32 = 200;
/// The game's save folders begin so, and each has this file.
pub const PREFIX: &str = "SAVEDATA0Shadow";
pub const FILE: &str = "USR-DATA";

/// What `sce_sys/param.bin` holds: three texts, a number of the game's, when it was written.
const PARAM: usize = 1328;
const TEXTS: [(usize, usize); 3] = [(0, 128), (128, 128), (256, 1024)];
const WRITTEN: usize = 1288;

/// A save as a player knows it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Save {
    pub dir: PathBuf,
    /// The folder's name.
    pub name: String,
    /// Where, how far; how long. (Empty: the profile, or a save that doesn't say.)
    pub place: String,
    pub detail: String,
    /// Seconds since 1970; 0: unknown.
    pub time: i64,
}
impl Save {
    /// The one with the settings and what was unlocked, not a place saved at.
    pub fn is_profile(&self) -> bool {
        self.name.contains("Profile")
    }
    pub fn picture(&self) -> PathBuf {
        self.dir.join("sce_sys").join("icon0.png")
    }
}

/// The save in that folder; None: there is none.
pub fn describe(dir: &Path) -> Option<Save> {
    let name = dir.file_name()?.to_string_lossy().into_owned();
    if !name.starts_with(PREFIX) || !dir.join(FILE).is_file() {
        return None;
    }
    let mut s = Save { dir: dir.to_path_buf(), name, ..Save::default() };
    let sys = dir.join("sce_sys");
    let mut texts = [String::new(), String::new(), String::new()];
    if let Some(b) = std::fs::read(sys.join("param.bin")).ok().filter(|b| b.len() == PARAM) {
        for (t, (at, long)) in texts.iter_mut().zip(TEXTS) {
            let b = &b[at..at + long];
            *t = String::from_utf8_lossy(&b[..b.iter().position(|c| *c == 0).unwrap_or(long)]).into_owned();
        }
        s.time = i64::from_le_bytes(b[WRITTEN..WRITTEN + 8].try_into().unwrap());
    } else if let Some(m) = std::fs::read(sys.join("param.sfo")).ok().and_then(|b| sfo::parse_sfo(&b)) {
        texts = ["MAINTITLE", "SUBTITLE", "DETAIL"].map(|k| sfo::text(&m, k));
    }
    if s.time <= 0 {
        s.time = std::fs::metadata(dir.join(FILE)).and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs() as i64);
    }
    let [title, sub, detail] = texts;
    (s.place, s.detail) = if sub.is_empty() { (title, detail) } else { (sub, detail) };
    Some(s)
}

/// Where the game's saves are within the folder of saves.
pub fn own(saves: &Path) -> PathBuf {
    saves.join(USER).join(TITLE)
}
fn folders(dir: &Path) -> Vec<PathBuf> {
    let mut l: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    l.sort();
    l
}
/// The saves in a folder (`own`, or a backup), the newest first, the profile last.
pub fn list(dir: &Path) -> Vec<Save> {
    let mut l: Vec<Save> = folders(dir).iter().filter_map(|d| describe(d)).collect();
    l.sort_by_key(|s| (s.is_profile(), -s.time));
    l
}

/// Why a backup was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    Playing,
    ByHand,
    BeforeImport,
    BeforeRestore,
}
#[derive(Clone, Debug)]
pub struct Backup {
    pub dir: PathBuf,
    /// When, in seconds since 1970.
    pub time: i64,
    pub why: Why,
    pub saves: Vec<Save>,
}

/// All backups, the newest first.
pub fn backups(dir: &Path) -> Vec<Backup> {
    let mut l: Vec<Backup> = folders(dir)
        .into_iter()
        .filter_map(|d| {
            let name = d.file_name()?.to_string_lossy().into_owned();
            let saves = list(&d);
            let why = if name.contains("before-import") { Why::BeforeImport } else if name.contains("before-restore") { Why::BeforeRestore } else if name.contains("by-hand") { Why::ByHand } else { Why::Playing };
            (!saves.is_empty()).then_some(Backup { time: from_stamp(&name)?, why, saves, dir: d })
        })
        .collect();
    l.reverse();
    l
}

/// Copies a folder with all in it.
pub fn copy_tree(src: &Path, dst: &Path) -> io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for e in std::fs::read_dir(src)? {
        let e = e?;
        let to = dst.join(e.file_name());
        if e.file_type()?.is_dir() { copy_tree(&e.path(), &to)? } else { std::fs::copy(e.path(), &to).map(|_| ())? }
    }
    Ok(())
}
/// `src` in the place of `dst`: copied beside it whole, then the two change places, so that there is a whole one at any time. (What goes wrong leaves nothing behind.)
pub fn put(src: &Path, dst: &Path) -> io::Result<()> {
    let beside = |what: &str| dst.with_file_name(format!("{}.{what}", dst.file_name().unwrap_or_default().to_string_lossy()));
    let (new, old) = (beside("new"), beside("old"));
    for d in [&new, &old] {
        if d.exists() {
            std::fs::remove_dir_all(d)?;
        }
    }
    let r = copy_tree(src, &new).and_then(|()| if dst.exists() { std::fs::rename(dst, &old) } else { Ok(()) }).and_then(|()| {
        std::fs::rename(&new, dst).inspect_err(|_| {
            let _ = std::fs::rename(&old, dst);
        })
    });
    let _ = std::fs::remove_dir_all(if r.is_ok() { &old } else { &new });
    r
}

/// A copy of all saves, by the player's wish; its folder.
pub fn back_up(saves: &Path, backups_dir: &Path, stamp: &str) -> io::Result<PathBuf> {
    let l = list(&own(saves));
    if l.is_empty() {
        return Err(io::Error::new(io::ErrorKind::NotFound, "There are no saves."));
    }
    let to = free(backups_dir, &format!("{stamp}-by-hand"));
    for s in &l {
        copy_tree(&s.dir, &to.join(&s.name))?;
    }
    Ok(to)
}
fn free(dir: &Path, name: &str) -> PathBuf {
    (1..).map(|k| if k == 1 { dir.join(name) } else { dir.join(format!("{name}-{k}")) }).find(|d| !d.exists()).unwrap()
}

/// Puts saves (of a backup, or found by `find`) in the place of those there are, which are backed up first (`-before-<what>`). How many. All of them or none: where one can't be put there,
/// those before it are taken back.
pub fn bring(from: &[(PathBuf, String)], what: &str, saves: &Path, backups_dir: &Path, stamp: &str) -> io::Result<usize> {
    let own = own(saves);
    let kept = free(backups_dir, &format!("{stamp}-before-{what}"));
    for (_, name) in from.iter().filter(|f| own.join(&f.1).is_dir()) {
        copy_tree(&own.join(name), &kept.join(name)).inspect_err(|_| {
            // (Half of a backup is none.)
            let _ = std::fs::remove_dir_all(&kept);
        })?;
    }
    std::fs::create_dir_all(&own)?;
    for (i, (src, name)) in from.iter().enumerate() {
        put(src, &own.join(name)).inspect_err(|_| {
            for (_, name) in &from[..i] {
                let (was, now) = (kept.join(name), own.join(name));
                let _ = if was.is_dir() { put(&was, &now) } else { std::fs::remove_dir_all(&now) };
            }
        })?;
    }
    Ok(from.len())
}
/// A backup's saves back in their places.
pub fn restore(b: &Backup, saves: &Path, backups_dir: &Path, stamp: &str) -> io::Result<usize> {
    let l: Vec<_> = b.saves.iter().map(|s| (s.dir.clone(), s.name.clone())).collect();
    bring(&l, "restore", saves, backups_dir, stamp)
}

/// What a folder's save is called: by its own word (a console's param.sfo), else by the folder's name (a save tool's `<title>_<name>` too).
fn name_of(dir: &Path) -> Option<String> {
    if !dir.join(FILE).is_file() {
        return None;
    }
    let said = std::fs::read(dir.join("sce_sys").join("param.sfo")).ok().and_then(|b| sfo::parse_sfo(&b)).map(|m| sfo::text(&m, "SAVEDATA_DIRECTORY"));
    let folder = dir.file_name()?.to_string_lossy().into_owned();
    let folder = match folder.split_once('_') {
        Some((t, rest)) if t.starts_with("CUSA") => rest.to_string(),
        _ => folder,
    };
    [said, Some(folder)].into_iter().flatten().find(|n| n.starts_with(PREFIX) && n.len() <= 32 && n.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'))
}
/// A folder's own name, for a line that has to be short.
fn short(p: &Path) -> String {
    p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into_owned())
}
/// This game's saves in a folder the player chose (itself, and five deep: a copy of all the port keeps holds them in `saves\1\CUSA08809\`), each with its
/// name, and what was found that can't be used.
pub fn find(src: &Path) -> (Vec<(PathBuf, String)>, Vec<String>) {
    let (mut found, mut notes): (Vec<(PathBuf, String)>, Vec<String>) = Default::default();
    let (mut dirs, mut looked) = (vec![(src.to_path_buf(), 0)], 0);
    while let Some((d, depth)) = dirs.pop() {
        // (A whole disk was chosen: that far and no further.)
        looked += 1;
        if looked > 5000 {
            notes.push("There are too many folders in there. Choose one closer to the saves.".into());
            break;
        }
        if let Some(n) = name_of(&d) {
            if !found.iter().any(|(_, m)| *m == n) {
                found.push((d, n));
            }
            continue;
        }
        if d.join(FILE).is_file() {
            notes.push(format!("This is {}. The port needs Shadow of the Colossus.", short(&d)));
        }
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with("sdimg_") {
                notes.push(format!("{} is still encrypted. The port needs decrypted files.", short(&e.path())));
            } else if depth < 5 && e.file_type().is_ok_and(|t| t.is_dir()) && name != "sce_sys" && name != ".backup" && name != "pending-import" {
                dirs.push((e.path(), depth + 1));
            }
        }
    }
    found.sort_by(|a, b| a.1.cmp(&b.1));
    (found, notes)
}

/// What came of another folder for the saves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Moved {
    /// They are there already.
    Same,
    /// It holds saves of its own, which are played from now on.
    Others,
    /// The saves were copied there; the old ones stay where they were.
    Copied,
}
/// The saves and backups get another place (`from` and `to`: the folder of the saves, that of the backups). Nothing that lies there is written over.
pub fn move_to(from: (&Path, &Path), to: (&Path, &Path)) -> io::Result<Moved> {
    let real = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    fn any(d: &Path) -> bool {
        std::fs::read_dir(d).into_iter().flatten().flatten().any(|e| e.file_type().is_ok_and(|t| t.is_file()) || any(&e.path()))
    }
    if real(from.0) == real(to.0) {
        return Ok(Moved::Same);
    }
    if any(to.0) {
        return Ok(Moved::Others);
    }
    std::fs::create_dir_all(to.0)?;
    if from.0.is_dir() {
        copy_tree(from.0, to.0)?;
    }
    if from.1.is_dir() && !any(to.1) {
        copy_tree(from.1, to.1)?;
    }
    Ok(Moved::Copied)
}

/// When the newest backup was made (by its folder's time).
pub fn newest_backup_time(backups_dir: &Path) -> Option<SystemTime> {
    std::fs::read_dir(backups_dir).ok()?.flatten().filter_map(|e| e.metadata().ok()?.modified().ok()).max()
}

/// The oldest go, `keep` stay; none of those the player made.
pub fn prune(backups_dir: &Path, keep: usize) {
    let l: Vec<PathBuf> = folders(backups_dir).into_iter().filter(|d| !d.to_string_lossy().contains("by-hand")).collect();
    for d in l.iter().take(l.len().saturating_sub(keep)) {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// The console's other way of saving (one block of memory, `sdmemory`), which this game doesn't use: a copy of its files; so many backups stay.
pub fn backup_memory(mem: &Path, backups_dir: &Path, stamp: &str, keep: usize) -> io::Result<PathBuf> {
    let to = free(backups_dir, stamp);
    copy_tree(mem, &to.join("sdmemory"))?;
    prune(backups_dir, keep);
    Ok(to)
}

/// UTC time as `YYYYMMDD-HHMMSS`.
pub fn utc_stamp(t: SystemTime) -> String {
    let secs = t.duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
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
/// The seconds since 1970 a name beginning with such a time stands for.
pub fn from_stamp(s: &str) -> Option<i64> {
    let n = |r: std::ops::Range<usize>| s.get(r).filter(|t| t.bytes().all(|b| b.is_ascii_digit())).and_then(|t| t.parse::<i64>().ok());
    let (y, m, d) = (n(0..4)?, n(4..6)?, n(6..8)?);
    if s.as_bytes().get(8) != Some(&b'-') || !(1..=12).contains(&m) {
        return None;
    }
    // Days-from-civil (the same).
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some((era * 146097 + doe - 719468) * 86400 + n(9..11)? * 3600 + n(11..13)? * 60 + n(13..15)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn save(dir: &Path, what: &str, place: &str, time: i64) {
        std::fs::create_dir_all(dir.join("sce_sys")).unwrap();
        std::fs::write(dir.join(FILE), what).unwrap();
        let mut p = vec![0u8; PARAM];
        p[128..128 + place.len()].copy_from_slice(place.as_bytes());
        p[WRITTEN..WRITTEN + 8].copy_from_slice(&time.to_le_bytes());
        std::fs::write(dir.join("sce_sys").join("param.bin"), p).unwrap();
    }

    #[test]
    fn saves_are_backed_up_and_come_back() {
        let tmp = std::env::temp_dir().join(format!("sotc-config-saves-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let (saves, bk) = (tmp.join("saves"), tmp.join("save-backups"));
        assert!(back_up(&saves, &bk, "20261224-030000").is_err());
        let mine = own(&saves);
        save(&mine.join("SAVEDATA0ShadowProfile0"), "profile", "", 300);
        save(&mine.join("SAVEDATA0ShadowProgress0"), "old", "Shrine of Worship", 100);
        save(&mine.join("SAVEDATA0ShadowProgress1"), "new", "Forest", 200);
        std::fs::create_dir_all(mine.join(".backup")).unwrap();
        let l = list(&mine);
        assert_eq!(l.iter().map(|s| s.place.as_str()).collect::<Vec<_>>(), ["Forest", "Shrine of Worship", ""]);
        let b = back_up(&saves, &bk, "20261224-030000").unwrap();
        assert!(b.ends_with("20261224-030000-by-hand"));
        // Played on; then the backup comes back, and what was there is kept.
        std::fs::write(mine.join("SAVEDATA0ShadowProgress1").join(FILE), "newer").unwrap();
        let all = backups(&bk);
        assert_eq!((all.len(), all[0].why, all[0].saves.len()), (1, Why::ByHand, 3));
        assert_eq!(utc_stamp(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(all[0].time as u64)), "20261224-030000");
        assert_eq!(restore(&all[0], &saves, &bk, "20261224-040000").unwrap(), 3);
        assert_eq!(std::fs::read_to_string(mine.join("SAVEDATA0ShadowProgress1").join(FILE)).unwrap(), "new");
        let all = backups(&bk);
        assert_eq!((all.len(), all[0].why), (2, Why::BeforeRestore));
        assert_eq!(std::fs::read_to_string(all[0].dir.join("SAVEDATA0ShadowProgress1").join(FILE)).unwrap(), "newer");
        // What the player made stays, however many there are.
        prune(&bk, 0);
        assert_eq!(backups(&bk).len(), 1);
        // A copy of the whole folder is found, a console's folder names too.
        let (found, notes) = find(&saves);
        assert_eq!((found.len(), notes.len()), (3, 0));
        save(&tmp.join("in").join("CUSA08809_SAVEDATA0ShadowProgress4"), "ps4", "", 0);
        save(&tmp.join("in").join("CUSA00000_OTHER"), "other", "", 0);
        let (found, notes) = find(&tmp.join("in"));
        assert_eq!((found[0].1.as_str(), notes.len()), ("SAVEDATA0ShadowProgress4", 1));
        assert_eq!(bring(&found, "import", &saves, &bk, "20261224-050000").unwrap(), 1);
        assert_eq!(list(&mine).len(), 4);
        // All or none: the second of these isn't there any more, so the first one's place is as it was, and so is one that was empty.
        let gone = |n: &str| (tmp.join("gone"), n.to_string());
        for l in [vec![found[0].clone(), gone("SAVEDATA0ShadowProgress5")], vec![(found[0].0.clone(), "SAVEDATA0ShadowProgress6".into()), gone("SAVEDATA0ShadowProgress7")]] {
            std::fs::write(mine.join("SAVEDATA0ShadowProgress4").join(FILE), "mine").unwrap();
            assert!(bring(&l, "import", &saves, &bk, "20261224-060000").is_err());
            assert_eq!(std::fs::read_to_string(mine.join("SAVEDATA0ShadowProgress4").join(FILE)).unwrap(), "mine");
            assert_eq!(folders(&mine).len(), 5, "{:?}", folders(&mine));
        }
        // Another folder: copied where there is none yet, else left alone.
        let (to, bk2) = (tmp.join("other").join("saves"), tmp.join("other").join("save-backups"));
        assert_eq!(move_to((&saves, &bk), (&to, &bk2)).unwrap(), Moved::Copied);
        assert_eq!((list(&own(&to)).len(), list(&mine).len(), backups(&bk2).len()), (4, 4, backups(&bk).len()));
        assert_eq!((move_to((&saves, &bk), (&to, &bk2)).unwrap(), move_to((&saves, &bk), (&saves, &bk)).unwrap()), (Moved::Others, Moved::Same));
        let _ = std::fs::remove_dir_all(&tmp);
    }
    #[test]
    fn times_there_and_back() {
        for t in [0i64, 951_782_400, 1_760_529_600, 4_102_444_799] {
            assert_eq!(from_stamp(&utc_stamp(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(t as u64))), Some(t));
        }
        assert_eq!((from_stamp("nonsense"), from_stamp("20261224-xx0000")), (None, None));
    }
}
