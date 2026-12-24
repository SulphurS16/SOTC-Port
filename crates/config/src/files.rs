//! Files that are there and can't be read right now: the system has no memory left, a virus scanner or another program holds them.
//! Such a file is not a missing one. Whoever took it for one began it anew, and what it held was gone: a player's save, keys,
//! achievements, the programs prepared ahead. (Two starts on a PC with full memory did that to 330 MB of kept programs, 2026-12-24;
//! another port made a part of its own of the cure, `crates/files`, from which this one comes.)
//!
//! So: tried again for a moment (`again`), and then said to be unreadable, which is never a reason to write over it.

use std::io;
use std::path::Path;
use std::time::Duration;

/// How often something is tried, and how long is waited in between: a third of a second in all.
const TRIES: u32 = 10;
const WAIT: Duration = Duration::from_millis(35);

/// Whether an error says what the file is, and not what the system is up to just now: trying again changes nothing.
fn settled(e: &io::Error) -> bool {
    use io::ErrorKind::*;
    matches!(e.kind(), NotFound | UnexpectedEof | InvalidData | InvalidInput | InvalidFilename | NotADirectory | AlreadyExists | Unsupported)
}

/// `f`, and again a few times while the system refuses.
pub fn again<T>(mut f: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    for _ in 1..TRIES {
        match f() {
            Err(e) if !settled(&e) => std::thread::sleep(WAIT),
            r => return r,
        }
    }
    f()
}

/// All of a file; None: there is none. `Err`: it is there and can't be read now, so nothing may be written over it.
pub fn read(path: &Path) -> io::Result<Option<Vec<u8>>> {
    match again(|| std::fs::read(path)) {
        Ok(b) => Ok(Some(b)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// The same as text. What isn't text in it becomes a sign for that, and the rest stays readable.
pub fn read_text(path: &Path) -> io::Result<Option<String>> {
    Ok(read(path)?.map(|b| match String::from_utf8(b) {
        Ok(s) => s,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    }))
}

/// Whether it is there, asked again while the system can't tell. (`Path::exists` says no then, and a player's save was taken for none.)
pub fn there(path: &Path) -> bool {
    again(|| path.try_exists()).unwrap_or_else(|e| !settled(&e))
}

/// One read out of an open file at a place, waited for up to three seconds while the system refuses it: no memory or room for it now, or another program
/// holds that part. (What asks for it is mostly the game, which takes a failed read for data, half loaded.)
pub fn patiently(mut read: impl FnMut() -> io::Result<usize>) -> io::Result<usize> {
    let mut n = 0;
    loop {
        match read() {
            // (Windows' numbers: not enough memory (8, 14), resources (1450), room to promise (1455); shared or locked by another (32, 33). Others have their own.)
            Err(e) if n < 300 && (matches!(e.kind(), io::ErrorKind::OutOfMemory | io::ErrorKind::Interrupted) || cfg!(windows) && matches!(e.raw_os_error(), Some(8 | 14 | 32 | 33 | 1450 | 1455))) => {
                n += 1;
                std::thread::sleep(Duration::from_millis(10));
            }
            r => return r,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_file_and_one_that_cant_be_read() {
        let d = std::env::temp_dir().join(format!("sotc-config-files-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("a.txt");
        assert!(read(&p).unwrap().is_none() && !there(&p));
        // (A folder in its place: there, and not to be read as a file on any system.)
        std::fs::create_dir(&p).unwrap();
        assert!(read(&p).is_err() && there(&p));
        std::fs::remove_dir(&p).unwrap();
        std::fs::write(&p, b"one\xfftwo").unwrap();
        assert_eq!(read_text(&p).unwrap().unwrap(), "one\u{fffd}two");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn what_is_refused_for_a_moment_comes() {
        let mut n = 0;
        let r = again(|| {
            n += 1;
            if n < 4 { Err(io::Error::from_raw_os_error(1450)) } else { Ok(n) }
        });
        assert_eq!(r.unwrap(), 4);
        // What is settled isn't waited for.
        let mut n = 0;
        assert!(again(|| -> io::Result<()> { n += 1; Err(io::ErrorKind::NotFound.into()) }).is_err());
        assert_eq!(n, 1);
        let (t, mut n) = (std::time::Instant::now(), 0);
        assert!(!there(Path::new("a\\b:*?")) && t.elapsed() < WAIT * 4);
        #[cfg(windows)]
        assert_eq!(patiently(|| { n += 1; if n < 5 { Err(io::Error::from_raw_os_error(1450)) } else { Ok(n) } }).unwrap(), 5);
        assert!(patiently(|| { n += 1; Err(io::ErrorKind::UnexpectedEof.into()) }).is_err() && n <= 6);
    }
}
