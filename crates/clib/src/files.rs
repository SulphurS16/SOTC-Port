//! Files as C has them (`FILE`), over the port's.

use crate::text::bytes;
use crate::{EBADF, EINVAL, set_errno};
use std::collections::VecDeque;
use std::sync::Mutex;

pub fn table(l: &mut Vec<(&'static str, u64, bool)>) {
    functions!(l, fopen, freopen, fclose, fread, fwrite, fgets, fgetc, getc, ungetc, fputc, fputs, puts, putchar, fflush, fseek, ftell, rewind, fgetpos, feof, ferror, clearerr, setvbuf, remove, perror, strerror);
    l.push(("_Stdin", &STDIN as *const File as u64, true));
    l.push(("_Stdout", &STDOUT as *const File as u64, true));
    l.push(("_Stderr", &STDERR as *const File as u64, true));
}

/// How a file is opened: `r`, `w`, `a`, with `+` both ways, `x` only a new one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mode {
    pub read: bool,
    pub write: bool,
    pub make: bool,
    pub empty: bool,
    pub append: bool,
    pub only_new: bool,
}
impl Mode {
    pub fn of(m: &[u8]) -> Option<Mode> {
        let (first, both) = (*m.first()?, m.contains(&b'+'));
        let new = first != b'r';
        matches!(first, b'r' | b'w' | b'a').then(|| Mode { read: !new || both, write: new || both, make: new, empty: first == b'w', append: first == b'a', only_new: m.contains(&b'x') })
    }
}
/// The port's files, by a number each; what goes wrong as the console's error number.
pub trait Files {
    fn open(&self, path: &[u8], mode: Mode) -> Result<i32, i32>;
    fn close(&self, file: i32);
    fn read(&self, file: i32, to: &mut [u8]) -> Result<usize, i32>;
    fn write(&self, file: i32, from: &[u8]) -> Result<usize, i32>;
    /// From the beginning (0), from where it is (1), from the end (2); gives the new place.
    fn seek(&self, file: i32, by: i64, from: i32) -> Result<i64, i32>;
    fn remove(&self, path: &[u8]) -> Result<(), i32>;
    /// An error in words.
    fn say(&self, error: i32) -> &'static std::ffi::CStr;
}

enum Kind {
    Nothing,
    /// The console: for errors or not.
    Say(bool),
    File(i32),
}
struct State {
    kind: Kind,
    /// Read ahead and not asked for yet; given back.
    ahead: VecDeque<u8>,
    over: bool,
    wrong: bool,
    write: bool,
}
/// What a `FILE *` of the game's leads to; it never looks inside.
pub struct File(Mutex<State>);
impl File {
    const fn new(kind: Kind, write: bool) -> File {
        File(Mutex::new(State { kind, ahead: VecDeque::new(), over: false, wrong: false, write }))
    }
    fn with<T>(&self, f: impl FnOnce(&mut State) -> T) -> T {
        f(&mut self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }
    pub fn get(&self) -> Option<u8> {
        self.with(|s| s.get())
    }
    pub fn unget(&self, c: u8) {
        self.with(|s| {
            s.ahead.push_front(c);
            s.over = false;
        });
    }
    pub fn write(&self, b: &[u8]) -> usize {
        self.with(|s| s.write(b))
    }
}
static STDIN: File = File::new(Kind::Nothing, false);
static STDOUT: File = File::new(Kind::Say(false), true);
static STDERR: File = File::new(Kind::Say(true), true);
pub fn stdout() -> &'static File {
    &STDOUT
}
fn files() -> Option<&'static (dyn Files + Sync)> {
    crate::host().map(|h| h.files)
}

impl State {
    /// Fills up what is read ahead; false at the end or when it can't be read.
    fn more(&mut self) -> bool {
        let Kind::File(n) = self.kind else {
            self.over = true;
            return false;
        };
        let mut b = [0u8; 4096];
        match files().map_or(Err(EBADF), |f| f.read(n, &mut b)) {
            Ok(0) => self.over = true,
            Ok(k) => {
                self.ahead.extend(&b[..k]);
                return true;
            }
            Err(e) => {
                self.wrong = true;
                set_errno(e);
            }
        }
        false
    }
    fn get(&mut self) -> Option<u8> {
        if self.ahead.is_empty() && !self.more() {
            return None;
        }
        self.ahead.pop_front()
    }
    /// Where reading has got to is where the file is, before anything else is done with it.
    fn settle(&mut self) {
        if let (Kind::File(n), false) = (&self.kind, self.ahead.is_empty()) {
            if let Some(f) = files() {
                let _ = f.seek(*n, -(self.ahead.len() as i64), 1);
            }
            self.ahead.clear();
        }
    }
    fn write(&mut self, b: &[u8]) -> usize {
        self.settle();
        match self.kind {
            Kind::Say(error) => {
                if let Some(h) = crate::host() {
                    (h.say)(b, error);
                }
                b.len()
            }
            Kind::File(n) if self.write => {
                let mut at = 0;
                while at < b.len() {
                    match files().map_or(Err(EBADF), |f| f.write(n, &b[at..])) {
                        Ok(k) if k > 0 => at += k,
                        r => {
                            self.wrong = true;
                            set_errno(r.err().unwrap_or(EBADF));
                            break;
                        }
                    }
                }
                at
            }
            _ => {
                self.wrong = true;
                set_errno(EBADF);
                0
            }
        }
    }
    fn close(&mut self) {
        if let (Kind::File(n), Some(f)) = (&self.kind, files()) {
            f.close(*n);
        }
        self.kind = Kind::Nothing;
        self.ahead.clear();
    }
    fn seek(&mut self, by: i64, from: i32) -> Option<i64> {
        self.settle();
        let Kind::File(n) = self.kind else {
            set_errno(EBADF);
            return None;
        };
        match files().map_or(Err(EBADF), |f| f.seek(n, by, from)) {
            Ok(at) => {
                self.over = false;
                Some(at)
            }
            Err(e) => {
                set_errno(e);
                None
            }
        }
    }
}
unsafe fn open(path: *const u8, mode: *const u8) -> Option<State> {
    let (path, mode) = unsafe { (bytes(path), bytes(mode)) };
    let Some(m) = Mode::of(mode) else {
        set_errno(EINVAL);
        return None;
    };
    match files().map_or(Err(EBADF), |f| f.open(path, m)) {
        Ok(n) => Some(State { kind: Kind::File(n), ahead: VecDeque::new(), over: false, wrong: false, write: m.write }),
        Err(e) => {
            set_errno(e);
            None
        }
    }
}

game! {
fn fopen(path: *const u8, mode: *const u8) -> *mut File {
    open(path, mode).map_or(std::ptr::null_mut(), |s| Box::into_raw(Box::new(File(Mutex::new(s)))))
}
fn freopen(path: *const u8, mode: *const u8, f: *mut File) -> *mut File {
    (*f).with(|s| s.close());
    match open(path, mode) {
        Some(n) => {
            (*f).with(|s| *s = n);
            f
        }
        None => std::ptr::null_mut(),
    }
}
fn fclose(f: *mut File) -> i32 {
    if f.is_null() {
        return -1;
    }
    (*f).with(|s| s.close());
    if ![&STDIN as *const File, &STDOUT, &STDERR].contains(&(f as *const File)) {
        drop(Box::from_raw(f));
    }
    0
}
fn fread(to: *mut u8, size: usize, n: usize, f: *mut File) -> usize {
    let Some(all) = size.checked_mul(n).filter(|&a| a != 0) else { return 0 };
    let to = std::slice::from_raw_parts_mut(to, all);
    let got = (*f).with(|s| {
        let mut at = 0;
        while at < all {
            if s.ahead.is_empty() {
                // (Much at once goes straight to where it is wanted.)
                if let (Kind::File(k), true, Some(files)) = (&s.kind, all - at >= 4096, files()) {
                    match files.read(*k, &mut to[at..]) {
                        Ok(0) => s.over = true,
                        Ok(k) => {
                            at += k;
                            continue;
                        }
                        Err(e) => {
                            s.wrong = true;
                            set_errno(e);
                        }
                    }
                    break;
                }
                if !s.more() {
                    break;
                }
            }
            let k = s.ahead.len().min(all - at);
            for (t, c) in to[at..at + k].iter_mut().zip(s.ahead.drain(..k)) {
                *t = c;
            }
            at += k;
        }
        at
    });
    got / size
}
fn fwrite(from: *const u8, size: usize, n: usize, f: *mut File) -> usize {
    let Some(all) = size.checked_mul(n).filter(|&a| a != 0) else { return 0 };
    (*f).write(std::slice::from_raw_parts(from, all)) / size
}
fn fgets(to: *mut u8, room: i32, f: *mut File) -> *mut u8 {
    let mut n = 0;
    while n < room as isize - 1 {
        let Some(c) = (*f).get() else { break };
        *to.offset(n) = c;
        n += 1;
        if c == b'\n' {
            break;
        }
    }
    if n == 0 {
        return std::ptr::null_mut();
    }
    *to.offset(n) = 0;
    to
}
fn fgetc(f: *mut File) -> i32 {
    (*f).get().map_or(-1, |c| c as i32)
}
fn getc(f: *mut File) -> i32 {
    fgetc(f)
}
fn ungetc(c: i32, f: *mut File) -> i32 {
    if c != -1 {
        (*f).unget(c as u8);
    }
    c
}
fn fputc(c: i32, f: *mut File) -> i32 {
    if (*f).write(&[c as u8]) == 1 { c & 255 } else { -1 }
}
fn fputs(s: *const u8, f: *mut File) -> i32 {
    let b = bytes(s);
    if (*f).write(b) == b.len() { 0 } else { -1 }
}
fn puts(s: *const u8) -> i32 {
    let mut b = bytes(s).to_vec();
    b.push(b'\n');
    STDOUT.write(&b);
    0
}
fn putchar(c: i32) -> i32 {
    STDOUT.write(&[c as u8]);
    c & 255
}
/// (Nothing waits here to be written.)
fn fflush(f: *mut File) -> i32 {
    0
}
fn fseek(f: *mut File, by: i64, from: i32) -> i32 {
    if (*f).with(|s| s.seek(by, from)).is_some() { 0 } else { -1 }
}
fn ftell(f: *mut File) -> i64 {
    (*f).with(|s| s.seek(0, 1)).unwrap_or(-1)
}
fn rewind(f: *mut File) {
    (*f).with(|s| {
        s.seek(0, 0);
        s.wrong = false;
    });
}
fn fgetpos(f: *mut File, at: *mut [i64; 2]) -> i32 {
    let n = ftell(f);
    if n < 0 {
        return -1;
    }
    *at = [n, 0];
    0
}
fn feof(f: *mut File) -> i32 {
    (*f).with(|s| s.over && s.ahead.is_empty()) as i32
}
fn ferror(f: *mut File) -> i32 {
    (*f).with(|s| s.wrong) as i32
}
fn clearerr(f: *mut File) {
    (*f).with(|s| (s.over, s.wrong) = (false, false));
}
fn setvbuf(f: *mut File, at: *mut u8, how: i32, size: usize) -> i32 {
    0
}
fn remove(path: *const u8) -> i32 {
    match files().map_or(Err(EBADF), |f| f.remove(bytes(path))) {
        Ok(()) => 0,
        Err(e) => {
            set_errno(e);
            -1
        }
    }
}
fn strerror(e: i32) -> *const u8 {
    files().map_or(c"unknown error", |f| f.say(e)).as_ptr() as *const u8
}
fn perror(s: *const u8) {
    let e = crate::host().map_or(0, |h| *(h.errno)());
    let mut b = bytes(s).to_vec();
    if !b.is_empty() {
        b.extend(b": ");
    }
    b.extend(bytes(strerror(e)));
    b.push(b'\n');
    STDERR.write(&b);
}
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn modes() {
        let m = |s: &str| Mode::of(s.as_bytes()).map(|m| (m.read, m.write, m.make, m.empty, m.append));
        assert_eq!(m("rb"), Some((true, false, false, false, false)));
        assert_eq!(m("r+"), Some((true, true, false, false, false)));
        assert_eq!(m("w"), Some((false, true, true, true, false)));
        assert_eq!(m("a+b"), Some((true, true, true, false, true)));
        assert_eq!(m("q"), None);
    }
}
