//! Numbers out of text, what kind of character one is, and the one locale there is ("C").

use crate::text::Wide;
use crate::{EINVAL, ERANGE, set_errno};
use std::sync::OnceLock;

pub fn table(l: &mut Vec<(&'static str, u64, bool)>) {
    functions!(l, strtol, stoll = "_Stoll", stoul = "_Stoul", stoull = "_Stoull", strtoumax, strtod, atof, iswctype = "_Iswctype", wcstol, wcstoll, stod = "_Stod", wstod = "_WStod", wstof = "_WStof", ctype = "_Getpctype", tolower = "_Getptolower",
        toupper = "_Getptoupper", setlocale, localeconv, ldiv);
}

/// A character of a string, narrow or wide.
pub trait Unit: Copy + PartialEq + Default + 'static {
    fn of(c: u8) -> Self;
    fn wide(c: Wide) -> Self;
    fn code(self) -> u32;
    /// As a letter of ASCII, 0 for all others.
    fn ascii(self) -> u8 {
        if self.code() < 0x80 { self.code() as u8 } else { 0 }
    }
}
impl Unit for u8 {
    fn of(c: u8) -> u8 {
        c
    }
    fn wide(c: Wide) -> u8 {
        c as u8
    }
    fn code(self) -> u32 {
        self as u32
    }
}
impl Unit for Wide {
    fn of(c: u8) -> Wide {
        c as Wide
    }
    fn wide(c: Wide) -> Wide {
        c
    }
    fn code(self) -> u32 {
        self as u32
    }
}
pub fn space(c: u8) -> bool {
    matches!(c, b' ' | 9..=13)
}

/// A whole number at the beginning of a text.
pub struct Whole {
    pub minus: bool,
    pub value: u64,
    pub too_large: bool,
    /// How much of the text it is; 0: there is none.
    pub used: usize,
}
/// `get` gives the text's characters by their place (0 behind its end).
pub fn whole(get: &mut dyn FnMut(usize) -> u8, base: u32) -> Whole {
    let mut i = 0;
    let mut none = Whole { minus: false, value: 0, too_large: false, used: 0 };
    while space(get(i)) {
        i += 1;
    }
    match get(i) {
        b'-' => (none.minus, i) = (true, i + 1),
        b'+' => i += 1,
        _ => {}
    }
    if base == 1 || base > 36 {
        return none;
    }
    let mut base = base;
    let hex = |get: &mut dyn FnMut(usize) -> u8, i: usize| get(i) == b'0' && get(i + 1) | 32 == b'x';
    if (base == 0 || base == 16) && hex(get, i) {
        if get(i + 2).is_ascii_hexdigit() {
            (base, i) = (16, i + 2);
        } else {
            return none;
        }
    } else if base == 0 {
        base = if get(i) == b'0' { 8 } else { 10 };
    }
    let (from, mut value, mut too_large) = (i, 0u64, false);
    while let Some(d) = (get(i) as char).to_digit(36).filter(|&d| d < base) {
        let (v, o) = value.overflowing_mul(base as u64);
        let (v, p) = v.overflowing_add(d as u64);
        (value, too_large, i) = (v, too_large | o | p, i + 1);
    }
    Whole { minus: none.minus, value, too_large, used: if i == from { 0 } else { i } }
}
unsafe fn signed<T: Unit>(s: *const T, end: *mut *mut T, base: i32) -> i64 {
    let w = whole(&mut |i| unsafe { *s.add(i) }.ascii(), base as u32);
    if !end.is_null() {
        unsafe { *end = s.add(w.used) as *mut T };
    }
    let most = i64::MAX as u64 + w.minus as u64;
    if w.too_large || w.value > most {
        set_errno(ERANGE);
        return if w.minus { i64::MIN } else { i64::MAX };
    }
    if w.minus { (w.value as i64).wrapping_neg() } else { w.value as i64 }
}
unsafe fn unsigned<T: Unit>(s: *const T, end: *mut *mut T, base: i32) -> u64 {
    let w = whole(&mut |i| unsafe { *s.add(i) }.ascii(), base as u32);
    if !end.is_null() {
        unsafe { *end = s.add(w.used) as *mut T };
    }
    if w.too_large {
        set_errno(ERANGE);
        return u64::MAX;
    }
    if w.minus { w.value.wrapping_neg() } else { w.value }
}

/// A number with a fraction at the beginning of a text, as plain letters for Rust's own reading (which rounds rightly), and how much of the text it is.
pub fn fraction(get: &mut dyn FnMut(usize) -> u8) -> (Fraction, usize) {
    let mut i = 0;
    while space(get(i)) {
        i += 1;
    }
    let minus = get(i) == b'-';
    if minus || get(i) == b'+' {
        i += 1;
    }
    let word = |get: &mut dyn FnMut(usize) -> u8, i: usize, w: &[u8]| w.iter().enumerate().all(|(k, c)| get(i + k) | 32 == *c);
    if word(get, i, b"inf") {
        return (Fraction::Plain(minus, f64::INFINITY), i + if word(get, i, b"infinity") { 8 } else { 3 });
    }
    if word(get, i, b"nan") {
        let mut n = 3;
        if get(i + 3) == b'(' {
            let mut k = i + 4;
            while get(k).is_ascii_alphanumeric() || get(k) == b'_' {
                k += 1;
            }
            if get(k) == b')' {
                n = k + 1 - i;
            }
        }
        return (Fraction::Plain(minus, f64::NAN), i + n);
    }
    let hex = get(i) == b'0' && get(i + 1) | 32 == b'x' && (get(i + 2).is_ascii_hexdigit() || get(i + 2) == b'.' && get(i + 3).is_ascii_hexdigit());
    if hex {
        i += 2;
    }
    let digit = |c: u8| if hex { c.is_ascii_hexdigit() } else { c.is_ascii_digit() };
    let (mut digits, mut any, mut point, mut down) = (String::new(), false, false, 0i64);
    loop {
        let c = get(i);
        if digit(c) {
            any = true;
            digits.push(c as char);
            down += point as i64;
        } else if c == b'.' && !point {
            point = true;
        } else {
            break;
        }
        i += 1;
    }
    if !any {
        return (Fraction::None, 0);
    }
    let mut power = 0i64;
    if get(i) | 32 == if hex { b'p' } else { b'e' } {
        let down = get(i + 1) == b'-';
        let mut k = i + 1 + (down || get(i + 1) == b'+') as usize;
        if get(k).is_ascii_digit() {
            while get(k).is_ascii_digit() {
                power = (power * 10 + (get(k) - b'0') as i64).min(1 << 40);
                k += 1;
            }
            if down {
                power = -power;
            }
            i = k;
        }
    }
    (if hex { Fraction::Hex(minus, digits, power - 4 * down) } else { Fraction::Digits(minus, digits, power - down) }, i)
}
pub enum Fraction {
    None,
    Plain(bool, f64),
    /// Digits, and the power of ten they are to be taken times.
    Digits(bool, String, i64),
    /// The same with sixteen as the base and a power of two.
    Hex(bool, String, i64),
}
impl Fraction {
    /// Times ten to the `scale`.
    pub fn double(&self, scale: i64) -> f64 {
        let (minus, v) = match self {
            Fraction::None => return 0.0,
            Fraction::Plain(m, v) => (*m, *v),
            Fraction::Digits(m, d, p) => (*m, format!("{d}e{}", p + scale.clamp(-1 << 40, 1 << 40)).parse().unwrap_or(0.0)),
            Fraction::Hex(m, d, p) => (*m, hexadecimal(d, *p) * 10f64.powi(scale.clamp(-9999, 9999) as i32)),
        };
        if minus { -v } else { v }
    }
    pub fn single(&self, scale: i64) -> f32 {
        match self {
            // (Rounded once: by way of a double it would be twice.)
            Fraction::Digits(m, d, p) => {
                let v: f32 = format!("{d}e{}", p + scale.clamp(-1 << 40, 1 << 40)).parse().unwrap_or(0.0);
                if *m { -v } else { v }
            }
            _ => self.double(scale) as f32,
        }
    }
}
fn hexadecimal(digits: &str, mut power: i64) -> f64 {
    // The first sixteen digits that count, and whether anything follows.
    let (mut m, mut rest) = (0u64, false);
    for d in digits.bytes().map(|c| (c as char).to_digit(16).unwrap_or(0) as u64) {
        if m >> 60 == 0 {
            m = m << 4 | d;
        } else {
            rest |= d != 0;
            power += 4;
        }
    }
    let m = if m >> 60 != 0 { m | rest as u64 } else { m };
    libm::scalbn(m as f64, power.clamp(-3000, 3000) as i32)
}
unsafe fn real<T: Unit>(s: *const T, end: *mut *mut T) -> Fraction {
    let (f, used) = fraction(&mut |i| unsafe { *s.add(i) }.ascii());
    if !end.is_null() {
        unsafe { *end = s.add(used) as *mut T };
    }
    f
}
fn in_range(f: &Fraction, v: f64) {
    if let Fraction::Digits(_, d, _) = f
        && (v.is_infinite() || v == 0.0 && d.bytes().any(|c| c != b'0'))
    {
        set_errno(ERANGE);
    }
}

#[repr(C)]
pub struct Divided {
    pub quotient: i64,
    pub rest: i64,
}

game! {
fn strtol(s: *const u8, end: *mut *mut u8, base: i32) -> i64 {
    signed(s, end, base)
}
fn stoll(s: *const u8, end: *mut *mut u8, base: i32) -> i64 {
    signed(s, end, base)
}
fn stoul(s: *const u8, end: *mut *mut u8, base: i32) -> u64 {
    unsigned(s, end, base)
}
fn stoull(s: *const u8, end: *mut *mut u8, base: i32) -> u64 {
    unsigned(s, end, base)
}
fn strtoumax(s: *const u8, end: *mut *mut u8, base: i32) -> u64 {
    unsigned(s, end, base)
}
fn wcstol(s: *const Wide, end: *mut *mut Wide, base: i32) -> i64 {
    signed(s, end, base)
}
fn wcstoll(s: *const Wide, end: *mut *mut Wide, base: i32) -> i64 {
    signed(s, end, base)
}
/// `strtod`, times ten to the `scale`.
fn stod(s: *const u8, end: *mut *mut u8, scale: i64) -> f64 {
    let f = real(s, end);
    let v = f.double(scale);
    in_range(&f, v);
    v
}
fn strtod(s: *const u8, end: *mut *mut u8) -> f64 {
    stod(s, end, 0)
}
fn atof(s: *const u8) -> f64 {
    stod(s, std::ptr::null_mut(), 0)
}
/// Whether a wide character is of a kind, by the kind's number: 1 letters and digits, 2 letters, 3 control characters, 4 digits, 5 what leaves a mark, 6 small letters, 7 what can be printed,
/// 8 marks, 9 room, 10 capital letters, 11 the digits up to F, 12 a blank or a tab. (Beyond ASCII none is of any, as in Sony's.)
fn iswctype(c: u32, kind: i32) -> i32 {
    let Some(c) = char::from_u32(c).filter(char::is_ascii).map(|c| c as u8) else { return 0 };
    (match kind {
        1 => c.is_ascii_alphanumeric(),
        2 => c.is_ascii_alphabetic(),
        3 => c.is_ascii_control(),
        4 => c.is_ascii_digit(),
        5 => c.is_ascii_graphic(),
        6 => c.is_ascii_lowercase(),
        7 => c.is_ascii_graphic() || c == b' ',
        8 => c.is_ascii_punctuation(),
        9 => c == b' ' || (9..=13).contains(&c),
        10 => c.is_ascii_uppercase(),
        11 => c.is_ascii_hexdigit(),
        12 => c == b' ' || c == 9,
        _ => false,
    }) as i32
}
fn wstod(s: *const Wide, end: *mut *mut Wide, scale: i64) -> f64 {
    let f = real(s, end);
    let v = f.double(scale);
    in_range(&f, v);
    v
}
fn wstof(s: *const Wide, end: *mut *mut Wide, scale: i64) -> f32 {
    let f = real(s, end);
    let v = f.single(scale);
    in_range(&f, v as f64);
    v
}
fn ldiv(a: i64, b: i64) -> Divided {
    Divided { quotient: a.wrapping_div(b), rest: a.wrapping_rem(b) }
}

/// Kinds of characters by their number, -1 to 255.
fn ctype() -> *const i16 {
    tables().0.as_ptr().add(1)
}
fn tolower() -> *const i16 {
    tables().1.as_ptr().add(1)
}
fn toupper() -> *const i16 {
    tables().2.as_ptr().add(1)
}
/// Only "C", under this name or none.
fn setlocale(what: i32, name: *const u8) -> *const u8 {
    if !(0..=8).contains(&what) || !name.is_null() && !matches!(crate::text::bytes(name), b"" | b"C") {
        set_errno(EINVAL);
        return std::ptr::null();
    }
    c"C".as_ptr() as *const u8
}
fn localeconv() -> *const Conventions {
    &CONVENTIONS
}
}

type Tables = ([i16; 257], [i16; 257], [i16; 257]);
fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let (mut kind, mut low, mut up) = ([0i16; 257], [-1i16; 257], [-1i16; 257]);
        for c in 0..=255u8 {
            let i = c as usize + 1;
            kind[i] = match c {
                b'\t' => 0x4C0,
                10..=13 => 0xC0,
                0..=31 | 127 => 0x80,
                b' ' => 0x04,
                b'0'..=b'9' => 0x20 | 1,
                b'A'..=b'F' => 0x02 | 1,
                b'G'..=b'Z' => 0x02,
                b'a'..=b'f' => 0x10 | 1,
                b'g'..=b'z' => 0x10,
                33..=126 => 0x08,
                _ => 0,
            };
            low[i] = c.to_ascii_lowercase() as i16;
            up[i] = c.to_ascii_uppercase() as i16;
        }
        (kind, low, up)
    })
}

/// (As the original lays it out: money first, the point's text at 0x48.)
#[repr(C)]
pub struct Conventions {
    money: [Text; 7],
    signs: [u8; 16],
    point: Text,
    rest: [Text; 4],
    words: [Text; 2],
    more: [Text; 2],
    name: Text,
}
#[repr(transparent)]
#[derive(Clone, Copy)]
struct Text(*const u8);
// SAFETY: texts of the program's own, never written.
unsafe impl Sync for Conventions {}
const NOTHING: Text = Text(c"".as_ptr() as *const u8);
static CONVENTIONS: Conventions = Conventions {
    money: [NOTHING; 7],
    signs: [127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 127, 0, 0],
    point: Text(c".".as_ptr() as *const u8),
    rest: [NOTHING; 4],
    words: [Text(c"false".as_ptr() as *const u8), Text(c"true".as_ptr() as *const u8)],
    more: [NOTHING; 2],
    name: Text(c"C".as_ptr() as *const u8),
};

#[cfg(test)]
mod tests {
    use super::*;
    fn end(s: &std::ffi::CStr, base: i32) -> (i64, usize) {
        let mut e = std::ptr::null_mut();
        let p = s.as_ptr() as *const u8;
        let v = unsafe { strtol(p, &mut e, base) };
        (v, e as usize - p as usize)
    }
    #[test]
    fn whole_numbers() {
        assert_eq!(end(c"  -42x", 10), (-42, 5));
        assert_eq!(end(c"0x1Fg", 0), (31, 4));
        assert_eq!(end(c"0x1Fg", 16), (31, 4));
        assert_eq!(end(c"0777", 0), (511, 4));
        assert_eq!(end(c"zz", 36), (35 * 36 + 35, 2));
        assert_eq!(end(c"none", 10), (0, 0));
        assert_eq!(end(c"9223372036854775808", 10).0, i64::MAX);
        assert_eq!(end(c"-9223372036854775808", 10).0, i64::MIN);
        assert_eq!(unsafe { stoul(c"-1".as_ptr() as *const u8, std::ptr::null_mut(), 10) }, u64::MAX);
    }
    #[test]
    fn numbers_with_a_fraction() {
        for (s, v, n) in [("1.5", 1.5, 3), ("  -.25e2,", -25.0, 8), ("1e", 1.0, 1), ("0x1.8p3", 12.0, 7), ("inf", f64::INFINITY, 3), ("0.1", 0.1, 3), (".", 0.0, 0), ("1e400", f64::INFINITY, 5), ("0x", 0.0, 1)] {
            let t = std::ffi::CString::new(s).unwrap();
            let mut e = std::ptr::null_mut();
            let p = t.as_ptr() as *const u8;
            assert_eq!(unsafe { stod(p, &mut e, 0) }, v, "{s}");
            assert_eq!(e as usize - p as usize, n, "{s}");
        }
        assert_eq!(unsafe { stod(c"25".as_ptr() as *const u8, std::ptr::null_mut(), -1) }, 2.5);
    }
    #[test]
    fn the_point_is_where_the_game_looks() {
        assert_eq!(std::mem::offset_of!(Conventions, point), 0x48);
    }
}
