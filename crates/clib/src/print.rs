//! Text from numbers: `printf` and its kin, narrow and wide.

use crate::files::{self, File};
use crate::number::Unit;
use crate::text::{Wide, wcslen};

pub fn table(l: &mut Vec<(&'static str, u64, bool)>) {
    functions!(l, printf, vprintf, wprintf, fprintf, vfprintf, sprintf, vsprintf, snprintf, vsnprintf, sprintf_s, vsprintf_s, swprintf, swprintf_s);
}

/// A function's further arguments, as System V hands them on (`va_list`). What prints or reads by a list it was given takes a copy of it, as Sony's library does: Shadow of the Colossus
/// measures a text and then prints it by the same list.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Rest {
    /// How far the kept registers have been read: whole numbers up to 48, others up to 176.
    pub whole: u32,
    pub real: u32,
    /// What went by the stack, and the registers.
    pub stack: *const u8,
    pub kept: *const u8,
}
impl Rest {
    unsafe fn stacked<T: Copy>(&mut self, size: usize) -> T {
        unsafe {
            let v = (self.stack as *const T).read_unaligned();
            self.stack = self.stack.add(size);
            v
        }
    }
    pub unsafe fn next(&mut self) -> u64 {
        unsafe {
            if self.whole < 48 {
                let v = *(self.kept.add(self.whole as usize) as *const u64);
                self.whole += 8;
                v
            } else {
                self.stacked(8)
            }
        }
    }
    pub unsafe fn real(&mut self) -> f64 {
        unsafe {
            if self.real < 176 {
                let v = *(self.kept.add(self.real as usize) as *const f64);
                self.real += 16;
                v
            } else {
                self.stacked(8)
            }
        }
    }
    /// A `long double`: ten bytes of the processor's own, in sixteen.
    pub unsafe fn long_real(&mut self) -> f64 {
        self.stack = ((self.stack as usize + 15) & !15) as *const u8;
        let v: u128 = unsafe { self.stacked(16) };
        let (m, e) = (v as u64, (v >> 64) as u16);
        let x = match e & 0x7FFF {
            0x7FFF if m << 1 == 0 => f64::INFINITY,
            0x7FFF => f64::NAN,
            p => libm::scalbn(m as f64, p as i32 - 16383 - 63),
        };
        if e >> 15 != 0 { -x } else { x }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Size {
    Byte,
    Short,
    Int,
    Long,
    LongReal,
}
#[derive(Clone, Copy)]
struct Field {
    left: bool,
    plus: bool,
    blank: bool,
    other: bool,
    zero: bool,
    wide: usize,
    exact: Option<usize>,
    size: Size,
}

struct Out<'a, U> {
    to: &'a mut dyn FnMut(&[U]),
    total: usize,
}
impl<U: Unit> Out<'_, U> {
    fn put(&mut self, s: &[U]) {
        self.total += s.len();
        (self.to)(s);
    }
    fn fill(&mut self, n: usize, c: u8) {
        let some = [U::of(c); 32];
        let mut left = n;
        while left > 0 {
            let k = left.min(32);
            self.put(&some[..k]);
            left -= k;
        }
    }
    fn letters(&mut self, s: &str) {
        for c in s.bytes() {
            self.put(&[U::of(c)]);
        }
    }
}
/// What stands before a number (sign, 0x) and its digits, in the field's width.
fn fill<U: Unit>(out: &mut Out<U>, f: &Field, before: &str, s: &str) {
    let gap = f.wide.saturating_sub(before.len() + s.len());
    if !f.left && !f.zero {
        out.fill(gap, b' ');
    }
    out.letters(before);
    if !f.left && f.zero {
        out.fill(gap, b'0');
    }
    out.letters(s);
    if f.left {
        out.fill(gap, b' ');
    }
}
/// A whole number: at least as many digits as are asked for; a zero of which none are asked for has none.
fn whole<U: Unit>(out: &mut Out<U>, f: &Field, before: &str, digits: &str, none: bool) {
    match f.exact {
        None => fill(out, f, before, digits),
        Some(0) if none => fill(out, &Field { zero: false, ..*f }, before, ""),
        Some(n) => fill(out, &Field { zero: false, ..*f }, before, &format!("{digits:0>n$}")),
    }
}
fn text<U: Unit>(out: &mut Out<U>, f: &Field, s: impl Iterator<Item = U> + Clone) {
    let gap = f.wide.saturating_sub(s.clone().count());
    if !f.left {
        out.fill(gap, if f.zero { b'0' } else { b' ' });
    }
    for c in s {
        out.put(&[c]);
    }
    if f.left {
        out.fill(gap, b' ');
    }
}
/// `v` with `n` digits behind the point, or (`power`) as d.ddde5. What lies in the very middle between two goes up, as the original has it; Rust takes the even one.
fn rounded(v: f64, n: usize, power: bool) -> String {
    let say = |n: usize| if power { format!("{v:.n$e}") } else { format!("{v:.n$}") };
    let s = say(n);
    let digits = |s: &str| s.split('e').next().unwrap_or("").to_string();
    let far = digits(&say(n + 30));
    let (kept, rest) = far.split_at(far.len() - 30);
    if !rest.starts_with('5') || rest[1..].bytes().any(|c| c != b'0') {
        return s;
    }
    // Up from what is kept: the last digit that isn't a nine, and zeros behind it.
    let mut d: Vec<u8> = kept.trim_end_matches('.').bytes().collect();
    let mut i = d.len();
    loop {
        if i == 0 {
            d.insert(0, b'1');
            break;
        }
        i -= 1;
        match d[i] {
            b'.' => {}
            b'9' => d[i] = b'0',
            _ => {
                d[i] += 1;
                break;
            }
        }
    }
    let up = String::from_utf8(d).unwrap_or_default();
    match s.split_once('e') {
        Some((_, e)) if power => match up.strip_prefix("10") {
            // (9.5 became 10: one power more.)
            Some(z) => format!("1{}e{}", if n == 0 { String::new() } else { format!(".0{}", &z.trim_start_matches('.')[..n - 1]) }, e.parse::<i32>().unwrap_or(0)),
            None => format!("{up}e{}", say(n + 30).split_once('e').map_or("0", |x| x.1)),
        },
        _ => up,
    }
}
/// A number with a fraction, without its sign: `kind` is f, e, g or a; `other` keeps the point and the zeros behind it.
fn real(v: f64, kind: u8, exact: Option<usize>, other: bool) -> String {
    if !v.is_finite() {
        return if v.is_nan() { "nan" } else { "inf" }.into();
    }
    // d.ddd, and the power of ten.
    let parts = |n: usize| {
        let s = rounded(v, n, true);
        let (m, e) = s.split_once('e').unwrap();
        (m.to_string(), e.parse::<i32>().unwrap())
    };
    let power = |mut m: String, e: i32| {
        if other && !m.contains('.') {
            m.push('.');
        }
        format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
    };
    let n = exact.unwrap_or(6);
    match kind {
        b'f' => {
            let s = rounded(v, n, false);
            if other && n == 0 { s + "." } else { s }
        }
        b'e' => {
            let (m, e) = parts(n);
            power(m, e)
        }
        b'g' => {
            let n = n.max(1);
            let (m, e) = parts(n - 1);
            let trim = |s: String| if other || !s.contains('.') { s } else { s.trim_end_matches('0').trim_end_matches('.').to_string() };
            if e < -4 || e >= n as i32 {
                power(trim(m), e)
            } else {
                let k = (n as i32 - 1 - e) as usize;
                let s = rounded(v, k, false);
                if other && k == 0 { s + "." } else { trim(s) }
            }
        }
        _ => {
            // Sixteen as the base: 0x1.8p+3.
            let (mut m, mut e) = libm::frexp(v);
            if v != 0.0 {
                (m, e) = (m * 2.0, e - 1);
            }
            let bits = (m * (1u64 << 52) as f64) as u64;
            let (mut whole, mut rest) = (bits >> 52, bits & ((1 << 52) - 1));
            let mut digits = 13;
            if let Some(n) = exact.filter(|&n| n < 13) {
                let cut = 52 - 4 * n as u32;
                let all = whole << 52 | rest;
                let (kept, half) = (all >> cut, all & ((1 << cut) - 1));
                let kept = kept + (half > 1 << (cut - 1) || half == 1 << (cut - 1) && kept & 1 != 0) as u64;
                (whole, rest) = (kept >> (4 * n), if n == 0 { 0 } else { kept & ((1 << (4 * n)) - 1) });
                digits = n;
            }
            let mut s = if digits == 0 { String::new() } else { format!("{rest:0digits$x}") };
            match exact {
                None => s.truncate(s.trim_end_matches('0').len()),
                Some(n) => s.extend(std::iter::repeat_n('0', n.saturating_sub(13))),
            }
            format!("0x{whole}{}{s}p{e:+}", if s.is_empty() && !other { "" } else { "." })
        }
    }
}

/// How the C locale writes a wide character in bytes, and reads it.
pub fn narrow(c: Wide, to: &mut Vec<u8>) {
    match char::from_u32(c as u32) {
        Some(c) => to.extend(c.encode_utf8(&mut [0; 4]).as_bytes()),
        None => to.push(b'?'),
    }
}

/// Writes by a format; gives how many characters came out.
pub unsafe fn write<U: Unit>(out: &mut dyn FnMut(&[U]), format: *const U, args: &mut Rest) -> i32 {
    let mut out = Out { to: out, total: 0 };
    let mut p = format;
    // SAFETY: a text that ends with a zero; what the format asks for is what was given.
    unsafe {
        loop {
            let from = p;
            while *p != U::default() && *p != U::of(b'%') {
                p = p.add(1);
            }
            if p != from {
                out.put(std::slice::from_raw_parts(from, p.offset_from(from) as usize));
            }
            if *p == U::default() {
                break;
            }
            p = p.add(1);
            let mut f = Field { left: false, plus: false, blank: false, other: false, zero: false, wide: 0, exact: None, size: Size::Int };
            loop {
                match (*p).ascii() {
                    b'-' => f.left = true,
                    b'+' => f.plus = true,
                    b' ' => f.blank = true,
                    b'#' => f.other = true,
                    b'0' => f.zero = true,
                    _ => break,
                }
                p = p.add(1);
            }
            let number = |p: &mut *const U, args: &mut Rest| -> i64 {
                if (**p).ascii() == b'*' {
                    *p = p.add(1);
                    return args.next() as i32 as i64;
                }
                let mut n = 0i64;
                while (**p).ascii().is_ascii_digit() {
                    n = (n * 10 + ((**p).ascii() - b'0') as i64).min(i32::MAX as i64);
                    *p = p.add(1);
                }
                n
            };
            let w = number(&mut p, args);
            (f.left, f.wide) = (f.left || w < 0, w.unsigned_abs() as usize);
            if (*p).ascii() == b'.' {
                p = p.add(1);
                f.exact = usize::try_from(number(&mut p, args)).ok();
            }
            loop {
                f.size = match (*p).ascii() {
                    b'h' if f.size == Size::Short => Size::Byte,
                    b'h' => Size::Short,
                    b'l' | b'j' | b'z' | b't' | b'q' => Size::Long,
                    b'L' => Size::LongReal,
                    _ => break,
                };
                p = p.add(1);
            }
            let c = (*p).ascii();
            if *p == U::default() {
                break;
            }
            p = p.add(1);
            match c {
                b'd' | b'i' => {
                    let v = args.next();
                    let v = match f.size {
                        Size::Byte => v as i8 as i64,
                        Size::Short => v as i16 as i64,
                        Size::Int => v as i32 as i64,
                        _ => v as i64,
                    };
                    let sign = if v < 0 { "-" } else if f.plus { "+" } else if f.blank { " " } else { "" };
                    whole(&mut out, &f, sign, &v.unsigned_abs().to_string(), v == 0);
                }
                b'u' | b'x' | b'X' | b'o' | b'b' => {
                    let v = args.next();
                    let v = match f.size {
                        Size::Byte => v as u8 as u64,
                        Size::Short => v as u16 as u64,
                        Size::Int => v as u32 as u64,
                        _ => v,
                    };
                    let digits = match c {
                        b'u' => v.to_string(),
                        b'x' => format!("{v:x}"),
                        b'X' => format!("{v:X}"),
                        b'o' => format!("{v:o}"),
                        _ => format!("{v:b}"),
                    };
                    let before = match c {
                        b'x' if f.other && v != 0 => "0x",
                        b'X' if f.other && v != 0 => "0X",
                        b'o' if f.other && v != 0 && f.exact.unwrap_or(0) <= digits.len() => "0",
                        _ => "",
                    };
                    whole(&mut out, &f, before, &digits, v == 0 && !(c == b'o' && f.other));
                }
                b'p' => {
                    let v = args.next();
                    whole(&mut out, &Field { exact: None, ..f }, "", &format!("{v:x}"), false);
                }
                b'c' | b'C' => {
                    let v = args.next();
                    f.zero = false;
                    if size_of::<U>() == 1 && (f.size == Size::Long || c == b'C') {
                        let mut b = Vec::new();
                        narrow(v as Wide, &mut b);
                        text(&mut out, &f, b.iter().map(|&c| U::of(c)));
                    } else if size_of::<U>() == 2 && (f.size == Size::Long || c == b'C') {
                        text(&mut out, &f, std::iter::once(U::wide(v as Wide)));
                    } else {
                        text(&mut out, &f, std::iter::once(U::of(v as u8)));
                    }
                }
                b's' | b'S' => {
                    let s = args.next();
                    let most = f.exact.unwrap_or(usize::MAX);
                    if s == 0 {
                        text(&mut out, &f, b"(null)".iter().map(|&c| U::of(c)));
                    } else if f.size == Size::Long || c == b'S' {
                        let s = s as *const Wide;
                        let n = if most == usize::MAX { wcslen(s) } else { (0..most).find(|&i| *s.add(i) == 0).unwrap_or(most) };
                        let s = std::slice::from_raw_parts(s, n);
                        if size_of::<U>() == 2 {
                            text(&mut out, &f, s.iter().map(|&c| U::wide(c)));
                        } else {
                            // (No character is cut in two.)
                            let mut b = Vec::new();
                            for &c in s {
                                let n = b.len();
                                narrow(c, &mut b);
                                if b.len() > most {
                                    b.truncate(n);
                                    break;
                                }
                            }
                            text(&mut out, &f, b.iter().map(|&c| U::of(c)));
                        }
                    } else {
                        let s = s as *const u8;
                        let n = (0..most).find(|&i| *s.add(i) == 0).unwrap_or(most);
                        let s = std::slice::from_raw_parts(s, n);
                        if size_of::<U>() == 1 {
                            text(&mut out, &f, s.iter().map(|&c| U::of(c)));
                        } else {
                            text(&mut out, &f, String::from_utf8_lossy(s).encode_utf16().map(U::wide).collect::<Vec<_>>().into_iter());
                        }
                    }
                }
                b'e' | b'E' | b'f' | b'F' | b'g' | b'G' | b'a' | b'A' => {
                    let v = if f.size == Size::LongReal { args.long_real() } else { args.real() };
                    let sign = if v.is_sign_negative() { "-" } else if f.plus { "+" } else if f.blank { " " } else { "" };
                    let mut s = real(v.abs(), c | 32, f.exact, f.other);
                    let mut before = sign.to_string();
                    if let Some(rest) = s.strip_prefix("0x") {
                        before.push_str("0x");
                        s = rest.to_string();
                    }
                    if c.is_ascii_uppercase() {
                        s.make_ascii_uppercase();
                        before.make_ascii_uppercase();
                    }
                    let zero = f.zero && v.is_finite();
                    fill(&mut out, &Field { zero, ..f }, &before, &s);
                }
                b'n' => {
                    let at = args.next();
                    let n = out.total;
                    match f.size {
                        Size::Byte => *(at as *mut i8) = n as i8,
                        Size::Short => *(at as *mut i16) = n as i16,
                        Size::Int => *(at as *mut i32) = n as i32,
                        _ => *(at as *mut i64) = n as i64,
                    }
                }
                b'%' => text(&mut out, &f, std::iter::once(U::of(c))),
                _ => out.put(&[U::of(b'%'), *p.sub(1)]),
            }
        }
    }
    out.total as i32
}

/// Into a text of the game's with so much room, the closing zero among it.
unsafe fn into<U: Unit>(to: *mut U, room: usize, format: *const U, args: &mut Rest) -> i32 {
    let mut n = 0;
    // SAFETY: never more than there is room for.
    unsafe {
        let all = write(
            &mut |s: &[U]| {
                let k = s.len().min(room.saturating_sub(1).saturating_sub(n));
                std::ptr::copy_nonoverlapping(s.as_ptr(), to.add(n), k);
                n += k;
            },
            format,
            args,
        );
        if room != 0 {
            *to.add(n) = U::default();
        }
        all
    }
}
unsafe fn out(f: &File, format: *const u8, args: &mut Rest) -> i32 {
    let mut b = Vec::new();
    let n = unsafe { write(&mut |s: &[u8]| b.extend_from_slice(s), format, args) };
    if f.write(&b) == b.len() { n } else { -1 }
}

game! {
fn vsnprintf(to: *mut u8, room: usize, format: *const u8, args: *mut Rest) -> i32 {
    into(to, room, format, &mut { *args })
}
fn vsprintf(to: *mut u8, format: *const u8, args: *mut Rest) -> i32 {
    into(to, usize::MAX, format, &mut { *args })
}
fn vsprintf_s(to: *mut u8, room: usize, format: *const u8, args: *mut Rest) -> i32 {
    let n = into(to, room, format, &mut { *args });
    if n as usize >= room && room != 0 {
        *to = 0;
        return 0;
    }
    n
}
/// (Less than zero when it doesn't fit.)
fn vswprintf(to: *mut Wide, room: usize, format: *const Wide, args: *mut Rest) -> i32 {
    let n = into(to, room, format, &mut { *args });
    if n as usize >= room { -1 } else { n }
}
fn vswprintf_s(to: *mut Wide, room: usize, format: *const Wide, args: *mut Rest) -> i32 {
    let n = into(to, room, format, &mut { *args });
    if n as usize >= room && room != 0 {
        *to = 0;
        return 0;
    }
    n
}
fn vfprintf(f: *mut File, format: *const u8, args: *mut Rest) -> i32 {
    out(&*f, format, &mut { *args })
}
fn vprintf(format: *const u8, args: *mut Rest) -> i32 {
    out(files::stdout(), format, &mut { *args })
}
fn vwprintf(format: *const Wide, args: *mut Rest) -> i32 {
    let mut b = Vec::new();
    let n = write(&mut |s: &[Wide]| s.iter().for_each(|&c| narrow(c, &mut b)), format, &mut { *args });
    files::stdout().write(&b);
    n
}
}

/// Functions with further arguments (`...`): the registers are put where a `Rest` looks for them, and the one that takes a `Rest` does the work. `$n`: how many arguments have names;
/// `$at`: the register the `Rest` goes in.
#[macro_export]
macro_rules! with_rest {
    ($($name:ident $n:literal $at:literal => $to:path;)*) => { $(
        #[cfg(target_arch = "x86_64")]
        #[unsafe(naked)]
        pub unsafe extern "sysv64" fn $name() -> i32 {
            core::arch::naked_asm!(
                "sub rsp, 216",
                "mov [rsp + 32], rdi",
                "mov [rsp + 40], rsi",
                "mov [rsp + 48], rdx",
                "mov [rsp + 56], rcx",
                "mov [rsp + 64], r8",
                "mov [rsp + 72], r9",
                "test al, al",
                "je 2f",
                "movups [rsp + 80], xmm0",
                "movups [rsp + 96], xmm1",
                "movups [rsp + 112], xmm2",
                "movups [rsp + 128], xmm3",
                "movups [rsp + 144], xmm4",
                "movups [rsp + 160], xmm5",
                "movups [rsp + 176], xmm6",
                "movups [rsp + 192], xmm7",
                "2:",
                "mov dword ptr [rsp], {whole}",
                "mov dword ptr [rsp + 4], 48",
                "lea rax, [rsp + 224]",
                "mov [rsp + 8], rax",
                "lea rax, [rsp + 32]",
                "mov [rsp + 16], rax",
                concat!("mov ", $at, ", rsp"),
                "call {to}",
                "add rsp, 216",
                "ret",
                whole = const $n * 8,
                to = sym $to,
            )
        }
        // (Translated code brings its further arguments as a `Rest` already.)
        #[cfg(not(target_arch = "x86_64"))]
        pub unsafe extern "C" fn $name() -> i32 {
            $crate::stop(concat!(stringify!($name), " without its arguments"))
        }
    )* };
}
with_rest! {
    printf 1 "rsi" => vprintf;
    wprintf 1 "rsi" => vwprintf;
    fprintf 2 "rdx" => vfprintf;
    sprintf 2 "rdx" => vsprintf;
    snprintf 3 "rcx" => vsnprintf;
    sprintf_s 3 "rcx" => vsprintf_s;
    swprintf 3 "rcx" => vswprintf;
    swprintf_s 3 "rcx" => vswprintf_s;
}

/// A format with arguments given as words and doubles, for tests and the check against the original.
#[doc(hidden)]
pub struct Given {
    pub kept: [u64; 22],
    pub stack: Vec<u64>,
}
impl Given {
    pub fn new(whole: &[u64], real: &[f64], named: usize) -> Given {
        let mut g = Given { kept: [0; 22], stack: Vec::new() };
        for (i, v) in whole.iter().enumerate() {
            if i + named < 6 { g.kept[i + named] = *v } else { g.stack.push(*v) }
        }
        for (i, v) in real.iter().enumerate() {
            if i < 8 { g.kept[6 + 2 * i] = v.to_bits() } else { g.stack.push(v.to_bits()) }
        }
        g
    }
    pub fn rest(&self, named: usize) -> Rest {
        Rest { whole: named as u32 * 8, real: 48, stack: self.stack.as_ptr() as *const u8, kept: self.kept.as_ptr() as *const u8 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_same_list_prints_twice() {
        let (f, a) = (c"%s%.2f MiB, %d", c"about ");
        let g = Given::new(&[a.as_ptr() as u64, 7], &[1.5], 0);
        let mut r = g.rest(0);
        let mut b = [0u8; 40];
        let n = unsafe { [vsnprintf(std::ptr::null_mut(), 0, f.as_ptr() as *const u8, &mut r), vsnprintf(b.as_mut_ptr(), 40, f.as_ptr() as *const u8, &mut r)] };
        assert_eq!((n, &b[..18]), ([17, 17], &b"about 1.50 MiB, 7\0"[..]));
    }
    fn say(f: &str, whole: &[u64], real: &[f64]) -> String {
        let f = std::ffi::CString::new(f).unwrap();
        let g = Given::new(whole, real, 0);
        let mut b = [0u8; 400];
        let n = unsafe { vsnprintf(b.as_mut_ptr(), 400, f.as_ptr() as *const u8, &mut g.rest(0)) };
        assert_eq!(n as usize, b.iter().position(|&c| c == 0).unwrap());
        String::from_utf8(b[..n as usize].to_vec()).unwrap()
    }
    #[test]
    fn numbers() {
        assert_eq!(say("%d|%5d|%-5d|%05d|%+d|%.3d|%u", &[-7i64 as u64, 42, 42, 42, 42, 7, u32::MAX as u64], &[]), "-7|   42|42   |00042|+42|007|4294967295");
        assert_eq!(say("%x|%#X|%o|%#o|%lld|%hhd|%.0d", &[255, 255, 8, 8, i64::MIN as u64, 300, 0], &[]), "ff|0XFF|10|010|-9223372036854775808|44|");
        assert_eq!(say("%f|%.2f|%8.3f|%e|%g|%g|%G|%.0f", &[], &[1.5, 2.675, -3.14159, 12345.678, 0.0001, 1e20, 1e-10, 2.5]), "1.500000|2.67|  -3.142|1.234568e+04|0.0001|1e+20|1E-10|3");
        assert_eq!(say("%a|%.1a|%5.1f%%", &[], &[12.0, 1.0, f64::INFINITY]), "0x1.8p+3|0x1.0p+0|  inf%");
        assert_eq!(say("%*d|%-*d|%.*f", &[5, 1, 3, 2, 1], &[0.25]), "    1|2  |0.3");
    }
    #[test]
    fn the_middle_goes_up() {
        assert_eq!(say("%.0f|%.0f|%.2f|%.0e|%.1e|%.1f|%.2f|%.0f", &[], &[0.5, 9.5, 0.125, 9.5, 99.5, 0.25, 1.005, 99.5]), "1|10|0.13|1e+01|1.0e+02|0.3|1.00|100");
    }
    #[test]
    fn texts() {
        let (a, w) = (c"blood", "rûne\0".encode_utf16().collect::<Vec<_>>());
        let (a, w) = (a.as_ptr() as u64, w.as_ptr() as u64);
        assert_eq!(say("%s|%8s|%-8s|%.3s|%c|%ls|%s", &[a, a, a, a, b'x' as u64, w, 0], &[]), "blood|   blood|blood   |blo|x|rûne|(null)");
    }
    #[test]
    fn as_much_as_fits() {
        let g = Given::new(&[123456], &[], 0);
        let mut b = [9u8; 8];
        assert_eq!(unsafe { vsnprintf(b.as_mut_ptr(), 4, c"%d".as_ptr() as *const u8, &mut g.rest(0)) }, 6);
        assert_eq!(&b, b"123\0\x09\x09\x09\x09");
    }
    /// The registers of a real call, more arguments than there are registers among them.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn called_with_further_arguments() {
        // (An ordinary call of Rust's doesn't say in al how many registers hold fractions: this one does.)
        #[unsafe(naked)]
        unsafe extern "sysv64" fn through(f: *const (), b: *mut u8, s: *const u8) {
            core::arch::naked_asm!(
                "push rbx",
                "mov r11, rdi",
                "mov rdi, rsi",
                "mov rsi, rdx",
                "mov edx, 1",
                "mov ecx, 2",
                "mov r8d, 3",
                "mov r9d, 4",
                "mov rax, 0x3FE0000000000000",
                "movq xmm0, rax",
                "push 6",
                "push 5",
                "mov eax, 1",
                "call r11",
                "add rsp, 16",
                "pop rbx",
                "ret",
            )
        }
        let mut b = [0u8; 64];
        unsafe { through(sprintf as *const (), b.as_mut_ptr(), c"%d %d %d %d %d %d %g".as_ptr() as *const u8) };
        assert_eq!(unsafe { crate::text::bytes(b.as_ptr()) }, b"1 2 3 4 5 6 0.5");
    }
}
