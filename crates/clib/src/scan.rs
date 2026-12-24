//! Numbers and words out of text by a format: `sscanf` and its kin.

use crate::files::File;
use crate::number::{Unit, fraction, space, whole};
use crate::print::Rest;
use crate::text::Wide;

pub fn table(l: &mut Vec<(&'static str, u64, bool)>) {
    functions!(l, sscanf, swscanf, fscanf);
}

/// Where the characters come from; one can be given back.
struct Input<'a> {
    next: &'a mut dyn FnMut() -> Option<u32>,
    held: Option<u32>,
    count: usize,
}
impl Input<'_> {
    fn get(&mut self) -> Option<u32> {
        let c = self.held.take().or_else(|| (self.next)());
        self.count += c.is_some() as usize;
        c
    }
    fn back(&mut self, c: Option<u32>) {
        if c.is_some() {
            self.count -= 1;
            self.held = c;
        }
    }
    fn skip_space(&mut self) -> bool {
        loop {
            match self.get() {
                Some(c) if c < 128 && space(c as u8) => {}
                c => {
                    self.back(c);
                    return c.is_some();
                }
            }
        }
    }
}

/// How far a text goes that can still become a number.
fn number(i: &mut Input, most: usize, real: bool, base: u32) -> Vec<u8> {
    let mut b: Vec<u8> = Vec::new();
    while b.len() < most {
        let c = i.get();
        let x = match c {
            Some(c) if c < 128 => c as u8,
            _ => 0,
        };
        let digits = b.iter().skip_while(|c| matches!(c, b'+' | b'-')).copied().collect::<Vec<u8>>();
        let hex = digits.len() >= 2 && digits[1] | 32 == b'x';
        let ok = if x == 0 {
            false
        } else if matches!(x, b'+' | b'-') {
            b.is_empty() || real && b.last().is_some_and(|l| l | 32 == if hex { b'p' } else { b'e' })
        } else if x | 32 == b'x' && digits == b"0" && (real || base == 0 || base == 16) {
            true
        } else if real {
            let word = |w: &[u8]| digits.len() < w.len() && digits.iter().zip(w).all(|(a, b)| a | 32 == *b) && w[digits.len()] == x | 32;
            word(b"infinity") || word(b"nan") || x == b'.' && !digits.contains(&b'.') || if hex { x.is_ascii_hexdigit() || x | 32 == b'p' } else { x.is_ascii_digit() || x | 32 == b'e' && !digits.is_empty() }
        } else {
            (x as char).is_digit(if base == 0 { if hex { 16 } else if digits.first() == Some(&b'0') { 8 } else { 10 } } else { base })
        };
        if !ok {
            i.back(c);
            break;
        }
        b.push(x);
    }
    b
}

/// Reads by a format; gives how many values were found, -1 when the text was over before the first.
unsafe fn read<U: Unit>(input: &mut Input, format: *const U, args: &mut Rest) -> i32 {
    let mut p = format;
    let mut found = 0;
    // Whether anything was read by the format yet, kept or not.
    let mut any = false;
    // SAFETY: a text that ends with a zero; what the format asks for is what was given.
    unsafe {
        while *p != U::default() {
            let c = (*p).ascii();
            if space(c) {
                input.skip_space();
                p = p.add(1);
                continue;
            }
            if c != b'%' || (*p.add(1)).ascii() == b'%' {
                if c == b'%' {
                    input.skip_space();
                    p = p.add(1);
                }
                let got = input.get();
                if got != Some((*p).code()) {
                    input.back(got);
                    return found;
                }
                p = p.add(1);
                continue;
            }
            p = p.add(1);
            let keep = (*p).ascii() != b'*';
            p = p.add(!keep as usize);
            let mut most = 0usize;
            while (*p).ascii().is_ascii_digit() {
                most = most.saturating_mul(10).saturating_add(((*p).ascii() - b'0') as usize);
                p = p.add(1);
            }
            let mut size = 4;
            loop {
                size = match (*p).ascii() {
                    b'h' if size == 2 => 1,
                    b'h' => 2,
                    b'l' | b'L' | b'j' | b'z' | b't' | b'q' => 8,
                    _ => break,
                };
                p = p.add(1);
            }
            let c = (*p).ascii();
            p = p.add(1);
            // What is to be left out of a set, or what alone is taken.
            let mut set: Vec<(u32, u32)> = Vec::new();
            let mut not = false;
            if c == b'[' {
                not = (*p).ascii() == b'^';
                p = p.add(not as usize);
                let mut first = true;
                while *p != U::default() && (first || (*p).ascii() != b']') {
                    first = false;
                    let a = (*p).code();
                    p = p.add(1);
                    if (*p).ascii() == b'-' && *p.add(1) != U::default() && (*p.add(1)).ascii() != b']' {
                        set.push((a, (*p.add(1)).code()));
                        p = p.add(2);
                    } else {
                        set.push((a, a));
                    }
                }
                p = p.add((*p != U::default()) as usize);
            }
            if c == b'n' {
                if keep {
                    put(args.next(), size, input.count as u64);
                }
                continue;
            }
            if !matches!(c, b'c' | b'[' | b'C') && !input.skip_space() {
                return if any { found } else { -1 };
            }
            let limit = if most == 0 { usize::MAX } else { most };
            match c {
                b'd' | b'i' | b'u' | b'o' | b'x' | b'X' | b'p' => {
                    let base = match c {
                        b'd' | b'u' => 10,
                        b'i' => 0,
                        b'o' => 8,
                        _ => 16,
                    };
                    let b = number(input, limit, false, base);
                    let w = whole(&mut |i| b.get(i).copied().unwrap_or(0), base);
                    if w.used == 0 {
                        return found;
                    }
                    if keep {
                        let v = if w.too_large { u64::MAX } else if w.minus { w.value.wrapping_neg() } else { w.value };
                        put(args.next(), if c == b'p' { 8 } else { size }, v);
                    }
                }
                b'a' | b'e' | b'f' | b'g' | b'A' | b'E' | b'F' | b'G' => {
                    let b = number(input, limit, true, 10);
                    let (f, used) = fraction(&mut |i| b.get(i).copied().unwrap_or(0));
                    if used == 0 {
                        return found;
                    }
                    if keep {
                        let at = args.next();
                        if size == 8 { *(at as *mut f64) = f.double(0) } else { *(at as *mut f32) = f.single(0) }
                    }
                }
                b's' | b'S' | b'c' | b'C' | b'[' => {
                    let wide = size == 8 || matches!(c, b'S' | b'C');
                    let limit = if matches!(c, b'c' | b'C') { most.max(1) } else { limit };
                    let at = if keep { args.next() } else { 0 };
                    let mut n = 0;
                    while n < limit {
                        let got = input.get();
                        let ok = got.is_some_and(|x| match c {
                            b's' | b'S' => !(x < 128 && space(x as u8)),
                            b'[' => set.iter().any(|s| x >= s.0 && x <= s.1) != not,
                            _ => true,
                        });
                        if !ok {
                            input.back(got);
                            break;
                        }
                        if at != 0 {
                            if wide { *(at as *mut Wide).add(n) = got.unwrap_or(0) as Wide } else { *(at as *mut u8).add(n) = got.unwrap_or(0) as u8 }
                        }
                        n += 1;
                    }
                    if n == 0 {
                        let over = input.get();
                        input.back(over);
                        return if !any && over.is_none() { -1 } else { found };
                    }
                    if at != 0 && !matches!(c, b'c' | b'C') {
                        if wide { *(at as *mut Wide).add(n) = 0 } else { *(at as *mut u8).add(n) = 0 }
                    }
                }
                _ => return found,
            }
            found += keep as i32;
            any = true;
        }
    }
    found
}
unsafe fn put(at: u64, size: u32, v: u64) {
    unsafe {
        match size {
            1 => *(at as *mut u8) = v as u8,
            2 => *(at as *mut u16) = v as u16,
            4 => *(at as *mut u32) = v as u32,
            _ => *(at as *mut u64) = v,
        }
    }
}
unsafe fn from<U: Unit, V: Unit>(s: *const U, format: *const V, args: *mut Rest) -> i32 {
    let mut p = s;
    // SAFETY: up to the text's zero.
    let mut next = || unsafe {
        let c = *p;
        (c != U::default()).then(|| {
            p = p.add(1);
            c.code()
        })
    };
    unsafe { read(&mut Input { next: &mut next, held: None, count: 0 }, format, &mut { *args }) }
}

game! {
fn vsscanf(s: *const u8, format: *const u8, args: *mut Rest) -> i32 {
    from(s, format, args)
}
fn vswscanf(s: *const Wide, format: *const Wide, args: *mut Rest) -> i32 {
    from(s, format, args)
}
fn vfscanf(f: *mut File, format: *const u8, args: *mut Rest) -> i32 {
    let f = &*f;
    let mut next = || f.get().map(|c| c as u32);
    let mut i = Input { next: &mut next, held: None, count: 0 };
    let n = read(&mut i, format, &mut { *args });
    if let Some(c) = i.held {
        f.unget(c as u8);
    }
    n
}
}
crate::with_rest! {
    sscanf 2 "rdx" => vsscanf;
    swscanf 2 "rdx" => vswscanf;
    fscanf 2 "rdx" => vfscanf;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::print::Given;
    #[test]
    fn reads_by_a_format() {
        let (mut a, mut b, mut f, mut s, mut n, mut h) = (0i32, 0u64, 0f32, [0u8; 16], 0i32, 0u16);
        let at = [&mut a as *mut _ as u64, &mut b as *mut _ as u64, &mut f as *mut _ as u64, s.as_mut_ptr() as u64, &mut n as *mut _ as u64, &mut h as *mut _ as u64];
        let g = Given::new(&at, &[], 0);
        let r = unsafe { vsscanf(c" -12,ff 1.5e1 word]  7".as_ptr() as *const u8, c"%d,%llx %f %[a-z]%n] %hu".as_ptr() as *const u8, &mut g.rest(0)) };
        assert_eq!((r, a, b, f, &s[..5], n, h), (5, -12, 255, 15.0, &b"word\0"[..], 18, 7));
        let g = Given::new(&at, &[], 0);
        assert_eq!(unsafe { vsscanf(c"".as_ptr() as *const u8, c"%d".as_ptr() as *const u8, &mut g.rest(0)) }, -1);
        assert_eq!(unsafe { vsscanf(c"x".as_ptr() as *const u8, c"%d".as_ptr() as *const u8, &mut g.rest(0)) }, 0);
    }
}
