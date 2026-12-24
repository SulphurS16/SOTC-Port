//! Strings and memory, of bytes and of two-byte characters.

use std::cell::Cell;

pub type Wide = u16;

mod c {
    // (Every system's own C library has these, made for its processors.)
    unsafe extern "C" {
        pub fn strlen(s: *const u8) -> usize;
        pub fn memchr(s: *const u8, c: i32, n: usize) -> *mut u8;
        pub fn memcmp(a: *const u8, b: *const u8, n: usize) -> i32;
    }
}

pub fn table(l: &mut Vec<(&'static str, u64, bool)>) {
    functions!(l, memcpy, memmove, memset, memcmp, memchr, strlen, strcmp, strncmp, strcpy, strncpy, strcat, strncat, strchr, strrchr, strstr, strspn, strcspn, strpbrk, strtok, strcasecmp, strncasecmp,
        strcoll, strnlen, wcslen, wcscmp, wcsncmp, wcscpy, wcsncpy, wcschr, wcsrchr, wcsstr, wcsspn, wcspbrk, wmemchr, wmemcmp, wmemcpy, wmemmove, wmemset);
}

game! {
/// No more than `most` are looked at.
fn strnlen(s: *const u8, most: usize) -> usize {
    (0..most).find(|&i| *s.add(i) == 0).unwrap_or(most)
}
/// (Pieces that overlap come out as `memmove` has them.)
fn memcpy(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
    unsafe { std::ptr::copy(from, to, n) };
    to
}
fn memmove(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
    unsafe { std::ptr::copy(from, to, n) };
    to
}
fn memset(to: *mut u8, v: i32, n: usize) -> *mut u8 {
    unsafe { std::ptr::write_bytes(to, v as u8, n) };
    to
}
}
fn sign<T: Ord>(a: T, b: T) -> i32 {
    (a > b) as i32 - (a < b) as i32
}
game! {
/// (By how much the first two that differ do.)
fn memcmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    if c::memcmp(a, b, n) == 0 {
        return 0;
    }
    (0..n).map(|i| *a.add(i) as i32 - *b.add(i) as i32).find(|&d| d != 0).unwrap_or(0)
}
fn memchr(s: *const u8, v: i32, n: usize) -> *mut u8 {
    unsafe { c::memchr(s, v, n) }
}
}

game! {
fn strlen(s: *const u8) -> usize {
    unsafe { c::strlen(s) }
}
/// (By how much they differ; `strncmp` only says which way.)
fn strcmp(a: *const u8, b: *const u8) -> i32 {
    let i = alike(a, b, usize::MAX);
    *a.add(i) as i32 - *b.add(i) as i32
}
fn strncmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    let i = alike(a, b, n);
    if i >= n { 0 } else { sign(*a.add(i), *b.add(i)) }
}
fn strcoll(a: *const u8, b: *const u8) -> i32 {
    unsafe { strcmp(a, b) }
}
}
/// How many characters two texts have alike before they differ or end, `most` at most. (Sixteen bytes at a time where neither text comes near the end of a page.)
unsafe fn alike<T: crate::number::Unit>(a: *const T, b: *const T, most: usize) -> usize {
    let mut i = 0;
    unsafe {
        while i < most {
            let (p, q) = (a.add(i), b.add(i));
            #[cfg(target_arch = "x86_64")]
            if p as usize & 4095 <= 4080 && q as usize & 4095 <= 4080 {
                use std::arch::x86_64::*;
                let (x, y) = (_mm_loadu_si128(p as *const __m128i), _mm_loadu_si128(q as *const __m128i));
                let end = if size_of::<T>() == 2 { _mm_cmpeq_epi16(x, _mm_setzero_si128()) } else { _mm_cmpeq_epi8(x, _mm_setzero_si128()) };
                let m = _mm_movemask_epi8(_mm_andnot_si128(end, _mm_cmpeq_epi8(x, y))) as u32 ^ 0xFFFF;
                if m != 0 {
                    return (i + m.trailing_zeros() as usize / size_of::<T>()).min(most);
                }
                i += 16 / size_of::<T>();
                continue;
            }
            let (x, y) = (p.read_unaligned(), q.read_unaligned());
            if x != y || x == T::default() {
                return i;
            }
            i += 1;
        }
    }
    most
}
fn low(c: u8) -> i32 {
    c.to_ascii_lowercase() as i32
}
game! {
fn strcasecmp(a: *const u8, b: *const u8) -> i32 {
    unsafe { strncasecmp(a, b, usize::MAX) }
}
fn strncasecmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    let mut i = 0;
    while i < n {
        let (x, y) = unsafe { (*a.add(i), *b.add(i)) };
        if low(x) != low(y) {
            return sign(low(x), low(y));
        }
        if x == 0 {
            break;
        }
        i += 1;
    }
    0
}
fn strcpy(to: *mut u8, from: *const u8) -> *mut u8 {
    unsafe { std::ptr::copy(from, to, strlen(from) + 1) };
    to
}
/// Always `n` bytes: the rest is cleared.
fn strncpy(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
    let mut i = 0;
    unsafe {
        while i < n && *from.add(i) != 0 {
            *to.add(i) = *from.add(i);
            i += 1;
        }
        std::ptr::write_bytes(to.add(i), 0, n - i);
    }
    to
}
fn strcat(to: *mut u8, from: *const u8) -> *mut u8 {
    unsafe { strcpy(to.add(strlen(to)), from) };
    to
}
fn strncat(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
    unsafe {
        let (end, mut i) = (to.add(strlen(to)), 0);
        while i < n && *from.add(i) != 0 {
            *end.add(i) = *from.add(i);
            i += 1;
        }
        *end.add(i) = 0;
    }
    to
}
fn strchr(s: *const u8, v: i32) -> *mut u8 {
    unsafe { c::memchr(s, v, strlen(s) + 1) }
}
fn strrchr(s: *const u8, v: i32) -> *mut u8 {
    let all = unsafe { std::slice::from_raw_parts(s, strlen(s) + 1) };
    all.iter().rposition(|&x| x == v as u8).map_or(std::ptr::null_mut(), |i| all[i..].as_ptr() as *mut u8)
}
fn strstr(s: *const u8, what: *const u8) -> *mut u8 {
    unsafe {
        let (first, n) = (*what as i32, strlen(what));
        if n == 0 {
            return s as *mut u8;
        }
        let mut p = strchr(s, first);
        while !p.is_null() && strncmp(p, what, n) != 0 {
            p = strchr(p.add(1), first);
        }
        p
    }
}
}
/// How many characters from the beginning are (`yes`) among those of `set`, or aren't.
unsafe fn span<T: Copy + PartialEq + Default>(s: *const T, set: *const T, yes: bool) -> usize {
    let zero = T::default();
    let mut n = 0;
    unsafe {
        while *s.add(n) != zero {
            let mut p = set;
            while *p != zero && *p != *s.add(n) {
                p = p.add(1);
            }
            if (*p != zero) != yes {
                break;
            }
            n += 1;
        }
    }
    n
}
game! {
fn strspn(s: *const u8, set: *const u8) -> usize {
    unsafe { span(s, set, true) }
}
fn strcspn(s: *const u8, set: *const u8) -> usize {
    unsafe { span(s, set, false) }
}
fn strpbrk(s: *const u8, set: *const u8) -> *mut u8 {
    unsafe {
        let p = s.add(span(s, set, false));
        if *p == 0 { std::ptr::null_mut() } else { p as *mut u8 }
    }
}
fn strtok(s: *mut u8, set: *const u8) -> *mut u8 {
    thread_local!(static NEXT: Cell<*mut u8> = const { Cell::new(std::ptr::null_mut()) });
    unsafe {
        let mut p = if s.is_null() { NEXT.get() } else { s };
        if p.is_null() {
            return p;
        }
        p = p.add(span(p, set, true));
        if *p == 0 {
            NEXT.set(std::ptr::null_mut());
            return std::ptr::null_mut();
        }
        let end = p.add(span(p, set, false));
        NEXT.set(if *end == 0 { std::ptr::null_mut() } else { end.add(1) });
        *end = 0;
        p
    }
}
}

game! {
/// (Eight characters at a time: what is read lies within the sixteen bytes that hold a character of the string, so within its page.)
#[cfg(target_arch = "x86_64")]
fn wcslen(s: *const Wide) -> usize {
    use std::arch::x86_64::*;
    if s as usize & 1 != 0 {
        return unsafe { wcslen_plain(s) };
    }
    unsafe {
        let zero = _mm_setzero_si128();
        let off = s as usize & 15;
        let mut p = (s as usize - off) as *const __m128i;
        let mut m = _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_load_si128(p), zero)) as u32 >> off << off;
        while m == 0 {
            p = p.add(1);
            m = _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_load_si128(p), zero)) as u32;
        }
        (p as usize + m.trailing_zeros() as usize - s as usize) / 2
    }
}
}
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "C" fn wcslen(s: *const Wide) -> usize {
    unsafe { wcslen_plain(s) }
}
unsafe fn wcslen_plain(s: *const Wide) -> usize {
    let mut n = 0;
    while unsafe { s.add(n).read_unaligned() } != 0 {
        n += 1;
    }
    n
}
game! {
fn wcscmp(a: *const Wide, b: *const Wide) -> i32 {
    unsafe { wcsncmp(a, b, usize::MAX) }
}
fn wcsncmp(a: *const Wide, b: *const Wide, n: usize) -> i32 {
    let i = alike(a, b, n);
    if i >= n { 0 } else { sign(a.add(i).read_unaligned(), b.add(i).read_unaligned()) }
}
fn wcscpy(to: *mut Wide, from: *const Wide) -> *mut Wide {
    unsafe { std::ptr::copy(from as *const u8, to as *mut u8, (wcslen(from) + 1) * 2) };
    to
}
fn wcsncpy(to: *mut Wide, from: *const Wide, n: usize) -> *mut Wide {
    let mut i = 0;
    unsafe {
        while i < n && *from.add(i) != 0 {
            *to.add(i) = *from.add(i);
            i += 1;
        }
        std::ptr::write_bytes(to.add(i), 0, n - i);
    }
    to
}
fn wcschr(s: *const Wide, v: Wide) -> *mut Wide {
    let mut p = s;
    unsafe {
        while *p != v {
            if *p == 0 {
                return std::ptr::null_mut();
            }
            p = p.add(1);
        }
    }
    p as *mut Wide
}
fn wcsrchr(s: *const Wide, v: Wide) -> *mut Wide {
    let all = unsafe { std::slice::from_raw_parts(s, wcslen(s) + 1) };
    all.iter().rposition(|&x| x == v).map_or(std::ptr::null_mut(), |i| all[i..].as_ptr() as *mut Wide)
}
fn wcsstr(s: *const Wide, what: *const Wide) -> *mut Wide {
    unsafe {
        let n = wcslen(what);
        if n == 0 {
            return s as *mut Wide;
        }
        let mut p = wcschr(s, *what);
        while !p.is_null() && wcsncmp(p, what, n) != 0 {
            p = wcschr(p.add(1), *what);
        }
        p
    }
}
fn wcsspn(s: *const Wide, set: *const Wide) -> usize {
    unsafe { span(s, set, true) }
}
fn wcspbrk(s: *const Wide, set: *const Wide) -> *mut Wide {
    unsafe {
        let p = s.add(span(s, set, false));
        if *p == 0 { std::ptr::null_mut() } else { p as *mut Wide }
    }
}
fn wmemchr(s: *const Wide, v: Wide, n: usize) -> *mut Wide {
    (0..n).find(|&i| unsafe { *s.add(i) } == v).map_or(std::ptr::null_mut(), |i| unsafe { s.add(i) } as *mut Wide)
}
fn wmemcmp(a: *const Wide, b: *const Wide, n: usize) -> i32 {
    for i in 0..n {
        let (x, y) = unsafe { (a.add(i).read_unaligned(), b.add(i).read_unaligned()) };
        if x != y {
            return sign(x, y);
        }
    }
    0
}
fn wmemcpy(to: *mut Wide, from: *const Wide, n: usize) -> *mut Wide {
    unsafe { std::ptr::copy(from as *const u8, to as *mut u8, n * 2) };
    to
}
fn wmemmove(to: *mut Wide, from: *const Wide, n: usize) -> *mut Wide {
    unsafe { std::ptr::copy(from as *const u8, to as *mut u8, n * 2) };
    to
}
fn wmemset(to: *mut Wide, v: Wide, n: usize) -> *mut Wide {
    (0..n).for_each(|i| unsafe { *to.add(i) = v });
    to
}
}

/// A string's bytes, without the zero.
pub(crate) unsafe fn bytes<'a>(s: *const u8) -> &'a [u8] {
    if s.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(s, c::strlen(s)) } }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wide_strings_end_where_they_end() {
        let v: Vec<u16> = (0..80).map(|i| if i % 17 == 16 { 0 } else { 0x3042 + i }).collect();
        for i in 0..64 {
            assert_eq!(unsafe { wcslen(v.as_ptr().add(i)) }, 16 - i % 17, "from {i}");
        }
        assert_eq!(unsafe { wcslen((v.as_ptr() as *const u8).add(1) as *const u16) }, unsafe { wcslen_plain((v.as_ptr() as *const u8).add(1) as *const u16) });
    }
    #[test]
    fn where_two_texts_part() {
        // (At every place of a page and across its end.)
        let mut a = vec![b'x'; 3 * 4096];
        let from = a.as_ptr().align_offset(4096);
        for at in (0..64).chain(4000..4100) {
            for n in [0, 1, 7, 15, 16, 17, 40] {
                let i = from + at;
                a[i + n] = 0;
                let b: Vec<u8> = [vec![b'x'; n], vec![b'y', 0]].concat();
                unsafe {
                    assert_eq!(alike(a.as_ptr().add(i), b.as_ptr(), usize::MAX), n);
                    assert_eq!(strcmp(a.as_ptr().add(i), b.as_ptr()), -(b'y' as i32));
                    assert_eq!(strncmp(a.as_ptr().add(i), b.as_ptr(), n), 0);
                }
                a[i + n] = b'x';
            }
        }
    }
    #[test]
    fn words_of_a_string() {
        let mut s = *b"  one, two\0";
        unsafe {
            let a = strtok(s.as_mut_ptr(), c" ,".as_ptr() as *const u8);
            assert_eq!(bytes(a), b"one");
            assert_eq!(bytes(strtok(std::ptr::null_mut(), c" ,".as_ptr() as *const u8)), b"two");
            assert!(strtok(std::ptr::null_mut(), c" ,".as_ptr() as *const u8).is_null());
            assert_eq!(bytes(strstr(c"lantern".as_ptr() as *const u8, c"ter".as_ptr() as *const u8)), b"tern");
            assert!(strstr(c"lantern".as_ptr() as *const u8, c"tex".as_ptr() as *const u8).is_null());
        }
    }
}
