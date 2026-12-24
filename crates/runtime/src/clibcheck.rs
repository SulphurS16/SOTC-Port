//! The port's C library (`crates/clib`) held against Sony's, function by function on the same inputs, before the game begins: `SOTC_CLIB=check` (for development; from another port).

use crate::loader::LoadedModule;
use clib::print::Given;
use std::collections::HashMap;
use std::time::Instant;

struct Both {
    ours: HashMap<&'static str, u64>,
    theirs: HashMap<String, u64>,
    seed: u64,
    seen: u32,
    bad: u32,
}
/// A function of either library, by its type.
macro_rules! f {
    ($at:expr, fn($($t:ty),*) $(-> $r:ty)?) => { std::mem::transmute::<u64, unsafe extern "sysv64" fn($($t),*) $(-> $r)?>($at) };
}
impl Both {
    fn next(&mut self) -> u64 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        self.seed.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 20) % n
    }
    fn between(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn pair(&mut self, name: &str) -> Option<(u64, u64)> {
        let (a, b) = (self.ours.get(name).copied(), self.theirs.get(&sce_elf::nid::nid_for_name(name)).copied());
        if a.is_none() || b.is_none() {
            crate::warn!("clib: {name}: {}", if a.is_none() { "not in ours" } else { "not in Sony's" });
        }
        Some((a?, b?))
    }
    fn say(&mut self, name: &str, n: usize, bad: &[String]) {
        self.seen += 1;
        self.bad += !bad.is_empty() as u32;
        crate::info!("clib: {name}: {n} inputs, {}", if bad.is_empty() { "the same".into() } else { format!("{} differ: {}", bad.len(), bad.iter().take(8).cloned().collect::<Vec<_>>().join(" | ")) });
    }
    /// Results with a fraction: how many steps apart they are at most.
    fn near(&mut self, name: &str, n: usize, l: Vec<(String, f64, f64, u64)>) {
        self.seen += 1;
        let differ = l.iter().filter(|x| x.3 != 0).count();
        let worst = l.iter().max_by_key(|x| x.3);
        let far = l.iter().filter(|x| x.3 > 2).count();
        self.bad += (far != 0) as u32;
        crate::info!("clib: {name}: {n} inputs, {differ} differ, {far} by more than two steps{}", worst.filter(|w| w.3 != 0).map_or(String::new(), |w| format!("; at most {}: {} ours {:e} theirs {:e}", w.3, w.0, w.1, w.2)));
    }
}
fn steps32(a: f32, b: f32) -> u64 {
    if a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan() {
        return 0;
    }
    if a.is_nan() != b.is_nan() || a.is_infinite() != b.is_infinite() {
        return 1 << 40;
    }
    let o = |x: f32| if x.to_bits() >> 31 != 0 { -((x.to_bits() & 0x7FFF_FFFF) as i64) } else { x.to_bits() as i64 };
    o(a).abs_diff(o(b)).max(1)
}
fn steps64(a: f64, b: f64) -> u64 {
    if a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan() {
        return 0;
    }
    if a.is_nan() != b.is_nan() || a.is_infinite() != b.is_infinite() {
        return 1 << 60;
    }
    let o = |x: f64| if x.to_bits() >> 63 != 0 { -((x.to_bits() & (u64::MAX >> 1)) as i64) } else { x.to_bits() as i64 };
    o(a).abs_diff(o(b)).max(1)
}
const ODD: [f64; 16] = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 1e-30, -1e-30, 1e30, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1e-42, 3.0, std::f64::consts::PI];

pub fn run(m: &LoadedModule) {
    let theirs = m.exports.iter().filter(|((l, _), _)| l == "libc").map(|((_, n), a)| (n.clone(), *a)).collect();
    let mut b = Both { ours: clib::table().into_iter().map(|(n, a, _)| (n, a)).collect(), theirs, seed: 0x9E37_79B9_7F4A_7C15, seen: 0, bad: 0 };
    let missing: Vec<&str> = b.ours.keys().filter(|n| !b.theirs.contains_key(&sce_elf::nid::nid_for_name(n))).copied().collect();
    crate::info!("clib: {} functions and data of ours, not in Sony's: {missing:?}", b.ours.len());
    numbers(&mut b);
    texts(&mut b);
    from_text(&mut b);
    printed(&mut b);
    scanned(&mut b);
    times(&mut b);
    sorted(&mut b);
    tables(&mut b);
    more(&mut b);
    speed(&mut b);
    crate::info!("clib: {} checks, {} with something different", b.seen, b.bad);
}

/// What this game calls beside what another port does.
fn more(b: &mut Both) {
    if let Some((x, y)) = b.pair("roundf") {
        let l = (0..100_000)
            .map(|i| {
                let v = if i < 16 { ODD[i] as f32 } else if i < 4000 { (i as f32 - 2000.0) / 2.0 } else { b.between(-1e5, 1e5) as f32 };
                let (u, w) = unsafe { (f!(x, fn(f32) -> f32)(v), f!(y, fn(f32) -> f32)(v)) };
                (format!("{v:e}"), u as f64, w as f64, steps32(u, w))
            })
            .collect();
        b.near("roundf", 100_000, l);
    }
    // SAFETY (all below): both libraries' functions by the types the standards give them, on memory of this one's.
    unsafe {
        if let Some((x, y)) = b.pair("__isfinite") {
            let bad: Vec<String> = ODD.iter().filter(|v| (f!(x, fn(f64) -> i32)(**v) != 0) != (f!(y, fn(f64) -> i32)(**v) != 0)).map(|v| format!("{v:e}")).collect();
            b.say("__isfinite", ODD.len(), &bad);
        }
        if let Some((x, y)) = b.pair("__isfinitef") {
            let bad: Vec<String> = ODD.iter().map(|v| *v as f32).filter(|v| (f!(x, fn(f32) -> i32)(*v) != 0) != (f!(y, fn(f32) -> i32)(*v) != 0)).map(|v| format!("{v:e}")).collect();
            b.say("__isfinitef", ODD.len(), &bad);
        }
        if let Some((x, y)) = b.pair("_Iswctype") {
            let mut bad = Vec::new();
            // (Sony's looks a kind up in a table without asking whether there is one.)
            for kind in 1..=12 {
                for c in 0..0x1_0000u32 {
                    let (u, v) = (f!(x, fn(u32, i32) -> i32)(c, kind), f!(y, fn(u32, i32) -> i32)(c, kind));
                    if (u != 0) != (v != 0) {
                        bad.push(format!("{c:#x} of kind {kind}: ours {u} theirs {v:#x}"));
                    }
                }
            }
            b.say("_Iswctype", 12 << 16, &bad);
        }
        if let Some((x, y)) = b.pair("strnlen") {
            let t = b"some text\0behind it";
            let bad: Vec<String> = (0..20).filter(|n| f!(x, fn(*const u8, usize) -> usize)(t.as_ptr(), *n) != f!(y, fn(*const u8, usize) -> usize)(t.as_ptr(), *n)).map(|n| n.to_string()).collect();
            b.say("strnlen", 20, &bad);
        }
        for name in ["strtod", "atof"] {
            let Some((x, y)) = b.pair(name) else { continue };
            let mut bad = Vec::new();
            for t in ["0", "1.5", " -2.25e3x", "0x1.8p3", "inf", "nan", "", "abc", "1e", "+.5", "1234567.891", "9007199254740993", "3.14159265358979", "1e308", "0.1", "0.3", "-0"] {
                let c = std::ffi::CString::new(t).unwrap();
                let at = c.as_ptr() as *const u8;
                let one = |f: u64| {
                    if name == "atof" {
                        return (f!(f, fn(*const u8) -> f64)(at), 0);
                    }
                    let mut end = std::ptr::null_mut::<u8>();
                    let v = f!(f, fn(*const u8, *mut *mut u8) -> f64)(at, &mut end);
                    (v, end as usize - at as usize)
                };
                let (u, v) = (one(x), one(y));
                if steps64(u.0, v.0) != 0 || u.1 != v.1 {
                    bad.push(format!("{t:?}: ours {u:?} theirs {v:?}"));
                }
            }
            b.say(name, 17, &bad);
        }
        if let Some((x, y)) = b.pair("bsearch") {
            extern "sysv64" fn less(a: *const u32, b: *const u32) -> i32 {
                unsafe { (*a as i32) - (*b as i32) }
            }
            let mut bad = Vec::new();
            for n in 0..40usize {
                let l: Vec<u32> = (0..n as u32).map(|i| i / 2 * 3).collect();
                for key in 0..70u32 {
                    let r = [x, y].map(|f| {
                        let p = f!(f, fn(*const u32, *const u32, usize, usize, extern "sysv64" fn(*const u32, *const u32) -> i32) -> *const u32)(&key, l.as_ptr(), n, 4, less);
                        if p.is_null() { usize::MAX } else { (p as usize - l.as_ptr() as usize) / 4 }
                    });
                    if r[0] != r[1] {
                        bad.push(format!("{key} in {n}: ours {} theirs {}", r[0], r[1]));
                    }
                }
            }
            b.say("bsearch", 2800, &bad);
        }
    }
}

fn numbers(b: &mut Both) {
    const N: usize = 100_000;
    for (name, lo, hi) in [("acosf", -1.0, 1.0), ("asinf", -1.0, 1.0), ("atanf", -50.0, 50.0), ("ceilf", -1e6, 1e6), ("expf", -90.0, 90.0), ("exp2f", -130.0, 130.0), ("fabsf", -1e6, 1e6), ("floorf", -1e6, 1e6), ("sqrtf", 0.0, 1e6), ("tanf", -7.0, 7.0), ("tanhf", -9.0, 9.0)] {
        let Some((a, c)) = b.pair(name) else { continue };
        let l = (0..N).map(|i| {
            let x = if i < 16 { ODD[i] as f32 } else { b.between(lo, hi) as f32 };
            let (u, v) = unsafe { (f!(a, fn(f32) -> f32)(x), f!(c, fn(f32) -> f32)(x)) };
            (format!("{x:e}"), u as f64, v as f64, steps32(u, v))
        }).collect();
        b.near(name, N, l);
    }
    for (name, lo, hi, lo2, hi2) in [("atan2f", -20.0, 20.0, -20.0, 20.0), ("fmodf", -1000.0, 1000.0, 0.1, 50.0), ("powf", 0.0, 20.0, -8.0, 8.0), ("_FCosh", -5.0, 5.0, 0.0, 3.0), ("_FSinh", -5.0, 5.0, 0.0, 3.0)] {
        let Some((a, c)) = b.pair(name) else { continue };
        let l = (0..N).map(|i| {
            let (x, y) = if i < 256 { (ODD[i / 16] as f32, ODD[i % 16] as f32) } else { (b.between(lo, hi) as f32, b.between(lo2, hi2) as f32) };
            let (u, v) = unsafe { (f!(a, fn(f32, f32) -> f32)(x, y), f!(c, fn(f32, f32) -> f32)(x, y)) };
            (format!("{x:e} {y:e}"), u as f64, v as f64, steps32(u, v))
        }).collect();
        b.near(name, N, l);
    }
    for (name, lo, hi, ks) in [("_FSin", -20.0, 20.0, [0, 1, 2, 3]), ("_FLog", 0.0, 1000.0, [0, 1, 0, 1]), ("ldexpf", -10.0, 10.0, [0, 5, -7, -140])] {
        let Some((a, c)) = b.pair(name) else { continue };
        let l = (0..N).map(|i| {
            let (x, k) = (if i < 64 { ODD[i / 4] as f32 } else { b.between(lo, hi) as f32 }, ks[i % 4]);
            let (u, v) = unsafe { (f!(a, fn(f32, i32) -> f32)(x, k), f!(c, fn(f32, i32) -> f32)(x, k)) };
            (format!("{x:e} {k}"), u as f64, v as f64, steps32(u, v))
        }).collect();
        b.near(name, N, l);
    }
    for (name, lo, hi) in [("acos", -1.0, 1.0), ("asin", -1.0, 1.0), ("atan", -50.0, 50.0), ("ceil", -1e6, 1e6), ("exp", -300.0, 300.0), ("exp2", -900.0, 900.0), ("fabs", -1e6, 1e6), ("floor", -1e6, 1e6), ("sqrt", 0.0, 1e6), ("tan", -7.0, 7.0)] {
        let Some((a, c)) = b.pair(name) else { continue };
        let l = (0..N).map(|i| {
            let x = if i < 16 { ODD[i] } else { b.between(lo, hi) };
            let (u, v) = unsafe { (f!(a, fn(f64) -> f64)(x), f!(c, fn(f64) -> f64)(x)) };
            (format!("{x:e}"), u, v, steps64(u, v))
        }).collect();
        b.near(name, N, l);
    }
    for (name, lo, hi, lo2, hi2) in [("atan2", -20.0, 20.0, -20.0, 20.0), ("fmod", -1000.0, 1000.0, 0.1, 50.0), ("pow", 0.0, 20.0, -8.0, 8.0)] {
        let Some((a, c)) = b.pair(name) else { continue };
        let l = (0..N).map(|i| {
            let (x, y) = if i < 256 { (ODD[i / 16], ODD[i % 16]) } else { (b.between(lo, hi), b.between(lo2, hi2)) };
            let (u, v) = unsafe { (f!(a, fn(f64, f64) -> f64)(x, y), f!(c, fn(f64, f64) -> f64)(x, y)) };
            (format!("{x:e} {y:e}"), u, v, steps64(u, v))
        }).collect();
        b.near(name, N, l);
    }
    for (name, lo, hi, ks) in [("_Sin", -20.0, 20.0, [0, 1, 2, 3]), ("_Log", 0.0, 1000.0, [0, 1, 0, 1]), ("ldexp", -10.0, 10.0, [0, 5, -7, -1060])] {
        let Some((a, c)) = b.pair(name) else { continue };
        let l = (0..N).map(|i| {
            let (x, k) = (if i < 64 { ODD[i / 4] } else { b.between(lo, hi) }, ks[i % 4]);
            let (u, v) = unsafe { (f!(a, fn(f64, i32) -> f64)(x, k), f!(c, fn(f64, i32) -> f64)(x, k)) };
            (format!("{x:e} {k}"), u, v, steps64(u, v))
        }).collect();
        b.near(name, N, l);
    }
    // In two parts.
    for name in ["frexp", "modf"] {
        let (Some((a, c)), Some((a4, c4))) = (b.pair(name), b.pair(&format!("{name}f"))) else { continue };
        let mut bad = Vec::new();
        for i in 0..2000 {
            let x = if i < 16 { ODD[i] } else { b.between(-1e5, 1e5) };
            // (What is written of the second part: a whole number, a double, a float.)
            let mut w = [0u64; 4];
            unsafe {
                let (u, v) = (f!(a, fn(f64, *mut u64) -> f64)(x, &mut w[0]), f!(c, fn(f64, *mut u64) -> f64)(x, &mut w[1]));
                let (p, q) = (f!(a4, fn(f32, *mut u64) -> f32)(x as f32, &mut w[2]), f!(c4, fn(f32, *mut u64) -> f32)(x as f32, &mut w[3]));
                if steps64(u, v) != 0 || steps32(p, q) != 0 || (w[0] != w[1] || w[2] != w[3]) && x.is_finite() {
                    bad.push(format!("{x:e}: ours {u:e} {p:e} {:x} {:x} theirs {v:e} {q:e} {:x} {:x}", w[0], w[2], w[1], w[3]));
                }
            }
        }
        b.say(name, 2000, &bad);
    }
    if let Some((a, c)) = b.pair("_Dtest") {
        let bad: Vec<String> = ODD.iter().chain(&[1e-310]).filter_map(|x| unsafe {
            let (u, v) = (f!(a, fn(*const f64) -> i16)(x), f!(c, fn(*const f64) -> i16)(x));
            (u != v).then(|| format!("{x:e}: ours {u} theirs {v}"))
        }).collect();
        b.say("_Dtest", 17, &bad);
    }
}

fn texts(b: &mut Both) {
    // Short texts of few letters, so that they are often alike.
    let words: Vec<Vec<u8>> = (0..300).map(|_| {
        let n = b.below(12) as usize;
        (0..n).map(|_| [b'a', b'b', b'A', b'B', b'z', b'_', 0xE9, b' '][b.below(8) as usize]).chain([0; 24]).collect()
    }).collect();
    let wide: Vec<Vec<u16>> = words.iter().map(|w| w.iter().map(|&c| if c == 0xE9 { 0x3042 } else { c as u16 }).collect()).collect();
    let mut chars = vec![0i64; 0];
    for name in ["strcmp", "strcasecmp", "strcoll", "strspn", "strcspn", "strpbrk", "strstr", "wcscmp", "wcsspn", "wcspbrk", "wcsstr"] {
        let Some((a, c)) = b.pair(name) else { continue };
        let mut bad = Vec::new();
        for i in 0..words.len() {
            for j in 0..words.len() {
                let (x, y) = if name.starts_with('w') { (wide[i].as_ptr() as u64, wide[j].as_ptr() as u64) } else { (words[i].as_ptr() as u64, words[j].as_ptr() as u64) };
                let (u, v) = unsafe { (f!(a, fn(u64, u64) -> i64)(x, y), f!(c, fn(u64, u64) -> i64)(x, y)) };
                let same = if name.ends_with("cmp") || name == "strcoll" { u as i32 == v as i32 } else { u == v };
                if !same {
                    bad.push(format!("{:?} {:?}: ours {u:x} theirs {v:x}", String::from_utf8_lossy(&words[i]).trim_end_matches('\0'), String::from_utf8_lossy(&words[j]).trim_end_matches('\0')));
                }
            }
        }
        b.say(name, words.len() * words.len(), &bad);
    }
    for name in ["strncmp", "strncasecmp", "memcmp", "wcsncmp", "wmemcmp"] {
        let Some((a, c)) = b.pair(name) else { continue };
        let mut bad = Vec::new();
        for i in 0..words.len() {
            for j in 0..words.len() {
                let n = b.below(14);
                let (x, y) = if name.starts_with('w') { (wide[i].as_ptr() as u64, wide[j].as_ptr() as u64) } else { (words[i].as_ptr() as u64, words[j].as_ptr() as u64) };
                let (u, v) = unsafe { (f!(a, fn(u64, u64, u64) -> i32)(x, y, n), f!(c, fn(u64, u64, u64) -> i32)(x, y, n)) };
                if u != v {
                    bad.push(format!("{:?} {:?} {n}: ours {u} theirs {v}", String::from_utf8_lossy(&words[i]).trim_end_matches('\0'), String::from_utf8_lossy(&words[j]).trim_end_matches('\0')));
                }
            }
        }
        b.say(name, words.len() * words.len(), &bad);
    }
    chars.extend([b'a', b'B', b'z', 0xE9, 0, b'!'].map(|c| c as i64));
    for name in ["strchr", "strrchr", "memchr", "wcschr", "wcsrchr", "wmemchr", "strlen", "wcslen"] {
        let Some((a, c)) = b.pair(name) else { continue };
        let mut bad = Vec::new();
        for i in 0..words.len() {
            for &k in &chars {
                let x = if name.starts_with('w') { wide[i].as_ptr() as u64 } else { words[i].as_ptr() as u64 };
                let (u, v) = unsafe { (f!(a, fn(u64, i64, u64) -> u64)(x, k, 9), f!(c, fn(u64, i64, u64) -> u64)(x, k, 9)) };
                if u != v {
                    bad.push(format!("{:?} {k:x}: ours {u:x} theirs {v:x}", String::from_utf8_lossy(&words[i]).trim_end_matches('\0')));
                }
            }
        }
        b.say(name, words.len() * chars.len(), &bad);
    }
    for name in ["strcpy", "strncpy", "strcat", "strncat", "wcscpy", "wcsncpy", "memset", "wmemset", "memcpy", "memmove", "wmemcpy", "wmemmove"] {
        let Some((a, c)) = b.pair(name) else { continue };
        let mut bad = Vec::new();
        for i in 0..words.len() {
            let n = b.below(12);
            let start = words[(i + 7) % words.len()].iter().chain(&[0x55; 40]).copied().collect::<Vec<u8>>();
            let (mut p, mut q) = (start.clone(), start);
            let x = if name.contains("set") { b.below(256) } else if name.starts_with('w') { wide[i].as_ptr() as u64 } else { words[i].as_ptr() as u64 };
            let (u, v) = unsafe { (f!(a, fn(*mut u8, u64, u64) -> u64)(p.as_mut_ptr(), x, n) - p.as_ptr() as u64, f!(c, fn(*mut u8, u64, u64) -> u64)(q.as_mut_ptr(), x, n) - q.as_ptr() as u64) };
            if u != v || p != q {
                bad.push(format!("{i} {n}: ours {u} {p:x?} theirs {v} {q:x?}"));
            }
        }
        b.say(name, words.len(), &bad);
    }
    if let Some((a, c)) = b.pair("strtok") {
        let split = |f: u64, s: &[u8]| {
            let mut s = [s, &[0]].concat();
            let (mut l, mut p) = (Vec::new(), s.as_mut_ptr());
            loop {
                let t = unsafe { f!(f, fn(*mut u8, *const u8) -> *mut u8)(p, c" ,;".as_ptr() as *const u8) };
                if t.is_null() {
                    return l;
                }
                l.push(t as usize - s.as_ptr() as usize);
                p = std::ptr::null_mut();
            }
        };
        let bad: Vec<String> = ["", " ", "a", "a b", " a,;b ", ",,,", "one, two; three "].iter().filter_map(|s| {
            let (u, v) = (split(a, s.as_bytes()), split(c, s.as_bytes()));
            (u != v).then(|| format!("{s:?}: ours {u:?} theirs {v:?}"))
        }).collect();
        b.say("strtok", 7, &bad);
    }
}

const NUMBERS: [&str; 74] = ["", " ", "0", "00", "7", "-7", "+7", "  12abc", "-", "+", "--1", "0x", "0x1F", "0X1f", "0xg", "0b1", "077", "08", "99999999999999999999", "-99999999999999999999", "9223372036854775807", "9223372036854775808", "-9223372036854775808",
    "-9223372036854775809", "18446744073709551615", "18446744073709551616", "zz", "\t\n\x0b\x0c\r 5", "1.5", "-1.5e3", "1e", "1e+", "1e5x", ".5", "5.", ".", "e5", "1e400", "-1e400", "1e-400", "1e-310", "4.9e-324", "0x1.8p3", "0x.8", "0xp3", "0x1p", "inf", "INFINITY",
    "-inf", "infinit", "nan", "nan(12)", "nan(", "0.1", "0.2", "0.30000000000000004", "123456789012345678901234567890", "3.14159265358979323846", "2.2250738585072014e-308", "1.7976931348623157e308", "1.7976931348623159e308", "6.02214076e23", "0.000001", "1000000", "1,5",
    "1 5", "1e1000000000000", "0e1000000000000", "16777217", "0.1e-45", "3.4028236e38", "00.10", "+.5e+1", "-0"];

fn from_text(b: &mut Both) {
    let errno = || unsafe { *crate::hle::kernel::misc::errno() };
    let clear = || unsafe { *crate::hle::kernel::misc::errno() = 0 };
    for name in ["strtol", "_Stoll", "_Stoul", "_Stoull", "strtoumax", "wcstol", "wcstoll"] {
        let Some((a, c)) = b.pair(name) else { continue };
        let mut bad = Vec::new();
        for s in NUMBERS {
            let (narrow, wide): (Vec<u8>, Vec<u16>) = (s.bytes().chain([0]).collect(), s.encode_utf16().chain([0]).collect());
            let (at, size) = if name.starts_with('w') { (wide.as_ptr() as u64, 2) } else { (narrow.as_ptr() as u64, 1) };
            for base in [10, 16, 0, 8, 2, 36, 1, 37] {
                let one = |f: u64| unsafe {
                    clear();
                    let mut end = 0u64;
                    let v = f!(f, fn(u64, *mut u64, i32) -> i64)(at, &mut end, base);
                    (v, end.wrapping_sub(at) / size, errno())
                };
                let (u, v) = (one(a), one(c));
                if u != v {
                    bad.push(format!("{s:?} base {base}: ours {u:x?} theirs {v:x?}"));
                }
            }
        }
        b.say(name, NUMBERS.len() * 8, &bad);
    }
    for name in ["_Stod", "_WStod", "_WStof"] {
        let Some((a, c)) = b.pair(name) else { continue };
        let mut bad = Vec::new();
        let more: Vec<String> = (0..3000).map(|i| {
            let x = b.between(-1e6, 1e6) * 10f64.powi(b.below(60) as i32 - 30);
            match i % 4 { 0 => format!("{x}"), 1 => format!("{x:e}"), 2 => format!("{x:.3}"), _ => format!("{x:.17e}") }
        }).collect();
        let (mut last, mut n) = (0, 0);
        for s in NUMBERS.iter().map(|s| s.to_string()).chain(more) {
            let (narrow, wide): (Vec<u8>, Vec<u16>) = (s.bytes().chain([0]).collect(), s.encode_utf16().chain([0]).collect());
            let (at, size) = if name.starts_with("_W") { (wide.as_ptr() as u64, 2) } else { (narrow.as_ptr() as u64, 1) };
            for scale in [0i64, 3, -2] {
                let one = |f: u64| unsafe {
                    clear();
                    let mut end = 0u64;
                    let v = if name == "_WStof" { f!(f, fn(u64, *mut u64, i64) -> f32)(at, &mut end, scale) as f64 } else { f!(f, fn(u64, *mut u64, i64) -> f64)(at, &mut end, scale) };
                    (v, end.wrapping_sub(at) / size, errno())
                };
                let (u, v) = (one(a), one(c));
                let steps = if name == "_WStof" { steps32(u.0 as f32, v.0 as f32) } else { steps64(u.0, v.0) };
                n += 1;
                last += (steps == 1) as u32;
                if steps > 1 || u.1 != v.1 || u.2 != v.2 {
                    bad.push(format!("{s:?} times ten to {scale}: ours {u:?} theirs {v:?}"));
                }
            }
        }
        crate::info!("clib: {name}: {last} of {n} differ by the last step");
        b.say(name, n, &bad);
    }
}

fn shown(l: &[u8]) -> String {
    String::from_utf8_lossy(&l[..l.iter().position(|&c| c == 0).unwrap_or(l.len())]).into_owned()
}
fn printed(b: &mut Both) {
    let (narrow, wide): (Vec<u8>, Vec<u16>) = (b"blood\0".to_vec(), "r\u{fb}ne\u{3042}\0".encode_utf16().collect());
    let (s, w) = (narrow.as_ptr() as u64, wide.as_ptr() as u64);
    let mut cases: Vec<(String, Vec<u64>, Vec<f64>)> = Vec::new();
    let whole = [0u64, 1, 7, 42, 255, 65535, 1 << 31, u32::MAX as u64, -1i64 as u64, -42i64 as u64, i64::MIN as u64, i64::MAX as u64];
    for c in ["d", "i", "u", "x", "X", "o", "c", "p"] {
        for flags in ["", "-", "+", " ", "#", "0", "-0", "+0", "#0", " 0"] {
            for w in ["", "1", "6", "12", ".0", ".1", ".5", "8.3", "3.8"] {
                for size in ["", "l", "ll", "h", "hh", "z", "j"] {
                    if matches!(c, "c" | "p") && (!size.is_empty() || w.contains('.')) {
                        continue;
                    }
                    let v = whole[b.below(whole.len() as u64) as usize];
                    let v = if c == "c" { b'a' as u64 + (v & 7) } else { v };
                    cases.push((format!("<%{flags}{w}{size}{c}>"), vec![v], vec![]));
                }
            }
        }
    }
    let real = [0.0, -0.0, 1.0, -1.0, 0.5, 2.5, 0.1, 1.005, 2.675, 99.99, 0.00012345, 123456.789, 1e10, 1e15, 1e16, 1e21, 1e-5, 1e-10, 3.14159265358979, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 9.9999995, 0.000099999, 1.7976931348623157e308];
    for c in ["f", "e", "g", "F", "E", "G", "a"] {
        for flags in ["", "-", "+", " ", "#", "0"] {
            for w in ["", "10", ".0", ".1", ".2", ".3", ".6", "12.4", ".10", ".15"] {
                for _ in 0..4 {
                    let v = if b.below(3) == 0 { real[b.below(real.len() as u64) as usize] } else { b.between(-1000.0, 1000.0) * 10f64.powi(b.below(12) as i32 - 6) };
                    cases.push((format!("<%{flags}{w}{c}>"), vec![], vec![v]));
                }
            }
        }
    }
    for f in ["<%s>", "<%10s>", "<%-10s>", "<%.3s>", "<%10.2s>", "<%05s>"] {
        cases.push((f.into(), vec![s], vec![]));
        cases.push((f.into(), vec![0], vec![]));
        cases.push((f.replace('s', "ls"), vec![w], vec![]));
    }
    cases.push(("%d %s %f %d %d %d %d %d %g %x".into(), vec![1, s, 2, 3, 4, 5, 6, 7], vec![0.5, 1.25]));
    cases.push(("%*d|%-*d|%.*f|%%|%5%|%q|%".into(), vec![6, 5, 4, 3, 2], vec![0.125]));
    cases.push(("%lc|%5c|%-5c|".into(), vec![0xE9, 65, 66], vec![]));
    for (name, wide) in [("vsnprintf", false), ("vsprintf", false), ("vswprintf", true)] {
        let ours = match name { "vsnprintf" => clib::print::vsnprintf as *const () as u64, "vsprintf" => clib::print::vsprintf as *const () as u64, _ => clib::print::vswprintf as *const () as u64 };
        let Some(theirs) = b.theirs.get(&sce_elf::nid::nid_for_name(name)).copied() else {
            crate::warn!("clib: {name}: not in Sony's");
            continue;
        };
        let mut bad = Vec::new();
        for (f, v, r) in &cases {
            let g = Given::new(v, r, 0);
            let one = |at: u64, room: u64| unsafe {
                if wide {
                    let (f, mut to) = (f.encode_utf16().chain([0]).collect::<Vec<u16>>(), vec![0x55u16; 700]);
                    let n = f!(at, fn(*mut u16, u64, *const u16, *mut clib::print::Rest) -> i32)(to.as_mut_ptr(), room, f.as_ptr(), &mut g.rest(0));
                    (n, String::from_utf16_lossy(&to[..to.iter().position(|&c| c == 0).unwrap_or(9)]))
                } else {
                    let (f, mut to) = (f.bytes().chain([0]).collect::<Vec<u8>>(), vec![0x55u8; 700]);
                    let n = if name == "vsprintf" { f!(at, fn(*mut u8, *const u8, *mut clib::print::Rest) -> i32)(to.as_mut_ptr(), f.as_ptr(), &mut g.rest(0)) } else { f!(at, fn(*mut u8, u64, *const u8, *mut clib::print::Rest) -> i32)(to.as_mut_ptr(), room, f.as_ptr(), &mut g.rest(0)) };
                    (n, shown(&to))
                }
            };
            for room in [700, 5] {
                if room == 5 && name == "vsprintf" {
                    continue;
                }
                let (u, v2) = (one(ours, room), one(theirs, room));
                if u != v2 {
                    bad.push(format!("{f:?} {:x?} {r:?} in {room}: ours {u:?} theirs {v2:?}", v));
                }
            }
        }
        // (One of each kind of difference is enough to see it.)
        let mut kinds: HashMap<String, (u32, String)> = HashMap::new();
        for x in &bad {
            let k = x.split('"').nth(1).unwrap_or("").chars().filter(|c| c.is_ascii_alphabetic()).collect::<String>();
            let e = kinds.entry(k).or_insert((0, x.clone()));
            e.0 += 1;
        }
        let l: Vec<String> = kinds.values().map(|(n, x)| format!("({n}) {x}")).collect();
        crate::info!("clib: {name}: {} of {} differ", bad.len(), cases.len());
        l.iter().for_each(|x| crate::info!("clib:   {x}"));
        b.seen += 1;
        b.bad += !bad.is_empty() as u32;
    }
}

fn scanned(b: &mut Both) {
    let Some(theirs) = b.theirs.get(&sce_elf::nid::nid_for_name("vsscanf")).copied() else {
        crate::warn!("clib: vsscanf: not in Sony's");
        return;
    };
    let mut bad = Vec::new();
    let formats = ["%d", "%i", "%u", "%x", "%5d", "%ld", "%hd", "%f", "%lf", "%s", "%3s", "%c", "%3c", "%[0-9a-f]", "%[^,]", "%d,%d", "%d %d", " %d%n", "%*d%d", "%d%%", "x%d", "%4f%d", "%[]a]", "%x:%x"];
    let texts = NUMBERS.iter().chain(&["12,34", "12 34 56", "a,b", "x5", "ff:1A", "50%", "]a]b", "12345678", "1.5e", "  word next"]);
    let mut n = 0;
    for s in texts {
        for f in formats {
            let one = |at: u64| unsafe {
                let mut to = [[0x55u8; 32]; 3];
                let p: Vec<u64> = to.iter_mut().map(|t| t.as_mut_ptr() as u64).collect();
                let g = Given::new(&p, &[], 0);
                let (s, f) = (s.bytes().chain([0]).collect::<Vec<u8>>(), f.bytes().chain([0]).collect::<Vec<u8>>());
                let r = f!(at, fn(*const u8, *const u8, *mut clib::print::Rest) -> i32)(s.as_ptr(), f.as_ptr(), &mut g.rest(0));
                (r, to)
            };
            let (u, v) = (one(clib::scan::vsscanf as *const () as u64), one(theirs));
            n += 1;
            if u != v {
                let say = |x: &(i32, [[u8; 32]; 3])| format!("{} {:x?} {:x?}", x.0, &x.1[0][..8], &x.1[1][..4]);
                bad.push(format!("{s:?} by {f:?}: ours {} theirs {}", say(&u), say(&v)));
            }
        }
    }
    b.say("vsscanf", n, &bad);
}

fn times(b: &mut Both) {
    use clib::time::Date;
    let moments: Vec<i64> = [0, 1, -1, 86_399, 951_782_400, 951_868_800, 1_435_743_004, 1_766_534_400, 4_102_444_799, 253_402_300_799].into_iter().chain((0..500).map(|_| b.below(4_000_000_000) as i64)).collect();
    if let Some((a, c)) = b.pair("gmtime") {
        let bad: Vec<String> = moments.iter().filter_map(|t| unsafe {
            let (u, v) = (*f!(a, fn(*const i64) -> *const Date)(t), *f!(c, fn(*const i64) -> *const Date)(t));
            (u != v).then(|| format!("{t}: ours {u:?} theirs {v:?}"))
        }).collect();
        b.say("gmtime", moments.len(), &bad);
    }
    if let Some((a, c)) = b.pair("mktime") {
        let mut l: Vec<Date> = moments.iter().map(|&t| clib::time::date(t)).collect();
        l.extend([Date { day: 32, month: 12, year: 124, ..Default::default() }, Date { second: 4000, day: -3, year: 100, ..Default::default() }, Date { month: -5, day: 1, year: 110, hour: 30, ..Default::default() }]);
        let bad: Vec<String> = l.iter().filter_map(|d| unsafe {
            let (mut p, mut q) = (*d, *d);
            let (u, v) = (f!(a, fn(*mut Date) -> i64)(&mut p), f!(c, fn(*mut Date) -> i64)(&mut q));
            (u != v || p != q).then(|| format!("{d:?}: ours {u} {p:?} theirs {v} {q:?}"))
        }).collect();
        b.say("mktime", l.len(), &bad);
    }
    if let Some((a, c)) = b.pair("strftime") {
        let mut bad = Vec::new();
        for t in &moments[..40] {
            let d = clib::time::date(*t);
            for k in "aAbBcCdDeFgGhHIjmMnprRStTuUVwWxXyYzZ%".chars() {
                let format = format!("%{k}\0");
                let one = |f: u64| unsafe {
                    let mut to = [0u8; 80];
                    (f!(f, fn(*mut u8, u64, *const u8, *const Date) -> u64)(to.as_mut_ptr(), 80, format.as_ptr(), &d), shown(&to))
                };
                let (u, v) = (one(a), one(c));
                if u != v {
                    bad.push(format!("%{k} of {t}: ours {u:?} theirs {v:?}"));
                }
            }
        }
        b.say("strftime", 40 * 37, &bad);
    }
}

extern "sysv64" fn low_half(a: *const u32, b: *const u32) -> i32 {
    let (a, b) = unsafe { (*a & 0xFFFF, *b & 0xFFFF) };
    (a > b) as i32 - (a < b) as i32
}
fn sorted(b: &mut Both) {
    if let Some((a, c)) = b.pair("qsort") {
        let mut bad = Vec::new();
        let mut n = 0;
        for size in [0usize, 1, 2, 5, 31, 32, 33, 34, 40, 41, 42, 43, 60, 100, 333, 1000, 4000] {
            for kinds in [1u64, 2, 5, 20, 300, 60000] {
                for order in 0..4 {
                    let mut v: Vec<u32> = (0..size).map(|i| b.below(kinds) as u32 | (i as u32) << 16).collect();
                    match order {
                        1 => v.sort_by_key(|x| x & 0xFFFF),
                        2 => v.sort_by_key(|x| !(x & 0xFFFF)),
                        // (One that is hard on the pivots.)
                        3 => v.iter_mut().enumerate().for_each(|(i, x)| *x = *x & 0xFFFF_0000 | (if i % 2 == 0 { i } else { size - i }) as u32 & 0xFFFF),
                        _ => {}
                    }
                    let (mut p, mut q) = (v.clone(), v);
                    unsafe {
                        f!(a, fn(*mut u32, usize, usize, u64))(p.as_mut_ptr(), size, 4, low_half as *const () as u64);
                        f!(c, fn(*mut u32, usize, usize, u64))(q.as_mut_ptr(), size, 4, low_half as *const () as u64);
                    }
                    n += 1;
                    if p != q {
                        bad.push(format!("{size} of {kinds} kinds, order {order}: first at {:?}", p.iter().zip(&q).position(|(x, y)| x != y)));
                    }
                }
            }
        }
        b.say("qsort", n, &bad);
    }
    if let (Some((a, c)), Some((sa, sc))) = (b.pair("rand"), b.pair("srand")) {
        let mut bad = Vec::new();
        for seed in [None, Some(0u32), Some(1), Some(12345), Some(u32::MAX)] {
            if let Some(s) = seed {
                unsafe { (f!(sa, fn(u32))(s), f!(sc, fn(u32))(s)) };
            }
            for i in 0..1000 {
                let (u, v) = unsafe { (f!(a, fn() -> i32)(), f!(c, fn() -> i32)()) };
                if u != v {
                    bad.push(format!("{seed:?} {i}: ours {u} theirs {v}"));
                }
            }
        }
        b.say("rand", 5000, &bad);
    }
}

fn tables(b: &mut Both) {
    for name in ["_Getpctype", "_Getptolower", "_Getptoupper"] {
        let Some((a, c)) = b.pair(name) else { continue };
        let bad: Vec<String> = (-1..256).filter_map(|i| unsafe {
            let (u, v) = (*f!(a, fn() -> *const i16)().offset(i), *f!(c, fn() -> *const i16)().offset(i));
            (u != v).then(|| format!("{i:x}: ours {u:x} theirs {v:x}"))
        }).collect();
        b.say(name, 257, &bad);
    }
    if let Some((a, c)) = b.pair("localeconv") {
        let text = |p: u64| unsafe { std::ffi::CStr::from_ptr(p as *const i8).to_string_lossy().into_owned() };
        let bad: Vec<String> = (0..19).filter_map(|i| unsafe {
            let (u, v) = (*f!(a, fn() -> *const u64)().add(i), *f!(c, fn() -> *const u64)().add(i));
            let same = if i == 7 || i == 8 { u == v } else { text(u) == text(v) };
            (!same).then(|| format!("{:x}: ours {u:x} theirs {v:x}", i * 8))
        }).collect();
        b.say("localeconv", 19, &bad);
    }
    if let Some((a, c)) = b.pair("setlocale") {
        let mut bad = Vec::new();
        for what in [0, 1, 6, 7, 8] {
            for n in [None, Some(c""), Some(c"C"), Some(c"POSIX"), Some(c"de_DE")] {
                let p = n.map_or(0, |n| n.as_ptr() as u64);
                let say = |x: u64| if x == 0 { "none".to_string() } else { unsafe { std::ffi::CStr::from_ptr(x as *const i8).to_string_lossy().into_owned() } };
                let (u, v) = unsafe { (say(f!(a, fn(i32, u64) -> u64)(what, p)), say(f!(c, fn(i32, u64) -> u64)(what, p))) };
                if u != v {
                    bad.push(format!("{what} {n:?}: ours {u} theirs {v}"));
                }
            }
        }
        b.say("setlocale", 25, &bad);
    }
    if let Some((a, c)) = b.pair("strerror") {
        let text = |f: u64, e: i32| unsafe { std::ffi::CStr::from_ptr(f!(f, fn(i32) -> *const i8)(e)).to_string_lossy().into_owned() };
        let bad: Vec<String> = (0..40).filter_map(|e| (text(a, e) != text(c, e)).then(|| format!("{e}: ours {:?} theirs {:?}", text(a, e), text(c, e)))).collect();
        b.say("strerror", 40, &bad);
    }
}

fn speed(b: &mut Both) {
    let time = |b: &mut Both, name: &str, what: &str, go: &dyn Fn(u64)| {
        let Some((a, c)) = b.pair(name) else { return };
        let one = |f: u64| (0..7).map(|_| { let t = Instant::now(); (0..20_000).for_each(|_| go(f)); t.elapsed().as_nanos() as f64 / 2e4 }).fold(f64::MAX, f64::min);
        crate::info!("clib: {name} {what}: ours {:.1} ns, Sony's {:.1}", one(a), one(c));
    };
    let (from, to) = (vec![7u8; 1 << 17], vec![0u8; 1 << 17]);
    let (x, y) = (from.as_ptr() as u64, to.as_ptr() as u64);
    for n in [8u64, 40, 200, 4000, 100_000] {
        time(b, "memcpy", &format!("{n} bytes"), &|f| unsafe { std::hint::black_box(f!(f, fn(u64, u64, u64) -> u64)(y, x, n)); });
        time(b, "memset", &format!("{n} bytes"), &|f| unsafe { std::hint::black_box(f!(f, fn(u64, u64, u64) -> u64)(y, 0, n)); });
    }
    let (s, s2) = (c"m24_01_00_00/lantern_of_the_hunter", c"m24_01_00_00/lantern_of_the_hunteR");
    let (w, w2): (Vec<u16>, Vec<u16>) = (s.to_str().unwrap().encode_utf16().chain([0]).collect(), s2.to_str().unwrap().encode_utf16().chain([0]).collect());
    let (s, s2, w, w2) = (s.as_ptr() as u64, s2.as_ptr() as u64, w.as_ptr() as u64, w2.as_ptr() as u64);
    time(b, "strlen", "of 34", &|f| unsafe { std::hint::black_box(f!(f, fn(u64) -> u64)(s)); });
    time(b, "wcslen", "of 34", &|f| unsafe { std::hint::black_box(f!(f, fn(u64) -> u64)(w)); });
    time(b, "strcmp", "of 34", &|f| unsafe { std::hint::black_box(f!(f, fn(u64, u64) -> i32)(s, s2)); });
    time(b, "wcscmp", "of 34", &|f| unsafe { std::hint::black_box(f!(f, fn(u64, u64) -> i32)(w, w2)); });
    time(b, "wmemcmp", "of 34", &|f| unsafe { std::hint::black_box(f!(f, fn(u64, u64, u64) -> i32)(w, w2, 34)); });
    time(b, "_FSin", "of 1.3", &|f| unsafe { std::hint::black_box(f!(f, fn(f32, u32) -> f32)(std::hint::black_box(1.3), 0)); });
    time(b, "_FSin", "of 20, as a cosine", &|f| unsafe { std::hint::black_box(f!(f, fn(f32, u32) -> f32)(std::hint::black_box(20.0), 1)); });
    time(b, "expf", "of 1.3", &|f| unsafe { std::hint::black_box(f!(f, fn(f32) -> f32)(std::hint::black_box(1.3))); });
    time(b, "_FLog", "of 1.3", &|f| unsafe { std::hint::black_box(f!(f, fn(f32, i32) -> f32)(std::hint::black_box(1.3), 0)); });
    time(b, "powf", "of 1.3 and 2.2", &|f| unsafe { std::hint::black_box(f!(f, fn(f32, f32) -> f32)(std::hint::black_box(1.3), 2.2)); });
    time(b, "atan2f", "", &|f| unsafe { std::hint::black_box(f!(f, fn(f32, f32) -> f32)(std::hint::black_box(1.3), 2.2)); });
    time(b, "acosf", "of 0.3", &|f| unsafe { std::hint::black_box(f!(f, fn(f32) -> f32)(std::hint::black_box(0.3))); });
    time(b, "tanf", "of 1.3", &|f| unsafe { std::hint::black_box(f!(f, fn(f32) -> f32)(std::hint::black_box(1.3))); });
    time(b, "fmod", "", &|f| unsafe { std::hint::black_box(f!(f, fn(f64, f64) -> f64)(std::hint::black_box(100.3), 2.2)); });
    time(b, "_Locksyslock", "", &|f| unsafe { std::hint::black_box(f!(f, fn(i32))(3)); });
}
