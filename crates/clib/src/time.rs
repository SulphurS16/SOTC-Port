//! The clock and the calendar.

use std::cell::UnsafeCell;
use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub fn table(l: &mut Vec<(&'static str, u64, bool)>) {
    functions!(l, time, clock, difftime, gmtime, gmtime_s, localtime, localtime_s, mktime, strftime);
}

/// A moment of the calendar: months from 0, years since 1900.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Date {
    pub second: i32,
    pub minute: i32,
    pub hour: i32,
    pub day: i32,
    pub month: i32,
    pub year: i32,
    pub weekday: i32,
    pub yearday: i32,
    pub summer: i32,
}

/// Days since 1 January 1970, for any month (from 1) and day.
fn days(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let (era, m) = (y.div_euclid(400), (month + 9) % 12);
    let year_of_era = y.rem_euclid(400);
    era * 146_097 + year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + (153 * m + 2) / 5 + day - 1 - 719_468
}
pub fn date(t: i64) -> Date {
    let (d, s) = (t.div_euclid(86_400), t.rem_euclid(86_400));
    let z = d + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (day, month) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let year = yoe + era * 400 + (month <= 2) as i64;
    Date {
        second: (s % 60) as i32,
        minute: (s / 60 % 60) as i32,
        hour: (s / 3600) as i32,
        day: day as i32,
        month: month as i32 - 1,
        year: (year - 1900) as i32,
        weekday: (d + 4).rem_euclid(7) as i32,
        yearday: (d - days(year, 1, 1)) as i32,
        summer: 0,
    }
}
fn zone(t: i64) -> (i32, bool) {
    crate::host().map_or((0, false), |h| (h.zone)(t))
}
fn local(t: i64) -> Date {
    let (ahead, summer) = zone(t);
    Date { summer: summer as i32, ..date(t + ahead as i64) }
}
/// Each thread's own, as games may ask on several at once.
fn kept(d: Date) -> *mut Date {
    thread_local!(static D: UnsafeCell<Date> = UnsafeCell::new(Date::default()));
    D.with(|k| {
        // SAFETY: this thread's.
        unsafe { *k.get() = d };
        k.get()
    })
}

const DAYS: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

/// The week of a year by ISO 8601, and the year it counts to.
fn week(d: &Date) -> (i32, i32) {
    let from_monday = (d.weekday + 6) % 7;
    let w = (d.yearday - from_monday + 10) / 7;
    let long = |y: i32| {
        let p = |y: i32| (y + y / 4 - y / 100 + y / 400) % 7;
        p(y) == 4 || p(y - 1) == 3
    };
    let y = d.year + 1900;
    match w {
        0 => (52 + long(y - 1) as i32, y - 1),
        53 if !long(y) => (1, y + 1),
        _ => (w, y),
    }
}
fn written(format: &[u8], d: &Date, out: &mut String) {
    let name = |l: &[&'static str], i: i32| l.get(i as usize).copied().unwrap_or("?");
    let mut f = format.iter();
    while let Some(&c) = f.next() {
        if c != b'%' {
            out.push(c as char);
            continue;
        }
        let mut c = f.next().copied().unwrap_or(0);
        while matches!(c, b'E' | b'O' | b'#') {
            c = f.next().copied().unwrap_or(0);
        }
        let twelve = if d.hour % 12 == 0 { 12 } else { d.hour % 12 };
        let text = match c {
            b'a' => name(&DAYS, d.weekday)[..3.min(name(&DAYS, d.weekday).len())].into(),
            b'A' => name(&DAYS, d.weekday).into(),
            b'b' | b'h' => name(&MONTHS, d.month)[..3.min(name(&MONTHS, d.month).len())].into(),
            b'B' => name(&MONTHS, d.month).into(),
            b'c' => return written_and(b"%a %b %e %H:%M:%S %Y", d, out, f.as_slice()),
            b'C' => format!("{:02}", (d.year + 1900).div_euclid(100)),
            b'd' => format!("{:02}", d.day),
            b'D' | b'x' => return written_and(b"%m/%d/%y", d, out, f.as_slice()),
            b'e' => format!("{:2}", d.day),
            b'F' => return written_and(b"%Y-%m-%d", d, out, f.as_slice()),
            b'g' => format!("{:02}", week(d).1.rem_euclid(100)),
            b'G' => format!("{}", week(d).1),
            b'H' => format!("{:02}", d.hour),
            b'I' => format!("{twelve:02}"),
            b'j' => format!("{:03}", d.yearday + 1),
            b'm' => format!("{:02}", d.month + 1),
            b'M' => format!("{:02}", d.minute),
            b'n' => "\n".into(),
            b'p' => if d.hour < 12 { "AM" } else { "PM" }.into(),
            b'r' => return written_and(b"%I:%M:%S %p", d, out, f.as_slice()),
            b'R' => return written_and(b"%H:%M", d, out, f.as_slice()),
            b'S' => format!("{:02}", d.second),
            b't' => "\t".into(),
            b'T' | b'X' => return written_and(b"%H:%M:%S", d, out, f.as_slice()),
            b'u' => format!("{}", if d.weekday == 0 { 7 } else { d.weekday }),
            b'U' => format!("{:02}", (d.yearday + 7 - d.weekday) / 7),
            b'V' => format!("{:02}", week(d).0),
            b'w' => format!("{}", d.weekday),
            b'W' => format!("{:02}", (d.yearday + 7 - (d.weekday + 6) % 7) / 7),
            b'y' => format!("{:02}", d.year.rem_euclid(100)),
            b'Y' => format!("{}", d.year + 1900),
            // (The console's locale has no names for zones.)
            b'z' | b'Z' => String::new(),
            b'%' => "%".into(),
            0 => break,
            _ => (c as char).into(),
        };
        out.push_str(&text);
    }
}
fn written_and(part: &[u8], d: &Date, out: &mut String, rest: &[u8]) {
    written(part, d, out);
    written(rest, d, out);
}

game! {
fn time(to: *mut i64) -> i64 {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
    if !to.is_null() {
        *to = t;
    }
    t
}
/// Millionths of a second since the first time it was asked.
fn clock() -> i64 {
    static BEGUN: OnceLock<Instant> = OnceLock::new();
    BEGUN.get_or_init(Instant::now).elapsed().as_micros() as i64
}
fn difftime(a: i64, b: i64) -> f64 {
    (a - b) as f64
}
fn gmtime(t: *const i64) -> *mut Date {
    kept(date(*t))
}
fn gmtime_s(t: *const i64, to: *mut Date) -> *mut Date {
    if t.is_null() || to.is_null() {
        return std::ptr::null_mut();
    }
    *to = date(*t);
    to
}
fn localtime(t: *const i64) -> *mut Date {
    kept(local(*t))
}
fn localtime_s(t: *const i64, to: *mut Date) -> *mut Date {
    if t.is_null() || to.is_null() {
        return std::ptr::null_mut();
    }
    *to = local(*t);
    to
}
/// Local time to seconds; what stands past its bounds (a 32nd day) goes on to the next, and the date is put right.
fn mktime(d: *mut Date) -> i64 {
    let v = *d;
    let month = v.month as i64;
    let day = days(v.year as i64 + 1900 + month.div_euclid(12), month.rem_euclid(12) + 1, 1) + v.day as i64 - 1;
    let t = day * 86_400 + v.hour as i64 * 3600 + v.minute as i64 * 60 + v.second as i64;
    let t = t - zone(t).0 as i64;
    *d = local(t);
    t
}
/// 0 when it doesn't fit.
fn strftime(to: *mut u8, room: usize, format: *const u8, d: *const Date) -> usize {
    let mut s = String::new();
    written(crate::text::bytes(format), &*d, &mut s);
    let b: Vec<u8> = s.chars().map(|c| c as u8).collect();
    if b.len() >= room {
        return 0;
    }
    std::ptr::copy_nonoverlapping(b.as_ptr(), to, b.len());
    *to.add(b.len()) = 0;
    b.len()
}
}

#[cfg(test)]
mod tests {
    use super::*;
    fn say(f: &str, d: &Date) -> String {
        let mut s = String::new();
        written(f.as_bytes(), d, &mut s);
        s
    }
    #[test]
    fn dates() {
        let d = date(951_782_400);
        assert_eq!((d.year, d.month, d.day, d.weekday, d.yearday), (100, 1, 29, 2, 59));
        assert_eq!(date(-1), Date { second: 59, minute: 59, hour: 23, day: 31, month: 11, year: 69, weekday: 3, yearday: 364, summer: 0 });
        for t in [0, 86_399, 951_868_800, 1_766_534_400, 4_102_444_799, -86_400 * 1000] {
            let mut d = date(t);
            assert_eq!(unsafe { mktime(&mut d) }, t);
        }
        let mut d = Date { day: 32, month: 12, year: 124, ..Default::default() };
        unsafe { mktime(&mut d) };
        assert_eq!((d.year, d.month, d.day), (125, 1, 1));
    }
    #[test]
    fn dates_as_text() {
        let d = date(1_435_743_004);
        assert_eq!(say("%c|%x|%X|%p|%j|%U|%W|%V|%G", &d), "Wed Jul  1 09:30:04 2015|07/01/15|09:30:04|AM|182|26|26|27|2015");
        assert_eq!(say("%Y-%m-%d %I%%", &date(0)), "1970-01-01 12%");
    }
}
