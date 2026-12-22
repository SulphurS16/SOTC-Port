//! The game's job system as it stands, for the stall report (`main.rs`, "no flip for 10 s") and the `jobs` control command: its
//! queues, every job array the pool has given out and where it is (in a queue, waiting for a counter, or nowhere), the jobs parked on
//! counters, each worker's state. For the starts that hung while loading (`STATUS.md`, ninth turn, item 4): the frame's `RenderJob`
//! was begun and never ran.
//!
//! The layout as read in `bpe::threading::JobSystem` (`ENGINE.md`, "The job system's workers"): `BeginJobArray` 0x35480 takes an
//! array from the pool and fills it, its kick 0x35250 puts it into the queue of its priority (0x38550) and sets the event flag of each
//! worker its mask names; the workers' idle code (0x38b40) and their search for work (0x38d40) look only at queues whose count for that
//! worker isn't 0; an array whose counter condition isn't met yet waits in a list (+0xc10) until `NotifyCounterUpdate` (0x38030) puts
//! it back; jobs that wait for counters once taken are parked (+0xc18, +0xc20) and come back into a queue's ready list (+0x2038).
//!
//! Each structure's memory is checked once (`mem::readable` asks Windows, which takes milliseconds in this process: checking every
//! read made a dump take 13 s), then read as it is.

use crate::mem::readable;

/// The global `JobSystem` pointer (the main module's data).
const JOB_SYSTEM: u64 = 0x2EA4718;
const SCHEDULER: u64 = 0x1490;
const ARRAY: u64 = 0x9b8;
const QUEUE: u64 = 0x2078;
const JOB: u64 = 0xf0;
const RECORD: u64 = 0x120;
const PRIORITIES: u64 = 8;
/// Slots for workers in the queues' counts (the object has room for six).
const SLOTS: u64 = 6;

/// Memory already checked: [lo, hi).
#[derive(Default)]
struct Seen(Vec<(u64, u64)>);

impl Seen {
    fn ok(&mut self, a: u64, len: u64) -> bool {
        if a == 0 {
            return false;
        }
        let Some(end) = a.checked_add(len) else { return false };
        if self.0.iter().any(|&(lo, hi)| a >= lo && end <= hi) {
            return true;
        }
        if readable(a, len) {
            self.0.push((a, end));
            return true;
        }
        false
    }
}

/// Reads memory checked through `Seen` (or the scheduler's, checked first).
fn rd<T: Copy + Default>(a: u64) -> T {
    unsafe { std::ptr::read_unaligned(a as *const T) }
}

struct Dump {
    seen: Seen,
}

impl Dump {
    /// A field of something not checked yet, or the default when it isn't readable.
    fn get<T: Copy + Default>(&mut self, a: u64) -> T {
        if self.seen.ok(a, std::mem::size_of::<T>() as u64) { rd(a) } else { T::default() }
    }

    fn name(&mut self, a: u64) -> String {
        // (Up to 48 bytes, not past the end of its 4 KiB page unless that page is readable too.)
        let first = (0x1000 - (a & 0xfff)).min(48);
        if !self.seen.ok(a, first) {
            return format!("{a:#x}");
        }
        let len = if first < 48 && self.seen.ok(a + first, 48 - first) { 48 } else { first };
        let mut s = String::new();
        for i in 0..len {
            let c: u8 = rd(a + i);
            if c == 0 {
                break;
            }
            s.push(if (0x20..0x7f).contains(&c) { c as char } else { '?' });
        }
        s
    }

    /// A wait condition: the counter's address, the value it waits for, the mode (0: equal, 1: at most), and the counter's value now.
    fn cond(&mut self, c: u64, v: i64, mode: u32) -> String {
        if c == 0 {
            return "-".into();
        }
        let now: i64 = self.get(c);
        format!("{c:#x} {} {v} (now {now})", if mode == 0 { "==" } else if mode == 1 { "<=" } else { "?" })
    }

    /// An array's jobs still to take: their names, a few.
    fn jobs_left(&mut self, a: u64) -> String {
        if !self.seen.ok(a, ARRAY) {
            return format!("[{a:#x} not readable]");
        }
        let (begin, end): (u64, u64) = (rd(a), rd(a + 8));
        if end < begin || end - begin > 10 * JOB || begin < a || end > a + ARRAY {
            return format!("[begin {begin:#x} end {end:#x}]");
        }
        let n = (end - begin) / JOB;
        let pointers: Vec<u64> = (0..n.min(4)).map(|k| rd(begin + k * JOB)).collect();
        let mut names: Vec<String> = pointers.into_iter().map(|p| self.name(p)).collect();
        if n > 4 {
            names.push(format!("+{}", n - 4));
        }
        format!("{n} left [{}]", names.join(", "))
    }

    /// A job taken from its array (a record of 0x120 bytes: the job, then its mask, priority, serial, when and by whom begun).
    fn record(&mut self, r: u64) -> String {
        let (n, c1, v1, m1, c2, v2, m2) = (rd::<u64>(r), rd(r + 0x68), rd(r + 0x70), rd(r + 0x78), rd(r + 0x80), rd(r + 0x88), rd(r + 0x90));
        let (a, b) = (self.cond(c1, v1, m1), self.cond(c2, v2, m2));
        let name = self.name(n);
        format!("'{name}' priority {}, mask {:#x}, flags {:#x}: waits {a} and {b}", rd::<i32>(r + 0xf4), rd::<u32>(r + 0xf0), rd::<u32>(r + 0xe8))
    }
}

/// Read under the scheduler's mutex (+0xb80, which every change of the queues and lists holds) when it is free within 200 ms: else
/// as it stands (a stall with the mutex held is itself worth seeing).
pub fn report() -> String {
    let base = crate::title_patches::eboot();
    let js: u64 = if base != 0 && readable(base + JOB_SYSTEM, 8) { rd(base + JOB_SYSTEM) } else { 0 };
    let s: u64 = if js != 0 && readable(js + 8, 8) { rd(js + 8) } else { 0 };
    if s == 0 || !readable(s, SCHEDULER) {
        return format!("job system: not found ({js:#x})");
    }
    let t0 = std::time::Instant::now();
    let (text, held, _) = unsafe { crate::hle::kernel::sync::with_guest_mutex(s + 0xb80, std::time::Duration::from_millis(200), || read(js, s)) };
    format!(
        "{text}\n  ({}, {:.1} ms)",
        if held { "read under the scheduler's mutex" } else { "read without the scheduler's mutex: it stayed held" },
        t0.elapsed().as_secs_f64() * 1e3
    )
}

fn read(js: u64, s: u64) -> String {
    let mut d = Dump { seen: Seen::default() };
    d.seen.0.push((s, s + SCHEDULER));
    let workers = rd::<u64>(s + 0x3a0).min(SLOTS);
    // (Counters come from a pool of their own, 0x800, `AllocateCounter` 0x34b10 at +0xc40: when it is empty it hands out none, and
    // a caller that waits for one tries again; the long tours with six workers stuck loading so.)
    let mut out = format!(
        "job system {js:#x} (scheduler {s:#x}): {workers} workers, not idle {}, stopping {}, arrays given out {} of {}, waiting-list nodes {} of {}, counters given out {} of {}",
        rd::<i64>(s + 0x3b0),
        rd::<u8>(s),
        rd::<u32>(s + 0xb70),
        rd::<u32>(s + 0xb74),
        rd::<u32>(s + 0xc08),
        rd::<u32>(s + 0xc0c),
        rd::<u32>(s + 0xd70),
        rd::<u32>(s + 0xd74)
    );
    for w in 0..workers {
        let set_aside = rd::<u64>(s + 0xeb0 + w * RECORD);
        let what = if set_aside != 0 { d.name(rd(s + 0xdb8 + w * RECORD)) } else { "-".into() };
        out.push_str(&format!(
            "\n  worker {w}: running {:#x} (id {}), fiber {:#x}, a job set aside {set_aside:#x} ({what}), last awake {}",
            rd::<u64>(s + 0x4c8 + w * 0x128),
            rd::<u32>(s + 0x4bc + w * 0x128),
            rd::<u64>(s + 0x4f0 + w * 0x128),
            rd::<u64>(s + 0xd88 + w * 8)
        ));
    }
    // Where each array is: (queue, place) or waiting.
    let mut place: std::collections::HashMap<u64, String> = std::collections::HashMap::new();
    let q: u64 = rd(s + 0x1478);
    if !d.seen.ok(q, PRIORITIES * QUEUE) {
        out.push_str(&format!("\n  queues not readable ({q:#x})"));
    } else {
        for p in 0..PRIORITIES {
            let qp = q + p * QUEUE;
            let count: u64 = rd(qp);
            let per: Vec<u64> = (0..workers).map(|w| rd(qp + 8 + w * 8)).collect();
            let ready: u64 = rd(qp + 0x2038);
            let rper: Vec<u64> = (0..workers).map(|w| rd(qp + 0x2040 + w * 8)).collect();
            if count == 0 && ready == 0 && per.iter().chain(&rper).all(|&n| n == 0) {
                continue;
            }
            out.push_str(&format!("\n  queue {p}: {count} arrays{}, for each worker {per:?}; {ready} ready jobs, for each worker {rper:?}", if count >= 0x400 { " (FULL)" } else { "" }));
            for k in 0..count.min(0x400) {
                let a: u64 = rd(qp + 0x38 + k * 8);
                place.insert(a, format!("queue {p} #{k}"));
                if k < 12 {
                    let left = d.jobs_left(a);
                    let mask = d.get::<u32>(a + 0x998);
                    out.push_str(&format!("\n    #{k} {a:#x}: {left}, mask {mask:#x}"));
                }
            }
            let rb: u64 = rd(qp + 0x2070);
            if ready > 0 && d.seen.ok(rb, ready.min(64) * RECORD) {
                for k in 0..ready.min(16) {
                    let line = d.record(rb + k * RECORD);
                    out.push_str(&format!("\n    ready {k}: {line}"));
                }
            }
        }
    }
    let mut node: u64 = rd(s + 0xc10);
    let mut n = 0;
    while node != 0 && n < 256 && d.seen.ok(node, 16) {
        let a: u64 = rd(node);
        place.insert(a, "waiting".into());
        if n < 16 {
            let left = d.jobs_left(a);
            let (c, v, m) = (d.get(a + 0x980), d.get(a + 0x988), d.get(a + 0x990));
            let cond = d.cond(c, v, m);
            out.push_str(&format!("\n  waiting array {a:#x}: {left}, for {cond}"));
        }
        node = rd(node + 8);
        n += 1;
    }
    if n > 0 {
        out.push_str(&format!("\n  {n} arrays waiting for counters"));
    }
    let parked: u64 = rd(s + 0xc20);
    let pb: u64 = rd(s + 0xc18);
    if parked > 0 {
        out.push_str(&format!("\n  {parked} jobs parked on counters:"));
        if d.seen.ok(pb, parked.min(256) * RECORD) {
            for k in 0..parked.min(32) {
                let line = d.record(pb + k * RECORD);
                out.push_str(&format!("\n    {line}"));
            }
        }
    }
    // Every array the pool has given out (its bit set at +0xae0), and where it is.
    let pool: u64 = rd(s + 0xb60);
    let cap = (rd::<u32>(s + 0xb74) as u64).min(0x400);
    let mut lost = 0;
    if d.seen.ok(pool, cap * ARRAY) {
        for k in 0..cap {
            let bits: u64 = rd(s + 0xae0 + (k / 64) * 8);
            if bits & (1 << (k % 64)) == 0 {
                continue;
            }
            let a = pool + k * ARRAY;
            let at = place.get(&a).cloned().unwrap_or_else(|| {
                lost += 1;
                "NOWHERE".into()
            });
            let left = d.jobs_left(a);
            let cond = d.cond(rd(a + 0x980), rd(a + 0x988), rd(a + 0x990));
            out.push_str(&format!(
                "\n  array {k} {a:#x} ({at}): {left}, priority {}, mask {:#x}, kicked {}, waits for {cond}, begun at {} by {:#x}",
                rd::<i32>(a + 0x9a0),
                rd::<u32>(a + 0x998),
                rd::<u8>(a + 0x99c),
                rd::<u64>(a + 0x9a8),
                rd::<u64>(a + 0x9b0)
            ));
        }
    } else {
        out.push_str(&format!("\n  the array pool isn't readable ({pool:#x})"));
    }
    out.push_str(&format!("\n  {lost} arrays given out are in no queue and no list; time now {}", unsafe { core::arch::x86_64::_rdtsc() }));
    out
}
