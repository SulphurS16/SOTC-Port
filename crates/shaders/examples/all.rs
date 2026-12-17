//! Translates every different program of a pack and says what went wrong, by kind:
//!   all <pack> [--write <folder>] [--only <text in the name>] [--slow]
//! `--write` leaves each module as <hash>.spv (then tools/run/spvval.sh validates them) and an index.
use shaders::{Options, Program, Stage, Variant};
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
#[path = "pack.rs"]
mod pack;

fn kind(s: &str) -> String {
    // Numbers differ from place to place: one kind of message.
    let mut o = String::new();
    let mut digits = false;
    for c in s.split_once(": ").map_or(s, |x| if x.0.starts_with("0x") { x.1 } else { s }).chars() {
        if c.is_ascii_digit() {
            if !digits { o.push('#'); }
            digits = true;
        } else {
            digits = false;
            o.push(c);
        }
    }
    o
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let opt = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let (write, only) = (opt("--write"), opt("--only"));
    let t0 = std::time::Instant::now();
    let programs = pack::programs(&a[0], only.as_deref());
    println!("{} different programs read in {:.1} s", programs.len(), t0.elapsed().as_secs_f32());
    if let Some(d) = &write { std::fs::create_dir_all(d).unwrap(); }
    let (next, words, good) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let errors: Mutex<BTreeMap<String, (usize, String)>> = Mutex::default();
    let warnings: Mutex<BTreeMap<String, (usize, String)>> = Mutex::default();
    let counts: Mutex<HashMap<&'static str, usize>> = Mutex::default();
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(8, |n| n.get()) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some((name, hash, p)) = programs.get(i) else { return };
                let r = std::panic::catch_unwind(|| p.translate(&Options::default(), &Variant::default())).unwrap_or_else(|_| Err("panicked".into()));
                match r {
                    Ok(x) => {
                        good.fetch_add(1, Ordering::Relaxed);
                        words.fetch_add(x.spirv.len(), Ordering::Relaxed);
                        let mut c = counts.lock().unwrap();
                        for (n, on) in [("as a wave", x.wave), ("right only where 64 lanes run together", x.wave64), ("with subgroup operations", x.subgroups), ("without structured control flow", !x.structured), ("that write memory", x.writes_memory), ("pixel programs that write memory", x.writes_memory && x.stage == Stage::Pixel)] {
                            if on { *c.entry(n).or_default() += 1; }
                        }
                        drop(c);
                        for w in &x.warnings {
                            let mut m = warnings.lock().unwrap();
                            let e = m.entry(kind(w)).or_insert((0, name.clone()));
                            e.0 += 1;
                        }
                        if let Some(d) = &write {
                            let b: Vec<u8> = x.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                            std::fs::write(format!("{d}/{hash:016x}.spv"), b).unwrap();
                        }
                    }
                    Err(x) => {
                        let mut m = errors.lock().unwrap();
                        let e = m.entry(kind(&x)).or_insert((0, name.clone()));
                        e.0 += 1;
                    }
                }
            });
        }
    });
    println!("{} translated in {:.1} s, {:.1} MiB of SPIR-V", good.load(Ordering::Relaxed), t0.elapsed().as_secs_f32(), words.load(Ordering::Relaxed) as f32 * 4.0 / 1048576.0);
    for (n, c) in counts.lock().unwrap().iter() { println!("  {c:6} {n}"); }
    for (what, m) in [("not translated", &errors), ("warnings", &warnings)] {
        let m = m.lock().unwrap();
        println!("{what}: {} kinds", m.len());
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.1.0));
        for (k, (n, e)) in v { println!("  {n:6} {k}   e.g. {e}"); }
    }
    if let Some(d) = &write {
        let s: String = programs.iter().map(|(n, h, p)| format!("{h:016x} {:?} {n}\n", p.stage)).collect();
        std::fs::write(format!("{d}/index.txt"), s).unwrap();
    }
}
