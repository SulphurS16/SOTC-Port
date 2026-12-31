//! Registers a translation reads that nothing in it ever writes: what they hold is the driver's guess, another one from card to card. Harmless where the game's program does the same (its
//! compiler left them so, and what comes of it isn't used); a fault of the translator's where it doesn't: until 2026-12-31 the lane of `v_readlane_b32` came out of such a register, and AMD's cards
//! were lost with it.
//!   unset <pack> [--threads N] [--one HASH]
use shaders::{Options, Program, Variant};
use std::collections::{BTreeMap, HashMap, HashSet};
#[path = "pack.rs"]
mod pack;

/// Which of the program's registers those are: s0 to s127, then v0 to v255 (the order the translator declares them in).
fn unset(w: &[u32]) -> Vec<String> {
    let (mut vars, mut read, mut written) = (Vec::new(), HashSet::new(), HashSet::new());
    let mut at = 5;
    while at < w.len() {
        let (op, n) = (w[at] & 0xFFFF, (w[at] >> 16) as usize);
        match op {
            // OpVariable of the function's own, without a first value.
            59 if w[at + 3] == 7 && n == 4 => vars.push(w[at + 2]),
            59 if w[at + 3] == 7 => vars.push(0),
            61 => {
                read.insert(w[at + 3]);
            }
            62 => {
                written.insert(w[at + 1]);
            }
            _ => {}
        }
        at += n.max(1);
    }
    let name: HashMap<u32, String> = vars.iter().take(384).enumerate().map(|(i, v)| (*v, if i < 128 { format!("s{i}") } else { format!("v{}", i - 128) })).collect();
    let mut l: Vec<(usize, String)> = vars.iter().enumerate().filter(|(_, v)| **v != 0 && read.contains(v) && !written.contains(v)).map(|(i, v)| (i, name.get(v).cloned().unwrap_or(format!("variable {i}")))).collect();
    l.sort();
    l.into_iter().map(|x| x.1).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let one = opt("--one").and_then(|h| u64::from_str_radix(&h, 16).ok());
    let mut l: Vec<(String, u64, Program)> = Vec::new();
    let mut seen = HashSet::new();
    pack::each(&a[0], |name, d| {
        if name.ends_with("_shipping.csdr") {
            for p in Program::all(d).into_iter().flatten() {
                let h = pack::hash(&p.code);
                if one.is_none_or(|x| x == h) && seen.insert(h) {
                    l.push((name.to_string(), h, p));
                }
            }
        }
    });
    let threads: usize = opt("--threads").and_then(|n| n.parse().ok()).unwrap_or(8);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let found = std::sync::Mutex::new(BTreeMap::<(String, String), Vec<String>>::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((name, h, p)) = l.get(i) else { break };
                let Ok(x) = p.translate(&Options::default(), &Variant::default()) else { continue };
                let u = unset(&x.spirv);
                if !u.is_empty() {
                    let how = format!("{:?}{}", p.stage, if x.wave { ", as a wave" } else { "" });
                    found.lock().unwrap().entry((how, u.join(" "))).or_default().push(format!("{h:016x} {}", name.rsplit('/').next().unwrap_or(name)));
                }
            });
        }
    });
    let f = found.into_inner().unwrap();
    println!("{} programs, {} read registers nothing writes", l.len(), f.values().map(|v| v.len()).sum::<usize>());
    let mut f: Vec<_> = f.into_iter().collect();
    f.sort_by_key(|x| std::cmp::Reverse(x.1.len()));
    for ((how, regs), v) in f {
        println!("{:5} {how}: {regs}    {}", v.len(), v.iter().take(if one.is_some() || a.iter().any(|x| x == "--all") { usize::MAX } else { 2 }).cloned().collect::<Vec<_>>().join(", "));
    }
}
