//! Which programs of draws without colours do the same: same <pack> <native-pipelines.txt> [colour]
//! Every program is worked through symbolically (`shaders::sameness`): what it exports as a number that doesn't depend on its registers or on the order of its
//! instructions. Two vertex programs whose positions have the same number draw the same depths. Counted: how many different ones the pipelines
//! without colour targets come to, for the static world's counted draws and for the others.
use std::collections::{BTreeMap, HashMap, HashSet};
#[path = "pack.rs"]
mod pack;

fn fnv(h: u64, w: &[u32]) -> u64 {
    w.iter().fold(h, |h, w| (h ^ *w as u64).wrapping_mul(0x100_0000_01b3).rotate_left(23))
}
/// The number the renderer keeps pipelines under (`gnm::programs::Programs::load`).
fn number(p: &shaders::Program) -> u64 {
    let mut h = fnv(0xcbf2_9ce4_8422_2325, &p.code);
    h = fnv(h, &p.registers[2..]);
    for p in p.pixel_inputs.iter().chain(&p.exports) {
        h = fnv(h, &[p.semantic as u32 | (p.index as u32) << 8 | (p.flat as u32) << 16 | (p.custom as u32) << 17 | (p.linear as u32) << 18 | (p.default as u32) << 20]);
    }
    h
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut by: HashMap<u64, shaders::Program> = HashMap::new();
    // (What kind of pass a material's program is for: the beginning of its file's name.)
    let mut names: HashMap<u64, String> = HashMap::new();
    pack::each(&a[0], |name, d| {
        if name.ends_with(".csdr") {
            for p in shaders::Program::all(d).into_iter().flatten() {
                names.entry(number(&p)).or_insert_with(|| name.rsplit('/').next().unwrap_or("").split('_').next().unwrap_or("").to_string());
                by.entry(number(&p)).or_insert(p);
            }
        }
    });
    let text = std::fs::read_to_string(&a[1]).unwrap();
    let mut seen: BTreeMap<(bool, bool), (HashSet<(u64, u64)>, HashSet<u64>, HashSet<(u64, u64, String)>, HashSet<(u64, String)>, usize)> = BTreeMap::new();
    let mut why: BTreeMap<String, usize> = BTreeMap::new();
    let mut kinds: BTreeMap<(String, bool), (usize, HashSet<String>)> = BTreeMap::new();
    let mut cache: HashMap<u64, Result<shaders::sameness::Does, String>> = HashMap::new();
    let mut missing = 0;
    for l in text.lines() {
        let w: Vec<&str> = l.split_whitespace().collect();
        let colour = w.len() == 24 && w[11..19].iter().any(|c| *c != "0");
        if w.len() != 24 || colour != a.get(2).is_some_and(|x| x == "colour") {
            continue;
        }
        let (v, p) = (u64::from_str_radix(w[0], 16).unwrap(), u64::from_str_radix(w[1], 16).unwrap());
        let mut does = |h: u64| {
            let Some(x) = by.get(&h) else { return None };
            Some(cache.entry(h).or_insert_with(|| shaders::sameness::of(x)).clone())
        };
        let Some(dv) = does(v) else {
            missing += 1;
            continue;
        };
        let idle = if p == 0 {
            true
        } else {
            match does(p) {
                Some(Ok(d)) => d.idle(),
                Some(Err(e)) => {
                    *why.entry(format!("pixel: {e}")).or_default() += 1;
                    false
                }
                None => {
                    missing += 1;
                    continue;
                }
            }
        };
        let counted = w[22] != "ff";
        let e = seen.entry((counted, idle)).or_default();
        e.4 += 1;
        e.0.insert((v, p));
        e.1.insert(v);
        let position = match &dv {
            Ok(d) => format!("{:016x}", d.position),
            Err(x) => {
                *why.entry(format!("vertex: {x}")).or_default() += 1;
                format!("{v:016x} alone")
            }
        };
        // (With a pixel program that does something: the pair counts, with what the vertex program hands over.)
        let whole = match (&dv, p) {
            (Ok(d), p) if p != 0 => match cache.get(&p) {
                Some(Ok(x)) => format!("{:016x} {:016x}", d.with(x), x.all),
                _ => format!("{p:016x} alone"),
            },
            _ => position.clone(),
        };
        let state = w[2..11].join(" ") + " " + &w[19..22].join(" ") + " " + &w[22..].join(" ");
        e.2.insert((0, 0, format!("{} {state}", if idle { &position } else { &whole })));
        let k = kinds.entry((names.get(&v).cloned().unwrap_or_default(), idle)).or_default();
        k.0 += 1;
        k.1.insert(if idle { position.clone() } else { whole.clone() });
        e.3.insert((0, if idle { position } else { whole }));
    }
    println!("{missing} pipelines whose programs aren't in the pack");
    for ((counted, idle), (pairs, vertex, pipes, functions, n)) in &seen {
        println!(
            "{}, pixel program {}: {n} pipelines, {} pairs of programs, {} vertex programs -> {} that do different things, {} pipelines",
            if *counted { "the static world" } else { "other draws" },
            if *idle { "idle" } else { "at work" },
            pairs.len(),
            vertex.len(),
            functions.len(),
            pipes.len()
        );
    }
    for ((name, idle), (n, l)) in kinds {
        println!("  {name}{}: {n} pipelines, {} that do different things", if idle { " (idle pixel program)" } else { "" }, l.len());
    }
    for (k, n) in why {
        println!("  {n} x {k}");
    }
}
