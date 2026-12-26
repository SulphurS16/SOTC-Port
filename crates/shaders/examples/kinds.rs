//! Where the guess at what a program's images are (`emit::shapes`) was wrong in play: kinds <pack> <native-images.txt> [names]. By what was guessed and what they were;
//! `names`: each program with the instructions that read such an image (`tools/run/proglist.py` reads these lines).
use shaders::{Class, Shape};
use std::collections::{BTreeMap, HashMap};
#[path = "pack.rs"]
mod pack;
const SHAPES: [Shape; 7] = [Shape::D1, Shape::D2, Shape::D3, Shape::Cube, Shape::D1Array, Shape::D2Array, Shape::CubeArray];
const CLASSES: [Class; 3] = [Class::Float, Class::Int, Class::Uint];
/// (As `gnm::programs` names a program.)
fn fnv(h: u64, w: &[u32]) -> u64 {
    w.iter().fold(h, |h, w| (h ^ *w as u64).wrapping_mul(0x100_0000_01b3).rotate_left(23))
}
/// The family of programs a name belongs to: its folder or, of materials, what it is for.
fn kind(name: &str) -> String {
    let file = name.rsplit('/').next().unwrap_or(name);
    if name.starts_with("materials/") { file.split('_').next().unwrap_or("").to_string() }
    else if name.starts_with("particles/") { format!("particles {}", if file.contains("update") { "update" } else if file.contains("spawn") { "spawn" } else if file.contains("emit_") { "emit" } else { "draw" }) }
    else { name.rsplit('/').nth(1).unwrap_or("").to_string() }
}
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut kept: HashMap<u64, Vec<(u32, Shape, Class)>> = HashMap::new();
    for l in std::fs::read_to_string(&a[1]).unwrap().lines() {
        let mut w = l.split_whitespace();
        let Some(h) = w.next().and_then(|h| u64::from_str_radix(h, 16).ok()) else { continue };
        let k = w.filter_map(|x| {
            let n: Vec<usize> = x.split(',').filter_map(|n| n.parse().ok()).collect();
            Some((n[0] as u32, *SHAPES.get(n[1])?, *CLASSES.get(n[2])?))
        }).collect();
        kept.insert(h, k);
    }
    let (mut n, mut met, mut by) = (0, 0, BTreeMap::<String, (u32, String)>::new());
    for (name, code, p) in pack::programs(&a[0], None) {
        let mut h = fnv(0xcbf2_9ce4_8422_2325, &p.code);
        h = fnv(h, &p.registers[2..]);
        for p in p.pixel_inputs.iter().chain(&p.exports) {
            h = fnv(h, &[p.semantic as u32 | (p.index as u32) << 8 | (p.flat as u32) << 16 | (p.custom as u32) << 17 | (p.linear as u32) << 18 | (p.default as u32) << 20]);
        }
        n += 1;
        let Ok(l) = gcn::decode_program(&p.code) else { continue };
        let plan = gcn::analysis::analyze_ex(&l, p.user_registers(), 0x6C00_0000_0000, true);
        if a.len() > 2 {
            // (Every image's place in the engine's tables, what was guessed there, what it was if that is known to be another.)
            let Ok(uses) = shaders::image_uses(&p.code, p.user_registers()) else { continue };
            let mut seen = std::collections::HashSet::new();
            for (_, u) in &uses {
                if !seen.insert(u.resource) { continue }
                let real = kept.get(&h).and_then(|k| k.iter().find(|k| k.0 == u.resource));
                println!("{:?}|{}|{:?}|{:?} {:?}{}|{}|{code:016x}|{h:016x}|{}|{}", p.stage, kind(&name), plan.resources[u.resource as usize].dwords.first(), u.shape, u.class, if u.storage { " written" } else { "" },
                    real.map_or(if kept.contains_key(&h) { "as guessed".to_string() } else { String::new() }, |r| format!("{:?} {:?}", r.1, r.2)), u.resource, &name[..name.len().min(120)]);
            }
        }
        let Some(k) = kept.get(&h).filter(|k| !k.is_empty()) else { continue };
        met += 1;
        let Ok(uses) = shaders::image_uses(&p.code, p.user_registers()) else { continue };
        for (r, shape, class) in k {
            let Some(u) = uses.iter().find(|u| u.1.resource == *r) else { continue };
            let what = format!("{:?}: {:?} {:?} -> {shape:?} {class:?}{}", p.stage, u.1.shape, u.1.class, if u.1.storage { " written" } else { "" });
            let e = by.entry(what).or_insert((0, String::new()));
            e.0 += 1;
            if e.0 <= 3 {
                e.1 += &format!("\n        {code:016x} image {r} {}", &name[..name.len().min(110)]);
            }
        }
    }
    println!("{} kept, {met} of {n} programs", kept.len());
    let mut l: Vec<_> = by.into_iter().collect();
    l.sort_by_key(|x| std::cmp::Reverse(x.1.0));
    for (w, (n, s)) in l { println!("{n:5} {w}{s}"); }
}
