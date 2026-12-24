//! Of all pixel programs of a pack: how many discard pixels, and how many of each kind read textures with a level the card picks.
//!   kills <pack>
#[path = "pack.rs"]
mod pack;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mut n, mut by) = (0, std::collections::BTreeMap::<(bool, bool, bool), usize>::new());
    let mut seen = std::collections::HashSet::new();
    let mut passes = std::collections::BTreeMap::<String, [usize; 2]>::new();
    for (name, _, p) in pack::programs(&a[0], None) {
        if p.stage != shaders::program::Stage::Pixel || !seen.insert(shaders::program::hash(&p.code)) {
            continue;
        }
        let Ok(s) = p.translate(&Default::default(), &Default::default()) else { continue };
        let (mut i, mut kills, mut reads) = (5, false, 0);
        while i < s.spirv.len() {
            match s.spirv[i] & 0xFFFF {
                252 | 4416 | 5380 => kills = true,
                87 => reads += 1,
                _ => {}
            }
            i += (s.spirv[i] >> 16).max(1) as usize;
        }
        n += 1;
        let c = p.registers.get(10).copied().unwrap_or(0);
        let early = matches!(c >> 4 & 3, 1 | 3) && c & 1 == 0 && c & (1 << 6) == 0;
        if reads > 0 {
            // (The pass: the file's name without its number.)
            let pass = name.split(['/', '\\']).next_back().unwrap_or("").split('.').next().unwrap_or("").trim_end_matches("_shipping");
            let pass = pass.rsplit_once('_').map_or(pass, |x| x.0);
            passes.entry(pass.to_string()).or_default()[early as usize] += 1;
        }
        *by.entry((kills, reads > 0, early)).or_default() += 1;
    }
    println!("{n} pixel programs: {}", by.iter().map(|((k, r, e), n)| format!("{}, {}, {}: {n}", if *k { "discarding as translated" } else { "never discarding" }, if *r { "reading textures" } else { "reading none" }, if *e { "tests may come first" } else { "tests after it" })).collect::<Vec<_>>().join("\n  "));
    let mut l: Vec<_> = passes.into_iter().collect();
    l.sort_by_key(|x| std::cmp::Reverse(x.1[0] + x.1[1]));
    for (n, [late, early]) in l.iter().take(40) {
        println!("  {n}: tests first {early}, after {late}");
    }
}
