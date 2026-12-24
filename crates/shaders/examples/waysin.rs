//! How the programs of a pack read textures: by the slopes of their coordinates, by slopes they say, at a level they say, at the largest. By kind of program (the file's name
//! without its numbers), then the programs that read the most at the largest or by slopes.
//!   waysin PACK [TEXT IN THE NAME]
#[path = "pack.rs"]
mod pack;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut kinds = std::collections::BTreeMap::<String, [usize; 5]>::new();
    let mut l = Vec::new();
    for (name, _, p) in pack::programs(&a[0], a.get(1).map(String::as_str)) {
        let Ok(s) = p.translate(&Default::default(), &Default::default()) else { continue };
        let (mut i, mut c, mut zero) = (5, [0usize; 4], Vec::new());
        while i < s.spirv.len() {
            let n = (s.spirv[i] >> 16).max(1) as usize;
            match s.spirv[i] & 0xFFFF {
                // (A constant 0.0, whatever its type: levels are numbers with a point.)
                43 if n == 4 && s.spirv[i + 3] == 0 => zero.push(s.spirv[i + 2]),
                87 => c[0] += 1,
                88 => match s.spirv[i + 5] & 6 {
                    4 => c[1] += 1,
                    _ if zero.contains(&s.spirv[i + 6]) => c[3] += 1,
                    _ => c[2] += 1,
                },
                _ => {}
            }
            i += n;
        }
        let file = name.split(['/', '\\']).next_back().unwrap_or("").split('.').next().unwrap_or("").trim_end_matches("_shipping");
        let file = file.trim_end_matches(|x: char| x.is_ascii_digit()).trim_end_matches('_');
        let e = kinds.entry(format!("{:?} {file}", p.stage)).or_default();
        e[0] += 1;
        e[1..].iter_mut().zip(c).for_each(|(a, b)| *a += b);
        if c[1] + c[3] > 0 {
            l.push((c[1] + c[3], format!("{c:?} {name}")));
        }
    }
    let mut k: Vec<_> = kinds.into_iter().filter(|x| x.1[1..].iter().sum::<usize>() > 0).collect();
    k.sort_by_key(|x| std::cmp::Reverse(x.1[4] + x.1[2]));
    println!("programs, reads by the coordinates' slopes, by slopes, at a level, at the largest");
    k.iter().take(45).for_each(|(n, v)| println!("  {v:?} {n}"));
    l.sort_by_key(|x| std::cmp::Reverse(x.0));
    l.iter().take(30).for_each(|x| println!("  {}", x.1));
}
