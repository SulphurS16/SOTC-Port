//! The rules by which programs nobody has met are prepared (`gnm::rules`) held against what test runs met, as if nothing were known: rules <pack> <folder of native-*.txt> [names]
//! What of all that was drawn and dispatched the rules alone would not have made ready is what a player could wait for at a place no test run came to. `names`: each miss, not only its kind.
use gnm::rules;
use shaders::{Class, Options, Shader, Shape, Variant};
use std::collections::{BTreeMap, HashMap, HashSet};
#[path = "../../shaders/examples/pack.rs"]
mod pack;
type Kind = (u32, Shape, Class);
const SHAPES: [Shape; 7] = [Shape::D1, Shape::D2, Shape::D3, Shape::Cube, Shape::D1Array, Shape::D2Array, Shape::CubeArray];
const CLASSES: [Class; 3] = [Class::Float, Class::Int, Class::Uint];
/// (As `gnm::programs` names a program.)
fn fnv(h: u64, w: &[u32]) -> u64 {
    w.iter().fold(h, |h, w| (h ^ *w as u64).wrapping_mul(0x100_0000_01b3).rotate_left(23))
}
struct One {
    name: String,
    family: rules::Family,
    shader: Shader,
    pointer: Option<u8>,
}
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let names = a.iter().any(|x| x == "names");
    let mut l: Vec<(u64, String, shaders::Program)> = vec![];
    let mut seen = HashSet::new();
    pack::each(&a[0], |name, d| {
        if !name.ends_with("_shipping.csdr") { return; }
        for p in shaders::Program::all(d).into_iter().flatten() {
            let mut h = fnv(0xcbf2_9ce4_8422_2325, &p.code);
            h = fnv(h, &p.registers[2..]);
            for p in p.pixel_inputs.iter().chain(&p.exports) {
                h = fnv(h, &[p.semantic as u32 | (p.index as u32) << 8 | (p.flat as u32) << 16 | (p.custom as u32) << 17 | (p.linear as u32) << 18 | (p.default as u32) << 20]);
            }
            if seen.insert(h) { l.push((h, name.to_string(), p)); }
        }
    });
    let next = std::sync::atomic::AtomicUsize::new(0);
    let all: std::sync::Mutex<HashMap<u64, One>> = Default::default();
    std::thread::scope(|s| for _ in 0..std::thread::available_parallelism().map_or(8, |n| n.get()) {
        s.spawn(|| while let Some((h, name, p)) = l.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            let Ok(x) = p.translate(&Options::default(), &Variant::default()) else { continue };
            let pointer = p.usage.iter().find(|u| u.kind == shaders::program::usage::TABLE_OF_RESOURCES && u.register < 15).map(|u| u.register as u8);
            all.lock().unwrap().insert(*h, One { name: name.clone(), family: rules::family(name), shader: Shader { spirv: vec![], ..x }, pointer });
        });
    });
    let all = all.into_inner().unwrap();
    println!("{} programs", all.len());
    if a.iter().any(|x| x == "flips") {
        let mut l: Vec<_> = all.values().filter(|o| o.shader.stage == shaders::Stage::Pixel && o.shader.whole_targets != 0).map(|o| format!("{:08b} of {:08b} {}", o.shader.whole_targets, o.shader.targets, o.name)).collect();
        l.sort();
        println!("{} pixel programs hand whole numbers on", l.len());
        l.iter().for_each(|x| println!("   {x}"));
    }
    let text = |f: &str| std::fs::read_to_string(format!("{}/{f}", a[1])).unwrap_or_default();
    let what = |o: &One| if o.family.what.is_empty() { let f = o.name.rsplit('/').next().unwrap_or(""); if o.name.contains("enginesupport/shaders/") { o.name.rsplit('/').nth(1).unwrap_or("").to_string() } else { format!("({})", f.split(['_', '.']).next().unwrap_or("")) } } else { o.family.what.to_string() };
    let mut told: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
    let mut miss = |k: String, n: &str| { let e = told.entry(k).or_default(); e.0 += 1; e.1.push(n.chars().take(130).collect()); };

    // Images.
    let (mut met, mut missed) = (0, 0);
    for line in text("native-images.txt").lines() {
        let mut w = line.split_whitespace();
        let Some(o) = w.next().and_then(|h| u64::from_str_radix(h, 16).ok()).and_then(|h| all.get(&h)) else { continue };
        let k: Vec<Kind> = w.filter_map(|x| { let n: Vec<usize> = x.split(',').filter_map(|n| n.parse().ok()).collect(); Some((n[0] as u32, *SHAPES.get(n[1])?, *CLASSES.get(n[2])?)) }).collect();
        // (Older notes tell of images the translator guesses rightly since.)
        let k: Vec<Kind> = k.into_iter().filter(|x| !o.shader.sources.iter().any(|s| s.image.resource == x.0 && (s.image.shape, s.image.class) == (x.1, x.2))).collect();
        if k.is_empty() { continue }
        met += 1;
        let r = rules::images(o.family, o.shader.stage, &o.shader.sources);
        if r.contains(&k) { continue }
        missed += 1;
        let place = |r: u32| o.shader.sources.iter().find(|s| s.image.resource == r).map(|s| (s.place(), s.image.shape, s.image.class));
        let all = r.concat();
        for x in &k { if !all.contains(x) { miss(format!("image {} {:?} at {:?}: {:?} {:?}", what(o), o.shader.stage, place(x.0).and_then(|p| p.0), place(x.0).map(|p| (p.1, p.2)), (x.1, x.2)), &o.name); } }
        if k.iter().all(|x| all.contains(x)) { miss(format!("image {} {:?}: another mixture, {k:?} of {r:?}", what(o), o.shader.stage), &o.name); }
    }
    println!("images: {met} programs met with others than guessed, {missed} of them not as the rules say");

    // Formats.
    let (mut met, mut missed) = (0, 0);
    for line in text("native-formats.txt").lines() {
        let mut w = line.split_whitespace();
        let Some(o) = w.next().and_then(|h| u64::from_str_radix(h, 16).ok()).and_then(|h| all.get(&h)) else { continue };
        let k: Vec<u32> = w.filter_map(|x| u32::from_str_radix(x, 16).ok()).collect();
        met += 1;
        let r = o.shader.formats.places().map(rules::formats).unwrap_or_default();
        if r.contains(&k) { continue }
        missed += 1;
        miss(format!("formats {} {}", what(o), if o.shader.formats.places().is_none() { "without places" } else if r.is_empty() { "a place nobody knows" } else { "others" }), &format!("{} {:x?} {k:x?} {r:x?}", o.name.rsplit('/').next().unwrap_or(""), o.shader.formats.places()));
    }
    println!("formats: {met} sets met, {missed} not as the rules say");

    // The forms of drawing programs.
    let (mut met, mut missed, mut had) = (0, 0, HashSet::new());
    // (Which forms each program was met in: 1 without a pointer, 2 with one, 4 a decal's inside its box.)
    let mut forms: HashMap<u64, u8> = HashMap::new();
    for line in text("native-pipelines.txt").lines() {
        let n: Vec<u64> = line.split_whitespace().filter_map(|x| u64::from_str_radix(x, 16).ok()).collect();
        if n.len() < 24 { continue }
        let (Some(v), p) = (all.get(&n[0]), all.get(&n[1])) else { continue };
        let (colors, lines, r0, r1) = (&n[11..19], n[21], n[22] as u8, n[23] as u8);
        if lines & 1 != 0 || lines & 2 != 0 { continue }
        met += 1;
        for (h, r) in [(n[0], r0), (n[1], r1)] { *forms.entry(h).or_default() |= if r == 0xFF || r == 0xFE || r == 0xFD { 1 } else if r & 0x20 != 0 { 4 } else { 2 }; }
        let mut wrong = vec![];
        // (A stand-in draws where nothing but the depth counts.)
        let bare = colors.iter().all(|c| *c == 0);
        let as_ruled = |o: &One, r: u8| rules::forms(o.family, o.shader.stage, o.pointer).contains(&r);
        if !as_ruled(v, r0) && !(bare && v.family.depth) { wrong.push(format!("vertex {} {} a pointer of its own", what(v), if r0 == 0xFF { "without" } else { "with" })); }
        if let Some(p) = p {
            if (r1 == 0xFE || r1 == 0xFD) && !as_ruled(p, r1) { wrong.push(format!("pixel {} at the end, for a large picture", what(p))) } else if !as_ruled(p, r1) { wrong.push(format!("pixel {} {} a pointer of its own", what(p), if r1 == 0xFF { "without" } else { "with" })); }
            let missing = p.shader.inputs & !v.shader.outputs;
            if missing != 0 { wrong.push(format!("pixel {} without inputs {missing:x}", what(p))); }
            let flip = (0..8).filter(|i| p.shader.targets >> i & 1 != 0 && colors[*i] != 0 && gnm::programs::whole(gpu::Format(colors[*i] as u32 as _)) != (p.shader.whole_targets >> i & 1 != 0)).fold(0u8, |m, i| m | 1 << i) ^ rules::flips(p.family, p.shader.targets, p.shader.whole_targets);
            if a.iter().any(|x| x == "flips") && p.shader.whole_targets != 0 { println!("whole {:08b} of {:08b}, targets {:?}, blend {:x?}: {}", p.shader.whole_targets, p.shader.targets, colors, &n[2..8], p.name); }
            if flip != 0 { wrong.push(format!("pixel {} with targets of another kind", what(p))); }
        }
        if wrong.is_empty() { continue }
        missed += 1;
        for w in wrong { if had.insert((w.clone(), n[0], n[1])) { miss(w, &format!("{} | {}", v.name, p.map_or("", |p| &p.name))); } }
    }
    println!("pipelines: {met} met, {missed} with a program in another form than the rules say");

    let mut kinds: BTreeMap<(String, String), [usize; 7]> = BTreeMap::new();
    for (h, o) in &all {
        if o.shader.stage == shaders::Stage::Compute { continue }
        let e = kinds.entry((what(o), format!("{:?}", o.shader.stage))).or_default();
        let f = forms.get(h).copied().unwrap_or(0);
        e[0] += 1;
        e[1] += o.family.world as usize;
        e[2] += o.pointer.is_some() as usize;
        e[3] += (f == 0) as usize;
        e[4] += (f == 1) as usize;
        e[5] += (f == 2 || f == 4 || f == 6) as usize;
        e[6] += (f & 1 != 0 && f & 6 != 0) as usize;
    }
    println!("  all  world  with a table  never met  met without a pointer  with one  both");
    let mut kinds: Vec<_> = kinds.into_iter().collect();
    kinds.sort_by_key(|k| std::cmp::Reverse(k.1[0]));
    for ((w, s), e) in kinds.iter().take(46) { println!("{:5} {:5} {:5}   {:5}   {:5} {:5} {:5}  {w} {s}", e[0], e[1], e[2], e[3], e[4], e[5], e[6]); }
    let mut l: Vec<_> = told.into_iter().collect();
    l.sort_by_key(|x| std::cmp::Reverse(x.1.0));
    for (k, (n, e)) in l { println!("{n:5} {k}"); for x in e.iter().take(if names { 1000 } else { 1 }) { println!("          {x}"); } }
}
