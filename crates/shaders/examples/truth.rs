//! Compares what the translator takes images for with what the old renderer met in play (its pipeline manifest):
//!   truth <pipeline-manifest.bin> [--list] [--show <head>]
use gcn::translate::spec_io::Reader;
use gcn::translate::{ImageDim, NumClass, ResSpec, Spec};
use shaders::{Class, Shape};
use std::collections::BTreeMap;
#[path = "pack.rs"]
mod pack;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let list = a.iter().any(|x| x == "--list");
    // (`--show <head>`: every image instruction of that program, the head as `look` prints it.)
    let show = a.iter().position(|x| x == "--show").and_then(|i| a.get(i + 1)).and_then(|h| u64::from_str_radix(h, 16).ok());
    let data = std::fs::read(&a[0]).unwrap();
    let mut r = Reader(&data);
    r.bytes(8).unwrap();
    r.u32().unwrap();
    let mut seen: BTreeMap<(u64, u32), (Shape, Class, Shape, Class, String, bool)> = BTreeMap::new();
    let mut formats: BTreeMap<String, usize> = BTreeMap::new();
    let mut stages = 0;
    while let (Some(kind), Some(len)) = (r.u8(), r.u32()) {
        let Some(p) = r.bytes(len as usize) else { break };
        if kind != 1 { continue; }
        let mut q = Reader(p);
        let (_, _, _, user) = (q.u64().unwrap(), q.u64().unwrap(), q.u64().unwrap(), q.u16().unwrap());
        let main = q.words(1 << 16).unwrap();
        let _fetch = q.words(1 << 16).unwrap();
        let Some(spec) = Spec::decode(&mut q) else { continue };
        let hash = pack::head(&main);
        stages += 1;
        let code = gcn::decode_program(&main).unwrap();
        let plan = gcn::analysis::analyze_ex(&code, user, 0, spec.gpu_data_loads);
        let Ok(uses) = shaders::image_uses(&main, user) else { continue };
        for (pc, u) in uses {
            let Some(&(res, _)) = plan.inst_res.get(&pc) else { continue };
            let Some(ResSpec::Image { dim, class }) = spec.resources.get(res) else { continue };
            let shape = match dim { ImageDim::D1 => Shape::D1, ImageDim::D2 => Shape::D2, ImageDim::D3 => Shape::D3, ImageDim::Cube => Shape::Cube, ImageDim::D1Array => Shape::D1Array, ImageDim::D2Array => Shape::D2Array, ImageDim::CubeArray => Shape::CubeArray };
            let class = match class { NumClass::Float => Class::Float, NumClass::Sint => Class::Int, NumClass::Uint => Class::Uint };
            let i = code.iter().find(|i| i.pc == pc).unwrap();
            seen.insert((hash, pc), (shape, class, u.shape, u.class, i.name(), u.storage));
        }
        for (k, i) in code.iter().enumerate() {
            let _ = k;
            if matches!(i.enc, gcn::Enc::Mubuf) && i.op <= 3 {
                if let Some(&(res, _)) = plan.inst_res.get(&i.pc) {
                    if let Some(ResSpec::Buffer { dfmt, nfmt, dst_sel }) = spec.resources.get(res) {
                        *formats.entry(format!("{} {dfmt}/{nfmt} order {dst_sel:#x}", i.name())).or_default() += 1;
                    }
                }
            }
        }
    }
    println!("{stages} translations, {} image instructions of different programs", seen.len());
    let mut t: BTreeMap<(String, String), (usize, String)> = BTreeMap::new();
    for ((h, pc), (s, c, ms, mc, n, st)) in &seen {
        let e = t.entry((format!("{s:?} {c:?}{}", if *st { " written" } else { "" }), format!("{ms:?} {mc:?}"))).or_insert((0, format!("{h:016x} {pc:#x} {n}")));
        e.0 += 1;
        if (list && (s, c) != (ms, mc)) || show == Some(*h) { println!("{h:016x} {pc:#x} {n}: is {s:?} {c:?}, taken for {ms:?} {mc:?}"); }
    }
    for ((is, taken), (n, e)) in &t { println!("{:7} is {is:24} taken for {taken:16} {} e.g. {e}", n, if is.trim_end_matches(" written") == taken { "  " } else { "X " }); }
    println!("formats read through buffer_load_format:");
    let mut f: Vec<_> = formats.into_iter().collect();
    f.sort_by_key(|x| std::cmp::Reverse(x.1));
    for (k, n) in f.iter().take(30) { println!("{n:7} {k}"); }
}
