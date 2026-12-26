//! Whether the driver's pipeline cache keeps pipeline parts: `partcache <pack> <cache file> [count]` translates the first `count`
//! vertex and pixel programs of a pack (tools/unpack: `pack`), makes their parts with the cache read from the file (if any), says how
//! long that took, and writes the cache back. Run twice: the second run should be fast if the cache holds parts. `GPU_COLD=1` marks
//! the programs so that no cache can know them.
use gpu::{Gpu, PipelineDesc};
use shaders::{Options, Program, Stage, Variant};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (pack, file) = (&a[0], &a[1]);
    let count: usize = a.get(2).and_then(|x| x.parse().ok()).unwrap_or(400);
    let cache = std::fs::read(file).unwrap_or_default();
    let g: &'static Gpu = Gpu::new(&cache, false, None).expect("a device");
    println!("{} ({}), cache read: {} MiB", g.caps.name, g.caps.driver, cache.len() >> 20);
    let c = &g.caps;
    let options = Options {
        barycentric: c.barycentric,
        corner_stage: c.corner_stage,
        subgroup_size: if (c.lanes.0..=c.lanes.1).contains(&32) { 32 } else { c.usual_lanes },
        max_reconverge: c.reconverge,
        quads: c.quads,
        denorm_flush32: c.flush_denormals,
        keep_nan: c.keeps_nan,
        group_memory: c.group_memory,
        guard: true,
        formats_called_from: shaders::formats_called_from(),
        wave_votes: false,
        wishes: false,
        heat: false,
    };
    let b = std::fs::read(pack).expect("the pack");
    let u32at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let mut spirv = Vec::new();
    let mut o = 0;
    let t = Instant::now();
    while o < b.len() && spirv.len() < count {
        let nl = u32at(o);
        let name = String::from_utf8_lossy(&b[o + 4..o + 4 + nl]).to_string();
        let dl = u32at(o + 4 + nl);
        let d = &b[o + 8 + nl..o + 8 + nl + dl];
        o += 8 + nl + dl;
        if !name.ends_with("_shipping.csdr") {
            continue;
        }
        for p in Program::all(d).into_iter().flatten() {
            if !matches!(p.stage, Stage::Vertex | Stage::Pixel) || spirv.len() >= count {
                continue;
            }
            if let Ok(s) = p.translate(&options, &Variant::default()) {
                spirv.push((p.stage == Stage::Pixel, s.spirv));
            }
        }
    }
    println!("{} programs translated in {:.1} s", spirv.len(), t.elapsed().as_secs_f32());
    let t = Instant::now();
    let modules: Vec<_> = spirv.iter().filter_map(|(px, s)| g.module(s).ok().map(|m| (*px, m))).collect();
    let tm = t.elapsed().as_secs_f32();
    let t = Instant::now();
    let mut made = 0;
    for (px, m) in &modules {
        let mut d = PipelineDesc { samples: 1, clamp_depth: true, ..Default::default() };
        let r = if *px {
            d.pixel = Some(m);
            g.part_pixel(&d)
        } else {
            d.vertex = Some(m);
            g.part_front(&d)
        };
        made += r.is_ok() as usize;
    }
    let tp = t.elapsed().as_secs_f32();
    println!("modules {tm:.2} s; {made} parts {tp:.2} s ({:.2} ms each)", tp * 1000.0 / made.max(1) as f32);
    let data = g.cache_data();
    std::fs::write(file, &data).expect("the cache written");
    println!("cache written: {} MiB", data.len() >> 20);
}
