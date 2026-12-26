//! How long the driver takes to make the pipelines of compute programs: `computetime <pack> <hash>...` translates each program
//! named (tools/unpack: `pack`) as the native renderer does and makes its pipeline, timed. Run with `GPU_COLD=1`: then no cache,
//! the driver's own included, knows the words, as on a first start. `computetime <pack> every N`: every Nth compute program of the
//! pack, and the sums.
use gpu::Gpu;
use shaders::{Options, Program, Stage, Variant};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let every = if a.get(1).is_some_and(|x| x == "every") { a.get(2).and_then(|n| n.parse::<usize>().ok()).unwrap_or(10).max(1) } else { 0 };
    let want: Vec<u64> = if every > 0 { vec![] } else { a[1..].iter().filter_map(|h| u64::from_str_radix(h, 16).ok()).collect() };
    let (mut seen, mut sums) = (0usize, (0usize, 0f32, 0f32));
    let g: &'static Gpu = Gpu::new(&[], false, None).expect("a device");
    let c = &g.caps;
    println!("{} ({})", c.name, c.driver);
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
    let b = std::fs::read(&a[0]).expect("the pack");
    let u32at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let mut o = 0;
    while o < b.len() {
        let nl = u32at(o);
        let name = String::from_utf8_lossy(&b[o + 4..o + 4 + nl]).to_string();
        let dl = u32at(o + 4 + nl);
        let d = &b[o + 8 + nl..o + 8 + nl + dl];
        o += 8 + nl + dl;
        if !name.ends_with("_shipping.csdr") {
            continue;
        }
        for p in Program::all(d).into_iter().flatten() {
            let (h, head) = (shaders::program::hash(&p.code), shaders::program::hash(&p.code[..p.code.len().min(64)]));
            if p.stage != Stage::Compute {
                continue;
            }
            if every > 0 {
                seen += 1;
                if seen % every != 0 {
                    continue;
                }
            } else if !(want.contains(&h) || want.contains(&head)) {
                continue;
            }
            let t = Instant::now();
            let s = match p.translate(&options, &Variant::default()) {
                Ok(s) => s,
                Err(e) => {
                    println!("{h:016x}: {e}");
                    continue;
                }
            };
            let tt = t.elapsed().as_secs_f32() * 1000.0;
            let t = Instant::now();
            let m = g.module(&s.spirv).expect("a module");
            let r = g.compute(&m, if s.wave64 { 64 } else { options.subgroup_size });
            sums = (sums.0 + 1, sums.1 + tt, sums.2 + t.elapsed().as_secs_f32() * 1000.0);
            if every > 0 {
                continue;
            }
            println!(
                "{h:016x} {} words of GCN, {} of SPIR-V: translated in {tt:.0} ms, pipeline {} in {:.0} ms",
                p.code.len(),
                s.spirv.len(),
                if r.is_ok() { "made" } else { "FAILED" },
                t.elapsed().as_secs_f32() * 1000.0
            );
        }
    }
    println!("{} programs: translated in {:.0} ms, pipelines made in {:.0} ms ({:.1} ms each)", sums.0, sums.1, sums.2, sums.2 / sums.0.max(1) as f32);
}
