//! Has this card's driver compile every different program, as a first start would: compile <pack> [--only TEXT] [--some N]
//! [--threads N] [--validate] [--small]    (--small: as cards with little memory get them, `Options::heat`; GPU_COLD=1: no cache knows the programs; GPU_DEVICE=..., GPU_WITHOUT=...: see `gpu`)
use gpu::{Format, PipelineDesc};
use shaders::{Options, Stage, Variant};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
#[path = "pack.rs"]
mod pack;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let opt = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let all = pack::programs(&a[0], opt("--only").as_deref());
    let step = opt("--some").and_then(|n| n.parse::<usize>().ok()).map_or(1, |n| (all.len() / n).max(1));
    let l: Vec<_> = all.iter().step_by(step).collect();
    // (Where a pixel program can't read a triangle's corners: the stage that hands them on, behind the vertex program of the same file.)
    let beside = |name: &str| name.strip_suffix("[1]").and_then(|n| all.iter().find(|x| x.2.stage == Stage::Vertex && x.0.strip_suffix("[0]") == Some(n)));
    let threads = opt("--threads").and_then(|n| n.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| n.get()));
    let g = gpu::Gpu::new(&[], a.iter().any(|x| x == "--validate"), None).expect("a card");
    println!("{:?}", g.caps);
    let small = a.iter().any(|x| x == "--small");
    let o = Options { quads: g.caps.quads, keep_nan: g.caps.keeps_nan, barycentric: g.caps.barycentric, corner_stage: g.caps.corner_stage, subgroup_size: if g.caps.lanes.0 <= 32 && g.caps.lanes.1 >= 32 { 32 } else { g.caps.usual_lanes }, max_reconverge: g.caps.reconverge, denorm_flush32: g.caps.flush_denormals, group_memory: g.caps.group_memory, guard: true, formats_called_from: shaders::FORMATS_CALLED_FROM, wave_votes: false, wishes: true, heat: small };
    let (next, bad, between) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let times: Mutex<Vec<(f64, f64, usize, Stage, String)>> = Mutex::default();
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let Some((name, _, p)) = l.get(next.fetch_add(1, Ordering::Relaxed)) else { return };
                let t = std::time::Instant::now();
                let Ok(x) = p.translate(&o, &Variant::default()) else { continue };
                let tr = t.elapsed().as_secs_f64() * 1e3;
                let t = std::time::Instant::now();
                let m = match g.module(&x.spirv) { Ok(m) => m, Err(e) => { println!("{name}: {e}"); bad.fetch_add(1, Ordering::Relaxed); continue; } };
                let mut d = PipelineDesc { depth: Format::D32F, samples: 1, ..Default::default() };
                for k in 0..8 {
                    if x.targets >> k & 1 != 0 { d.colors[k] = if x.whole_targets >> k & 1 != 0 { Format::R32UI } else { Format::RGBA16F }; d.blend[k].mask = 15; }
                }
                let r = match x.stage {
                    Stage::Compute => g.compute(&m, if x.wave64 { 64 } else { o.subgroup_size }).map(|_| ()),
                    Stage::Vertex => { d.vertex = Some(&m); g.part_front(&d).map(|_| ()) }
                    Stage::Pixel => {
                        d.pixel = Some(&m);
                        let r = g.part_pixel(&d).map(|_| ());
                        match (&x.corners, beside(name)) {
                            (Some(c), Some((_, _, v))) if r.is_ok() => v.translate(&o, &Variant::default()).and_then(|v| {
                                let (m, b) = (g.module(&v.spirv)?, gpu::Between::new(c.stage(v.outputs, false)));
                                between.fetch_add(1, Ordering::Relaxed);
                                g.part_front(&PipelineDesc { vertex: Some(&m), corners: Some(&b), samples: 1, ..Default::default() }).map(|_| ())
                            }),
                            _ => r,
                        }
                    }
                };
                if let Err(e) = r { println!("{name}: {e}"); bad.fetch_add(1, Ordering::Relaxed); }
                times.lock().unwrap().push((t.elapsed().as_secs_f64() * 1e3, tr, x.spirv.len(), x.stage, name.clone()));
            });
        }
    });
    let t = t0.elapsed().as_secs_f64();
    let mut v = times.into_inner().unwrap();
    println!("{} programs compiled in {t:.1} s on {threads} threads, {} refused; {} stages that hand corners on", v.len(), bad.load(Ordering::Relaxed), between.load(Ordering::Relaxed));
    for s in [Stage::Vertex, Stage::Pixel, Stage::Compute] {
        let w: Vec<f64> = v.iter().filter(|x| x.3 == s).map(|x| x.0).collect();
        if w.is_empty() { continue; }
        let words: usize = v.iter().filter(|x| x.3 == s).map(|x| x.2).sum();
        println!("  {s:?}: {} programs, {:.1} ms each, {:.0} s of one processor, {} words each", w.len(), w.iter().sum::<f64>() / w.len() as f64, w.iter().sum::<f64>() / 1e3, words / w.len());
    }
    println!("  translating: {:.2} ms each", v.iter().map(|x| x.1).sum::<f64>() / v.len().max(1) as f64);
    v.sort_by(|a, b| b.0.total_cmp(&a.0));
    for x in v.iter().take(8) { println!("  {:8.0} ms {:7} words {}", x.0, x.2, x.4); }
}
