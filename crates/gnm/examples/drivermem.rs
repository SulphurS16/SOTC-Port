//! What the driver keeps in the processor's memory for pipelines: `drivermem PACK COUNT [TEXT IN THE NAME]` makes the pipelines of the first COUNT files with a vertex and a pixel
//! program, joined from parts and whole, and says what the process's memory grew by at each step, and what the system counts on the card. (`GPU_COLD=1`: as no cache of ours knows them.
//! With `compute` for the text: compute programs instead, each as the game's port makes them.
//! What is dropped goes only once some fifty submissions are over: until 2026-12-25 this program made none and found that letting pipelines go gives nothing back.)
use gpu::{Format, Gpu, PipelineDesc};
use shaders::{Options, Program, Stage, Variant};
use std::sync::Arc;

#[repr(C)]
#[derive(Default)]
struct Counters {
    cb: u32,
    faults: u32,
    n: [usize; 9],
}
unsafe extern "system" {
    fn K32GetProcessMemoryInfo(p: isize, c: *mut Counters, n: u32) -> i32;
}
fn private() -> f64 {
    let mut c = Counters { cb: size_of::<Counters>() as u32, ..Default::default() };
    // SAFETY: this process, its own struct.
    unsafe { K32GetProcessMemoryInfo(-1, &mut c, c.cb) };
    c.n[8] as f64 / 1048576.0
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let count: usize = a[1].parse().unwrap();
    let only = a.get(2).cloned().unwrap_or("gbuffer".into());
    let g: &'static Gpu = Gpu::new(&[], false, None).expect("a device");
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
    let b = std::fs::read(&a[0]).expect("the pack");
    let u32at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let (mut pairs, mut singles, mut names) = (Vec::new(), Vec::new(), Vec::<String>::new());
    let mut o = 0;
    while o < b.len() && pairs.len() < count && singles.len() < count {
        let nl = u32at(o);
        let name = String::from_utf8_lossy(&b[o + 4..o + 4 + nl]).to_string();
        let dl = u32at(o + 4 + nl);
        let d = &b[o + 8 + nl..o + 8 + nl + dl];
        o += 8 + nl + dl;
        if !name.ends_with("_shipping.csdr") || only != "compute" && !name.contains(&only) {
            continue;
        }
        let l: Vec<_> = Program::all(d).into_iter().flatten().collect();
        if only == "compute" {
            for p in l.iter().filter(|p| p.stage == Stage::Compute) {
                if singles.len() < count && let Ok(s) = p.translate(&options, &Variant::default()) {
                    singles.push((s.spirv, if s.wave64 { 64 } else { options.subgroup_size }));
                }
            }
            continue;
        }
        let of = |s: Stage| l.iter().find(|p| p.stage == s).and_then(|p| p.translate(&options, &Variant::default()).ok()).map(|s| s.spirv);
        if let (Some(v), Some(p)) = (of(Stage::Vertex), of(Stage::Pixel)) {
            pairs.push((v, p));
            names.push(format!("{name} {}", l.iter().map(|p| format!("{:?} {:016x}", p.stage, shaders::program::hash(&p.code))).collect::<Vec<_>>().join(", ")));
        }
    }
    if only == "compute" {
        let settle = || {
            for _ in 0..80 {
                let n = g.submit(vec![g.commands().unwrap().finish()], &[], None).unwrap();
                g.wait(n);
                g.collect();
                std::thread::sleep(std::time::Duration::from_millis(3));
            }
            std::thread::sleep(std::time::Duration::from_millis(350));
        };
        settle();
        let card = || g.video_memory().map_or(0, |x| x[1] >> 20);
        println!("{} compute programs, {} MiB of SPIR-V; at first {:.0} MiB of the PC's, {} of the card's", singles.len(), singles.iter().map(|s: &(Vec<u32>, u32)| s.0.len() * 4).sum::<usize>() >> 20, private(), card());
        let mut l = Vec::new();
        let t = std::time::Instant::now();
        for (i, (w, lanes)) in singles.iter().enumerate() {
            l.push(g.module(w).and_then(|m| g.compute(&m, *lanes)).ok());
            if (i + 1) % (singles.len() / 4).max(1) == 0 {
                std::thread::sleep(std::time::Duration::from_millis(300));
                println!("{} made: {:.0} MiB of the PC's, {} of the card's ({:.1} s)", i + 1, private(), card(), t.elapsed().as_secs_f32());
            }
        }
        drop(l);
        settle();
        println!("all gone: {:.0} MiB of the PC's, {} of the card's", private(), card());
        return;
    }
    let n = pairs.len() as f64;
    let words: usize = pairs.iter().map(|(v, p)| v.len() + p.len()).sum();
    let mut last = private();
    let mut step = |what: &str| {
        let now = private();
        println!("{what}: {:+.0} MiB, {:.0} KiB a pipeline ({now:.0} in all); the card {:?} MiB", now - last, (now - last) * 1024.0 / n, g.video_memory().map(|x| x[1] >> 20));
        last = now;
    };
    let settle = || {
        for _ in 0..120 {
            let n = g.submit(vec![g.commands().unwrap().finish()], &[], None).unwrap();
            g.wait(n);
            g.collect();
            std::thread::sleep(std::time::Duration::from_millis(4));
        }
        std::thread::sleep(std::time::Duration::from_millis(400));
    };
    settle();
    println!("{} pairs, {} MiB of SPIR-V", pairs.len(), words * 4 >> 20);
    step("before");
    let modules: Vec<_> = pairs.iter().filter_map(|(v, p)| Some((g.module(v).ok()?, g.module(p).ok()?))).collect();
    step("modules");
    let colors = [Format(26), Format(10), Format(28), Format(28), Format(0), Format(0), Format(0), Format(0)];
    let of = |v, p| PipelineDesc { vertex: v, pixel: p, colors, depth: Format::NONE, samples: 1, clamp_depth: true, ..Default::default() };
    // (`EACH=N`: at which of them the card's count jumps, asked after every N; `FROM=I`: from pair I on alone.)
    let each: usize = std::env::var("EACH").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let from: usize = std::env::var("FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut was = 0;
    let mut look = |i: usize, what: &str| {
        if each != 0 && i % each == 0 {
            std::thread::sleep(std::time::Duration::from_millis(260));
            let now = g.video_memory().map_or(0, |x| x[1] >> 20);
            if now >= was + 4 {
                println!("  pair {i}, {what}: the card {was} -> {now} MiB ({})", names[i]);
            }
            was = now;
        }
    };
    look(0, "before");
    let parts: Vec<_> = modules
        .iter()
        .enumerate()
        .skip(from)
        .filter_map(|(i, (v, p))| {
            let a = Arc::new(g.part_front(&of(Some(v), None)).ok()?);
            look(i, "the vertex program's part");
            let b = Arc::new(g.part_pixel(&of(None, Some(p))).ok()?);
            look(i, "the pixel program's part");
            Some((a, b))
        })
        .collect();
    step("parts");
    let input = Arc::new(g.part_input(&of(None, None)).unwrap());
    let output = Arc::new(g.part_output(&of(None, None)).unwrap());
    let joined: Vec<_> = parts.iter().filter_map(|(v, p)| g.join([input.clone(), v.clone(), p.clone(), output.clone()], false).ok()).collect();
    step("joined");
    drop(joined);
    settle();
    step("the joined ones gone");
    drop(parts);
    settle();
    step("the parts gone");
    let whole: Vec<_> = modules.iter().filter_map(|(v, p)| g.graphics(&of(Some(v), Some(p))).ok()).collect();
    step("whole ones");
    drop(modules);
    settle();
    step("modules gone");
    drop(whole);
    settle();
    step("whole ones gone");
}
