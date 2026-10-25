//! Offline timing of the shader analysis (`analysis::analyze_ex`, the work
//! `shaders::prepare` does at a program's first use at an address) over a
//! run's dumped programs (`<run>\shaders\<stage>_<addr>.bin`): decode and
//! analysis time per program, in total and by stage, and the slowest
//! programs. (User SGPR counts are not dumped: 16 is assumed.)
//!
//!   cargo run --release -p gcn --example anabench -- <run>\shaders [N slowest]

use std::time::{Duration, Instant};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(dir) = args.first() else {
        eprintln!("usage: anabench <shaders dir> [N slowest]");
        std::process::exit(2);
    };
    let top: usize = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(10);
    // (`--digest <file>`: each program's plans -- without and with GPU-read
    // data loads -- written out in a canonical form, to compare two builds
    // of the analysis.)
    let digest = args.iter().position(|a| a == "--digest").and_then(|i| args.get(i + 1)).cloned();
    let mut dig = String::new();
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{dir}: {e}"))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .collect();
    files.sort();
    let (mut td, mut ta, mut insts) = (Duration::ZERO, Duration::ZERO, 0usize);
    let mut by_stage: std::collections::BTreeMap<String, (usize, Duration)> = Default::default();
    let mut each: Vec<(Duration, usize, String)> = Vec::new();
    for path in &files {
        let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let stage = name.split('_').next().unwrap_or("?").to_string();
        let bytes = std::fs::read(path).unwrap_or_default();
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let t0 = Instant::now();
        let Ok(code) = gcn::decode_program(&words) else { continue };
        let t1 = Instant::now();
        let plan = gcn::analysis::analyze_ex(&code, 16, 0x1000_0000, false);
        let t2 = Instant::now();
        std::hint::black_box(&plan);
        if digest.is_some() {
            for p in [&plan, &gcn::analysis::analyze_ex(&code, 16, 0x1000_0000, true)] {
                let sorted = |m: Vec<String>| {
                    let mut m = m;
                    m.sort();
                    m
                };
                dig.push_str(&format!(
                    "{name}: {:?} | {:?} | {:?} | {:?} | {:?} | {:?} | {:?} | {:?}\n",
                    p.resources,
                    sorted(p.inst_res.iter().map(|e| format!("{e:?}")).collect()),
                    p.loads,
                    sorted(p.inst_load.iter().map(|e| format!("{e:?}")).collect()),
                    p.values,
                    sorted(p.inst_dyn.iter().map(|e| format!("{e:?}")).collect()),
                    sorted(p.inst_pc.iter().map(|e| format!("{e:?}")).collect()),
                    p.errors
                ));
            }
        }
        td += t1 - t0;
        ta += t2 - t1;
        insts += code.len();
        let s = by_stage.entry(stage).or_default();
        s.0 += 1;
        s.1 += t2 - t1;
        each.push((t2 - t1, code.len(), name));
    }
    if let Some(f) = &digest {
        std::fs::write(f, &dig).unwrap_or_else(|e| panic!("{f}: {e}"));
    }
    let n = each.len().max(1);
    println!("{} programs, {} instructions: decode {:.1} ms ({:.0} us a program), analysis {:.1} ms ({:.0} us a program, {:.2} us per 100 instructions)", each.len(), insts, td.as_secs_f64() * 1e3, td.as_micros() as f64 / n as f64, ta.as_secs_f64() * 1e3, ta.as_micros() as f64 / n as f64, ta.as_micros() as f64 * 100.0 / insts.max(1) as f64);
    for (st, (c, t)) in &by_stage {
        println!("  {st}: {c} programs, analysis {:.1} ms ({:.0} us each)", t.as_secs_f64() * 1e3, t.as_micros() as f64 / (*c).max(1) as f64);
    }
    each.sort_by(|a, b| b.0.cmp(&a.0));
    println!("slowest:");
    for (t, len, name) in each.iter().take(top) {
        println!("  {:8.2} ms  {len:6} instructions  {name}", t.as_secs_f64() * 1e3);
    }
}
