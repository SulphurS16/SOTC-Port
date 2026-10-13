//! Offline survey of the structured control-flow planner (`translate::cfg`)
//! over a run's dumped shader programs: the runtime's shader dump writes each
//! program's code words as `<run>\shaders\<stage>_<addr>.bin`. Prints how many
//! are straight-line, structured or refused, the refusals grouped by reason,
//! and with `-v` each refused program.
//!
//!   cargo run --release -p gcn --example cfgsurvey -- <run>\shaders [-v]

use std::collections::BTreeMap;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(dir) = args.iter().find(|a| !a.starts_with('-')) else {
        eprintln!("usage: cfgsurvey <shaders dir> [-v]");
        std::process::exit(2);
    };
    let verbose = args.iter().any(|a| a == "-v");
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{dir}: {e}"))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .collect();
    files.sort();
    // Per stage: straight, structured, refused.
    let mut counts: BTreeMap<String, [usize; 3]> = BTreeMap::new();
    let mut refusals: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for path in &files {
        let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let stage = name.split('_').next().unwrap_or("?").to_string();
        let bytes = std::fs::read(path).unwrap_or_default();
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let r = match gcn::decode_program(&words) {
            Ok(code) => gcn::translate::plan_survey(&code),
            Err(e) => Err(format!("decode error: {}", e.0)),
        };
        let c = counts.entry(stage).or_default();
        match r {
            Ok(s) if s == "straight" => c[0] += 1,
            Ok(_) => c[1] += 1,
            Err(e) => {
                c[2] += 1;
                // Group by the reason without its block numbers.
                let mut reason = String::new();
                for ch in e.chars() {
                    if !ch.is_ascii_digit() {
                        reason.push(ch);
                    } else if !reason.ends_with('#') {
                        reason.push('#');
                    }
                }
                refusals.entry(reason).or_default().push(format!("{name}: {e}"));
            }
        }
    }
    println!("{} programs in {dir}", files.len());
    for (stage, [s, t, r]) in &counts {
        println!("  {stage}: {s} straight-line, {t} structured, {r} refused");
    }
    for (reason, list) in &refusals {
        println!("refused ({}): {reason}", list.len());
        if verbose {
            for l in list {
                println!("    {l}");
            }
        }
    }
}
