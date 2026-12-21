//! The translator's version for kept translations: a hash of its own source and the analysis' (`keep::VERSION`).
use std::path::Path;

fn walk(d: &Path, files: &mut Vec<std::path::PathBuf>) {
    let Ok(r) = std::fs::read_dir(d) else { return };
    for e in r.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, files);
        } else if p.extension().is_some_and(|x| x == "rs") {
            files.push(p);
        }
    }
}

fn main() {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for d in [here.join("src"), here.join("../gcn/src")] {
        println!("cargo:rerun-if-changed={}", d.display());
        walk(&d, &mut files);
    }
    files.sort();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for f in files {
        let name = f.strip_prefix(here.parent().unwrap()).unwrap_or(&f).to_string_lossy().replace('\\', "/");
        for b in name.bytes().chain(std::fs::read(&f).unwrap_or_default()) {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    let out = Path::new(&std::env::var("OUT_DIR").unwrap()).join("version.rs");
    std::fs::write(out, format!("0x{h:016x}")).unwrap();
}
