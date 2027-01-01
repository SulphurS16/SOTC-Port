//! How the compute programs of a pack are run: groups <pack> [--only TEXT] [--without]
//! Each with its group's size, whether its lanes run as one wave through the group's memory, whether its control flow is the program's own, whether it asks the subgroup, and what the translator says.
use shaders::{Options, Stage, Variant};
#[path = "pack.rs"]
mod pack;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let only = a.iter().position(|x| x == "--only").and_then(|i| a.get(i + 1)).cloned();
    let o = Options { max_reconverge: !a.iter().any(|x| x == "--without"), ..Options::default() };
    let all = pack::programs(&a[0], only.as_deref());
    let l: Vec<_> = all.iter().filter(|x| x.2.stage == Stage::Compute).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| loop {
                let Some((name, h, p)) = l.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) else { return };
                let t = match p.translate(&o, &Variant::default()) {
                    Ok(x) => format!("wave {} wave64 {} structured {} subgroups {} {} words {:?}", x.wave, x.wave64, x.structured, x.subgroups, x.spirv.len(), x.warnings),
                    Err(e) => format!("refused: {e}"),
                };
                out.lock().unwrap().push(format!("{name} {h:016x} {:?} {t}", p.threads()));
            });
        }
    });
    let mut v = out.into_inner().unwrap();
    v.sort();
    for x in v { println!("{x}"); }
}
