//! A program's instructions by its file's name: byname <pack> <part of the name> [which of its programs]
#[path = "pack.rs"]
mod pack;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n: usize = a.get(2).and_then(|x| x.parse().ok()).unwrap_or(0);
    let mut done = false;
    pack::each(&a[0], |name, d| {
        if done || !name.contains(a[1].as_str()) {
            return;
        }
        if let Some(p) = shaders::Program::all(d).into_iter().flatten().nth(n) {
            println!("{name}: {:?}, {} words, hash {:016x}, usage {:?}", p.stage, p.code.len(), pack::hash(&p.code), p.usage.iter().map(|u| (u.kind, u.register)).collect::<Vec<_>>());
            for i in gcn::decode_program(&p.code).unwrap_or_default() {
                println!("  {:05x}: {}", i.pc, gcn::disasm(&i));
            }
            done = true;
        }
    });
}
