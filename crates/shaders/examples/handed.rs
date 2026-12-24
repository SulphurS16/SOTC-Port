//! Which compute programs of a pack hand something from lane to lane through a buffer:  handed <pack>
use shaders::Stage;
#[path = "pack.rs"]
mod pack;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mut n, mut behind, mut all) = (0, 0, 0);
    for (name, code, p) in pack::programs(&a[0], None).into_iter().filter(|x| x.2.stage == Stage::Compute) {
        all += 1;
        let (at, b) = shaders::handed(&p.code, p.user_registers()).unwrap_or_default();
        n += (at > 0) as usize;
        behind += (b > 0) as usize;
        if at > 0 || b > 0 {
            println!("{code:016x}: {at} instructions in loops, {b} buffers read behind a write; {}", &name[..name.len().min(140)]);
        }
    }
    println!("{all} programs: {n} hand things over in loops; {behind} read behind a write");
}
