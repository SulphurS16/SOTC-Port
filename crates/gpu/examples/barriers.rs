//! What a barrier between small dispatches costs the card, by what it names and by where the programs write
//! (docs/native/PLAN.md section 3): each case 400 times, in one submission, the middle of 9. (RTX 4090, 2026-12-22: 0.9 us
//! whatever it names, but 8 where it names arguments of draws and dispatches, 40 to 70 while others use the card.)
//!
//!   cargo run --release -p gpu --example barriers [card]      (`card`: only from the card's memory into it)
//!
//! From another port (crates/gpu/examples/barriers.rs there, 2026-12-22); measured again here on 2026-12-23,
//! with two games beside it on the card: 8.4 to 8.9 us with the arguments named, 0.92 with anything else.

use gpu::{Access, Gpu, Query};

#[path = "touch.rs"]
mod touch;
use touch::TOUCH;

fn main() {
    gpu::set_log(|level, text| {
        if level > 1 {
            println!("{text}");
        }
    });
    let g = Gpu::new(&[], std::env::var("VALIDATE").is_ok(), None).expect("a device");
    println!("{} ({})", g.caps.name, g.caps.driver);
    let p = g.compute(&g.module(&TOUCH).unwrap(), 0).unwrap();
    const N: u64 = 1 << 20;
    let (ours, ours2) = (g.buffer(N).unwrap(), g.buffer(N).unwrap());
    let theirs = g.readback_buffer(N).unwrap();
    // (Memory of the process as the game's: given to the card where it lies.)
    let layout = std::alloc::Layout::from_size_align(N as usize, 1 << 16).unwrap();
    // SAFETY: a size above 0, never freed; written by programs only.
    let game = unsafe { g.import(std::alloc::alloc_zeroed(layout), N) }.expect("the process's memory");
    use Access::*;
    // (What comes before, what comes after: each a list, asked for in one barrier.)
    let ways: [(&str, &[(Access, Access)]); 16] = [
        ("no barrier", &[]),
        ("shaders to shaders", &[(Storage, Storage)]),
        ("... and arguments", &[(Storage, Storage), (Storage, Arguments)]),
        ("... and indices", &[(Storage, Storage), (Storage, Indices)]),
        ("... and copies' reads", &[(Storage, Storage), (Storage, CopyFrom)]),
        ("... and copies' writes", &[(Storage, Storage), (Storage, CopyTo)]),
        ("... and targets", &[(Storage, Storage), (Storage, Color), (Storage, Depth)]),
        ("copies and shaders", &[(Storage, Storage), (CopyTo, Storage)]),
        ("targets and shaders", &[(Storage, Storage), (Color, Storage), (Depth, Storage)]),
        ("compute to compute", &[(Compute, Compute)]),
        ("all but arguments", &[(Work, Work)]),
        ("everything", &[(All, All)]),
        ("all before, shaders after", &[(All, Storage)]),
        ("all before, work after", &[(All, Work)]),
        ("copies before, arguments after", &[(CopyTo, Arguments)]),
        ("compute and arguments", &[(Compute, Compute), (Compute, Arguments)]),
    ];
    println!("microseconds a dispatch, for 1, 32 and 512 groups:");
    let card = std::env::args().nth(1).is_some_and(|a| a == "card");
    for (what, to, from) in [
        ("card to card", &ours, &ours2),
        ("card to a readback buffer", &theirs, &ours),
        ("card to the process's memory", &game, &ours),
        ("the process's memory to the card", &ours, &game),
    ] {
        if card && what != "card to card" {
            continue;
        }
        for (way, b) in ways {
            let mut l = Vec::new();
            for groups in [1u32, 32, 512] {
                let mut t: Vec<f64> = (0..9)
                    .map(|_| {
                        let mut c = g.commands().unwrap();
                        let (x, y) = (g.query(Query::Time).unwrap(), g.query(Query::Time).unwrap());
                        c.buffers(Access::All, Access::All);
                        c.barriers();
                        c.note_time(x);
                        c.pipeline(&p);
                        c.words(0, &[to.address as u32, (to.address >> 32) as u32, from.address as u32, (from.address >> 32) as u32, 4096]);
                        for _ in 0..400 {
                            c.dispatch(groups, 1, 1);
                            b.iter().for_each(|&(x, y)| c.buffers(x, y));
                            c.barriers();
                        }
                        c.note_time(y);
                        let n = g.submit(vec![c.finish()], &[], None).unwrap();
                        g.wait(n);
                        let (x, y) = (g.answer(Query::Time, x).unwrap(), g.answer(Query::Time, y).unwrap());
                        y.saturating_sub(x) as f64 * g.caps.timestamps_ns / 1e3 / 400.0
                    })
                    .collect();
                t.sort_by(f64::total_cmp);
                l.push(format!("{:6.2}", t[4]));
            }
            println!("  {what:34} {way:24} {}", l.join(" "));
        }
    }
}
