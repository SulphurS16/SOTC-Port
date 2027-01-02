//! Whether the system's count of what a program uses of the card (`VK_EXT_memory_budget`) comes down again when memory is given back, and when: pieces of several sizes taken, written once,
//! given back, and the count asked for a while after. (On 2026-12-25 it stood 1.1 GB above what the game's port held, for good, after it had loaded.)
//!
//!   cargo run --profile quick -p gpu --example freed

use gpu::{Access, Gpu};
use std::time::{Duration, Instant};

fn main() {
    let g = Gpu::new(&[], false, None).expect("a card");
    let count = || g.video_memory().map_or(0, |x| x[1] >> 20);
    let turn = |n: u32| {
        for _ in 0..n {
            let s = g.submit(vec![g.commands().unwrap().finish()], &[], None).unwrap();
            g.wait(s);
            g.collect();
            std::thread::sleep(Duration::from_millis(20));
        }
    };
    turn(30);
    println!("at first {} MiB", count());
    for (mib, sparing) in [(1u64, true), (4, true), (12, true), (40, false), (128, false), (4, true)] {
        gpu::SPARING.store(sparing as u8, std::sync::atomic::Ordering::Relaxed);
        let n = 768 / mib;
        let t = Instant::now();
        let l: Vec<_> = (0..n).map(|_| g.buffer(mib << 20).unwrap()).collect();
        let took = t.elapsed();
        let mut c = g.commands().unwrap();
        l.iter().for_each(|b| c.fill_buffer(b, 0, b.size, 1));
        c.buffers(Access::CopyTo, Access::All);
        let s = g.submit(vec![c.finish()], &[], None).unwrap();
        g.wait(s);
        std::thread::sleep(Duration::from_millis(300));
        let (with, own) = (count(), g.memory_used().1 >> 20);
        drop(l);
        let mut after = vec![];
        for (wait, turns) in [(0.3, 10), (1.0, 40), (12.0, 300)] {
            turn(turns);
            std::thread::sleep(Duration::from_secs_f64(wait));
            after.push(format!("{} (ours {})", count(), g.memory_used().1 >> 20));
        }
        println!("{n} pieces of {mib} MiB ({} us each): counted {with} (ours {own}), given back {}", took.as_micros() / n as u128, after.join(", "));
    }
}
