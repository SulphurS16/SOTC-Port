//! What it costs one of the card's queues to wait for the other, and how much the two do at once (docs/native/PLAN.md: the second
//! queue). A chain of small dispatches in the queue beside, and work in the first: one after the other, then side by side with some
//! number of places where one waits for the other. Microseconds by the card's clock, the best of 25.
//!
//!   cargo run --release -p gpu --example queues

use gpu::{Access, Gpu, Query, Queue};

/// glslang 16.7.0 `-V --target-env vulkan1.3`: the program of `barriers.rs`.
#[path = "touch.rs"]
mod touch;

fn main() {
    gpu::set_log(|level, text| {
        if level > 1 {
            println!("{text}");
        }
    });
    gpu::QUEUES.store(true, std::sync::atomic::Ordering::Relaxed);
    let g = Gpu::new(&[], std::env::var("VALIDATE").is_ok(), None).expect("a device");
    println!("{} ({}); a queue beside: {}", g.caps.name, g.caps.driver, g.caps.beside);
    let p = g.compute(&g.module(&touch::TOUCH).unwrap(), 0).unwrap();
    const N: u64 = 1 << 20;
    let (a, b) = (g.buffer(N).unwrap(), g.buffer(N).unwrap());
    // `n` dispatches of `groups`, a barrier behind each.
    let chain = |queue: Queue, n: u32, groups: u32, to: &gpu::Buffer, times: Option<(u32, u32)>, first: bool, last: bool| {
        let mut c = g.commands_on(queue).unwrap();
        c.buffers(Access::Compute, Access::Compute);
        c.barriers();
        if let (Some(t), true) = (times, first) {
            c.note_time(t.0);
        }
        c.pipeline(&p);
        c.words(0, &[to.address as u32, (to.address >> 32) as u32, to.address as u32, (to.address >> 32) as u32, 4096]);
        for _ in 0..n {
            c.dispatch(groups, 1, 1);
            c.buffers(Access::Compute, Access::Compute);
            c.barriers();
        }
        if let (Some(t), true) = (times, last) {
            c.note_time(t.1);
        }
        c.finish()
    };
    let us = |t: (u32, u32)| {
        let (x, y) = (g.answer(Query::Time, t.0).unwrap(), g.answer(Query::Time, t.1).unwrap());
        y.saturating_sub(x) as f64 * g.caps.timestamps_ns / 1e3
    };
    let best = |f: &dyn Fn() -> f64| (0..25).map(|_| f()).fold(f64::MAX, f64::min);
    let time = || (g.query(Query::Time).unwrap(), g.query(Query::Time).unwrap());
    // Alone: 200 small steps in either, one submission.
    for q in [Queue::Main, Queue::Beside] {
        let t = best(&|| {
            let t = time();
            let n = g.submit_on(q, vec![chain(q, 200, 32, &a, Some(t), true, true)], 0, &[], None).unwrap();
            g.wait(n);
            us(t)
        });
        println!("200 steps in {q:?} alone: {t:.1}");
    }
    // The same in one queue, cut into submissions.
    for cuts in [2u32, 5, 10, 20] {
        let t = best(&|| {
            let t = time();
            let l: Vec<_> = (0..cuts).map(|k| chain(Queue::Main, 200 / cuts, 32, &a, Some(t), k == 0, k + 1 == cuts)).collect();
            let mut n = 0;
            for s in l {
                n = g.submit(vec![s], &[], None).unwrap();
            }
            g.wait(n);
            us(t)
        });
        println!("... in Main, in {cuts} submissions: {t:.1}");
    }
    // Going back and forth: every piece waits for the one before it, in the other queue.
    for cuts in [2u32, 5, 10, 20] {
        let t = best(&|| {
            let t = time();
            let q = |k: u32| if k % 2 == 0 { Queue::Main } else { Queue::Beside };
            let l: Vec<_> = (0..cuts).map(|k| chain(q(k), 200 / cuts, 32, &a, Some(t), k == 0, k + 1 == cuts)).collect();
            let mut n = 0;
            for (k, s) in l.into_iter().enumerate() {
                n = g.submit_on(q(k as u32), vec![s], n, &[], None).unwrap();
            }
            g.wait(n);
            us(t)
        });
        println!("... each piece after the one before it in the other queue, {cuts} pieces: {t:.1}");
    }
    // Side by side: 200 steps in each, Main waiting `cuts` times for as much of the other's as it has done itself.
    for cuts in [1u32, 2, 5, 10, 20] {
        let t = best(&|| {
            let (t, u) = (time(), time());
            let k = |q: Queue, to: &gpu::Buffer, t: (u32, u32)| (0..cuts).map(|k| chain(q, 200 / cuts, 32, to, Some(t), k == 0, k + 1 == cuts)).collect::<Vec<_>>();
            let (m, o) = (k(Queue::Main, &a, t), k(Queue::Beside, &b, u));
            let (mut n, mut last) = (0, 0);
            for (x, y) in m.into_iter().zip(o) {
                let beside = g.submit_on(Queue::Beside, vec![y], 0, &[], None).unwrap();
                n = g.submit_on(Queue::Main, vec![x], last, &[], None).unwrap();
                last = beside;
            }
            g.wait(n);
            us(t)
        });
        println!("200 steps in Main beside 200 in the other, {cuts} pieces, each after the other's last: {t:.1}");
    }
}
