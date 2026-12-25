//! What recordings take of the card's memory beside our own things: while they are there, once they are done and begun again, once idle ones were let go. (After another port
//! port, its example of that name.)
//!   lists <program.spv> [<recordings>] [<steps each>]
use gpu::{Access, Gpu, Queue};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (n, each) = (a.get(1).and_then(|v| v.parse().ok()).unwrap_or(40usize), a.get(2).and_then(|v| v.parse().ok()).unwrap_or(4000usize));
    let g = Gpu::new(&[], false, None).unwrap();
    let b = g.buffer(1 << 20).unwrap();
    let words: Vec<u32> = std::fs::read(&a[0]).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let p = g.compute(&g.module(&words).unwrap(), 0).unwrap();
    let say = |what: &str| {
        std::thread::sleep(std::time::Duration::from_millis(120));
        let [ready, with] = g.recorders();
        println!("{what}: {} MiB beside ours, {ready} recordings waiting, {with} with the card", g.beside().unwrap_or(0) >> 20);
    };
    say("a program");
    let record = |n: usize| {
        (0..n)
            .map(|_| {
                let mut c = g.commands_for(Queue::Main, false, each).unwrap();
                for k in 0..each as u32 {
                    c.compute(&p, &[b.address as u32, (b.address >> 32) as u32, k, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], 0, 1, 1);
                    if k % 8 == 0 {
                        c.buffers(Access::Work, Access::Work);
                        c.barriers();
                    }
                }
                c.finish()
            })
            .collect::<Vec<_>>()
    };
    let l = record(n);
    say(&format!("{n} recordings of {each} steps"));
    for k in 0..3 {
        let l = if k == 0 { None } else { Some(record(n)) };
        if let Some(l) = l {
            let s = g.submit(l, &[], None).unwrap();
            g.wait(s);
        }
    }
    let s = g.submit(l, &[], None).unwrap();
    g.wait(s);
    say("sent and done, three times as many");
    for _ in 0..80 {
        let s = g.submit(vec![g.commands().unwrap().finish()], &[], None).unwrap();
        g.wait(s);
        g.collect();
        std::thread::sleep(std::time::Duration::from_millis(60));
    }
    say("five seconds later");
}
