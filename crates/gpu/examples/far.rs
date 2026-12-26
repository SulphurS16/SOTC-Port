//! Whether memory asked for in the PC's (`Gpu::far_buffer`) is counted as the card's: 1 GiB of it, in pieces of 16 MiB, used once each.
//!   cargo run --release -p gpu --example far
use gpu::Gpu;

fn main() {
    gpu::set_log(|level, text| {
        if level > 0 {
            println!("{text}");
        }
    });
    let g = Gpu::new(&[], false, None).expect("a device");
    println!("{} ({})", g.caps.name, g.caps.driver);
    let said = |what: &str| {
        std::thread::sleep(std::time::Duration::from_millis(400));
        println!("{what}: {} MiB of the card counted, {} beside our own", g.video_memory().map_or(0, |x| x[1] >> 20), g.beside().unwrap_or(0) >> 20);
    };
    said("at the start");
    let l: Vec<_> = (0..64).map(|_| g.far_buffer(16 << 20).unwrap()).collect();
    said("1 GiB of the PC's memory");
    let mut c = g.commands().unwrap();
    l.iter().for_each(|b| c.fill_buffer(b, 0, 16 << 20, 1));
    g.wait(g.submit(vec![c.finish()], &[], None).unwrap());
    said("filled by the card");
    let near: Vec<_> = (0..64).map(|_| g.buffer(16 << 20).unwrap()).collect();
    said("1 GiB of the card's besides");
    drop(near);
    drop(l);
}
