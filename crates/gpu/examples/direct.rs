//! How much video memory the processor writes directly this device hands out (`upload_buffer`'s first choice): pieces of a few
//! sizes asked for one after another, kept, until the device refuses; the log names the memory type each came from.
//!   direct [MiB...]     (default 96 64 48 32 16 8)
fn main() {
    let sizes: Vec<u64> = std::env::args().skip(1).filter_map(|x| x.parse().ok()).collect();
    let sizes = if sizes.is_empty() { vec![96, 64, 48, 32, 16, 8] } else { sizes };
    let g = gpu::Gpu::new(&[], false, None).unwrap();
    println!("{} MiB written directly in all (the heap's size)", g.caps.direct_memory >> 20);
    let mut kept = Vec::new();
    for &mib in &sizes {
        let t = std::time::Instant::now();
        match g.upload_buffer(mib << 20) {
            Ok(b) => {
                println!("{mib} MiB: given in {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
                kept.push(b);
            }
            Err(e) => println!("{mib} MiB: {e}"),
        }
    }
    let (used, reserved) = g.memory_used();
    println!("in all {} MiB used, {} MiB of blocks", used >> 20, reserved >> 20);
}
