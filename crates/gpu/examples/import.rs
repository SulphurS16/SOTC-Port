//! How much of the process's own memory this device takes (`Gpu::import`), and how fast it reads and writes it:
//! import <MiB a piece> <pieces> [padded: each piece at the start of a buffer of 4 GiB that is otherwise empty]
#[cfg(not(windows))]
fn main() {}
#[cfg(windows)]
fn main() {
    use windows_sys::Win32::System::Memory::*;
    let a: Vec<u64> = std::env::args().skip(1).filter_map(|x| x.parse().ok()).collect();
    let (mib, n) = (a.first().copied().unwrap_or(1024), a.get(1).copied().unwrap_or(5));
    let padded = std::env::args().any(|x| x == "padded");
    let g = gpu::Gpu::new(&[], std::env::var("VALIDATE").is_ok(), None).unwrap();
    let size = mib << 20;
    let mut l = Vec::new();
    for i in 0..n {
        let p = unsafe { VirtualAlloc(std::ptr::null(), size as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as *mut u8;
        assert!(!p.is_null(), "no memory");
        for o in (0..size).step_by(4096) { unsafe { *(p.add(o as usize) as *mut u64) = o / 4096 + (i << 40) + 1 } }
        let t = std::time::Instant::now();
        match unsafe { if padded { g.import_padded(p, size, (4 << 30) + (64 << 20)) } else { g.import(p, size) } } {
            Ok(b) => { println!("piece {i}: {mib} MiB taken in {:.1} ms, at {:#x} for the card, {:#x} here", t.elapsed().as_secs_f64() * 1e3, b.address, p as usize); l.push((b, p)); }
            Err(e) => { println!("piece {i}: {e}"); break; }
        }
        let bad = (0..size).step_by(4096).filter(|&o| unsafe { *(p.add(o as usize) as *const u64) } != o / 4096 + (i << 40) + 1).count();
        if bad > 0 { println!("  {bad} pages changed by taking them"); }
    }
    let local = g.buffer(256 << 20).unwrap();
    if padded {
        // What lies behind the memory must read as zeros, and what is written there must go nowhere.
        let back = g.readback_buffer(1 << 20).unwrap();
        for (b, p) in &l {
            let mut c = g.commands().unwrap();
            c.fill_buffer(&back, 0, 1 << 20, 7);
            c.fill_buffer(b, size + (1 << 20), 1 << 20, 9);
            c.buffers(gpu::Access::CopyTo, gpu::Access::All);
            c.barriers();
            c.copy_buffer(b, size, &back, 0, 1 << 19);
            c.copy_buffer(b, size - 4096, &back, 1 << 19, 4096);
            let s = g.submit(vec![c.finish()], &[], None).unwrap();
            assert!(g.wait(s), "the card stopped");
            let w = unsafe { std::slice::from_raw_parts(back.ptr() as *const u64, (1 << 20) / 8) };
            println!("  empty part: {} words not zero; last page reads {:#x}, is {:#x}", w[..(1 << 19) / 8].iter().filter(|x| **x != 0).count(), w[(1 << 19) / 8], unsafe { *(p.add(size as usize - 4096) as *const u64) });
        }
    }
    for (what, back) in [("read", false), ("written", true)] {
        let t = std::time::Instant::now();
        for _ in 0..4 {
            let mut c = g.commands().unwrap();
            for (b, _) in &l { if back { c.copy_buffer(&local, 0, b, 0, (256 << 20).min(b.size)) } else { c.copy_buffer(b, 0, &local, 0, (256 << 20).min(b.size)) } }
            let s = g.submit(vec![c.finish()], &[], None).unwrap();
            assert!(g.wait(s), "the card stopped");
        }
        println!("{what} at {:.1} GiB/s", (4 * l.len() as u64 * (256 << 20).min(size)) as f64 / (1u64 << 30) as f64 / t.elapsed().as_secs_f64());
    }
}
