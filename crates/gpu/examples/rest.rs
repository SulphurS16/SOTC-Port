//! What is let go before the recording that names it was sent (`Gpu::retire`): a copy from a buffer that is dropped at once, sent only after a few hundred others
//! that ask for memory and write it. Says whether the copy still brought what was in the buffer.
//!
//!   cargo run --release -p gpu --example rest      (scripts/cargo.ps1)

use gpu::{Access, Gpu};

fn main() {
    let g = Gpu::new(&[], std::env::var("VALIDATE").is_ok(), None).expect("a card");
    const N: usize = 1 << 16;
    let fill = |v: u32| {
        let b = g.staging_buffer(4 * N as u64).unwrap();
        // SAFETY: mapped, as large.
        unsafe { std::slice::from_raw_parts_mut(b.ptr() as *mut u32, N) }.fill(v);
        b
    };
    let back = g.readback_buffer(4 * N as u64).unwrap();
    let copy = |v: u32| {
        let from = fill(v);
        let mut c = g.commands().unwrap();
        c.copy_buffer(&from, 0, &back, 0, 4 * N as u64);
        c.buffers(Access::CopyTo, Access::All);
        c.barriers();
        c.finish()
    };
    let late = copy(0x1234_5678);
    let there = g.buffer(4 * N as u64).unwrap();
    for k in 0..400 {
        let from = fill(k);
        let mut c = g.commands().unwrap();
        c.copy_buffer(&from, 0, &there, 0, 4 * N as u64);
        c.buffers(Access::CopyTo, Access::CopyTo);
        c.barriers();
        let n = g.submit(vec![c.finish()], &[], None).unwrap();
        g.wait(n);
        g.collect();
        if k % 50 == 0 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    let n = g.submit(vec![late], &[], None).unwrap();
    g.wait(n);
    // SAFETY: mapped, the card done with it.
    let l = unsafe { std::slice::from_raw_parts(back.ptr() as *const u32, N) };
    let wrong = l.iter().filter(|x| **x != 0x1234_5678).count();
    println!("{} of {N} numbers wrong{}", wrong, if wrong > 0 { format!(", the first {:#x}", l.iter().find(|x| **x != 0x1234_5678).unwrap()) } else { String::new() });
    let before = g.memory_used().0;
    for _ in 0..60 {
        let n = g.submit(vec![g.commands().unwrap().finish()], &[], None).unwrap();
        g.wait(n);
        g.collect();
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    println!("memory in use {} KiB, {} KiB once all of it could go", before >> 10, g.memory_used().0 >> 10);
    std::process::exit((wrong > 0) as i32);
}
