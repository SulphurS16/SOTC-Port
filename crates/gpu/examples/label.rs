//! Whether what a program wrote into the PC's memory is there when a word behind it, written by the card too, says so.
//!
//! The console's engine waits for such words (labels) all the time, and its threads read what the card left as soon as they see one. Here the card writes a block into memory of the process, then a barrier,
//! then the word, then goes on with other work; the processor looks at the block the moment the word is there. In how many rounds was a part of it still the last round's?
//!
//!   cargo run --release -p gpu --example label [rounds] [dwords] [beside]      

use gpu::{Access, Gpu, Queue};
use std::sync::atomic::{Ordering, fence};

/// glslang 16.7.0 `-V --target-env vulkan1.3`, spirv-opt `-O`:
/// ```glsl
/// #version 460
/// #extension GL_EXT_buffer_reference : require
/// layout(local_size_x = 32) in;
/// layout(buffer_reference, std430) buffer Words { uint v[]; };
/// layout(push_constant) uniform P { Words to; Words from; uint n; };
/// void main() {
///     if (gl_LocalInvocationID.x == 0u) {
///         uint i = gl_WorkGroupID.x;
///         to.v[i] = from.v[i % n] + 1u;
///     }
/// }
/// ```
#[rustfmt::skip]
const TOUCH: [u32; 268] = [
    0x07230203, 0x00010600, 0x0008000b, 0x00000032, 0, 0x00020011, 1, 0x00020011, 0x000014e3, 0x0006000b, 1, 0x4c534c47,
    0x6474732e, 0x3035342e, 0, 0x0003000e, 0x000014e4, 1, 0x0008000f, 5, 4, 0x6e69616d, 0, 9,
    0x00000014, 0x0000001c, 0x00060010, 4, 0x00000011, 0x00000020, 1, 1, 0x00040047, 9, 11, 0x0000001b,
    0x00040047, 0x00000014, 11, 0x0000001a, 0x00030047, 0x00000018, 2, 0x00050048, 0x00000018, 0, 0x00000023, 0,
    0x00050048, 0x00000018, 1, 0x00000023, 8, 0x00050048, 0x00000018, 2, 0x00000023, 0x00000010, 0x00040047, 0x00000019,
    6, 4, 0x00030047, 0x0000001a, 2, 0x00050048, 0x0000001a, 0, 0x00000023, 0, 0x00020013, 2,
    0x00030021, 3, 2, 0x00040015, 6, 0x00000020, 0, 0x00040017, 7, 6, 3, 0x00040020,
    8, 1, 7, 0x0004003b, 8, 9, 1, 0x0004002b, 6, 10, 0, 0x00040020,
    11, 1, 6, 0x00020014, 14, 0x0004003b, 8, 0x00000014, 1, 0x00030027, 0x00000017, 0x000014e5,
    0x0005001e, 0x00000018, 0x00000017, 0x00000017, 6, 0x0003001d, 0x00000019, 6, 0x0003001e, 0x0000001a, 0x00000019, 0x00040020,
    0x00000017, 0x000014e5, 0x0000001a, 0x00040020, 0x0000001b, 9, 0x00000018, 0x0004003b, 0x0000001b, 0x0000001c, 9, 0x00040015,
    0x0000001d, 0x00000020, 1, 0x0004002b, 0x0000001d, 0x0000001e, 0, 0x00040020, 0x0000001f, 9, 0x00000017, 0x0004002b,
    0x0000001d, 0x00000023, 1, 0x0004002b, 0x0000001d, 0x00000027, 2, 0x00040020, 0x00000028, 9, 6, 0x00040020,
    0x0000002c, 0x000014e5, 6, 0x0004002b, 6, 0x0000002f, 1, 0x00050036, 2, 4, 0, 3,
    0x000200f8, 5, 0x00050041, 11, 12, 9, 10, 0x0004003d, 6, 13, 12, 0x000500aa,
    14, 15, 13, 10, 0x000300f7, 0x00000011, 0, 0x000400fa, 15, 0x00000010, 0x00000011, 0x000200f8,
    0x00000010, 0x00050041, 11, 0x00000015, 0x00000014, 10, 0x0004003d, 6, 0x00000016, 0x00000015, 0x00050041, 0x0000001f,
    0x00000020, 0x0000001c, 0x0000001e, 0x0004003d, 0x00000017, 0x00000021, 0x00000020, 0x00050041, 0x0000001f, 0x00000024, 0x0000001c, 0x00000023,
    0x0004003d, 0x00000017, 0x00000025, 0x00000024, 0x00050041, 0x00000028, 0x00000029, 0x0000001c, 0x00000027, 0x0004003d, 6, 0x0000002a,
    0x00000029, 0x00050089, 6, 0x0000002b, 0x00000016, 0x0000002a, 0x00060041, 0x0000002c, 0x0000002d, 0x00000025, 0x0000001e, 0x0000002b,
    0x0006003d, 6, 0x0000002e, 0x0000002d, 2, 4, 0x00050080, 6, 0x00000030, 0x0000002e, 0x0000002f, 0x00060041,
    0x0000002c, 0x00000031, 0x00000021, 0x0000001e, 0x00000016, 0x0005003e, 0x00000031, 0x00000030, 2, 4, 0x000200f9, 0x00000011,
    0x000200f8, 0x00000011, 0x000100fd, 0x00010038,
];

fn main() {
    gpu::set_log(|level, text| {
        if level > 1 {
            println!("{text}");
        }
    });
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n = |k: usize, d: u32| a.get(k).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (rounds, words) = (n(0, 20000), n(1, 4096));
    let queue = if a.iter().any(|x| x == "beside") { Queue::Beside } else { Queue::Main };
    let g = Gpu::new(&[], std::env::var("VALIDATE").is_ok(), None).expect("a device");
    println!("{} ({}), {rounds} rounds of {words} dwords, queue {queue:?}", g.caps.name, g.caps.driver);
    let p = g.compute(&g.module(&TOUCH).unwrap(), 0).unwrap();
    // (So many rounds in one submission, as a frame has: each has a block and a word of its own.)
    const MANY: u64 = 64;
    let each = (words as u64 * 4).next_multiple_of(4096);
    let size = each * MANY + 65536;
    let (from, away) = (g.buffer(1 << 20).unwrap(), g.buffer(1 << 20).unwrap());
    // (Memory of the process as the game's: given to the card where it lies.)
    let layout = std::alloc::Layout::from_size_align(size.next_multiple_of(65536) as usize, 1 << 16).unwrap();
    // SAFETY: a size above 0, never freed.
    let mine = unsafe { std::alloc::alloc_zeroed(layout) };
    // SAFETY: as above; the card writes it, the processor reads it.
    let game = unsafe { g.import(mine, size.next_multiple_of(65536)) }.expect("the process's memory");
    let label = |j: u64| each * MANY + 256 * j;
    // SAFETY: inside it, aligned.
    let read = |at: u64| unsafe { (mine.add(at as usize) as *const u32).read_volatile() };
    use Access::*;
    let mut k = 0u32;
    for (what, to) in [("work to work", &[Work][..]), ("everything", &[All]), ("work to work and the processor", &[Work, Host]), ("work to work again", &[Work]), ("... and the processor again", &[Work, Host])] {
        let (mut rounds_bad, mut words_bad, mut first, mut late) = (0u32, 0u64, None, 0u128);
        let t = std::time::Instant::now();
        for _ in 0..rounds / MANY as u32 {
            k += 1;
            let mut c = g.commands_on(queue).unwrap();
            c.buffers(All, All);
            c.barriers();
            c.fill_buffer(&from, 0, 4096, k);
            c.buffers(CopyTo, Work);
            c.barriers();
            c.pipeline(&p);
            let dispatch = |c: &mut gpu::Commands, to: u64, n: u32| {
                c.words(0, &[to as u32, (to >> 32) as u32, from.address as u32, (from.address >> 32) as u32, 1024]);
                c.dispatch(n, 1, 1);
            };
            for j in 0..MANY {
                dispatch(&mut c, game.address + each * j, words);
                to.iter().for_each(|&x| c.buffers(if to == [All] { All } else { Work }, x));
                c.barriers();
                c.write_buffer(&game, label(j), &[k + 1]);
                c.buffers(CopyTo, Work);
                c.barriers();
                // (The frame goes on.)
                dispatch(&mut c, away.address, 512);
            }
            let s = g.submit_on(queue, vec![c.finish()], 0, &[], None).unwrap();
            let began = std::time::Instant::now();
            for j in 0..MANY {
                while read(label(j)) != k + 1 {
                    std::hint::spin_loop();
                    assert!(began.elapsed().as_secs() < 10, "the card stopped");
                }
                fence(Ordering::Acquire);
                let old = |i: &u32| read(each * j + 4 * *i as u64) != k + 1;
                let bad = (0..words).rev().filter(old).count() as u64;
                if bad > 0 {
                    let since = std::time::Instant::now();
                    while (0..words).any(|i| old(&i)) && since.elapsed().as_millis() < 1000 {}
                    late = late.max(since.elapsed().as_micros());
                    rounds_bad += 1;
                    words_bad += bad;
                    first.get_or_insert((k, bad));
                }
            }
            g.wait(s);
        }
        println!("  {what:34} {rounds_bad} rounds with old words ({words_bad} words in all{}), {:.0} us a round", first.map_or(String::new(), |f| format!(", the first in submission {} with {}, there {late} us later at the latest", f.0, f.1)), t.elapsed().as_secs_f64() * 1e6 / rounds as f64);
    }
}
