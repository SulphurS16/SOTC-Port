//! The watch over pictures in files: what it says of each. For trying it on pictures kept from runs, and on made-up faults in them.
//!   sequence <file> [out]    the file: width, height, how many (three 32-bit numbers), then the pictures, four bytes a point; `out`: the cells, 24 numbers each
//! `BETWEEN=0|1`: every second picture, from the first or the second one on, was drawn between two of the game's own.
//! `TIMES=<n>`: how long the card takes for a picture, over n rounds.

use gpu::{Access, Format, ImageDesc, ImageKind, Region, usage};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let b = std::fs::read(&a[0]).expect("the pictures");
    let n = |k: usize| u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
    let (w, h, count) = (n(0), n(1), n(2) as usize);
    let bytes = w as usize * h as usize * 4;
    let g = gpu::Gpu::new(&[], std::env::var("VALIDATE").is_ok(), None).expect("a card");
    let mut watch = watch::Watch::new(g, (w, h), Format::RGBA8, false).expect("the watch");
    let grid = watch.grid();
    println!("{count} pictures of {w}x{h}, {}x{} cells, {} MB of the card's memory", grid.0, grid.1, watch.bytes() >> 20);
    let d = ImageDesc { kind: ImageKind::D2, format: Format::RGBA8, width: w, height: h, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::SAMPLED, cube: false };
    let mut out: Vec<u8> = Vec::new();
    for x in [grid.0, grid.1, count as u32] {
        out.extend(x.to_le_bytes());
    }
    let mut images = Vec::new();
    let mut judge = watch::judge::Judge::new((w, h), grid);
    let between = std::env::var("BETWEEN").ok().and_then(|v| v.parse::<u64>().ok());
    for k in 0..count {
        let from = g.staging_buffer(bytes as u64).unwrap();
        // SAFETY: mapped, as large.
        unsafe { std::ptr::copy_nonoverlapping(b[12 + k * bytes..].as_ptr(), from.ptr(), bytes) };
        let image = g.image(&d).unwrap();
        let mut c = g.commands().unwrap();
        c.image(&image, Access::Nothing, Access::CopyTo);
        c.barriers();
        c.copy_to_image(&from, 0, w, h, &image, &Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [w, h, 1] }, false);
        c.image(&image, Access::CopyTo, Access::CopyFrom);
        c.barriers();
        let looks = watch.take(&mut c, &image, k as u64 + 1, None).unwrap();
        let at = g.submit(vec![c.finish()], &[], None).unwrap();
        g.wait(at);
        for l in looks {
            let cells = l.cells();
            let sum = |f: fn(&watch::judge::Cell) -> u32| cells.iter().map(|c| f(c) as u64).sum::<u64>();
            println!(
                "picture {:3} span {}: only here {:7} points ({:6} plainly), missing {:7} ({:6}), new after it {:7}",
                l.number - 1, l.span, sum(|c| c.foreign), sum(|c| c.foreign_far), sum(|c| c.missing), sum(|c| c.missing_far), sum(|c| c.new)
            );
            for f in judge.look(l.number, l.span, &cells, between.is_some_and(|b| (l.number - 1) % 2 == b)) {
                println!("FOUND picture {} span {}: {} of {:.0}, {} cells at {:?}{}", f.number - 1, f.span, f.kind.name(), f.by, f.cells, f.at, if judge.put(f).1 { ", kept" } else { "" });
            }
            out.extend((l.number as u32 - 1).to_le_bytes());
            out.extend((l.span as u32).to_le_bytes());
            for c in &cells {
                let mut l = vec![c.foreign, c.foreign_by, c.missing, c.missing_by, c.new, c.new_by, c.same, 0, 0, c.detail, c.apart, c.foreign_far, c.missing_far];
                l.extend(c.colors.as_flattened());
                l.extend([c.way[0] as i32 as u32, c.way[1] as i32 as u32]);
                l.iter().for_each(|x| out.extend(x.to_le_bytes()));
            }
            watch.read(l);
        }
        images.push(image);
    }
    let s = judge.seen;
    println!(
        "{} looked at: {} standing (detail {:.2}, from one to the next {:.3}), {} moving (detail {:.2}); {} between, on average {:.2} of the way",
        s.pictures, s.still, s.detail[0] / s.still.max(1) as f64, s.restless / s.still.max(1) as f64, s.moving, s.detail[1] / s.moving.max(1) as f64, s.between, s.on_the_way / s.between.max(1) as f64
    );
    if let Some(f) = a.get(1) {
        std::fs::write(f, out).expect("the cells");
    }
    if let Some(n) = std::env::var("TIMES").ok().and_then(|v| v.parse::<u64>().ok()) {
        let t = std::time::Instant::now();
        let mut number = count as u64;
        for _ in 0..n {
            let mut c = g.commands().unwrap();
            for i in &images {
                number += 1;
                for l in watch.take(&mut c, i, number, None).unwrap() {
                    // (Written over by the next: only the time counts here.)
                    watch.read(l);
                }
            }
            let at = g.submit(vec![c.finish()], &[], None).unwrap();
            g.wait(at);
        }
        println!("{:.2} ms a picture", t.elapsed().as_secs_f64() * 1e3 / (n * count as u64) as f64);
    }
}
