//! A kept pipeline asked for while another one with the same program is being compiled: NVIDIA's driver refuses it (`vk::binary`, `Compiling`). A first start compiles new pixel programs and
//! keeps them; a second one, without the driver's own cache, compiles each beside another vertex program on another thread and asks for the kept one meanwhile. It has to come out of its
//! kept form, without being compiled anew.
//!
//!   cargo run --profile quick -p gpu --example refused [rounds]
//!
//! The program: `refused/heavy.frag`, compiled with glslang 16.7.0 (`--target-env vulkan1.3 -g0`).

use gpu::*;

fn main() {
    gpu::set_log(|level, text| {
        if level > 0 {
            println!("{text}");
        }
    });
    let a: Vec<String> = std::env::args().skip(1).collect();
    let rounds: usize = a.first().and_then(|v| v.parse().ok()).unwrap_or(4);
    let Some(file) = a.get(1).map(std::path::PathBuf::from) else {
        let file = std::env::temp_dir().join(format!("sotc-refused-{}.bin", std::process::id()));
        for pass in ["first", "second"] {
            let me = std::env::current_exe().unwrap();
            let ok = std::process::Command::new(me).arg(rounds.to_string()).arg(&file).arg(pass).arg(std::process::id().to_string()).env("__GL_SHADER_DISK_CACHE", "0").status();
            assert!(ok.is_ok_and(|s| s.success()));
        }
        let _ = std::fs::remove_file(&file);
        let _ = std::fs::remove_file(file.with_extension("list"));
        return;
    };
    let second = a[2] == "second";
    *BINARIES.lock() = Some((file.clone(), true));
    let g = Gpu::new(&[], false, None).expect("a device");
    println!("{} ({})", g.caps.name, g.caps.driver);
    let words: Vec<u32> = include_bytes!("refused/heavy.frag.spv").chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    let number = 24301f32.to_bits();
    assert!(words.contains(&number));
    let quad: Vec<u32> = include_bytes!("marks/quad.vert.spv").chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    // (The third word says which tool made it, nothing else: the same program under another name.)
    let quads = [0, 1].map(|n| g.module(&quad.iter().enumerate().map(|(i, w)| if i == 2 { w ^ n } else { *w }).collect::<Vec<_>>()).expect("a program"));
    let part = |m: &Module, which: usize| {
        let t = std::time::Instant::now();
        let d = PipelineDesc {
            vertex_constants: &[],
            vertex: Some(&quads[which]),
            pixel: Some(m),
            corners: None,
            topology: Topology::Triangles,
            blend: std::array::from_fn(|_| Blend { mask: 15, ..Default::default() }),
            colors: std::array::from_fn(|i| if i == 0 { Format(56) } else { Format::NONE }),
            depth: Format::NONE,
            samples: 1,
            wireframe: false,
            clamp_depth: false,
            alpha_to_coverage: false,
            undrawn: false,
            bindable: false,
        };
        let p = g.graphics(&d).expect("a pipeline");
        drop(p);
        t.elapsed().as_secs_f64() * 1e3
    };
    let seed: u32 = a[3].parse().unwrap();
    for i in 0..rounds {
        // (Another program each time: its one number.)
        let other = ((seed * 31 + i as u32 * 7) % 60000) as f32;
        let w: Vec<u32> = words.iter().map(|&x| if x == number { other.to_bits() } else { x }).collect();
        let m = g.module(&w).expect("a program");
        if !second {
            println!("round {i}: compiled in {:.0} ms", part(&m, 0));
            continue;
        }
        let (beside, again) = std::thread::scope(|s| {
            let a = s.spawn(|| part(&m, 1));
            std::thread::sleep(std::time::Duration::from_millis(30));
            let again = part(&m, 0);
            (a.join().unwrap(), again)
        });
        println!("round {i}: beside a compile of {beside:.0} ms it took {again:.1} ms; so far {:?} made from kept, compiled and kept, not kept; {:?} refused for good, taken when asked again", g.binaries().unwrap(), g.binaries_refused());
    }
    if second {
        let [kept, new, _] = g.binaries().unwrap();
        println!("{}", if (kept, new) == (rounds as u64, rounds as u64) { "right: nothing was compiled twice" } else { "WRONG" });
    }
}
