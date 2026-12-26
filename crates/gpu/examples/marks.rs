//! What a decal's two draws cost the card (docs/native/STATUS.md, fourteenth turn): the mark, which sets a stencil bit where its box
//! hides behind the scene, and the colours, whose pixel program writes the targets itself under that bit. The same 300 pairs with
//! other pixel programs behind the marks. Microseconds a pair by the card's clock, the best of 15.
//!
//!   cargo run --release -p gpu --example marks
//!
//! Programs: `marks/*.vert`, `*.frag`, compiled with glslang 16.7.0 (`--target-env vulkan1.3`).

use gpu::*;

fn main() {
    gpu::set_log(|level, text| {
        if level > 1 {
            println!("{text}");
        }
    });
    let g = Gpu::new(&[], std::env::var("VALIDATE").is_ok(), None).expect("a device");
    println!("{} ({})", g.caps.name, g.caps.driver);
    let module = |b: &[u8]| g.module(&b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<_>>()).unwrap();
    let quad = module(include_bytes!("marks/quad.vert.spv"));
    const DEPTH: Format = Format(20);
    let pipe = |p: Option<&Module>| {
        g.graphics(&PipelineDesc {
            vertex_constants: &[],
            vertex: Some(&quad),
            pixel: p,
            corners: None,
            topology: Topology::Triangles,
            blend: Default::default(),
            colors: [Format::NONE; 8],
            depth: DEPTH,
            samples: 1,
            wireframe: false,
            clamp_depth: false,
            alpha_to_coverage: false,
            undrawn: false,
            bindable: false,
        })
        .unwrap()
    };
    let (trivial, early, store, colour) = (module(include_bytes!("marks/trivial.frag.spv")), module(include_bytes!("marks/early.frag.spv")), module(include_bytes!("marks/store.frag.spv")), module(include_bytes!("marks/colour.frag.spv")));
    let marks = [("no pixel program", pipe(None)), ("an empty one", pipe(Some(&trivial))), ("... with early tests", pipe(Some(&early))), ("... and a write never done", pipe(Some(&store))), ("the colours' own, leaving at once", pipe(Some(&colour)))];
    let colours = pipe(Some(&colour));

    let (w, h) = (2560u32, 1440u32);
    let image = |format, usage| g.image(&ImageDesc { kind: ImageKind::D2, format, width: w, height: h, depth: 1, layers: 1, mips: 1, samples: 1, usage, cube: false }).unwrap();
    let depth = image(DEPTH, usage::DEPTH | usage::SAMPLED);
    let dv = g.view(&depth, &ViewDesc { kind: ViewKind::D2, format: DEPTH, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: IDENTITY, usage: usage::DEPTH }).unwrap();
    let targets: Vec<_> = (0..3).map(|_| image(Format(42), usage::STORAGE | usage::SAMPLED)).collect();
    let slots = g.slots(3).unwrap();
    let views: Vec<_> = targets.iter().map(|t| g.view(t, &ViewDesc { kind: ViewKind::D2, format: Format(42), mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: IDENTITY, usage: usage::STORAGE }).unwrap()).collect();
    g.put(&views.iter().enumerate().map(|(i, v)| (slots.first + i as u32, v, true)).collect::<Vec<_>>());

    let keep = StencilFace { ops: [0, 0, 0], compare: 7 };
    let state = |mark: bool| RasterState {
        cull_front: false,
        cull_back: false,
        front_ccw: true,
        bias: [0.0; 3],
        depth_test: true,
        depth_write: false,
        depth_compare: if mark { Compare::Greater } else { Compare::LessEqual },
        stencil: true,
        stencil_read: if mark { 255 } else { 227 },
        stencil_write: 128,
        front: if mark { StencilFace { ops: [0, 2, 0], compare: 7 } } else { StencilFace { ops: [1, 1, 1], compare: 6 } },
        back: if mark { keep } else { StencilFace { ops: [1, 1, 1], compare: 6 } },
        stencil_ref: if mark { 128 } else { 64 },
    };
    const N: u32 = 300;
    // `mark`: the pipeline of the marks (None: none are drawn); `colour`: whether the colours are; `size`: pixels a side; `copies`: 0
    // for draws of nothing.
    let run = |mark: Option<&Pipeline>, colour: bool, size: u32, copies: u32| {
        (0..15)
            .map(|_| {
                let mut c = g.commands().unwrap();
                let (x, y) = (g.query(Query::Time).unwrap(), g.query(Query::Time).unwrap());
                c.image(&depth, Access::Nothing, Access::CopyTo);
                targets.iter().for_each(|t| c.image(t, Access::Nothing, Access::Storage));
                c.barriers();
                c.clear_depth(&depth, 0, 0, 1, Some(0.5), Some(0));
                c.buffers(Access::All, Access::All);
                c.barriers();
                c.note_time(x);
                c.begin(&Pass { colors: Default::default(), depth: Some((&dv, Load::Keep, Load::Keep, false)), width: w, height: h, layers: 1 });
                c.topology(Topology::Triangles);
                c.viewports(&[Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min: 0.0, max: 1.0 }], &[Rect { x: 0, y: 0, width: w, height: h }]);
                let mut last: Option<RasterState> = None;
                for i in 0..N {
                    let (px, py) = ((i * 131) % (w - size), (i * 67) % (h - size));
                    let r = [px as f32 / w as f32 * 2.0 - 1.0, py as f32 / h as f32 * 2.0 - 1.0, (px + size) as f32 / w as f32 * 2.0 - 1.0, (py + size) as f32 / h as f32 * 2.0 - 1.0];
                    let mut one = |p: &Pipeline, mark: bool| {
                        let s = state(mark);
                        c.pipeline(p);
                        c.raster(&s, last.as_ref());
                        last = Some(s);
                        let d: f32 = if mark { 0.75 } else { 0.25 };
                        c.words(0, &[r[0].to_bits(), r[1].to_bits(), r[2].to_bits(), r[3].to_bits(), d.to_bits(), slots.first, mark as u32]);
                        c.draw(6, copies, 0, 0);
                    };
                    if let Some(p) = mark {
                        one(p, true);
                    }
                    if colour {
                        one(&colours, false);
                    }
                }
                c.end();
                c.note_time(y);
                let n = g.submit(vec![c.finish()], &[], None).unwrap();
                g.wait(n);
                let (x, y) = (g.answer(Query::Time, x).unwrap(), g.answer(Query::Time, y).unwrap());
                y.saturating_sub(x) as f64 * g.caps.timestamps_ns / 1e3 / N as f64
            })
            .fold(f64::MAX, f64::min)
    };
    println!("microseconds a pair, for boxes of 16, 64 and 200 pixels a side, and for draws of nothing:");
    let line = |what: &str, mark: Option<&Pipeline>, colour: bool| {
        let l: Vec<String> = [(16, 1), (64, 1), (200, 1), (64, 0)].iter().map(|&(s, n)| format!("{:6.3}", run(mark, colour, s, n))).collect();
        println!("  {what:58} {}", l.join(" "));
    };
    line("the colours alone", None, true);
    for (n, p) in &marks {
        line(&format!("the marks alone: {n}"), Some(p), false);
    }
    for (n, p) in &marks {
        line(&format!("marks and colours in turn; the marks: {n}"), Some(p), true);
    }
    // What of it is the change of pipeline, and what the change of state.
    for (what, pipes, states) in [("pipelines", true, false), ("states", false, true), ("both", true, true), ("neither", false, false)] {
        let l: Vec<String> = [0u32, 1]
            .iter()
            .map(|&n| {
                let t = (0..15)
                    .map(|_| {
                        let mut c = g.commands().unwrap();
                        let (x, y) = (g.query(Query::Time).unwrap(), g.query(Query::Time).unwrap());
                        c.image(&depth, Access::Nothing, Access::CopyTo);
                        targets.iter().for_each(|t| c.image(t, Access::Nothing, Access::Storage));
                        c.barriers();
                        c.clear_depth(&depth, 0, 0, 1, Some(0.5), Some(0));
                        c.buffers(Access::All, Access::All);
                        c.barriers();
                        c.note_time(x);
                        c.begin(&Pass { colors: Default::default(), depth: Some((&dv, Load::Keep, Load::Keep, false)), width: w, height: h, layers: 1 });
                        c.topology(Topology::Triangles);
                        c.viewports(&[Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min: 0.0, max: 1.0 }], &[Rect { x: 0, y: 0, width: w, height: h }]);
                        c.pipeline(&colours);
                        c.raster(&state(false), None);
                        let r = [-0.5f32, -0.5, -0.45, -0.45, 0.25];
                        c.words(0, &[r[0].to_bits(), r[1].to_bits(), r[2].to_bits(), r[3].to_bits(), r[4].to_bits(), slots.first, 0]);
                        for i in 0..2 * N {
                            let odd = i % 2 == 1;
                            if pipes {
                                c.pipeline(if odd { &marks[1].1 } else { &colours });
                            }
                            if states {
                                c.raster(&state(odd), Some(&state(!odd)));
                            }
                            c.draw(6, n, 0, 0);
                        }
                        c.end();
                        c.note_time(y);
                        let n = g.submit(vec![c.finish()], &[], None).unwrap();
                        g.wait(n);
                        let (x, y) = (g.answer(Query::Time, x).unwrap(), g.answer(Query::Time, y).unwrap());
                        y.saturating_sub(x) as f64 * g.caps.timestamps_ns / 1e3 / N as f64
                    })
                    .fold(f64::MAX, f64::min);
                format!("{t:6.3}")
            })
            .collect();
        println!("  two draws, changed between them: {what:12} nothing drawn {}, 64 pixels a side {}", l[0], l[1]);
    }
}
