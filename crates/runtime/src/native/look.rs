//! Looking into a frame: any texture or target as a picture file (control command `native look NAME`), and a list of them.

use super::core;
use gnm::gpu::{Access, Buffer, Format, ImageDesc, ImageKind, Region, Submission, usage};
use gnm::textures::Texture;
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Names asked for, and the level and layer.
static ASKED: Mutex<Vec<(String, u32, u32)>> = Mutex::new(Vec::new());

/// What of the programs' images isn't of the kind they were made for, into kinds.txt of the run's folder (`gnm::kinds`).
pub fn kinds() {
    let l = gnm::kinds::tell();
    crate::info!("native: {}: {} lines into kinds.txt{}", l[0], l.len() - 1, if gnm::kinds::on() { "" } else { " (GNM_KINDS=1 isn't set)" });
    if let Some(d) = crate::run_dir() {
        std::fs::write(d.join("kinds.txt"), l.join("\n") + "\n").ok();
    }
}

/// `look NAME [level] [layer]`: every texture whose name has NAME in it (or the one with that number, or `#N` with that word in
/// its T#), as it is at the end of the next frame; `list [NAME]`.
pub fn control(line: &str) {
    let mut w = line.split_whitespace();
    match w.next() {
        // at TIME COMMAND...: any of these when the scene's time gets there (while the run's pictures are watched).
        Some("at") => {
            if let Some(t) = w.next().and_then(|v| v.parse().ok()) {
                AT.lock().push((t, w.collect::<Vec<_>>().join(" ")));
            }
        }
        Some("look") => {
            let name = w.next().unwrap_or("").to_string();
            let n = |w: Option<&str>| w.and_then(|v| v.parse().ok()).unwrap_or(0);
            let (level, layer) = (n(w.next()), n(w.next()));
            ASKED.lock().push((name, level, layer));
        }
        Some("list") => {
            let name = w.next().unwrap_or("");
            core().textures.each(|i, t| {
                if t.name.contains(name) && (name.is_empty() || !t.name.starts_with("a file's")) {
                    let d = t.image.desc;
                    crate::info!("native: texture {i} (#{:#x}) {} at {:#x}: {}x{}x{} layers {} mips {}{} {:?} (seen as {:?}, level {}, layers {}..{}) {:?}", t.slots.first, t.name, t.t.address, d.width, d.height, d.depth, d.layers, d.mips, if d.cube { " cube" } else { "" }, d.format, t.format, t.t.first_mip, t.t.first_layer, t.t.last_layer, t.use_);
                }
            });
        }
        // watch HASH [runs] [words of each table]
        Some("watch") => {
            let name = w.next().unwrap_or("");
            let n = |w: Option<&str>, d| w.and_then(|v| v.parse().ok()).unwrap_or(d);
            gnm::watch::ask(name, n(w.next(), 1), n(w.next(), 256));
        }
        // nulls : who followed addresses of windows without memory since it was asked last (`SOTC_NULLS`).
        Some("nulls") => {
            for l in gnm::watch::nulls(core()) {
                crate::info!("native: nulls: {l}");
            }
        }
        // probe HASH PLACE[:REGISTER]... : lanes that get to each place (hex bytes) of a compute program, and a register there;
        // `probe` alone: what they counted, and off again.
        Some("probe") => match w.next() {
            None => {
                for l in gnm::watch::probes(core()) {
                    crate::info!("native: probe {l}");
                }
                gnm::watch::probe(core(), "", vec![], vec![], vec![]);
            }
            Some(name) => {
                // (`@vN=VALUE`: only lanes whose register vN holds VALUE, decimal or 0x hex: one pixel, say.)
                let items: Vec<&str> = w.collect();
                let lanes: Vec<(u16, u32)> = items
                    .iter()
                    .filter_map(|x| {
                        let (r, v) = x.strip_prefix("@v")?.split_once('=')?;
                        let v = if let Some(h) = v.strip_prefix("0x") { u32::from_str_radix(h, 16).ok()? } else { v.parse().ok()? };
                        Some((r.parse().ok()?, v))
                    })
                    .collect();
                // (`!PC:vN=VALUE` or `!PC:sN=VALUE`: that register is given VALUE before the instruction at PC, a float when it
                // has a point, else decimal or 0x hex.)
                let sets: Vec<(u32, u16, u32)> = items
                    .iter()
                    .filter_map(|x| {
                        let (pc, rest) = x.strip_prefix('!')?.split_once(':')?;
                        let (r, v) = rest.split_once('=')?;
                        let n: u16 = r[1..].parse().ok()?;
                        let reg = if r.starts_with('v') { 256 + n } else { n };
                        let bits = if v.contains('.') { v.parse::<f32>().ok()?.to_bits() } else if let Some(h) = v.strip_prefix("0x") { u32::from_str_radix(h, 16).ok()? } else { v.parse().ok()? };
                        Some((u32::from_str_radix(pc.trim_start_matches("0x"), 16).ok()?, reg, bits))
                    })
                    .collect();
                let at = items.iter().copied().filter(|x| !x.starts_with('@') && !x.starts_with('!')).filter_map(|x| {
                    let (p, r) = x.split_once(':').map_or((x, None), |(p, r)| (p, Some(r)));
                    // (`v`N: a vector register of one lane; `s`N: a scalar one; `a`N: the largest magnitude of vN over all lanes.)
                    let r = r.and_then(|r| Some(r[1..].parse::<u16>().ok()? + if r.starts_with('a') { 512 } else if r.starts_with('v') { 256 } else { 0 }));
                    Some((u32::from_str_radix(p.trim_start_matches("0x"), 16).ok()?, r))
                });
                gnm::watch::probe(core(), name, at.collect(), lanes, sets);
            }
        },
        // peek ADDRESS [words]: memory the card shares, as it stands now.
        Some("peek") => {
            let a = w.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0);
            let n = w.next().and_then(|v| v.parse().ok()).unwrap_or(32u64);
            if core().space.read(a).is_none() || core().space.read(a + n * 4).is_none() {
                return crate::warn!("native: {a:#x} can't be read here");
            }
            if let Some(w) = super::buffers::whose(a) {
                crate::info!("native: {a:#x} is {w}");
            }
            for r in (0..n).step_by(8) {
                let l: Vec<u32> = (r..(r + 8).min(n)).filter_map(|i| core().space.read(a + i * 4)).collect();
                crate::info!("native: {:#x}: {l:08x?} {:?}", a + r * 4, l.iter().map(|v| f32::from_bits(*v)).collect::<Vec<_>>());
            }
        }
        // size WxH [PERCENT] [SHADOWS]: the picture's size, the scene's as a share of it and the sun's shadow maps' (`native::targets`), whatever the settings say; size off: theirs again.
        Some("size") => {
            let size = w.next().and_then(|v| v.split_once('x')).and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)));
            let share = w.next().and_then(|v| v.parse::<f32>().ok()).unwrap_or(100.0) / 100.0;
            let shadows = w.next().and_then(|v| v.parse().ok()).unwrap_or(crate::window::sizes().shadows);
            let render = |o| if share < 0.999 { sotc_config::settings::scaled_render_size(o, share) } else { o };
            *crate::window::SIZES_TOLD.lock() = size.map(|o| crate::window::Sizes { render: render(o), output: o, shadows });
            crate::window::sizes_changed();
        }
        // heat: how much of the game's meshes was read in the last seconds, and where they lie.
        Some("heat") => super::heat::tell(),
        // What of the programs' images isn't of the kind they were made for, into kinds.txt (with `GNM_KINDS=1`).
        Some("kinds") => kinds(),
        // again check: a frame's camera-dependent part drawn twice, both pictures (`native::between`).
        Some("again") => super::between::control(&w.collect::<Vec<_>>().join(" ")),
        // between N|auto: so many pictures between two of the engine's frames.
        // (on; whole: every texture as large as it is; only: nothing but what is looked at; off: nobody writes, the last answers stay.)
        // (list: which textures take how much.)
        Some("wishes") => {
            let how = w.next();
            if how == Some("list") {
                return super::wishes::LIST.store(true, Relaxed);
            }
            super::wishes::HOW.store(match how { Some("whole") => super::wishes::WHOLE, Some("only") => super::wishes::ONLY, _ => 0 }, Relaxed);
            if let Some(l) = &core().wishes {
                l.paused.store(how == Some("off"), Relaxed);
            }
        }
        Some("between") => match w.next() {
            Some("auto") => super::between::set(super::between::AUTO),
            Some(n) if n.parse::<u32>().is_ok() => super::between::set(n.parse().unwrap()),
            Some("marks") => super::between::mark(),
            Some("tell") => super::between::tell(),
            Some("jumps") => super::between::JUMPS.store(true, Relaxed),
            Some("swaps") => crate::info!("native: between: swaps are looked for: {}", !super::between::SWAPPED.0.fetch_xor(true, Relaxed)),
            _ => crate::warn!("native: between 0|1|2|3|auto|marks"),
        },
        // tables [N]: every table the programs of the next frames read, N uses of each program (2), into tables.txt; with the views' blocks.
        Some("tables") => {
            let n: u32 = w.next().and_then(|n| n.parse().ok()).unwrap_or(2);
            let Some(d) = crate::run_dir() else { return };
            if let Err(e) = gnm::follow::begin(&d.join("tables.txt"), n) {
                return crate::warn!("native: tables.txt: {e}");
            }
            gnm::trail::PARTS.store(true, std::sync::atomic::Ordering::Relaxed);
            std::thread::spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(4000));
                let n = gnm::follow::end();
                gnm::trail::PARTS.store(false, std::sync::atomic::Ordering::Relaxed);
                crate::info!("native: the tables of {n} programs in tables.txt");
            });
            control("views 60");
        }
        // views [N]: the next N views' blocks (the camera and what is worked out from it, 0xB00 bytes each; 60) into views.txt, a line each.
        Some("views") => {
            let n: u32 = w.next().and_then(|n| n.parse().ok()).unwrap_or(60);
            gnm::watch::VIEWS.lock().clear();
            gnm::watch::VIEWS_LEFT.store(n, std::sync::atomic::Ordering::Release);
            std::thread::spawn(move || {
                for _ in 0..100 {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    if gnm::watch::VIEWS_LEFT.load(std::sync::atomic::Ordering::Acquire) == 0 {
                        break;
                    }
                }
                let l = std::mem::take(&mut *gnm::watch::VIEWS.lock());
                let text: String = l.iter().map(|(p, a, w)| format!("{p}\t{a:#x}\t{}\n", w.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" "))).collect();
                if let Some(d) = crate::run_dir() {
                    std::fs::write(d.join("views.txt"), text).ok();
                }
                crate::info!("native: {} views' blocks in views.txt", l.len());
            });
        }
        // All that a whole frame does, into trace.txt of the run's folder.
        // (`trace N AT`: N frames, 2 if not said, from the scene's time AT on, now if not said; `=== ` lines say each frame's time.)
        // (`trace keep BY`: the steps of the last frames are kept all the time, and written down, `trace_PICTURE.txt`, when the check of the run's pictures
        // finds a flash of at least BY; three times at most.)
        Some("trace") if w.clone().next() == Some("keep") => {
            KEEP.store(w.nth(1).and_then(|v| v.parse().ok()).unwrap_or(1000u32), Relaxed);
            KEPT.store(3, Relaxed);
            gnm::trail::TRACING.store(true, Relaxed);
        }
        Some("trace") => {
            FRAMES.store(w.next().and_then(|v| v.parse().ok()).unwrap_or(2u32).clamp(2, 200), Relaxed);
            FROM.store(w.next().and_then(|v| v.parse::<f32>().ok()).unwrap_or(-1.0).to_bits(), Relaxed);
            TRACE.store(1, Relaxed)
        }
        // What each part of a frame takes the card, over a few frames, into times.txt.
        Some("times") => TIMES.store(1, Relaxed),
        // What a frame takes the card as it really runs, pass by pass and level by level, for a few frames, into levels.txt.
        Some("levels") => {
            // (`levels frame`: only where each frame begins and ends, which holds nothing up; `levels N`: N frames, 4 if not
            // said, at most 64.)
            let next = w.next();
            gnm::trail::COARSE.store(next == Some("frame"), Relaxed);
            LEVELS.store(next.and_then(|n| n.parse().ok()).unwrap_or(4u32).clamp(1, 64), Relaxed);
            WHOLE.store(1, Relaxed);
        }
        // What the levels of one frame's compute work wait for, into order.txt.
        Some("order") => {
            gnm::trail::WHOLE.fetch_add(2, Relaxed);
            ORDER.store(3, Relaxed);
        }
        // viewblock own|shared: which block of the view jobs for a compute queue read (`calls::compute_list`).
        Some("viewblock") => super::calls::OWN_VIEW.store(w.next() != Some("shared"), Relaxed),
        // ordering 0|1: compute work in the game's own order, or on levels (`gnm::order`).
        Some("ordering") => gnm::tape::AS_IT_IS.store(w.next() == Some("0"), Relaxed),
        // What every thread does over a few frames, into timeline.txt.
        Some("timeline") => super::timeline::take(w.next().and_then(|v| v.parse().ok()).unwrap_or(80), false),
        Some("jobs") => super::timeline::take(w.next().and_then(|v| v.parse().ok()).unwrap_or(80), true),
        // before HASH NAME: the target NAME as the next draw with pixel program HASH finds it, into look_before_NAME.png.
        Some("before") => {
            let (p, n) = (w.next().unwrap_or("").to_string(), w.next().unwrap_or("").to_string());
            before(&p, &n);
        }
        // without decals|on: parts of the frame left out to measure what they cost (tests only); `on`: all back.
        // generated on|off: the static world's buckets drawn by commands the card makes itself, where it can (`gnm::generated`),
        // or one by one as before.
        Some("generated") => {
            let next = w.next();
            if next == Some("show") {
                return gnm::generated::SHOW.store(1, Relaxed);
            }
            let on = next != Some("off");
            gnm::generated::ON.store(on, Relaxed);
            crate::info!("native: the static world's buckets {}", if on && core().g.caps.generated { "by commands the card makes itself" } else { "one by one" });
        }
        // decals tell: how the next layers' draws change pipelines (diagnostics).
        // (`decals seen`: how many of the next frame's decals the card draws.)
        Some("decals") => match w.next() {
            Some("seen") => super::decals::SEEN.store(true, Relaxed),
            Some("water") => super::decals::WATER.store(w.next() != Some("0"), Relaxed),
            // decals own 0|1: each decal's addresses kept to itself, or in the engine's shared object as on the console (`decals::constants`).
            Some("own") => super::decals::OWN.store(w.next() != Some("0"), Relaxed),
            Some(w @ ("together" | "each")) => super::decals::TOGETHER.store(w == "together", Relaxed),
            Some(w @ ("nowhere" | "somewhere")) => super::decals::NOWHERE.store(w == "nowhere", Relaxed),
            what => {
                super::decals::TABLES.store(if what == Some("tell") { 12 } else { 0 }, Relaxed);
                super::decals::TELL_LAYERS.store(if what == Some("tell") { 60 } else { 0 }, Relaxed)
            }
        },
        // buckets cpu|card: the static world's buckets outside a pass's planes in every culled section left out (`statics::CPU_BUCKETS`).
        Some("buckets") => super::statics::CPU_BUCKETS.store(w.next() == Some("cpu"), Relaxed),
        // apart on|off: programs with large groups that use group memory on levels of their own (`gnm::order::APART`).
        // many 0|1: small steps of one program on one level as one dispatch, or each by itself; says how many went so since this was last asked.
        Some("many") => {
            if let Some(x) = w.next() {
                gnm::tape::MANY.store(x != "0", Relaxed);
            }
            let m = core().programs.merged.each_ref().map(|x| x.swap(0, Relaxed));
            crate::info!("native: {} steps went to the card as {}", m[0], m[1]);
        }
        // hung N [RATE]|tell NAME|points N: what hangs from bones (mane, tail, straps) in N steps a second, 0: in one each frame, as the game does; how each went since the last time.
        // shares 0|1|tell|push 0|1: what the game's physics does by so much a frame made so much a time (`shares`); what the numbers are now.
        Some("shares") => match w.next() {
            Some("tell") => crate::shares::tell(),
            Some("push") => crate::shares::PUSH.store(w.next() != Some("0"), Relaxed),
            Some("cloth") => crate::shares::CALMER.store(w.next().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0).to_bits(), Relaxed),
            v => crate::shares::switch(v != Some("0")),
        },
        // jolts 0|1: how hard Wander is jolted by what he holds, over the console's frame, or over each as the game has it (`jolts`).
        Some("jolts") => match w.next() {
            Some("still") => crate::jolts::STILL.store(w.next() != Some("0"), Relaxed),
            v => crate::jolts::switch(v != Some("0")),
        },
        Some("hung") => match w.next() {
            Some("tell") => super::hung::tell(w.next().unwrap_or("")),
            Some(w @ ("together" | "apart")) => super::hung::TOGETHER.store(w == "together", Relaxed),
            Some("points") => super::hung::POINTS.store(super::hung::FRAME.load(Relaxed) as u32 + w.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(300), Relaxed),
            Some(n) => super::hung::set(n.parse().unwrap_or(30), w.next().and_then(|v| v.parse().ok()).unwrap_or(29.97)),
            None => {}
        },
        // strands N|tell NAME|points N: the original's own cloth (reins, tassels, hair, fins) in N steps a second, 0: in one each frame; what each did since the last time.
        // drapes on|tell|off: how fast every piece of cloth moves, a line for each half second into drapes.txt; drapes raw N: single corners in the next N frames, drapes_raw.bin.
        Some("drapes") => match w.next() {
            Some("tell") => super::drapes::write(),
            Some("raw") => super::drapes::RAW.store(w.next().and_then(|n| n.parse().ok()).unwrap_or(300), Relaxed),
            on => {
                super::drapes::clear();
                super::drapes::ON.store(on == Some("on"), Relaxed);
            }
        },
        Some("strands") => match w.next() {
            Some("tell") => super::strands::tell(w.next().unwrap_or("")),
            Some("points") => super::strands::POINTS.store(super::strands::FRAME.load(Relaxed) + w.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(300), Relaxed),
            Some(n) => super::strands::RATE.store(n.parse().unwrap_or(30), Relaxed),
            None => {}
        },
        // lost: as if the card had stopped working now (what the player is told, how the program ends).
        Some("lost") => core().g.as_if_lost(),
        // pieces [frames]: what the game tells the card anew each frame, by who asks for the memory.
        Some("pieces") => super::memory::PIECES.store(w.next().and_then(|v| v.parse().ok()).unwrap_or(8), Relaxed),
        // steps even|clock: the game's steps made even, or each as long as the clock says (`bytime::Even`).
        // steps even|clock|begun: even ones, and pictures shown by them; as the clock has them; even ones, and pictures shown by when their frames began.
        Some("steps") => {
            let how = w.next();
            crate::bytime::EVEN_STEPS.store(how != Some("clock"), Relaxed);
            crate::bytime::BY_BEGINNING.store(how == Some("begun"), Relaxed);
        }
        // alone 0|1: draws of depth alone with each material's own programs, or with those that stand in for all alike (`gnm::programs::Programs::depth_alone`);
        // alone bare: those without a pixel program instead of ours that does nothing (from the next start of a pipeline on: a trial).
        Some("alone") => {
            match w.next() {
                Some("bare") => gnm::programs::BARE.store(true, Relaxed),
                Some(x) => {
                    gnm::programs::ALONE.store(x != "0", Relaxed);
                    core().programs.changed.fetch_add(1, Relaxed);
                    super::statics::again();
                }
                None => {}
            }
            crate::info!("native: {} vertex programs stand in for others where only the depth counts", core().programs.stands());
        }
        // formats 0|1: vertex programs that read their buffers' formats while running, or made for those they have (`gnm::programs::Programs::formats`).
        Some("formats") => {
            gnm::programs::FORMATS.store(w.next() != Some("0"), Relaxed);
            // (What was worked out for the static world's bundles holds no more.)
            core().programs.changed.fetch_add(1, Relaxed);
            super::statics::again();
            crate::info!("native: draws took the pipeline for any formats {} times because their own wasn't made yet", core().programs.plain.load(Relaxed));
        }
        Some("apart") => gnm::order::APART.store(match w.next() { Some("off") => 0, Some("all") => 2, _ => 1 }, Relaxed),
        // beside on|off, opens MASK, stays MASK: jobs the console runs on compute queues in the card's queue beside the first; which
        // of the frame's labels part the first queue's work, and whose jobs stay with the drawing (bit n: the label at +8 n).
        Some("beside") => match (w.next(), w.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())) {
            (Some("opens"), Some(m)) => super::calls::OPENS.store(m, Relaxed),
            (Some("stays"), Some(m)) => super::calls::STAYS.store(m, Relaxed),
            (Some("tell"), _) => gnm::tape::TELL.store(2, Relaxed),
            (how, _) => gnm::tape::BESIDE.store(how != Some("off"), Relaxed),
        },
        // stall wait|none: the console's command parser catching up counts as a full wait, as before 2026-12-23, or as nothing.
        Some("stall") => super::calls::STALLS.store(w.next() == Some("wait"), Relaxed),
        // arguments always|read: every wait on the card names draws' arguments, or only those with some read after them (default).
        Some("arguments") => gnm::tape::ALWAYS.store(w.next() == Some("always"), Relaxed),
        Some("settle") => gnm::textures::SETTLE_DRAWN.store(w.next() != Some("copy"), Relaxed),
        // gather each|one: the static world's culled sections turned into draws by a dispatch each, or all in one.
        Some("gather") => super::statics::EACH.store(w.next() == Some("each"), Relaxed),
        Some("without") => match w.next() {
            Some("decals") => super::decals::OFF.store(true, Relaxed),
            Some("empty") => super::statics::TRIAL.store(true, Relaxed),
            Some("indirect") => super::decals::DIRECT.store(true, Relaxed),
            _ => {
                super::decals::DIRECT.store(false, Relaxed);
                super::decals::OFF.store(false, Relaxed);
                super::statics::TRIAL.store(false, Relaxed);
            }
        },
        // window NAME: the window's own image as shown (the overlay on it), into window_NAME.png. `window waits`: how long the window takes to give an image it named.
        Some("window") => match w.next() {
            Some("waits") => super::showing::waits(),
            Some(p @ ("poorly" | "lose")) => super::showing::pretends(p == "lose"),
            Some("anew") => crate::window::resized("a test asks for it"),
            name => {
                if let Some(d) = crate::run_dir() {
                    *super::showing::WINDOW_SHOT.lock() = Some(d.join(format!("window_{}.png", name.unwrap_or("shot"))));
                }
            }
        },
        // preparing PERCENT: the first start's note.
        Some("preparing") => super::showing::PREPARING.store(w.next().and_then(|v| v.parse().ok()).unwrap_or(u32::MAX), Relaxed),
        // files: how many textures of files there are, and what their images take: without and with their streamed parts, and whole.
        Some("files") => {
            let (n, [own, parts, whole]) = core().textures.files();
            let (used, reserved) = core().g.memory_used();
            crate::info!("native: {n} files' textures: {} MiB of their own, {} MiB of loaded parts, whole they would take {} MiB; all video memory: {} MiB used, {} MiB taken", own >> 20, parts >> 20, whole >> 20, used >> 20, reserved >> 20);
            let m = core().g.video_memory_of().map(|b| b >> 20);
            crate::info!("native: of the card's own: {} MiB taken for what stays ({} used), {} for loaded parts ({} used), in {:?} blocks (now, at most); the system grants {:?} MiB, counts {:?}", m[0], m[1], m[2], m[3], core().g.blocks(), core().g.video_memory().map(|x| x[0] >> 20), core().g.video_memory().map(|x| x[1] >> 20));
            crate::info!("native: beside our own things the driver has {:?} MiB of the card", core().g.beside().map(|b| b >> 20));
            crate::info!("native: the processor's memory, MiB handed out and taken: {}", crate::falloc::holds());
            let m = core().g.pc_memory_of();
            crate::info!("native: the PC's memory for the card: {} MiB taken ({} used) for what goes there, {} ({}) for what comes back, {} blocks rest empty", m[0] >> 20, m[1] >> 20, m[2] >> 20, m[3] >> 20, m[4]);
            // (`files all`: the rest by kind and the largest of them. An image looked at several ways counts once.)
            if w.next() == Some("all") {
                let mut l: Vec<(u64, String, usize)> = Vec::new();
                core().textures.each(|_, t| {
                    let one = |i: &std::sync::Arc<gnm::gpu::Image>| (std::sync::Arc::as_ptr(i) as usize, i.bytes(), i.desc);
                    for (p, b, d) in [Some(one(&t.image)), t.beside.as_ref().map(one)].into_iter().flatten().filter(|_| t.use_ != gnm::textures::Use::File) {
                        if !l.iter().any(|x| x.2 == p) {
                            l.push((b, format!("{} {:?} {}x{}x{} {} levels {:?}", t.name, t.use_, d.width, d.height, d.depth * d.layers, d.mips, d.format), p));
                        }
                    }
                });
                l.sort_by_key(|x| std::cmp::Reverse(x.0));
                let sum: u64 = l.iter().map(|x| x.0).sum();
                crate::info!("native: {} other images: {} MiB; what isn't images: {} MiB", l.len(), sum >> 20, used.saturating_sub(sum + own + parts) >> 20);
                for x in l.iter().take(40) {
                    crate::info!("native:   {:7.1} MiB {}", x.0 as f64 / 1048576.0, x.1);
                }
                for (card, name) in [(true, "the card's"), (false, "the PC's")] {
                    crate::info!("native: {name} memory by who asked for it:");
                    core().g.who(card).iter().take(24).for_each(|(at, n, b)| crate::info!("native:   {:7.1} MiB in {n} by {at}", *b as f64 / 1048576.0));
                }
            }
        }
        // pool MIB (0: by the card), loads N (0: the game's): what the game's textures may take, and how many parts of them load at once (`pool`).
        Some("pool") => super::pool::CHOSEN.store(w.next().and_then(|v| v.parse().ok()).unwrap_or(0), Relaxed),
        Some("loads") => super::pool::LOADS.store(w.next().and_then(|v| v.parse().ok()).unwrap_or(0), Relaxed),
        // hud hud_size|menu_size|edge_distance|hud_width VALUE: as the PC menu's rows (`hud`).
        Some("hud") => super::hud::set(w.next().unwrap_or(""), w.next().unwrap_or("")),
        // hdr ten|linear|off: the window's pictures through HDR10 and back, or as linear light, 80 nits a unit (`showing::THROUGH`).
        Some("hdr") => {
            *super::showing::THROUGH.lock() = match w.next() {
                Some("ten") => Some(super::showing::Out::Hdr10),
                Some("linear") => Some(super::showing::Out::Linear),
                _ => None,
            }
        }
        // camera 0|1: its shakes, its dragging and its limits as the game has them, or by time (`camera`).
        // camera 0|1|distance PERCENT|pulls N (what moves the view by itself, N lines of it)
        Some("camera") => match w.next() {
            Some("distance") => super::camera::set_distance(w.next().and_then(|p| p.parse().ok()).unwrap_or(100)),
            Some("pulls") => super::camera::PULLS.store(w.next().and_then(|n| n.parse().ok()).unwrap_or(400), std::sync::atomic::Ordering::Relaxed),
            o => super::camera::MENDED.store(o != Some("0"), std::sync::atomic::Ordering::Relaxed),
        },
        // astray: which steps of the card write into memory whose copy is made anew from the processor's (`gnm::watch::astray`).
        // (With `SOTC_NATIVE_CHECK=1` also who made the buffer there.)
        Some("astray") => gnm::watch::strays().iter().for_each(|(a, l)| crate::info!("native: astray {l}; {}", super::buffers::whose(*a).unwrap_or_default())),
        // particles tell [N]: the buffers of the next N programs that move particles (`particles`); ways: how far they went in the next frame with pictures
        // behind it; stand|go: they stand still in pictures between, or go on.
        Some("particles") => match w.next() {
            Some("ways") => super::particles::ways(),
            Some(x @ ("stand" | "go")) => super::particles::STAND.store(x == "stand", Relaxed),
            _ => super::particles::tell(w.next().and_then(|v| v.parse().ok()).unwrap_or(24)),
        },
        // smear 0|1: a picture's blur as long as this one frame makes it, or as the last 1/30 s does (`camera`); smear mouse N: what the mouse turns blurred by at most N thousandths
        // of the picture's width (`hops`; 1000: as the engine has it).
        Some("smear") => match w.next() {
            Some("mouse") => super::hops::MOUSE.store(w.next().and_then(|v| v.parse().ok()).unwrap_or(5), std::sync::atomic::Ordering::Relaxed),
            n => super::camera::EVEN.store(n != Some("0"), std::sync::atomic::Ordering::Relaxed),
        },
        // hops 0|1: what hops in a single frame blurred as far as that frame alone says, or no farther than on the console (`hops`).
        Some("hops") => super::hops::ON.store(w.next() != Some("0"), std::sync::atomic::Ordering::Relaxed),
        // sync once|twice: what the processor writes while its pages are copied left for the next frame, or copied again (`memory::sync`).
        Some("sync") => match w.next() {
            Some("tell") => super::memory::tell_sync(),
            Some(x @ ("whole" | "pieces")) => super::memory::WHOLE.store(x == "whole", Relaxed),
            x => super::memory::TWICE.store(x != Some("once"), Relaxed),
        },
        // waves off|on: the water's waves in pictures between as the next frame has them, or on their way there (`waves`).
        Some("waves") => super::waves::OFF.store(w.next() == Some("off"), Relaxed),
        // fog 1|0: what the fog goes by, frame by frame (`fog`).
        Some("fog") => super::fog::TELL.store(w.next() != Some("0"), Relaxed),
        // water 1|0: the water's height at the camera, frame by frame (`water`).
        Some("shared") => super::shared::say(),
        // sounds N: the next N sounds the game begins, by name, and from where.
        Some("sounds") => super::sounds::TELL.store(w.next().and_then(|n| n.parse().ok()).unwrap_or(500), Relaxed),
        Some("tendrils") => match w.next() {
            Some("apart") => super::tendrils::MENDED.store(false, Relaxed),
            Some("mended") => super::tendrils::MENDED.store(true, Relaxed),
            n => super::tendrils::TELL.store(n != Some("0"), Relaxed),
        },
        Some("water") => super::water::TELL.store(w.next() != Some("0"), Relaxed),
        // lods 1|0|list|fade 0|1: which level of detail the models are drawn at, when that changes; all of them; the game's own fade from one to the next (`lods`).
        Some("lods") => match w.next() {
            Some("list") => super::lods::LIST.store(true, Relaxed),
            Some("fade") => super::lods::fade(w.next() != Some("0")),
            n => super::lods::TELL.store(n != Some("0"), Relaxed),
        },
        // patches 1|0: which patches of grass each frame uses, when that changes (`patches`).
        // stand MS: the next picture comes so much later (`showing::STAND`).
        Some("stand") => super::showing::STAND.store(w.next().and_then(|v| v.parse().ok()).unwrap_or(2000), Relaxed),
        // foliage PERCENT: how far grass and small plants reach, of the game's own; foliage shadows pro|ps4: how far they cast shadows.
        Some("foliage") => match w.next() {
            Some("shadows") => super::patches::set_shadows(w.next() == Some("pro")),
            p => super::patches::set_reach(p.and_then(|p| p.parse().ok()).unwrap_or(100)),
        },
        Some("patches") => match w.next() {
            Some("again") => super::patches::AGAIN.store(true, Relaxed),
            Some("where") => super::patches::WHERE.store(true, Relaxed),
            n => super::patches::TELL.store(n != Some("0"), Relaxed),
        },
        // angles 0|1: small turns as the game cuts them, or whole (`angles`).
        Some("angles") => super::angles::MENDED.store(w.next() != Some("0"), std::sync::atomic::Ordering::Relaxed),
        // pictures 1|0|cameras: the run's check of its own pictures (`watching`); every picture's camera into a file.
        Some("pictures") => match w.next() {
            Some("cameras") => super::watching::cameras(),
            n => super::watching::set(n != Some("0")),
        },
        // film NAME EVERY COUNT [PART]: pictures of every EVERY-th frame, PART times smaller, into film_NAME.raw (`film`).
        Some("film") => {
            let name = w.next().unwrap_or("f").to_string();
            let mut n = |d: u32| w.next().and_then(|v| v.parse().ok()).unwrap_or(d);
            let (every, count, part) = (n(1), n(60), n(3));
            super::film::start(&name, every, count, part);
        }
        // fetch ADDRESS [words]: the card's own memory there (arguments of indirect work, counters) as the next frame leaves it,
        // into the log; for what `peek` can't read.
        Some("fetch") => {
            let a = w.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0);
            let n = w.next().and_then(|v| v.parse().ok()).unwrap_or(16u32).clamp(1, 4 << 20);
            FETCH.lock().push((a, n));
        }
        // What the static world is made of.
        Some("statics") => super::statics::survey(),
        Some("world") => super::statics::world(),
        // rays shadows on|off, occlusion on|off, check on|off, reach METRES, many N, width DEGREES, far METRES (`native::rays`).
        Some("rays") => super::rays::control(&w.collect::<Vec<_>>()),
        // casters: what casts shadows in one frame, and whether rays could know it.
        Some("casters") => {
            gnm::casters::TELL.store(1, Relaxed);
            std::thread::spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(300));
                gnm::casters::TELL.store(0, Relaxed);
                gnm::casters::told().iter().for_each(|l| crate::info!("native: casters: {l}"));
            });
        }
        // Who makes the buffers that stay in the processor's memory.
        Some("makers") => super::buffers::makers(),
        // Who holds the memory the card sees: the engine's heaps, the makers of its buffers on the card. (Images: `files all`.)
        Some("memory") => {
            super::memory::whose();
            super::buffers::on_card();
        }
        // far: what of the processor's memory draws and dispatches lead the card to, by who allocated it (with SOTC_FAR=1).
        Some("far") => super::far::look(),
        _ => crate::warn!("native: look NAME [level] [layer] | list [NAME] | watch HASH [runs] [words] | trace | times"),
    }
}

static TIMES: AtomicU32 = AtomicU32::new(0);
/// Frames whose times are taken.
const TIMED: u32 = 8;

/// At a frame's end: times begun and ended with whole frames.
pub fn times(submission: u64) {
    match TIMES.load(Relaxed) {
        0 => {}
        1 => {
            gnm::trail::TIMING.store(true, Relaxed);
            TIMES.store(2, Relaxed);
        }
        n if n < 2 + TIMED => TIMES.store(n + 1, Relaxed),
        _ => {
            gnm::trail::TIMING.store(false, Relaxed);
            TIMES.store(0, Relaxed);
            core().g.wait(submission);
            let l = gnm::trail::take_times(core().g);
            let all: f64 = l.iter().map(|x| x.0).sum();
            let per = 1e-6 / TIMED as f64;
            let text: String = l.iter().map(|x| format!("{:9.4} ms {:5.1} %  {:6.1} times  {}\n", x.0 * per, x.0 / all * 100.0, x.1 as f32 / TIMED as f32, x.2)).collect();
            crate::info!("native: {} parts of a frame took the card {:.2} ms", l.len(), all * per);
            if let Some(d) = crate::run_dir() {
                std::fs::write(d.join("times.txt"), format!("{:9.4} ms in all\n{text}", all * per)).ok();
            }
        }
    }
}

/// Frames until the reasons for the order are taken.
static ORDER: AtomicU32 = AtomicU32::new(0);
/// At a frame's end: the reasons for the next frame's order, or those of this one written down.
pub fn order() {
    match ORDER.load(Relaxed) {
        0 => {}
        2 => {
            *gnm::order::WHY.lock() = Some(Default::default());
            ORDER.store(1, Relaxed);
        }
        1 => {
            ORDER.store(0, Relaxed);
            let l = gnm::order::WHY.lock().take().map(|l| l.into_inner()).unwrap_or_default();
            if let Some(d) = crate::run_dir() {
                std::fs::write(d.join("order.txt"), l.join("\n")).ok();
            }
            crate::info!("native: the order of {} runs of compute work in order.txt", l.len());
        }
        n => ORDER.store(n - 1, Relaxed),
    }
}

static WHOLE: AtomicU32 = AtomicU32::new(0);
/// How many frames `levels` takes.
static LEVELS: AtomicU32 = AtomicU32::new(4);
/// At a frame's end: times of frames as they ran, begun with a whole one.
pub fn whole(submission: u64) {
    match WHOLE.load(Relaxed) {
        0 => {}
        1 => {
            gnm::trail::WHOLE.store(LEVELS.load(Relaxed), Relaxed);
            WHOLE.store(2, Relaxed);
        }
        _ if gnm::trail::WHOLE.load(Relaxed) > 0 => {}
        _ => {
            WHOLE.store(0, Relaxed);
            core().g.wait(submission);
            // (`levels.txt`: what each part took. `levels_at.txt`: when each was over, both queues' in one order.)
            let (mut text, mut when) = (String::new(), String::new());
            for (i, f) in gnm::trail::take_whole(core().g).into_iter().enumerate() {
                let sum = |beside: bool| f.iter().filter(|x| x.2 == beside).map(|x| x.0).sum::<f64>() * 1e-6;
                let all = sum(false);
                crate::info!("native: the card took {all:.2} ms for frame {i}, {} parts; {:.2} ms in the queue beside", f.len(), sum(true));
                text += &format!("frame {i}: {all:.3} ms\n");
                when += &format!("frame {i}: {all:.3} ms\n");
                for (t, name, beside, _) in &f {
                    text += &format!("{:8.1} us  {}{name}\n", t * 1e-3, if *beside { "beside " } else { "" });
                }
                let mut f = f;
                f.sort_by(|a, b| a.3.total_cmp(&b.3));
                for (t, name, beside, at) in f {
                    when += &format!("{:8.1} {:8.1} us  {}{}\n", at * 1e-3, t * 1e-3, if beside { "                                        | " } else { "" }, name.chars().take(150).collect::<String>());
                }
            }
            if let Some(d) = crate::run_dir() {
                std::fs::write(d.join("levels_at.txt"), when).ok();
                std::fs::write(d.join("levels.txt"), text).ok();
            }
        }
    }
}

/// 1 asked for, 2 and more: frames on their way; how many are wanted, and from which moment of the scene's time on.
static TRACE: AtomicU32 = AtomicU32::new(0);
static FRAMES: AtomicU32 = AtomicU32::new(2);
/// (`trace keep`) from which size of a find on, and how many are still wanted.
static KEEP: AtomicU32 = AtomicU32::new(0);
static KEPT: AtomicU32 = AtomicU32::new(0);
/// The check found something so large in a picture.
pub fn found(picture: u64, by: f32) {
    if KEPT.load(Relaxed) == 0 || by < KEEP.load(Relaxed) as f32 {
        return;
    }
    KEPT.fetch_sub(1, Relaxed);
    let l = gnm::trail::take_trace(&core().space);
    if let Some(d) = crate::run_dir() {
        let f = d.join(format!("trace_{picture}.txt"));
        crate::info!("native: {} steps in {}: {:?}", l.len(), f.display(), std::fs::write(&f, l.join("\n")));
    }
}
/// Commands for a moment of the scene's time (`at`).
static AT: Mutex<Vec<(f64, String)>> = Mutex::new(Vec::new());
static FROM: AtomicU32 = AtomicU32::new(0);

/// At a frame's end: the list of steps, begun and ended with whole frames.
pub fn trace(submission: u64) {
    let time = super::watching::time();
    let due: Vec<String> = {
        let mut l = AT.lock();
        let (now, later) = std::mem::take(&mut *l).into_iter().partition(|x: &(f64, String)| x.0 <= time && time > 0.0);
        *l = later;
        now.into_iter().map(|x| x.1).collect()
    };
    due.iter().for_each(|c| {
        crate::info!("native: at {time:.4}: {c}");
        control(c)
    });
    if KEPT.load(Relaxed) > 0 && TRACE.load(Relaxed) == 0 {
        gnm::trail::traced(vec![gnm::trail::Step { what: format!("=== pictures up to {}: the frame of the scene's time {time:.4} is over", super::watching::number()), arguments: None }]);
        gnm::trail::keep_last(14);
    }
    match TRACE.load(Relaxed) {
        0 => {}
        1 if time < f32::from_bits(FROM.load(Relaxed)) as f64 => {}
        1 => {
            gnm::trail::TRACING.store(true, Relaxed);
            TRACE.store(2, Relaxed);
        }
        // (The lists of the next frame may have been begun before: two frames are written down.)
        n if n < 2 + FRAMES.load(Relaxed) => {
            gnm::trail::traced(vec![gnm::trail::Step { what: format!("=== the frame of the scene's time {time:.4} is over"), arguments: None }]);
            TRACE.fetch_add(1, Relaxed);
        }
        _ => {
            gnm::trail::TRACING.store(false, Relaxed);
            TRACE.store(0, Relaxed);
            core().g.wait(submission);
            let l = gnm::trail::take_trace(&core().space);
            if let Some(d) = crate::run_dir() {
                let f = d.join("trace.txt");
                match std::fs::write(&f, l.join("\n")) {
                    Ok(()) => crate::info!("native: {} steps in {}", l.len(), f.display()),
                    Err(e) => crate::warn!("native: {}: {e}", f.display()),
                }
            }
        }
    }
}

/// A picture on its way: the copy, what it is of.
pub struct Taken {
    b: Arc<Buffer>,
    w: u32,
    h: u32,
    format: Format,
    name: String,
}

/// Copies of what was asked for, to go behind the frame's lists.
/// Ranges of the card's memory asked for (`fetch`), and those copied this frame for the log.
static FETCH: Mutex<Vec<(u64, u32)>> = Mutex::new(Vec::new());
static FETCHED: Mutex<Vec<(u64, u32, Arc<Buffer>)>> = Mutex::new(Vec::new());

pub fn take(l: &mut Vec<Submission>) -> Vec<Taken> {
    super::patches::take(l);
    super::water::take(l);
    for (a, n) in std::mem::take(&mut *FETCH.lock()) {
        let Some((b, at)) = core().space.find(a) else {
            crate::warn!("native: fetch {a:#x}: no memory of the card's there");
            continue;
        };
        let bytes = (n as u64 * 4).min(b.size - at);
        let r = core().g.readback_buffer(bytes).and_then(|back| {
            let mut c = core().g.commands()?;
            c.buffers(Access::All, Access::CopyFrom);
            c.barriers();
            c.copy_buffer(b, at, &back, 0, bytes);
            c.buffers(Access::CopyTo, Access::All);
            Ok((c.finish(), back))
        });
        match r {
            Ok((s, back)) => {
                l.push(s);
                FETCHED.lock().push((a, (bytes / 4) as u32, Arc::new(back)));
            }
            Err(e) => crate::warn!("native: fetch {a:#x}: {e}"),
        }
    }
    let asked = std::mem::take(&mut *ASKED.lock());
    let mut out = vec![];
    for (name, level, layer) in asked {
        let mut found: Vec<Arc<Texture>> = vec![];
        core().textures.each(|i, t| {
            let slot = name.strip_prefix('#').and_then(|n| u32::from_str_radix(n.trim_start_matches("0x"), 16).ok());
            if (t.name.contains(&name) || name.parse() == Ok(i) || slot == Some(t.slots.first)) && !found.iter().any(|f| Arc::ptr_eq(&f.image, &t.image)) && found.len() < 8 {
                found.push(t.clone());
            }
        });
        if found.is_empty() {
            crate::warn!("native: no texture is called {name}");
        }
        for (k, t) in found.into_iter().enumerate() {
            match copy(&t, level, layer) {
                Ok((s, mut x)) => {
                    l.push(s);
                    x.name = format!("{}{}", t.name.replace([' ', '\'', '/'], "_"), if k > 0 { format!("_{k}") } else { String::new() });
                    out.push(x);
                }
                Err(e) => crate::warn!("native: {}: {e}", t.name),
            }
        }
    }
    out
}

fn copy(t: &Texture, level: u32, layer: u32) -> Result<(Submission, Taken), String> {
    let g = core().g;
    let d = t.image.desc;
    let (level, deep) = (level.min(d.mips - 1), d.depth > 1);
    let (w, h) = ((d.width >> level).max(1), (d.height >> level).max(1));
    let bytes = if t.is_depth() { 4 } else { d.format.bytes() };
    if d.format.is_block() {
        // (Compressed: the card unpacks it on the way into a plain image.)
        let (w2, h2) = (w.min(2048), h.min(2048));
        let i = g.image(&ImageDesc { kind: ImageKind::D2, format: Format::RGBA16F, width: w2, height: h2, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::SAMPLED, cube: false })?;
        let b = g.readback_buffer((w2 * h2 * 8) as u64)?;
        let mut c = g.commands()?;
        c.buffers(Access::All, Access::CopyFrom);
        c.image(&i, Access::Nothing, Access::CopyTo);
        c.barriers();
        c.blit(&t.image, &Region { mip: level, layer: layer.min(d.layers - 1), layers: 1, offset: [0; 3], size: [w, h, 1] }, &i, &Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [w2, h2, 1] }, true);
        c.image(&i, Access::CopyTo, Access::CopyFrom);
        c.barriers();
        c.copy_from_image(&i, &Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [w2, h2, 1] }, &b, 0, false);
        c.buffers(Access::CopyTo, Access::All);
        return Ok((c.finish(), Taken { b: Arc::new(b), w: w2, h: h2, format: Format::RGBA16F, name: String::new() }));
    }
    let b = g.readback_buffer((w * h * bytes) as u64)?;
    let mut c = g.commands()?;
    c.buffers(Access::All, Access::CopyFrom);
    c.barriers();
    let r = Region { mip: level, layer: if deep { 0 } else { layer.min(d.layers - 1) }, layers: 1, offset: [0, 0, if deep { layer.min(d.depth - 1) as i32 } else { 0 }], size: [w, h, 1] };
    c.copy_from_image(&t.image, &r, &b, 0, false);
    c.buffers(Access::CopyTo, Access::All);
    Ok((c.finish(), Taken { b: Arc::new(b), w, h, format: if t.is_depth() { Format(41) } else { t.format }, name: String::new() }))
}

fn half(v: u16) -> f32 {
    let (s, e, m) = ((v >> 15) as u32, (v >> 10 & 31) as u32, (v & 1023) as u32);
    let f = match (e, m) {
        (0, _) => m as f32 / 16_777_216.0,
        (31, 0) => f32::INFINITY,
        (31, _) => f32::NAN,
        _ => f32::from_bits((e + 112) << 23 | m << 13),
    };
    if s != 0 { -f } else { f }
}
/// A float of 11 or 10 bits.
fn small(v: u32, m: u32) -> f32 {
    half(((v >> m & 31) << 10 | (v & ((1 << m) - 1)) << (10 - m)) as u16)
}

/// Writes the pictures once the card has done the submission: `<name>.png`, and a line with the least and largest number.
pub fn save(l: Vec<Taken>, submission: u64) {
    super::patches::handed(submission);
    super::water::handed(submission);
    let fetched = std::mem::take(&mut *FETCHED.lock());
    if !fetched.is_empty() {
        std::thread::spawn(move || {
            if submission == 0 || !core().g.wait(submission) {
                return;
            }
            for (a, n, b) in fetched {
                // SAFETY: the card is done with the buffer: n words.
                let w = unsafe { std::slice::from_raw_parts(b.ptr() as *const u32, n as usize) };
                // (More than one reads in a log: into a file of the run's folder.)
                if n > 4096 {
                    let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                    if let Some(d) = crate::run_dir() {
                        let f = d.join(format!("fetch_{a:x}.bin"));
                        crate::info!("native: fetch {a:#x}: {n} words in {} ({:?})", f.display(), std::fs::write(&f, bytes).err());
                    }
                    continue;
                }
                for (i, c) in w.chunks(8).enumerate() {
                    crate::info!("native: fetch {:#x}: {c:08x?}", a + i as u64 * 32);
                }
            }
        });
    }
    if l.is_empty() {
        return;
    }
    std::thread::spawn(move || {
        if submission == 0 || !core().g.wait(submission) {
            return;
        }
        write(l);
    });
}

/// `before HASH NAME`: a target as the next draw with that pixel program finds it, as `before_NAME.png` (a few seconds later).
fn before(program: &str, name: &str) {
    let mut found = None;
    core().textures.each(|_, t| {
        if found.is_none() && t.name.contains(name) && !t.image.desc.format.is_block() && t.image.desc.depth == 1 {
            found = Some(t.clone());
        }
    });
    let Some(t) = found else { return crate::warn!("native: no texture is called {name}") };
    let d = t.image.desc;
    let bytes = if t.is_depth() { 4 } else { d.format.bytes() };
    let b = match core().g.readback_buffer((d.width * d.height * bytes) as u64) {
        Ok(b) => Arc::new(b),
        Err(e) => return crate::warn!("native: {e}"),
    };
    let taken = Taken { b: b.clone(), w: d.width, h: d.height, format: if t.is_depth() { Format(41) } else { t.format }, name: format!("before_{}", t.name.replace([' ', '\'', '/'], "_")) };
    let image = t.clone();
    gnm::watch::before(
        program,
        Box::new(move |c: &mut gnm::gpu::Commands| {
            c.buffers(Access::All, Access::CopyFrom);
            c.barriers();
            let r = Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [d.width, d.height, 1] };
            c.copy_from_image(&image.image, &r, &b, 0, false);
            c.buffers(Access::CopyTo, Access::All);
            c.barriers();
        }),
    );
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(3));
        write(vec![taken]);
    });
}

fn write(l: Vec<Taken>) {
    let Some(dir) = crate::run_dir() else { return };
    {
        for t in l {
            let n = (t.w * t.h) as usize;
            let per = t.format.bytes() as usize;
            if t.format.is_block() || n == 0 {
                crate::warn!("native: {}: no pictures of compressed textures yet", t.name);
                continue;
            }
            // SAFETY: the card is done with the buffer.
            let s = unsafe { std::slice::from_raw_parts(t.b.ptr(), n * per) };
            let mut px: Vec<[f32; 4]> = Vec::with_capacity(n);
            for p in s.chunks_exact(per) {
                let u16_at = |i: usize| u16::from_le_bytes([p[2 * i], p[2 * i + 1]]);
                let u32_at = |i: usize| u32::from_le_bytes([p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]]);
                px.push(match t.format.0 {
                    9 | 10 => [half(u16_at(0)), half(u16_at(1)), half(u16_at(2)), half(u16_at(3))],
                    11 => std::array::from_fn(|i| u16_at(i) as f32 / 65535.0),
                    2 => std::array::from_fn(|i| f32::from_bits(u32_at(i))),
                    16 => [f32::from_bits(u32_at(0)), f32::from_bits(u32_at(1)), 0.0, 1.0],
                    34 => [half(u16_at(0)), half(u16_at(1)), 0.0, 1.0],
                    41 => [f32::from_bits(u32_at(0)); 4],
                    54 => [half(u16_at(0)); 4],
                    24 => {
                        let v = u32_at(0);
                        [(v & 1023) as f32 / 1023.0, (v >> 10 & 1023) as f32 / 1023.0, (v >> 20 & 1023) as f32 / 1023.0, (v >> 30) as f32 / 3.0]
                    }
                    26 => {
                        let v = u32_at(0);
                        [small(v & 0x7FF, 6), small(v >> 11 & 0x7FF, 6), small(v >> 22, 5), 1.0]
                    }
                    _ => match per {
                        1 => [p[0] as f32 / 255.0; 4],
                        2 => [p[0] as f32 / 255.0, p[1] as f32 / 255.0, 0.0, 1.0],
                        _ => std::array::from_fn(|i| p[i] as f32 / 255.0),
                    },
                });
            }
            let one = matches!(t.format.0, 41 | 54);
            let (mut lo, mut hi, mut bad, mut sum) = ([f32::MAX; 4], [f32::MIN; 4], 0, [0f64; 4]);
            for p in &px {
                if p.iter().any(|v| !v.is_finite()) {
                    bad += 1;
                    continue;
                }
                for i in 0..4 {
                    (lo[i], hi[i]) = (lo[i].min(p[i]), hi[i].max(p[i]));
                    sum[i] += p[i] as f64;
                }
            }
            crate::info!("native: {} {}x{} {:?}: least {lo:?}, largest {hi:?}, mean {:?}, {bad} not numbers", t.name, t.w, t.h, t.format, sum.map(|s| (s / n as f64) as f32));
            let mut out = Vec::with_capacity(n * 4);
            for p in &px {
                for i in 0..3 {
                    // (One number: from the least to the largest; colours: by a curve that keeps bright ones apart.)
                    let v = if one { (p[0] - lo[0]) / (hi[0] - lo[0]).max(1e-9) } else if matches!(t.format.0, 2 | 9 | 10 | 16 | 26 | 34) { (p[i].max(0.0) / (1.0 + p[i].max(0.0) * 0.3)).powf(1.0 / 2.2) } else { p[i] };
                    out.push((v.clamp(0.0, 1.0) * 255.0) as u8);
                }
                out.push(255);
            }
            // (And the texels as they are, rows packed: integer targets, which the picture can't show, compared with the old
            // renderer's `dumpraw`.)
            let _ = std::fs::write(dir.join(format!("look_{}.bin", t.name)), s);
            let f = dir.join(format!("look_{}.png", t.name));
            match std::fs::write(&f, crate::png::png(t.w, t.h, &out)) {
                Ok(()) => crate::info!("native: written {}", f.display()),
                Err(e) => crate::warn!("native: {}: {e}", f.display()),
            }
        }
    }
}
