//! `sotc --compile-bench <shaders dir> [--min-insts N] [--limit N] [--only
//! <name,..>] [--ab <tune>=<a>,<b>] [--out DIR]`: the driver's compile times
//! of the compute programs a run dumped (`<run>\shaders\cs_<addr>.bin`),
//! each translated two ways -- the tune set to a, then b (default
//! `reg_cache=0,1`) -- and salted (`Spec::salt`, one value per bench) so no
//! cache, ours or the driver's, answers: translation changes measured on
//! cold compiles, offline. Programs translating the same both ways are
//! timed once (the cold compile of the two; `--ab reg_cache=1,1` times every
//! program once: a survey of where compile time goes, the slowest listed). The specialization is a stand-in (64-lane workgroups, typical
//! RSRC2, 4-component float buffers, 2D float images): modules of the run's
//! code shapes, not byte-identical to its translations. `--out DIR` also
//! writes the b translations there (for `spvval`).

use ash::vk;
use gcn::analysis::ResKind;
use gcn::translate::{self, BindingKind, ImageDim, MrtSpec, NumClass, ResSpec, Spec, Stage, TessSpec};

struct Row {
    name: String,
    insts: usize,
    /// (SPIR-V words, compile ms) with the tune's values a and b.
    off: (usize, f64),
    on: (usize, f64),
}

fn spec(plan: &gcn::analysis::Plan, salt: u32) -> Spec {
    let c = crate::gpu::vk::ctx();
    let t = |i| crate::tune::get(i);
    Spec {
        stage: Stage::Compute,
        user_sgprs: 16,
        vs_vgpr_comp_cnt: 0,
        vs_step_rates: [1, 1],
        vs_out_cntl: 0,
        denorm_flush32: c.denorm_flush32 && t(crate::tune::FTZ) != 0,
        debug_pos_store: false,
        loop_mark: 0,
        debug_vs_instanced: false,
        tess: TessSpec::default(),
        ps_input_addr: 0,
        ps_inputs: Vec::new(),
        barycentric: false,
        pos_w_clip: false,
        wave_mode: t(crate::tune::WAVE_MODE).clamp(0, 2) as u8,
        wave_ballot: t(crate::tune::WAVE_BALLOT) != 0,
        subgroup_size: c.subgroup_size,
        max_reconverge: c.max_reconverge && t(crate::tune::RECONVERGE) != 0,
        early_tests: false,
        mrt: [MrtSpec::default(); 8],
        cs_local_size: [64, 1, 1],
        // TGID x/y/z enabled, three thread id components, 32 KiB of LDS.
        cs_rsrc2: (1 << 7) | (1 << 8) | (1 << 9) | (2 << 11) | (64 << 15),
        resources: plan
            .resources
            .iter()
            .map(|r| match r.kind {
                ResKind::Buffer => ResSpec::Buffer { dfmt: 14, nfmt: 7, dst_sel: 0xFAC },
                ResKind::Image => ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float },
                ResKind::Sampler => ResSpec::Sampler,
            })
            .collect(),
        buffer_strides: plan.resources.iter().map(|r| if r.kind == ResKind::Buffer { 16 } else { 0 }).collect(),
        binding_base: 0,
        debug_capture: Vec::new(),
        debug_invert: Vec::new(),
        wave_mbcnt: t(crate::tune::WAVE_MBCNT) != 0,
        structured: t(crate::tune::STRUCTURED) != 0,
        lds_lockstep: t(crate::tune::LDS_LOCKSTEP) != 0,
        page_marks: t(crate::tune::PAGE_MARKS).clamp(0, 3) as u8,
        salt,
        wave_loops: t(crate::tune::WAVE_LOOPS) != 0,
        reg_cache: t(crate::tune::REG_CACHE) != 0,
        gpu_data_loads: false,
        uniform_lanes: t(crate::tune::UNIFORM_LANES) != 0,
        sgpr_stride: 0,
        uv_remap: None,
        store_changed: false,
        lod_bias: 0,
    }
}

/// Creates (and destroys) the compute pipeline of `out` without a pipeline
/// cache; returns the vkCreateComputePipelines time in ms.
fn compile(out: &translate::Output) -> Result<f64, String> {
    let c = crate::gpu::vk::ctx();
    let bindings: Vec<vk::DescriptorSetLayoutBinding> = out
        .bindings
        .iter()
        .map(|b| {
            let ty = match b.kind {
                BindingKind::Image(_) => vk::DescriptorType::SAMPLED_IMAGE,
                BindingKind::StorageImage(_) => vk::DescriptorType::STORAGE_IMAGE,
                BindingKind::Sampler(_) => vk::DescriptorType::SAMPLER,
                _ => vk::DescriptorType::STORAGE_BUFFER,
            };
            vk::DescriptorSetLayoutBinding::default().binding(b.binding).descriptor_type(ty).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    unsafe {
        let set_layout = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).map_err(|e| format!("set layout: {e}"))?;
        let layouts = [set_layout];
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts), None).map_err(|e| format!("pipeline layout: {e}"))?;
        let module = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&out.spirv), None).map_err(|e| format!("shader module: {e}"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout).flags(vk::PipelineCreateFlags::DISPATCH_BASE);
        let t0 = std::time::Instant::now();
        let made = c.device.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if let Ok(p) = &made {
            c.device.destroy_pipeline(p[0], None);
        }
        c.device.destroy_shader_module(module, None);
        c.device.destroy_pipeline_layout(layout, None);
        c.device.destroy_descriptor_set_layout(set_layout, None);
        made.map_err(|(_, e)| format!("vkCreateComputePipelines: {e}"))?;
        Ok(ms)
    }
}

pub fn run(args: &[String]) -> i32 {
    let mut dir = None;
    let (mut min_insts, mut limit, mut out_dir) = (0usize, usize::MAX, None);
    let (mut ab, mut only) = ("reg_cache=0,1".to_string(), Vec::<String>::new());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--min-insts" => min_insts = it.next().and_then(|v| v.parse().ok()).unwrap_or(0),
            "--limit" => limit = it.next().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX),
            "--out" => out_dir = it.next().map(std::path::PathBuf::from),
            "--ab" => ab = it.next().cloned().unwrap_or_default(),
            "--only" => only = it.next().map(|v| v.split(',').map(|s| s.to_string()).collect()).unwrap_or_default(),
            other => dir = Some(std::path::PathBuf::from(other)),
        }
    }
    let usage = "usage: sotc --compile-bench <shaders dir> [--min-insts N] [--limit N] [--only <name,..>] [--ab <tune>=<a>,<b>] [--out DIR]";
    let Some(dir) = dir else {
        eprintln!("{usage}");
        return 2;
    };
    let Some((tune, (va, vb))) = ab.split_once('=').and_then(|(n, v)| Some((n.to_string(), v.split_once(',')?))) else {
        eprintln!("{usage}");
        return 2;
    };
    let (va, vb) = (va.to_string(), vb.to_string());
    for v in [&va, &vb] {
        if let Err(e) = crate::tune::set(&tune, v) {
            eprintln!("--ab: {e}");
            return 2;
        }
    }
    if let Err(e) = crate::gpu::vk::init() {
        eprintln!("Vulkan: {e}");
        return 3;
    }
    if let Some(o) = &out_dir {
        let _ = std::fs::create_dir_all(o);
    }
    let salt = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos() | 1).unwrap_or(1);
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).collect::<Vec<_>>())
        .unwrap_or_default()
        .into_iter()
        .filter(|p: &std::path::PathBuf| p.extension().is_some_and(|x| x == "bin") && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("cs_")))
        .collect();
    files.sort();
    println!("compile bench: {} compute programs in {}, {tune} {va} -> {vb}, salt {salt:#x}", files.len(), dir.display());
    let mut rows: Vec<Row> = Vec::new();
    // (Programs the same both ways: name, instructions, words, cold ms.)
    let mut same: Vec<(String, usize, usize, f64)> = Vec::new();
    for path in files {
        if rows.len() >= limit {
            break;
        }
        let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        if !only.is_empty() && !only.iter().any(|o| name.contains(o.as_str())) {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap_or_default();
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let Ok(code) = gcn::decode_program(&words) else { continue };
        if code.len() < min_insts {
            continue;
        }
        let addr = u64::from_str_radix(name.trim_start_matches("cs_"), 16).unwrap_or(0);
        let plan = gcn::analysis::analyze(&code, 16, addr);
        if !plan.errors.is_empty() {
            continue;
        }
        // (Alternating which variant compiles first: drift in the host's
        // clock between the two compiles averages out.)
        let order = if rows.len() % 2 == 0 { [false, true] } else { [true, false] };
        let mut res = [(0usize, 0f64); 2];
        let mut spv: [Vec<u32>; 2] = Default::default();
        let mut failed = None;
        for rc in order {
            let _ = crate::tune::set(&tune, if rc { &vb } else { &va });
            match translate::translate(&code, &plan, &spec(&plan, salt)).and_then(|o| {
                if rc {
                    if let Some(d) = &out_dir {
                        let b: Vec<u8> = o.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                        let _ = std::fs::write(d.join(format!("{name}.spv")), b);
                    }
                }
                let r = compile(&o).map(|ms| (o.spirv.len(), ms));
                spv[rc as usize] = o.spirv;
                r
            }) {
                Ok(r) => res[rc as usize] = r,
                Err(e) => failed = Some(e),
            }
        }
        if let Some(e) = failed {
            println!("{name}: skipped ({e})");
            continue;
        }
        if spv[0] == spv[1] {
            // (The second compile of an identical module is a cache hit.)
            let ms = res[0].1.max(res[1].1);
            println!("{name} {} insts: {} words, the same module both ways, {ms:.0} ms", code.len(), res[0].0);
            same.push((name, code.len(), res[0].0, ms));
            continue;
        }
        let r = Row { name, insts: code.len(), off: res[0], on: res[1] };
        println!("{} {} insts: {} -> {} words, {:.0} -> {:.0} ms", r.name, r.insts, r.off.0, r.on.0, r.off.1, r.on.1);
        rows.push(r);
    }
    if !same.is_empty() {
        let total: f64 = same.iter().map(|s| s.3).sum();
        println!("{} programs the same both ways: {} words, compile {:.1} s (cold, once each); the slowest:", same.len(), same.iter().map(|s| s.2).sum::<usize>(), total / 1e3);
        same.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap());
        for s in same.iter().take(12) {
            println!("  {} {} insts, {} words: {:.0} ms ({:.1}%)", s.0, s.1, s.2, s.3, s.3 * 100.0 / total.max(1e-9));
        }
    }
    let (wo, wn): (usize, usize) = (rows.iter().map(|r| r.off.0).sum(), rows.iter().map(|r| r.on.0).sum());
    let (mo, mn): (f64, f64) = (rows.iter().map(|r| r.off.1).sum(), rows.iter().map(|r| r.on.1).sum());
    let mut ratios: Vec<f64> = rows.iter().filter(|r| r.off.1 > 0.0).map(|r| r.on.1 / r.off.1).collect();
    ratios.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = ratios.get(ratios.len() / 2).copied().unwrap_or(f64::NAN);
    println!(
        "{} programs: SPIR-V {} -> {} words ({:.2}x), compile {:.1} -> {:.1} s ({:.2}x; per program median {:.2}x)",
        rows.len(),
        wo,
        wn,
        wn as f64 / wo.max(1) as f64,
        mo / 1e3,
        mn / 1e3,
        mn / mo.max(1e-9),
        median
    );
    0
}
