//! `sotc --gpu-selftest`: translated GCN programs run on the device and
//! their results checked. Now: the page marking of buffer stores
//! (`Spec::page_marks`). 64-lane programs store at byte offsets they read
//! from a pattern buffer (a lane whose offset is all ones sits the store
//! out: `v_cmpx`, then EXEC restored, as the title's store-heavy kernels do);
//! each mode's marks (`DirtyBits`: a bitmap, or for mode 3 a word per page)
//! are compared with the pages the pattern writes: every mode must mark
//! exactly those.

use ash::vk;
use gcn::translate::{self, BindingKind, MrtSpec, ResSpec, Spec, Stage, TessSpec};

const LANES: u32 = 64;
/// Size of the written binding (4 MiB) and its offset in its first page.
const TARGET_BYTES: u32 = 1024 * 4096;
const HEAD: u32 = 0x340;
/// The pattern's "no store" offset.
const SKIP: u32 = u32::MAX;

/// The programs. Both start with v_lshlrev_b32 v1, 2, v0 (v1: the lane's
/// pattern offset) and end with s_endpgm. `Dwords`, per store k:
/// buffer_load_dword v2, v1, s[4:7], 0 offen offset:k*256; s_waitcnt
/// vmcnt(0); s_mov_b64 s[10:11], exec; v_cmpx_ne_u32 vcc, -1, v2;
/// buffer_store_dword v0, v2, s[0:3], 0 offen; s_mov_b64 exec, s[10:11].
/// `Pairs`: buffer_load_dword v2 as above; buffer_store_dwordx2 v[0:1], v2,
/// s[0:3], 0 offen (8 bytes: two pages where they straddle a boundary).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Prog {
    Dwords,
    Pairs,
}

impl Prog {
    fn stores(self) -> u32 {
        if self == Prog::Dwords { 6 } else { 1 }
    }
    fn words(self) -> Vec<u32> {
        let mut w = vec![0x3402_0082];
        match self {
            Prog::Dwords => {
                for k in 0..self.stores() {
                    w.extend([0xE030_1000 | (k * 256), 0x8001_0201, 0xBF8C_0F70, 0xBE8A_047E, 0x7DAA_04C1, 0xE070_1000, 0x8000_0002, 0xBEFE_040A]);
                }
            }
            Prog::Pairs => w.extend([0xE030_1000, 0x8001_0201, 0xBF8C_0F70, 0xE074_1000, 0x8000_0002]),
        }
        w.push(0xBF81_0000);
        w
    }
    /// The decoded names of the first instructions (the encodings checked).
    fn names(self) -> &'static [&'static str] {
        match self {
            Prog::Dwords => &["v_lshlrev_b32", "buffer_load_dword", "s_waitcnt", "s_mov_b64", "v_cmpx_ne_u32", "buffer_store_dword", "s_mov_b64", "buffer_load_dword"],
            Prog::Pairs => &["v_lshlrev_b32", "buffer_load_dword", "s_waitcnt", "buffer_store_dwordx2", "s_endpgm"],
        }
    }
    /// The dwords a lane's store writes from its offset: v0 (the lane), and
    /// for pairs v1 (lane * 4).
    fn data(self, lane: u32) -> Vec<u32> {
        if self == Prog::Dwords { vec![lane] } else { vec![lane, lane * 4] }
    }
}

/// A pattern: per store and lane, the byte offset written (or `SKIP`).
struct Pattern {
    name: &'static str,
    prog: Prog,
    offsets: Vec<u32>,
}

fn patterns() -> Vec<Pattern> {
    let pat = |f: &dyn Fn(u32, u32) -> u32| -> Vec<u32> { (0..Prog::Dwords.stores()).flat_map(|k| (0..LANES).map(move |i| (k, i))).map(|(k, i)| f(k, i)).collect() };
    let page = |p: u32| p * 4096;
    let pairs = |f: &dyn Fn(u32) -> u32| -> Vec<u32> { (0..LANES).map(f).collect() };
    vec![
        // One contiguous array (stores of a wave sharing pages).
        Pattern { prog: Prog::Dwords, name: "linear", offsets: pat(&|k, i| (k * LANES + i) * 4) },
        // Each lane its own page run, across a page boundary.
        Pattern { prog: Prog::Dwords, name: "lane runs", offsets: pat(&|k, i| page(3 + i * 9) + k * 1024 + i * 4 % 1024) },
        // A counter stored at the start, the list far behind it: mode 2 marks
        // the pages between (the title's counters are atomics, marked at
        // once).
        Pattern { prog: Prog::Dwords, name: "counter + list", offsets: pat(&|k, i| if k == 0 { 0 } else { page(600) + ((k - 1) * LANES + i) * 4 }) },
        // Lanes sitting stores out (every third lane on odd stores; lane 63
        // always).
        Pattern {
            prog: Prog::Dwords,
            name: "inactive lanes",
            offsets: pat(&|k, i| if i == 63 || (k % 2 == 1 && i % 3 == 0) { SKIP } else { page(40 + k) + i * 4 }),
        },
        // Each store a page below the previous one.
        Pattern { prog: Prog::Dwords, name: "backwards", offsets: pat(&|k, i| page(500 - k) + i * 4) },
        // Far apart pages per lane: mode 2 marks the range between them.
        Pattern { prog: Prog::Dwords, name: "scattered", offsets: pat(&|k, i| page((i * 37 + k * 211) % 1000) + i * 4) },
        // 8-byte stores across a page boundary (4 bytes short of one), and
        // within a page.
        Pattern { prog: Prog::Pairs, name: "pairs across", offsets: pairs(&|i| page(10 + 2 * i) + 4092 - HEAD) },
        Pattern { prog: Prog::Pairs, name: "pairs within", offsets: pairs(&|i| page(10 + 2 * i) + 64) },
    ]
}

struct Gpu {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}

struct HostBuf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    size: u64,
}

impl HostBuf {
    fn new(size: u64) -> Result<HostBuf, String> {
        let (buf, mem, ptr) = crate::gpu::vk::ctx().host_buffer(size, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        unsafe { std::ptr::write_bytes(ptr, 0, size as usize) };
        Ok(HostBuf { buf, mem, ptr, size })
    }
    fn words(&self) -> &mut [u32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u32, (self.size / 4) as usize) }
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        let d = &crate::gpu::vk::ctx().device;
        unsafe {
            d.unmap_memory(self.mem);
            d.destroy_buffer(self.buf, None);
            d.free_memory(self.mem, None);
        }
    }
}

fn spec(plan: &gcn::analysis::Plan, page_marks: u8) -> Spec {
    let c = crate::gpu::vk::ctx();
    Spec {
        stage: Stage::Compute,
        user_sgprs: 8,
        vs_vgpr_comp_cnt: 0,
        vs_step_rates: [1, 1],
        vs_out_cntl: 0,
        denorm_flush32: false,
        debug_pos_store: false,
        loop_mark: 0,
        debug_vs_instanced: false,
        tess: TessSpec::default(),
        ps_input_addr: 0,
        ps_inputs: Vec::new(),
        barycentric: false,
        pos_w_clip: false,
        wave_mode: 0,
        wave_ballot: false,
        subgroup_size: c.subgroup_size,
        max_reconverge: c.max_reconverge,
        early_tests: false,
        mrt: [MrtSpec::default(); 8],
        cs_local_size: [LANES, 1, 1],
        cs_rsrc2: 0,
        resources: plan.resources.iter().map(|_| ResSpec::Buffer { dfmt: 4, nfmt: 4, dst_sel: 0xFAC }).collect(),
        buffer_strides: plan.resources.iter().map(|_| 4).collect(),
        binding_base: 0,
        debug_capture: Vec::new(),
        debug_invert: Vec::new(),
        wave_mbcnt: true,
        structured: true,
        lds_lockstep: true,
        page_marks,
        salt: 0,
        wave_loops: false,
        reg_cache: true,
        gpu_data_loads: false,
        uniform_lanes: true,
        sgpr_stride: 0,
        uv_remap: None,
        store_changed: false,
        lod_bias: 0,
    }
}

/// Buffer atomics on `target` (`importtest`: imported host memory): each
/// of 64 lanes adds its lane index to dword `lane` (v_lshlrev_b32 v1, 2, v0;
/// buffer_atomic_add v0, v1, s[0:3], 0 offen -- Sea Islands opcode 50),
/// `rounds` dispatches of `groups` workgroups in one command buffer: every
/// dword ends `groups * rounds * lane` above where it began.
pub fn atomics_on(target: vk::Buffer, size: u64, rounds: u32, groups: u32) -> Result<(), String> {
    let c = crate::gpu::vk::ctx();
    let words = [0x3402_0082u32, 0xE0C8_1000, 0x8000_0001, 0xBF81_0000];
    let code = gcn::decode_program(&words).map_err(|e| format!("decode: {e:?}"))?;
    let names: Vec<String> = code.iter().map(|i| i.name().to_string()).collect();
    if names.get(1).map(String::as_str) != Some("buffer_atomic_add") {
        return Err(format!("program decodes as {names:?}"));
    }
    let plan = gcn::analysis::analyze(&code, 8, 0);
    if !plan.errors.is_empty() || plan.resources.len() != 1 {
        return Err(format!("plan: {} resources, errors {:?}", plan.resources.len(), plan.errors));
    }
    let out = translate::translate(&code, &plan, &spec(&plan, 3))?;
    let pages = (size as u32).div_ceil(4096);
    let bits = HostBuf::new((pages as u64 + 16) * 4)?;
    let info = HostBuf::new(12 + 16)?;
    info.words()[0..3].copy_from_slice(&[0, 0, pages - 1]);
    let sgprs = HostBuf::new(256)?;
    sgprs.words()[0..4].copy_from_slice(&[0u32, 0, size as u32, 0x24FAC]);
    let mut bufs: Vec<(u32, vk::Buffer, u64)> = Vec::new();
    for b in &out.bindings {
        let (buf, sz) = match b.kind {
            BindingKind::SgprData => (sgprs.buf, sgprs.size),
            BindingKind::Buffer(_) => (target, size),
            BindingKind::DirtyInfo => (info.buf, info.size),
            BindingKind::DirtyBits => (bits.buf, bits.size),
            ref k => return Err(format!("unexpected binding {k:?}")),
        };
        bufs.push((b.binding, buf, sz));
    }
    unsafe {
        let lb: Vec<vk::DescriptorSetLayoutBinding> = bufs.iter().map(|&(n, _, _)| vk::DescriptorSetLayoutBinding::default().binding(n).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
        let set_layout = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&lb), None).map_err(|e| format!("set layout: {e}"))?;
        let layouts = [set_layout];
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts), None).map_err(|e| format!("pipeline layout: {e}"))?;
        let module = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&out.spirv), None).map_err(|e| format!("shader module: {e}"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipe = c.device.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).map_err(|(_, e)| format!("pipeline: {e}"))?[0];
        let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: bufs.len() as u32 }];
        let dpool = c.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(|e| format!("descriptor pool: {e}"))?;
        let set = c.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&layouts)).map_err(|e| format!("descriptor set: {e}"))?[0];
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs.iter().map(|&(_, b, s)| [vk::DescriptorBufferInfo { buffer: b, offset: 0, range: s }]).collect();
        let writes: Vec<vk::WriteDescriptorSet> = bufs.iter().zip(&infos).map(|(&(n, _, _), i)| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(n).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(i)).collect();
        c.device.update_descriptor_sets(&writes, &[]);
        let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).map_err(|e| format!("command pool: {e}"))?;
        let cmd = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(|e| format!("command buffer: {e}"))?[0];
        let fence = c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("fence: {e}"))?;
        c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| format!("begin: {e}"))?;
        c.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
        c.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
        let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::HOST_READ);
        for _ in 0..rounds {
            c.device.cmd_dispatch(cmd, groups, 1, 1);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[mb], &[], &[]);
        }
        c.device.end_command_buffer(cmd).map_err(|e| format!("end: {e}"))?;
        let t0 = std::time::Instant::now();
        c.submit(cmd, &[], &[], fence)?;
        let r = c.device.wait_for_fences(&[fence], true, 10_000_000_000).map_err(|e| format!("wait after {} ms: {e}", t0.elapsed().as_millis()));
        println!("atomics: {rounds} x {groups} workgroups on the target: {} ms", t0.elapsed().as_millis());
        c.device.destroy_fence(fence, None);
        c.device.destroy_command_pool(pool, None);
        c.device.destroy_descriptor_pool(dpool, None);
        c.device.destroy_pipeline(pipe, None);
        c.device.destroy_shader_module(module, None);
        c.device.destroy_pipeline_layout(layout, None);
        c.device.destroy_descriptor_set_layout(set_layout, None);
        r?;
    }
    Ok(())
}

/// Runs the program over `offsets` with page marking `mode`; returns the
/// written buffer's page bitmap and its contents.
fn run(gpu: &Gpu, code: &[gcn::Inst], plan: &gcn::analysis::Plan, mode: u8, offsets: &[u32]) -> Result<(Vec<u32>, Vec<u32>), String> {
    let c = crate::gpu::vk::ctx();
    let out = translate::translate(code, plan, &spec(plan, mode))?;
    let target_res = plan.resources.iter().position(|r| r.written).ok_or("no written resource")?;
    // (Mode 3: a word per page instead of a bit.)
    let pages = (HEAD + TARGET_BYTES).div_ceil(4096);
    let words = if mode == 3 { pages } else { pages.div_ceil(32) };
    let target = HostBuf::new(TARGET_BYTES as u64)?;
    let pattern = HostBuf::new(offsets.len() as u64 * 4)?;
    pattern.words().copy_from_slice(offsets);
    // (The bitmap, then a sink dword for resources without one.)
    let bits = HostBuf::new((words as u64 + 16) * 4)?;
    let info = HostBuf::new(plan.resources.len() as u64 * 12 + 16)?;
    for (r, d) in info.words().chunks_exact_mut(3).enumerate().take(plan.resources.len()) {
        d.copy_from_slice(&if r == target_res { [0, HEAD, words - 1] } else { [words, 0, 0] });
    }
    // SGPR data: the two V#s (s[0:3] the written buffer, s[4:7] the
    // pattern), zero biases after them.
    let sgprs = HostBuf::new(256)?;
    let vsharp = |bytes: u32| [0u32, 0, bytes, 0x24FAC];
    sgprs.words()[0..4].copy_from_slice(&vsharp(TARGET_BYTES));
    sgprs.words()[4..8].copy_from_slice(&vsharp(offsets.len() as u32 * 4));
    let mut bufs: Vec<(u32, vk::Buffer, u64)> = Vec::new();
    for b in &out.bindings {
        let (buf, size) = match b.kind {
            BindingKind::SgprData => (sgprs.buf, sgprs.size),
            BindingKind::Buffer(i) if i == target_res => (target.buf, target.size),
            BindingKind::Buffer(_) => (pattern.buf, pattern.size),
            BindingKind::DirtyInfo => (info.buf, info.size),
            BindingKind::DirtyBits => (bits.buf, bits.size),
            ref k => return Err(format!("unexpected binding {k:?}")),
        };
        bufs.push((b.binding, buf, size));
    }
    unsafe {
        let lb: Vec<vk::DescriptorSetLayoutBinding> = bufs.iter().map(|&(n, _, _)| vk::DescriptorSetLayoutBinding::default().binding(n).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
        let set_layout = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&lb), None).map_err(|e| format!("set layout: {e}"))?;
        let layouts = [set_layout];
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts), None).map_err(|e| format!("pipeline layout: {e}"))?;
        let module = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&out.spirv), None).map_err(|e| format!("shader module: {e}"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        let pipe = c.device.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| format!("pipeline: {e}"))?[0];
        let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: bufs.len() as u32 }];
        let dpool = c.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(|e| format!("descriptor pool: {e}"))?;
        let set = c.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&layouts)).map_err(|e| format!("descriptor set: {e}"))?[0];
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs.iter().map(|&(_, b, s)| [vk::DescriptorBufferInfo { buffer: b, offset: 0, range: s }]).collect();
        let writes: Vec<vk::WriteDescriptorSet> = bufs.iter().zip(&infos).map(|(&(n, _, _), i)| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(n).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(i)).collect();
        c.device.update_descriptor_sets(&writes, &[]);
        c.device.reset_command_buffer(gpu.cmd, vk::CommandBufferResetFlags::empty()).map_err(|e| format!("reset: {e}"))?;
        c.device.begin_command_buffer(gpu.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| format!("begin: {e}"))?;
        c.device.cmd_bind_pipeline(gpu.cmd, vk::PipelineBindPoint::COMPUTE, pipe);
        c.device.cmd_bind_descriptor_sets(gpu.cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
        c.device.cmd_dispatch(gpu.cmd, 1, 1, 1);
        let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        c.device.cmd_pipeline_barrier(gpu.cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[mb], &[], &[]);
        c.device.end_command_buffer(gpu.cmd).map_err(|e| format!("end: {e}"))?;
        c.device.reset_fences(&[gpu.fence]).map_err(|e| format!("reset fence: {e}"))?;
        c.submit(gpu.cmd, &[], &[], gpu.fence)?;
        c.device.wait_for_fences(&[gpu.fence], true, 10_000_000_000).map_err(|e| format!("wait: {e}"))?;
        c.device.destroy_descriptor_pool(dpool, None);
        c.device.destroy_pipeline(pipe, None);
        c.device.destroy_shader_module(module, None);
        c.device.destroy_pipeline_layout(layout, None);
        c.device.destroy_descriptor_set_layout(set_layout, None);
    }
    let marks = bits.words()[..words as usize].to_vec();
    let bitmap = if mode == 3 {
        let mut b = vec![0u32; pages.div_ceil(32) as usize];
        for (p, &w) in marks.iter().enumerate() {
            if w != 0 {
                b[p / 32] |= 1 << (p % 32);
            }
        }
        b
    } else {
        marks
    };
    Ok((bitmap, target.words().to_vec()))
}

/// `sotc --loop-cap-test`: a program that branches to itself for ever, as
/// translated: it must end at the iteration cap and report itself in the
/// `LoopMark` buffer. The time is what the cap costs a wave doing nothing else.
pub fn loop_cap(_args: &[String]) -> i32 {
    if let Err(e) = crate::gpu::vk::init() {
        eprintln!("Vulkan: {e}");
        return 3;
    }
    let c = crate::gpu::vk::ctx();
    let run = || -> Result<(), String> {
        // s_branch to itself; s_endpgm.
        let code = gcn::decode_program(&[0xBF82_FFFF, 0xBF81_0000]).map_err(|e| format!("decode: {e:?}"))?;
        let plan = gcn::analysis::analyze(&code, 8, 0);
        let mut s = spec(&plan, 0);
        s.loop_mark = 0x1235;
        let out = translate::translate(&code, &plan, &s)?;
        let sgprs = HostBuf::new(256)?;
        let mark = HostBuf::new(64)?;
        let mut bufs: Vec<(u32, vk::Buffer, u64)> = Vec::new();
        for b in &out.bindings {
            bufs.push(match b.kind {
                BindingKind::SgprData => (b.binding, sgprs.buf, sgprs.size),
                BindingKind::LoopMark => (b.binding, mark.buf, mark.size),
                ref k => return Err(format!("unexpected binding {k:?}")),
            });
        }
        unsafe {
            let lb: Vec<vk::DescriptorSetLayoutBinding> = bufs.iter().map(|&(n, _, _)| vk::DescriptorSetLayoutBinding::default().binding(n).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
            let set_layout = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&lb), None).map_err(|e| e.to_string())?;
            let layouts = [set_layout];
            let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts), None).map_err(|e| e.to_string())?;
            let module = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&out.spirv), None).map_err(|e| e.to_string())?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let pipe = c.device.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).map_err(|(_, e)| e.to_string())?[0];
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: bufs.len() as u32 }];
            let dpool = c.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(|e| e.to_string())?;
            let set = c.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&layouts)).map_err(|e| e.to_string())?[0];
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs.iter().map(|&(_, b, s)| [vk::DescriptorBufferInfo { buffer: b, offset: 0, range: s }]).collect();
            let writes: Vec<vk::WriteDescriptorSet> = bufs.iter().zip(&infos).map(|(&(n, _, _), i)| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(n).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(i)).collect();
            c.device.update_descriptor_sets(&writes, &[]);
            let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).map_err(|e| e.to_string())?;
            let cmd = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(|e| e.to_string())?[0];
            let fence = c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?;
            c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
            c.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            c.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            c.device.cmd_dispatch(cmd, 1, 1, 1);
            let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[mb], &[], &[]);
            c.device.end_command_buffer(cmd).map_err(|e| e.to_string())?;
            let t0 = std::time::Instant::now();
            c.submit(cmd, &[], &[], fence)?;
            let r = c.device.wait_for_fences(&[fence], true, 10_000_000_000);
            println!("loop cap: {r:?} after {} ms; {} invocations marked, tag {:#x}", t0.elapsed().as_millis(), mark.words()[0], mark.words()[1]);
            r.map_err(|e| e.to_string())
        }
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            println!("failed: {e}");
            1
        }
    }
}

/// `sotc --lds-oob-test <hex index> [write]`: what the device does with a
/// workgroup-memory index past the array (`kernels::lds_oob_cs`). May hang the
/// GPU until the driver resets it: no game or other GPU work beside it.
pub fn lds_oob(args: &[String]) -> i32 {
    let Some(index) = args.first().and_then(|a| u32::from_str_radix(a.trim_start_matches("0x"), 16).ok()) else {
        eprintln!("--lds-oob-test <hex index> [write]");
        return 2;
    };
    let write = args.get(1).is_some_and(|a| a == "write");
    if let Err(e) = crate::gpu::vk::init() {
        eprintln!("Vulkan: {e}");
        return 3;
    }
    let c = crate::gpu::vk::ctx();
    let run = || -> Result<(), String> {
        let out = HostBuf::new(64 * 4)?;
        out.words().fill(0xDEAD_BEEF);
        let spirv = gcn::translate::kernels::lds_oob_cs(write);
        unsafe {
            let lb = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
            let set_layout = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&lb), None).map_err(|e| e.to_string())?;
            let layouts = [set_layout];
            let pcr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 }];
            let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&pcr), None).map_err(|e| e.to_string())?;
            let module = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spirv), None).map_err(|e| e.to_string())?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let pipe = c.device.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).map_err(|(_, e)| e.to_string())?[0];
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 }];
            let dpool = c.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(|e| e.to_string())?;
            let set = c.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&layouts)).map_err(|e| e.to_string())?[0];
            let info = [vk::DescriptorBufferInfo { buffer: out.buf, offset: 0, range: out.size }];
            let w = [vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&info)];
            c.device.update_descriptor_sets(&w, &[]);
            let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).map_err(|e| e.to_string())?;
            let cmd = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(|e| e.to_string())?[0];
            let fence = c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?;
            c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
            c.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            c.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            c.device.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &index.to_le_bytes());
            c.device.cmd_dispatch(cmd, 1, 1, 1);
            let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[mb], &[], &[]);
            c.device.end_command_buffer(cmd).map_err(|e| e.to_string())?;
            let t0 = std::time::Instant::now();
            c.submit(cmd, &[], &[], fence)?;
            let r = c.device.wait_for_fences(&[fence], true, 12_000_000_000);
            println!("index {index:#x}{}: {r:?} after {} ms; out[0..4] {:x?}", if write { " (write)" } else { "" }, t0.elapsed().as_millis(), &out.words()[0..4]);
            r.map_err(|e| e.to_string())
        }
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            println!("failed: {e}");
            1
        }
    }
}

/// `tune wb_diff`'s copy-out (`kernels::dirty_copy_cs` with a snapshot): a
/// range with a head offset, some of its pages marked; the source differs
/// from the snapshot in chosen dwords. The marked pages must arrive whole,
/// each page's mask must name exactly its differing dwords and their
/// snapshot values must arrive at the range's offsets; without a snapshot
/// (`with_snap` false: what play runs) only the copy, nothing else written.
/// Errors as text.
fn dirty_diff(gpu: &Gpu, with_snap: bool) -> Result<String, String> {
    let c = crate::gpu::vk::ctx();
    const HEAD: u32 = 0x120;
    const BYTES: u32 = 5 * 4096 - 0x200;
    let pages = (HEAD + BYTES).div_ceil(4096);
    let dwords = BYTES / 4;
    // Source (the mirror after the batch), snapshot (before), changes.
    let src = HostBuf::new(BYTES as u64)?;
    let before: Vec<u32> = (0..dwords).map(|i| i.wrapping_mul(2654435761)).collect();
    let mut after = before.clone();
    let changes: Vec<u32> = vec![0, 1, 7, 31, 32, 900, 1023 - HEAD / 4, 1024 - HEAD / 4, 2000, 2047, 3000, 4100, dwords - 1];
    for &i in &changes {
        after[i as usize] ^= 0x8000_0001;
    }
    src.words().copy_from_slice(&after);
    // Binding 2: the page bitmap (pages 0, 1, 3, 4 marked; 2 not), the
    // snapshot behind it.
    let snap_dw = 16u32;
    let bits = HostBuf::new((snap_dw + dwords) as u64 * 4)?;
    bits.words()[0] = 0b11011;
    bits.words()[snap_dw as usize..(snap_dw + dwords) as usize].copy_from_slice(&before);
    // Binding 1: the copy-out, the masks (32 dwords a page), the values.
    let mask_dw = dwords;
    let before_dw = mask_dw + pages * 32;
    let dst = HostBuf::new((before_dw + dwords) as u64 * 4)?;
    for w in dst.words().iter_mut() {
        *w = 0xDEAD_BEEF;
    }
    unsafe {
        let lb: Vec<vk::DescriptorSetLayoutBinding> = (0..3).map(|n| vk::DescriptorSetLayoutBinding::default().binding(n).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
        let set_layout = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&lb), None).map_err(|e| format!("set layout: {e}"))?;
        let layouts = [set_layout];
        let pcr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 40 }];
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&pcr), None).map_err(|e| format!("pipeline layout: {e}"))?;
        let spirv = gcn::translate::kernels::dirty_copy_cs();
        let module = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spirv), None).map_err(|e| format!("shader module: {e}"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        let pipe = c.device.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| format!("pipeline: {e}"))?[0];
        let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 3 }];
        let dpool = c.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(|e| format!("descriptor pool: {e}"))?;
        let set = c.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&layouts)).map_err(|e| format!("descriptor set: {e}"))?[0];
        let bufs = [(src.buf, src.size), (dst.buf, dst.size), (bits.buf, bits.size)];
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs.iter().map(|&(b, s)| [vk::DescriptorBufferInfo { buffer: b, offset: 0, range: s }]).collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos.iter().enumerate().map(|(n, i)| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(n as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(i)).collect();
        c.device.update_descriptor_sets(&writes, &[]);
        let pc = [pages, HEAD, BYTES, 0, 0, 0, u32::MAX, if with_snap { snap_dw } else { u32::MAX }, mask_dw, before_dw];
        let pcb: Vec<u8> = pc.iter().flat_map(|v| v.to_le_bytes()).collect();
        c.device.reset_command_buffer(gpu.cmd, vk::CommandBufferResetFlags::empty()).map_err(|e| format!("reset: {e}"))?;
        c.device.begin_command_buffer(gpu.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| format!("begin: {e}"))?;
        c.device.cmd_bind_pipeline(gpu.cmd, vk::PipelineBindPoint::COMPUTE, pipe);
        c.device.cmd_bind_descriptor_sets(gpu.cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
        c.device.cmd_push_constants(gpu.cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &pcb);
        c.device.cmd_dispatch(gpu.cmd, pages, 1, 1);
        let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        c.device.cmd_pipeline_barrier(gpu.cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[mb], &[], &[]);
        c.device.end_command_buffer(gpu.cmd).map_err(|e| format!("end: {e}"))?;
        c.device.reset_fences(&[gpu.fence]).map_err(|e| format!("reset fence: {e}"))?;
        c.submit(gpu.cmd, &[], &[], gpu.fence)?;
        c.device.wait_for_fences(&[gpu.fence], true, 10_000_000_000).map_err(|e| format!("wait: {e}"))?;
        c.device.destroy_descriptor_pool(dpool, None);
        c.device.destroy_pipeline(pipe, None);
        c.device.destroy_shader_module(module, None);
        c.device.destroy_pipeline_layout(layout, None);
        c.device.destroy_descriptor_set_layout(set_layout, None);
    }
    let out = dst.words();
    let marked = |q: u32| q != 2;
    let page_of = |i: u32| (i * 4 + HEAD) >> 12;
    let mut errors = Vec::new();
    for i in 0..dwords {
        let q = page_of(i);
        let got = out[i as usize];
        let want = if marked(q) { after[i as usize] } else { 0xDEAD_BEEF };
        if got != want {
            errors.push(format!("copy dword {i} (page {q}): {got:#x} want {want:#x}"));
        }
        if !with_snap {
            continue;
        }
        let slot = ((i * 4 + HEAD) & 0xFFF) >> 2;
        let m = out[(mask_dw + q * 32 + (slot >> 5)) as usize];
        let bit = m >> (slot & 31) & 1 != 0;
        let differs = after[i as usize] != before[i as usize];
        if marked(q) && bit != differs {
            errors.push(format!("mask of dword {i} (page {q}): {bit} want {differs}"));
        }
        if marked(q) && differs && out[(before_dw + i) as usize] != before[i as usize] {
            errors.push(format!("earlier value of dword {i}: {:#x} want {:#x}", out[(before_dw + i) as usize], before[i as usize]));
        }
    }
    if !with_snap && out[mask_dw as usize..].iter().any(|&w| w != 0xDEAD_BEEF) {
        errors.push("without a snapshot, masks or earlier values were written".to_string());
    }
    if errors.is_empty() {
        Ok(if with_snap {
            format!("{} pages ({} marked), {} changed dwords: copy, masks and earlier values right", pages, (0..pages).filter(|&q| marked(q)).count(), changes.len())
        } else {
            format!("{} pages ({} marked): copy right, nothing else written", pages, (0..pages).filter(|&q| marked(q)).count())
        })
    } else {
        Err(format!("{} errors: {}", errors.len(), errors[..errors.len().min(6)].join("; ")))
    }
}

pub fn run_all(_args: &[String]) -> i32 {
    if let Err(e) = crate::gpu::vk::init() {
        eprintln!("Vulkan: {e}");
        return 3;
    }
    let c = crate::gpu::vk::ctx();
    let mut progs = std::collections::HashMap::new();
    for prog in [Prog::Dwords, Prog::Pairs] {
        let code = match gcn::decode_program(&prog.words()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("decode: {e:?}");
                return 1;
            }
        };
        let names: Vec<String> = code.iter().take(prog.names().len()).map(|i| i.name().to_string()).collect();
        if names != prog.names() {
            eprintln!("program decodes as {names:?}");
            return 1;
        }
        let plan = gcn::analysis::analyze(&code, 8, 0);
        if !plan.errors.is_empty() || plan.resources.len() != 2 {
            eprintln!("plan: {} resources, errors {:?}", plan.resources.len(), plan.errors);
            return 1;
        }
        progs.insert(prog, (code, plan));
    }
    let gpu = unsafe {
        let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).expect("command pool");
        let cmd = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
            .expect("command buffer")[0];
        let fence = c.device.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
        Gpu { pool, cmd, fence }
    };
    let mut failed = 0;
    for snap in [true, false] {
        let what = if snap { "dirty copy with snapshot" } else { "dirty copy without snapshot" };
        match dirty_diff(&gpu, snap) {
            Ok(s) => println!("{what}: {s}"),
            Err(e) => {
                println!("{what}: {e}");
                failed += 1;
            }
        }
    }
    for p in patterns() {
        // The pages written and the dwords expected.
        let mut want_pages = std::collections::BTreeSet::new();
        let mut want_data = std::collections::HashMap::new();
        for (j, &o) in p.offsets.iter().enumerate() {
            if o != SKIP {
                let data = p.prog.data(j as u32 % LANES);
                want_pages.insert((o + HEAD) >> 12);
                want_pages.insert((o + HEAD + 4 * data.len() as u32 - 1) >> 12);
                for (k, d) in data.into_iter().enumerate() {
                    want_data.insert(o / 4 + k as u32, d);
                }
            }
        }
        let (code, plan) = &progs[&p.prog];
        for mode in [0u8, 1, 2, 3] {
            let (bm, data) = match run(&gpu, code, plan, mode, &p.offsets) {
                Ok(r) => r,
                Err(e) => {
                    println!("{} mode {mode}: {e}", p.name);
                    failed += 1;
                    continue;
                }
            };
            let marked: std::collections::BTreeSet<u32> = (0..bm.len() as u32 * 32).filter(|&q| bm[(q / 32) as usize] >> (q % 32) & 1 != 0).collect();
            let missed: Vec<u32> = want_pages.difference(&marked).copied().collect();
            let extra = marked.difference(&want_pages).count();
            // (Lanes storing to the same dword: any of them may win.)
            let wrong = want_data.iter().filter(|&(&w, &v)| data[w as usize] != v && !p.offsets.iter().enumerate().any(|(j, &o)| o / 4 == w && data[w as usize] == j as u32 % LANES)).count();
            let ok = missed.is_empty() && extra == 0 && wrong == 0;
            println!(
                "{:15} mode {mode}: {} pages written, {} marked, {} missed{}, {} extra; data {}",
                p.name,
                want_pages.len(),
                marked.len(),
                missed.len(),
                if missed.is_empty() { String::new() } else { format!(" {:?}", &missed[..missed.len().min(8)]) },
                extra,
                if wrong == 0 { "ok".to_string() } else { format!("{wrong} dwords wrong") }
            );
            if !ok {
                failed += 1;
            }
        }
    }
    unsafe {
        c.device.destroy_fence(gpu.fence, None);
        c.device.destroy_command_pool(gpu.pool, None);
    }
    println!("{}", if failed == 0 { "all passed".to_string() } else { format!("{failed} FAILED") });
    i32::from(failed > 0)
}
