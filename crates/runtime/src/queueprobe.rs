//! `sotc --queue-probe`: what a second Vulkan queue does for a small job while
//! a long stream of work runs on the first (the title's compute queues behind
//! the graphics queue's frame tail, STATUS gap 7). A device of its own, nothing
//! of the game: per load kind and probe queue the time from a small job's
//! submission to its fence, idle and under load. Quit the game first.

use ash::vk;
use std::time::{Duration, Instant};

/// An empty compute shader (local size 1).
const EMPTY_CS: [u32; 34] = [
    0x07230203,
    0x00010000,
    0,
    5,
    0, // header, bound 5
    (2 << 16) | 17,
    1, // OpCapability Shader
    (3 << 16) | 14,
    0,
    1, // OpMemoryModel Logical GLSL450
    (5 << 16) | 15,
    5,
    1,
    0x6e69616d,
    0, // OpEntryPoint GLCompute %1 "main"
    (6 << 16) | 16,
    1,
    17,
    1,
    1,
    1, // OpExecutionMode %1 LocalSize 1 1 1
    (2 << 16) | 19,
    2, // %2 = OpTypeVoid
    (3 << 16) | 33,
    3,
    2, // %3 = OpTypeFunction %2
    (5 << 16) | 54,
    2,
    1,
    0,
    3, // %1 = OpFunction %2 None %3
    (2 << 16) | 248,
    4, // %4 = OpLabel
    (1 << 16) | 253, // OpReturn
];
const EMPTY_CS_END: u32 = (1 << 16) | 56; // OpFunctionEnd

struct Q {
    name: &'static str,
    queue: vk::Queue,
    pool: vk::CommandPool,
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p) as usize]
}

pub fn run(_args: &[String]) -> i32 {
    match unsafe { probe() } {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("queue probe: {e}");
            1
        }
    }
}

unsafe fn probe() -> Result<(), String> {
    unsafe {
        let entry = ash::Entry::load().map_err(|e| format!("{e}"))?;
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(|e| format!("instance: {e}"))?;
        let pdevs = instance.enumerate_physical_devices().map_err(|e| format!("{e}"))?;
        let pdev = *pdevs.iter().find(|&&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).or(pdevs.first()).ok_or("no device")?;
        let qfs = instance.get_physical_device_queue_family_properties(pdev);
        for (i, q) in qfs.iter().enumerate() {
            println!("queue family {i}: {} queues, {:?}", q.queue_count, q.queue_flags);
        }
        let gfx = qfs.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)).ok_or("no graphics family")? as u32;
        let comp = qfs.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)).map(|i| i as u32);
        let prio = [1.0f32, 1.0];
        let mut qci = vec![vk::DeviceQueueCreateInfo::default().queue_family_index(gfx).queue_priorities(&prio)];
        if let Some(c) = comp {
            qci.push(vk::DeviceQueueCreateInfo::default().queue_family_index(c).queue_priorities(&prio[..1]));
        }
        let device = instance.create_device(pdev, &vk::DeviceCreateInfo::default().queue_create_infos(&qci), None).map_err(|e| format!("device: {e}"))?;
        let pool = |f: u32| device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(f).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|e| format!("{e}"));
        let main = Q { name: "family 0 queue 0", queue: device.get_device_queue(gfx, 0), pool: pool(gfx)? };
        let mut probes = vec![Q { name: "same queue", queue: device.get_device_queue(gfx, 0), pool: pool(gfx)? }, Q { name: "family 0 queue 1", queue: device.get_device_queue(gfx, 1), pool: pool(gfx)? }];
        if let Some(c) = comp {
            probes.push(Q { name: "compute family", queue: device.get_device_queue(c, 0), pool: pool(c)? });
        }
        println!("main queue: {}", main.name);
        // Memory for the loads: a large buffer, two images, device local; all
        // queues may use them (concurrent sharing where there are two families).
        let mem_props = instance.get_physical_device_memory_properties(pdev);
        let find = |bits: u32, want: vk::MemoryPropertyFlags| (0..mem_props.memory_type_count).find(|&i| bits >> i & 1 != 0 && mem_props.memory_types[i as usize].property_flags.contains(want));
        let fams: Vec<u32> = std::iter::once(gfx).chain(comp).collect();
        let buf_info = |size: u64| {
            let b = vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER);
            if fams.len() > 1 { b.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&fams) } else { b }
        };
        let big_size = 256u64 << 20;
        let big = device.create_buffer(&buf_info(big_size), None).map_err(|e| format!("{e}"))?;
        let req = device.get_buffer_memory_requirements(big);
        let mem = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(find(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no memory")?), None).map_err(|e| format!("{e}"))?;
        device.bind_buffer_memory(big, mem, 0).map_err(|e| format!("{e}"))?;
        let small = device.create_buffer(&buf_info(4096), None).map_err(|e| format!("{e}"))?;
        let req = device.get_buffer_memory_requirements(small);
        let smem = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(find(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no memory")?), None).map_err(|e| format!("{e}"))?;
        device.bind_buffer_memory(small, smem, 0).map_err(|e| format!("{e}"))?;
        let image = |usage: vk::ImageUsageFlags| -> Result<vk::Image, String> {
            let i = vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(vk::Format::R16G16B16A16_SFLOAT).extent(vk::Extent3D { width: 4096, height: 4096, depth: 1 }).mip_levels(1).array_layers(1).samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(usage).initial_layout(vk::ImageLayout::UNDEFINED);
            let img = device.create_image(&i, None).map_err(|e| format!("{e}"))?;
            let req = device.get_image_memory_requirements(img);
            let m = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(find(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no memory")?), None).map_err(|e| format!("{e}"))?;
            device.bind_image_memory(img, m, 0).map_err(|e| format!("{e}"))?;
            Ok(img)
        };
        let src = image(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)?;
        let dst = image(vk::ImageUsageFlags::TRANSFER_DST)?;
        let fence = |signaled: bool| device.create_fence(&vk::FenceCreateInfo::default().flags(if signaled { vk::FenceCreateFlags::SIGNALED } else { vk::FenceCreateFlags::empty() }), None).map_err(|e| format!("{e}"));
        // The empty kernel.
        let code: Vec<u32> = EMPTY_CS.iter().copied().chain(std::iter::once(EMPTY_CS_END)).collect();
        let module = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| format!("module: {e}"))?;
        let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).map_err(|e| format!("{e}"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipe = device.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).map_err(|(_, e)| format!("pipeline: {e}"))?[0];
        let alloc = |p: vk::CommandPool, n: u32| device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(p).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(n)).map_err(|e| format!("{e}"));
        // Layouts once.
        {
            let c = alloc(main.pool, 1)?[0];
            device.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default()).ok();
            let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
            let b = |i: vk::Image| vk::ImageMemoryBarrier::default().image(i).old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::GENERAL).subresource_range(range).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
            device.cmd_pipeline_barrier(c, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b(src), b(dst)]);
            device.end_command_buffer(c).ok();
            let f = fence(false)?;
            device.queue_submit(main.queue, &[vk::SubmitInfo::default().command_buffers(&[c])], f).map_err(|e| format!("{e}"))?;
            device.wait_for_fences(&[f], true, 5_000_000_000).ok();
        }
        // A load: `count` submissions, each one operation and a barrier.
        for (kind, load_name) in ["buffer fills", "blits"].iter().enumerate() {
            let count = 60usize;
            let cmds = alloc(main.pool, count as u32)?;
            let done = fence(false)?;
            for (i, &c) in cmds.iter().enumerate() {
                device.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default()).ok();
                if kind == 0 {
                    device.cmd_fill_buffer(c, big, 0, big_size, i as u32);
                } else {
                    let layers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
                    let full = [vk::Offset3D::default(), vk::Offset3D { x: 4096, y: 4096, z: 1 }];
                    device.cmd_blit_image(c, src, vk::ImageLayout::GENERAL, dst, vk::ImageLayout::GENERAL, &[vk::ImageBlit { src_subresource: layers, src_offsets: full, dst_subresource: layers, dst_offsets: full }], vk::Filter::LINEAR);
                }
                let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::MEMORY_READ);
                device.cmd_pipeline_barrier(c, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[mb], &[], &[]);
                device.end_command_buffer(c).ok();
            }
            // How long the load runs alone.
            let t0 = Instant::now();
            for (i, &c) in cmds.iter().enumerate() {
                let f = if i + 1 == cmds.len() { done } else { vk::Fence::null() };
                device.queue_submit(main.queue, &[vk::SubmitInfo::default().command_buffers(&[c])], f).map_err(|e| format!("{e}"))?;
            }
            device.wait_for_fences(&[done], true, 20_000_000_000).ok();
            let alone = t0.elapsed();
            println!("load {load_name}: {count} submissions take {:.2} ms ({:.3} ms each)", alone.as_secs_f64() * 1e3, alone.as_secs_f64() * 1e3 / count as f64);
            for p in &probes {
                let pc = alloc(p.pool, 1)?[0];
                device.begin_command_buffer(pc, &vk::CommandBufferBeginInfo::default()).ok();
                device.cmd_bind_pipeline(pc, vk::PipelineBindPoint::COMPUTE, pipe);
                device.cmd_dispatch(pc, 1, 1, 1);
                device.cmd_fill_buffer(pc, small, 0, 4096, 7);
                device.end_command_buffer(pc).ok();
                let pf = fence(false)?;
                let once = |to: Duration| -> Result<f64, String> {
                    device.reset_fences(&[pf]).ok();
                    let t = Instant::now();
                    device.queue_submit(p.queue, &[vk::SubmitInfo::default().command_buffers(&[pc])], pf).map_err(|e| format!("{e}"))?;
                    while device.get_fence_status(pf) != Ok(true) {
                        if t.elapsed() > to {
                            return Err("probe timed out".into());
                        }
                        std::hint::spin_loop();
                    }
                    Ok(t.elapsed().as_secs_f64() * 1e3)
                };
                let mut idle: Vec<f64> = Vec::new();
                for _ in 0..50 {
                    idle.push(once(Duration::from_secs(5))?);
                }
                let mut under: Vec<f64> = Vec::new();
                let mut rounds_ms = Vec::new();
                for _ in 0..8 {
                    device.reset_fences(&[done]).ok();
                    let t0 = Instant::now();
                    for (i, &c) in cmds.iter().enumerate() {
                        let f = if i + 1 == cmds.len() { done } else { vk::Fence::null() };
                        device.queue_submit(main.queue, &[vk::SubmitInfo::default().command_buffers(&[c])], f).map_err(|e| format!("{e}"))?;
                    }
                    std::thread::sleep(Duration::from_micros(500));
                    while device.get_fence_status(done) != Ok(true) {
                        under.push(once(Duration::from_secs(5))?);
                        std::thread::sleep(Duration::from_micros(300));
                    }
                    rounds_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                let n = under.len();
                let (i50, i99) = (percentile(&mut idle, 0.5), percentile(&mut idle, 0.99));
                let (u50, u90, umax) = (percentile(&mut under, 0.5), percentile(&mut under, 0.9), percentile(&mut under, 1.0));
                let mean_round = rounds_ms.iter().sum::<f64>() / rounds_ms.len() as f64;
                println!("  probe on {:18}: idle median {i50:.3} ms (p99 {i99:.3}); under load {n} probes, median {u50:.3}, p90 {u90:.3}, max {umax:.3} ms; the load took {mean_round:.2} ms", p.name);
            }
        }
        device.device_wait_idle().ok();
        Ok(())
    }
}
