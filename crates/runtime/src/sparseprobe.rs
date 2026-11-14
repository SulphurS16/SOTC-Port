//! `sotc --sparse-probe`: whether the textures the title streams could be
//! sparse-resident images here -- the full mip chain as now (the same views,
//! the same sampling) with memory bound only to the levels the title has
//! mapped (it keeps most streamed textures' top level unmapped, ~1.5 GiB in
//! play; `tune tex_skip_top` already leaves those levels out of uploads). A
//! device of its own, nothing of the game: the sparse features and properties,
//! per BC format the support with the port's texture flags and the sparse
//! block shape, a 2048x2048 chain's mip tail and memory requirements, then
//! levels 1.. and the tail bound (level 0 left unbound), data written to
//! level 1 and the tail and read back, and the cost of `vkQueueBindSparse`.

use ash::vk;
use std::time::Instant;

pub fn run(args: &[String]) -> i32 {
    if args.first().is_some_and(|a| a == "buffers") {
        return unbound_buffer_tests();
    }
    if args.first().is_some_and(|a| a == "churnfree") {
        let secs = args.get(1).and_then(|s| s.parse::<u64>().ok()).unwrap_or(600);
        return match unsafe { churn_free(secs) } {
            Ok(()) => 0,
            Err(e) => {
                println!("sparse churnfree: {e}");
                1
            }
        };
    }
    if args.first().is_some_and(|a| a == "churn") {
        let secs = args.get(1).and_then(|s| s.parse::<u64>().ok()).unwrap_or(600);
        return match unsafe { churn(secs) } {
            Ok(()) => 0,
            Err(e) => {
                println!("sparse churn: {e}");
                1
            }
        };
    }
    match unsafe { probe() } {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("sparse probe: {e}");
            1
        }
    }
}

const FORMATS: [vk::Format; 10] = [
    vk::Format::BC1_RGBA_UNORM_BLOCK,
    vk::Format::BC1_RGBA_SRGB_BLOCK,
    vk::Format::BC2_UNORM_BLOCK,
    vk::Format::BC3_UNORM_BLOCK,
    vk::Format::BC3_SRGB_BLOCK,
    vk::Format::BC4_UNORM_BLOCK,
    vk::Format::BC5_UNORM_BLOCK,
    vk::Format::BC6H_UFLOAT_BLOCK,
    vk::Format::BC7_UNORM_BLOCK,
    vk::Format::BC7_SRGB_BLOCK,
];

/// Bytes of a BC level (4x4 blocks of 8 or 16 bytes).
fn level_bytes(f: vk::Format, w: u32, h: u32) -> u64 {
    let bb: u64 = match f {
        vk::Format::BC1_RGBA_UNORM_BLOCK | vk::Format::BC1_RGBA_SRGB_BLOCK | vk::Format::BC4_UNORM_BLOCK => 8,
        _ => 16,
    };
    (w.div_ceil(4) as u64) * (h.div_ceil(4) as u64) * bb
}

unsafe fn probe() -> Result<(), String> {
    unsafe {
        let entry = ash::Entry::load().map_err(|e| format!("{e}"))?;
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(|e| format!("instance: {e}"))?;
        let pdevs = instance.enumerate_physical_devices().map_err(|e| format!("{e}"))?;
        let pdev = *pdevs.iter().find(|&&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).or(pdevs.first()).ok_or("no device")?;
        let props = instance.get_physical_device_properties(pdev);
        let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
        let feats = instance.get_physical_device_features(pdev);
        let sp = props.sparse_properties;
        println!("{name}: sparseBinding {} sparseResidencyImage2D {} sparseResidencyAliased {}", feats.sparse_binding, feats.sparse_residency_image2_d, feats.sparse_residency_aliased);
        println!(
            "sparse properties: standard 2D block shape {}, aligned mip size {}, non-resident strict {}; sparseAddressSpaceSize {} GiB",
            sp.residency_standard2_d_block_shape,
            sp.residency_aligned_mip_size,
            sp.residency_non_resident_strict,
            props.limits.sparse_address_space_size >> 30
        );
        let qfs = instance.get_physical_device_queue_family_properties(pdev);
        let gfx = qfs.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)).ok_or("no graphics family")? as u32;
        println!("queue family {gfx}: {:?}", qfs[gfx as usize].queue_flags);
        if feats.sparse_binding == 0 || feats.sparse_residency_image2_d == 0 || !qfs[gfx as usize].queue_flags.contains(vk::QueueFlags::SPARSE_BINDING) {
            return Err("no sparse 2D images on the graphics queue".into());
        }
        // (As `resources::create_image` makes a BC texture: sampled, both
        // transfer directions, MUTABLE_FORMAT; no storage, no attachment.)
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
        let flags = vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY;
        for &f in &FORMATS {
            let ifp = instance.get_physical_device_image_format_properties(pdev, f, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage, flags);
            let sfp = instance.get_physical_device_sparse_image_format_properties(pdev, f, vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_1, usage, vk::ImageTiling::OPTIMAL);
            let shape: Vec<String> = sfp.iter().map(|p| format!("{:?} {}x{}x{} {:?}", p.aspect_mask, p.image_granularity.width, p.image_granularity.height, p.image_granularity.depth, p.flags)).collect();
            match ifp {
                Ok(p) => println!("{f:?}: supported (max {}x{}, {} levels); blocks [{}]", p.max_extent.width, p.max_extent.height, p.max_mip_levels, shape.join(", ")),
                Err(e) => println!("{f:?}: not supported sparse-resident with these flags ({e}); blocks [{}]", shape.join(", ")),
            }
        }
        // (A second queue of the family, when it has one: binds there.)
        let two = qfs[gfx as usize].queue_count >= 2;
        let prio = [1.0f32, 1.0];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(gfx).queue_priorities(if two { &prio[..] } else { &prio[..1] })];
        let df = vk::PhysicalDeviceFeatures::default().sparse_binding(true).sparse_residency_image2_d(true).texture_compression_bc(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        let device = instance.create_device(pdev, &vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_features(&df).push_next(&mut f12), None).map_err(|e| format!("device: {e}"))?;
        let queue = device.get_device_queue(gfx, 0);
        let queue2 = if two { device.get_device_queue(gfx, 1) } else { queue };
        let mem_props = instance.get_physical_device_memory_properties(pdev);
        let find = |bits: u32, want: vk::MemoryPropertyFlags| (0..mem_props.memory_type_count).find(|&i| bits >> i & 1 != 0 && mem_props.memory_types[i as usize].property_flags.contains(want));
        let pool = device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gfx).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|e| format!("{e}"))?;
        let cmd = device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(|e| format!("{e}"))?[0];
        let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("{e}"))?;
        // Host buffers for the round trip (16 MiB each: a 2048x2048 BC level 0 is 2-4 MiB).
        let host = |size: u64| -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8), String> {
            let b = device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST), None).map_err(|e| format!("{e}"))?;
            let r = device.get_buffer_memory_requirements(b);
            let t = find(r.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT).ok_or("no host memory")?;
            let m = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(r.size).memory_type_index(t), None).map_err(|e| format!("{e}"))?;
            device.bind_buffer_memory(b, m, 0).map_err(|e| format!("{e}"))?;
            let p = device.map_memory(m, 0, size, vk::MemoryMapFlags::empty()).map_err(|e| format!("{e}"))? as *mut u8;
            Ok((b, m, p))
        };
        let (src, src_mem, src_p) = host(16 << 20)?;
        let (dst, dst_mem, dst_p) = host(16 << 20)?;
        let mut all_ok = true;
        for &f in &[vk::Format::BC1_RGBA_UNORM_BLOCK, vk::Format::BC5_UNORM_BLOCK, vk::Format::BC7_UNORM_BLOCK] {
            let (w, h, levels) = (2048u32, 2048u32, 12u32);
            let ici = vk::ImageCreateInfo::default()
                .flags(flags)
                .image_type(vk::ImageType::TYPE_2D)
                .format(f)
                .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                .mip_levels(levels)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let img = device.create_image(&ici, None).map_err(|e| format!("vkCreateImage {f:?}: {e}"))?;
            let req = device.get_image_memory_requirements(img);
            let sreq = device.get_image_sparse_memory_requirements(img);
            let Some(s) = sreq.iter().find(|s| s.format_properties.aspect_mask.contains(vk::ImageAspectFlags::COLOR)) else {
                println!("{f:?}: no color sparse requirements");
                device.destroy_image(img, None);
                all_ok = false;
                continue;
            };
            let g = s.format_properties.image_granularity;
            let full: u64 = (0..levels).map(|l| level_bytes(f, (w >> l).max(1), (h >> l).max(1))).sum();
            println!(
                "{f:?} {w}x{h} {levels} levels: memory {} KiB (alignment {} KiB, chain {} KiB), block {}x{}, mip tail from level {} ({} KiB at {}, stride {}), flags {:?}",
                req.size >> 10,
                req.alignment >> 10,
                full >> 10,
                g.width,
                g.height,
                s.image_mip_tail_first_lod,
                s.image_mip_tail_size >> 10,
                s.image_mip_tail_offset,
                s.image_mip_tail_stride,
                s.format_properties.flags
            );
            // Memory for levels 1..tail and the tail, each at a block boundary.
            let align = req.alignment.max(64 << 10);
            let tail = s.image_mip_tail_first_lod.min(levels);
            let mut offs = Vec::new();
            let mut at = 0u64;
            for l in 1..tail {
                let lw = (w >> l).max(1);
                let lh = (h >> l).max(1);
                // (A level's blocks: its extent rounded up to the block shape.)
                let bw = lw.div_ceil(g.width) as u64;
                let bh = lh.div_ceil(g.height) as u64;
                let bytes = bw * bh * align;
                offs.push((l, at, bytes));
                at += bytes;
            }
            let tail_at = at;
            at += s.image_mip_tail_size.next_multiple_of(align);
            let mt = find(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local type")?;
            let mem = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(at).memory_type_index(mt), None).map_err(|e| format!("{e}"))?;
            let ibinds: Vec<vk::SparseImageMemoryBind> = offs
                .iter()
                .map(|&(l, off, _)| vk::SparseImageMemoryBind {
                    subresource: vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: l, array_layer: 0 },
                    offset: vk::Offset3D::default(),
                    extent: vk::Extent3D { width: (w >> l).max(1), height: (h >> l).max(1), depth: 1 },
                    memory: mem,
                    memory_offset: off,
                    flags: vk::SparseMemoryBindFlags::empty(),
                })
                .collect();
            let obinds = [vk::SparseMemoryBind { resource_offset: s.image_mip_tail_offset, size: s.image_mip_tail_size, memory: mem, memory_offset: tail_at, flags: vk::SparseMemoryBindFlags::empty() }];
            let iinfo = [vk::SparseImageMemoryBindInfo::default().image(img).binds(&ibinds)];
            let oinfo = [vk::SparseImageOpaqueMemoryBindInfo::default().image(img).binds(&obinds)];
            let bi = vk::BindSparseInfo::default().image_binds(&iinfo).image_opaque_binds(&oinfo);
            let t0 = Instant::now();
            device.queue_bind_sparse(queue, &[bi], fence).map_err(|e| format!("vkQueueBindSparse: {e}"))?;
            let t_call = t0.elapsed();
            device.wait_for_fences(&[fence], true, u64::MAX).map_err(|e| format!("{e}"))?;
            let t_done = t0.elapsed();
            device.reset_fences(&[fence]).ok();
            println!("  bound levels 1..{} ({} KiB) and the tail ({} KiB) of {} KiB: call {:.0} us, done {:.0} us; level 0 left unbound ({} KiB)", tail - 1, tail_at >> 10, (at - tail_at) >> 10, req.size >> 10, t_call.as_secs_f64() * 1e6, t_done.as_secs_f64() * 1e6, level_bytes(f, w, h) >> 10);
            // Level 1 and the last level written from the host and read back.
            let check = [1u32, levels - 1];
            let mut off = 0u64;
            let mut regions = Vec::new();
            for &l in &check {
                let (lw, lh) = ((w >> l).max(1), (h >> l).max(1));
                let n = level_bytes(f, lw, lh);
                for i in 0..n {
                    *src_p.add((off + i) as usize) = ((i * 2654435761 + l as u64 * 97) >> 7) as u8;
                }
                regions.push(vk::BufferImageCopy {
                    buffer_offset: off,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: l, base_array_layer: 0, layer_count: 1 },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D { width: lw, height: lh, depth: 1 },
                });
                off += n.next_multiple_of(16);
            }
            std::ptr::write_bytes(dst_p, 0, off as usize);
            let range = |l: u32| vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: l, level_count: 1, base_array_layer: 0, layer_count: 1 };
            let barrier = |l: u32, from: vk::ImageLayout, to: vk::ImageLayout| {
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                    .old_layout(from)
                    .new_layout(to)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(img)
                    .subresource_range(range(l))
            };
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).map_err(|e| format!("{e}"))?;
            let b1: Vec<vk::ImageMemoryBarrier> = check.iter().map(|&l| barrier(l, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL)).collect();
            device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &b1);
            device.cmd_copy_buffer_to_image(cmd, src, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions);
            let b2: Vec<vk::ImageMemoryBarrier> = check.iter().map(|&l| barrier(l, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)).collect();
            device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &b2);
            device.cmd_copy_image_to_buffer(cmd, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst, &regions);
            device.end_command_buffer(cmd).map_err(|e| format!("{e}"))?;
            let cmds = [cmd];
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence).map_err(|e| format!("submit: {e}"))?;
            device.wait_for_fences(&[fence], true, u64::MAX).map_err(|e| format!("{e}"))?;
            device.reset_fences(&[fence]).ok();
            let a = std::slice::from_raw_parts(src_p, off as usize);
            let b = std::slice::from_raw_parts(dst_p, off as usize);
            let same = a == b;
            all_ok &= same;
            println!("  level 1 and level {} written and read back: {}", levels - 1, if same { "identical" } else { "DIFFERENT" });
            // The cost of binding and unbinding one level (level 1), 100 times
            // each, one call per bind as a texture's creation would make it.
            let (l1, o1, _) = offs[0];
            let t0 = Instant::now();
            let n = 100;
            for k in 0..n {
                let m = if k % 2 == 0 { vk::DeviceMemory::null() } else { mem };
                let b = [vk::SparseImageMemoryBind {
                    subresource: vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: l1, array_layer: 0 },
                    offset: vk::Offset3D::default(),
                    extent: vk::Extent3D { width: (w >> l1).max(1), height: (h >> l1).max(1), depth: 1 },
                    memory: m,
                    memory_offset: if m == vk::DeviceMemory::null() { 0 } else { o1 },
                    flags: vk::SparseMemoryBindFlags::empty(),
                }];
                let ii = [vk::SparseImageMemoryBindInfo::default().image(img).binds(&b)];
                device.queue_bind_sparse(queue, &[vk::BindSparseInfo::default().image_binds(&ii)], vk::Fence::null()).map_err(|e| format!("vkQueueBindSparse: {e}"))?;
            }
            let t_calls = t0.elapsed();
            device.queue_bind_sparse(queue, &[vk::BindSparseInfo::default()], fence).map_err(|e| format!("{e}"))?;
            device.wait_for_fences(&[fence], true, u64::MAX).map_err(|e| format!("{e}"))?;
            device.reset_fences(&[fence]).ok();
            println!("  {n} binds/unbinds of level 1: {:.1} us a call, all done after {:.0} us", t_calls.as_secs_f64() * 1e6 / n as f64, t0.elapsed().as_secs_f64() * 1e6);
            device.queue_wait_idle(queue).ok();
            device.destroy_image(img, None);
            device.free_memory(mem, None);
        }
        // Binds behind queued work: does a bind wait for the work before it,
        // and how long does work that waits for the bind start after the
        // work before it ends? Work A (fills of a 256 MiB buffer), a bind
        // signalling a timeline semaphore, work B waiting for it -- against A
        // then B alone, and B not waiting for the bind.
        {
            let f = vk::Format::BC1_RGBA_UNORM_BLOCK;
            let ici = vk::ImageCreateInfo::default()
                .flags(flags)
                .image_type(vk::ImageType::TYPE_2D)
                .format(f)
                .extent(vk::Extent3D { width: 2048, height: 2048, depth: 1 })
                .mip_levels(12)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let img = device.create_image(&ici, None).map_err(|e| format!("{e}"))?;
            let req = device.get_image_memory_requirements(img);
            let mt = find(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local type")?;
            let mem = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(1 << 20).memory_type_index(mt), None).map_err(|e| format!("{e}"))?;
            let big = 256u64 << 20;
            let wbuf = device.create_buffer(&vk::BufferCreateInfo::default().size(big).usage(vk::BufferUsageFlags::TRANSFER_DST), None).map_err(|e| format!("{e}"))?;
            let wreq = device.get_buffer_memory_requirements(wbuf);
            let wmt = find(wreq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local type")?;
            let wmem = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(wreq.size).memory_type_index(wmt), None).map_err(|e| format!("{e}"))?;
            device.bind_buffer_memory(wbuf, wmem, 0).map_err(|e| format!("{e}"))?;
            let cmds2 = device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(2)).map_err(|e| format!("{e}"))?;
            for (i, &cb) in cmds2.iter().enumerate() {
                device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).map_err(|e| format!("{e}"))?;
                for k in 0..24u32 {
                    device.cmd_fill_buffer(cb, wbuf, 0, big, k + i as u32);
                }
                device.end_command_buffer(cb).map_err(|e| format!("{e}"))?;
            }
            let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            let tl = device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None).map_err(|e| format!("timeline: {e}"))?;
            let fa = device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("{e}"))?;
            let fb = device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("{e}"))?;
            let mut value = 0u64;
            let mut rows: [Vec<f64>; 8] = Default::default();
            for round in 0..12 {
                // mode 0: A, B; 1: A, bind, B waiting for it; 2: A, bind, B not waiting.
                // (3: the bind on the second queue, B waiting for it.)
                for mode in 0..4 {
                    let t0 = Instant::now();
                    let ca = [cmds2[0]];
                    device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&ca)], fa).map_err(|e| format!("{e}"))?;
                    if mode > 0 {
                        value += 1;
                        let m = if round % 2 == 0 { mem } else { vk::DeviceMemory::null() };
                        let b = [vk::SparseImageMemoryBind {
                            subresource: vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 1, array_layer: 0 },
                            offset: vk::Offset3D::default(),
                            extent: vk::Extent3D { width: 1024, height: 1024, depth: 1 },
                            memory: m,
                            memory_offset: 0,
                            flags: vk::SparseMemoryBindFlags::empty(),
                        }];
                        let ii = [vk::SparseImageMemoryBindInfo::default().image(img).binds(&b)];
                        let sig = [tl];
                        let vals = [value];
                        let mut ts = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
                        let bq = if mode == 3 { queue2 } else { queue };
                        device.queue_bind_sparse(bq, &[vk::BindSparseInfo::default().image_binds(&ii).signal_semaphores(&sig).push_next(&mut ts)], vk::Fence::null()).map_err(|e| format!("vkQueueBindSparse: {e}"))?;
                    }
                    let cb = [cmds2[1]];
                    let ws = [tl];
                    let wst = [vk::PipelineStageFlags::ALL_COMMANDS];
                    let wv = [value];
                    let mut wts = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv);
                    let si = vk::SubmitInfo::default().command_buffers(&cb);
                    let si = if mode == 1 || mode == 3 { si.wait_semaphores(&ws).wait_dst_stage_mask(&wst).push_next(&mut wts) } else { si };
                    device.queue_submit(queue, &[si], fb).map_err(|e| format!("{e}"))?;
                    // Poll: A's end, the bind's signal, B's end.
                    let (mut ta, mut tb, mut tv) = (None, None, if mode == 0 { Some(0.0) } else { None });
                    while ta.is_none() || tb.is_none() || tv.is_none() {
                        let now = t0.elapsed().as_secs_f64() * 1e3;
                        if ta.is_none() && device.get_fence_status(fa) == Ok(true) {
                            ta = Some(now);
                        }
                        if tb.is_none() && device.get_fence_status(fb) == Ok(true) {
                            tb = Some(now);
                        }
                        if tv.is_none() && device.get_semaphore_counter_value(tl).unwrap_or(0) >= value {
                            tv = Some(now);
                        }
                        if now > 5000.0 {
                            return Err("binds behind work: timed out".into());
                        }
                    }
                    device.reset_fences(&[fa, fb]).ok();
                    let (ta, tb, tv) = (ta.unwrap(), tb.unwrap(), tv.unwrap());
                    if round > 1 {
                        match mode {
                            0 => {
                                rows[0].push(ta);
                                rows[1].push(tb);
                            }
                            1 => {
                                rows[2].push(tb);
                                rows[3].push(tv - ta);
                            }
                            2 => rows[4].push(tb),
                            _ => {
                                rows[5].push(tb);
                                rows[6].push(tv - ta);
                            }
                        }
                    }
                }
            }
            let med = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                v[v.len() / 2]
            };
            let (a, ab, abw, bind_after_a, abn) = (med(&mut rows[0]), med(&mut rows[1]), med(&mut rows[2]), med(&mut rows[3]), med(&mut rows[4]));
            let (ab2, bind2_after_a) = (med(&mut rows[5]), med(&mut rows[6]));
            println!(
                "binds on a second queue{}: A then B waiting for the bind {ab2:.2} ms (+{:.2} against A then B), the bind signalled {bind2_after_a:+.2} ms after A ended",
                if two { "" } else { " (none here: the same queue)" },
                ab2 - ab
            );
            println!(
                "binds behind work (medians of 10): A alone ends at {a:.2} ms, A then B {ab:.2} ms; with a bind between and B waiting for it {abw:.2} ms (+{:.2}), the bind signalled {bind_after_a:+.2} ms after A ended; B not waiting {abn:.2} ms (+{:.2})",
                abw - ab,
                abn - ab
            );
            device.queue_wait_idle(queue).ok();
            device.destroy_fence(fa, None);
            device.destroy_fence(fb, None);
            device.destroy_semaphore(tl, None);
            device.destroy_buffer(wbuf, None);
            device.free_memory(wmem, None);
            device.destroy_image(img, None);
            device.free_memory(mem, None);
        }
        device.destroy_buffer(src, None);
        device.destroy_buffer(dst, None);
        device.free_memory(src_mem, None);
        device.free_memory(dst_mem, None);
        device.destroy_fence(fence, None);
        device.destroy_command_pool(pool, None);
        device.destroy_device(None);
        instance.destroy_instance(None);
        println!("{}", if all_ok { "sparse probe: every round trip identical" } else { "sparse probe: a round trip failed" });
        Ok(())
    }
}

/// `sotc --sparse-probe buffers`: transfers into and out of an unbound block
/// of a sparse buffer (sparseResidencyBuffer; the mirror windows' kind), each
/// on a device of its own: with non-resident strict, writes there are to be
/// dropped and reads to give zeros -- or does the device fault? The device
/// losses of 2026-11-14 stopped inside batch prologues' copies while mirror
/// blocks were being unbound.
fn unbound_buffer_tests() -> i32 {
    let tests: [(&str, u32); 6] = [
        ("copy into the bound block (control)", 0),
        ("copy into an unbound block", 1),
        ("fill of an unbound block", 2),
        ("update of an unbound block", 3),
        ("copy out of an unbound block", 4),
        ("copy across bound and unbound blocks", 5),
    ];
    let mut failed = false;
    for (name, kind) in tests {
        match unsafe { unbound_buffer_test(kind) } {
            Ok(r) => println!("{name}: {r}"),
            Err(e) => {
                failed = true;
                println!("{name}: {e}");
            }
        }
    }
    failed as i32
}

unsafe fn unbound_buffer_test(kind: u32) -> Result<String, String> {
    unsafe {
        let entry = ash::Entry::load().map_err(|e| format!("{e}"))?;
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(|e| format!("instance: {e}"))?;
        let pdevs = instance.enumerate_physical_devices().map_err(|e| format!("{e}"))?;
        let pdev = *pdevs.iter().find(|&&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).or(pdevs.first()).ok_or("no device")?;
        let qfs = instance.get_physical_device_queue_family_properties(pdev);
        let gfx = qfs.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::SPARSE_BINDING)).ok_or("no sparse graphics family")? as u32;
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(gfx).queue_priorities(&prio)];
        let df = vk::PhysicalDeviceFeatures::default().sparse_binding(true).sparse_residency_buffer(true);
        let device = instance.create_device(pdev, &vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_features(&df), None).map_err(|e| format!("device: {e}"))?;
        let queue = device.get_device_queue(gfx, 0);
        let mem_props = instance.get_physical_device_memory_properties(pdev);
        let find = |bits: u32, want: vk::MemoryPropertyFlags| (0..mem_props.memory_type_count).find(|&i| bits >> i & 1 != 0 && mem_props.memory_types[i as usize].property_flags.contains(want));
        // A sparse buffer of 4 blocks, block 0 bound.
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER;
        let sbuf = device
            .create_buffer(&vk::BufferCreateInfo::default().size(256 << 10).usage(usage).flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY), None)
            .map_err(|e| format!("sparse buffer: {e}"))?;
        let req = device.get_buffer_memory_requirements(sbuf);
        let block = req.alignment.max(64 << 10);
        let mt = find(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local type")?;
        let mem = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(block).memory_type_index(mt), None).map_err(|e| format!("{e}"))?;
        let binds = [vk::SparseMemoryBind { resource_offset: 0, size: block, memory: mem, memory_offset: 0, flags: vk::SparseMemoryBindFlags::empty() }];
        let bi = [vk::SparseBufferMemoryBindInfo::default().buffer(sbuf).binds(&binds)];
        let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("{e}"))?;
        device.queue_bind_sparse(queue, &[vk::BindSparseInfo::default().buffer_binds(&bi)], fence).map_err(|e| format!("bind: {e}"))?;
        device.wait_for_fences(&[fence], true, 5_000_000_000).map_err(|e| format!("bind wait: {e}"))?;
        device.reset_fences(&[fence]).ok();
        // A host buffer: source and destination of the copies.
        let hbuf = device.create_buffer(&vk::BufferCreateInfo::default().size(256 << 10).usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST), None).map_err(|e| format!("{e}"))?;
        let hreq = device.get_buffer_memory_requirements(hbuf);
        let hmt = find(hreq.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT).ok_or("no host memory")?;
        let hmem = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(hreq.size).memory_type_index(hmt), None).map_err(|e| format!("{e}"))?;
        device.bind_buffer_memory(hbuf, hmem, 0).map_err(|e| format!("{e}"))?;
        let hp = device.map_memory(hmem, 0, 256 << 10, vk::MemoryMapFlags::empty()).map_err(|e| format!("{e}"))? as *mut u8;
        std::ptr::write_bytes(hp, 0xAB, 256 << 10);
        let pool = device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gfx), None).map_err(|e| format!("{e}"))?;
        let cmd = device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(|e| format!("{e}"))?[0];
        device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).map_err(|e| format!("{e}"))?;
        let unb = 2 * block; // block 2: never bound
        match kind {
            0 => device.cmd_copy_buffer(cmd, hbuf, sbuf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 4096 }]),
            1 => device.cmd_copy_buffer(cmd, hbuf, sbuf, &[vk::BufferCopy { src_offset: 0, dst_offset: unb, size: 4096 }]),
            2 => device.cmd_fill_buffer(cmd, sbuf, unb, 4096, 0x1234_5678),
            3 => device.cmd_update_buffer(cmd, sbuf, unb, &[0x5Au8; 256]),
            4 => device.cmd_copy_buffer(cmd, sbuf, hbuf, &[vk::BufferCopy { src_offset: unb, dst_offset: 0, size: 4096 }]),
            _ => device.cmd_copy_buffer(cmd, hbuf, sbuf, &[vk::BufferCopy { src_offset: 0, dst_offset: block - 2048, size: 4096 }]),
        }
        device.end_command_buffer(cmd).map_err(|e| format!("{e}"))?;
        let cmds = [cmd];
        let t0 = std::time::Instant::now();
        let r = device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence).and_then(|_| device.wait_for_fences(&[fence], true, 5_000_000_000));
        let out = match r {
            Ok(()) => {
                let read = std::slice::from_raw_parts(hp, 4096);
                let note = if kind == 4 {
                    if read.iter().all(|&x| x == 0) { ", read zeros" } else { ", read NON-ZERO data" }
                } else {
                    ""
                };
                Ok(format!("completed in {:.2} ms{note}", t0.elapsed().as_secs_f64() * 1e3))
            }
            Err(vk::Result::TIMEOUT) => Err("TIMED OUT (5 s): the GPU hung".to_string()),
            Err(e) => Err(format!("FAILED: {e}")),
        };
        // (A lost device may still be destroyed.)
        let _ = device.device_wait_idle();
        device.destroy_command_pool(pool, None);
        device.destroy_fence(fence, None);
        device.destroy_buffer(hbuf, None);
        device.free_memory(hmem, None);
        device.destroy_buffer(sbuf, None);
        device.free_memory(mem, None);
        device.destroy_device(None);
        instance.destroy_instance(None);
        out
    }
}

/// `sotc --sparse-probe churn [seconds]`: sparse-buffer binding churn as the
/// mirror windows' trimming makes it (`tune mirror_trim 2`), without the
/// game: one bind call after every submission binds 32 free blocks of a
/// 256 MiB sparse buffer and unbinds 32 bound ones (their memory reused only
/// by a later call), while the submissions -- four in flight -- fill and
/// copy within blocks bound in their time (bound before the submission's
/// bind call, not unbound by it). Does the driver lose the device?
unsafe fn churn(secs: u64) -> Result<(), String> {
    unsafe {
        let entry = ash::Entry::load().map_err(|e| format!("{e}"))?;
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(|e| format!("instance: {e}"))?;
        let pdevs = instance.enumerate_physical_devices().map_err(|e| format!("{e}"))?;
        let pdev = *pdevs.iter().find(|&&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).or(pdevs.first()).ok_or("no device")?;
        let qfs = instance.get_physical_device_queue_family_properties(pdev);
        let gfx = qfs.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::SPARSE_BINDING)).ok_or("no sparse graphics family")? as u32;
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(gfx).queue_priorities(&prio)];
        let df = vk::PhysicalDeviceFeatures::default().sparse_binding(true).sparse_residency_buffer(true);
        let device = instance.create_device(pdev, &vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_features(&df), None).map_err(|e| format!("device: {e}"))?;
        let queue = device.get_device_queue(gfx, 0);
        let mem_props = instance.get_physical_device_memory_properties(pdev);
        let find = |bits: u32, want: vk::MemoryPropertyFlags| (0..mem_props.memory_type_count).find(|&i| bits >> i & 1 != 0 && mem_props.memory_types[i as usize].property_flags.contains(want));
        const NB: usize = 4096; // blocks of the sparse buffer (256 MiB of 64 KiB)
        const POOL: usize = 1024; // blocks of memory (64 MiB in 4 chunks)
        let sbuf = device
            .create_buffer(&vk::BufferCreateInfo::default().size(NB as u64 * (64 << 10)).usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER).flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY), None)
            .map_err(|e| format!("sparse buffer: {e}"))?;
        let req = device.get_buffer_memory_requirements(sbuf);
        let block = req.alignment.max(64 << 10);
        let mt = find(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local type")?;
        let chunks: Vec<vk::DeviceMemory> = (0..4).map(|_| device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(block * (POOL as u64 / 4)).memory_type_index(mt), None)).collect::<Result<_, _>>().map_err(|e| format!("{e}"))?;
        let mem_of = |k: usize| (chunks[k / (POOL / 4)], (k % (POOL / 4)) as u64 * block);
        let pool = device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gfx).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|e| format!("{e}"))?;
        const FLIGHT: usize = 4;
        let cmds = device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(FLIGHT as u32)).map_err(|e| format!("{e}"))?;
        let fences: Vec<vk::Fence> = (0..FLIGHT).map(|_| device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)).collect::<Result<_, _>>().map_err(|e| format!("{e}"))?;
        let sems: Vec<vk::Semaphore> = (0..FLIGHT).map(|_| device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)).collect::<Result<_, _>>().map_err(|e| format!("{e}"))?;
        // Bookkeeping: buffer block -> memory block; free memory blocks;
        // memory released by a bind call (reused after the next one).
        let mut at: Vec<Option<usize>> = vec![None; NB];
        let mut free: Vec<usize> = (0..POOL).collect();
        let mut released: Vec<usize> = Vec::new();
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let t0 = std::time::Instant::now();
        let (mut calls, mut subs, mut bound_n) = (0u64, 0u64, 0usize);
        let mut k = 0usize;
        while t0.elapsed().as_secs() < secs {
            let slot = k % FLIGHT;
            k += 1;
            match device.wait_for_fences(&[fences[slot]], true, 5_000_000_000) {
                Ok(()) => {}
                Err(e) => return Err(format!("after {:.1} s, {calls} bind calls, {subs} submissions: fence wait {e}", t0.elapsed().as_secs_f64())),
            }
            device.reset_fences(&[fences[slot]]).ok();
            // The blocks the work may touch: bound now and kept by this call.
            let mut keep: Vec<usize> = (0..NB).filter(|&i| at[i].is_some()).collect();
            // Unbind 32 bound blocks (not from `keep`'s used part), bind 32.
            let mut binds = Vec::new();
            for _ in 0..32 {
                if keep.len() <= 64 {
                    break;
                }
                let j = (next() as usize) % keep.len();
                let i = keep.swap_remove(j);
                let m = at[i].take().unwrap();
                released.push(m);
                bound_n -= 1;
                binds.push(vk::SparseMemoryBind { resource_offset: i as u64 * block, size: block, memory: vk::DeviceMemory::null(), memory_offset: 0, flags: vk::SparseMemoryBindFlags::empty() });
            }
            // (Memory released by the previous call is free again.)
            let mut newly = Vec::new();
            for _ in 0..32 {
                let Some(m) = free.pop() else { break };
                let i = loop {
                    let i = (next() as usize) % NB;
                    if at[i].is_none() && !binds.iter().any(|b| b.resource_offset == i as u64 * block) {
                        break i;
                    }
                };
                at[i] = Some(m);
                bound_n += 1;
                newly.push(i);
                let (mem, off) = mem_of(m);
                binds.push(vk::SparseMemoryBind { resource_offset: i as u64 * block, size: block, memory: mem, memory_offset: off, flags: vk::SparseMemoryBindFlags::empty() });
            }
            let bi = [vk::SparseBufferMemoryBindInfo::default().buffer(sbuf).binds(&binds)];
            let sig = [sems[slot]];
            device.queue_bind_sparse(queue, &[vk::BindSparseInfo::default().buffer_binds(&bi).signal_semaphores(&sig)], vk::Fence::null()).map_err(|e| format!("after {calls} calls: vkQueueBindSparse {e}"))?;
            calls += 1;
            // Memory this call unbound: free for the call after next.
            free.append(&mut released);
            // Work within blocks bound after this call (kept ones and new).
            keep.extend(newly);
            let cb = cmds[slot];
            device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| format!("{e}"))?;
            for _ in 0..48 {
                if keep.len() < 2 {
                    break;
                }
                let a = keep[(next() as usize) % keep.len()];
                let c = keep[(next() as usize) % keep.len()];
                if next() & 1 == 0 {
                    device.cmd_fill_buffer(cb, sbuf, a as u64 * block, block, next() as u32);
                } else if a != c {
                    device.cmd_copy_buffer(cb, sbuf, sbuf, &[vk::BufferCopy { src_offset: a as u64 * block, dst_offset: c as u64 * block, size: block }]);
                }
                let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
                device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[mb], &[], &[]);
            }
            device.end_command_buffer(cb).map_err(|e| format!("{e}"))?;
            let cbs = [cb];
            let ws = [sems[slot]];
            let wst = [vk::PipelineStageFlags::ALL_COMMANDS];
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&ws).wait_dst_stage_mask(&wst)], fences[slot]).map_err(|e| format!("after {calls} calls: vkQueueSubmit {e}"))?;
            subs += 1;
            if subs % 20000 == 0 {
                println!("sparse churn: {:.0} s, {calls} bind calls, {subs} submissions, {bound_n} blocks bound", t0.elapsed().as_secs_f64());
            }
        }
        let r = device.device_wait_idle();
        println!("sparse churn: {:.0} s, {calls} bind calls, {subs} submissions, the device {}", t0.elapsed().as_secs_f64(), if r.is_ok() { "fine" } else { "LOST" });
        for f in fences {
            device.destroy_fence(f, None);
        }
        for s in sems {
            device.destroy_semaphore(s, None);
        }
        device.destroy_command_pool(pool, None);
        device.destroy_buffer(sbuf, None);
        for c in chunks {
            device.free_memory(c, None);
        }
        device.destroy_device(None);
        instance.destroy_instance(None);
        r.map_err(|e| format!("device wait idle: {e}"))
    }
}

/// `sotc --sparse-probe churnfree [seconds]`: `churn` with the mirror block
/// pool's memory life -- blocks come from 4 MiB chunks allocated on demand;
/// a block an unbind released is free once the submission after that bind
/// call has completed (the unbind executed), and a chunk whose blocks are
/// all free is freed (one spare kept), as `BlockPool::trim` does under VRAM
/// pressure. Each submission also copies host-memory data into bound blocks
/// (the prologues' copy-ins). The stress losses of 2026-11-14 came 1-38 s
/// after such a free: does the driver lose the device on this pattern alone?
unsafe fn churn_free(secs: u64) -> Result<(), String> {
    unsafe {
        let entry = ash::Entry::load().map_err(|e| format!("{e}"))?;
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(|e| format!("instance: {e}"))?;
        let pdevs = instance.enumerate_physical_devices().map_err(|e| format!("{e}"))?;
        let pdev = *pdevs.iter().find(|&&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).or(pdevs.first()).ok_or("no device")?;
        let qfs = instance.get_physical_device_queue_family_properties(pdev);
        let gfx = qfs.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::SPARSE_BINDING)).ok_or("no sparse graphics family")? as u32;
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(gfx).queue_priorities(&prio)];
        let df = vk::PhysicalDeviceFeatures::default().sparse_binding(true).sparse_residency_buffer(true);
        let device = instance.create_device(pdev, &vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_features(&df), None).map_err(|e| format!("device: {e}"))?;
        let queue = device.get_device_queue(gfx, 0);
        let mem_props = instance.get_physical_device_memory_properties(pdev);
        let find = |bits: u32, want: vk::MemoryPropertyFlags| (0..mem_props.memory_type_count).find(|&i| bits >> i & 1 != 0 && mem_props.memory_types[i as usize].property_flags.contains(want));
        const NB: usize = 4096; // blocks of the sparse buffer (256 MiB of 64 KiB)
        const PER: usize = 64; // blocks a chunk (4 MiB)
        const TARGET: usize = 1536; // blocks kept bound (~96 MiB)
        let sbuf = device
            .create_buffer(&vk::BufferCreateInfo::default().size(NB as u64 * (64 << 10)).usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER).flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY), None)
            .map_err(|e| format!("sparse buffer: {e}"))?;
        let req = device.get_buffer_memory_requirements(sbuf);
        let block = req.alignment.max(64 << 10);
        let mt = find(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local type")?;
        // Host staging: the copy-ins' source.
        let hbuf = device.create_buffer(&vk::BufferCreateInfo::default().size(4 << 20).usage(vk::BufferUsageFlags::TRANSFER_SRC), None).map_err(|e| format!("{e}"))?;
        let hreq = device.get_buffer_memory_requirements(hbuf);
        let ht = find(hreq.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT).ok_or("no host type")?;
        let hmem = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(hreq.size).memory_type_index(ht), None).map_err(|e| format!("{e}"))?;
        device.bind_buffer_memory(hbuf, hmem, 0).map_err(|e| format!("{e}"))?;
        let hp = device.map_memory(hmem, 0, hreq.size, vk::MemoryMapFlags::empty()).map_err(|e| format!("{e}"))? as *mut u32;
        for i in 0..(hreq.size as usize / 4) {
            *hp.add(i) = i as u32 ^ 0x5A5A_5A5A;
        }
        let pool = device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gfx).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|e| format!("{e}"))?;
        const FLIGHT: usize = 4;
        let cmds = device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(FLIGHT as u32)).map_err(|e| format!("{e}"))?;
        let fences: Vec<vk::Fence> = (0..FLIGHT).map(|_| device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)).collect::<Result<_, _>>().map_err(|e| format!("{e}"))?;
        let sems: Vec<vk::Semaphore> = (0..FLIGHT).map(|_| device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)).collect::<Result<_, _>>().map_err(|e| format!("{e}"))?;
        // Chunks: memory, free slots, slots in use (bound or awaiting release).
        let mut chunks: Vec<Option<(vk::DeviceMemory, Vec<usize>, usize)>> = Vec::new();
        // Buffer block -> (chunk, slot); releases awaiting their submission.
        let mut at: Vec<Option<(usize, usize)>> = vec![None; NB];
        // (The submission that last used each block: unbound only once it
        // has completed, as the trim's blocks.)
        let mut last_use: Vec<u64> = vec![0; NB];
        // (A chunk being emptied, as the trim empties the pool's chunks: its
        // bound blocks unbound first, none bound from it, freed once all its
        // blocks' unbinds have executed.)
        let mut draining: Option<usize> = None;
        let mut releasing: Vec<(u64, usize, usize)> = Vec::new();
        let mut slot_sub: [u64; FLIGHT] = [0; FLIGHT];
        let mut rng: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let t0 = std::time::Instant::now();
        let (mut calls, mut subs, mut allocs, mut frees, mut bound_n) = (0u64, 0u64, 0u64, 0u64, 0usize);
        let mut done_sub = 0u64;
        let mut k = 0usize;
        while t0.elapsed().as_secs() < secs {
            let slot = k % FLIGHT;
            k += 1;
            match device.wait_for_fences(&[fences[slot]], true, 5_000_000_000) {
                Ok(()) => {}
                Err(e) => return Err(format!("after {:.1} s, {calls} bind calls, {subs} submissions, {allocs} chunks allocated, {frees} freed: fence wait {e}", t0.elapsed().as_secs_f64())),
            }
            device.reset_fences(&[fences[slot]]).ok();
            // (Submissions complete in order: this slot's was the oldest.)
            done_sub = done_sub.max(slot_sub[slot]);
            // Releases whose unbind executed: their slots free again.
            releasing.retain(|&(s, c, i)| {
                if s > done_sub {
                    return true;
                }
                if let Some(ch) = chunks[c].as_mut() {
                    ch.1.push(i);
                    ch.2 -= 1;
                }
                false
            });
            // Chunks with every slot free: the drained one freed, the others
            // beyond one spare too.
            if let Some(c) = draining.filter(|&c| chunks[c].as_ref().is_some_and(|ch| ch.2 == 0)) {
                if let Some((m, _, _)) = chunks[c].take() {
                    device.free_memory(m, None);
                    frees += 1;
                }
                draining = None;
            }
            let empty: Vec<usize> = (0..chunks.len()).filter(|&c| chunks[c].as_ref().is_some_and(|ch| ch.2 == 0)).collect();
            for &c in empty.iter().skip(1) {
                if let Some((m, _, _)) = chunks[c].take() {
                    device.free_memory(m, None);
                    frees += 1;
                }
            }
            // (A new drain every so often: the chunk with the fewest blocks in use.)
            if draining.is_none() && k % 64 == 0 {
                draining = (0..chunks.len()).filter(|&c| chunks[c].as_ref().is_some_and(|ch| ch.2 > 0)).min_by_key(|&c| chunks[c].as_ref().map_or(usize::MAX, |ch| ch.2));
            }
            let mut keep: Vec<usize> = (0..NB).filter(|&i| at[i].is_some()).collect();
            let mut binds = Vec::new();
            if let Some(dc) = draining {
                let mut n = 0;
                let mut j = 0;
                while j < keep.len() && n < 64 {
                    let i = keep[j];
                    if at[i].is_some_and(|(c, _)| c == dc) && last_use[i] <= done_sub {
                        keep.swap_remove(j);
                        let (c, s) = at[i].take().unwrap();
                        releasing.push((subs + 1, c, s));
                        bound_n -= 1;
                        n += 1;
                        binds.push(vk::SparseMemoryBind { resource_offset: i as u64 * block, size: block, memory: vk::DeviceMemory::null(), memory_offset: 0, flags: vk::SparseMemoryBindFlags::empty() });
                    } else {
                        j += 1;
                    }
                }
            }
            // Unbind 32 bound blocks (more when over the target).
            let n_un = if bound_n > TARGET { 64 } else { 32 };
            for _ in 0..n_un {
                if keep.len() <= 64 {
                    break;
                }
                let j = (next() as usize) % keep.len();
                if last_use[keep[j]] > done_sub {
                    continue;
                }
                let i = keep.swap_remove(j);
                let (c, s) = at[i].take().unwrap();
                // (Free once the submission after this call has completed.)
                releasing.push((subs + 1, c, s));
                bound_n -= 1;
                binds.push(vk::SparseMemoryBind { resource_offset: i as u64 * block, size: block, memory: vk::DeviceMemory::null(), memory_offset: 0, flags: vk::SparseMemoryBindFlags::empty() });
            }
            // Bind 32 (fewer when over the target), new chunks as needed.
            let n_b = if bound_n > TARGET { 16 } else { 32 };
            let mut newly = Vec::new();
            for _ in 0..n_b {
                let c = match (0..chunks.len()).find(|&c| Some(c) != draining && chunks[c].as_ref().is_some_and(|ch| !ch.1.is_empty())) {
                    Some(c) => c,
                    None => {
                        let m = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(block * PER as u64).memory_type_index(mt), None).map_err(|e| format!("chunk allocation: {e}"))?;
                        allocs += 1;
                        let ch = Some((m, (0..PER).rev().collect::<Vec<usize>>(), 0));
                        match chunks.iter().position(|c| c.is_none()) {
                            Some(c) => {
                                chunks[c] = ch;
                                c
                            }
                            None => {
                                chunks.push(ch);
                                chunks.len() - 1
                            }
                        }
                    }
                };
                let ch = chunks[c].as_mut().unwrap();
                let s = ch.1.pop().unwrap();
                ch.2 += 1;
                let i = loop {
                    let i = (next() as usize) % NB;
                    if at[i].is_none() && !binds.iter().any(|b| b.resource_offset == i as u64 * block) {
                        break i;
                    }
                };
                at[i] = Some((c, s));
                bound_n += 1;
                newly.push(i);
                binds.push(vk::SparseMemoryBind { resource_offset: i as u64 * block, size: block, memory: ch.0, memory_offset: s as u64 * block, flags: vk::SparseMemoryBindFlags::empty() });
            }
            let bi = [vk::SparseBufferMemoryBindInfo::default().buffer(sbuf).binds(&binds)];
            let sig = [sems[slot]];
            device.queue_bind_sparse(queue, &[vk::BindSparseInfo::default().buffer_binds(&bi).signal_semaphores(&sig)], vk::Fence::null()).map_err(|e| format!("after {calls} calls: vkQueueBindSparse {e}"))?;
            calls += 1;
            keep.extend(newly.iter().copied());
            let cb = cmds[slot];
            device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| format!("{e}"))?;
            let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            // (A prologue: a full barrier, then copy-ins into the new blocks.)
            device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[mb], &[], &[]);
            for &i in &newly {
                last_use[i] = subs + 1;
                let src = (next() % 64) * block;
                device.cmd_copy_buffer(cb, hbuf, sbuf, &[vk::BufferCopy { src_offset: src, dst_offset: i as u64 * block, size: block }]);
            }
            device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[mb], &[], &[]);
            for _ in 0..48 {
                if keep.len() < 2 {
                    break;
                }
                let a = keep[(next() as usize) % keep.len()];
                let c = keep[(next() as usize) % keep.len()];
                last_use[a] = subs + 1;
                last_use[c] = subs + 1;
                match next() % 3 {
                    0 => device.cmd_fill_buffer(cb, sbuf, a as u64 * block, block, next() as u32),
                    1 if a != c => device.cmd_copy_buffer(cb, sbuf, sbuf, &[vk::BufferCopy { src_offset: a as u64 * block, dst_offset: c as u64 * block, size: block }]),
                    _ => device.cmd_copy_buffer(cb, hbuf, sbuf, &[vk::BufferCopy { src_offset: (next() % 64) * block, dst_offset: a as u64 * block, size: block }]),
                }
                let tb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
                device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[tb], &[], &[]);
            }
            device.end_command_buffer(cb).map_err(|e| format!("{e}"))?;
            let cbs = [cb];
            let ws = [sems[slot]];
            let wst = [vk::PipelineStageFlags::ALL_COMMANDS];
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&ws).wait_dst_stage_mask(&wst)], fences[slot]).map_err(|e| format!("after {calls} calls: vkQueueSubmit {e}"))?;
            subs += 1;
            slot_sub[slot] = subs;
            if subs % 20000 == 0 {
                println!("sparse churnfree: {:.0} s, {calls} bind calls, {subs} submissions, {bound_n} blocks bound, chunks {} alive, {allocs} allocated, {frees} freed", t0.elapsed().as_secs_f64(), chunks.iter().filter(|c| c.is_some()).count());
            }
        }
        let r = device.device_wait_idle();
        println!("sparse churnfree: {:.0} s, {calls} bind calls, {subs} submissions, {allocs} chunks allocated, {frees} freed, the device {}", t0.elapsed().as_secs_f64(), if r.is_ok() { "fine" } else { "LOST" });
        for f in fences {
            device.destroy_fence(f, None);
        }
        for s in sems {
            device.destroy_semaphore(s, None);
        }
        device.destroy_command_pool(pool, None);
        device.destroy_buffer(sbuf, None);
        device.destroy_buffer(hbuf, None);
        device.free_memory(hmem, None);
        for (m, _, _) in chunks.into_iter().flatten() {
            device.free_memory(m, None);
        }
        device.destroy_device(None);
        instance.destroy_instance(None);
        r.map_err(|e| format!("device wait idle: {e}"))
    }
}
