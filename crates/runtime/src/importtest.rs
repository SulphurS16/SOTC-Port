//! `sotc --import-selftest [seconds] [ww|plain|section] [MiB chunks] [prot]`: host
//! memory imported into Vulkan in fixed chunks (VK_EXT_external_memory_host)
//! under GPU fills and copies in place, a CPU thread writing other chunks
//! meanwhile and -- with `ww` -- write-watch harvests of the whole range, as
//! guest memory sees them (STATUS gap 9: the in-place fill and copy before
//! the zero-copy mode's device loss). `ww`: private memory with write watch
//! (as the guest's), `plain`: private memory without it, `section`: a
//! pagefile-backed section's view; `prot`: the CPU's access to each
//! operation's range taken away (PAGE_NOACCESS) while the GPU writes it, as
//! lazy write-backs leave GPU-written pages. Every GPU result is checked in
//! host memory; the device's state is reported at the end.

use ash::vk;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_ALL_ACCESS, GetWriteWatch, MEM_COMMIT, MEM_RESERVE, MapViewOfFile, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
};

const MEM_WRITE_WATCH: u32 = 0x0020_0000;
const WRITE_WATCH_FLAG_RESET: u32 = 1;

/// A small deterministic generator (xorshift).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// A multiple of 4 below `n`.
    fn dword(&mut self, n: u64) -> u64 {
        (self.next() % (n / 4)) * 4
    }
}

pub fn run(args: &[String]) -> i32 {
    let secs: u64 = args.first().and_then(|s| s.parse().ok()).unwrap_or(30);
    let mode = args.get(1).map(String::as_str).unwrap_or("ww");
    let chunk_mib: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let prot = args.iter().any(|a| a == "prot");
    let mut protected = 0u64;
    // (The host-memory extension's device side is created with the
    // zero-copy switch; this test needs it.)
    unsafe { std::env::set_var("SOTC_ZERO_COPY", "1") };
    if let Err(e) = crate::gpu::vk::init() {
        eprintln!("Vulkan: {e}");
        return 3;
    }
    let c = crate::gpu::vk::ctx();
    if c.ext_host.is_none() {
        eprintln!("VK_EXT_external_memory_host is not available");
        return 3;
    }
    let chunk = chunk_mib << 20;
    // Chunks 0-1: the GPU's (fills, copies, checked); 2-3: the CPU writer's.
    let nchunks = 4u64;
    let total = chunk * nchunks;
    let base = unsafe {
        match mode {
            "section" => {
                let h = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, (total >> 32) as u32, total as u32, std::ptr::null());
                if h.is_null() {
                    eprintln!("CreateFileMappingW failed");
                    return 3;
                }
                MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, total as usize).Value as u64
            }
            "plain" => VirtualAlloc(std::ptr::null(), total as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as u64,
            _ => VirtualAlloc(std::ptr::null(), total as usize, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as u64,
        }
    };
    if base == 0 {
        eprintln!("allocating {total:#x} bytes ({mode}) failed");
        return 3;
    }
    println!("import selftest: {mode}, {nchunks} chunks of {chunk_mib} MiB at {base:#x}, {secs} s");
    let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER;
    let mut chunks = Vec::new();
    for i in 0..nchunks {
        match c.import_host(base + i * chunk, chunk, usage) {
            Ok(b) => chunks.push(b),
            Err(e) => {
                eprintln!("import of chunk {i}: {e}");
                return 2;
            }
        }
    }
    let (dev, dev_mem) = match c.device_buffer(chunk, usage) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("device buffer: {e}");
            return 3;
        }
    };
    let (pool, cmd, fence) = unsafe {
        let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).expect("command pool");
        let cmd = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("command buffer")[0];
        let fence = c.device.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
        (pool, cmd, fence)
    };
    // The CPU writer: the other chunks, continuously.
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let writer = {
        let stop = stop.clone();
        let (lo, n) = (base + 2 * chunk, 2 * chunk);
        std::thread::spawn(move || {
            let mut r = Rng(0x9E37_79B9_7F4A_7C15);
            let mut writes = 0u64;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                let off = r.dword(n);
                unsafe { std::ptr::write_volatile((lo + off) as *mut u32, r.next() as u32) };
                writes += 1;
            }
            writes
        })
    };
    let mut r = Rng(0x2545_F491_4F6C_DD1D);
    let t0 = std::time::Instant::now();
    let (mut ops, mut bad, mut harvests, mut harvested) = (0u64, 0u64, 0u64, 0u64);
    let mut ww_buf: Vec<usize> = vec![0; (total >> 12) as usize];
    let mut result = 0;
    while t0.elapsed().as_secs() < secs {
        // One operation on a GPU chunk: a fill in place, a copy in place from
        // the other GPU chunk, or a round trip through the device buffer.
        let (g, h) = if r.next() & 1 == 0 { (0usize, 1usize) } else { (1, 0) };
        let off = r.dword(chunk - 4);
        let size = (r.dword((chunk - off).min(1 << 20)) + 4).min(chunk - off);
        let pattern = r.next() as u32;
        let op = r.next() % 3;
        // (`prot`: the range's pages closed to the CPU while the GPU writes
        // them; for a copy, after the CPU has set its source.)
        let pages = ((base + g as u64 * chunk + off) & !0xFFF, ((base + g as u64 * chunk + off + size + 0xFFF) & !0xFFF));
        let close = |on: bool| {
            let mut old = 0u32;
            unsafe { VirtualProtect(pages.0 as _, (pages.1 - pages.0) as usize, if on { PAGE_NOACCESS } else { PAGE_READWRITE }, &mut old) != 0 }
        };
        unsafe {
            c.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).ok();
            let bar = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            match op {
                0 => c.device.cmd_fill_buffer(cmd, chunks[g].0, off, size, pattern),
                1 => {
                    // (The source first set by the CPU: copied as is.)
                    for k in 0..size / 4 {
                        std::ptr::write_volatile((base + h as u64 * chunk + off + k * 4) as *mut u32, pattern ^ k as u32);
                    }
                    c.device.cmd_copy_buffer(cmd, chunks[h].0, chunks[g].0, &[vk::BufferCopy { src_offset: off, dst_offset: off, size }]);
                }
                _ => {
                    c.device.cmd_fill_buffer(cmd, dev, off, size, pattern);
                    c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[bar], &[], &[]);
                    c.device.cmd_copy_buffer(cmd, dev, chunks[g].0, &[vk::BufferCopy { src_offset: off, dst_offset: off, size }]);
                }
            }
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[bar.dst_access_mask(vk::AccessFlags::HOST_READ)], &[], &[]);
            c.device.end_command_buffer(cmd).ok();
            if prot && close(true) {
                protected += 1;
            }
            if let Err(e) = c.submit_cmds(&[cmd], &[], &[], fence) {
                eprintln!("submit after {ops} operations: {e}");
                result = 1;
                break;
            }
            if let Err(e) = c.device.wait_for_fences(&[fence], true, 5_000_000_000) {
                eprintln!("wait after {ops} operations (op {op}, chunk {g}, {off:#x}+{size:#x}): {e}");
                result = 1;
                break;
            }
            c.device.reset_fences(&[fence]).ok();
            c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).ok();
        }
        if prot {
            close(false);
        }
        // The result in host memory.
        let at = base + g as u64 * chunk + off;
        let wrong = (0..size / 4).filter(|&k| {
            let v = unsafe { std::ptr::read_volatile((at + k * 4) as *const u32) };
            v != if op == 1 { pattern ^ k as u32 } else { pattern }
        });
        let n = wrong.count() as u64;
        if n != 0 && bad < 8 {
            eprintln!("op {op} on chunk {g} {off:#x}+{size:#x}: {n} dwords wrong");
        }
        bad += (n != 0) as u64;
        ops += 1;
        // (`ww`: the runtime's harvests -- reset as they go -- every 16.)
        if mode == "ww" && ops % 16 == 0 {
            let mut count = ww_buf.len();
            let mut gran = 0u32;
            let rr = unsafe { GetWriteWatch(WRITE_WATCH_FLAG_RESET, base as _, total as usize, ww_buf.as_mut_ptr() as *mut *mut core::ffi::c_void, &mut count, &mut gran) };
            if rr == 0 {
                harvests += 1;
                harvested += count as u64;
            }
        }
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let writes = writer.join().unwrap_or(0);
    // (`atomics`: buffer atomics of a translated GCN program on an imported
    // chunk -- the title's particle kernels count with them -- each lane's
    // dword checked.)
    if result == 0 && args.iter().any(|a| a == "atomics") {
        let before: Vec<u32> = (0..64u64).map(|k| unsafe { std::ptr::read_volatile((base + k * 4) as *const u32) }).collect();
        let (rounds, groups) = (64u32, 256u32);
        match crate::selftest::atomics_on(chunks[0].0, 64 * 4, rounds, groups) {
            Ok(()) => {
                let wrong = (0..64u64).filter(|&k| unsafe { std::ptr::read_volatile((base + k * 4) as *const u32) } != before[k as usize].wrapping_add(rounds * groups * k as u32)).count();
                println!("import selftest: atomics on imported memory: {} of 64 dwords wrong", wrong);
                if wrong != 0 {
                    result = 1;
                }
            }
            Err(e) => {
                println!("import selftest: atomics on imported memory: {e}");
                result = 1;
            }
        }
    }
    let lost = unsafe { c.device.device_wait_idle() }.err();
    println!(
        "import selftest: {ops} operations in {:.1} s, {bad} with wrong results; CPU writes {writes}; write-watch harvests {harvests} ({harvested} pages); ranges closed to the CPU while written {protected}; device {}",
        t0.elapsed().as_secs_f64(),
        lost.map_or("fine".to_string(), |e| format!("{e}"))
    );
    unsafe {
        c.device.destroy_fence(fence, None);
        c.device.destroy_command_pool(pool, None);
        for (b, m) in chunks {
            c.device.destroy_buffer(b, None);
            c.device.free_memory(m, None);
        }
        c.device.destroy_buffer(dev, None);
        c.device.free_memory(dev_mem, None);
    }
    if result == 0 && bad != 0 { 1 } else { result }
}
