//! Recording and submitting. One recording has one thread; different ones are made in parallel.

use super::pipeline::{compare_index, stencil_op};
use super::resources::{Buffer, Image, View, compare};
use super::{Gpu, Pipeline, err};
use crate::{Access, Load, Queue, RasterState, Rect, Region, Topology, Viewport};
use ash::vk;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::*};

pub(crate) struct Recorder {
    pub pool: vk::CommandPool,
    pub raw: vk::CommandBuffer,
    /// The queue its pool is for.
    pub queue: Queue,
    /// Begun so that it may be submitted more than once (`Gpu::commands_again`).
    pub again: bool,
    /// The most steps it was ever told to hold (`Gpu::commands_for`): the driver never takes a buffer's memory back, it stays as large as it once was.
    pub most: u32,
    /// Since when it waits to be used.
    pub idle: std::time::Instant,
}
/// How long a recording begun ahead waits for its use before its memory goes back to the driver. (After a place has loaded, dozens of them are left over.)
const IDLE: std::time::Duration = std::time::Duration::from_secs(3);

/// A recording's number among those begun (`rest`), until nobody can send it any more: sent as often as it may be, or thrown away.
struct Begun(&'static Gpu, u64);

impl Drop for Begun {
    fn drop(&mut self) {
        self.0.garbage.end(self.1);
    }
}

pub struct Commands {
    pub(crate) gpu: &'static Gpu,
    begun: Begun,
    queue: Queue,
    r: Option<Recorder>,
    pub(crate) cmd: vk::CommandBuffer,
    images: Vec<vk::ImageMemoryBarrier2<'static>>,
    /// Stages and accesses of memory barriers asked for since the last `barriers`.
    memory: vk::MemoryBarrier2<'static>,
    /// Something went where the processor reads it.
    read: bool,
}

// SAFETY: a recording moves between threads only as a whole.
unsafe impl Send for Commands {}

/// A finished recording, to submit once; one begun by `Gpu::commands_again` as often as it is asked for `again`.
pub struct Submission {
    r: Option<Arc<Recorder>>,
    gpu: &'static Gpu,
    /// (Shared by all that `again` makes of it: what it names stays until the last of them was sent. None: it names nothing, `bare`.)
    begun: Option<Arc<Begun>>,
    /// The driver had no memory for it: it must not be sent (`Commands::finish`).
    broken: bool,
    /// It needs nothing of what is sent with it (`apart`).
    apart: bool,
}
unsafe impl Send for Submission {}

/// How often a recording was left out for want of memory.
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
/// For so long work is offered to a driver that has no memory for it just now.
const PATIENT: std::time::Duration = std::time::Duration::from_secs(3);
/// `GPU_BREAKS=N`, a test: every so many recordings one is taken for one the driver had no memory for.
fn breaks() -> bool {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static N: AtomicU64 = AtomicU64::new(0);
    let every = *EVERY.get_or_init(|| std::env::var("GPU_BREAKS").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    every > 0 && N.fetch_add(1, Relaxed) % every == every - 1
}

/// What of a list goes to the card: all of it, or where a recording of it (or of what is sent with it) is missing, only what needs nothing of the others.
fn sent(l: &[Submission], broken: bool) -> Vec<vk::CommandBufferSubmitInfo<'static>> {
    l.iter().filter(|s| !s.broken && (!broken || s.apart)).filter_map(|s| s.r.as_ref()).map(|r| vk::CommandBufferSubmitInfo::default().command_buffer(r.raw)).collect()
}

impl Submission {
    /// The same commands, to be submitted once more, also while the device is at them already. None: not begun for that.
    pub fn again(&self) -> Option<Submission> {
        self.r.as_ref().filter(|r| r.again).map(|r| Submission { r: Some(r.clone()), gpu: self.gpu, begun: self.begun.clone(), broken: self.broken, apart: self.apart })
    }

    /// One that couldn't even be begun: what is sent with it is left out as if it had been one the driver had no memory for.
    pub fn missing(gpu: &'static Gpu) -> Submission {
        Submission { r: None, gpu, begun: None, broken: true, apart: false }
    }
    pub fn broken(&self) -> bool {
        self.broken
    }

    /// It needs nothing of what is sent with it (new data for the card, what is there already copied to a window, a clock's reading): it goes also where something of the rest is missing.
    pub fn apart(mut self) -> Submission {
        self.apart = true;
        self
    }

    /// The same, said to name nothing that could be let go (a wait alone): one that is kept for good holds nothing back so.
    pub fn bare(mut self) -> Submission {
        self.begun = None;
        self
    }
}

impl Drop for Submission {
    fn drop(&mut self) {
        if let Some(r) = self.r.take() {
            self.gpu.free_commands.lock().push((0, r));
        }
    }
}

/// A set of targets to draw into.
pub struct Pass<'a> {
    pub colors: [Option<(&'a View, Load)>; 8],
    /// The view, what happens to its depth and to its stencil, whether it is only tested against.
    pub depth: Option<(&'a View, Load, Load, bool)>,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
}

/// Stages, accesses and layout of an access. (Every image stays in the general layout but a window's: the programs find
/// textures by themselves, so nobody here knows which ones a draw reads.)
fn of(a: Access) -> (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    let shaders = S::PRE_RASTERIZATION_SHADERS | S::FRAGMENT_SHADER | S::COMPUTE_SHADER;
    let tests = S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
    match a {
        Access::Nothing => (S::NONE, A::NONE, L::UNDEFINED),
        Access::Read => (shaders, A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ, L::GENERAL),
        Access::Storage => (shaders, A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE, L::GENERAL),
        Access::Color => (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE, L::GENERAL),
        Access::Depth => (tests, A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE, L::GENERAL),
        Access::DepthRead => (tests | shaders, A::DEPTH_STENCIL_ATTACHMENT_READ | A::SHADER_SAMPLED_READ, L::GENERAL),
        Access::CopyFrom => (S::ALL_TRANSFER, A::TRANSFER_READ, L::GENERAL),
        Access::CopyTo => (S::ALL_TRANSFER, A::TRANSFER_WRITE, L::GENERAL),
        Access::Present => (S::NONE, A::NONE, L::PRESENT_SRC_KHR),
        Access::Input => (S::INDEX_INPUT | S::DRAW_INDIRECT | shaders, A::INDEX_READ | A::UNIFORM_READ | A::INDIRECT_COMMAND_READ | A::SHADER_STORAGE_READ, L::GENERAL),
        Access::Compute => (
            S::COMPUTE_SHADER | S::ALL_TRANSFER,
            A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::UNIFORM_READ | A::TRANSFER_READ | A::TRANSFER_WRITE,
            L::GENERAL,
        ),
        Access::Arguments => (S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ, L::GENERAL),
        Access::Indices => (S::INDEX_INPUT, A::INDEX_READ, L::GENERAL),
        Access::Work => (
            shaders | tests | S::COLOR_ATTACHMENT_OUTPUT | S::INDEX_INPUT | S::ALL_TRANSFER,
            A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::UNIFORM_READ | A::INDEX_READ | A::TRANSFER_READ | A::TRANSFER_WRITE
                | A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            L::GENERAL,
        ),
        Access::Build => (S::ACCELERATION_STRUCTURE_BUILD_KHR, A::ACCELERATION_STRUCTURE_READ_KHR | A::ACCELERATION_STRUCTURE_WRITE_KHR | A::SHADER_READ, L::UNDEFINED),
        Access::Trace => (shaders, A::ACCELERATION_STRUCTURE_READ_KHR, L::UNDEFINED),
        Access::Host => (S::HOST, A::HOST_READ, L::GENERAL),
        Access::All => (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE, L::GENERAL),
    }
}

const WRITES: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw() | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw() | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw() | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw() | vk::AccessFlags2::TRANSFER_WRITE.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
);

fn layers(i: &Image, r: &Region, aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers { aspect_mask: aspect & i.aspect, mip_level: r.mip, base_array_layer: r.layer, layer_count: r.layers }
}

/// What a queue that only copies knows of stages and accesses, and one that computes too.
const COPIES: (vk::PipelineStageFlags2, vk::AccessFlags2) = (
    vk::PipelineStageFlags2::from_raw(vk::PipelineStageFlags2::ALL_TRANSFER.as_raw() | vk::PipelineStageFlags2::ALL_COMMANDS.as_raw() | vk::PipelineStageFlags2::HOST.as_raw()),
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::TRANSFER_READ.as_raw() | vk::AccessFlags2::TRANSFER_WRITE.as_raw() | vk::AccessFlags2::MEMORY_READ.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw() | vk::AccessFlags2::HOST_READ.as_raw(),
    ),
);
const BESIDE: (vk::PipelineStageFlags2, vk::AccessFlags2) = (
    vk::PipelineStageFlags2::from_raw(
        vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw()
            | vk::PipelineStageFlags2::DRAW_INDIRECT.as_raw()
            | vk::PipelineStageFlags2::ALL_TRANSFER.as_raw()
            | vk::PipelineStageFlags2::ALL_COMMANDS.as_raw()
            | vk::PipelineStageFlags2::HOST.as_raw(),
    ),
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::SHADER_SAMPLED_READ.as_raw()
            | vk::AccessFlags2::SHADER_STORAGE_READ.as_raw()
            | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw()
            | vk::AccessFlags2::UNIFORM_READ.as_raw()
            | vk::AccessFlags2::INDIRECT_COMMAND_READ.as_raw()
            | vk::AccessFlags2::TRANSFER_READ.as_raw()
            | vk::AccessFlags2::TRANSFER_WRITE.as_raw()
            | vk::AccessFlags2::MEMORY_READ.as_raw()
            | vk::AccessFlags2::MEMORY_WRITE.as_raw(),
    ),
);

/// What pipelines a queue takes.
fn points(q: Queue) -> &'static [vk::PipelineBindPoint] {
    match q {
        Queue::Main => &[vk::PipelineBindPoint::GRAPHICS, vk::PipelineBindPoint::COMPUTE],
        Queue::Beside => &[vk::PipelineBindPoint::COMPUTE],
        Queue::Copies => &[],
    }
}

impl Gpu {
    /// A new recording.
    pub fn commands(&'static self) -> Result<Commands, String> {
        self.commands_on(Queue::Main)
    }

    /// A new recording for `queue` (`Queue::Main` where the device has no such one).
    pub fn commands_on(&'static self, queue: Queue) -> Result<Commands, String> {
        self.recording(queue, false, 0)
    }
    /// A new recording for the first queue that may be submitted several times (`Submission::again`).
    pub fn commands_again(&'static self) -> Result<Commands, String> {
        self.recording(Queue::Main, true, 0)
    }
    /// A new recording for about so many steps, large and small ones each out of buffers of their own kind. `again`: it may be submitted several times.
    pub fn commands_for(&'static self, queue: Queue, again: bool, steps: usize) -> Result<Commands, String> {
        self.recording(if again { Queue::Main } else { queue }, again, steps as u32)
    }

    fn recording(&'static self, queue: Queue, again: bool, steps: u32) -> Result<Commands, String> {
        let queue = self.there(queue);
        let ready = {
            let mut g = self.ready_commands.lock();
            // (The smallest that held so many before, else the largest; of those alike the one used last, so that the others come to rest. One that may be submitted several times will do
            // for once, where there is no other.)
            let fits = |r: &Recorder| if r.most >= steps { (0, r.most - steps) } else { (1, steps - r.most) };
            let of = |some: &dyn Fn(&Recorder) -> bool| g.iter().enumerate().rev().filter(|(_, r)| r.queue == queue && some(r)).min_by_key(|(_, r)| fits(r)).map(|x| x.0);
            let i = of(&|r| r.again == again).or_else(|| if again { None } else { of(&|_| true) });
            i.map(|i| g.remove(i))
        };
        let r = match ready {
            Some(r) => r,
            None => {
                let done = self.finished();
                let free = {
                    let mut g = self.free_commands.lock();
                    let mut found = None;
                    // (One submitted several times is there several times: free with the last.)
                    while found.is_none() {
                        let Some(i) = g.iter().position(|x| x.0 <= done && x.1.queue == queue) else { break };
                        found = Arc::try_unwrap(g.swap_remove(i).1).ok();
                    }
                    found
                };
                self.begin(free, queue, again)?
            }
        };
        let r = Recorder { most: r.most.max(steps), ..r };
        Ok(Commands { gpu: self, begun: Begun(self, self.garbage.begin()), queue, cmd: r.raw, r: Some(r), images: Vec::new(), memory: Default::default(), read: false })
    }

    /// Recordings that wait to be used, and those the device may still be at.
    pub fn recorders(&self) -> [usize; 2] {
        [self.ready_commands.lock().len(), self.free_commands.lock().len()]
    }
    /// Begins the recordings the device is done with again, ahead of who needs them.
    pub(crate) fn make_ready(&self) {
        let done = self.finished();
        let mut free = Vec::new();
        {
            let mut g = self.free_commands.lock();
            let mut i = 0;
            while i < g.len() {
                if g[i].0 <= done {
                    // (One submitted several times is there several times: free with the last.)
                    free.extend(Arc::try_unwrap(g.swap_remove(i).1).ok());
                } else {
                    i += 1;
                }
            }
        }
        let now = std::time::Instant::now();
        let old: Vec<Recorder> = {
            let mut g = self.ready_commands.lock();
            // (A few always stay.)
            let n = g.len().saturating_sub(6);
            let mut left = n;
            let mut out = Vec::new();
            let mut i = 0;
            while i < g.len() && left > 0 {
                left -= 1;
                if now.duration_since(g[i].idle) > IDLE { out.push(g.remove(i)) } else { i += 1 }
            }
            out
        };
        for r in old {
            // (**First its memory back, then the pool**: it waits here begun already. NVIDIA's driver, 621.40, hands the memory of a pool that goes with a recording under way to others while it is
            // still in use, and then the card is lost. Vulkan allows it. Found and proven by another port, 2026-12-26: its `examples/stress.rs` lost the card in six runs of six
            // the old way, within 64 seconds, and never so.)
            // SAFETY: begun and never sent: nothing uses it, and nobody records into it.
            unsafe {
                let _ = self.dev.reset_command_pool(r.pool, vk::CommandPoolResetFlags::RELEASE_RESOURCES);
                self.dev.destroy_command_pool(r.pool, None);
            }
        }
        let l: Vec<_> = free.into_iter().filter_map(|r| { let (q, again) = (r.queue, r.again); self.begin(Some(r), q, again) }.map_err(|e| crate::say(2, &e)).ok()).collect();
        self.ready_commands.lock().extend(l);
    }

    /// A recording begun: one the device is done with, or a new one.
    fn begin(&self, free: Option<Recorder>, queue: Queue, again: bool) -> Result<Recorder, String> {
        // SAFETY: a pool is reset and used only once the device has finished its commands.
        unsafe {
            let mut r = match free {
                Some(r) => {
                    err("reset commands", self.dev.reset_command_pool(r.pool, vk::CommandPoolResetFlags::empty()))?;
                    r
                }
                None => {
                    let pool = err("command pool", self.dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(self.families[queue as usize]).flags(vk::CommandPoolCreateFlags::TRANSIENT), None))?;
                    let raw = err("commands", self.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)))?[0];
                    Recorder { pool, raw, queue, again, most: 0, idle: std::time::Instant::now() }
                }
            };
            r.again = again;
            r.idle = std::time::Instant::now();
            let how = if again { vk::CommandBufferUsageFlags::SIMULTANEOUS_USE } else { vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT };
            err("begin commands", self.dev.begin_command_buffer(r.raw, &vk::CommandBufferBeginInfo::default().flags(how)))?;
            let cmd = r.raw;
            for &p in points(queue) {
                self.dev.cmd_bind_descriptor_sets(cmd, p, self.layout, 0, &[self.table.set], &[]);
            }
            Ok(r)
        }
    }

    /// Submits recordings in order as one; waits for what `wait` names first (an image to draw on), signals what `signal`
    /// names after. Returns the submission's number. They go to the first queue, after no work of the others'.
    pub fn submit(&self, l: Vec<Submission>, wait: &[vk::Semaphore], signal: Option<vk::Semaphore>) -> Result<u64, String> {
        self.submit_on(Queue::Main, l, 0, wait, signal)
    }

    /// Submits recordings of `queue` in order as one, once submission `after` and all before it are done, as far as they went to
    /// other queues (of its own a queue begins them in their order: what waits for what there is said by barriers).
    pub fn submit_on(&self, queue: Queue, l: Vec<Submission>, after: u64, wait: &[vk::Semaphore], signal: Option<vk::Semaphore>) -> Result<u64, String> {
        let queue = self.there(queue);
        let infos = sent(&l, l.iter().any(|s| s.broken));
        let mut waits: Vec<_> = wait.iter().map(|&s| vk::SemaphoreSubmitInfo::default().semaphore(s).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)).collect();
        let q = self.queue.lock();
        let n = self.submitted.load(Acquire) + 1;
        let done = self.finished.load(Acquire);
        for (k, l) in self.open.lock().iter().enumerate().filter(|x| x.0 != queue as usize) {
            if let Some(&v) = l.iter().rev().find(|&&x| x <= after).filter(|&&v| v > done) {
                waits.push(vk::SemaphoreSubmitInfo::default().semaphore(self.timelines[k]).value(v).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
            }
        }
        let mut signals = vec![vk::SemaphoreSubmitInfo::default().semaphore(self.timelines[queue as usize]).value(n).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        if let Some(s) = signal {
            signals.push(vk::SemaphoreSubmitInfo::default().semaphore(s).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
        }
        // (Which frame's work it is, for Reflex.)
        let frame = self.frame.load(Relaxed);
        let mut belongs = vk::LatencySubmissionPresentIdNV::default().present_id(frame);
        let info = vk::SubmitInfo2::default().command_buffer_infos(&infos).wait_semaphore_infos(&waits).signal_semaphore_infos(&signals);
        let info = [if self.caps.reflex && frame != 0 { info.push_next(&mut belongs) } else { info }];
        self.hand(q[queue as usize], &info)?;
        self.open.lock()[queue as usize].push_back(n);
        self.submitted.store(n, Release);
        drop(q);
        let mut g = self.free_commands.lock();
        for mut s in l {
            g.extend(s.r.take().map(|r| (n, r)));
        }
        Ok(n)
    }

    /// Hands work to a queue that is held. A driver without memory for it just now took nothing of it: it is offered again for a while.
    fn hand(&self, q: vk::Queue, info: &[vk::SubmitInfo2]) -> Result<(), String> {
        let from = std::time::Instant::now();
        let mut refused = 0;
        loop {
            // SAFETY: the queue is held by the caller; the recordings are finished and submitted once.
            let r = unsafe { self.dev.queue_submit2(q, info, vk::Fence::null()) };
            if !matches!(r, Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY)) || from.elapsed() >= PATIENT {
                super::kept_long("handing work to the card", from, || if refused > 0 { format!(", {refused} times the driver had no memory for it") } else { String::new() });
            }
            refused += 1;
            match r {
                Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY) if from.elapsed() < PATIENT => std::thread::sleep(std::time::Duration::from_millis(5)),
                Err(vk::Result::ERROR_DEVICE_LOST) => {
                    self.lost();
                    return err("submit", r);
                }
                _ => return err("submit", r),
            }
        }
    }

    /// Submits several lists of recordings, each to its queue in their order there; one that names an earlier one of another queue
    /// begins once that is done, and the first of `Queue::Main`'s after all that was submitted to the queue beside it before. The
    /// last of `Queue::Main`'s waits for `wait` besides (an image to draw on) and signals `signal`. Returns the last one's number.
    ///
    /// One call for each queue: what one waits for may come to the device after it.
    pub fn submit_pieces(&self, l: Vec<(Queue, Vec<Submission>, Option<usize>)>, wait: &[vk::Semaphore], signal: Option<vk::Semaphore>) -> Result<u64, String> {
        const ALL: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::ALL_COMMANDS;
        let l: Vec<_> = l.into_iter().map(|(q, c, a)| (self.there(q) as usize, c, a)).collect();
        let last_main = l.iter().rposition(|p| p.0 == Queue::Main as usize);
        let broken = l.iter().any(|p| p.1.iter().any(|s| s.broken));
        let raw: Vec<Vec<_>> = l.iter().map(|p| sent(&p.1, broken)).collect();
        let q = self.queue.lock();
        let first = self.submitted.load(Acquire) + 1;
        let done = self.finished.load(Acquire);
        let before = self.open.lock().each_ref().map(|l| l.back().copied().unwrap_or(0));
        let mut begun = [false; 3];
        let (mut waits, mut signals) = (vec![], vec![]);
        for (i, (k, _, after)) in l.iter().enumerate() {
            let on = |k: usize, v: u64| vk::SemaphoreSubmitInfo::default().semaphore(self.timelines[k]).value(v).stage_mask(ALL);
            let mut w = vec![];
            if let Some((a, other)) = after.map(|a| (a, l[a].0)).filter(|x| x.1 != *k) {
                w.push(on(other, first + a as u64));
            }
            // (A queue's first of them: after what the others were given before, but for what it waits for already.)
            if !std::mem::replace(&mut begun[*k], true) {
                for o in (0..3).filter(|o| o != k && before[*o] > done && after.is_none()) {
                    w.push(on(o, before[o]));
                }
            }
            let mut s = vec![on(*k, first + i as u64)];
            if Some(i) == last_main {
                w.extend(wait.iter().map(|&s| vk::SemaphoreSubmitInfo::default().semaphore(s).stage_mask(ALL)));
                s.extend(signal.map(|s| vk::SemaphoreSubmitInfo::default().semaphore(s).stage_mask(ALL)));
            }
            waits.push(w);
            signals.push(s);
        }
        let mut given = false;
        for k in 0..3 {
            let frame = self.frame.load(Relaxed);
            let mut belongs: Vec<_> = (0..l.len()).filter(|&i| l[i].0 == k).map(|_| vk::LatencySubmissionPresentIdNV::default().present_id(frame)).collect();
            let info: Vec<_> = (0..l.len())
                .filter(|&i| l[i].0 == k)
                .zip(&mut belongs)
                .map(|(i, b)| {
                    let s = vk::SubmitInfo2::default().command_buffer_infos(&raw[i]).wait_semaphore_infos(&waits[i]).signal_semaphore_infos(&signals[i]);
                    if self.caps.reflex && frame != 0 { s.push_next(b) } else { s }
                })
                .collect();
            if info.is_empty() {
                continue;
            }
            if let Err(e) = self.hand(q[k], &info) {
                // (Another queue has its part already, and its numbers can't be given twice.)
                if given {
                    self.lost();
                }
                return Err(e);
            }
            given = true;
        }
        {
            let mut o = self.open.lock();
            for (i, p) in l.iter().enumerate() {
                o[p.0].push_back(first + i as u64);
            }
        }
        let n = first + l.len() as u64 - 1;
        self.submitted.store(n, Release);
        drop(q);
        let mut g = self.free_commands.lock();
        for (i, p) in l.into_iter().enumerate() {
            for mut s in p.1 {
                g.extend(s.r.take().map(|r| (first + i as u64, r)));
            }
        }
        Ok(n)
    }

    /// Before the program ends: the card gets nothing more, and finishes what it is at (a program that ends in the middle leaves it to the driver to clean up everything at once). False: not in
    /// that time. (From another port, 2026-12-24.)
    pub fn last(&'static self, most: std::time::Duration) -> bool {
        let Some(q) = self.queue.try_lock_for(most) else { return false };
        // (For good: nobody submits any more.)
        std::mem::forget(q);
        let (to, done) = std::sync::mpsc::channel();
        // SAFETY: the queues are this thread's alone from now on.
        std::thread::spawn(move || to.send(unsafe { self.dev.device_wait_idle() }.is_ok()));
        done.recv_timeout(most).unwrap_or(false)
    }

    pub(crate) fn with_queue<T>(&self, f: impl FnOnce(vk::Queue) -> T) -> T {
        let q = self.queue.lock();
        f(q[0])
    }

    /// Runs `f` while nobody else uses any queue of the device: for another maker's library that uses one itself, and for whoever waits for all of them.
    pub fn alone<T>(&self, f: impl FnOnce() -> T) -> T {
        let _q = self.queue.lock();
        f()
    }
}

impl Commands {
    pub fn finish(mut self) -> Submission {
        if self.read {
            self.buffers(Access::CopyTo, Access::Host);
        }
        self.barriers();
        // SAFETY: the recording was begun by `commands`.
        // (**One the driver had no memory for must not be sent**: it may hold work without what that needs, and the card is lost with it (another port, 2026-12-25). Nor may the
        // others of its list without it: they go by what it was to make (arguments, how many of something), and the card was lost just as well (run 20261226-021642). So the frame is left out,
        // `sent`, and the picture before it stays for its time.)
        let mut r = unsafe { self.gpu.dev.end_command_buffer(self.cmd) };
        if breaks() {
            r = Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        }
        if let Err(e) = r {
            let n = LEFT_OUT.fetch_add(1, Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                crate::say(2, &format!("the driver couldn't finish a recording ({e}): what it belongs to is left out ({n} so far)"));
            }
        }
        Submission { r: self.r.take().map(Arc::new), gpu: self.gpu, begun: Some(Arc::new(self.begun)), broken: r.is_err(), apart: false }
    }

    pub fn gpu(&self) -> &'static Gpu {
        self.gpu
    }
    pub(crate) fn raw(&self) -> vk::CommandBuffer {
        self.cmd
    }
    /// Runs a compute program of the port's own, with `words` as its constants.
    pub fn compute(&mut self, p: &Pipeline, words: &[u32], x: u32, y: u32, z: u32) {
        self.pipeline(p);
        self.words(0, words);
        self.dispatch(x, y, z);
    }

    /// Lets another maker's library record, outside any pass, after the barriers asked for. Nothing set before holds after it
    /// but the table.
    pub fn lend(&mut self, f: impl FnOnce(vk::CommandBuffer)) {
        self.barriers();
        f(self.cmd);
        for &p in points(self.queue) {
            // SAFETY: as when the recording was begun.
            unsafe { self.gpu.dev.cmd_bind_descriptor_sets(self.cmd, p, self.gpu.layout, 0, &[self.gpu.table.set], &[]) };
        }
    }

    // --- Ordering -----------------------------------------------------------------------------------------------------

    /// `of`, as far as this recording's queue knows it.
    fn of(&self, a: Access) -> (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout) {
        let (s, x, l) = of(a);
        match self.queue {
            Queue::Main => (s, x, l),
            Queue::Beside => (s & BESIDE.0, x & BESIDE.1, l),
            Queue::Copies => (s & COPIES.0, x & COPIES.1, l),
        }
    }

    /// The queue it is for.
    pub fn queue(&self) -> Queue {
        self.queue
    }

    /// Asks for an image (all of it) to go from one access to another; `barriers` carries it out.
    pub fn image(&mut self, i: &Image, from: Access, to: Access) {
        // (Two changes of one image have an order only in two barriers. Levels of it, all changed at once, don't meet.)
        if self.images.iter().any(|b| b.image == i.raw && b.subresource_range.level_count == vk::REMAINING_MIP_LEVELS) {
            self.barriers();
        }
        let ((s0, a0, l0), (s1, a1, l1)) = (self.of(from), self.of(to));
        self.images.push(
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(s0)
                .src_access_mask(a0 & WRITES)
                .dst_stage_mask(s1)
                .dst_access_mask(a1)
                .old_layout(l0)
                .new_layout(l1)
                .image(i.raw)
                .subresource_range(vk::ImageSubresourceRange { aspect_mask: i.aspect, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS }),
        );
    }

    /// An image of a window's, taken for what is copied into it: whatever was on it before doesn't matter, but the card may wait for it (`Presented::wait`), so it changes behind that.
    pub fn taken(&mut self, i: &Image) {
        self.image(i, Access::Nothing, Access::CopyTo);
        self.images.last_mut().unwrap().src_stage_mask = vk::PipelineStageFlags2::ALL_COMMANDS;
    }

    /// The same for one mip level of an image.
    pub fn image_mip(&mut self, i: &Image, mip: u32, from: Access, to: Access) {
        if self.images.iter().any(|b| b.image == i.raw && b.subresource_range.base_mip_level == mip) {
            self.barriers();
        }
        self.image(i, from, to);
        let r = &mut self.images.last_mut().unwrap().subresource_range;
        (r.base_mip_level, r.level_count) = (mip, 1);
    }

    /// Asks for the results of one kind of access to buffers to be seen by another.
    pub fn buffers(&mut self, from: Access, to: Access) {
        let ((s0, a0, _), (mut s1, mut a1, _)) = (self.of(from), self.of(to));
        // (Where the device makes commands itself from lists, it reads them as indirect arguments are read, in a stage of its
        // own.)
        if self.gpu.caps.generated && s1.contains(vk::PipelineStageFlags2::DRAW_INDIRECT) {
            s1 |= vk::PipelineStageFlags2::from_raw(super::generated::PREPROCESS_STAGE);
            a1 |= vk::AccessFlags2::from_raw(super::generated::PREPROCESS_READ);
        }
        self.memory.src_stage_mask |= s0;
        self.memory.src_access_mask |= a0 & WRITES;
        self.memory.dst_stage_mask |= s1;
        self.memory.dst_access_mask |= a1;
    }

    pub fn has_barriers(&self) -> bool {
        !self.images.is_empty() || !self.memory.src_stage_mask.is_empty()
    }

    /// Carries out what was asked for. Not within a pass.
    pub fn barriers(&mut self) {
        if !self.has_barriers() {
            return;
        }
        let m = [self.memory];
        let mut d = vk::DependencyInfo::default().image_memory_barriers(&self.images);
        if !self.memory.src_stage_mask.is_empty() {
            d = d.memory_barriers(&m);
        }
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_pipeline_barrier2(self.cmd, &d) };
        self.images.clear();
        self.memory = Default::default();
    }

    // --- Passes and state ---------------------------------------------------------------------------------------------

    pub fn begin(&mut self, p: &Pass) {
        self.barriers();
        let load = |l: Load| match l {
            Load::Keep => vk::AttachmentLoadOp::LOAD,
            Load::Discard => vk::AttachmentLoadOp::DONT_CARE,
            Load::Clear(_) => vk::AttachmentLoadOp::CLEAR,
        };
        let n = p.colors.iter().rposition(|c| c.is_some()).map_or(0, |i| i + 1);
        let colors: Vec<_> = p.colors[..n]
            .iter()
            .map(|c| match c {
                None => vk::RenderingAttachmentInfo::default(),
                Some((v, l)) => {
                    let a = vk::RenderingAttachmentInfo::default().image_view(v.raw).image_layout(vk::ImageLayout::GENERAL).load_op(load(*l)).store_op(vk::AttachmentStoreOp::STORE);
                    if let Load::Clear(c) = l { a.clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: *c } }) } else { a }
                }
            })
            .collect();
        let mut info = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: p.width, height: p.height } }).layer_count(p.layers.max(1)).color_attachments(&colors);
        let ds = |v: &View, l: Load, ro: bool| {
            let a = vk::RenderingAttachmentInfo::default()
                .image_view(v.raw)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(load(l))
                .store_op(if ro { vk::AttachmentStoreOp::NONE } else { vk::AttachmentStoreOp::STORE });
            if let Load::Clear(c) = l { a.clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: c[0], stencil: c[1] as u32 } }) } else { a }
        };
        let (d, s);
        if let Some((v, dl, sl, ro)) = p.depth {
            d = ds(v, dl, ro);
            s = ds(v, sl, ro);
            info = info.depth_attachment(&d);
            if v.desc.format.depth().class() == crate::FormatClass::DepthStencil {
                info = info.stencil_attachment(&s);
            }
        }
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_begin_rendering(self.cmd, &info) };
    }

    pub fn end(&mut self) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_end_rendering(self.cmd) };
    }

    /// Clears targets of the pass under way.
    pub fn clear_targets(&mut self, colors: &[(u32, [f32; 4])], depth: Option<f32>, stencil: Option<u8>, area: Rect, layers: u32) {
        let mut l: Vec<_> = colors.iter().map(|&(i, c)| vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::COLOR, color_attachment: i, clear_value: vk::ClearValue { color: vk::ClearColorValue { float32: c } } }).collect();
        let mut aspect = vk::ImageAspectFlags::empty();
        if depth.is_some() {
            aspect |= vk::ImageAspectFlags::DEPTH;
        }
        if stencil.is_some() {
            aspect |= vk::ImageAspectFlags::STENCIL;
        }
        if !aspect.is_empty() {
            l.push(vk::ClearAttachment { aspect_mask: aspect, color_attachment: 0, clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: depth.unwrap_or(0.0), stencil: stencil.unwrap_or(0) as u32 } } });
        }
        let r = [vk::ClearRect { rect: rect(area), base_array_layer: 0, layer_count: layers.max(1) }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_clear_attachments(self.cmd, &l, &r) };
    }

    pub fn pipeline(&mut self, p: &Pipeline) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_bind_pipeline(self.cmd, if p.compute { vk::PipelineBindPoint::COMPUTE } else { vk::PipelineBindPoint::GRAPHICS }, p.raw) };
    }

    pub fn topology(&mut self, t: Topology) {
        let t = super::pipeline::topology(t);
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_set_primitive_topology(self.cmd, t) };
    }

    /// Viewports and scissors, as many of each. y points up in clip space (Direct3D's way), whatever the interface's own is.
    pub fn viewports(&mut self, v: &[Viewport], s: &[Rect]) {
        let mut vs = [vk::Viewport::default(); 16];
        let mut ss = [vk::Rect2D::default(); 16];
        for (i, (v, r)) in v.iter().zip(s).enumerate().take(16) {
            vs[i] = vk::Viewport { x: v.x, y: v.y + v.height, width: v.width.max(1.0), height: -v.height, min_depth: v.min.clamp(0.0, 1.0), max_depth: v.max.clamp(0.0, 1.0) };
            if v.height == 0.0 {
                vs[i].height = -1.0;
            }
            ss[i] = rect(*r);
        }
        let n = v.len().clamp(1, 16);
        // SAFETY: recording.
        unsafe {
            self.gpu.dev.cmd_set_viewport_with_count(self.cmd, &vs[..n]);
            self.gpu.dev.cmd_set_scissor_with_count(self.cmd, &ss[..n]);
        }
    }

    /// Culling, depth, stencil and bias; what equals `last` isn't recorded again.
    pub fn raster(&mut self, s: &RasterState, last: Option<&RasterState>) {
        let d = &self.gpu.dev;
        let c = self.cmd;
        // SAFETY: recording.
        unsafe {
            let new = |f: fn(&RasterState, &RasterState) -> bool| last.is_none_or(|l| !f(s, l));
            if new(|a, b| (a.cull_front, a.cull_back) == (b.cull_front, b.cull_back)) {
                let mut m = vk::CullModeFlags::NONE;
                if s.cull_front {
                    m |= vk::CullModeFlags::FRONT;
                }
                if s.cull_back {
                    m |= vk::CullModeFlags::BACK;
                }
                d.cmd_set_cull_mode(c, m);
            }
            if new(|a, b| a.front_ccw == b.front_ccw) {
                d.cmd_set_front_face(c, if s.front_ccw { vk::FrontFace::COUNTER_CLOCKWISE } else { vk::FrontFace::CLOCKWISE });
            }
            if new(|a, b| a.bias == b.bias) {
                let on = s.bias[0] != 0.0 || s.bias[2] != 0.0;
                d.cmd_set_depth_bias_enable(c, on);
                if on {
                    d.cmd_set_depth_bias(c, s.bias[0], s.bias[1], s.bias[2]);
                }
            }
            if new(|a, b| (a.depth_test, a.depth_write, a.depth_compare) == (b.depth_test, b.depth_write, b.depth_compare)) {
                d.cmd_set_depth_test_enable(c, s.depth_test);
                d.cmd_set_depth_write_enable(c, s.depth_test && s.depth_write);
                d.cmd_set_depth_compare_op(c, compare(s.depth_compare));
            }
            if new(|a, b| (a.stencil, a.stencil_read, a.stencil_write, a.front, a.back, a.stencil_ref) == (b.stencil, b.stencil_read, b.stencil_write, b.front, b.back, b.stencil_ref)) {
                d.cmd_set_stencil_test_enable(c, s.stencil);
                if s.stencil {
                    for (face, f) in [(vk::StencilFaceFlags::FRONT, s.front), (vk::StencilFaceFlags::BACK, s.back)] {
                        d.cmd_set_stencil_op(c, face, stencil_op(f.ops[0]), stencil_op(f.ops[2]), stencil_op(f.ops[1]), compare_index(f.compare));
                    }
                }
                let both = vk::StencilFaceFlags::FRONT_AND_BACK;
                if !s.stencil && last.is_none() {
                    d.cmd_set_stencil_op(c, both, vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::CompareOp::ALWAYS);
                }
                d.cmd_set_stencil_compare_mask(c, both, s.stencil_read as u32);
                d.cmd_set_stencil_write_mask(c, both, s.stencil_write as u32);
                d.cmd_set_stencil_reference(c, both, s.stencil_ref as u32);
            }
        }
    }

    /// No culling, no depth, no stencil: a plain draw of one's own.
    pub fn plain_state(&mut self) {
        let face = crate::StencilFace { ops: [0; 3], compare: 7 };
        let s = RasterState {
            cull_front: false,
            cull_back: false,
            front_ccw: false,
            bias: [0.0; 3],
            depth_test: false,
            depth_write: false,
            depth_compare: crate::Compare::Always,
            stencil: false,
            stencil_read: 255,
            stencil_write: 255,
            front: face,
            back: face,
            stencil_ref: 0,
        };
        self.raster(&s, None);
        self.blend_constants([0.0; 4]);
        if self.gpu.caps.dynamic_clamp {
            self.clamp_depth(false);
        }
    }

    /// Depth beyond the viewport's range clamped instead of cut off (`Caps::dynamic_clamp`).
    pub fn clamp_depth(&mut self, on: bool) {
        // SAFETY: recording.
        unsafe { self.gpu.dynamic.cmd_set_depth_clamp_enable(self.cmd, on) };
    }

    pub fn blend_constants(&mut self, c: [f32; 4]) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_set_blend_constants(self.cmd, &c) };
    }

    // --- Resources of draws and dispatches ----------------------------------------------------------------------------

    /// Words of push constants from word `at` on.
    pub fn words(&mut self, at: u32, w: &[u32]) {
        // SAFETY: recording; the words are plain data.
        unsafe { self.gpu.dev.cmd_push_constants(self.cmd, self.gpu.layout, vk::ShaderStageFlags::ALL, at * 4, std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4)) };
    }

    pub fn index_buffer(&mut self, b: &Buffer, offset: u64, wide: bool) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_bind_index_buffer(self.cmd, b.raw, offset, if wide { vk::IndexType::UINT32 } else { vk::IndexType::UINT16 }) };
    }

    // --- Work ---------------------------------------------------------------------------------------------------------

    pub fn draw(&mut self, count: u32, instances: u32, first: u32, first_instance: u32) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_draw(self.cmd, count, instances, first, first_instance) };
    }
    pub fn draw_indexed(&mut self, count: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_draw_indexed(self.cmd, count, instances, first, base, first_instance) };
    }
    /// `count` draws whose arguments lie `stride` bytes apart.
    pub fn draw_indirect(&mut self, b: &Buffer, offset: u64, indexed: bool, count: u32, stride: u32) {
        // SAFETY: recording.
        unsafe { if indexed { self.gpu.dev.cmd_draw_indexed_indirect(self.cmd, b.raw, offset, count, stride) } else { self.gpu.dev.cmd_draw_indirect(self.cmd, b.raw, offset, count, stride) } };
    }
    /// As many indexed draws as the word at `at` in `counts` says, no more than `most`.
    pub fn draw_counted(&mut self, b: &Buffer, offset: u64, counts: &Buffer, at: u64, most: u32, stride: u32) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_draw_indexed_indirect_count(self.cmd, b.raw, offset, counts.raw, at, most, stride) };
    }
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_dispatch(self.cmd, x, y, z) };
    }
    pub fn dispatch_indirect(&mut self, b: &Buffer, offset: u64) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_dispatch_indirect(self.cmd, b.raw, offset) };
    }

    // --- Copies (images in CopyFrom and CopyTo) -----------------------------------------------------------------------

    pub fn copy_buffer(&mut self, from: &Buffer, at: u64, to: &Buffer, offset: u64, size: u64) {
        let r = [vk::BufferCopy { src_offset: at, dst_offset: offset, size }];
        self.read |= to.read;
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_copy_buffer(self.cmd, from.raw, to.raw, &r) };
    }

    /// From a buffer whose rows are `row` texels (0: tight) to an image.
    pub fn copy_to_image(&mut self, from: &Buffer, at: u64, row: u32, rows: u32, to: &Image, r: &Region, stencil: bool) {
        let c = [self.buffer_image(at, row, rows, to, r, stencil)];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_copy_buffer_to_image(self.cmd, from.raw, to.raw, vk::ImageLayout::GENERAL, &c) };
    }
    pub fn copy_from_image(&mut self, from: &Image, r: &Region, to: &Buffer, at: u64, stencil: bool) {
        let c = [self.buffer_image(at, 0, 0, from, r, stencil)];
        self.read |= to.read;
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_copy_image_to_buffer(self.cmd, from.raw, vk::ImageLayout::GENERAL, to.raw, &c) };
    }
    fn buffer_image(&self, at: u64, row: u32, rows: u32, i: &Image, r: &Region, stencil: bool) -> vk::BufferImageCopy {
        let aspect = if stencil { vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH };
        vk::BufferImageCopy {
            buffer_offset: at,
            buffer_row_length: row,
            buffer_image_height: rows,
            image_subresource: layers(i, r, aspect),
            image_offset: vk::Offset3D { x: r.offset[0], y: r.offset[1], z: r.offset[2] },
            image_extent: vk::Extent3D { width: r.size[0], height: r.size[1], depth: r.size[2] },
        }
    }

    pub fn copy_image(&mut self, from: &Image, a: &Region, to: &Image, b: &Region) {
        let all = vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let c = [vk::ImageCopy {
            src_subresource: layers(from, a, all),
            src_offset: vk::Offset3D { x: a.offset[0], y: a.offset[1], z: a.offset[2] },
            dst_subresource: layers(to, b, all),
            dst_offset: vk::Offset3D { x: b.offset[0], y: b.offset[1], z: b.offset[2] },
            extent: vk::Extent3D { width: a.size[0], height: a.size[1], depth: a.size[2] },
        }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_copy_image(self.cmd, from.raw, vk::ImageLayout::GENERAL, to.raw, vk::ImageLayout::GENERAL, &c) };
    }

    pub fn resolve(&mut self, from: &Image, a: &Region, to: &Image, b: &Region) {
        let c = [vk::ImageResolve {
            src_subresource: layers(from, a, vk::ImageAspectFlags::COLOR),
            src_offset: vk::Offset3D::default(),
            dst_subresource: layers(to, b, vk::ImageAspectFlags::COLOR),
            dst_offset: vk::Offset3D::default(),
            extent: vk::Extent3D { width: a.size[0], height: a.size[1], depth: 1 },
        }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_resolve_image(self.cmd, from.raw, vk::ImageLayout::GENERAL, to.raw, vk::ImageLayout::GENERAL, &c) };
    }

    /// Scales part of an image into part of another.
    pub fn blit(&mut self, from: &Image, a: &Region, to: &Image, b: &Region, linear: bool) {
        let o = |r: &Region| [vk::Offset3D { x: r.offset[0], y: r.offset[1], z: r.offset[2] }, vk::Offset3D { x: r.offset[0] + r.size[0] as i32, y: r.offset[1] + r.size[1] as i32, z: r.offset[2] + r.size[2] as i32 }];
        let c = [vk::ImageBlit { src_subresource: layers(from, a, from.aspect), src_offsets: o(a), dst_subresource: layers(to, b, to.aspect), dst_offsets: o(b) }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_blit_image(self.cmd, from.raw, vk::ImageLayout::GENERAL, to.raw, vk::ImageLayout::GENERAL, &c, if linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST }) };
    }

    /// Clears mip `mip` of `layers` layers of a colour image in CopyTo.
    pub fn clear_color(&mut self, i: &Image, mip: u32, layers: u32, c: [f32; 4]) {
        let r = [vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: mip, level_count: 1, base_array_layer: 0, layer_count: layers }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_clear_color_image(self.cmd, i.raw, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: c }, &r) };
    }

    pub fn fill_buffer(&mut self, b: &Buffer, offset: u64, size: u64, word: u32) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_fill_buffer(self.cmd, b.raw, offset, size & !3, word) };
    }

    /// Writes a few words into a buffer, in order with the copies around it.
    pub fn write_buffer(&mut self, b: &Buffer, offset: u64, words: &[u32]) {
        self.read |= b.read;
        // SAFETY: recording; the words are plain data.
        unsafe { self.gpu.dev.cmd_update_buffer(self.cmd, b.raw, offset, std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4)) };
    }

    /// Clears layers of one level of a colour image; `whole`: the numbers are whole ones, by their bits.
    pub fn clear_image(&mut self, i: &Image, mip: u32, layer: u32, layers: u32, c: [f32; 4], whole: bool) {
        let r = [vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: mip, level_count: 1, base_array_layer: layer, layer_count: layers }];
        let v = if whole { vk::ClearColorValue { uint32: c.map(|x| x as u32) } } else { vk::ClearColorValue { float32: c } };
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_clear_color_image(self.cmd, i.raw, vk::ImageLayout::GENERAL, &v, &r) };
    }

    /// The same for depth, stencil or both.
    pub fn clear_depth(&mut self, i: &Image, mip: u32, layer: u32, layers: u32, depth: Option<f32>, stencil: Option<u8>) {
        let mut aspect = vk::ImageAspectFlags::empty();
        if depth.is_some() {
            aspect |= vk::ImageAspectFlags::DEPTH;
        }
        if stencil.is_some() {
            aspect |= vk::ImageAspectFlags::STENCIL;
        }
        let r = [vk::ImageSubresourceRange { aspect_mask: aspect & i.aspect, base_mip_level: mip, level_count: 1, base_array_layer: layer, layer_count: layers }];
        let v = vk::ClearDepthStencilValue { depth: depth.unwrap_or(0.0), stencil: stencil.unwrap_or(0) as u32 };
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_clear_depth_stencil_image(self.cmd, i.raw, vk::ImageLayout::GENERAL, &v, &r) };
    }

    /// Names what follows until `label_end`, for frame debuggers.
    pub fn label(&mut self, name: &str) {
        if let Some(d) = &self.gpu.debug_dev {
            let n = std::ffi::CString::new(name).unwrap_or_default();
            // SAFETY: recording.
            unsafe { d.cmd_begin_debug_utils_label(self.cmd, &vk::DebugUtilsLabelEXT::default().label_name(&n)) };
        }
    }
    pub fn label_end(&mut self) {
        if let Some(d) = &self.gpu.debug_dev {
            // SAFETY: recording.
            unsafe { d.cmd_end_debug_utils_label(self.cmd) };
        }
    }
}

fn rect(r: Rect) -> vk::Rect2D {
    vk::Rect2D { offset: vk::Offset2D { x: r.x.max(0), y: r.y.max(0) }, extent: vk::Extent2D { width: r.width, height: r.height } }
}
