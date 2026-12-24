//! What the device says about its own work, some time later: how many samples a group of draws left in their targets, when it
//! reached a place in a recording.

use super::{Commands, Gpu, err};
use ash::vk;
use parking_lot::Mutex;
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Query {
    /// Samples that passed every test between its beginning and its end.
    Samples,
    /// The device's clock, in its own units (`Caps::timestamps_ns`).
    Time,
    /// How small a tree can become (`Commands::ask_size`); only with `Caps::rays`.
    Size,
}

/// How many of each.
const COUNTS: [u32; 3] = [512, 16384, 4096];

/// How many draws' numbers can be asked for at a time (`Gpu::numbers`).
const NUMBERS: u32 = 256;

pub(crate) struct Queries {
    pools: [vk::QueryPool; 3],
    /// For `Gpu::numbers`: made when first asked, with the next one to use.
    numbers: Mutex<Option<(vk::QueryPool, u32)>>,
    /// Those longest out of use are taken first.
    free: Mutex<[VecDeque<u32>; 3]>,
}

impl Queries {
    pub fn new(dev: &ash::Device, rays: bool) -> Result<Queries, String> {
        let make = |ty, n| err("queries", unsafe { dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(ty).query_count(n), None) });
        let sizes = if rays { make(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, COUNTS[2])? } else { vk::QueryPool::null() };
        let pools = [make(vk::QueryType::OCCLUSION, COUNTS[0])?, make(vk::QueryType::TIMESTAMP, COUNTS[1])?, sizes];
        for (p, n) in pools.iter().zip(COUNTS).filter(|(p, _)| **p != vk::QueryPool::null()) {
            // SAFETY: new pools, unused.
            unsafe { dev.reset_query_pool(*p, 0, n) };
        }
        Ok(Queries { pools, numbers: Mutex::new(None), free: Mutex::new([0, 1, 2].map(|k| (0..if k == 2 && !rays { 0 } else { COUNTS[k] }).collect())) })
    }
    pub fn pool(&self, q: Query) -> vk::QueryPool {
        self.pools[q as usize]
    }
}

impl Gpu {
    /// A question to put into one recording. None: too many are open.
    pub fn query(&self, q: Query) -> Option<u32> {
        let at = self.queries.free.lock()[q as usize].pop_front()?;
        // SAFETY: nobody holds this one; its last answer has been read.
        unsafe { self.dev.reset_query_pool(self.queries.pools[q as usize], at, 1) };
        Some(at)
    }

    /// Its answer, once the device has got there; the question is over then.
    pub fn answer(&self, q: Query, at: u32) -> Option<u64> {
        let mut v = [0u64; 1];
        // SAFETY: plain query; `at` came from `query`.
        unsafe { self.dev.get_query_pool_results(self.queries.pools[q as usize], at, &mut v, vk::QueryResultFlags::TYPE_64) }.ok()?;
        self.queries.free.lock()[q as usize].push_back(at);
        Some(v[0])
    }
}

impl Gpu {
    /// A question that was never put into a recording.
    pub fn forget(&self, q: Query, at: u32) {
        self.queries.free.lock()[q as usize].push_back(at);
    }
}

/// For looking for faults (`GPU_NUMBERS=1`, where the device can): what it did with some draws.
#[derive(Clone, Copy, Debug, Default)]
pub struct Numbers {
    /// Vertices and primitives the draws' arguments and indices named.
    pub vertices: u64,
    pub primitives: u64,
    /// Times their vertex program ran.
    pub run: u64,
    /// Primitives that came to clipping, and that were left of them.
    pub clipped: u64,
    pub left: u64,
    /// Times their pixel program ran.
    pub pixels: u64,
}

impl Gpu {
    /// A place for the numbers of a group of draws; the last `NUMBERS` of them can be read.
    pub fn numbers(&self) -> Option<u32> {
        if !self.caps.numbers {
            return None;
        }
        let mut n = self.queries.numbers.lock();
        if n.is_none() {
            use vk::QueryPipelineStatisticFlags as F;
            let what = F::INPUT_ASSEMBLY_VERTICES | F::INPUT_ASSEMBLY_PRIMITIVES | F::VERTEX_SHADER_INVOCATIONS | F::CLIPPING_INVOCATIONS | F::CLIPPING_PRIMITIVES | F::FRAGMENT_SHADER_INVOCATIONS;
            // SAFETY: a new pool.
            let p = unsafe { self.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::PIPELINE_STATISTICS).query_count(NUMBERS).pipeline_statistics(what), None) }.ok()?;
            *n = Some((p, 0));
        }
        let (pool, next) = n.as_mut()?;
        let at = *next;
        *next = (*next + 1) % NUMBERS;
        // SAFETY: the one used longest ago, long done.
        unsafe { self.dev.reset_query_pool(*pool, at, 1) };
        Some(at)
    }
    /// Those numbers, once the device has got there.
    pub fn numbered(&self, at: u32) -> Option<Numbers> {
        let pool = self.queries.numbers.lock().as_ref()?.0;
        let mut v = [[0u64; 6]; 1];
        // SAFETY: plain query; `at` came from `numbers`.
        unsafe { self.dev.get_query_pool_results(pool, at, &mut v, vk::QueryResultFlags::TYPE_64) }.ok()?;
        let [vertices, primitives, run, clipped, left, pixels] = v[0];
        Some(Numbers { vertices, primitives, run, clipped, left, pixels })
    }
}

impl Commands {
    /// Starts or ends taking a group of draws' numbers: both inside one pass, or both outside.
    pub fn number(&mut self, at: u32, start: bool) {
        let Some(pool) = self.gpu().queries.numbers.lock().as_ref().map(|n| n.0) else { return };
        let d = &self.gpu().dev;
        // SAFETY: recording.
        unsafe {
            if start {
                d.cmd_begin_query(self.raw(), pool, at, vk::QueryControlFlags::empty());
            } else {
                d.cmd_end_query(self.raw(), pool, at);
            }
        }
    }

    /// Starts or ends counting samples. Both inside one pass, or both outside.
    pub fn count_samples(&mut self, at: u32, start: bool) {
        let (d, pool) = (&self.gpu().dev, self.gpu().queries.pools[0]);
        let exact = if self.gpu().caps.exact_samples { vk::QueryControlFlags::PRECISE } else { vk::QueryControlFlags::empty() };
        // SAFETY: recording.
        unsafe {
            if start {
                d.cmd_begin_query(self.raw(), pool, at, exact);
            } else {
                d.cmd_end_query(self.raw(), pool, at);
            }
        }
    }

    /// Notes when the device has finished all that comes before.
    pub fn note_time(&mut self, at: u32) {
        // SAFETY: recording.
        unsafe { self.gpu().dev.cmd_write_timestamp2(self.raw(), vk::PipelineStageFlags2::ALL_COMMANDS, self.gpu().queries.pools[1], at) };
    }
}
