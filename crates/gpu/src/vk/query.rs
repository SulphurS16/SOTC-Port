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
}

/// How many of each.
const COUNTS: [u32; 2] = [512, 16384];

pub(crate) struct Queries {
    pools: [vk::QueryPool; 2],
    /// Those longest out of use are taken first.
    free: Mutex<[VecDeque<u32>; 2]>,
}

impl Queries {
    pub fn new(dev: &ash::Device) -> Result<Queries, String> {
        let make = |ty, n| err("queries", unsafe { dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(ty).query_count(n), None) });
        let pools = [make(vk::QueryType::OCCLUSION, COUNTS[0])?, make(vk::QueryType::TIMESTAMP, COUNTS[1])?];
        for (p, n) in pools.iter().zip(COUNTS) {
            // SAFETY: new pools, unused.
            unsafe { dev.reset_query_pool(*p, 0, n) };
        }
        Ok(Queries { pools, free: Mutex::new(COUNTS.map(|n| (0..n).collect())) })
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

impl Commands {
    /// Starts or ends counting samples. Not within a pass.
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
