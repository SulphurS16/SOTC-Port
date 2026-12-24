//! Which of the processor's cores the game runs on (from another port, its `crates/runtime/src/cores.rs`, 5995939, whose measurements these are:
//! on a Ryzen 9 5900X, two halves of six cores, 206 frames a second spread over everything, 260 with all of it on the six cores of one half, one thread each).
//!
//! A dozen of the program's threads hand a frame's work to one another all the time, and how fast that goes depends on where they run: two on one core (as most
//! cores run two threads) get in each other's way, and what one wrote reaches another many times as slowly across the halves of a processor that have a cache
//! each. Windows spreads them over everything there is.
//!
//! So the game can get a home (`choose`): the cores that share one cache, one thread each or two (`How`), if there are enough of them. It is said as a wish ("CPU
//! sets", made for this), which Windows may go beyond. Threads whose work can wait (`away`) stay out of there.
//!
//! Measured here on the same processor with nothing else on the PC (2026-12-24, the plain at 1280x720, in turns): 3.26 ms a frame spread over everything, 3.12 on
//! one half, 3.08 on one thread of each of its cores; 95 % of the frames within 4.81, 4.18 and 4.12 ms. At 2560x1440, where the graphics card is what counts,
//! 4.76, 4.71 and 4.67.
//!
//! `SOTC_CORES=home|half|all` (home); control command `cores home|half|all` for comparisons.

use parking_lot::RwLock;

/// A thread that a core can run at once.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Place {
    /// What Windows calls it.
    id: u32,
    /// Its number, its core's, its largest cache's and how much that holds.
    number: u32,
    core: u32,
    cache: u32,
    size: u64,
    /// The higher, the faster (processors with two kinds of cores).
    class: u8,
}

/// Cores a home has at least: the threads that work on a frame at the same time are the game's update, its four job workers, the frame builder and its crew.
const ENOUGH: usize = 6;

/// How much of the processor the game has: all of it; the cores that share one cache, with both their threads, or with one each.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum How {
    All,
    Half,
    Home,
}
impl How {
    pub fn parse(s: &str) -> Option<How> {
        match s {
            "all" => Some(How::All),
            "half" => Some(How::Half),
            "home" => Some(How::Home),
            _ => None,
        }
    }
}

/// The places of the game's home. None: there are too few cores to leave any out.
fn choose(all: &[Place]) -> Option<Vec<Place>> {
    let best = all.iter().map(|p| p.class).max()?;
    // One of each core, the first.
    let mut one: Vec<Place> = all.iter().filter(|p| p.class == best).copied().collect();
    one.sort_by_key(|p| p.number);
    let mut seen = Vec::new();
    one.retain(|p| !seen.contains(&p.core) && { seen.push(p.core); true });
    let mut caches: Vec<u32> = one.iter().map(|p| p.cache).collect();
    caches.sort_unstable();
    caches.dedup();
    // Of several halves the one with the most cache; else the last: other programs are mostly found on the first.
    let half = |c: u32| -> Vec<Place> { one.iter().filter(|p| p.cache == c).copied().collect() };
    let home = caches.iter().map(|c| half(*c)).filter(|h| h.len() >= ENOUGH).max_by_key(|h| h[0].size).unwrap_or_else(|| one.clone());
    (home.len() >= ENOUGH && home.len() < all.len()).then_some(home)
}

static HOME: RwLock<(Vec<u32>, Vec<u32>)> = RwLock::new((Vec::new(), Vec::new()));

/// The game goes home, or wherever Windows puts it.
pub fn settle(how: How) {
    let places = system::places();
    let mut home = choose(&places).filter(|_| how != How::All);
    if let (Some(h), How::Half) = (&mut home, how) {
        let cores: Vec<u32> = h.iter().map(|p| p.core).collect();
        *h = places.iter().filter(|p| cores.contains(&p.core)).copied().collect();
    }
    let ids = |l: &[Place]| l.iter().map(|p| p.id).collect::<Vec<_>>();
    match &home {
        Some(h) => {
            let rest: Vec<Place> = places.iter().filter(|p| !h.contains(p)).copied().collect();
            crate::info!("cores: the game on {} of {} places: {:?}", h.len(), places.len(), h.iter().map(|p| p.number).collect::<Vec<_>>());
            system::program(&ids(h));
            *HOME.write() = (ids(h), ids(&rest));
        }
        None => {
            crate::info!("cores: {} places, left to the system", places.len());
            system::program(&[]);
            *HOME.write() = Default::default();
        }
    }
}
/// At the program's start.
pub fn begin() {
    settle(std::env::var("SOTC_CORES").ok().and_then(|v| How::parse(&v)).unwrap_or(How::Home));
}

/// The calling thread's work can wait: it stays out of the game's home.
pub fn away() {
    system::thread(&HOME.read().1);
}

#[cfg(windows)]
mod system {
    use super::Place;
    use windows_sys::Win32::System::SystemInformation::*;
    use windows_sys::Win32::System::Threading::*;

    /// How much the largest cache of each logical processor holds.
    fn caches() -> Vec<(usize, u64)> {
        let mut l = Vec::new();
        // SAFETY: the buffer is as large as Windows says it has to be, and read record by record as it lays them out.
        unsafe {
            let mut n = 0;
            GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut n);
            let mut b = vec![0u64; (n as usize).div_ceil(8)];
            if GetLogicalProcessorInformationEx(RelationCache, b.as_mut_ptr() as _, &mut n) == 0 {
                return l;
            }
            let mut at = 0;
            while at < n as usize {
                let r = &*((b.as_ptr() as *const u8).add(at) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX);
                let c = &r.Anonymous.Cache;
                if c.Level == 3 {
                    l.push((c.Anonymous.GroupMask.Mask, c.CacheSize as u64));
                }
                at += r.Size.max(1) as usize;
            }
        }
        l
    }

    pub fn places() -> Vec<Place> {
        let caches = caches();
        let mut l = Vec::new();
        // SAFETY: as above.
        unsafe {
            let mut n = 0;
            GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut n, GetCurrentProcess(), 0);
            let mut b = vec![0u64; (n as usize).div_ceil(8)];
            if n == 0 || GetSystemCpuSetInformation(b.as_mut_ptr() as _, n, &mut n, GetCurrentProcess(), 0) == 0 {
                return l;
            }
            let mut at = 0;
            while at < n as usize {
                let r = &*((b.as_ptr() as *const u8).add(at) as *const SYSTEM_CPU_SET_INFORMATION);
                let c = &r.Anonymous.CpuSet;
                // (Past 64 of them there is a second group: the game stays in the first.)
                if r.Type == CpuSetInformation && c.Group == 0 {
                    let number = c.LogicalProcessorIndex as u32;
                    let size = caches.iter().find(|(m, _)| m >> number & 1 != 0).map_or(0, |c| c.1);
                    l.push(Place { id: c.Id, number, core: c.CoreIndex as u32, cache: c.LastLevelCacheIndex as u32, size, class: c.EfficiencyClass });
                }
                at += r.Size.max(1) as usize;
            }
        }
        l
    }
    pub fn program(ids: &[u32]) {
        // SAFETY: this program's own setting; none: it has no wish any more.
        unsafe { SetProcessDefaultCpuSets(GetCurrentProcess(), if ids.is_empty() { std::ptr::null() } else { ids.as_ptr() }, ids.len() as u32) };
    }
    pub fn thread(ids: &[u32]) {
        // SAFETY: the calling thread's own setting.
        unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), if ids.is_empty() { std::ptr::null() } else { ids.as_ptr() }, ids.len() as u32) };
    }
}
#[cfg(not(windows))]
mod system {
    pub fn places() -> Vec<super::Place> {
        Vec::new()
    }
    pub fn program(_: &[u32]) {}
    pub fn thread(_: &[u32]) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Cores of `threads` places each, `per` of them to a cache.
    fn cpu(cores: u32, threads: u32, per: u32, class: u8, from: u32) -> Vec<Place> {
        (0..cores * threads).map(|i| Place { id: 256 + from + i, number: from + i, core: from + i / threads * threads, cache: from + i / threads / per, size: 32 << 20, class }).collect()
    }
    fn numbers(l: &[Place]) -> Option<Vec<u32>> {
        choose(l).map(|h| h.iter().map(|p| p.number).collect())
    }

    #[test]
    fn one_half_one_thread_a_core() {
        // Two halves of six: the second, as the first is everybody's.
        assert_eq!(numbers(&cpu(12, 2, 6, 0, 0)), Some(vec![12, 14, 16, 18, 20, 22]));
        // The first has three times the cache.
        let mut l = cpu(16, 2, 8, 0, 0);
        l[..16].iter_mut().for_each(|p| p.size *= 3);
        assert_eq!(numbers(&l), Some(vec![0, 2, 4, 6, 8, 10, 12, 14]));
        // One half only, two threads a core.
        assert_eq!(numbers(&cpu(6, 2, 6, 0, 0)), Some(vec![0, 2, 4, 6, 8, 10]));
        // Halves of three or four: all cores, one thread each.
        assert_eq!(numbers(&cpu(8, 2, 4, 0, 0)).map(|h| h.len()), Some(8));
        // Eight fast cores and sixteen others: the fast ones.
        let mut l = cpu(8, 2, 8, 1, 0);
        l.extend(cpu(16, 1, 16, 0, 16).into_iter().map(|p| Place { cache: 0, ..p }));
        assert_eq!(numbers(&l), Some(vec![0, 2, 4, 6, 8, 10, 12, 14]));
    }
    #[test]
    fn small_processors_are_left_alone() {
        assert_eq!(numbers(&cpu(4, 2, 4, 0, 0)), None);
        assert_eq!(numbers(&cpu(6, 1, 6, 0, 0)), None);
        assert_eq!(numbers(&cpu(2, 1, 2, 0, 0)), None);
        assert_eq!(numbers(&[]), None);
    }
}
