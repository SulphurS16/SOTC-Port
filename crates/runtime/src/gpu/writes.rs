//! Write tracking for texture validation.
//!
//! Textures sourced from guest memory must be re-uploaded when the title
//! changes their memory. Hashing every texture whenever it might have
//! changed (once per submission) cost a third of the GPU thread in gameplay.
//! The guest range is reserved with `MEM_WRITE_WATCH`, so the OS records
//! which pages are written; a texture is hashed again only when pages in its
//! range were written after it was last validated. Writes the GPU makes into
//! imported guest memory (in-place shader stores) bypass the CPU's page
//! tables and are registered when recorded: they stamp the same pages (whole
//! 4 MiB chunks at once for large ranges).
//!
//! Validation queries (`changed_since`, `cpu_changed_since`) collect the
//! OS's records for whole 64 KiB blocks, each at most once per CPU epoch:
//! within an epoch the renderer treats CPU-written memory as a snapshot (a
//! texture validated in it is not checked again), so later checks of other
//! ranges in a block read the page stamps instead of calling into the
//! kernel (~0.43 us per call; textures and vertex data share blocks).

use super::cpuwatch;
use super::lazywb;
use super::render::FastMap;
use crate::mem;

const PAGE_SHIFT: u32 = 12;
/// Pages are stamped in 4 MiB chunks (1024 host pages).
const CHUNK_SHIFT: u32 = 22;
const CHUNK_PAGES: usize = 1 << (CHUNK_SHIFT - PAGE_SHIFT);
/// Write-watch queries cover 64 KiB blocks (64 per chunk).
const BLOCK_SHIFT: u32 = 16;
const CHUNK_BLOCKS: usize = 1 << (CHUNK_SHIFT - BLOCK_SHIFT);
const BLOCK_PAGES: usize = 1 << (BLOCK_SHIFT - PAGE_SHIFT);
/// Consecutive unwritten queries after which a block is armed (made
/// read-only, cpuwatch.rs), doubled for each time it was written while armed
/// (`tune arm_after`).
fn arm_after() -> u32 {
    crate::tune::get(crate::tune::ARM_AFTER).clamp(1, 64) as u32
}

/// Arms the blocks [lo, hi) where it can (`cpuwatch::arm`), appending
/// (lo, hi, armed) parts: with `tune arm_split` (off) a run refused whole -
/// a page in it not committed read-write, a lazy write-back range
/// overlapping - is split in halves down to single blocks. In Valus's arena
/// ~25,000 blocks a second qualified and were refused (run
/// 20261024-165507), but they were unmapped memory in the bulk rounds'
/// merged gaps: refused one by one as well, the splits only cost time.
fn arm_parts(lo: u64, hi: u64, out: &mut smallvec::SmallVec<[(u64, u64, bool); 8]>) {
    if cpuwatch::arm(lo << BLOCK_SHIFT, hi << BLOCK_SHIFT) {
        out.push((lo, hi, true));
    } else if hi - lo == 1 || crate::tune::get(crate::tune::ARM_SPLIT) == 0 {
        out.push((lo, hi, false));
    } else {
        let mid = lo + (hi - lo) / 2;
        arm_parts(lo, mid, out);
        arm_parts(mid, hi, out);
    }
}

/// Per chunk: blocks armed (one bit each), and per block its consecutive
/// unwritten queries and how often it was written while armed.
struct Watch {
    armed: u64,
    clean: [u16; CHUNK_BLOCKS],
    strikes: [u8; CHUNK_BLOCKS],
    /// Blocks whose last arming was refused (`tune ww_pretend`, measurement
    /// only: left out of queries while it is on).
    refused: u64,
}

struct Chunk {
    /// Highest stamp of any page in the chunk.
    max: u64,
    /// Stamp of the last write covering the whole chunk.
    whole: u64,
    /// Stamp of the last registered GPU write covering each whole 64 KiB
    /// block (`tune block_stamps`): a page's stamp is the newer of its own
    /// and its block's (and `whole`).
    blocks: [u64; CHUNK_BLOCKS],
    /// Stamp of the last harvest that found each page written, or of the last
    /// GPU write to it (0 = never).
    pages: Box<[u64; CHUNK_PAGES]>,
    /// Stamp of the last harvest that found each page written (CPU writes
    /// only) and the highest of them.
    cpu: Box<[u64; CHUNK_PAGES]>,
    cpu_max: u64,
}

impl Chunk {
    fn new() -> Chunk {
        Chunk { max: 0, whole: 0, blocks: [0; CHUNK_BLOCKS], pages: Box::new([0; CHUNK_PAGES]), cpu: Box::new([0; CHUNK_PAGES]), cpu_max: 0 }
    }
}

/// SOTC_PERF: validation harvests that queried blocks: calls, kernel calls
/// (runs, or runs bridged: `tune ww_bridge`), pages queried, written pages
/// found, calls that found none.
pub static HV_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
/// SOTC_PERF: bulk queries at round starts (`tune ww_bulk`): rounds, kernel
/// calls, pages queried, written pages found.
pub static BULK_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// SOTC_PERF: block queries left out because the lazy write-back keeps the
/// block inaccessible (`tune lazy_skip`).
pub static LAZY_SKIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// SOTC_PERF: wall time (ns) of bulk rounds, validation harvests (their
/// queries) and cold-block arming, lock waits and kernel calls included.
pub static WW_TIMES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// SOTC_PERF: blocks the queries covered, for cold-block arming: written,
/// clean but below the arming threshold (no strikes / after strikes - the
/// strikes summed in [3]), armed when queried, armed now, refused.
pub static ARM_STATS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];
/// SOTC_PERF: pages of blocks whose arming was refused: all, inside the lazy
/// write-back's tracked ranges, and of those protected (inaccessible).
pub static REFUSED_PAGES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// SOTC_PERF timing of a write-tracker phase into `WW_TIMES[i]`.
struct Timed(usize, Option<std::time::Instant>);

impl Timed {
    fn new(i: usize) -> Timed {
        Timed(i, super::render::perf_on().then(std::time::Instant::now))
    }
}

impl Drop for Timed {
    fn drop(&mut self) {
        if let Some(t0) = self.1 {
            WW_TIMES[self.0].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// A queue class's validations since the stamp they need last changed
/// (`WriteTracker::bulk_round`): that stamp and the block ranges they asked
/// for.
#[derive(Default)]
struct Round {
    required: u64,
    asked: Vec<(u64, u64)>,
}

/// The write tracker's stamp counter as of now, for threads without its
/// lock (`prepahead`'s stale-result diagnostics, `tune stale_diag`).
pub static SEQ_NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Each chunk's newest stamp (`Chunk::max`, `Chunk::whole`), direct-mapped
/// (chunks sharing a slot keep their maximum) and readable without the
/// memory model's lock: `written_since_maybe`.
const CHUNK_SLOTS: usize = 16384;
static CHUNK_MAX: [std::sync::atomic::AtomicU64; CHUNK_SLOTS] = [const { std::sync::atomic::AtomicU64::new(0) }; CHUNK_SLOTS];

fn note_chunk_max(c: u64, s: u64) {
    CHUNK_MAX[c as usize % CHUNK_SLOTS].fetch_max(s, std::sync::atomic::Ordering::Release);
}

/// Whether registered writes (GPU, and CPU writes harvested) after stamp
/// `since` may overlap [addr, addr+len): false means `gpu_written_since`
/// would say no, without the memory model's lock.
pub fn written_since_maybe(addr: u64, len: u64, since: u64) -> bool {
    let hi = addr + len.max(1);
    let mut c = addr >> CHUNK_SHIFT;
    while (c << CHUNK_SHIFT) < hi {
        if CHUNK_MAX[c as usize % CHUNK_SLOTS].load(std::sync::atomic::Ordering::Acquire) > since {
            return true;
        }
        c += 1;
    }
    false
}

pub struct WriteTracker {
    /// Stamp counter: advances with every harvest that finds written pages
    /// and every registered GPU write.
    seq: u64,
    chunks: FastMap<u64, Chunk>,
    buf: Vec<usize>,
    pages: Vec<u64>,
    /// Validations that found the range unwritten (no hashing needed) and
    /// that had to hash.
    pub clean: u64,
    pub dirty: u64,
    /// CPU epoch of each 64 KiB block's last write-watch query, per chunk
    /// (with `tune ww_clock`: the submission clock read before it).
    queried: FastMap<u64, [u64; CHUNK_BLOCKS]>,
    /// The current CPU epoch and the oldest one whose block queries still
    /// answer for the current command (the renderer's `required_epoch`).
    pub epoch: u64,
    pub required: u64,
    /// The submission clock block queries must reach for the current
    /// command (`super::NEED_CLOCK` when it was set up), and whether
    /// `queried` holds clock stamps (`tune ww_clock`; the other kind is
    /// dropped when it changes).
    pub required_clock: u64,
    clock_mode: bool,
    /// Validation queries answered from this epoch's block queries alone.
    pub cached: u64,
    /// Write protection of cold blocks (cpuwatch.rs).
    watch: FastMap<u64, Watch>,
    disarmed: Vec<u64>,
    /// Block queries left out because the block was armed (SOTC_PERF).
    pub armed_skips: u64,
    /// Per chunk: blocks the lazy write-back keeps inaccessible that were
    /// queried since it began to (`lazywb::covered`): no CPU write reaches
    /// them without a fault, which ends that (`take_cover_events`), so they
    /// are left out of queries as armed blocks are (`tune lazy_skip`).
    lazy_ok: FastMap<u64, u64>,
    cover_events: Vec<u64>,
    /// Per queue class (graphics, compute: `class`, set with `required`).
    rounds: [Round; 2],
    pub class: usize,
    /// Per chunk: the blocks a committed guest mapping overlaps, as of
    /// mapping generation (`mem::MAP_GEN`) .0 (`tune ww_unmapped`).
    mapped: FastMap<u64, (u64, u64)>,
    /// Whether `tune ww_unmapped` applies (unit tests query blocks no
    /// mapping covers).
    skip_unmapped: bool,
}

/// SOTC_PERF: block queries left out because no guest mapping covers the
/// block (`tune ww_unmapped`).
pub static UNMAPPED_SKIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl WriteTracker {
    pub fn new() -> WriteTracker {
        WriteTracker { seq: 1, chunks: FastMap::default(), buf: Vec::new(), pages: Vec::new(), clean: 0, dirty: 0, queried: FastMap::default(), epoch: 0, required: 0, required_clock: 0, clock_mode: false, cached: 0, watch: FastMap::default(), disarmed: Vec::new(), armed_skips: 0, lazy_ok: FastMap::default(), cover_events: Vec::new(), rounds: Default::default(), class: 0, mapped: FastMap::default(), skip_unmapped: true }
    }

    /// The blocks of chunk `c` that a committed guest mapping (not a bare
    /// reservation) overlaps: only those can hold CPU writes. Recomputed
    /// when the guest's mappings changed (a block mapped after this look is
    /// queried from the next look on: writes to it come after the mapping).
    fn mapped_bits(&mut self, c: u64) -> u64 {
        let generation = mem::MAP_GEN.load(std::sync::atomic::Ordering::SeqCst);
        let (lo, hi) = (c << CHUNK_SHIFT, (c + 1) << CHUNK_SHIFT);
        if let Some(e) = self.mapped.get_mut(&c) {
            if e.0 == generation {
                return e.1;
            }
            // (Mapping changes elsewhere leave the chunk's bits as they were.)
            if let Some(now) = mem::unchanged_since(e.0, lo, hi) {
                e.0 = now;
                return e.1;
            }
        }
        let mut bits = 0u64;
        {
            let st = mem::map_read();
            let first = st.vmas.range(..=lo).next_back().map(|(_, v)| v).filter(|v| v.end() > lo);
            for v in first.into_iter().chain(st.vmas.range(lo + 1..hi).map(|(_, v)| v)) {
                if v.kind == mem::VmaKind::Reserved || v.size == 0 {
                    continue;
                }
                let (a, b) = (v.start.max(lo), v.end().min(hi));
                let (i0, i1) = ((a - lo) >> BLOCK_SHIFT, (b - 1 - lo) >> BLOCK_SHIFT);
                bits |= (u64::MAX >> (63 - i1)) & (u64::MAX << i0);
            }
        }
        self.mapped.insert(c, (generation, bits));
        bits
    }

    /// Collects the OS's records of [addr, addr+len) for a validation: the
    /// 64 KiB blocks around it not yet queried in a current epoch, in runs
    /// (`tune ww_blocks 0`: exactly the range). False without write watching.
    fn harvest_for_validation(&mut self, addr: u64, len: u64) -> bool {
        let hi = addr.saturating_add(len.max(1));
        if self.epoch == 0 || crate::tune::get(crate::tune::WW_BLOCKS) == 0 || hi < addr || !mem::is_guest(addr, hi - addr) {
            self.pages.clear();
            if !mem::harvest_writes(addr, len, &mut self.buf, &mut self.pages) {
                return false;
            }
            self.stamp_harvest();
            return true;
        }
        let (first, last) = (addr >> BLOCK_SHIFT, (hi - 1) >> BLOCK_SHIFT);
        let stamps = self.query_stamps();
        let gap = crate::tune::get(crate::tune::WW_BULK);
        if gap > 0 {
            self.bulk_round(gap as u64, stamps);
            let asked = &mut self.rounds[self.class.min(1)].asked;
            match asked.last_mut() {
                Some(r) if first <= r.1 && r.0 <= last + 1 => {
                    r.0 = r.0.min(first);
                    r.1 = r.1.max(last + 1);
                }
                _ => asked.push((first, last + 1)),
            }
        }
        let runs = self.blocks_to_query(first, last, stamps);
        if runs.is_empty() {
            self.cached += 1;
            return true;
        }
        self.pages.clear();
        let _t = Timed::new(1);
        let bridge = crate::tune::get(crate::tune::WW_BRIDGE).max(0) as u64;
        let (ok, calls, pages) = self.query_runs(&runs, bridge, (addr, len, stamps));
        if super::render::perf_on() {
            use std::sync::atomic::Ordering::Relaxed;
            HV_STATS[1].fetch_add(calls, Relaxed);
            HV_STATS[2].fetch_add(pages, Relaxed);
            if ok {
                HV_STATS[0].fetch_add(1, Relaxed);
                HV_STATS[3].fetch_add(self.pages.len() as u64, Relaxed);
                if self.pages.is_empty() {
                    HV_STATS[4].fetch_add(1, Relaxed);
                }
            }
        }
        if !ok {
            self.stamp_harvest();
            return false;
        }
        if cpuwatch::enabled() {
            self.arm_cold(&runs);
        }
        self.note_covered(&runs);
        self.stamp_harvest();
        true
    }

    /// Queries the OS's records of block runs `runs` (ascending, marked
    /// queried by `blocks_to_query`) into `self.pages`; runs closer than
    /// `bridge` blocks share a kernel call (`tune ww_bridge`), the blocks
    /// between them queried as well - armed or kept inaccessible ones find
    /// nothing, others are queried again when asked. A bridged call the
    /// kernel refuses goes as its runs; after a refusal the blocks from there
    /// on count as unqueried again (not expected inside the guest range) and
    /// the result is false. Also returns the kernel calls made and the pages
    /// they covered. `ctx`: the validation's range and stamps (`tune ww_log`).
    fn query_runs(&mut self, runs: &[(u64, u64)], bridge: u64, ctx: (u64, u64, (u64, u64))) -> (bool, u64, u64) {
        let log = crate::tune::get(crate::tune::WW_LOG) > 0;
        let mut calls: smallvec::SmallVec<[(u64, u64); 4]> = smallvec::SmallVec::new();
        for &(lo, hi) in runs {
            match calls.last_mut() {
                Some(c) if lo >= c.1 && lo - c.1 <= bridge => c.1 = hi,
                _ => calls.push((lo, hi)),
            }
        }
        let (mut kernel_calls, mut pages) = (0u64, 0u64);
        let mut failed = None;
        for &(lo, hi) in &calls {
            let parts: smallvec::SmallVec<[(u64, u64); 4]> = runs.iter().copied().filter(|r| r.0 >= lo && r.1 <= hi).collect();
            let tries: smallvec::SmallVec<[(u64, u64); 4]> = std::iter::once((lo, hi)).chain(parts.iter().copied().filter(|_| parts.len() > 1)).collect();
            let mut ok = false;
            for (k, &(lo, hi)) in tries.iter().enumerate() {
                // (After a bridged call: its runs.)
                if k == 1 && ok {
                    break;
                }
                let before = self.pages.len();
                let t0 = log.then(std::time::Instant::now);
                ok = mem::harvest_writes(lo << BLOCK_SHIFT, (hi - lo) << BLOCK_SHIFT, &mut self.buf, &mut self.pages);
                kernel_calls += 1;
                pages += (hi - lo) << (BLOCK_SHIFT - PAGE_SHIFT);
                if let Some(t0) = t0 {
                    let left = crate::tune::get(crate::tune::WW_LOG);
                    let _ = crate::tune::set("ww_log", &(left - 1).max(0).to_string());
                    let (addr, len, stamps) = ctx;
                    crate::info!("ww: {}{} r{} {:#x} +{} KiB found {} in {} us (asked {:#x}+{:#x})", if self.clock_mode { "c" } else { "e" }, stamps.0, stamps.1, lo << BLOCK_SHIFT, (hi - lo) << (BLOCK_SHIFT - 10), self.pages.len() - before, t0.elapsed().as_micros(), addr, len);
                }
                if !ok && k > 0 {
                    failed = Some(lo);
                    break;
                }
            }
            if !ok {
                failed = failed.or(Some(lo));
                break;
            }
        }
        if let Some(from) = failed {
            for &(lo, hi) in runs.iter().filter(|r| r.1 > from) {
                for b in lo.max(from)..hi {
                    if let Some(q) = self.queried.get_mut(&(b >> (CHUNK_SHIFT - BLOCK_SHIFT))) {
                        q[b as usize & (CHUNK_BLOCKS - 1)] = 0;
                    }
                }
            }
            return (false, kernel_calls, pages);
        }
        (true, kernel_calls, pages)
    }

    /// At the first validation of a new round of the current queue class
    /// (the stamp its validations need changed: `query_stamps`): queries the
    /// blocks the previous round asked for that are due again
    /// (`blocks_to_query`: not armed, kept inaccessible or unmapped), runs
    /// closer than `gap` blocks in one kernel call (`query_runs`) - a few
    /// calls instead of one or more per validation. Runs the kernel refuses
    /// are left to the validations. (By CPU epochs, with gaps of 16 blocks
    /// merged and queried as well, the rounds queried 3-7 times the pages;
    /// now by the submission clock too, `tune ww_bulk`.)
    fn bulk_round(&mut self, gap: u64, stamps: (u64, u64)) {
        let c = self.class.min(1);
        if self.rounds[c].required == stamps.1 {
            return;
        }
        let _t = Timed::new(0);
        self.rounds[c].required = stamps.1;
        let mut asked = std::mem::take(&mut self.rounds[c].asked);
        asked.sort_unstable();
        let mut runs: smallvec::SmallVec<[(u64, u64); 4]> = smallvec::SmallVec::new();
        let mut done = 0u64;
        for &(lo, hi) in &asked {
            let lo = lo.max(done);
            if lo < hi {
                runs.extend(self.blocks_to_query(lo, hi - 1, stamps));
            }
            done = done.max(hi);
        }
        asked.clear();
        self.rounds[c].asked = asked;
        if runs.is_empty() {
            return;
        }
        self.pages.clear();
        let t0 = (crate::tune::get(crate::tune::WW_ROUND_LOG) > 0).then(std::time::Instant::now);
        let (ok, calls, pages) = self.query_runs(&runs, gap, (0, 0, stamps));
        // (`tune ww_round_log`: the next rounds.)
        if let Some(t0) = t0 {
            let left = crate::tune::get(crate::tune::WW_ROUND_LOG);
            let _ = crate::tune::set("ww_round_log", &(left - 1).max(0).to_string());
            let span = runs.last().map_or(0, |r| r.1) - runs.first().map_or(0, |r| r.0);
            crate::info!("ww round: s{} r{} class {c}: {} runs over {} blocks, {} kernel calls, {} pages, {} found written, {} us{}", stamps.0, stamps.1, runs.len(), span, calls, pages, self.pages.len(), t0.elapsed().as_micros(), if ok { "" } else { "; refused" });
        }
        if super::render::perf_on() {
            use std::sync::atomic::Ordering::Relaxed;
            BULK_STATS[0].fetch_add(1, Relaxed);
            BULK_STATS[1].fetch_add(calls, Relaxed);
            BULK_STATS[2].fetch_add(pages, Relaxed);
            BULK_STATS[3].fetch_add(self.pages.len() as u64, Relaxed);
        }
        if ok {
            if cpuwatch::enabled() {
                self.arm_cold(&runs);
            }
            self.note_covered(&runs);
        }
        self.stamp_harvest();
    }

    /// Takes the lazy write-back's coverage changes (`lazywb::take_cover_events`):
    /// those blocks are queried again before they are left out. False when
    /// covered blocks are queried as any (`tune lazy_skip 0`).
    fn take_cover_events(&mut self) -> bool {
        if crate::tune::get(crate::tune::LAZY_SKIP) == 0 {
            return false;
        }
        let mut ev = std::mem::take(&mut self.cover_events);
        lazywb::take_cover_events(&mut ev);
        for &b in &ev {
            let (c, i) = (b >> (CHUNK_SHIFT - BLOCK_SHIFT), b as usize & (CHUNK_BLOCKS - 1));
            if let Some(m) = self.lazy_ok.get_mut(&c) {
                *m &= !(1 << i);
            }
            if let Some(q) = self.queried.get_mut(&c) {
                q[i] = 0;
            }
        }
        ev.clear();
        self.cover_events = ev;
        true
    }

    /// After the queries of `runs` (blocks [first, end)): the covered blocks
    /// among them may be left out from now on (see `lazy_ok`).
    fn note_covered(&mut self, runs: &[(u64, u64)]) {
        if crate::tune::get(crate::tune::LAZY_SKIP) == 0 {
            return;
        }
        for &(lo, hi) in runs {
            for b in lo..hi {
                if lazywb::covered(b) {
                    *self.lazy_ok.entry(b >> (CHUNK_SHIFT - BLOCK_SHIFT)).or_insert(0) |= 1 << (b as usize & (CHUNK_BLOCKS - 1));
                }
            }
        }
    }

    /// After the queries of `runs` (blocks [first, end)): counts the blocks
    /// found unwritten and arms those quiet long enough (in runs); their
    /// writes since these queries are collected once more after the
    /// protection (later ones fault).
    fn arm_cold(&mut self, runs: &[(u64, u64)]) {
        let _t = Timed::new(2);
        let mut dirty: smallvec::SmallVec<[u64; 16]> = self.pages.iter().map(|&p| p >> BLOCK_SHIFT).collect();
        dirty.sort_unstable();
        dirty.dedup();
        let mut arm: smallvec::SmallVec<[(u64, u64); 4]> = smallvec::SmallVec::new();
        let perf = super::render::perf_on();
        // (`tune arm_strike_max`: the strikes counted into the threshold.)
        let strike_max = crate::tune::get(crate::tune::ARM_STRIKE_MAX).clamp(0, 6) as u8;
        let mut st = [0u64; 7];
        // (One watch lookup per chunk of a run, not per block.)
        let after = arm_after();
        for &(lo, hi) in runs {
            let mut b = lo;
            while b < hi {
                let c = b >> (CHUNK_SHIFT - BLOCK_SHIFT);
                let stop = hi.min((c + 1) << (CHUNK_SHIFT - BLOCK_SHIFT));
                let w = self.watch.entry(c).or_insert_with(|| Watch { armed: 0, clean: [0; CHUNK_BLOCKS], strikes: [0; CHUNK_BLOCKS], refused: 0 });
                while b < stop {
                    let i = b as usize & (CHUNK_BLOCKS - 1);
                    if dirty.binary_search(&b).is_ok() {
                        w.refused &= !(1 << i);
                        w.clean[i] = 0;
                        st[0] += 1;
                        b += 1;
                        continue;
                    }
                    w.clean[i] = w.clean[i].saturating_add(1);
                    if w.armed >> i & 1 != 0 {
                        st[4] += 1;
                    } else if w.clean[i] as u32 >= after << w.strikes[i].min(strike_max) {
                        match arm.last_mut() {
                            Some(r) if r.1 == b => r.1 = b + 1,
                            _ => arm.push((b, b + 1)),
                        }
                    } else if w.strikes[i] == 0 {
                        st[1] += 1;
                    } else {
                        st[2] += 1;
                        st[3] += w.strikes[i] as u64;
                    }
                    b += 1;
                }
            }
        }
        if perf {
            st[5] = arm.iter().map(|r| r.1 - r.0).sum();
        }
        let mut parts: smallvec::SmallVec<[(u64, u64, bool); 8]> = smallvec::SmallVec::new();
        for &(lo, hi) in &arm {
            arm_parts(lo, hi, &mut parts);
        }
        for (lo, hi, armed) in parts {
            if !armed {
                st[6] += hi - lo;
                if perf {
                    use std::sync::atomic::Ordering::Relaxed;
                    let (tracked, protected) = lazywb::tracked_pages(lo << BLOCK_SHIFT, hi << BLOCK_SHIFT);
                    REFUSED_PAGES[0].fetch_add((hi - lo) << (BLOCK_SHIFT - PAGE_SHIFT), Relaxed);
                    REFUSED_PAGES[1].fetch_add(tracked, Relaxed);
                    REFUSED_PAGES[2].fetch_add(protected, Relaxed);
                }
                // (Not armable: counted from zero again; with `arm_split`
                // also a strike - the threshold doubles -, else the parts a
                // split leaves are tried again every few epochs: bulk
                // rounds 75 -> 200 ms a second, run 20261024-170652.)
                let split = crate::tune::get(crate::tune::ARM_SPLIT) != 0;
                for b in lo..hi {
                    if let Some(w) = self.watch.get_mut(&(b >> (CHUNK_SHIFT - BLOCK_SHIFT))) {
                        let i = b as usize & (CHUNK_BLOCKS - 1);
                        w.clean[i] = 0;
                        w.refused |= 1 << i;
                        if split {
                            w.strikes[i] = (w.strikes[i] + 1).min(6);
                        }
                    }
                }
                continue;
            }
            for b in lo..hi {
                if let Some(w) = self.watch.get_mut(&(b >> (CHUNK_SHIFT - BLOCK_SHIFT))) {
                    w.armed |= 1 << (b as usize & (CHUNK_BLOCKS - 1));
                }
            }
            mem::harvest_writes(lo << BLOCK_SHIFT, (hi - lo) << BLOCK_SHIFT, &mut self.buf, &mut self.pages);
        }
        if perf {
            for (a, v) in ARM_STATS.iter().zip(st) {
                a.fetch_add(v, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// Blocks made writable again by writes or protection changes since
    /// the last look: queried again (and armed later only after a longer
    /// quiet period).
    fn take_disarmed(&mut self) {
        let mut d = std::mem::take(&mut self.disarmed);
        cpuwatch::take_disarmed(&mut d);
        for &b in &d {
            let (c, i) = (b >> (CHUNK_SHIFT - BLOCK_SHIFT), b as usize & (CHUNK_BLOCKS - 1));
            if let Some(w) = self.watch.get_mut(&c) {
                if w.armed >> i & 1 != 0 {
                    w.strikes[i] = (w.strikes[i] + 1).min(6);
                }
                w.armed &= !(1 << i);
                w.clean[i] = 0;
            }
            if let Some(q) = self.queried.get_mut(&c) {
                q[i] = 0;
            }
        }
        d.clear();
        self.disarmed = d;
    }

    /// The stamp for block queries made now and the oldest stamp that still
    /// answers for the current command: CPU epochs, or with `tune ww_clock`
    /// the submission clock - read before the fault events are taken and
    /// the blocks queried (`blocks_to_query`): a write made before a tick it
    /// covers has faulted (disarming its block or ending a lazy range's
    /// cover) or is in the OS's records by then.
    fn query_stamps(&mut self) -> (u64, u64) {
        let clock = crate::tune::get(crate::tune::WW_CLOCK) != 0;
        if clock != self.clock_mode {
            self.queried.clear();
            self.clock_mode = clock;
        }
        if clock {
            (super::SUBMIT_CLOCK.load(std::sync::atomic::Ordering::SeqCst), self.required_clock.max(1))
        } else {
            (self.epoch, self.required.max(1))
        }
    }

    /// Runs [first, end) of the blocks first..=last not queried at stamp
    /// `required` or later (`query_stamps`), marked as queried at `epoch`.
    fn blocks_to_query(&mut self, first: u64, last: u64, (epoch, required): (u64, u64)) -> smallvec::SmallVec<[(u64, u64); 4]> {
        let watching = cpuwatch::enabled();
        if watching {
            self.take_disarmed();
        }
        let lazy = self.take_cover_events();
        // (`tune ww_pretend`, measurement only: refused blocks left out too.)
        let pretend = crate::tune::get(crate::tune::WW_PRETEND);
        let skip = if pretend != 0 { u64::MAX } else { 0 };
        let only_mapped = self.skip_unmapped && crate::tune::get(crate::tune::WW_UNMAPPED) != 0;
        let mut runs: smallvec::SmallVec<[(u64, u64); 4]> = smallvec::SmallVec::new();
        // (Counted here, added once: atomics per block were ~0.3% of the
        // graphics thread over large ranges.)
        let (mut unmapped_n, mut lazy_n) = (0u64, 0u64);
        let mut b = first;
        while b <= last {
            let c = b >> (CHUNK_SHIFT - BLOCK_SHIFT);
            let unmapped = if only_mapped { !self.mapped_bits(c) } else { 0 };
            let q = self.queried.entry(c).or_insert_with(|| [0; CHUNK_BLOCKS]);
            // (Armed blocks: unwritten until a write faults; so are blocks
            // the lazy write-back keeps inaccessible.)
            let armed = if pretend >= 2 { u64::MAX } else if watching { self.watch.get(&c).map_or(0, |w| w.armed | (w.refused & skip)) } else { 0 };
            let lazy_ok = if lazy { self.lazy_ok.get(&c).copied().unwrap_or(0) } else { 0 };
            let stop = last.min(((c + 1) << (CHUNK_SHIFT - BLOCK_SHIFT)) - 1);
            while b <= stop {
                let i = b as usize & (CHUNK_BLOCKS - 1);
                if q[i] < required && armed >> i & 1 != 0 {
                    q[i] = epoch;
                    self.armed_skips += 1;
                } else if q[i] < required && unmapped >> i & 1 != 0 {
                    // (No CPU write can reach it: neither queried nor armed.)
                    q[i] = epoch;
                    unmapped_n += 1;
                } else if q[i] < required && lazy_ok >> i & 1 != 0 && lazywb::covered(b) {
                    q[i] = epoch;
                    lazy_n += 1;
                } else if q[i] < required {
                    q[i] = epoch;
                    match runs.last_mut() {
                        Some(r) if r.1 == b => r.1 = b + 1,
                        _ => runs.push((b, b + 1)),
                    }
                }
                b += 1;
            }
        }
        if unmapped_n != 0 {
            UNMAPPED_SKIPS.fetch_add(unmapped_n, std::sync::atomic::Ordering::Relaxed);
        }
        if lazy_n != 0 {
            LAZY_SKIPS.fetch_add(lazy_n, std::sync::atomic::Ordering::Relaxed);
        }
        runs
    }

    /// The oldest stamp the blocks of [addr, addr+len) were last queried
    /// at, with `tune ww_clock` (0 without): a CPU write before that tick of
    /// the submission clock is in the page stamps by now.
    pub fn query_floor(&self, addr: u64, len: u64) -> u64 {
        if !self.clock_mode {
            return 0;
        }
        let (first, last) = (addr >> BLOCK_SHIFT, (addr + len.max(1) - 1) >> BLOCK_SHIFT);
        let mut floor = u64::MAX;
        let mut b = first;
        while b <= last {
            let c = b >> (CHUNK_SHIFT - BLOCK_SHIFT);
            let Some(q) = self.queried.get(&c) else { return 0 };
            let stop = last.min(((c + 1) << (CHUNK_SHIFT - BLOCK_SHIFT)) - 1);
            while b <= stop {
                floor = floor.min(q[b as usize & (CHUNK_BLOCKS - 1)]);
                b += 1;
            }
        }
        floor
    }

    /// Chunks with page stamps (`map_sizes`), and their map's capacity.
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }
    pub fn chunk_capacity(&self) -> usize {
        self.chunks.capacity()
    }

    /// Records a GPU write to guest memory [lo, lo+len) (recorded before it
    /// executes; readers synchronize with in-flight GPU writes before they
    /// validate, so the stamp is never older than the data they see).
    pub fn note_gpu_write(&mut self, lo: u64, len: u64) {
        self.seq += 1;
        SEQ_NOW.store(self.seq, std::sync::atomic::Ordering::Release);
        let s = self.seq;
        let hi = lo + len.max(1);
        let mut c = lo >> CHUNK_SHIFT;
        while (c << CHUNK_SHIFT) < hi {
            let base = c << CHUNK_SHIFT;
            let end = base + (1 << CHUNK_SHIFT);
            let ch = self.chunks.entry(c).or_insert_with(Chunk::new);
            if lo <= base && hi >= end {
                ch.whole = s;
            } else {
                let first = ((lo.max(base) - base) >> PAGE_SHIFT) as usize;
                let last = (((hi.min(end) - base + (1 << PAGE_SHIFT) - 1) >> PAGE_SHIFT) as usize).min(CHUNK_PAGES);
                // (Whole blocks once each: a 6 MiB binding's ~1,500 page
                // stamps were most of a written binding's notes.)
                let (fb, lb) = (first.div_ceil(BLOCK_PAGES), last / BLOCK_PAGES);
                if fb < lb && crate::tune::get(crate::tune::BLOCK_STAMPS) != 0 {
                    ch.pages[first..fb * BLOCK_PAGES].fill(s);
                    ch.blocks[fb..lb].fill(s);
                    ch.pages[lb * BLOCK_PAGES..last].fill(s);
                } else {
                    ch.pages[first..last].fill(s);
                }
            }
            ch.max = s;
            note_chunk_max(c, s);
            c += 1;
        }
    }

    /// Stamps the pages a harvest found written.
    fn stamp_harvest(&mut self) {
        if self.pages.is_empty() {
            return;
        }
        self.seq += 1;
        SEQ_NOW.store(self.seq, std::sync::atomic::Ordering::Release);
        let s = self.seq;
        // (The OS lists a query's pages in address order: one chunk lookup
        // and one summary update per run of pages in a chunk, not per page.
        // A 31 MiB check of the title's per-frame data took 1.1 ms, 148 us of
        // it in the kernel; run 20261107-163314.)
        let mut i = 0;
        while i < self.pages.len() {
            let c = self.pages[i] >> CHUNK_SHIFT;
            let ch = self.chunks.entry(c).or_insert_with(Chunk::new);
            while i < self.pages.len() && self.pages[i] >> CHUNK_SHIFT == c {
                let k = ((self.pages[i] >> PAGE_SHIFT) as usize) & (CHUNK_PAGES - 1);
                ch.pages[k] = s;
                ch.cpu[k] = s;
                i += 1;
            }
            ch.max = s;
            ch.cpu_max = s;
            note_chunk_max(c, s);
        }
    }

    /// Whether the CPU (title or host code, not the GPU) wrote pages of
    /// [addr, addr+len) after stamp `since`, collecting the OS's records for
    /// the range first; also returns the stamp to compare later checks with.
    pub fn cpu_written_since(&mut self, addr: u64, len: u64, since: u64) -> (bool, u64) {
        self.pages.clear();
        if !mem::harvest_writes(addr, len, &mut self.buf, &mut self.pages) {
            return (false, self.seq);
        }
        self.stamp_harvest();
        let hi = addr + len.max(1);
        let mut c = addr >> CHUNK_SHIFT;
        while (c << CHUNK_SHIFT) < hi {
            if let Some(ch) = self.chunks.get(&c).filter(|ch| ch.cpu_max > since) {
                let base = c << CHUNK_SHIFT;
                let first = ((addr.max(base) - base) >> PAGE_SHIFT) as usize;
                let last = ((hi.min(base + (1 << CHUNK_SHIFT)) - base + (1 << PAGE_SHIFT) - 1) >> PAGE_SHIFT) as usize;
                if ch.cpu[first..last.min(CHUNK_PAGES)].iter().any(|&s| s > since) {
                    return (true, self.seq);
                }
            }
            c += 1;
        }
        (false, self.seq)
    }

    /// Collects the pages of [addr, addr+len) the OS saw written since they
    /// were last collected and reports whether anything in the range may have
    /// been written after stamp `since`. Returns (written, stamp): `stamp` is
    /// what to remember once the range has been validated (hashed) again.
    /// Without write watching every range counts as written.
    pub fn changed_since(&mut self, addr: u64, len: u64, since: u64) -> (bool, u64) {
        if !self.harvest_for_validation(addr, len) {
            self.seq += 1;
            SEQ_NOW.store(self.seq, std::sync::atomic::Ordering::Release);
            self.dirty += 1;
            return (true, self.seq);
        }
        let written = self.pages_after(addr, addr + len, since);
        if written {
            self.dirty += 1;
        } else {
            self.clean += 1;
        }
        (written, self.seq)
    }

    /// Like `changed_since`, but for CPU writes only (the pages the OS saw
    /// written; registered GPU writes do not count: callers track those
    /// themselves, e.g. the VRAM mirror, which the GPU's own writes keep
    /// current). Without write watching every range counts as written.
    /// (`with_gpu`: registered GPU writes count too.)
    pub fn cpu_changed_since(&mut self, addr: u64, len: u64, since: u64, with_gpu: bool) -> (bool, u64) {
        if !self.harvest_for_validation(addr, len) {
            self.seq += 1;
            SEQ_NOW.store(self.seq, std::sync::atomic::Ordering::Release);
            return (true, self.seq);
        }
        let written = if with_gpu { self.pages_after(addr, addr + len, since) } else { self.cpu_pages_after(addr, addr + len, since) };
        (written, self.seq)
    }

    /// Diagnostics (`tune stale_diag`): whether [addr, addr+len) was written
    /// after stamp `since` at all (registered GPU writes, harvested CPU
    /// writes), and whether by the CPU, as the OS's records say now.
    pub fn written_kinds_since(&mut self, addr: u64, len: u64, since: u64) -> (bool, bool) {
        let cpu = self.cpu_written_since(addr, len, since).0;
        (self.pages_after(addr, addr + len.max(1), since), cpu)
    }

    /// The current stamp: writes registered or harvested later have higher
    /// ones (`gpu_written_since`).
    pub fn stamp(&self) -> u64 {
        self.seq
    }

    /// Whether GPU writes (and CPU writes registered like them) recorded
    /// after stamp `since` overlap [addr, addr+len), without a write-watch
    /// query: within one CPU epoch nothing else changes guest memory.
    pub fn gpu_written_since(&self, addr: u64, len: u64, since: u64) -> bool {
        self.pages_after(addr, addr + len, since)
    }

    /// Merged runs of [lo, hi) with pages written after stamp `since`: by
    /// the CPU (the OS's records) or by registered GPU writes.
    pub fn dirty_runs(&self, lo: u64, hi: u64, since: u64) -> Vec<(u64, u64)> {
        self.runs_after(lo, hi, since, false)
    }

    /// Merged runs of [lo, hi) with pages the OS saw written after stamp
    /// `since` (CPU writes only, see `cpu_changed_since`).
    pub fn cpu_dirty_runs(&self, lo: u64, hi: u64, since: u64) -> Vec<(u64, u64)> {
        self.runs_after(lo, hi, since, true)
    }

    fn runs_after(&self, lo: u64, hi: u64, since: u64, cpu_only: bool) -> Vec<(u64, u64)> {
        // (Chunks and their pages are visited in address order: runs are
        // merged as they are found, without a run per page sorted after.)
        fn add(out: &mut Vec<(u64, u64)>, a: u64, b: u64) {
            match out.last_mut() {
                Some(m) if a <= m.1 => m.1 = m.1.max(b),
                _ => out.push((a, b)),
            }
        }
        let mut out: Vec<(u64, u64)> = Vec::new();
        let mut c = lo >> CHUNK_SHIFT;
        while (c << CHUNK_SHIFT) < hi {
            if let Some(ch) = self.chunks.get(&c).filter(|ch| if cpu_only { ch.cpu_max > since } else { ch.max > since }) {
                let base = c << CHUNK_SHIFT;
                if !cpu_only && ch.whole > since {
                    add(&mut out, lo.max(base), hi.min(base + (1 << CHUNK_SHIFT)));
                    c += 1;
                    continue;
                }
                let stamps = if cpu_only { &ch.cpu } else { &ch.pages };
                let first = ((lo.max(base) - base) >> PAGE_SHIFT) as usize;
                let last = (((hi.min(base + (1 << CHUNK_SHIFT)) - base) + (1 << PAGE_SHIFT) - 1) >> PAGE_SHIFT) as usize;
                for p in first..last.min(CHUNK_PAGES) {
                    if stamps[p] > since || (!cpu_only && ch.blocks[p / BLOCK_PAGES] > since) {
                        let a = base + ((p as u64) << PAGE_SHIFT);
                        add(&mut out, a.max(lo), (a + (1 << PAGE_SHIFT)).min(hi));
                    }
                }
            }
            c += 1;
        }
        out
    }

    /// Whether the OS saw a page of [addr, addr+len) written after stamp
    /// `since`, without a query (as of the last harvest).
    pub fn cpu_written_after(&self, addr: u64, len: u64, since: u64) -> bool {
        self.cpu_pages_after(addr, addr + len, since)
    }

    /// Whether the OS saw any page of [lo, hi) written after stamp `since`.
    fn cpu_pages_after(&self, lo: u64, hi: u64, since: u64) -> bool {
        let mut c = lo >> CHUNK_SHIFT;
        while (c << CHUNK_SHIFT) < hi {
            if let Some(ch) = self.chunks.get(&c).filter(|ch| ch.cpu_max > since) {
                let base = c << CHUNK_SHIFT;
                let first = ((lo.max(base) - base) >> PAGE_SHIFT) as usize;
                let last = ((hi.min(base + (1 << CHUNK_SHIFT)) - base + (1 << PAGE_SHIFT) - 1) >> PAGE_SHIFT) as usize;
                if ch.cpu[first..last.min(CHUNK_PAGES)].iter().any(|&s| s > since) {
                    return true;
                }
            }
            c += 1;
        }
        false
    }

    /// Whether any page of [lo, hi) carries a stamp after `since`.
    fn pages_after(&self, lo: u64, hi: u64, since: u64) -> bool {
        let mut c = lo >> CHUNK_SHIFT;
        while (c << CHUNK_SHIFT) < hi {
            if let Some(ch) = self.chunks.get(&c) {
                if ch.whole > since {
                    return true;
                }
                if ch.max > since {
                    let base = c << CHUNK_SHIFT;
                    let first = ((lo.max(base) - base) >> PAGE_SHIFT) as usize;
                    let last = (((hi.min(base + (1 << CHUNK_SHIFT)) - base + (1 << PAGE_SHIFT) - 1) >> PAGE_SHIFT) as usize).min(CHUNK_PAGES);
                    if ch.pages[first..last].iter().any(|&s| s > since) || (first < last && ch.blocks[first / BLOCK_PAGES..=(last - 1) / BLOCK_PAGES].iter().any(|&s| s > since)) {
                        return true;
                    }
                }
            }
            c += 1;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_hash_detects_changes() {
        use super::super::resources::hash_slice;
        let mut d: Vec<u8> = (0..4099u32).map(|i| (i * 31 + 7) as u8).collect();
        let h = hash_slice(0, &d);
        assert_eq!(h, hash_slice(0, &d));
        assert_ne!(h, hash_slice(1, &d));
        for &at in &[0usize, 31, 32, 4095, 4098] {
            d[at] ^= 1;
            assert_ne!(h, hash_slice(0, &d), "bit flip at {at}");
            d[at] ^= 1;
        }
        assert_ne!(hash_slice(0, &d[..4098]), hash_slice(0, &d[..4097]));
        assert_ne!(hash_slice(0, &[]), hash_slice(0, &[0]));
    }

    #[test]
    fn blocks_queried_once_per_epoch() {
        let mut t = WriteTracker::new();
        t.skip_unmapped = false;
        let r = |v: &[(u64, u64)]| smallvec::SmallVec::<[(u64, u64); 4]>::from_slice(v);
        assert_eq!(t.blocks_to_query(10, 12, (5, 5)), r(&[(10, 13)]));
        // Only the blocks not queried yet, as runs.
        assert_eq!(t.blocks_to_query(11, 14, (5, 5)), r(&[(13, 15)]));
        assert_eq!(t.blocks_to_query(9, 15, (5, 5)), r(&[(9, 10), (15, 16)]));
        assert_eq!(t.blocks_to_query(10, 15, (5, 5)), r(&[]));
        // Across a chunk boundary (64 blocks per chunk).
        assert_eq!(t.blocks_to_query(62, 66, (5, 5)), r(&[(62, 67)]));
        // A new epoch: queried again. A compute-queue command whose required
        // epoch is older still accepts the epoch-6 queries.
        assert_eq!(t.blocks_to_query(10, 11, (6, 6)), r(&[(10, 12)]));
        assert_eq!(t.blocks_to_query(9, 12, (6, 5)), r(&[]));
        assert_eq!(t.blocks_to_query(9, 12, (6, 6)), r(&[(9, 10), (12, 13)]));
    }

    #[test]
    fn blocks_queried_by_submission_clock() {
        // The CP processes submission 3 while the title has submitted up to
        // 7: what it queries (stamp 7) serves submissions 4-7 as well, and
        // the first command of submission 8 queries again.
        let mut t = WriteTracker::new();
        t.skip_unmapped = false;
        let r = |v: &[(u64, u64)]| smallvec::SmallVec::<[(u64, u64); 4]>::from_slice(v);
        assert_eq!(t.blocks_to_query(20, 21, (7, 3)), r(&[(20, 22)]));
        for required in 4..=7 {
            assert_eq!(t.blocks_to_query(20, 21, (9, required)), r(&[]));
        }
        assert_eq!(t.blocks_to_query(20, 21, (9, 8)), r(&[(20, 22)]));
    }

    #[test]
    fn gpu_writes_and_page_stamps() {
        let mut t = WriteTracker::new();
        // Page stamps as a harvest would record them.
        t.seq = 10;
        let base = 0x1000_0000_0000u64;
        let c = t.chunks.entry(base >> CHUNK_SHIFT).or_insert_with(Chunk::new);
        c.pages[3] = 10;
        c.max = 10;
        assert!(t.pages_after(base, base + 0x4000, 9));
        assert!(!t.pages_after(base, base + 0x4000, 10));
        assert!(!t.pages_after(base + 0x4000, base + 0x8000, 0));
        // A page that straddles the end of a range counts.
        assert!(t.pages_after(base + 0x3800, base + 0x3900, 0));
        // GPU writes stamp the pages they touch.
        t.note_gpu_write(base + 0x10400, 0x10);
        let s = t.seq;
        assert!(t.gpu_written_since(base + 0x10000, 0x1000, s - 1));
        assert!(!t.gpu_written_since(base + 0x10000, 0x1000, s));
        assert!(!t.gpu_written_since(base + 0x11000, 0x1000, s - 1));
        // Whole chunks at once; the dirty runs cover them.
        t.note_gpu_write(base + (1 << CHUNK_SHIFT), 3 << CHUNK_SHIFT);
        let s2 = t.seq;
        let mid = base + (2 << CHUNK_SHIFT);
        assert!(t.gpu_written_since(mid + 0x5000, 4, s2 - 1));
        assert!(!t.gpu_written_since(mid + 0x5000, 4, s2));
        assert_eq!(t.dirty_runs(mid, mid + 0x3000, s2 - 1), vec![(mid, mid + 0x3000)]);
        assert!(!t.gpu_written_since(base + (4 << CHUNK_SHIFT), 4, s2 - 1));
        // CPU-only views ignore the registered GPU writes.
        assert!(t.cpu_dirty_runs(mid, mid + 0x3000, 0).is_empty());
        assert!(!t.cpu_pages_after(base + 0x10000, base + 0x11000, 0));
        // A harvested CPU write shows in both.
        t.pages = vec![mid + 0x1000];
        t.stamp_harvest();
        let s3 = t.seq;
        assert_eq!(t.cpu_dirty_runs(mid, mid + 0x3000, s3 - 1), vec![(mid + 0x1000, mid + 0x2000)]);
        assert!(t.cpu_pages_after(mid, mid + 0x3000, s3 - 1));
        assert!(!t.cpu_pages_after(mid, mid + 0x3000, s3));
        assert_eq!(t.dirty_runs(mid, mid + 0x3000, s3 - 1), vec![(mid + 0x1000, mid + 0x2000)]);
    }

    #[test]
    fn gpu_writes_of_whole_blocks() {
        let mut t = WriteTracker::new();
        let base = 0x2000_0000_0000u64;
        // Pages 3..40 of a chunk: only block 1 (pages 16..32) is whole, so
        // pages 3..16 and 32..40 are stamped by page, block 1 by its block
        // stamp.
        t.note_gpu_write(base + 0x3000, 0x25000);
        let s = t.seq;
        for (page, written) in [(2u64, false), (3, true), (15, true), (16, true), (31, true), (32, true), (39, true), (40, false), (48, false)] {
            assert_eq!(t.gpu_written_since(base + (page << 12) + 0x10, 4, s - 1), written, "page {page}");
            assert!(!t.gpu_written_since(base + (page << 12), 0x1000, s), "page {page} after the write");
        }
        // A range that ends inside the block-stamped block.
        assert!(t.gpu_written_since(base + 0x14000, 0x2000, s - 1));
        // Runs page by page, merged.
        assert_eq!(t.dirty_runs(base, base + 0x40000, s - 1), vec![(base + 0x3000, base + 0x28000)]);
        // A newer page write inside the block keeps the block's pages written.
        t.note_gpu_write(base + 0x11000, 0x10);
        let s2 = t.seq;
        assert!(t.gpu_written_since(base + 0x11000, 0x10, s2 - 1));
        assert!(!t.gpu_written_since(base + 0x12000, 0x10, s2 - 1));
        assert!(t.gpu_written_since(base + 0x12000, 0x10, s - 1));
        // CPU-only views ignore registered GPU writes.
        assert!(t.cpu_dirty_runs(base, base + 0x40000, 0).is_empty());
    }
}
