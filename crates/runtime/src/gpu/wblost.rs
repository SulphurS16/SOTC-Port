//! Diagnostic (`tune wb_lost` 1): CPU writes that eager write-backs overwrite.
//!
//! A write-back copies GPU-written data into guest memory by whole pages
//! (STATUS "Known limitations"): bytes of such a page the CPU wrote after
//! the GPU side last took the page -- the title's, or our own CPU-side
//! writes such as end-of-pipe labels -- are overwritten with the GPU side's
//! older copy unless the GPU wrote them as well, and the write watch's reset
//! after the copy hides them from the mirror too. Each page an eager
//! write-back copies into is kept here as the guest holds it right after
//! that copy; at the next copy into it, a byte the guest changed since
//! (guest != kept) that the copy changes back (source == kept) is a lost
//! CPU write, one whose source differs from both a race (the GPU wrote it
//! too). Our writes in the GPU's order made on the CPU (the fast-clear
//! metadata's expanded state, engine copies, images tiled back) refresh the
//! pages kept: a later write-back over those is that order's, not a lost
//! write (a first run, 20261112-003521, counted ~1,100-2,000 metadata pages
//! a second so). Lazy readbacks do not: they copy inside a hold of the
//! guest threads, where nothing may allocate or wait (a hook there hung run
//! 20261112-005244: an allocation behind a held thread's heap lock); their
//! bytes come from the mirror, so a later write-back finds them unchanged
//! or counts a race.
//! An upper bound: "since our last copy" takes in CPU writes made before
//! the GPU work that rewrote the bytes was recorded -- program order, where
//! the GPU's value is right (the title reusing memory: ~4,000 pages a
//! second at colossus 15 2026-11-12). Only a record-time snapshot tells the
//! undone ones apart: `tune wb_diff`'s merged pages (~22 a second there, the
//! Shrine none).
//! Counted per second (SOTC_PERF report), the first ones logged with the
//! values around them. Costs a compare of every byte written back and up to
//! `MAX_PAGES` kept pages (when full, one not copied into since the clock
//! hand last passed it makes room): for diagnosis only, never measurements.

use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const PAGE: u64 = 4096;
/// Pages kept at most (256 MiB).
const MAX_PAGES: usize = 65536;

type Pages = super::render::FastMap<u64, Box<[u8; PAGE as usize]>>;

/// The pages kept, their order of keeping and those copied into again since
/// the clock hand passed them (`room`).
#[derive(Default)]
struct Kept {
    pages: Pages,
    order: std::collections::VecDeque<u64>,
    seen: super::render::FastSet<u64>,
}

impl Kept {
    /// Room for one more page: the first in keeping order not copied into
    /// since the hand last passed it goes (the others go round again).
    fn room(&mut self) {
        while self.pages.len() >= MAX_PAGES {
            let Some(q) = self.order.pop_front() else { return };
            if self.seen.remove(&q) {
                self.order.push_back(q);
            } else {
                self.pages.remove(&q);
                STATS[6].fetch_add(1, Relaxed);
            }
        }
    }
}

static KEPT: Mutex<Option<Kept>> = Mutex::new(None);

/// Pages checked (kept from an earlier copy), of them with guest changes,
/// with lost bytes, lost bytes, with race bytes, race bytes; pages let go
/// for room; copies seen.
pub static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static LOGGED: AtomicU64 = AtomicU64::new(0);
/// By the write-back's kind (marked pages, mirror, copy): pages with lost
/// bytes, then pages with raced bytes; then the same two of write-backs the
/// compute queues' recording context registered.
pub static KINDS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

fn kind_index(what: &str) -> usize {
    match what {
        "marked-page" => 0,
        "mirror" => 1,
        _ => 2,
    }
}

pub fn on() -> bool {
    crate::tune::get(crate::tune::WB_LOST) != 0
}

/// Whether guest page `p` is committed (readable as the copy writes it).
fn committed(p: u64) -> bool {
    let st = crate::mem::map_read();
    st.find(p).is_some_and(|v| v.kind != crate::mem::VmaKind::Reserved && p + PAGE <= v.end())
}

/// Right before `src` is copied into guest memory at `addr` (pages there
/// accessible): checks what the copy overwrites against the pages kept,
/// then keeps them as they will be after it. `what`: the write-back's kind;
/// `range`: the write-back's whole range; `seq`: its batch; `cs`: registered
/// by the compute queues' recording context.
pub fn before_copy(addr: u64, src: &[u8], what: &str, range: (u64, u64), seq: u64, cs: bool) {
    if src.is_empty() {
        return;
    }
    STATS[7].fetch_add(1, Relaxed);
    let end = addr + src.len() as u64;
    let mut g = KEPT.lock();
    let kept = g.get_or_insert_with(Default::default);
    apply_fills(&mut kept.pages);
    let mut p = addr & !(PAGE - 1);
    while p < end {
        let (a, b) = (addr.max(p), end.min(p + PAGE));
        let s = &src[(a - addr) as usize..(b - addr) as usize];
        if !committed(p) {
            kept.pages.remove(&p);
            p += PAGE;
            continue;
        }
        // SAFETY: a committed guest page the copy is about to write.
        let guest = unsafe { std::slice::from_raw_parts(p as *const u8, PAGE as usize) };
        match kept.pages.get_mut(&p) {
            Some(k) => {
                STATS[0].fetch_add(1, Relaxed);
                kept.seen.insert(p);
                let (lo, hi) = ((a - p) as usize, (b - p) as usize);
                if guest[lo..hi] != k[lo..hi] {
                    STATS[1].fetch_add(1, Relaxed);
                    let (lost, race, first) = classify(&guest[lo..hi], &k[lo..hi], s);
                    let first = first.map(|i| i + lo);
                    if lost > 0 {
                        STATS[2].fetch_add(1, Relaxed);
                        KINDS[kind_index(what)].fetch_add(1, Relaxed);
                        if cs {
                            KINDS[6].fetch_add(1, Relaxed);
                        }
                        STATS[3].fetch_add(lost, Relaxed);
                    }
                    if race > 0 {
                        STATS[4].fetch_add(1, Relaxed);
                        KINDS[3 + kind_index(what)].fetch_add(1, Relaxed);
                        if cs {
                            KINDS[7].fetch_add(1, Relaxed);
                        }
                        STATS[5].fetch_add(race, Relaxed);
                    }
                    if let Some(i) = first {
                        let n = LOGGED.fetch_add(1, Relaxed);
                        if n < 60 || n % 1000 == 0 {
                            // (The dwords around the first lost byte: as kept,
                            // in the guest now, as the copy writes them.)
                            let o = i & !7;
                            let q = |v: &[u8], at: usize| u64::from_le_bytes(v[at..at + 8].try_into().unwrap());
                            let sv: Vec<u8> = (0..8).map(|j| if o + j >= lo && o + j < hi { s[o + j - lo] } else { k[o + j] }).collect();
                            crate::info!(
                                "wb_lost #{}: batch {seq} {what} write-back of {:#x}+{:#x} overwrites {lost} byte(s) the CPU wrote in page {p:#x} since our last copy ({race} raced; copy [{:#x}, {:#x})); first at {:#x}: kept {:#018x}, guest {:#018x}, written {:#018x}; {}",
                                n + 1,
                                range.0,
                                range.1,
                                a,
                                b,
                                p + o as u64,
                                q(&k[..], o),
                                q(guest, o),
                                q(&sv, 0),
                                super::lazywb::describe(range.0, range.1)
                            );
                        }
                    }
                }
                // (As the guest holds it after the copy.)
                k.copy_from_slice(guest);
                k[lo..hi].copy_from_slice(s);
            }
            None => {
                kept.room();
                let mut k: Box<[u8; PAGE as usize]> = Box::new([0; PAGE as usize]);
                k.copy_from_slice(guest);
                k[(a - p) as usize..(b - p) as usize].copy_from_slice(s);
                kept.pages.insert(p, k);
                kept.order.push_back(p);
            }
        }
        p += PAGE;
    }
}

/// Of bytes the guest holds now, as kept after our last copy and as a copy
/// writes them: the CPU's changes since that the copy undoes (the copy keeps
/// the old byte: lost), the CPU's changes the copy changes otherwise (a race),
/// and the first lost byte's index.
fn classify(guest: &[u8], kept: &[u8], src: &[u8]) -> (u64, u64, Option<usize>) {
    let (mut lost, mut race, mut first) = (0u64, 0u64, None);
    for i in 0..guest.len() {
        let (gv, kv, sv) = (guest[i], kept[i], src[i]);
        if gv != kv && gv != sv {
            if sv == kv {
                lost += 1;
                first.get_or_insert(i);
            } else {
                race += 1;
            }
        }
    }
    (lost, race, first)
}

/// Fills of ours in guest memory not yet applied to the pages kept: (address,
/// length, byte). A lock of their own, never held while another is taken:
/// the graphics CP queues them under its locks, `before_copy` applies them.
static FILLS: Mutex<Vec<(u64, u64, u8)>> = Mutex::new(Vec::new());

/// Our fill of guest [addr, addr+len) with `byte` in the GPU's order (the
/// fast-clear metadata's expanded state): the pages kept take it before the
/// next comparison.
pub fn ours_fill(addr: u64, len: u64, byte: u8) {
    FILLS.lock().push((addr, len, byte));
}

/// Our writes of data in the GPU's order (engine copies made on the CPU,
/// images tiled back on the CPU), as `FILLS`.
static WRITES: Mutex<Vec<(u64, Vec<u8>)>> = Mutex::new(Vec::new());

/// Our write of `data` to guest `addr` in the GPU's order: the pages kept
/// take it before the next comparison.
pub fn ours_data(addr: u64, data: &[u8]) {
    WRITES.lock().push((addr, data.to_vec()));
}

/// The queued fills and writes into the pages kept (`KEPT` held), in the
/// order of each queue (fills and writes do not overlap in practice).
fn apply_fills(m: &mut Pages) {
    let fills = std::mem::take(&mut *FILLS.lock());
    for (addr, len, byte) in fills {
        let end = addr + len;
        let mut p = addr & !(PAGE - 1);
        while p < end {
            if let Some(k) = m.get_mut(&p) {
                let (a, b) = (addr.max(p), end.min(p + PAGE));
                k[(a - p) as usize..(b - p) as usize].fill(byte);
            }
            p += PAGE;
        }
    }
    let writes = std::mem::take(&mut *WRITES.lock());
    for (addr, data) in writes {
        let end = addr + data.len() as u64;
        let mut p = addr & !(PAGE - 1);
        while p < end {
            if let Some(k) = m.get_mut(&p) {
                let (a, b) = (addr.max(p), end.min(p + PAGE));
                k[(a - p) as usize..(b - p) as usize].copy_from_slice(&data[(a - addr) as usize..(b - addr) as usize]);
            }
            p += PAGE;
        }
    }
}

/// The per-second report line's numbers, reset (None: nothing seen).
pub fn report() -> Option<String> {
    let s: [u64; 8] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
    if s[7] == 0 {
        return None;
    }
    let kept = KEPT.lock().as_ref().map_or(0, |k| k.pages.len());
    let k: [u64; 8] = std::array::from_fn(|i| KINDS[i].swap(0, Relaxed));
    Some(format!(
        "write-backs checked for CPU writes they overwrite (`tune wb_lost`): {} copies, {} pages compared ({} changed by the CPU since our last copy), lost CPU writes in {} pages ({} bytes), races in {} pages ({} bytes); pages kept {kept}, let go for room {}; lost by kind: marked pages {}, mirror {}, copies {}; raced: {} / {} / {}; of the compute queues' context: lost {}, raced {}",
        s[7], s[0], s[1], s[2], s[3], s[4], s[5], s[6], k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]
    ))
}

#[cfg(test)]
mod tests {
    use super::classify;

    #[test]
    fn lost_and_raced_bytes() {
        // Kept after our last copy; the CPU changed bytes 1 and 2 since; the
        // GPU side's copy changes byte 2 (a race) and byte 3 (its own write).
        let kept = [1u8, 2, 3, 4, 5];
        let guest = [1u8, 9, 9, 4, 5];
        let src = [1u8, 2, 7, 8, 5];
        assert_eq!(classify(&guest, &kept, &src), (1, 1, Some(1)));
        // The copy brings the CPU's change along (a copy-in took it): nothing lost.
        assert_eq!(classify(&guest, &kept, &[1, 9, 9, 8, 5]), (0, 0, None));
        // No change by the CPU: nothing to lose, whatever the copy writes.
        assert_eq!(classify(&kept, &kept, &src), (0, 0, None));
    }
}
