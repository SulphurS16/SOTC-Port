//! Texture LOD statistics for the title's texture streaming (PM4
//! `GET_LOD_STATS`, opcode 0x8E).
//!
//! A T# with `LOD_HW_CNT_EN` (dword 6 bit 20) has the texture units count how
//! it is sampled in its counter bank (`COUNTER_BANK_ID`, dword 6 bits 12-19;
//! 256 banks), and `GET_LOD_STATS` writes the banks to memory. Shadow of the
//! Colossus streams the fine mips of its textures from these numbers: without
//! them it never loads more than the 256x256 mips of its 2048x2048 textures
//! (a traced Shrine frame: 448 of 506 viewed at levels 3..11). Its builder
//! (Shadow_Shipping+0x86a880) emits header 0xC0028E00 and three dwords: size -
//! 32, address >> 6, address bits 38-39 | 0xBFC00. The title reads 256 u64
//! entries at +0x40, and alternately the same at +0x840; an entry holds the
//! finest mip sampled in bits 56-59 (15: not sampled) and how much in bits
//! 32-55 (its streaming priority). Layout and semantics as studied in another
//!
//! The port does not know the LOD the texture units would compute. Every bank
//! bound by a draw or dispatch since the last report reads as sampled at one
//! level (`tune lod_level`, default 2: 512x512 for the 2048x2048 textures),
//! its bind count scaled as the amount; the others as not sampled, so the
//! title may drop their fine mips (the other port: banks kept "sampled" for
//! ~3 s made the title overfill its pool; level 3 made it free mips still
//! being sampled).

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

static USES: [AtomicU32; 256] = [const { AtomicU32::new(0) }; 256];
/// Reports written and banks reported sampled (all reports), for the log.
pub static REPORTS: AtomicU64 = AtomicU64::new(0);
pub static SAMPLED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Shader preparation on this thread is not execution (compute pipeline
    /// prefetch workers): its T#s are not counted.
    static QUIET: Cell<bool> = const { Cell::new(false) };
}

/// Marks this thread's shader preparations as not counting (prefetch).
pub fn set_quiet(quiet: bool) {
    QUIET.with(|q| q.set(quiet));
}

/// Counts a bound T# (its 8 dwords) when its LOD counter is enabled.
pub fn note_tsharp(w: &[u32; 8]) {
    if (w[6] >> 20) & 1 != 0 && !QUIET.with(|q| q.get()) {
        USES[((w[6] >> 12) & 0xFF) as usize].fetch_add(1, Ordering::Relaxed);
    }
}

/// One report: the 256 bank entries (counts reset) and how many read as
/// sampled.
pub fn report() -> ([u64; 256], u32) {
    let level = crate::tune::get(crate::tune::LOD_LEVEL).clamp(0, 14) as u64;
    let mut out = [0u64; 256];
    let mut sampled = 0;
    for (e, u) in out.iter_mut().zip(USES.iter()) {
        let n = u.swap(0, Ordering::Relaxed) as u64;
        *e = if n > 0 {
            sampled += 1;
            (level << 56) | ((n * 256).clamp(1, 0xFF_FFFF) << 32)
        } else {
            0xF << 56
        };
    }
    REPORTS.fetch_add(1, Ordering::Relaxed);
    SAMPLED.fetch_add(sampled as u64, Ordering::Relaxed);
    (out, sampled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enabled_banks_report_the_level_and_reset() {
        // (The only test using the banks and `lod_level`.)
        let mut t = [0u32; 8];
        t[6] = (1 << 20) | (0x6f << 12);
        note_tsharp(&t);
        note_tsharp(&t);
        // Counting disabled: not counted.
        let mut off = t;
        off[6] = 0x78 << 12;
        note_tsharp(&off);
        crate::tune::set("lod_level", "2").unwrap();
        let (e, n) = report();
        assert_eq!(n, 1);
        assert_eq!(e[0x6f], (2u64 << 56) | (512u64 << 32));
        assert_eq!(e[0x78], 0xF << 56);
        // The counts were reset by the report.
        let (e, n) = report();
        assert_eq!(n, 0);
        assert_eq!(e[0x6f], 0xF << 56);
    }
}
