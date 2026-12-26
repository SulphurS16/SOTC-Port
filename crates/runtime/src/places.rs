//! Whether the game's program is laid out as the one the port was made with, looked at before anything in it is changed.
//!
//! The game was sold in five regions, as far as anybody can tell with one program for all: it lists them itself (0x52ec10), and a line of `gameversion.txt` says whose it is. Only Europe's
//! was ever seen here. The port changes some hundreds of places in it and calls its functions by where they lie; in a program laid out otherwise that would end in a crash somewhere.
//! `places.txt` holds where those places are, with a sum of the 64 bytes that lie there: where all are the same the game goes on, whatever its number is; else the start is refused with a word
//! for the player, and the log has the program's fingerprint.
//!
//! `SOTC_PLACES=FILE` in a run writes the list anew (`tools/build/places.py`, before a release and whenever the port takes over more).

use std::path::Path;

const LIST: &str = include_str!("places.txt");
/// So many bytes at each place.
const LONG: usize = 64;

fn sum(b: &[u8]) -> u32 {
    b.iter().fold(0x811c_9dc5u32, |h, b| (h ^ *b as u32).wrapping_mul(0x0100_0193))
}
/// The places of the list and their sums.
fn list(text: &str) -> impl Iterator<Item = (usize, u32)> + '_ {
    text.lines().filter_map(|l| {
        let (at, sum) = l.split_once(' ')?;
        Some((usize::from_str_radix(at, 16).ok()?, u32::from_str_radix(sum, 16).ok()?))
    })
}
fn at(code: &[u8], from: u64, place: usize) -> &[u8] {
    let i = place.saturating_sub(from as usize).min(code.len());
    &code[i..(i + LONG).min(code.len())]
}

/// Holds the program's code (as the file has it, from `from` on) against the list: how many places there are, and those that differ.
pub fn differ(code: &[u8], from: u64) -> (usize, Vec<usize>) {
    let l: Vec<_> = list(LIST).collect();
    let bad = l.iter().filter(|p| sum(at(code, from, p.0)) != p.1).map(|p| p.0).collect();
    (l.len(), bad)
}

/// The program's code: where it begins, and its bytes in the file.
fn code(m: &sce_elf::Module) -> Option<(u64, &[u8])> {
    let i = m.phdrs.iter().position(|p| p.p_type == sce_elf::PT_LOAD && p.p_flags & 1 != 0)?;
    Some((m.phdrs[i].p_vaddr, m.segment_data(i)?))
}

/// Looks at the game's program before it is loaded. Err: what to write into the log.
pub fn check(m: &sce_elf::Module) -> Result<(), String> {
    let Some((from, code)) = code(m) else { return Err("the program has no code".into()) };
    let (n, bad) = differ(code, from);
    if bad.is_empty() {
        crate::info!("the game's program: all {n} places the port knows are where they were");
        return Ok(());
    }
    Err(format!("the program is laid out otherwise: {} of {n} places differ, the first +{:#x}", bad.len(), bad[0]))
}

/// What the port changed in the program (`before`: as it was), as a new list.
pub fn write(before: &[u8], now: &[u8], eboot: &Path, to: &str) {
    let Some(m) = std::fs::read(eboot).ok().and_then(|b| sce_elf::Module::parse(b).ok()) else { return };
    let Some((from, code)) = code(&m) else { return };
    let mut l: Vec<usize> = Vec::new();
    let end = (from as usize + code.len()).min(before.len());
    let mut i = from as usize;
    while i < end {
        // (Pages at a time: nearly all are as they were.)
        let page = (i + 0x1000).min(end);
        if before[i..page] == now[i..page] {
            i = page;
            continue;
        }
        while i < page {
            if before[i] != now[i] {
                l.push(i);
                i += LONG;
            } else {
                i += 1;
            }
        }
    }
    let text: String = l.iter().map(|&p| format!("{p:x} {:08x}\n", sum(at(code, from, p)))).collect();
    match std::fs::write(to, &text) {
        Ok(()) => crate::info!("places: {} written to {to}; the list in the port {}", l.len(), if text == LIST.replace('\r', "") { "is the same" } else { "is another" }),
        Err(e) => crate::warn!("places: {to}: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_laid_out_otherwise_is_told() {
        let l: Vec<_> = list(LIST).collect();
        assert!(l.len() > 300 && l.windows(2).all(|w| w[0].0 < w[1].0), "{} places", l.len());
        let (n, bad) = differ(&[0; 0x1000], 0);
        assert_eq!((n, bad.len()), (l.len(), l.len()));
        let code: Vec<u8> = (0..0x200u32).map(|i| (i * 7) as u8).collect();
        assert_ne!(sum(at(&code, 0x100, 0x140)), sum(at(&code, 0x100, 0x141)));
        assert_eq!(at(&code, 0x100, 0x140)[0], code[0x40]);
        assert!(at(&code, 0, 0x5000).is_empty());
    }
}
