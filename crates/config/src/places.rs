//! Whether the game's program is laid out as the one the port was made with, looked at before anything in it is changed.
//!
//! The game was sold in five regions, as far as anybody can tell with one program for all: it lists them itself (0x52ec10), and a line of `gameversion.txt` says whose it is. Only Europe's
//! was ever seen here. The port changes some hundreds of places in it and calls its functions by where they lie; in a program laid out otherwise that would end in a crash somewhere.
//! `places.txt` names the functions those places lie in, by where each begins, and the program's own table says where its functions begin (`Module::functions`): in one built from other code
//! hardly any would be there. Where all are, the game goes on, whatever its number is; else the start is refused with a word for the player, and the log has the program's fingerprint.
//! (No sum of the game's program is needed for that: until 2026-12-26 the list had one for each place.)
//!
//! `SOTC_PLACES=FILE` in a run writes the list anew (`tools/build/places.py`, before a release and whenever the port takes over more).

const LIST: &str = include_str!("places.txt");

/// The functions the port changes, by where they begin.
pub fn list() -> impl Iterator<Item = u64> {
    LIST.lines().filter_map(|l| u64::from_str_radix(l.trim(), 16).ok())
}

/// Holds a program against the list: how many functions it names, and those that don't begin where they should.
pub fn differ(functions: &[u64]) -> (usize, Vec<u64>) {
    let bad = list().filter(|p| functions.binary_search(p).is_err()).collect();
    (list().count(), bad)
}

/// Looks at the game's program. Ok: how many functions the port knows were found; Err: what to write into the log.
pub fn check(m: &sce_elf::Module) -> Result<usize, String> {
    let (n, bad) = differ(&m.functions());
    match bad.first() {
        None => Ok(n),
        Some(first) => Err(format!("the program is laid out otherwise: {} of {n} functions lie elsewhere, the first +{first:#x}", bad.len())),
    }
}

/// The functions changed bytes lie in, as a new list: `changed`, their places; `functions`, where the program's begin.
pub fn listed(changed: &[u64], functions: &[u64]) -> String {
    let mut l: Vec<u64> = changed.iter().filter_map(|p| functions[..functions.partition_point(|f| f <= p)].last().copied()).collect();
    l.sort_unstable();
    l.dedup();
    l.iter().map(|p| format!("{p:x}\n")).collect()
}
/// Whether a new list is the one the port has.
pub fn is_the_same(new: &str) -> bool {
    new == LIST.replace('\r', "")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_laid_out_otherwise_is_told() {
        let l: Vec<u64> = list().collect();
        assert!(l.len() > 250 && l.windows(2).all(|w| w[0] < w[1]), "{} functions", l.len());
        assert_eq!(differ(&l), (l.len(), vec![]));
        // One of them sixteen bytes further on, and none at all.
        let mut other = l.clone();
        other[7] += 16;
        assert_eq!(differ(&other).1, [l[7]]);
        assert_eq!(differ(&[]).1.len(), l.len());
        assert_eq!(listed(&[0x108, 0x20, 0x104, 0x250], &[0x10, 0x100, 0x200, 0x300]), "10\n100\n200\n");
    }
}
