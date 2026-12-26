//! The game's program held against the places the port changes in it (`sotc_config::places`), and the list of them written anew.

use std::path::Path;

/// Looks at the game's program before it is loaded. Err: what to write into the log.
pub fn check(m: &sce_elf::Module) -> Result<(), String> {
    let n = sotc_config::places::check(m)?;
    crate::info!("the game's program: all {n} functions the port changes lie where they were");
    Ok(())
}

/// What the port changed in the program (`before`: as it was), as a new list.
pub fn write(before: &[u8], now: &[u8], eboot: &Path, to: &str) {
    let Some(m) = std::fs::read(eboot).ok().and_then(|b| sce_elf::Module::parse(b).ok()) else { return };
    let Some(p) = m.phdrs.iter().find(|p| p.p_type == sce_elf::PT_LOAD && p.p_flags & 1 != 0) else { return };
    let end = ((p.p_vaddr + p.p_filesz) as usize).min(before.len());
    let changed: Vec<u64> = (p.p_vaddr as usize..end).step_by(0x1000).flat_map(|a| {
        // (Pages at a time: nearly all are as they were.)
        let page = a..(a + 0x1000).min(end);
        if before[page.clone()] == now[page.clone()] { vec![] } else { page.filter(|&i| before[i] != now[i]).map(|i| i as u64).collect() }
    }).collect();
    let text = sotc_config::places::listed(&changed, &m.functions());
    match std::fs::write(to, &text) {
        Ok(()) => crate::info!("places: {} functions written to {to}; the list in the port {}", text.lines().count(), if sotc_config::places::is_the_same(&text) { "is the same" } else { "is another" }),
        Err(e) => crate::warn!("places: {to}: {e}"),
    }
}
