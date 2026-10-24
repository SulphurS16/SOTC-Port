//! relafind: data references a module's relocations create -- the places
//! (module offsets) that hold a pointer to a given address once relocated.
//! Strings and functions that only data tables point to (condition-name
//! tables, callback tables) have no code references to find.
//!
//! usage: relafind <module> <hex address>[,<hex address>...] [--near <bytes>]
//!        relafind <module> --dump      (every relocation: "offset addend")
//!        relafind <module> --read <hex address> <bytes>
//! (`--near N`: also pointers up to N bytes past each address. `--read`: the
//! bytes at a module address as loaded -- from the file-backed segment, with
//! each relocated qword replaced by its target -- as hex qwords.)

use sce_elf::Module;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: relafind <module> <hex addr>[,..] [--near N] | --dump");
    let m = Module::parse(std::fs::read(&path).expect("read module")).expect("parse module");
    let info = m.dynamic().expect("dynamic info");
    let relas = || info.relas.iter().chain(info.plt_relas.iter());
    let first = args.next().expect("address list or --dump");
    if first == "--dump" {
        for r in relas() {
            println!("{:#x} {:#x}", r.offset, r.addend as u64);
        }
        return;
    }
    if first == "--read" {
        let hex = |s: String| u64::from_str_radix(s.trim_start_matches("0x"), 16).expect("hex address");
        let addr = hex(args.next().expect("--read needs an address"));
        let len: u64 = args.next().and_then(|v| v.parse().ok()).expect("--read needs a byte count");
        let (i, p) = m
            .phdrs
            .iter()
            .enumerate()
            .find(|(_, p)| p.p_type == 1 && addr >= p.p_vaddr && addr < p.p_vaddr + p.p_memsz)
            .expect("no loadable segment holds that address");
        let seg = m.segment_data(i).unwrap_or(&[]);
        let fixups: std::collections::HashMap<u64, u64> = relas().map(|r| (r.offset, r.addend as u64)).collect();
        let byte = |a: u64| seg.get((a - p.p_vaddr) as usize).copied().unwrap_or(0);
        let mut a = addr & !7;
        while a < addr + len {
            let v = fixups.get(&a).copied().unwrap_or_else(|| (0..8).fold(0u64, |v, k| v | (byte(a + k) as u64) << (8 * k)));
            println!("{a:#010x} {v:016x}{}", if fixups.contains_key(&a) { " (reloc)" } else { "" });
            a += 8;
        }
        return;
    }
    let targets: Vec<u64> = first
        .split(',')
        .map(|t| u64::from_str_radix(t.trim().trim_start_matches("0x"), 16).expect("hex address"))
        .collect();
    let mut near = 0u64;
    while let Some(a) = args.next() {
        if a == "--near" {
            near = args.next().and_then(|v| v.parse().ok()).expect("--near needs a byte count");
        }
    }
    for r in relas() {
        let a = r.addend as u64;
        for &t in &targets {
            if a >= t && a <= t + near {
                println!("{:#010x} -> {:#x}{}", r.offset, a, if a == t { String::new() } else { format!(" ({:#x}+{:#x})", t, a - t) });
            }
        }
    }
}
