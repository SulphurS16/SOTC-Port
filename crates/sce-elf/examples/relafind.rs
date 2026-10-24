//! relafind: data references a module's relocations create -- the places
//! (module offsets) that hold a pointer to a given address once relocated.
//! Strings and functions that only data tables point to (condition-name
//! tables, callback tables) have no code references to find.
//!
//! usage: relafind <module> <hex address>[,<hex address>...] [--near <bytes>]
//!        relafind <module> --dump      (every relocation: "offset addend")
//! (`--near N`: also pointers up to N bytes past each address.)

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
