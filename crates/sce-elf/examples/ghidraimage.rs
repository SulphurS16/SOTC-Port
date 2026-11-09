//! ghidraimage: a module as Ghidra can load it (the user's permission to use
//! Ghidra, 2026-11-09; docs/TOOLS.md "Ghidra"). Ghidra's ELF loader does not
//! know the PS4's dynamic section (`PT_SCE_DYNLIBDATA`), so its relocations
//! would stay unapplied; this writes what the loader would have made:
//!
//!   <out>/image.bin      the loadable segments at their addresses (base 0),
//!                        every relocation applied; imported symbols point
//!                        at stubs (a `ret` each) past the image's end
//!   <out>/labels.txt     "hex address name": imports by name where the names
//!                        file knows their NID (else `imp_<nid>`), the
//!                        module's own exports, `entry`, `init`, `fini`
//!   <out>/functions.txt  "hex address": function starts from the
//!                        .eh_frame_hdr table (one per FDE)
//!   <out>/segments.txt   "hex start hex end flags" of each loadable segment
//!
//! usage: ghidraimage <module> <out dir> [names file, default data/ps4-names.txt]
//! Import into Ghidra as a raw binary (x86:LE:64:default, base 0) and run
//! tools/ghidra/SotcImage.java (labels, functions, segment permissions).
//! The output is game-derived: write it under local\ only.

use sce_elf::nid;
use sce_elf::{Module, PT_GNU_EH_FRAME, PT_LOAD};
use std::collections::HashMap;
use std::io::Write;

const R_X86_64_64: u32 = 1;
const R_X86_64_GLOB_DAT: u32 = 6;
const R_X86_64_JUMP_SLOT: u32 = 7;
const R_X86_64_RELATIVE: u32 = 8;
const STUB: u64 = 16;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: ghidraimage <module> <out dir> [names file]");
    let out = std::path::PathBuf::from(args.next().expect("an output folder"));
    let names_file = args.next().unwrap_or_else(|| "data/ps4-names.txt".into());
    let m = Module::parse(std::fs::read(&path).expect("read module")).expect("parse module");
    let info = m.dynamic().expect("dynamic info");
    std::fs::create_dir_all(&out).expect("create the output folder");

    // Known names by NID.
    let mut known: HashMap<String, String> = HashMap::new();
    if let Ok(text) = std::fs::read_to_string(&names_file) {
        for l in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            known.insert(nid::nid_for_name(l), l.to_string());
        }
    }
    let name_of = |sym: &str| -> String {
        match nid::split_symbol(sym) {
            Some((n, _, _)) => known.get(n).cloned().unwrap_or_else(|| format!("imp_{}", n.replace(['+', '-'], "_"))),
            None => sym.to_string(),
        }
    };

    // The image: loadable segments at their addresses.
    let loads: Vec<(usize, &sce_elf::Phdr)> = m.phdrs.iter().enumerate().filter(|(_, p)| p.p_type == PT_LOAD).collect();
    let end = loads.iter().map(|(_, p)| p.p_vaddr + p.p_memsz).max().expect("no loadable segment");
    let stubs_at = (end + 0xFFFF) & !0xFFFF;
    // Imported symbols: one stub each.
    let mut stub_of: HashMap<usize, u64> = HashMap::new();
    for r in info.relas.iter().chain(info.plt_relas.iter()) {
        let t = r.r_type();
        if matches!(t, R_X86_64_64 | R_X86_64_GLOB_DAT | R_X86_64_JUMP_SLOT) {
            let s = r.sym();
            if info.symbols.get(s).is_some_and(|sym| !sym.is_defined()) {
                let n = stub_of.len() as u64;
                stub_of.entry(s).or_insert(stubs_at + n * STUB);
            }
        }
    }
    let total = stubs_at + stub_of.len() as u64 * STUB;
    let mut img = vec![0u8; total as usize];
    let mut seglines = Vec::new();
    for (i, p) in &loads {
        if let Some(d) = m.segment_data(*i) {
            let n = d.len().min(p.p_filesz as usize);
            img[p.p_vaddr as usize..p.p_vaddr as usize + n].copy_from_slice(&d[..n]);
        }
        let f = format!("{}{}{}", if p.p_flags & 4 != 0 { "r" } else { "-" }, if p.p_flags & 2 != 0 { "w" } else { "-" }, if p.p_flags & 1 != 0 { "x" } else { "-" });
        seglines.push(format!("{:x} {:x} {f}", p.p_vaddr, p.p_vaddr + p.p_memsz));
    }
    for &a in stub_of.values() {
        img[a as usize] = 0xC3;
    }
    // Relocations.
    let (mut applied, mut skipped) = (0u64, HashMap::<u32, u64>::new());
    for r in info.relas.iter().chain(info.plt_relas.iter()) {
        let t = r.r_type();
        let value = match t {
            R_X86_64_RELATIVE => Some(r.addend as u64),
            R_X86_64_64 | R_X86_64_GLOB_DAT | R_X86_64_JUMP_SLOT => info.symbols.get(r.sym()).map(|sym| {
                let base = if sym.is_defined() { sym.value } else { stub_of[&r.sym()] };
                if t == R_X86_64_64 { base.wrapping_add(r.addend as u64) } else { base }
            }),
            _ => None,
        };
        match value {
            Some(v) if (r.offset + 8) as usize <= img.len() => {
                img[r.offset as usize..r.offset as usize + 8].copy_from_slice(&v.to_le_bytes());
                applied += 1;
            }
            _ => *skipped.entry(t).or_default() += 1,
        }
    }
    std::fs::write(out.join("image.bin"), &img).expect("write image.bin");
    std::fs::write(out.join("segments.txt"), seglines.join("\n") + "\n").expect("write segments.txt");

    // Labels.
    let mut labels: Vec<(u64, String)> = Vec::new();
    for (&s, &a) in &stub_of {
        labels.push((a, name_of(&info.symbols[s].name)));
    }
    for sym in info.symbols.iter().filter(|s| s.is_defined() && s.value != 0 && s.value < end) {
        labels.push((sym.value, name_of(&sym.name)));
    }
    labels.push((m.ehdr.e_entry, "entry".into()));
    if let Some(a) = info.init {
        labels.push((a, "init".into()));
    }
    if let Some(a) = info.fini {
        labels.push((a, "fini".into()));
    }
    labels.sort();
    let mut f = std::fs::File::create(out.join("labels.txt")).expect("write labels.txt");
    for (a, n) in &labels {
        writeln!(f, "{a:x} {n}").unwrap();
    }

    // Function starts from .eh_frame_hdr (version 1; the table's encoding,
    // usually datarel|sdata4: offsets from the header's own address).
    let mut funcs = Vec::new();
    if let Some(i) = m.find_phdr(PT_GNU_EH_FRAME) {
        let p = m.phdrs[i];
        let h = &img[p.p_vaddr as usize..(p.p_vaddr + p.p_memsz) as usize];
        let (ptr_enc, count_enc, table_enc) = (h[1], h[2], h[3]);
        let mut o = 4usize;
        let mut rd = |enc: u8, o: &mut usize| -> u64 {
            let v = match enc & 0x0F {
                0x03 => {
                    let v = u32::from_le_bytes(h[*o..*o + 4].try_into().unwrap()) as u64;
                    *o += 4;
                    v
                }
                0x0B => {
                    let v = i32::from_le_bytes(h[*o..*o + 4].try_into().unwrap()) as i64 as u64;
                    *o += 4;
                    v
                }
                0x04 | 0x0C => {
                    let v = u64::from_le_bytes(h[*o..*o + 8].try_into().unwrap());
                    *o += 8;
                    v
                }
                e => panic!("eh_frame_hdr encoding {e:#x} not handled"),
            };
            match enc & 0x70 {
                0x00 => v,
                0x10 => (p.p_vaddr + (*o as u64)).wrapping_add(v), // pcrel (after the value: an approximation for sdata4)
                0x30 => p.p_vaddr.wrapping_add(v),                 // datarel
                e => panic!("eh_frame_hdr application {e:#x} not handled"),
            }
        };
        let _eh_frame = rd(ptr_enc, &mut o);
        let count = rd(count_enc & 0x0F, &mut o);
        for _ in 0..count {
            let start = rd(table_enc, &mut o);
            let _fde = rd(table_enc, &mut o);
            funcs.push(start);
        }
    }
    funcs.sort_unstable();
    funcs.dedup();
    let text: String = funcs.iter().map(|a| format!("{a:x}\n")).collect();
    std::fs::write(out.join("functions.txt"), text).expect("write functions.txt");
    println!(
        "image {:#x} bytes ({} segments), {} relocations applied (skipped by type: {:?}), {} imports ({} named), {} labels, {} function starts",
        img.len(),
        loads.len(),
        applied,
        skipped,
        stub_of.len(),
        labels.iter().filter(|(a, n)| *a >= stubs_at && !n.starts_with("imp_")).count(),
        labels.len(),
        funcs.len()
    );
}
