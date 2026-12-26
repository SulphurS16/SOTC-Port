//! What the pixel programs of a pack read of a triangle's three corners, and what they do with the weights I and J besides interpolating: corners <pack>
//! For each input read with `v_interp_mov_f32`: which of P0, P10 and P20, whether it is flat, linear or raw, and whether it is interpolated too, counted, with one program's name for each. Then
//! every instruction but `v_interp_p1/p2` that reads the registers of I or J before something else is put there. By that `Options::barycentric` off (cards without that extension) was made.
use shaders::Stage;
use std::collections::{BTreeMap, BTreeSet};
#[path = "pack.rs"]
mod pack;
const COUNT: [u32; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (mut pixel, mut some) = (0, 0);
    let mut reads: BTreeMap<String, (u32, String)> = BTreeMap::new();
    let mut raw: BTreeMap<String, (u32, String)> = BTreeMap::new();
    // How many locations a program needs with the second and third corner's values and I and J handed to it, and what vertex programs hand on besides their values.
    let mut places: BTreeMap<u32, (u32, String)> = BTreeMap::new();
    let mut besides: BTreeMap<String, (u32, String)> = BTreeMap::new();
    for (name, _, p) in pack::programs(&a[0], None) {
        if p.stage == Stage::Vertex {
            let c = p.registers.get(6).copied().unwrap_or(0) & 0x00E0_FFFF;
            let e = besides.entry(format!("vertex programs, PA_CL_VS_OUT_CNTL {c:#x}")).or_default();
            *e = (e.0 + 1, name.clone());
        }
        if p.stage != Stage::Pixel {
            continue;
        }
        pixel += 1;
        let addr = p.registers.get(7).copied().unwrap_or(2);
        let code = gcn::decode_program(&p.code).unwrap_or_default();
        let mut by: BTreeMap<u32, (BTreeSet<u16>, bool)> = BTreeMap::new();
        for i in code.iter().filter(|i| i.enc == gcn::Enc::Vintrp) {
            let e = by.entry(i.interp_attr()).or_default();
            if i.op == 2 { drop(e.0.insert(i.interp_vsrc())) } else { e.1 = true }
        }
        some += by.values().any(|e| !e.0.is_empty()) as u32;
        let corners = by.iter().filter(|(at, e)| e.0.iter().any(|k| *k != 2) || !e.0.is_empty() && !p.pixel_inputs[**at as usize].flat).count() as u32;
        if corners != 0 {
            let e = places.entry(by.len() as u32 + 2 * corners + (addr & 0x7 != 0) as u32 + (addr & 0x70 != 0) as u32).or_default();
            *e = (e.0 + 1, name.clone());
        }
        for (at, (which, too)) in by.iter().filter(|e| !e.1.0.is_empty()) {
            let q = p.pixel_inputs[*at as usize];
            let which: Vec<&str> = which.iter().map(|k| ["P10", "P20", "P0"][*k as usize & 3]).collect();
            let k = format!("{which:?}{}{}{}{}", if q.flat { " flat" } else { "" }, if q.linear { " linear" } else { "" }, if q.custom { " raw" } else { "" }, if *too { ", interpolated too" } else { "" });
            let e = reads.entry(k).or_default();
            *e = (e.0 + 1, name.clone());
        }
        for bit in (0..7).filter(|k| *k != 3 && addr & 1 << k != 0) {
            let first: u32 = (0..bit).filter(|k| addr & 1 << k != 0).map(|k| COUNT[k]).sum();
            for at in [first, first + 1] {
                let r = (gcn::OP_VGPR0 as u32 + at) as u16;
                for i in &code {
                    use gcn::Enc::*;
                    let vector = matches!(i.enc, Vop1 | Vop2 | Vopc | Vop3);
                    let n = match i.enc { Vop1 => 1, Vop2 | Vopc => 2, Vop3 => 3, _ => 0 };
                    let said = if vector && (0..n).any(|k| i.src(k) == r) {
                        Some(i.name())
                    } else if i.enc == Ds && i.mem_vaddr() as u32 == at {
                        Some(format!("{} {:#x} {:#x}", i.name(), i.ds_offset0(), i.ds_offset1()))
                    } else if matches!(i.enc, Mimg | Mubuf | Mtbuf | Exp) && i.mem_vaddr() as u32 == at {
                        Some(format!("{} as an address", i.name()))
                    } else {
                        None
                    };
                    if let Some(s) = said {
                        let e = raw.entry(format!("{} {s}", if at == first { "I" } else { "J" })).or_default();
                        *e = (e.0 + 1, name.clone());
                    }
                    if (vector && i.enc != Vopc || i.enc == Vintrp) && i.vdst() as u32 == at {
                        break;
                    }
                }
            }
        }
    }
    println!("{pixel} pixel programs, {some} read corners");
    for (k, (n, name)) in places {
        println!("{n:6} need {k} locations   ({name})");
    }
    for (k, (n, name)) in besides {
        println!("{n:6} {k}   ({name})");
    }
    for (k, (n, name)) in reads {
        println!("{n:6} {k}   ({name})");
    }
    for (k, (n, name)) in raw {
        println!("{n:6} {k}   ({name})");
    }
}
