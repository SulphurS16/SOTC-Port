//! How the pixel programs of a pack read what the card hands them in registers besides the interpolated values: inputs <pack> [side]
//! For each of those inputs (SPI_PS_INPUT_ADDR's bits 7 to 15: the place on the screen, the side of the surface, ...): the first instruction that reads its register before something
//! else is put there, counted by instruction and by what stands beside it, with one program's name for each. With `side`: every program that reads the side, one a line.
//! After another port (its `crates/shaders/examples/inputs.rs`, b5b8328).
use shaders::Stage;
use std::collections::BTreeMap;
#[path = "pack.rs"]
mod pack;
const NAMES: [&str; 16] = [
    "persp sample", "persp center", "persp centroid", "pull model", "linear sample", "linear center", "linear centroid", "line stipple", "x", "y", "z", "w", "side", "ancillary", "coverage", "fixed place",
];
const COUNT: [u32; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let sides = a.get(1).is_some_and(|x| x == "side");
    let mut pixel = 0;
    let mut by: BTreeMap<(usize, String), (u32, String)> = BTreeMap::new();
    for (name, h, p) in pack::programs(&a[0], None) {
        if p.stage != Stage::Pixel {
            continue;
        }
        pixel += 1;
        let addr = p.registers.get(7).copied().unwrap_or(2);
        // SPI_BARYC_CNTL's bit 24, FRONT_FACE_ALL_BITS: the side in every bit of the register, or in its sign alone.
        let all = p.registers.get(9).copied().unwrap_or(0) >> 24 & 1;
        let code = gcn::decode_program(&p.code).unwrap_or_default();
        for bit in (0..16).filter(|k| addr & 1 << k != 0) {
            let at: u32 = (0..bit).filter(|k| addr & 1 << k != 0).map(|k| COUNT[k]).sum();
            let r = (gcn::OP_VGPR0 as u32 + at) as u16;
            let mut said = "never read".to_string();
            if bit < 3 || (4..7).contains(&bit) {
                said = "given".into();
            } else {
                for i in &code {
                    use gcn::Enc::*;
                    let vector = matches!(i.enc, Vop1 | Vop2 | Vopc | Vop3);
                    let n = match i.enc { Vop1 => 1, Vop2 | Vopc => 2, Vop3 => 3, _ => 0 };
                    if vector && (0..n).any(|k| i.src(k) == r) {
                        let beside: Vec<String> = (0..n).map(|k| if i.src(k) == r { "IT".into() } else if i.src(k) >= gcn::OP_VGPR0 as u16 { "v".into() } else { format!("{:#x}", i.src(k)) }).collect();
                        said = format!("{:?} op {:#x} with {beside:?}", i.enc, i.op);
                        break;
                    }
                    if (vector && i.enc != Vopc || i.enc == Vintrp) && i.vdst() as u32 == at {
                        said = "written over first".into();
                        break;
                    }
                    if matches!(i.enc, Mimg | Mubuf | Mtbuf | Ds) && i.mem_vaddr() as u32 == at {
                        said = format!("{:?} op {:#x} as an address", i.enc, i.op);
                        break;
                    }
                }
            }
            if bit == 12 {
                said += if all == 1 { "; in all bits" } else { "; in the sign" };
                if sides {
                    println!("{h:016x} {name}: {said}");
                }
            }
            let e = by.entry((bit, said)).or_default();
            *e = (e.0 + 1, name.clone());
        }
    }
    println!("{pixel} pixel programs");
    for ((bit, k), (n, name)) in by {
        println!("{:16} {n:6} {k}   ({name})", NAMES[bit]);
    }
}
