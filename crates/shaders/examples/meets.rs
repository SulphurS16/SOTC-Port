//! Which programs of a pack ask something of the other lanes of their subgroup, and whether lanes may have gone different ways before: meets <pack> [--only TEXT] [--without]
//! (`--without`: as for a card without `VK_KHR_shader_maximal_reconvergence`, where nobody promises that lanes that went apart meet again.)
//! For each: how many such questions there are, how many of them come after or inside a branch that lanes may take differently, and how many lanes a group has.
use rspirv::dr::Operand;
use rspirv::spirv::{self, Op, StorageClass};
use shaders::{Options, Variant};
use std::collections::{HashMap, HashSet};
#[path = "pack.rs"]
mod pack;

/// What a translated program asks across lanes: (questions, of them where lanes may be apart, branches lanes may take differently, kinds).
pub fn asks(words: &[u32]) -> (usize, usize, usize, Vec<String>) {
    let m = rspirv::dr::load_words(words).expect("a module");
    // (Values every lane of a subgroup has alike: what comes from a question to all of them, from constants, and from those alone.)
    let mut alike: HashSet<u32> = m.types_global_values.iter().filter(|i| matches!(i.class.opcode, Op::Constant | Op::ConstantTrue | Op::ConstantFalse | Op::ConstantComposite)).filter_map(|i| i.result_id).collect();
    let input: HashSet<u32> = m.types_global_values.iter().filter(|i| i.class.opcode == Op::Variable && i.operands.first() == Some(&Operand::StorageClass(StorageClass::Input))).filter_map(|i| i.result_id).collect();
    let _ = &input;
    let (mut asked, mut apart_asked, mut apart) = (0, 0, 0);
    let mut kinds: HashMap<String, usize> = HashMap::new();
    for f in &m.functions {
        for b in &f.blocks {
            for i in &b.instructions {
                let n = format!("{:?}", i.class.opcode);
                if n.starts_with("GroupNonUniform") {
                    asked += 1;
                    apart_asked += (apart > 0) as usize;
                    *kinds.entry(n.trim_start_matches("GroupNonUniform").to_string()).or_default() += 1;
                    if !matches!(i.class.opcode, Op::GroupNonUniformShuffle | Op::GroupNonUniformQuadSwap | Op::GroupNonUniformQuadBroadcast) {
                        alike.extend(i.result_id);
                    }
                    continue;
                }
                let from = |alike: &HashSet<u32>, k: &Operand| matches!(k, Operand::IdRef(r) if !alike.contains(r) && !m.ext_inst_imports.iter().any(|x| x.result_id == Some(*r)));
                let plain = !matches!(i.class.opcode, Op::Load | Op::AccessChain | Op::FunctionCall | Op::Phi | Op::Variable) && !n.starts_with("Image") && !n.starts_with("Atomic");
                if plain && i.result_id.is_some() && !i.operands.iter().any(|k| from(&alike, k)) {
                    alike.extend(i.result_id);
                }
                if i.class.opcode == Op::BranchConditional && from(&alike, &i.operands[0]) {
                    apart += 1;
                }
            }
        }
    }
    let _ = spirv::MAGIC_NUMBER;
    let mut k: Vec<String> = kinds.into_iter().map(|(n, c)| format!("{n} {c}")).collect();
    k.sort();
    (asked, apart_asked, apart, k)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let only = a.iter().position(|x| x == "--only").and_then(|i| a.get(i + 1)).cloned();
    let o = Options { max_reconverge: !a.iter().any(|x| x == "--without"), ..Options::default() };
    let (mut n, mut bad) = (0, 0);
    for (name, h, p) in pack::programs(&a[0], only.as_deref()) {
        let Ok(x) = p.translate(&o, &Variant::default()) else { continue };
        if !x.subgroups {
            continue;
        }
        let (asked, apart_asked, apart, kinds) = asks(&x.spirv);
        n += 1;
        bad += (apart_asked > 0) as usize;
        println!("{h:016x} {:?} {:?} wave {} structured {}: {asked} questions, {apart_asked} where lanes may be apart, {apart} branches; {} {name}", p.stage, if p.stage == shaders::Stage::Compute { p.threads() } else { [0; 3] }, x.wave, x.structured, kinds.join(", "));
    }
    println!("{n} programs ask other lanes, {bad} of them where lanes may be apart");
}
