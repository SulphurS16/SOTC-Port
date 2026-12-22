//! Shows programs of a pack (tools/unpack: `pack`): look <pack> list [text] | look <pack> <text or hash> [number in the file]
use shaders::{Options, Program, Stage, Variant};
#[path = "pack.rs"]
mod pack;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let list = a[1] == "list";
    let text = if list { a.get(2).cloned().unwrap_or_default() } else { a[1].clone() };
    let hash = u64::from_str_radix(&text, 16).ok().filter(|_| text.len() == 16);
    let which: Option<usize> = if list { None } else { a.get(2).and_then(|x| x.parse().ok()) };
    let mut shown = 0;
    pack::each(&a[0], |name, d| {
        if !name.ends_with("_shipping.csdr") || (hash.is_none() && !name.contains(&text)) || (!list && shown > 0) { return; }
        for (i, p) in Program::all(d).into_iter().enumerate() {
            let p = match p { Ok(p) => p, Err(e) => { if hash.is_none() { println!("{name} [{i}] {e}"); } continue; } };
            let h = pack::hash(&p.code);
            if hash.is_some_and(|x| x != h && x != pack::head(&p.code)) { continue; }
            shown += 1;
            if list { println!("{h:016x} {name} [{i}] {:?} {} words, {} user registers, inputs {:?} exports {:?}", p.stage, p.code.len(), p.user_registers(), p.pixel_inputs.len(), p.exports.len()); continue; }
            if which.is_some_and(|w| w != i) { continue; }
            println!("==== {name} [{i}] {h:016x} (head {:016x}) {:?}: {} words, embedded {} words", shaders::program::hash(&p.code[..p.code.len().min(64)]), p.stage, p.code.len(), p.embedded.len());
            println!("registers {:x?}", p.registers);
            println!("usage {:?}", p.usage);
            if p.stage == Stage::Pixel { for x in &p.pixel_inputs { println!("  input {x:?}"); } }
            for x in &p.exports { println!("  export {x:?}"); }
            if let Ok(x) = p.translate(&Options::default(), &Variant::default()) { println!("images {:?}\nwarnings {:?}", x.images, x.warnings); }
            let code = gcn::decode_program(&p.code).expect("decodes");
            println!("{}", gcn::listing(&code));
        }
    });
}
