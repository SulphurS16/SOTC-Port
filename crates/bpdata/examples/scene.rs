//! A UI scene of the game's as a tree: objects with their components' classes; with a name, all that object's (and its children's) properties.
//!   cargo run --release -p bpdata --example scene -- FILE.cgpr [NAME]        (files as a run unpacks them: SOTC_DUMP_RESOURCES=ui/_cmn/mainmenu.cgpr)
use bpdata::scene::{Object, Scene, as_string, crc32};

const NAMES: &[&str] = &["Element", "Scene", "Text", "X", "Y", "Width", "Height", "Name", "Key", "Value", "Event", "Button", "ButtonConfig", "Enabled", "Visible", "Label", "Id", "Type", "Color", "Alpha", "Target", "Action", "Hash", "Input", "OnPress", "Layout", "Grid", "Selected"];
fn name(h: u32) -> String {
    NAMES.iter().find(|n| crc32(n) == h).map_or_else(|| format!("{h:08x}"), |n| n.to_string())
}
fn show(o: &Object, depth: usize, want: Option<&str>, inside: bool) {
    let inside = inside || want == Some(o.name.as_str());
    let pad = "  ".repeat(depth);
    if want.is_none() || inside {
        println!("{pad}{} [{}] {} children", o.name, o.comps.iter().map(|c| c.class().map_or("-".into(), name)).collect::<Vec<_>>().join(" "), o.children.len());
    }
    if inside && want.is_some() {
        for c in &o.comps {
            println!("{pad}  * {} ({} bytes)", c.class().map_or("-".into(), name), c.data.len());
            c.visit(&mut |path, v| {
                let t = as_string(v).map_or_else(|| v.iter().take(24).map(|b| format!("{b:02x}")).collect::<String>(), |s| format!("\"{s}\""));
                let f = if v.len() == 4 { format!("  ({})", f32::from_le_bytes(v.try_into().unwrap())) } else { String::new() };
                println!("{pad}      {} = {t}{f}", path.iter().map(|h| name(*h)).collect::<Vec<_>>().join(" > "));
            });
        }
    }
    o.children.iter().for_each(|c| show(c, depth + 1, want, inside));
}
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let s = Scene::parse(&std::fs::read(&a[0]).unwrap()).unwrap();
    s.tops.iter().for_each(|o| show(o, 0, a.get(1).map(String::as_str), false));
}
