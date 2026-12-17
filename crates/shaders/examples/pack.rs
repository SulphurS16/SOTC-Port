//! Reads a pack of shader files (tools/unpack: `pack`).
use shaders::Program;

#[allow(dead_code)]
pub fn each(path: &str, mut f: impl FnMut(&str, &[u8])) {
    let b = std::fs::read(path).expect("the pack");
    let u32at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let mut o = 0;
    while o < b.len() {
        let nl = u32at(o);
        let name = String::from_utf8_lossy(&b[o + 4..o + 4 + nl]).to_string();
        let dl = u32at(o + 4 + nl);
        f(&name, &b[o + 8 + nl..o + 8 + nl + dl]);
        o += 8 + nl + dl;
    }
}

/// FNV-1a over the program's words: its name everywhere.
#[allow(dead_code)]
pub fn hash(words: &[u32]) -> u64 {
    words.iter().fold(0xcbf2_9ce4_8422_2325, |h, w| w.to_le_bytes().iter().fold(h, |h, b| (h ^ *b as u64).wrapping_mul(0x100_0000_01b3)))
}

/// The same over its first 64 words: finds a program recorded in play, whose end isn't known.
#[allow(dead_code)]
pub fn head(words: &[u32]) -> u64 {
    hash(&words[..words.len().min(64)])
}

/// The different programs of the player's build: name (and place in the file), hash of the code, the program.
#[allow(dead_code)]
pub fn programs(path: &str, only: Option<&str>) -> Vec<(String, u64, Program)> {
    let mut seen = std::collections::HashSet::new();
    let mut v = Vec::new();
    each(path, |name, d| {
        if !name.ends_with("_shipping.csdr") || only.is_some_and(|t| !name.contains(t)) { return; }
        for (i, p) in Program::all(d).into_iter().enumerate() {
            let Ok(p) = p else { continue };
            let h = hash(&p.code);
            if seen.insert(h) { v.push((format!("{name} [{i}]"), h, p)); }
        }
    });
    v
}
#[allow(dead_code)]
fn main() {}
