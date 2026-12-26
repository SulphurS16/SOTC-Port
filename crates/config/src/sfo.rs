//! The console's parameter files (`param.sfo`): what a game or a save says of itself.

use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum SfoValue {
    Int(u32),
    Str(String),
}

/// Keys with integer or string values (binary values as lossy strings). None for a malformed file.
pub fn parse_sfo(b: &[u8]) -> Option<HashMap<String, SfoValue>> {
    let rd32 = |o: usize| b.get(o..o + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap()));
    let rd16 = |o: usize| b.get(o..o + 2).map(|s| u16::from_le_bytes(s.try_into().unwrap()));
    if rd32(0)? != 0x4653_5000 {
        return None;
    }
    let (keys, data, n) = (rd32(8)? as usize, rd32(12)? as usize, rd32(16)? as usize);
    let mut m = HashMap::new();
    for i in 0..n.min(1024) {
        let e = 20 + i * 16;
        let ko = keys + rd16(e)? as usize;
        let fmt = rd16(e + 2)?;
        let len = rd32(e + 4)? as usize;
        let off = data + rd32(e + 12)? as usize;
        let kb = b.get(ko..)?;
        let key = String::from_utf8_lossy(&kb[..kb.iter().position(|&c| c == 0).unwrap_or(kb.len())]).into_owned();
        let v = if fmt == 0x0404 {
            SfoValue::Int(rd32(off)?)
        } else {
            let s = b.get(off..off + len)?;
            let end = s.iter().position(|&c| c == 0).unwrap_or(s.len());
            SfoValue::Str(String::from_utf8_lossy(&s[..end]).into_owned())
        };
        m.insert(key, v);
    }
    Some(m)
}

/// Such a file with these texts (for tests).
#[cfg(test)]
pub fn of(l: &[(&str, &str)]) -> Vec<u8> {
    let (mut keys, mut data, mut table) = (Vec::new(), Vec::new(), Vec::new());
    for (k, v) in l {
        table.extend((keys.len() as u16).to_le_bytes());
        table.extend(0x0204u16.to_le_bytes());
        [v.len() as u32 + 1, v.len() as u32 + 1, data.len() as u32].iter().for_each(|n| table.extend(n.to_le_bytes()));
        keys.extend(k.bytes().chain([0]));
        data.extend(v.bytes().chain([0]));
    }
    let at = 20 + table.len() as u32;
    let head = [0x4653_5000, 0x101, at, at + keys.len() as u32, l.len() as u32];
    head.iter().flat_map(|n: &u32| n.to_le_bytes()).chain(table).chain(keys).chain(data).collect()
}

/// A text of such a file; nothing where it has none.
pub fn text(m: &HashMap<String, SfoValue>, key: &str) -> String {
    match m.get(key) {
        Some(SfoValue::Str(s)) => s.clone(),
        _ => String::new(),
    }
}
