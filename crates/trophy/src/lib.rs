//! The trophy set's names and details for the runtime's achievements: the
//! package's `sce_sys/trophy/trophy00.trp` holds the icons as plain PNGs, but
//! `TROPCONF.ESFM` (grades, hidden flags) and `TROP*.ESFM` (names and details
//! per language) are AES-128-CBC encrypted -- each file a 16-byte IV, then the
//! data -- with a key derived from the PS4's trophy key (user-supplied, like
//! the package keys) and the title's NP communication ID: AES-128 of the ID,
//! NUL-padded to 16 bytes, under the trophy key. The ID comes from the
//! package's npbind.dat (an encrypted package entry `sotc-prep extract` and
//! `meta` write to `sce_sys/`; this title's: NPWR13427_00); without it every
//! `NPWRnnnnn_00` is tried against TROPCONF's first block, which must begin
//! the files' signature comment (`<!--Sce-Np-Trophy-Signature: ..-->`, then
//! the XML) or an XML declaration. The decrypted files are game-derived:
//! written under the user's folders only.
//!
//! The trophy key is the player's own, entered in the launcher and kept in
//! `trophy-key.txt` in their folder; it is never shipped, shown again or
//! logged. (`key_in` and the key's file are Another port's.)

use aes::Aes128;
use aes::cipher::{BlockDecrypt, BlockEncrypt, KeyInit, generic_array::GenericArray};
use std::path::{Path, PathBuf};

/// A `.trp` entry: name, offset and size in the file.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub name: String,
    pub offset: usize,
    pub size: usize,
}

fn be32(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(o..o + 4)?.try_into().ok()?))
}

fn be64(b: &[u8], o: usize) -> Option<u64> {
    Some(u64::from_be_bytes(b.get(o..o + 8)?.try_into().ok()?))
}

/// The entries of a `.trp` file (magic DC A2 4D 00, the count at 0x10, 64-byte
/// entries from 0x60: name[32], offset u64, size u64; big endian).
pub fn entries(trp: &[u8]) -> Result<Vec<Entry>, String> {
    if trp.len() < 0x60 || trp[..4] != [0xDC, 0xA2, 0x4D, 0x00] {
        return Err("not a trophy file (.trp)".into());
    }
    let n = be32(trp, 0x10).ok_or("short header")? as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let e = 0x60 + i * 0x40;
        let name = trp.get(e..e + 32).ok_or("entry table past the end")?;
        let name = String::from_utf8_lossy(name.split(|&c| c == 0).next().unwrap_or(&[])).into_owned();
        let offset = be64(trp, e + 32).ok_or("entry table past the end")? as usize;
        let size = be64(trp, e + 40).ok_or("entry table past the end")? as usize;
        if offset.checked_add(size).is_none_or(|end| end > trp.len()) {
            return Err(format!("entry {name} past the file's end"));
        }
        out.push(Entry { name, offset, size });
    }
    Ok(out)
}

/// The trophy-set key for an NP communication ID.
pub fn set_key(trophy_key: &[u8; 16], np_comm_id: &str) -> [u8; 16] {
    let mut block = [0u8; 16];
    let id = np_comm_id.as_bytes();
    block[..id.len().min(16)].copy_from_slice(&id[..id.len().min(16)]);
    let c = Aes128::new(GenericArray::from_slice(trophy_key));
    let mut b = GenericArray::clone_from_slice(&block);
    c.encrypt_block(&mut b);
    b.into()
}

/// AES-128-CBC decryption of an ESFM file (its IV first).
pub fn decrypt(key: &[u8; 16], esfm: &[u8]) -> Result<Vec<u8>, String> {
    if esfm.len() < 32 || esfm.len() % 16 != 0 {
        return Err(format!("an encrypted file of {} bytes (not 16 + blocks)", esfm.len()));
    }
    let c = Aes128::new(GenericArray::from_slice(key));
    let mut prev: [u8; 16] = esfm[..16].try_into().unwrap();
    let mut out = Vec::with_capacity(esfm.len() - 16);
    for chunk in esfm[16..].chunks_exact(16) {
        let mut b = GenericArray::clone_from_slice(chunk);
        c.decrypt_block(&mut b);
        out.extend(b.iter().zip(prev.iter()).map(|(x, p)| x ^ p));
        prev = chunk.try_into().unwrap();
    }
    // (Padding: PKCS#7 when it reads as such, else trailing NULs.)
    if let Some(&p) = out.last() {
        let p = p as usize;
        if (1..=16).contains(&p) && out.len() >= p && out[out.len() - p..].iter().all(|&x| x as usize == p) {
            out.truncate(out.len() - p);
        }
    }
    while out.last() == Some(&0) {
        out.pop();
    }
    Ok(out)
}

/// Whether a decrypted first block begins a trophy file: the signature
/// comment the console's files start with, or an XML declaration.
fn trophy_start(p: &[u8]) -> bool {
    let p = p.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(p);
    p.starts_with(b"<!--Sce-Np-Tr") || p.starts_with(b"<?xml")
}

/// Whether `id`'s key decrypts `esfm`'s first block into a trophy file.
pub fn id_decrypts(trophy_key: &[u8; 16], id: &str, esfm: &[u8]) -> bool {
    esfm.len() >= 32 && decrypt(&set_key(trophy_key, id), &esfm[..32]).is_ok_and(|p| trophy_start(&p))
}

/// The NP communication ID whose key decrypts `esfm`'s first block into the
/// start of a trophy file.
pub fn find_np_comm_id(trophy_key: &[u8; 16], esfm: &[u8]) -> Option<String> {
    (0..100_000u32).map(|n| format!("NPWR{n:05}_00")).find(|id| id_decrypts(trophy_key, id, esfm))
}

/// The NP communication IDs a decrypted npbind.dat binds (magic D2 94 A0 18;
/// the record size at 0x10 and count at 0x18, big-endian u64s; records from
/// 0x80, each a run of tag u16, length u16, value: tag 0x0010 the ID).
pub fn np_comm_ids(npbind: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    if npbind.len() < 0x80 || npbind[..4] != [0xD2, 0x94, 0xA0, 0x18] {
        return out;
    }
    let (Some(size), Some(count)) = (be64(npbind, 0x10), be64(npbind, 0x18)) else { return out };
    for i in 0..count.min(16) as usize {
        let start = 0x80 + i * size as usize;
        let Some(rec) = npbind.get(start..start + size as usize) else { break };
        let mut o = 0;
        while o + 4 <= rec.len() {
            let tag = u16::from_be_bytes([rec[o], rec[o + 1]]);
            let len = u16::from_be_bytes([rec[o + 2], rec[o + 3]]) as usize;
            let Some(v) = rec.get(o + 4..o + 4 + len) else { break };
            if tag == 0 {
                break;
            }
            if tag == 0x0010 {
                let id = String::from_utf8_lossy(v.split(|&c| c == 0).next().unwrap_or(&[])).into_owned();
                if id.starts_with("NP") {
                    out.push(id);
                }
            }
            o += 4 + len;
        }
    }
    out
}

/// The file the player's trophy key is kept in.
pub fn key_path(user: &Path) -> PathBuf {
    user.join("trophy-key.txt")
}
/// The key kept there, when there is one.
pub fn read_key(user: &Path) -> Option<[u8; 16]> {
    key_in(&std::fs::read_to_string(key_path(user)).ok()?)
}
/// Keeps the key there (32 hex digits).
pub fn write_key(user: &Path, key: &[u8; 16]) -> std::io::Result<()> {
    std::fs::create_dir_all(user)?;
    std::fs::write(key_path(user), key.iter().map(|b| format!("{b:02X}")).collect::<String>() + "\r\n")
}

/// 16 bytes from text holding 32 hex digits - in one word, or in groups
/// split by spaces, dashes or colons - or from a C# byte array
/// (`0x21, 0xF4, ...`).
pub fn key_in(t: &str) -> Option<[u8; 16]> {
    if t.contains("0x") || t.contains("0X") {
        let bytes: Vec<u8> = t.split(|c: char| !c.is_ascii_alphanumeric()).filter_map(|w| w.strip_prefix("0x").or_else(|| w.strip_prefix("0X"))).filter_map(|h| u8::from_str_radix(h, 16).ok()).collect();
        return bytes.try_into().ok();
    }
    let hex = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_hexdigit());
    let words: Vec<&str> = t.split(|c: char| c.is_whitespace() || matches!(c, '-' | ':' | ',' | ';' | '"' | '\'')).filter(|w| !w.is_empty()).collect();
    // (One word of 32 digits; else a run of hex words that makes 32.)
    let found = words.iter().find(|w| w.len() == 32 && hex(w)).map(|w| w.to_string()).or_else(|| {
        let mut runs: Vec<String> = vec![String::new()];
        for w in &words {
            if hex(w) {
                runs.last_mut().unwrap().push_str(w);
            } else {
                runs.push(String::new());
            }
        }
        runs.into_iter().find(|r| r.len() == 32)
    })?;
    let bytes: Vec<u8> = found.as_bytes().chunks_exact(2).filter_map(|p| u8::from_str_radix(std::str::from_utf8(p).ok()?, 16).ok()).collect();
    bytes.try_into().ok()
}

/// Whether a key opens the names of the game's trophies: of the first of
/// the folders that has any (the update's before the game's).
pub fn opens(dirs: &[&Path], key: &[u8; 16]) -> Result<(), &'static str> {
    for d in dirs {
        let Ok(trp) = std::fs::read(d.join("sce_sys").join("trophy").join("trophy00.trp")) else { continue };
        let npbind = dirs.iter().find_map(|d| std::fs::read(d.join("sce_sys").join("npbind.dat")).ok());
        return decrypt_set(&trp, npbind.as_deref(), key).map(|_| ()).map_err(|_| "The trophy key doesn't open this game's trophies.");
    }
    Err("The game's files hold no trophies.")
}

/// A trophy key from a file or the argument itself: 32 hex digits.
pub fn parse_key(s: &str) -> Result<[u8; 16], String> {
    let text = if Path::new(s).is_file() { std::fs::read_to_string(s).map_err(|e| format!("{s}: {e}"))? } else { s.to_string() };
    let hex: String = text.lines().map(|l| l.split('#').next().unwrap_or("")).collect::<String>().chars().filter(|c| c.is_ascii_hexdigit()).collect();
    if hex.len() != 32 {
        return Err(format!("the trophy key must be 32 hex digits (16 bytes), found {}", hex.len()));
    }
    let mut k = [0u8; 16];
    for (i, b) in k.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap();
    }
    Ok(k)
}

/// A decrypted trophy set: its NP communication ID (found in npbind.dat or
/// by search) and its files (`TROPCONF.SFM`, `TROP.SFM`, `TROP_nn.SFM`).
pub struct Decrypted {
    pub np_comm_id: String,
    /// Whether the ID had to be searched for (no npbind.dat that fits).
    pub searched: bool,
    pub files: Vec<(String, Vec<u8>)>,
}

/// The set in `trp` (a trophy00.trp) decrypted with the PS4 trophy key,
/// the NP communication ID taken from `npbind` (a decrypted npbind.dat)
/// when it decrypts the set, else searched for.
pub fn decrypt_set(trp: &[u8], npbind: Option<&[u8]>, key: &[u8; 16]) -> Result<Decrypted, String> {
    let es = entries(trp)?;
    let conf = es.iter().find(|e| e.name.eq_ignore_ascii_case("TROPCONF.ESFM")).ok_or("no TROPCONF.ESFM in the trophy file")?;
    let conf_data = &trp[conf.offset..conf.offset + conf.size];
    let bound = npbind.map(np_comm_ids).unwrap_or_default();
    let (np_comm_id, searched) = match bound.iter().find(|id| id_decrypts(key, id, conf_data)) {
        Some(id) => (id.clone(), false),
        None => (find_np_comm_id(key, conf_data).ok_or("no NPWRnnnnn_00 decrypts TROPCONF.ESFM with this key: a different trophy key?")?, true),
    };
    let set = set_key(key, &np_comm_id);
    let mut files = Vec::new();
    for e in es.iter().filter(|e| e.name.to_ascii_uppercase().ends_with(".ESFM")) {
        let plain = decrypt(&set, &trp[e.offset..e.offset + e.size])?;
        files.push((format!("{}.SFM", &e.name[..e.name.len() - 5]), plain));
    }
    Ok(Decrypted { np_comm_id, searched, files })
}

/// Writes a decrypted set into `out` (its files and `np-comm-id.txt`).
pub fn write_set(d: &Decrypted, out: &Path) -> Result<(), String> {
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    for (name, data) in &d.files {
        std::fs::write(out.join(name), data).map_err(|err| format!("{name}: {err}"))?;
    }
    std::fs::write(out.join("np-comm-id.txt"), format!("{}\n", d.np_comm_id)).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encrypt(key: &[u8; 16], iv: [u8; 16], plain: &[u8]) -> Vec<u8> {
        let c = Aes128::new(GenericArray::from_slice(key));
        let mut data = plain.to_vec();
        let pad = 16 - data.len() % 16;
        data.extend(std::iter::repeat_n(pad as u8, pad));
        let mut out = iv.to_vec();
        let mut prev = iv;
        for chunk in data.chunks_exact(16) {
            let mut b = [0u8; 16];
            for i in 0..16 {
                b[i] = chunk[i] ^ prev[i];
            }
            let mut g = GenericArray::clone_from_slice(&b);
            c.encrypt_block(&mut g);
            prev = g.into();
            out.extend_from_slice(&prev);
        }
        out
    }

    #[test]
    fn finds_the_id_and_decrypts() {
        let trophy_key = [0x5Au8; 16];
        let id = "NPWR04321_00";
        let xml = b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<trophyconf version=\"1.1\"><title-name>Test</title-name></trophyconf>\n";
        let esfm = encrypt(&set_key(&trophy_key, id), [7u8; 16], xml);
        assert_eq!(find_np_comm_id(&trophy_key, &esfm).as_deref(), Some(id));
        assert_eq!(decrypt(&set_key(&trophy_key, id), &esfm).unwrap(), xml.to_vec());
        // (Another key finds nothing.)
        assert_eq!(find_np_comm_id(&[1u8; 16], &esfm), None);
        // The console's files open with a signature comment.
        let signed = b"<!--Sce-Np-Trophy-Signature: 0123-->\n<?xml version=\"1.0\"?>\n<trophyconf/>\n";
        let esfm = encrypt(&set_key(&trophy_key, id), [9u8; 16], signed);
        assert!(id_decrypts(&trophy_key, id, &esfm));
        assert!(!id_decrypts(&trophy_key, "NPWR04322_00", &esfm));
    }

    #[test]
    fn decrypts_a_set() {
        // A trophy file of two encrypted entries, decrypted whole.
        let key = [0x33u8; 16];
        let id = "NPWR00077_00";
        let conf = encrypt(&set_key(&key, id), [1u8; 16], b"<!--Sce-Np-Trophy-Signature: 00-->\n<trophyconf/>\n");
        let names = encrypt(&set_key(&key, id), [2u8; 16], b"<!--Sce-Np-Trophy-Signature: 01-->\n<trophyconf><trophy id=\"000\"><name>A</name></trophy></trophyconf>\n");
        let mut trp = vec![0u8; 0x60 + 2 * 0x40];
        trp[..4].copy_from_slice(&[0xDC, 0xA2, 0x4D, 0x00]);
        trp[0x10..0x14].copy_from_slice(&2u32.to_be_bytes());
        for (i, (name, data)) in [("TROPCONF.ESFM", &conf), ("TROP.ESFM", &names)].iter().enumerate() {
            let e = 0x60 + i * 0x40;
            trp[e..e + name.len()].copy_from_slice(name.as_bytes());
            let off = trp.len() as u64;
            trp[e + 32..e + 40].copy_from_slice(&off.to_be_bytes());
            trp[e + 40..e + 48].copy_from_slice(&(data.len() as u64).to_be_bytes());
            trp.extend_from_slice(data);
        }
        let d = decrypt_set(&trp, None, &key).unwrap();
        assert_eq!((d.np_comm_id.as_str(), d.searched), (id, true));
        assert_eq!(d.files.len(), 2);
        assert_eq!(d.files[1].0, "TROP.SFM");
        assert!(String::from_utf8_lossy(&d.files[1].1).contains("<name>A</name>"));
        assert!(decrypt_set(&trp, None, &[0x34u8; 16]).is_err());
    }

    #[test]
    fn keys_as_they_are_written_down() {
        let key = [7u8; 16];
        for t in ["07070707070707070707070707070707\n", " 0707 0707-0707 0707 0707 0707 0707 0707 ", "Trophy key: 07070707 07070707 07070707 07070707\r\n", "my key is \"07070707070707070707070707070707\", see",
            "new byte[16] { 0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x07 };"]
        {
            assert_eq!(key_in(t), Some(key), "{t}");
        }
        assert_eq!((key_in("0707"), key_in("070707070707070707070707070707070707"), key_in("")), (None, None, None));
        // Kept and read again.
        let d = std::env::temp_dir().join(format!("sotc-trophy-key-{}", std::process::id()));
        write_key(&d, &key).unwrap();
        assert_eq!((read_key(&d), read_key(&d.join("none"))), (Some(key), None));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn reads_npbind() {
        let mut b = vec![0u8; 0x80 + 0x180 + 20];
        b[..4].copy_from_slice(&[0xD2, 0x94, 0xA0, 0x18]);
        b[0x10..0x18].copy_from_slice(&0x180u64.to_be_bytes());
        b[0x18..0x20].copy_from_slice(&1u64.to_be_bytes());
        let mut o = 0x80;
        for (tag, v) in [(0x0010u16, &b"NPWR01234_00"[..]), (0x0011, &b"0\0\0\0\0\0\0\0\0\0\0\0"[..])] {
            b[o..o + 2].copy_from_slice(&tag.to_be_bytes());
            b[o + 2..o + 4].copy_from_slice(&(v.len() as u16).to_be_bytes());
            b[o + 4..o + 4 + v.len()].copy_from_slice(v);
            o += 4 + v.len();
        }
        assert_eq!(np_comm_ids(&b), vec!["NPWR01234_00".to_string()]);
        assert!(np_comm_ids(&b[..0x40]).is_empty());
    }

    #[test]
    fn reads_the_entry_table() {
        let mut trp = vec![0u8; 0x60 + 2 * 0x40];
        trp[..4].copy_from_slice(&[0xDC, 0xA2, 0x4D, 0x00]);
        trp[0x10..0x14].copy_from_slice(&2u32.to_be_bytes());
        for (i, (name, len)) in [("TROPCONF.ESFM", 48u64), ("TROP000.PNG", 5)].iter().enumerate() {
            let e = 0x60 + i * 0x40;
            trp[e..e + name.len()].copy_from_slice(name.as_bytes());
            let off = trp.len() as u64;
            trp[e + 32..e + 40].copy_from_slice(&off.to_be_bytes());
            trp[e + 40..e + 48].copy_from_slice(&len.to_be_bytes());
            trp.extend(std::iter::repeat_n(0u8, *len as usize));
        }
        let es = entries(&trp).unwrap();
        assert_eq!(es.len(), 2);
        assert_eq!(es[1].name, "TROP000.PNG");
        assert_eq!(es[1].size, 5);
        assert_eq!(parse_key("00112233445566778899aabbccddeeff").unwrap()[15], 0xFF);
    }
}
