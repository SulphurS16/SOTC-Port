//! The title's resource footer: an archive entry of a compiled resource (a UI scene,
//! a font, a texture) ends in 12 bytes -- its type's FourCC reversed (`PRPG` for the
//! "GPRP" property scenes), a u32 and a descriptor: the storage in the top 3 bits
//! (0 stored, 1 zlib, 2-5 Oodle; the title's block reader 0x1aa2a0 switches on it)
//! and the size of the contents below. Plain files (string tables) have none.

pub const FOOTER: usize = 12;
pub const STORED: u32 = 0;
pub const ZLIB: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Footer {
    pub fourcc: [u8; 4],
    pub version: u32,
    pub desc: u32,
}

impl Footer {
    pub fn storage(&self) -> u32 {
        self.desc >> 29
    }

    pub fn size(&self) -> usize {
        (self.desc & 0x1FFF_FFFF) as usize
    }

    pub fn is_oodle(&self) -> bool {
        (2..=5).contains(&self.storage())
    }

    pub fn bytes(&self) -> [u8; FOOTER] {
        let mut b = [0u8; FOOTER];
        b[..4].copy_from_slice(&self.fourcc);
        b[4..8].copy_from_slice(&self.version.to_le_bytes());
        b[8..].copy_from_slice(&self.desc.to_le_bytes());
        b
    }
}

/// The entry's payload and footer, if it ends in one (a FourCC of capitals, digits or
/// spaces, a small version; a stored payload's length matching its descriptor).
pub fn split(entry: &[u8]) -> Option<(&[u8], Footer)> {
    let n = entry.len().checked_sub(FOOTER)?;
    let f = &entry[n..];
    let fourcc = [f[0], f[1], f[2], f[3]];
    if !fourcc.iter().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == b' ') {
        return None;
    }
    let footer = Footer { fourcc, version: u32::from_le_bytes([f[4], f[5], f[6], f[7]]), desc: u32::from_le_bytes([f[8], f[9], f[10], f[11]]) };
    if footer.version > 0xFFFF || footer.storage() > 5 || (footer.storage() == STORED && footer.size() != n) {
        return None;
    }
    Some((&entry[..n], footer))
}

/// The resource's contents: stored and zlib payloads here, Oodle ones through
/// `oodle(payload, size, storage)` (the title's own decoder).
pub fn contents(entry: &[u8], oodle: &dyn Fn(&[u8], usize, u32) -> Option<Vec<u8>>) -> Result<(Vec<u8>, Footer), String> {
    let (payload, footer) = split(entry).ok_or("no resource footer")?;
    let out = match footer.storage() {
        STORED => payload.to_vec(),
        ZLIB => miniz_oxide::inflate::decompress_to_vec_zlib(payload).map_err(|e| format!("zlib: {e:?}"))?,
        k => oodle(payload, footer.size(), k).ok_or("Oodle decoding failed")?,
    };
    if out.len() != footer.size() {
        return Err(format!("{} bytes decoded, {} expected", out.len(), footer.size()));
    }
    Ok((out, footer))
}

/// A resource entry holding `contents` stored, with the original footer's type.
pub fn stored(contents: &[u8], like: &Footer) -> Vec<u8> {
    assert!(contents.len() < 1 << 29);
    let f = Footer { desc: contents.len() as u32, ..*like };
    let mut out = Vec::with_capacity(contents.len() + FOOTER);
    out.extend_from_slice(contents);
    out.extend_from_slice(&f.bytes());
    out
}

/// How the payload of `ours` begins.
pub const OURS: &[u8; 8] = b"SOTCOURS";

/// The same for a font or a texture. The title unpacks those into memory laid out for what is in them; what isn't packed it takes where it happens to lie, a picture's points off their
/// boundary with it (2026-12-24: black boxes for letters), and its way with zlib tells the unpacker a length whose upper half is anything. So this says it is packed as the title's own
/// file was, and whoever unpacks for it knows by the first bytes that it only has to be copied (`own_payload`; `native::loading`).
pub fn ours(contents: &[u8], like: &Footer) -> Vec<u8> {
    assert!(contents.len() < 1 << 29 && like.is_oodle());
    let mut out = Vec::with_capacity(contents.len() + OURS.len() + FOOTER);
    out.extend_from_slice(OURS);
    out.extend_from_slice(contents);
    out.extend_from_slice(&Footer { desc: like.storage() << 29 | contents.len() as u32, ..*like }.bytes());
    out
}
/// What is in such a payload.
pub fn own_payload(payload: &[u8]) -> Option<&[u8]> {
    payload.strip_prefix(OURS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footers() {
        // options.cgpr's: "PRPG", 0x30, Oodle (3) of 633,759 bytes.
        let f = Footer { fourcc: *b"PRPG", version: 0x30, desc: 0x6009AB9F };
        assert_eq!(f.bytes(), [0x50, 0x52, 0x50, 0x47, 0x30, 0, 0, 0, 0x9f, 0xab, 0x09, 0x60]);
        assert_eq!((f.storage(), f.size(), f.is_oodle()), (3, 633_759, true));
        let e = stored(b"hello", &f);
        let (p, g) = split(&e).unwrap();
        assert_eq!((p, g.storage(), g.size(), g.fourcc, g.version), (&b"hello"[..], STORED, 5, *b"PRPG", 0x30));
        let never = |_: &[u8], _: usize, _: u32| -> Option<Vec<u8>> { None };
        assert_eq!(contents(&e, &never).unwrap().0, b"hello");
        let e = ours(b"hello", &f);
        let (p, g) = split(&e).unwrap();
        assert_eq!((own_payload(p), g.storage(), g.size(), own_payload(b"hello")), (Some(&b"hello"[..]), 3, 5, None));
        assert!(split(b"plain text, no footer at all").is_none());
    }
}
