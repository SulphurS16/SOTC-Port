//! The title's own Oodle decoder (Oodle 2, linked into the eboot): the PC menu's
//! scenes are made from the title's, decoded with it -- the port carries no decoder.
//! Called as the title calls it in its resource block reader (0x1aa426: decoder
//! memory of `OodleLZDecoder_MemorySizeNeeded(-1, -1)` bytes, thread phase 3, fuzz
//! safety for storage types 2-4), with memory of the port's own.

/// `OodleLZ_Decompress` and its first bytes (the prologue up to its frame).
const DECOMPRESS: (u64, &[u8]) =
    (0x89d3b0, &[0x55, 0x48, 0x89, 0xE5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x53, 0x48, 0x81, 0xEC, 0x88, 0, 0, 0]);
/// `OodleLZDecoder_MemorySizeNeeded` (all of it: a call and +0x10).
const MEMORY_NEEDED: (u64, &[u8]) = (0x89b980, &[0x55, 0x48, 0x89, 0xE5, 0x31, 0xD2, 0xE8, 0x05, 0, 0, 0, 0x83, 0xC0, 0x10, 0x5D, 0xC3]);

fn func(f: (u64, &[u8])) -> Option<u64> {
    let m = crate::loader::main_module()?;
    if m.name != "Shadow_Shipping" {
        return None;
    }
    let at = m.base + f.0;
    let code = unsafe { std::slice::from_raw_parts(at as *const u8, f.1.len()) };
    (code == f.1).then_some(at)
}

/// Whether the title's decoder is where this build of the title has it.
pub fn available() -> bool {
    func(DECOMPRESS).is_some() && func(MEMORY_NEEDED).is_some()
}

/// Decodes a resource's Oodle payload of storage type `storage` into `size` bytes.
pub fn decompress(payload: &[u8], size: usize, storage: u32) -> Option<Vec<u8>> {
    let (dec, need) = (func(DECOMPRESS)?, func(MEMORY_NEEDED)?);
    type Decompress = unsafe extern "sysv64" fn(
        *const u8, // compressed
        i64,       // compressed size
        *mut u8,   // raw buffer
        i64,       // raw size
        i32,       // fuzz safe
        i32,       // check CRC
        i32,       // verbosity
        *mut u8,   // decode buffer base
        i64,       // decode buffer size
        usize,     // callback
        usize,     // callback data
        *mut u8,   // decoder memory
        i64,       // decoder memory size
        i32,       // thread phase
    ) -> i64;
    unsafe {
        let n = crate::hle::call_guest(need, &[0xFFFF_FFFF, u64::MAX]) as u32 as i32;
        if !(1..=64 << 20).contains(&n) {
            crate::warn!("title Oodle: decoder memory of {n} bytes asked");
            return None;
        }
        let mut memory = vec![0u8; n as usize];
        // (Room past the end as the title's buffers have: OodleLZ_GetDecodeBufferSize.)
        let mut out = vec![0u8; size + 0x1000];
        let f: Decompress = std::mem::transmute(dec as usize);
        let fuzz_safe = (2..=4).contains(&storage) as i32;
        let got = f(
            payload.as_ptr(),
            payload.len() as i64,
            out.as_mut_ptr(),
            size as i64,
            fuzz_safe,
            0,
            0,
            std::ptr::null_mut(),
            0,
            0,
            0,
            memory.as_mut_ptr(),
            n as i64,
            3,
        );
        if got != size as i64 {
            crate::warn!("title Oodle: {got} bytes decoded of {size}");
            return None;
        }
        out.truncate(size);
        Some(out)
    }
}
