//! How much of the graphics card's own memory every program together holds, by the system's own numbers (its task manager's). What the system grants one program doesn't say that: on 2027-01-02 it granted this one
//! 23.4 of 24 GB while others held 8, and a player's textures filled a card of 16 GB to the brim with a browser beside (issue 16).
//! (After another port, `sys/src/card.rs`, which asks for the engines' work in the same way.)

use windows_sys::Wdk::Graphics::Direct3D::*;
use windows_sys::Win32::Foundation::LUID;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};

type Ask = unsafe extern "system" fn(*mut D3DKMT_QUERYSTATISTICS) -> i32;
/// The system's function for it, looked up by its name: what stands in for Windows elsewhere (Proton) may have none, and then nothing is known.
fn asks() -> Option<Ask> {
    static ASKS: std::sync::LazyLock<Option<Ask>> = std::sync::LazyLock::new(|| {
        // SAFETY: a library every program with a window has; the function is as its maker's headers say.
        unsafe { GetProcAddress(GetModuleHandleA(c"gdi32.dll".as_ptr().cast()), c"D3DKMTQueryStatistics".as_ptr().cast()).map(|f| std::mem::transmute::<unsafe extern "system" fn() -> isize, Ask>(f)) }
    });
    *ASKS
}

/// Bytes all programs have asked for of a card's own memory, and how many of them lie there; None: the system doesn't say. `number`: Vulkan's `deviceLUID`. (Takes some microseconds.)
pub fn held(number: [u8; 8]) -> Option<[u64; 2]> {
    let asks = asks()?;
    let word = |i: usize| u32::from_le_bytes(number[i..i + 4].try_into().unwrap());
    let ask = |ty: D3DKMT_QUERYSTATISTICS_TYPE, segment: u32| {
        // SAFETY: plain numbers, all zero is one of them.
        let mut q: D3DKMT_QUERYSTATISTICS = unsafe { std::mem::zeroed() };
        (q.Type, q.AdapterLuid) = (ty, LUID { LowPart: word(0), HighPart: word(4) as i32 });
        q.Anonymous.QuerySegment = D3DKMT_QUERYSTATISTICS_QUERY_SEGMENT { SegmentId: segment };
        // SAFETY: the system writes the answer into the structure itself.
        (unsafe { asks(&raw mut q) } >= 0).then_some(q.QueryResult)
    };
    // SAFETY: the answer to this question.
    let segments = unsafe { ask(D3DKMT_QUERYSTATISTICS_ADAPTER, 0)?.AdapterInformation.NbSegments };
    let mut all = [0; 2];
    for s in 0..segments.min(64) {
        // SAFETY: as above.
        let x = unsafe { ask(D3DKMT_QUERYSTATISTICS_SEGMENT, s)?.SegmentInformation };
        // (The others are the PC's memory as the card sees it.)
        if x.Aperture == 0 {
            all[0] += x.BytesCommitted;
            all[1] += x.BytesResident;
        }
    }
    (all[0] > 0).then_some(all)
}

/// What other programs hold, when all together have asked for `all` and `ours` of it is this one's, of `whole` bytes. A count that can't be true (a system's leak had 38 GB on a card of 12, a player of another port)
/// counts as half the card.
pub fn others(all: u64, ours: u64, whole: u64) -> u64 {
    all.saturating_sub(ours).min(whole / 2)
}

#[cfg(test)]
mod tests {
    #[test]
    fn others_have_what_isnt_ours() {
        let gb = |n: f64| (n * 1073741824.0) as u64;
        assert_eq!(super::others(gb(16.5), gb(10.5), gb(16.0)), gb(6.0));
        assert_eq!(super::others(gb(38.0), gb(6.0), gb(12.0)), gb(6.0));
        assert_eq!(super::others(gb(5.0), gb(6.0), gb(8.0)), 0);
    }
}
