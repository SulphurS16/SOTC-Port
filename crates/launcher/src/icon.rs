//! The programs' picture: the owner's own, SOTC in white on a dark ground, as `tools/build/icon.py` makes it in every size (`res/`).

/// 64 points wide and high, four bytes each: blue, green, red, alpha.
static POINTS: &[u8] = include_bytes!("../../../res/icon-64.raw");

/// 0xAARRGGBB a point, `n` wide and high (64 for a window; another size takes the nearest points of that).
pub fn icon(n: usize) -> Vec<u32> {
    let at = |v: usize| v * 64 / n;
    (0..n * n).map(|i| { let k = (at(i / n) * 64 + at(i % n)) * 4; u32::from_le_bytes([POINTS[k], POINTS[k + 1], POINTS[k + 2], POINTS[k + 3]]) }).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn it_is_whole() {
        let p = super::icon(64);
        assert_eq!(p.len(), 64 * 64);
        // (Its middle is dark or white, never see-through; its corner is cut.)
        assert!(p[32 * 64 + 32] >> 24 == 255 && p[0] >> 24 < 255);
    }
}
