//! The programs' picture: the owner's own, SOTC in white on a dark ground, as `tools/build/icon.py` makes it in every size (`res/`).

/// So many points wide and high, four bytes each: blue, green, red, alpha.
const SIZE: usize = 128;
static POINTS: &[u8] = include_bytes!("../../../res/icon-128.raw");

/// 0xAARRGGBB a point, `n` wide and high (`SIZE` for a window, but on Windows, where it has the program's own; another size takes the nearest points of that).
pub fn icon(n: usize) -> Vec<u32> {
    let at = |v: usize| v * SIZE / n;
    (0..n * n).map(|i| { let k = (at(i / n) * SIZE + at(i % n)) * 4; u32::from_le_bytes([POINTS[k], POINTS[k + 1], POINTS[k + 2], POINTS[k + 3]]) }).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn it_is_whole() {
        let p = super::icon(super::SIZE);
        assert_eq!(p.len(), super::SIZE * super::SIZE);
        assert_eq!(super::POINTS.len(), p.len() * 4);
        // (Its middle is dark or white, never see-through; its corner is cut.)
        assert!(p[super::SIZE / 2 * super::SIZE + super::SIZE / 2] >> 24 == 255 && p[0] >> 24 < 255);
    }
}
