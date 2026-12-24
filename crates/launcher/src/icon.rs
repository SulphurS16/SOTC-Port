//! The program's picture, drawn anew: nothing of the game's is in it.

/// A number between 0 and 1 for a place, always the same.
fn hash(x: i32, y: i32) -> f32 {
    let mut n = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
    n = (n ^ (n >> 15)).wrapping_mul(0x2C1B_3C6D);
    n = (n ^ (n >> 12)).wrapping_mul(0x297A_2D39);
    ((n ^ (n >> 15)) & 0xFFFF) as f32 / 65535.0
}
fn noise(x: f32, y: f32) -> f32 {
    let (i, j) = (x.floor(), y.floor());
    let soft = |t: f32| t * t * (3.0 - 2.0 * t);
    let (u, v) = (soft(x - i), soft(y - j));
    let (i, j) = (i as i32, j as i32);
    let a = hash(i, j) + (hash(i + 1, j) - hash(i, j)) * u;
    let b = hash(i, j + 1) + (hash(i + 1, j + 1) - hash(i, j + 1)) * u;
    a + (b - a) * v
}
fn clouds(x: f32, y: f32) -> f32 {
    (0..4).map(|k| { let s = (1 << k) as f32; noise(x * s + 17.0 * k as f32, y * s) / s }).sum::<f32>() / 1.875
}

/// The program's picture: the sword's light falling into the mist. (0xAARRGGBB a point, `n` wide and high.)
pub fn icon(n: usize) -> Vec<u32> {
    let f = n as f32;
    let mut out = Vec::with_capacity(n * n);
    for y in 0..n {
        for x in 0..n {
            let (u, v) = ((x as f32 + 0.5) / f, (y as f32 + 0.5) / f);
            // A round stone; soft at its edge.
            let r = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
            let a = ((0.485 - r) * f + 0.5).clamp(0.0, 1.0);
            let stone = 0.17 + 0.10 * clouds(u * 3.0, v * 3.0) - 0.12 * (r / 0.5).powi(3);
            // The light: from below on the left to above on the right, narrow where it begins.
            let (along, across) = ((u - 0.17) * 0.62 + (0.86 - v) * 0.785, ((u - 0.17) * 0.785 - (0.86 - v) * 0.62).abs());
            let half = 0.012 + 0.17 * along.max(0.0);
            let beam = if along > 0.0 { ((half - across) / (half * 0.55)).clamp(0.0, 1.0) * (1.0 - along * 0.55) } else { 0.0 };
            let rgb = [stone + beam * 0.72, stone * 1.03 + beam * 0.74, stone * 0.93 + beam * 0.62].map(|c| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u32);
            out.push(((a * 255.0 + 0.5) as u32) << 24 | rgb[0] << 16 | rgb[1] << 8 | rgb[2]);
        }
    }
    out
}
