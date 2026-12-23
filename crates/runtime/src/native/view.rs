//! The view's block of this engine (0xB00 bytes, `SetViewParams`): what its programs know of the camera, and how it is made for another
//! (docs/native/ENGINE.md, "The camera in a frame's constants"). Matrices have their rows one after another, and points are columns.
//!
//! (After another port, `crates/between`: the same studio's later engine, another layout. docs/PROVENANCE.md.)

/// The block, in words.
pub const WORDS: usize = 0x2C0;

/// Three rows of four: a turn and a way.
pub type Rows = [[f32; 4]; 3];
type Whole = [[f64; 4]; 4];

const PROJECTION: usize = 0;
const PROJECTION_BACK: usize = 0x40;
const TO_PICTURE: usize = 0x80;
const TO_WORLD: usize = 0xC0;
const TO_PICTURE_BEFORE: usize = 0x100;
const VIEW_TO_PICTURE_BEFORE: usize = 0x160;
const TO_VIEW: usize = 0x1A0;
const VIEW_BACK: usize = 0x1D0;
const SIZE: usize = 0x200;
const NEAR: usize = 0x210;
/// Where the camera stands, twice.
const PLACE: [usize; 2] = [0x230, 0x500];
/// The sun's five shadow maps: from the world, and from the view.
const SUNS: usize = 0x570;
const SUNS_FROM_VIEW: usize = 0x6B0;
/// The description of the buffer of the frame's lights, and where in the list each kind begins and ends: the sun, one never met, boxes
/// of light from one direction, points, spots, boxes.
pub const LIGHTS: usize = 0xAE0;
pub const LIGHTS_FROM: usize = 0x3E0;
/// Bytes of a light.
pub const LIGHT: u64 = 288;

fn rows(b: &[f32], at: usize) -> Rows {
    std::array::from_fn(|r| std::array::from_fn(|c| b[at / 4 + 4 * r + c]))
}
fn four(b: &[f32], at: usize) -> Whole {
    std::array::from_fn(|r| std::array::from_fn(|c| b[at / 4 + 4 * r + c] as f64))
}
fn whole(m: &Rows) -> Whole {
    std::array::from_fn(|r| std::array::from_fn(|c| if r < 3 { m[r][c] as f64 } else { (c == 3) as u32 as f64 }))
}
fn times(a: &Whole, b: &Whole) -> Whole {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum()))
}
/// Back from a turn and a way.
fn turned_back(m: &Whole) -> Whole {
    let way: [f64; 3] = std::array::from_fn(|r| -(0..3).map(|k| m[k][r] * m[k][3]).sum::<f64>());
    std::array::from_fn(|r| std::array::from_fn(|c| if r == 3 { (c == 3) as u32 as f64 } else if c == 3 { way[r] } else { m[c][r] }))
}

/// The camera a block belongs to: from its view to the world (to the right, up, ahead as columns, and where it stands). None: it isn't a
/// camera's (one of the sun's shadow maps, or something else).
pub fn camera(b: &[f32], size: (u32, u32)) -> Option<Rows> {
    let b = b.get(..WORDS)?;
    let near_one = |x: f32| (x - 1.0).abs() < 2e-3;
    let back = rows(b, VIEW_BACK);
    let unit = (0..3).all(|c| near_one((0..3).map(|r| back[r][c] * back[r][c]).sum()));
    let ahead = b[PROJECTION / 4 + 12..PROJECTION / 4 + 16] == [0.0, 0.0, 1.0, 0.0];
    let stands = (0..3).all(|k| (b[PLACE[0] / 4 + k] - back[k][3]).abs() <= 1e-2 + 1e-4 * back[k][3].abs());
    (ahead && unit && stands && b[SIZE / 4] == size.0 as f32 && b[SIZE / 4 + 1] == size.1 as f32 && b[NEAR / 4] > 0.0).then_some(back)
}

/// The block `b` for a camera that looks from `back`, and in the picture before from `before`. The projection, the anti-aliasing's shift,
/// the picture's size, the times and the light stay.
pub fn turn(b: &mut [f32], back: &Rows, before: &Rows) {
    let (p, p_back) = (four(b, PROJECTION), four(b, PROJECTION_BACK));
    let (now, was) = (whole(back), whole(before));
    let (view, view_was) = (turned_back(&now), turned_back(&was));
    // (The shadow maps stay as they were drawn, where they lie in the world.)
    let suns: [Whole; 5] = std::array::from_fn(|k| four(b, SUNS + 0x40 * k));
    let mut put = |at: usize, m: &Whole, n: usize| {
        for r in 0..n {
            for c in 0..4 {
                b[at / 4 + 4 * r + c] = m[r][c] as f32;
            }
        }
    };
    for (k, m) in suns.iter().enumerate() {
        put(SUNS_FROM_VIEW + 0x40 * k, &times(m, &now), 4);
    }
    put(TO_PICTURE, &times(&p, &view), 4);
    put(TO_WORLD, &times(&now, &p_back), 4);
    put(TO_PICTURE_BEFORE, &times(&p, &view_was), 4);
    put(VIEW_TO_PICTURE_BEFORE, &times(&p, &times(&view_was, &now)), 4);
    put(TO_VIEW, &view, 3);
    put(VIEW_BACK, &now, 3);
    for at in PLACE {
        for k in 0..3 {
            b[at / 4 + k] = back[k][3];
        }
    }
}

/// Rows from the world to the view, or to anything through it (a plane through the camera's place each), for a camera that moved.
pub fn anew(r: &mut [f32], from: &Rows, to: &Rows) {
    // From the world through the old camera: r = x * (old way there); for the new one x * (new way there) = r * old back * new there.
    let across = times(&whole(from), &turned_back(&whole(to)));
    for r in r.chunks_exact_mut(4) {
        let x: [f64; 4] = std::array::from_fn(|c| r[c] as f64);
        for c in 0..4 {
            r[c] = (0..4).map(|k| x[k] * across[k][c]).sum::<f64>() as f32;
        }
    }
}

/// Rows from the view into some space of its own, for a camera that moved: what they say of a place in the world stays.
pub fn from_view(r: &mut [f32], from: &Rows, to: &Rows) {
    // From the new view to the old: through the world.
    let across = times(&turned_back(&whole(from)), &whole(to));
    for r in r.chunks_exact_mut(4) {
        let x: [f64; 4] = std::array::from_fn(|c| r[c] as f64);
        for c in 0..4 {
            r[c] = (0..4).map(|k| x[k] * across[k][c]).sum::<f64>() as f32;
        }
    }
}

/// Three rows from some space of its own to the view, for a camera that moved.
pub fn into_view(r: &mut [f32], from: &Rows, to: &Rows) {
    let across = times(&turned_back(&whole(to)), &whole(from));
    let m: Whole = std::array::from_fn(|i| std::array::from_fn(|c| if i < 3 { r[4 * i + c] as f64 } else { (c == 3) as u32 as f64 }));
    let n = times(&across, &m);
    for i in 0..3 {
        for c in 0..4 {
            r[4 * i + c] = n[i][c] as f32;
        }
    }
}

/// A light's record for a camera that moved, by its kind (`LIGHTS_FROM`): the stretches of it that changed, in words. (Read among the
/// torches of the eighth colossus's halls, run 20261223-133349: +0x00 rows from the view into its space, for boxes, and for spots where
/// they cast shadows, else one for one; for points the same from the world. +0x40 three rows from its space to the view.)
pub fn light(b: &mut [f32], kind: usize, from: &Rows, to: &Rows) -> Vec<(usize, usize)> {
    let one_for_one = b[..16] == [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let mut l = vec![];
    if kind == 2 || kind == 5 || kind == 4 && !one_for_one {
        from_view(&mut b[..16], from, to);
        l.push((0, 16));
    }
    if matches!(kind, 3 | 4 | 5) {
        into_view(&mut b[16..28], from, to);
        l.push((16, 12));
    }
    l
}

/// `back` moved by `way` (to the right, up, ahead) in its own directions, then turned to the right and up by so many degrees (tests).
pub fn moved(back: &Rows, way: [f32; 3], right: f32, up: f32) -> Rows {
    let ((sy, cy), (sp, cp)) = (right.to_radians().sin_cos(), up.to_radians().sin_cos());
    let axis = |c: usize| [back[0][c], back[1][c], back[2][c]];
    let (r, u, a) = (axis(0), axis(1), axis(2));
    let place: [f32; 3] = std::array::from_fn(|k| back[k][3] + r[k] * way[0] + u[k] * way[1] + a[k] * way[2]);
    // (About the world's upright, from ahead towards the right side, whichever way the world's hands go; looked up about its own side.)
    let hand = if r[0] * a[2] - r[2] * a[0] >= 0.0 { 1.0 } else { -1.0 };
    let round = |v: [f32; 3]| [v[0] * cy + hand * v[2] * sy, v[1], v[2] * cy - hand * v[0] * sy];
    let (r, u, a) = (round(r), round(u), round(a));
    let u2: [f32; 3] = std::array::from_fn(|k| u[k] * cp - a[k] * sp);
    let a2: [f32; 3] = std::array::from_fn(|k| a[k] * cp + u[k] * sp);
    std::array::from_fn(|k| [r[k], u2[k], a2[k], place[k]])
}

/// Between two cameras: `f` 0 the first, 1 the second.
pub fn between(a: &Rows, b: &Rows, f: f32) -> Rows {
    let mix = |r: usize, c: usize| a[r][c] as f64 + (b[r][c] as f64 - a[r][c] as f64) * f as f64;
    let axis = |c: usize| -> [f64; 3] { std::array::from_fn(|r| mix(r, c)) };
    let dot = |x: &[f64; 3], y: &[f64; 3]| (0..3).map(|k| x[k] * y[k]).sum::<f64>();
    let one = |x: [f64; 3]| {
        let n = dot(&x, &x).sqrt().max(1e-9);
        x.map(|v| v / n)
    };
    // (The way it looks as it comes out, its side made upright to that, and its up to both.)
    let ahead = one(axis(2));
    let (side, up) = (axis(0), axis(1));
    let off = dot(&side, &ahead);
    let side = one(std::array::from_fn(|k| side[k] - off * ahead[k]));
    let (x, y) = (dot(&up, &ahead), dot(&up, &side));
    let up = one(std::array::from_fn(|k| up[k] - x * ahead[k] - y * side[k]));
    std::array::from_fn(|r| [side[r] as f32, up[r] as f32, ahead[r] as f32, mix(r, 3) as f32])
}

/// How far two cameras are apart: metres, and degrees between the ways they look.
pub fn apart(a: &Rows, b: &Rows) -> (f32, f32) {
    let way = (0..3).map(|r| (a[r][3] - b[r][3]).powi(2)).sum::<f32>().sqrt();
    let cos = (0..3).map(|r| a[r][2] * b[r][2]).sum::<f32>().clamp(-1.0, 1.0);
    (way, cos.acos().to_degrees())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(back: &Rows) -> Vec<f32> {
        let mut b = vec![0.0; WORDS];
        for (k, v) in [1.5, 0.0, 0.0, 0.0, 0.0, 2.6, 0.0, 0.0, 0.0, 0.0, -8e-6, 0.05, 0.0, 0.0, 1.0, 0.0].into_iter().enumerate() {
            b[k] = v;
        }
        for (k, v) in [1.0 / 1.5, 0.0, 0.0, 0.0, 0.0, 1.0 / 2.6, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 20.0, 8e-6 * 20.0].into_iter().enumerate() {
            b[PROJECTION_BACK / 4 + k] = v;
        }
        b[SIZE / 4] = 1920.0;
        b[SIZE / 4 + 1] = 1080.0;
        b[NEAR / 4] = 0.05;
        for k in 0..5 {
            for r in 0..4 {
                b[(SUNS + 0x40 * k) / 4 + 5 * r] = 0.1 * (k + 1) as f32;
            }
        }
        turn(&mut b, back, back);
        b
    }
    fn at(right: f32, up: f32, place: [f32; 3]) -> Rows {
        let m = moved(&[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], [0.0; 3], right, up);
        std::array::from_fn(|r| [m[r][0], m[r][1], m[r][2], place[r]])
    }

    #[test]
    fn a_block_turned_is_that_of_the_other_camera() {
        let (a, b) = (at(20.0, 5.0, [300.0, -6.0, -200.0]), at(26.0, 3.0, [301.0, -6.2, -199.0]));
        let mut x = block(&a);
        turn(&mut x, &b, &b);
        let y = block(&b);
        assert!(x.iter().zip(&y).all(|(p, q)| (p - q).abs() <= 1e-5 * (1.0 + q.abs())));
        assert_eq!(camera(&x, (1920, 1080)).map(|c| c.map(|r| r.map(|v| (v * 100.0).round()))), Some(b.map(|r| r.map(|v| (v * 100.0).round()))));
        // A point's place in the picture, by both ways.
        let p = [310.0f64, -5.0, -180.0, 1.0];
        let m = four(&x, TO_PICTURE);
        let c: [f64; 4] = std::array::from_fn(|r| (0..4).map(|k| m[r][k] * p[k]).sum());
        let back = four(&x, TO_WORLD);
        let q: [f64; 4] = std::array::from_fn(|r| (0..4).map(|k| back[r][k] * c[k]).sum());
        assert!((0..3).all(|k| (q[k] / q[3] - p[k]).abs() < 0.05), "{q:?}");
    }

    #[test]
    fn rows_through_the_camera_go_along() {
        let (a, b) = (at(20.0, 5.0, [300.0, -6.0, -200.0]), at(26.0, 3.0, [301.0, -6.2, -199.0]));
        let (x, y) = (block(&a), block(&b));
        let mut r = x[TO_VIEW / 4..TO_VIEW / 4 + 12].to_vec();
        anew(&mut r, &a, &b);
        assert!(r.iter().zip(&y[TO_VIEW / 4..]).all(|(p, q)| (p - q).abs() < 2e-3 * (1.0 + q.abs())));
    }

    #[test]
    fn a_space_of_its_own_goes_along() {
        let (a, b) = (at(20.0, 5.0, [300.0, -6.0, -200.0]), at(26.0, 3.0, [301.0, -6.2, -199.0]));
        // A space of its own, from the world: twice as large, somewhere; there and back by either camera.
        let own: Whole = [[2.0, 0.0, 0.0, -610.0], [0.0, 2.0, 0.0, 10.0], [0.0, 0.0, 2.0, 380.0], [0.0, 0.0, 0.0, 1.0]];
        let back: Whole = [[0.5, 0.0, 0.0, 305.0], [0.0, 0.5, 0.0, -5.0], [0.0, 0.0, 0.5, -190.0], [0.0, 0.0, 0.0, 1.0]];
        let flat = |m: &Whole| (0..12).map(|i| m[i / 4][i % 4] as f32).collect::<Vec<_>>();
        let near = |p: &[f32], q: &[f32]| p.iter().zip(q).all(|(p, q)| (p - q).abs() < 2e-3 * (1.0 + q.abs()));
        let mut r = flat(&times(&own, &whole(&a)));
        from_view(&mut r, &a, &b);
        assert!(near(&r, &flat(&times(&own, &whole(&b)))));
        let mut r = flat(&times(&turned_back(&whole(&a)), &back));
        into_view(&mut r, &a, &b);
        assert!(near(&r, &flat(&times(&turned_back(&whole(&b)), &back))));
    }

    #[test]
    fn halfway_lies_between() {
        let (a, b) = (at(20.0, 5.0, [300.0, -6.0, -200.0]), at(26.0, 3.0, [301.0, -6.2, -199.0]));
        let m = between(&a, &b, 0.5);
        let ((w1, d1), (w2, d2)) = (apart(&a, &m), apart(&m, &b));
        assert!((w1 - w2).abs() < 1e-3 && (d1 - d2).abs() < 0.01 && d1 > 2.0);
    }
}
