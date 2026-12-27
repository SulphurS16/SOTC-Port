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
/// The time now, before, between them, one over that.
const TIME: usize = 0x260;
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

/// The block's times: now, and before (what sways by the time is worked out for both).
pub fn at_time(b: &mut [f32], now: f32, before: f32) {
    let step = (now - before).max(1e-5);
    b[TIME / 4..TIME / 4 + 4].copy_from_slice(&[now, before, step, 1.0 / step]);
}
pub fn time(b: &[f32]) -> f32 {
    b[TIME / 4]
}

/// A thing that moved from `before` to `now`, a part `f` of that further: the same motion of the whole goes on, turning about the same line in
/// the world, wherever that lies. None: it stood still, or was put somewhere else: neither where the thing's own middle is nor at `near`
/// (where the camera stands) did that motion bring anything less than `most` metres away. (A thing's middle can be far from all that is
/// seen of it: cloth is drawn from corners in the world, moved by what the body went since they were made, a turn about the world's own
/// middle. After another port, crates/between, which moves the middle and turns the thing.)
pub fn onward(now: &Rows, before: &Rows, f: f32, near: [f32; 3], most: f32) -> Option<Rows> {
    let (turn, way) = went(now, before)?;
    if far(&turn, way, before, near) > most as f64 {
        return None;
    }
    let (n, at, was) = (sides(now), place(now), place(before));
    let cos = ((turn[0][0] + turn[1][1] + turn[2][2] - 1.0) / 2.0).clamp(-1.0, 1.0);
    let even = (0..3).all(|r| (0..3).all(|c| ((0..3).map(|k| turn[r][k] * turn[c][k]).sum::<f64>() - (r == c) as u32 as f64).abs() < 0.02));
    let angle = cos.acos();
    if !even || angle > 0.8 {
        // (It grew, or turns too fast to say about what: its way alone.)
        return Some(std::array::from_fn(|r| std::array::from_fn(|c| if c == 3 { now[r][3] + f * (at[r] - was[r]) as f32 } else { now[r][c] })));
    }
    // The turn as an axis as long as its angle (the unevenness of nearly nothing divided out by a series); the motion's own speed, from which
    // its way comes; and both for that part of it.
    let long = if angle < 1e-3 { 0.5 + angle * angle / 12.0 } else { angle / (2.0 * angle.sin()) };
    let axis = [turn[2][1] - turn[1][2], turn[0][2] - turn[2][0], turn[1][0] - turn[0][1]].map(|x| x * long);
    let powers = |w: [f64; 3]| -> (M, M) {
        let cross: M = [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]];
        let twice: M = std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| cross[r][k] * cross[k][c]).sum()));
        let q = w.iter().map(|x| x * x).sum::<f64>();
        let o = q.sqrt();
        let (a, b, c) = if o < 1e-3 { (1.0 - q / 6.0, 0.5 - q / 24.0, 1.0 / 6.0 - q / 120.0) } else { (o.sin() / o, (1.0 - o.cos()) / q, (o - o.sin()) / (q * o)) };
        let one = |r: usize, c: usize| (r == c) as u32 as f64;
        (
            std::array::from_fn(|r| std::array::from_fn(|k| one(r, k) + a * cross[r][k] + b * twice[r][k])),
            std::array::from_fn(|r| std::array::from_fn(|k| one(r, k) + b * cross[r][k] + c * twice[r][k])),
        )
    };
    let speed = on(&back(&powers(axis).1)?, way);
    let f = f as f64;
    let (part, drift) = powers(axis.map(|x| x * f));
    let (went, turned) = (on(&drift, speed.map(|x| x * f)), on(&part, at));
    Some(std::array::from_fn(|r| std::array::from_fn(|c| if c == 3 { (turned[r] + went[r]) as f32 } else { (0..3).map(|k| part[r][k] * n[k][c]).sum::<f64>() as f32 })))
}

type M = [[f64; 3]; 3];
fn sides(a: &Rows) -> M {
    std::array::from_fn(|r| std::array::from_fn(|c| a[r][c] as f64))
}
fn place(a: &Rows) -> [f64; 3] {
    std::array::from_fn(|r| a[r][3] as f64)
}
fn on(m: &M, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|r| (0..3).map(|k| m[r][k] * v[k]).sum())
}
/// Back from a matrix, by its cofactors.
fn back(b: &M) -> Option<M> {
    let co: M = std::array::from_fn(|r| std::array::from_fn(|c| b[(r + 1) % 3][(c + 1) % 3] * b[(r + 2) % 3][(c + 2) % 3] - b[(r + 1) % 3][(c + 2) % 3] * b[(r + 2) % 3][(c + 1) % 3]));
    let size: f64 = (0..3).map(|c| b[0][c] * co[0][c]).sum();
    (size.abs() > 1e-12).then(|| std::array::from_fn(|r| std::array::from_fn(|c| co[c][r] / size)))
}
/// A thing's motion from one place to the next: what was at x is at `turn` x + `way` now. None: it stands.
fn went(now: &Rows, before: &Rows) -> Option<(M, [f64; 3])> {
    if now == before || !now.iter().chain(before).flatten().all(|x| x.is_finite() && x.abs() < 1e6) {
        return None;
    }
    let (n, b1) = (sides(now), back(&sides(before))?);
    let turn: M = std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| n[r][k] * b1[k][c]).sum()));
    let (at, t) = (place(now), on(&turn, place(before)));
    Some((turn, std::array::from_fn(|r| at[r] - t[r])))
}
/// How far such a motion goes: at the thing's own middle or where the camera stands, whichever is less (the middle of some lies far off).
fn far(turn: &M, way: [f64; 3], before: &Rows, near: [f32; 3]) -> f64 {
    let far = |x: [f64; 3]| -> f64 {
        let y = on(turn, x);
        (0..3).map(|r| (y[r] + way[r] - x[r]).powi(2)).sum::<f64>().sqrt()
    };
    far(place(before)).min(far(near.map(|x| x as f64)))
}
fn product(a: &M, b: &M) -> M {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}
/// By how much a turn turns (radians).
fn angle(t: &M) -> f64 {
    ((t[0][0] + t[1][1] + t[2][2] - 1.0) / 2.0).clamp(-1.0, 1.0).acos()
}
/// How much a thing turned from one place to the next (radians). None: that can't be told, it grew or shrank.
pub fn turned(now: &Rows, before: &Rows) -> Option<f64> {
    let t = went(now, before)?.0;
    let even = (0..3).all(|r| (0..3).all(|c| ((0..3).map(|k| t[r][k] * t[c][k]).sum::<f64>() - (r == c) as u32 as f64).abs() < 0.02));
    even.then(|| angle(&t))
}
/// A thing's motion from one place to the next, as three rows: what was at x is there now. None: that can't be told.
pub fn motion(now: &Rows, before: &Rows) -> Option<Rows> {
    if now == before {
        return Some([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]);
    }
    let (turn, way) = went(now, before)?;
    Some(std::array::from_fn(|r| [turn[r][0] as f32, turn[r][1] as f32, turn[r][2] as f32, way[r] as f32]))
}
/// From places in a thing as it stood `before` to the same places of the world in it as it stands now.
pub fn across(now: &Rows, before: &Rows) -> Option<Rows> {
    let to = back(&sides(now))?;
    let turn = product(&to, &sides(before));
    let way = on(&to, std::array::from_fn(|r| before[r][3] as f64 - now[r][3] as f64));
    Some(std::array::from_fn(|r| [turn[r][0] as f32, turn[r][1] as f32, turn[r][2] as f32, way[r] as f32]))
}
/// How far a thing went from one place to the next (as `onward` counts it).
pub fn gone(now: &Rows, before: &Rows, near: [f32; 3]) -> f32 {
    went(now, before).map_or(0.0, |(turn, way)| far(&turn, way, before, near) as f32)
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
    fn what_turns_goes_on_turning() {
        // Two metres high, turned by four degrees about its upright: half of that further.
        let thing = |deg: f32, x: f32| -> Rows {
            let (s, c) = deg.to_radians().sin_cos();
            [[2.0 * c, 0.0, 2.0 * s, x], [0.0, 2.0, 0.0, 1.0], [-2.0 * s, 0.0, 2.0 * c, 5.0]]
        };
        let near = |a: &Rows, b: &Rows, by: f32| a.iter().flatten().zip(b.iter().flatten()).all(|(a, b)| (a - b).abs() < by);
        let on = onward(&thing(4.0, 0.0), &thing(0.0, 0.0), 0.5, [0.0; 3], 1.5).unwrap();
        assert!(near(&on, &thing(6.0, 0.0), 1e-5), "{on:?}");
        // Without a turn straight on; not at all where it stood, or was put five metres off.
        let on = onward(&thing(4.0, 0.2), &thing(4.0, 0.0), 0.5, [0.0; 3], 1.5).unwrap();
        assert!(near(&on, &thing(4.0, 0.3), 1e-5), "{on:?}");
        assert!(onward(&thing(4.0, 0.2), &thing(4.0, 0.2), 0.5, [0.0; 3], 1.5).is_none() && onward(&thing(0.0, 5.0), &thing(0.0, 0.0), 0.5, [0.0; 3], 1.5).is_none());
        // Moved and turned: twice half a motion is the whole of it.
        let (a, b) = (thing(0.0, 0.0), thing(4.0, 0.2));
        let half = onward(&b, &a, 0.5, [0.0; 3], 1.5).unwrap();
        let again = onward(&half, &b, 1.0, [0.0; 3], 1.5).unwrap();
        assert!(near(&again, &onward(&b, &a, 1.0, [0.0; 3], 1.5).unwrap(), 1e-4), "{again:?}");
    }

    #[test]
    fn a_turn_about_a_place_far_off() {
        // Something in the world 300 metres from its middle, turned about an upright line right beside it by 0.4 degrees, and 5 cm on: its middle
        // goes two metres by that, what is seen of it only those five centimetres.
        let (at, side) = ([274.0f64, -0.5, -128.0], [273.0f64, 0.0, -128.5]);
        let motion = |deg: f64, on: f64| -> Rows {
            let (s, c) = deg.to_radians().sin_cos();
            let m = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]];
            let way = [on, 0.0, 0.0];
            std::array::from_fn(|r| std::array::from_fn(|k| if k < 3 { m[r][k] as f32 } else { (side[r] + way[r] - (0..3).map(|j| m[r][j] * side[j]).sum::<f64>()) as f32 }))
        };
        let seen = |m: &Rows| -> [f64; 3] { std::array::from_fn(|r| (0..3).map(|k| m[r][k] as f64 * at[k]).sum::<f64>() + m[r][3] as f64) };
        let (b, n) = (motion(0.0, 0.0), motion(0.4, 0.05));
        assert!((0..3).map(|r| (n[r][3] - b[r][3]).powi(2)).sum::<f32>().sqrt() > 1.5);
        let on = seen(&onward(&n, &b, 0.5, [270.0, 1.0, -130.0], 1.5).expect("it goes on"));
        let should = seen(&motion(0.6, 0.075));
        assert!((0..3).all(|r| (on[r] - should[r]).abs() < 1e-3), "{on:?} {should:?}");
    }

    #[test]
    fn halfway_lies_between() {
        let (a, b) = (at(20.0, 5.0, [300.0, -6.0, -200.0]), at(26.0, 3.0, [301.0, -6.2, -199.0]));
        let m = between(&a, &b, 0.5);
        let ((w1, d1), (w2, d2)) = (apart(&a, &m), apart(&m, &b));
        assert!((w1 - w2).abs() < 1e-3 && (d1 - d2).abs() < 0.01 && d1 > 2.0);
    }
}
