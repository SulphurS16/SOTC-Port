//! Small turns. The game's older code (Team ICO's, from the PlayStation 2) turns things by whole 65,536ths of a circle, and looks sines and cosines up
//! in a table of a quarter circle; an angle in radians is cut to such units first (`x * 32768 / pi`, 69 places), halved (cut again), and looked
//! up. The table's small sines are the root of 1 less the square of a sine near 1, in single precision: of steps of 0.04 degrees nothing is left in
//! between. And the angle between two directions is taken from their cosine, which can't tell 0.02 degrees from none.
//!
//! At 30 pictures a second a turn is large enough for all that. The more pictures, the smaller each step of it: at 240, something that turns by 5
//! degrees a second goes 3.8 units a picture; the cut makes that 2, the table nothing: it stands still. What turns faster turns some per cent too
//! slowly, and the camera's fine movements come in hops of 0.04 degrees, each of which the motion blur makes a smeared picture of (found by the
//! check of a ride's pictures, 2026-12-23, `watching`; ENGINE.md, "What goes by the frame").
//!
//! Here every turn is as large as it was meant to be: the places that cut an angle leave the whole of it in a slot of their thread (`CUTS`), and what
//! turns units into sines takes it from there if it is the one that was cut; units from elsewhere get their exact sine. A slot left from another
//! turn does no harm: it is only taken where it says the same units.

use super::patch::{own, rd, wr};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

own! {
    sine(also): 0x5863b0, fn(i32) -> f32, sine;
    cosine(also): 0x586370, fn(i32) -> f32, cosine;
    turn(also): 0x581a10, fn(u64, i32, u64), turn;
    turn_about(also): 0x581920, fn(u64, i32, u64), turn_about;
    from_to(also): 0x5fa8c0, fn(u64, u64, u64, u8), from_to;
    ways(also): 0x6be100, fn(u64, u64, u64) -> u8, ways;
    way_round(also): 0x6be0c0, fn(u64) -> f32, way_round;
    way_up(also): 0x6be3e0, fn(u64) -> f32, way_up;
}

/// `native angles 0|1`: as the game has it, or mended.
pub static MENDED: AtomicBool = AtomicBool::new(true);

/// Where an angle is cut to units (`vdivss xmm0, xmm0, [pi]`, the cut right behind it), and what becomes of the units before they are used:
/// 1 turned round, 2 halved.
#[rustfmt::skip]
const CUTS: [(u32, u32); 64] = [
    (0x582a78, 2), (0x582fd8, 3), (0x58380e, 3), (0x58394a, 3), (0x583a8b, 3), (0x583c4e, 3), (0x583d8a, 3), (0x583ecb, 3), (0x58408e, 3), (0x5841ca, 3), (0x58430b, 3), (0x5a46de, 1), (0x5a4af2, 1),
    (0x5f9b02, 1), (0x5f9e0c, 1), (0x5fa67a, 1), (0x5fa89b, 1), (0x5fa9ce, 1), (0x6116ec, 0), (0x61c7f9, 0), (0x61f7ca, 1), (0x620983, 0), (0x63c76a, 1), (0x643eaf, 0), (0x64b0d4, 0), (0x64c097, 0),
    (0x64cd4b, 0), (0x652333, 1), (0x6bbbdc, 1), (0x6bbd31, 1), (0x6bdf99, 0), (0x6be701, 0), (0x6d515c, 0), (0x6d51cb, 0), (0x6dee1f, 0), (0x6def71, 0), (0x741c99, 0), (0x742799, 0), (0x743f79, 0),
    (0x74a320, 0), (0x74c7de, 0), (0x74c88e, 0), (0x74ca5e, 0), (0x74ca86, 0), (0x74cb68, 0), (0x74d3f4, 0), (0x7540e5, 0), (0x7544e2, 0), (0x7613d0, 0), (0x761456, 0), (0x761487, 0), (0x761e3e, 0),
    (0x761f4c, 0), (0x763af7, 0), (0x765ddc, 0), (0x766776, 0), (0x7667b2, 0), (0x775cbf, 0), (0x77e445, 1), (0x77f3ce, 1), (0x7fe5b8, 0), (0x800c22, 0), (0x800d51, 0), (0x844508, 0),
];

/// Makes those places leave the angle, and what becomes of it, in their thread's slots (`tls::ANGLE`). How many it were.
pub fn install(p: &mut crate::patch::Patcher) -> usize {
    let slots = crate::tls::ANGLE.each_ref().map(|s| crate::patch::teb_tls_slot_offset(s.load(Relaxed)));
    let mut n = 0;
    for (at, then) in CUTS {
        match cut(p, at as usize, then, slots) {
            Ok(()) => n += 1,
            Err(e) => crate::error!("native: the angle cut at +{at:#x}: {e}"),
        }
    }
    n
}
fn cut(p: &mut crate::patch::Patcher, at: usize, then: u32, slots: [u32; 2]) -> Result<(), String> {
    let code: [u8; 8] = p.image.get(at..at + 8).and_then(|b| b.try_into().ok()).ok_or("outside the image")?;
    if code[..4] != [0xC5, 0xFA, 0x5E, 0x05] {
        return Err(format!("other code {code:02x?}"));
    }
    let by = at as i64 + 8 + i32::from_le_bytes(code[4..].try_into().unwrap()) as i64;
    if p.image.get(by as usize..by as usize + 4) != Some(&std::f32::consts::PI.to_le_bytes()[..]) {
        return Err("it isn't divided by pi".into());
    }
    let there = p.next_trampoline();
    // The division, by the same number; the angle and what becomes of it into the slots; and back. (No register nor flag is touched.)
    let mut c = code[..4].to_vec();
    c.extend(i32::try_from(p.base as i64 + by - (there as i64 + 8)).map_err(|_| "out of reach")?.to_le_bytes());
    c.extend([0x65, 0xC5, 0xFA, 0x11, 0x04, 0x25]); // vmovss gs:[..], xmm0
    c.extend(slots[0].to_le_bytes());
    c.extend([0x65, 0xC7, 0x04, 0x25]); // mov dword gs:[..], then
    c.extend(slots[1].to_le_bytes());
    c.extend(then.to_le_bytes());
    let back = i32::try_from(p.base as i64 + at as i64 + 8 - (there as i64 + c.len() as i64 + 5)).map_err(|_| "out of reach")?;
    c.push(0xE9);
    c.extend(back.to_le_bytes());
    let there = p.emit_trampoline(&c).ok_or("no room near the game's code")?;
    let to = i32::try_from(there as i64 - (p.base as i64 + at as i64 + 5)).map_err(|_| "out of reach")?;
    p.image[at] = 0xE9;
    p.image[at + 1..at + 5].copy_from_slice(&to.to_le_bytes());
    p.image[at + 5..at + 8].fill(0xCC);
    Ok(())
}

/// Radians of a unit.
const UNIT: f64 = std::f64::consts::PI / 32768.0;

/// What `units` were before they were cut, in units; themselves where they weren't, or it isn't known.
fn whole(units: i16) -> f64 {
    let (x, then) = (f32::from_bits(crate::tls::angle(0)), crate::tls::angle(1));
    // (Within half a circle to either side, as the units are.)
    let within = |x: f64| x - 65536.0 * (x / 65536.0).round();
    if x.is_finite() && x.abs() < 1e6 {
        let c = x as i32 as i16;
        let (same, v) = match then {
            0 => (c, x as f64),
            1 => (c.wrapping_neg(), -(x as f64)),
            2 => (c >> 1, within(x as f64) / 2.0),
            _ => (c.wrapping_neg() >> 1, -within(x as f64) / 2.0),
        };
        if same == units {
            return within(v);
        }
    }
    units as f64
}

extern "sysv64" fn sine(units: i32) -> f32 {
    if !MENDED.load(Relaxed) {
        return own::sine().map_or(0.0, |f| f(units));
    }
    (whole(units as i16) * UNIT).sin() as f32
}
extern "sysv64" fn cosine(units: i32) -> f32 {
    if !MENDED.load(Relaxed) {
        return own::cosine().map_or(1.0, |f| f(units));
    }
    (whole(units as i16) * UNIT).cos() as f32
}

/// The turn by an angle about an axis, as a quaternion (0x581a10).
extern "sysv64" fn turn(out: u64, units: i32, axis: u64) {
    if !MENDED.load(Relaxed) {
        if let Some(f) = own::turn() {
            f(out, units, axis);
        }
        return;
    }
    // SAFETY: the engine's own vectors at the entry of its function (they may be one).
    unsafe {
        let a: [f32; 3] = rd(axis);
        let (s, c) = (whole(units as i16) * UNIT / 2.0).sin_cos();
        wr(out, [(a[0] as f64 * s) as f32, (a[1] as f64 * s) as f32, (a[2] as f64 * s) as f32, c as f32]);
    }
}
/// The same about an axis of any length (0x581920).
extern "sysv64" fn turn_about(out: u64, units: i32, axis: u64) {
    if !MENDED.load(Relaxed) {
        if let Some(f) = own::turn_about() {
            f(out, units, axis);
        }
        return;
    }
    // SAFETY: as above.
    unsafe {
        let a: [f32; 3] = rd(axis);
        wr(out, about(a, whole(units as i16) * UNIT));
    }
}
fn about(a: [f32; 3], angle: f64) -> [f32; 4] {
    let a = a.map(|x| x as f64);
    let long = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let (s, c) = (angle / 2.0).sin_cos();
    let k = if long > 1.192_092_9e-7 { s / long } else { 0.0 };
    [(a[0] * k) as f32, (a[1] * k) as f32, (a[2] * k) as f32, c as f32]
}

/// The turn from one direction to another (0x5fa8c0). The engine takes the angle from the cosine; here from sine and cosine.
extern "sysv64" fn from_to(out: u64, from: u64, to: u64, quick: u8) {
    // SAFETY: as above.
    unsafe {
        let (a, b): ([f32; 3], [f32; 3]) = (rd(from), rd(to));
        let (x, y) = (a.map(|v| v as f64), b.map(|v| v as f64));
        let dot = |p: &[f64; 3], q: &[f64; 3]| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
        let c = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
        let (cos, sin) = (dot(&x, &y), dot(&c, &c).sqrt());
        // (Both one long, and not opposite: the engine picks an axis then.)
        if !MENDED.load(Relaxed) || (dot(&x, &x) - 1.0).abs() > 1e-3 || (dot(&y, &y) - 1.0).abs() > 1e-3 || !(cos > -0.9999) {
            if let Some(f) = own::from_to() {
                f(out, from, to, quick);
            }
            return;
        }
        // (Its turns are told the other way round.)
        wr(out, if sin < 1e-12 { [0.0, 0.0, 0.0, 1.0] } else { about(c.map(|v| (v / sin) as f32), -sin.atan2(cos)) });
    }
}

/// How far round and how far up a direction points (0x6be100); false: straight up or down.
extern "sysv64" fn ways(round: u64, up: u64, of: u64) -> u8 {
    // SAFETY: as above.
    unsafe {
        let v = rd::<[f32; 3]>(of).map(|v| v as f64);
        let flat = v[0].hypot(v[2]);
        if !MENDED.load(Relaxed) || (flat * flat + v[1] * v[1] - 1.0).abs() > 1e-3 || flat < 1e-6 {
            return own::ways().map_or(0, |f| f(round, up, of));
        }
        wr(round, v[0].atan2(v[2]) as f32);
        wr(up, v[1].atan2(flat) as f32);
        (v[1].abs() <= 0.9999) as u8
    }
}
/// How far round a level direction points (0x6be0c0).
extern "sysv64" fn way_round(of: u64) -> f32 {
    // SAFETY: as above.
    let v = unsafe { rd::<[f32; 3]>(of) }.map(|v| v as f64);
    if !MENDED.load(Relaxed) || (v[0] * v[0] + v[2] * v[2] - 1.0).abs() > 1e-3 {
        return own::way_round().map_or(0.0, |f| f(of));
    }
    v[0].atan2(v[2]) as f32
}
/// How far up a direction in the plane ahead points, 85 degrees at most (0x6be3e0).
extern "sysv64" fn way_up(of: u64) -> f32 {
    // SAFETY: as above.
    let v = unsafe { rd::<[f32; 3]>(of) }.map(|v| v as f64);
    if !MENDED.load(Relaxed) || (v[1] * v[1] + v[2] * v[2] - 1.0).abs() > 1e-3 {
        return own::way_up().map_or(0.0, |f| f(of));
    }
    v[1].atan2(v[2]).clamp(-1.483_529_8, 1.483_529_8) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leave(x: f32, then: u32) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::tls::init_slot().map(|_| ()).unwrap());
        crate::tls::leave_angle(x.to_bits(), then);
    }

    #[test]
    fn a_cut_angle_is_whole_again() {
        // As it is, turned round, halved, both; and where the units are others'.
        leave(3.8, 0);
        assert_eq!((whole(3), whole(2), whole(-3)), (3.8f32 as f64, 2.0, -3.0));
        leave(3.8, 1);
        assert_eq!((whole(-3), whole(3)), (-(3.8f32 as f64), 3.0));
        leave(7.6, 2);
        assert_eq!(whole(3), 7.6f32 as f64 / 2.0);
        leave(7.6, 3);
        assert_eq!(whole(-4), -(7.6f32 as f64) / 2.0);
        // Less than a unit, and more than half a circle: the other way round.
        leave(0.7, 1);
        assert_eq!(whole(0), -(0.7f32 as f64));
        leave(40000.5, 0);
        assert_eq!(whole(40000u16 as i16), 40000.5 - 65536.0);
        // No angle at all.
        leave(f32::NAN, 0);
        assert_eq!(whole(0), 0.0);
    }

    #[test]
    fn turns_are_as_large_as_told() {
        for x in [0.4f32, 3.8, 27.3, 1000.6, -5.5] {
            leave(x, 0);
            let (mut q, axis) = ([0f32; 4], [0.0f32, 1.0, 0.0]);
            turn(q.as_mut_ptr() as u64, x as i32, axis.as_ptr() as u64);
            let half = (q[1] as f64).atan2(q[3] as f64) / UNIT;
            assert!((2.0 * half - x as f64).abs() < 1e-3 * (1.0 + x.abs() as f64), "{x}: {half}");
        }
    }

    #[test]
    fn a_direction_and_its_ways() {
        // A hundredth of a degree off straight ahead, where the cosine says nothing.
        let e = 1.745e-4f64;
        let v = [(e.sin() * e.cos()) as f32, e.sin() as f32, (e.cos() * e.cos()) as f32];
        let (mut r, mut u) = (0f32, 0f32);
        assert_eq!(ways(&mut r as *mut f32 as u64, &mut u as *mut f32 as u64, v.as_ptr() as u64), 1);
        assert!((r as f64 - e).abs() < 1e-7 && (u as f64 - e).abs() < 1e-7);
        let (a, mut q) = ([0.0f32, 0.0, 1.0], [0f32; 4]);
        from_to(q.as_mut_ptr() as u64, a.as_ptr() as u64, v.as_ptr() as u64, 0);
        // (Told the other way round: minus the axis from ahead to there.)
        assert!((q[0] as f64 - e / 2.0).abs() < 1e-7 && (q[1] as f64 + e / 2.0).abs() < 1e-7 && q[3] == 1.0, "{q:?}");
    }
}
