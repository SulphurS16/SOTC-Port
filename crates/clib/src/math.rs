//! Maths: the same results on every system (`libm`, not each system's own library).

pub fn table(l: &mut Vec<(&'static str, u64, bool)>) {
    functions!(l, acos, acosf, asin, asinf, atan, atan2, atan2f, atanf, ceil, ceilf, exp, exp2, exp2f, expf, fabs, fabsf, floor, floorf, fmod, fmodf, frexp, frexpf, ldexp, ldexpf, modf, modff, pow, powf, roundf, finite = "__isfinite", finitef = "__isfinitef", sqrt,
        sqrtf, tan, tanf, tanhf, sin_of = "_Sin", sinf_of = "_FSin", coshf_times = "_FCosh", sinhf_times = "_FSinh", log_of = "_Log", logf_of = "_FLog", dtest = "_Dtest");
}

use std::f32::consts::FRAC_PI_2;

game! {
/// (A half goes away from zero.)
fn roundf(x: f32) -> f32 { libm::roundf(x) }
fn finite(x: f64) -> i32 { x.is_finite() as i32 }
fn finitef(x: f32) -> i32 { x.is_finite() as i32 }
fn acos(x: f64) -> f64 { libm::acos(x) }
// (Where the angle is a quarter turn as near as can be told, `libm` gives the number before it.)
fn acosf(x: f32) -> f32 { if x.abs() < 1e-17 { FRAC_PI_2 } else { libm::acosf(x) } }
fn asin(x: f64) -> f64 { libm::asin(x) }
fn asinf(x: f32) -> f32 { libm::asinf(x) }
fn atan(x: f64) -> f64 { libm::atan(x) }
fn atanf(x: f32) -> f32 { if x.abs() >= 67_108_864.0 { FRAC_PI_2.copysign(x) } else { libm::atanf(x) } }
fn atan2(y: f64, x: f64) -> f64 { libm::atan2(y, x) }
fn atan2f(y: f32, x: f32) -> f32 { if x.is_finite() && y.abs() > x.abs() * 1e18 { FRAC_PI_2.copysign(y) } else { libm::atan2f(y, x) } }
fn ceil(x: f64) -> f64 { libm::ceil(x) }
fn ceilf(x: f32) -> f32 { libm::ceilf(x) }
fn floor(x: f64) -> f64 { libm::floor(x) }
fn floorf(x: f32) -> f32 { libm::floorf(x) }
fn exp(x: f64) -> f64 { if x == 1.0 { std::f64::consts::E } else { libm::exp(x) } }
fn expf(x: f32) -> f32 { libm::expf(x) }
fn exp2(x: f64) -> f64 { libm::exp2(x) }
fn exp2f(x: f32) -> f32 { libm::exp2f(x) }
fn fabs(x: f64) -> f64 { x.abs() }
fn fabsf(x: f32) -> f32 { x.abs() }
fn fmod(x: f64, y: f64) -> f64 { x % y }
fn fmodf(x: f32, y: f32) -> f32 { x % y }
fn frexp(x: f64, power: *mut i32) -> f64 {
    let (m, p) = libm::frexp(x);
    *power = p;
    m
}
fn frexpf(x: f32, power: *mut i32) -> f32 {
    let (m, p) = libm::frexpf(x);
    *power = p;
    m
}
fn ldexp(x: f64, power: i32) -> f64 { libm::ldexp(x, power) }
fn ldexpf(x: f32, power: i32) -> f32 { libm::ldexpf(x, power) }
fn modf(x: f64, whole: *mut f64) -> f64 {
    let t = x.trunc();
    *whole = t;
    if x.is_infinite() { 0f64.copysign(x) } else { (x - t).copysign(x) }
}
fn modff(x: f32, whole: *mut f32) -> f32 {
    let t = x.trunc();
    *whole = t;
    if x.is_infinite() { 0f32.copysign(x) } else { (x - t).copysign(x) }
}
// (As the original has it; C says 1.)
fn pow(x: f64, y: f64) -> f64 { if x == -1.0 && y.is_infinite() || x == 1.0 && !y.is_finite() { f64::NAN } else { libm::pow(x, y) } }
fn powf(x: f32, y: f32) -> f32 { if x == -1.0 && y.is_infinite() || x == 1.0 && !y.is_finite() { f32::NAN } else { libm::powf(x, y) } }
fn sqrt(x: f64) -> f64 { x.sqrt() }
fn sqrtf(x: f32) -> f32 { x.sqrt() }
fn tan(x: f64) -> f64 { libm::tan(x) }
fn tanf(x: f32) -> f32 { libm::tanf(x) }
fn tanhf(x: f32) -> f32 { libm::tanhf(x) }

/// `sin` with 0, else `cos`.
fn sin_of(x: f64, q: u32) -> f64 { if q == 0 { libm::sin(x) } else { libm::cos(x) } }
fn sinf_of(x: f32, q: u32) -> f32 { if q == 0 { libm::sinf(x) } else { libm::cosf(x) } }
fn coshf_times(x: f32, y: f32) -> f32 { if y == 0.0 && !x.is_nan() { y } else { libm::coshf(x) * y } }
fn sinhf_times(x: f32, y: f32) -> f32 { if y == 0.0 && !x.is_nan() { y } else { libm::sinhf(x) * y } }
/// 0: the natural logarithm; more: to ten; less: to two.
fn log_of(x: f64, base: i32) -> f64 {
    match base.signum() {
        0 => libm::log(x),
        1 => libm::log10(x),
        _ => libm::log2(x),
    }
}
fn logf_of(x: f32, base: i32) -> f32 {
    match base.signum() {
        0 => libm::logf(x),
        1 => libm::log10f(x),
        _ => libm::log2f(x),
    }
}
/// What kind of number: 0 zero, 1 without end, 2 none, -1 plain, -2 so small that it has lost digits.
fn dtest(x: *const f64) -> i16 {
    use std::num::FpCategory::*;
    match (*x).classify() {
        Zero => 0,
        Infinite => 1,
        Nan => 2,
        Normal => -1,
        Subnormal => -2,
    }
}
}
