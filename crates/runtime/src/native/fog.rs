//! What the game's fog job goes by, frame by frame (0xa5e80, 0xa6260; ENGINE.md, "The fog"): `native fog 1` (`SOTC_FOG=1`) writes a line for each run of it into `fog.txt`
//! of the run's folder: ms since the start, the scene's time, its number of the job's runs, whether there is fog at all and what says so (the view's projection, the
//! setting that turns it on, its range), whether the past was thrown away and why, then the scene's atmosphere (sixteen numbers from scene +0x1030 on).
use super::patch::{own, rd};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

own! {
    fog(also): 0xa5e80, fn(u64, u64, u64, u64, u64), fog;
    fog_graphics(also): 0xa6260, fn(u64, u64, u64, u64, u64), fog_graphics;
}

pub static TELL: AtomicBool = AtomicBool::new(false);
static OUT: parking_lot::Mutex<Option<std::io::BufWriter<std::fs::File>>> = parking_lot::Mutex::new(None);

extern "sysv64" fn fog(renderer: u64, params: u64, list: u64, a: u64, b: u64) {
    tell(params);
    if let Some(game) = own::fog() {
        game(renderer, params, list, a, b);
    }
}
/// (The same job written down for the graphics queue: what the native renderer has it do.)
extern "sysv64" fn fog_graphics(renderer: u64, params: u64, list: u64, a: u64, b: u64) {
    tell(params);
    if let Some(game) = own::fog_graphics() {
        game(renderer, params, list, a, b);
    }
}

/// `fogmediacull`: which of the scene's fog volumes reach which part of the view. Its table's second pointer leads to them: 160 bytes each from +0xF0 on, how many
/// at +0xB0. Lines `V`: that number, then each one's eight first words behind its three rows.
const CULL: u64 = 0xda46_e730_7291_604c;
pub fn look(c: &gnm::Context, p: &gnm::programs::Program, user: &[u32; 16]) {
    if p.code != CULL || !TELL.load(Relaxed) {
        return;
    }
    let read = |a: u64| c.core().space.read(a);
    let at = user[0] as u64 | (user[1] as u64 & 0xFFFF) << 32;
    let (Some(lo), Some(hi)) = (read(at + 8), read(at + 12)) else { return };
    let t = lo as u64 | (hi as u64 & 0xFFFF) << 32;
    let n = read(t + 0xB0).unwrap_or(u32::MAX);
    if let Some(f) = OUT.lock().as_mut() {
        let one = |k: u64| (12..40).map(|i| read(t + 0xF0 + 160 * k + 4 * i).map_or("-".into(), |w| if (1e-6..1e6).contains(&f32::from_bits(w).abs()) { format!("{:.4}", f32::from_bits(w)) } else { format!("{w:x}") })).collect::<Vec<_>>().join(" ");
        let _ = writeln!(f, "V {n} | {}", (0..n.min(6) as u64).map(one).collect::<Vec<_>>().join(" | "));
    }
}

fn tell(params: u64) {
    if TELL.load(Relaxed) {
        let mut g = OUT.lock();
        if g.is_none() {
            *g = crate::run_dir().and_then(|d| std::fs::File::create(d.join("fog.txt")).ok()).map(std::io::BufWriter::new);
        }
        if let Some(f) = g.as_mut() {
            // SAFETY: what the job was told: its scene, its view, the frame's settings; read as the job itself reads them (0xa5e80).
            unsafe {
                let (scene, view, settings): (u64, u64, u64) = (rd(params + 0x10), rd(params + 0x30), rd(params + 0x48));
                let state: u64 = rd(scene + 0xD98);
                let (wide, persp, on, range): (f32, f32, u8, f32) = (rd(view + 0xC), rd(view + 0x38), rd(settings + 0x1F0), rd(settings + 0x210));
                let (flags, count): (u32, u32) = (rd(state + 0xB0), rd(state + 0xB4));
                let other: u8 = rd(params + 0xFC);
                let there = wide > 0.0 && persp > 0.5 && on != 0 && range > 0.0;
                let past = if flags & 1 == 0 { "no past" } else if (flags >> 1 ^ other as u32) & 1 != 0 { "another view" } else { "goes on" };
                let air: [f32; 16] = rd(scene + 0x1030);
                let _ = writeln!(f, "{:.1} {:.4} {count} {} (wide {wide:.3}, persp {persp:.2}, on {on}, range {range:.3}) {past} | {}", crate::log::elapsed_ms(), rd::<f64>(scene + 0xD68), if there { "fog" } else { "NO FOG" }, air.map(|x| format!("{x:.5}")).join(" "));
                let _ = f.flush();
            }
        }
    }
}
