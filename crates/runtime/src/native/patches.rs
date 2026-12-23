//! Which patches of grass and small plants the frame uses (`native patches 1`, `SOTC_PATCHES=1`): a line in the log whenever one comes or goes, with
//! what decides it (0xd9cf0, 0x196130): how far its box is from the camera and how far it is meant to reach, whether the scene has held it for long,
//! and how many of the 128 groups all of them together may have are taken.
use super::patch::{own, rd};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

own! {
    choose(also): 0xd9cf0, fn(u64, u64) -> u64, choose;
}

pub static TELL: AtomicBool = AtomicBool::new(false);

#[derive(Default)]
struct Seen {
    /// Every patch the scene holds: since when (the scene's time).
    held: HashMap<u64, f32>,
    /// Those used in the frame before.
    used: Vec<u64>,
}
static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

fn list(at: u64) -> Vec<u64> {
    // SAFETY: a vector of the engine's: its first and its end.
    let (a, b): (u64, u64) = unsafe { (rd(at), rd(at + 8)) };
    (0..(b.saturating_sub(a) / 8).min(4096)).map(|k| unsafe { rd(a + 8 * k) }).collect()
}

/// What there is to say of a patch: its number, its box's distance from the camera, how far it reaches, its groups, its state's bits.
unsafe fn words(patch: u64, eye: [f32; 3], zoom: f32) -> String {
    let model: u64 = rd(patch + 0x30);
    let far = if model != 0 && rd::<u64>(model + 0xe8) != 0 {
        let b: [f32; 6] = rd(rd::<u64>(model + 0xe8));
        let d: f32 = (0..3).map(|k| (b[k] - eye[k]).max(eye[k] - b[k + 3]).max(0.0).powi(2)).sum();
        format!("{:.1} m away (box {:.0} {:.0} {:.0} to {:.0} {:.0} {:.0})", d.sqrt(), b[0], b[1], b[2], b[3], b[4], b[5])
    } else {
        "no box".into()
    };
    let groups = (rd::<u64>(patch + 0x70) - rd::<u64>(patch + 0x68)) / 0x530;
    format!("{:08x} {far}, reaches {:.0} m, {groups} groups, bits {:x} {:x}", rd::<u32>(patch + 0x1b8), rd::<f32>(patch + 0x40) * zoom, rd::<u32>(patch + 0x28), rd::<u16>(patch + 0x3c))
}

extern "sysv64" fn choose(system: u64, frame: u64) -> u64 {
    let Some(game) = own::choose() else { return 0 };
    let r = game(system, frame);
    if !TELL.load(Relaxed) {
        return r;
    }
    // SAFETY: what the engine's function has just gone through: the system's list and constants, the frame's scene.
    unsafe {
        let (scene, constants): (u64, u64) = (rd(frame + 0x10), rd(system + 0x28));
        let (time, eye, zoom): (f32, [f32; 3], f32) = (rd::<f64>(scene + 0xD68) as f32, rd(constants + 0x170), rd(constants + 0xc));
        let (all, used) = (list(scene + 0x100), list(system + 0x48));
        let mut s = SEEN.lock();
        let s = s.get_or_insert_default();
        s.held.retain(|p, _| all.contains(p));
        let new: Vec<u64> = all.iter().copied().filter(|p| !s.held.contains_key(p)).collect();
        for p in &new {
            s.held.insert(*p, time);
        }
        if used != s.used {
            let groups: u64 = used.iter().map(|p| (rd::<u64>(p + 0x70) - rd::<u64>(p + 0x68)) / 0x530).sum();
            crate::info!("patches: at {time:.3}: {} of {} used, {groups} groups; the camera at {:.1} {:.1} {:.1}", used.len(), all.len(), eye[0], eye[1], eye[2]);
            for p in used.iter().filter(|p| !s.used.contains(p)) {
                crate::info!("patches:   + {}; the scene has it since {:.3} s", words(*p, eye, zoom), time - s.held.get(p).copied().unwrap_or(time));
            }
            for p in s.used.iter().filter(|p| !used.contains(p)) {
                if all.contains(p) {
                    crate::info!("patches:   - {}", words(*p, eye, zoom));
                } else {
                    crate::info!("patches:   - {p:x}, gone from the scene");
                }
            }
            s.used = used;
        }
    }
    r
}
