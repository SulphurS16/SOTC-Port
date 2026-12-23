//! The water's height at the camera, which the card is asked for each frame and which is read a frame later (0xe48b0, WAITS.md 3.1): whether the camera
//! is under water decides in which order fog, particles and water are drawn. `native water 1` (`SOTC_WATER=1`): every frame's into `water.txt` of the
//! run's folder: the scene's time, how many were asked, the height read, the camera's own; and at each frame's end a line `F`: how many draws the frame
//! had, how many with the water's vertex program (`WATER`), how many were left out. And into `lake.txt` what the card made of it: the scene's time, how many
//! lanes got to the first of the probes set (`native probe 16050fb99f67eb0e 0`: the points the water drew), the arguments of its draw.
use super::core;
use super::patch::{own, rd};
use gnm::gpu::{Access, Buffer, Submission};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc;

own! {
    answers(also): 0xe48b0, fn(u64, u64), answers;
}

pub static TELL: AtomicBool = AtomicBool::new(false);
/// `Water / kRS_Water`.
const WATER: u64 = 0x0d76_14ff_a501_f5a2;
static OUT: parking_lot::Mutex<Option<std::io::BufWriter<std::fs::File>>> = parking_lot::Mutex::new(None);

/// The draws of the frame's lists so far, those with that program, those left out.
static SO_FAR: parking_lot::Mutex<[u32; 3]> = parking_lot::Mutex::new([0; 3]);
/// One of the frame's lists is whole.
pub fn add(c: &gnm::Counts) {
    if TELL.load(Relaxed) {
        SO_FAR.lock().iter_mut().zip([c.draws, c.watched, c.lost]).for_each(|(a, b)| *a += b);
    }
}
/// All of them are.
pub fn frame() {
    if TELL.load(Relaxed) {
        let [draws, water, lost] = std::mem::take(&mut *SO_FAR.lock());
        if let Some(f) = OUT.lock().as_mut() {
            let _ = writeln!(f, "F {draws} {water} {lost}");
        }
    }
}

extern "sysv64" fn answers(system: u64, context: u64) {
    if let Some(game) = own::answers() {
        game(system, context);
    }
    if !TELL.load(Relaxed) {
        return;
    }
    let mut o = OUT.lock();
    if o.is_none() {
        *o = crate::run_dir().and_then(|d| std::fs::File::create(d.join("water.txt")).ok()).map(std::io::BufWriter::new);
        gnm::context::WATCHED.store(WATER, Relaxed);
    }
    let Some(f) = o.as_mut() else { return };
    // SAFETY: the engine's own objects, as its function has just read them.
    unsafe {
        let (asked, height): (u32, f32) = (rd(system + 0x118), rd(system + 0x11c));
        let (scene, view): (u64, u64) = (rd(context + 0x10), rd(context + 0x20));
        let two: [[f32; 6]; 2] = [0xC8u64, 0xF0].map(|at| {
            let v: [u32; 2] = rd(system + at);
            rd(v[0] as u64 | ((v[1] & 0xFFF) as u64) << 32)
        });
        let _ = writeln!(f, "{:.6} {asked} {height:.4} {:.4} | {:?} | {:?}", rd::<f64>(scene + 0xD68), rd::<f32>(view + 0xBC), two[0], two[1]);
        let _ = f.flush();
    }
}

// --- What the card made of it -----------------------------------------------------------------------------------------------------

type Copy = (f64, Buffer);
static TAKEN: parking_lot::Mutex<Option<Copy>> = parking_lot::Mutex::new(None);
static TO: parking_lot::Mutex<Option<mpsc::Sender<(u64, Copy)>>> = parking_lot::Mutex::new(None);

/// At a frame's end: the first probe's count and the draw's arguments copied, recorded into `l`.
pub fn take(l: &mut Vec<Submission>) {
    let at = gnm::context::WATCHED_AT.load(Relaxed);
    if !TELL.load(Relaxed) || at == 0 {
        return;
    }
    let (Ok(mut c), Some((b, from)), Ok(back)) = (core().g.commands(), core().space.find(at), core().g.readback_buffer(64)) else { return };
    c.buffers(Access::All, Access::CopyFrom);
    c.barriers();
    c.copy_buffer(&core().space.probes, 0, &back, 0, 8);
    c.copy_buffer(b, from, &back, 16, 20);
    c.buffers(Access::CopyTo, Access::All);
    l.push(c.finish());
    *TAKEN.lock() = Some((super::watching::time(), back));
}

/// What `take` recorded went to the card with submission `n` (0: it didn't).
pub fn handed(n: u64) {
    let Some(copy) = TAKEN.lock().take().filter(|_| n != 0) else { return };
    let mut to = TO.lock();
    let to = to.get_or_insert_with(|| {
        let (a, b) = mpsc::channel::<(u64, Copy)>();
        std::thread::spawn(move || {
            let Some(mut f) = crate::run_dir().and_then(|d| std::fs::File::create(d.join("lake.txt")).ok()).map(std::io::BufWriter::new) else { return };
            let mut last = 0u32;
            for (n, (time, b)) in b {
                if !core().g.wait(n) {
                    return;
                }
                // SAFETY: the card is done with it: sixteen words.
                let w = unsafe { std::slice::from_raw_parts(b.ptr() as *const u32, 16) };
                let _ = writeln!(f, "{time:.6} {} {} {} {} {} {}", w[0].wrapping_sub(last), w[4], w[5], w[6], w[7], w[8]);
                last = w[0];
                let _ = f.flush();
            }
        });
        a
    });
    let _ = to.send((n, copy));
}
