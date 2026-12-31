//! Which patches of grass and small plants the frame uses (`native patches 1`, `SOTC_PATCHES=1`): a line in the log whenever one comes or goes, with
//! what decides it (0xd9cf0, 0x196130): how far its box is from the camera and how far it is meant to reach, whether the scene has held it for long,
//! and how many of the 128 groups all of them together may have are taken.
//!
//! And what the card made of them, frame by frame, into `patches.txt` of the run's folder: the scene's time, how many bundles of 64 plants it set
//! out (0xb8 of the engine's object; there is room for 32,768), how many plants it placed for all views together (0x130; 98,304), the counts of its
//! views (0x158), and of each kind of plant (0x130 again, from its second word on); then, group by group, how many bundles were set out (0xB8, from
//! its second word on), how many the placement was told to work on (0x338, four words each from the 16th on) and where they begin (0xE0); and the first four words of the grass's
//! table, which say of how many groups (the context's +0x68). `native patches where`: where each of the next frame's plants
//! stands (0x2C0: 80 bytes each, its place first), into `plants_<time>.txt`, behind the place of the camera and that of the last table's making.
use super::core;
use super::patch::{own, rd, wr};
use gnm::gpu::{Access, Buffer, Submission};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc;

own! {
    choose(also): 0xd9cf0, fn(u64, u64) -> u64, choose;
    zoom: 0xe0a30, fn(f32, u64), zoom;
}

/// How far the plants reach, of 1 (`foliage`, `native foliage PERCENT`).
static REACH: AtomicU32 = AtomicU32::new(0x3F80_0000);
/// How many of the sun's shadow maps the plants are drawn into, the nearest first: two on a PS4 (8 m), three in the Cinematic mode of a PS4 Pro (24 m; the game's own number for each mode,
/// `r_virtualGeometryNumShadowCascades_BasePS4` and `_Cinematic`, handed on by 0x5bb40). As on a Pro where they reach farther than any preset has them, else as the PS4 has it.
static MAPS: AtomicU32 = AtomicU32::new(2);
const NUMBER_OF_MAPS: u64 = 0x49C;
pub fn set_reach(percent: u32) {
    MAPS.store(if percent > sotc_config::settings::FOLIAGE.0[3] { 3 } else { 2 }, Relaxed);
    // (As many plants as the square of it.)
    let most = if ROOM.load(Relaxed) > 2 { 400 } else { 200 };
    REACH.store((percent.clamp(10, most) as f32 / 100.0).to_bits(), Relaxed);
}
/// How many times the game's own room there is for plants.
static ROOM: AtomicU32 = AtomicU32::new(2);
/// Room for more plants, for all views (98,304 and 147,456 of 80 bytes; the card's programs take the limit from the buffers): `mov ecx` before the engine makes each (0xd8f40). Four times as much (80 MB in all),
/// for they may reach farther than any preset has them, and as much more for the bundles they come in, whose limit (32,768) the card is told as well (0xda220, 0xddf80); twice, and not beyond 200 %, on cards of 4 GB.
pub fn install(p: &mut crate::patch::Patcher) {
    let card = std::env::var("SOTC_VRAM").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(core().g.caps.video_memory, |m| m << 20);
    let more = if card > 5 << 30 { 4 } else { 2 };
    let mov = [0xB9u8].as_slice();
    let tell = [0xC7u8, 0x85, 0xE0, 0xF8, 0xFF, 0xFF].as_slice();
    let plants = [(0xd92b9usize, 0x18000u32, mov), (0xd92e5, 0x18000, mov), (0xd9311, 0x24000, mov)];
    let bundles = [(0xd9261usize, 0x8000u32, mov), (0xd928d, 0x8000, mov), (0xda41a, 0x8000, tell), (0xddfef, 0x8000, tell)];
    let there = |p: &crate::patch::Patcher, l: &[(usize, u32, &[u8])]| l.iter().all(|(at, own, code)| p.image.get(*at..at + code.len() + 4).is_some_and(|b| b.starts_with(code) && b.ends_with(&own.to_le_bytes())));
    if !there(p, &plants) || !there(p, &bundles) {
        crate::warn!("native: the plants' room is not as expected: it stays");
        ROOM.store(1, Relaxed);
        return;
    }
    ROOM.store(more, Relaxed);
    for (at, own, code) in plants.iter().chain(bundles.iter().filter(|_| more > 2)) {
        p.image[at + code.len()..at + code.len() + 4].copy_from_slice(&(own * more).to_le_bytes());
    }
}
/// What a setting comes to. (As many plants as the square of it: the most seen on rides at 1 are 24,000, at 1.7 72,000.)
pub fn percent(r: sotc_config::settings::Reach) -> u32 {
    r.percent(sotc_config::settings::FOLIAGE)
}
/// How much the view magnifies (1 over the tangent of half its angle), as the plants' scene keeps it: which patches are in use, how far each group of
/// them reaches and where its plants thin out go by it and by nothing else.
extern "sysv64" fn zoom(by: f32, scene: u64) {
    // SAFETY: the engine's own object at the entry of its function, which does no more than this.
    unsafe { wr(scene + 0xC, by * f32::from_bits(REACH.load(Relaxed))) };
}

pub static TELL: AtomicBool = AtomicBool::new(false);
/// (`native patches again`) the next frame makes its table anew, as if a patch had come (0xdfcf0).
pub static AGAIN: AtomicBool = AtomicBool::new(false);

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
///
/// # Safety
/// `patch` is one of the engine's, alive.
unsafe fn words(patch: u64, eye: [f32; 3], zoom: f32) -> String {
    // SAFETY: as above; its model and that one's box are the engine's own pointers.
    let (model, groups, number, reach, bits) = unsafe {
        let groups = (rd::<u64>(patch + 0x70) - rd::<u64>(patch + 0x68)) / 0x530;
        (rd::<u64>(patch + 0x30), groups, rd::<u32>(patch + 0x1b8), rd::<f32>(patch + 0x40), (rd::<u32>(patch + 0x28), rd::<u16>(patch + 0x3c)))
    };
    let at = if model != 0 { unsafe { rd::<u64>(model + 0xe8) } } else { 0 };
    let far = if at != 0 {
        let b: [f32; 6] = unsafe { rd(at) };
        let d: f32 = (0..3).map(|k| (b[k] - eye[k]).max(eye[k] - b[k + 3]).max(0.0).powi(2)).sum();
        format!("{:.1} m away (box {:.0} {:.0} {:.0} to {:.0} {:.0} {:.0})", d.sqrt(), b[0], b[1], b[2], b[3], b[4], b[5])
    } else {
        "no box".into()
    };
    format!("{number:08x} {far}, reaches {:.0} m, {groups} groups, bits {:x} {:x}", reach * zoom, bits.0, bits.1)
}

/// The plants themselves, 80 bytes each; as many as are written out.
const PLANTS: (u64, u64) = (0x2C0, 80);
const MOST: u64 = 40_000;
pub static WHERE: AtomicBool = AtomicBool::new(false);
/// The camera of the newest frame and of the one that made the table last, and when that was.
static EYES: Mutex<([f32; 3], [f32; 3], f32)> = Mutex::new(([0.0; 3], [0.0; 3], 0.0));

/// The card's counters: where they are in the engine's object (buffers' descriptions), and how many words each has.
const COUNTERS: [(u64, u64); 6] = [(0xB8, 129), (0x130, 65), (0x158, 8), (0x338, 16 + 4 * 32), (0xE0, 33), (TABLE, 4)];
const TABLE: u64 = 0x68;
static SYSTEM: AtomicU64 = AtomicU64::new(0);
/// The newest frame's time (its bits, an f64's), and copies recorded and not yet handed over.
static TIME: AtomicU64 = AtomicU64::new(0);
type Copy = (f64, Vec<Buffer>);
static TAKEN: Mutex<Option<Copy>> = Mutex::new(None);
static TO: Mutex<Option<mpsc::Sender<(u64, Copy)>>> = Mutex::new(None);

/// At a frame's end: copies of its counters, recorded into `l`.
pub fn take(l: &mut Vec<Submission>) {
    let system = SYSTEM.load(Relaxed);
    if !TELL.load(Relaxed) || system == 0 {
        return;
    }
    let mut c = match core().g.commands() {
        Ok(c) => c,
        Err(_) => return,
    };
    c.buffers(Access::All, Access::CopyFrom);
    c.barriers();
    let mut out = vec![];
    for (at, words) in COUNTERS {
        // SAFETY: the engine's own object, which stays while the game runs.
        let v: [u32; 2] = unsafe { rd(if at == TABLE { rd::<u64>(system + 0x10) + at } else { system + at }) };
        let address = v[0] as u64 | (v[1] as u64 & 0xFFF) << 32;
        let (Some((b, from)), Ok(back)) = (core().space.find(address), core().g.readback_buffer(words * 4)) else { return };
        c.copy_buffer(b, from, &back, 0, words * 4);
        out.push(back);
    }
    if WHERE.swap(false, Relaxed) {
        // SAFETY: as above.
        let v: [u32; 2] = unsafe { rd(system + PLANTS.0) };
        let address = v[0] as u64 | (v[1] as u64 & 0xFFF) << 32;
        if let (Some((b, from)), Ok(back)) = (core().space.find(address), core().g.readback_buffer(MOST * PLANTS.1)) {
            c.copy_buffer(b, from, &back, 0, (MOST * PLANTS.1).min(b.size - from));
            out.push(back);
        }
    }
    c.buffers(Access::CopyTo, Access::All);
    l.push(c.finish());
    *TAKEN.lock() = Some((f64::from_bits(TIME.load(Relaxed)), out));
}

/// What `take` recorded went to the card with submission `n` (0: it didn't).
pub fn handed(n: u64) {
    let Some(copy) = TAKEN.lock().take().filter(|_| n != 0) else { return };
    let mut to = TO.lock();
    let to = to.get_or_insert_with(|| {
        let (a, b) = mpsc::channel::<(u64, Copy)>();
        std::thread::spawn(move || {
            let Some(mut f) = crate::run_dir().and_then(|d| std::fs::File::create(d.join("patches.txt")).ok()).map(std::io::BufWriter::new) else { return };
            for (n, (time, copies)) in b {
                if !core().g.wait(n) {
                    return;
                }
                // SAFETY: the card is done with them: as many words as were copied.
                let w: Vec<&[u32]> = copies.iter().zip(COUNTERS).map(|(b, c)| unsafe { std::slice::from_raw_parts(b.ptr() as *const u32, c.1 as usize) }).collect();
                let line = |l: &[u32]| l.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
                let told: Vec<u32> = (0..24).map(|g| w[3][16 + 4 * g]).collect();
                let _ = writeln!(f, "{time:.6} {} {} | {} | {} | {} | {} | {} | {}", w[0][0], w[1][0], line(w[2]), line(&w[1][1..33]), line(&w[0][1..25]), line(&told), line(&w[4][..25]), line(w[5]));
                let _ = f.flush();
                if let (Some(b), Some(d)) = (copies.get(COUNTERS.len()), crate::run_dir()) {
                    let (now, made, when) = *EYES.lock();
                    let mut t = format!("{} {} {}\n{} {} {} {when}\n", now[0], now[1], now[2], made[0], made[1], made[2]);
                    // SAFETY: the card is done with it: MOST records.
                    let p = unsafe { std::slice::from_raw_parts(b.ptr() as *const [f32; 20], MOST as usize) };
                    for r in p.iter().take(w[1][0] as usize) {
                        t += &format!("{:.2} {:.2} {:.2}\n", r[0], r[1], r[2]);
                    }
                    let _ = std::fs::write(d.join(format!("plants_{time:.1}.txt")), t);
                }
            }
        });
        a
    });
    let _ = to.send((n, copy));
}

extern "sysv64" fn choose(system: u64, frame: u64) -> u64 {
    let Some(game) = own::choose() else { return 0 };
    let again = AGAIN.swap(false, Relaxed);
    if again {
        // SAFETY: the engine's own object; the first word of its table's context is the hash of the patches it was made for.
        unsafe { wr(rd::<u64>(system + 0x10), 0u32) };
    }
    // SAFETY: the render settings of the job this function has just been given, which it and the drawing of the shadow maps after it read.
    unsafe { wr(rd::<u64>(frame + 0x48) + NUMBER_OF_MAPS, MAPS.load(Relaxed)) };
    let r = game(system, frame);
    if !TELL.load(Relaxed) {
        return r;
    }
    SYSTEM.store(system, Relaxed);
    // SAFETY: what the engine's function has just gone through: the system's list and constants, the frame's scene.
    unsafe {
        let (scene, constants): (u64, u64) = (rd(frame + 0x10), rd(system + 0x28));
        let (time, eye, zoom): (f32, [f32; 3], f32) = (rd::<f64>(scene + 0xD68) as f32, rd(constants + 0x170), rd(constants + 0xc));
        TIME.store(rd::<u64>(scene + 0xD68), Relaxed);
        {
            static MADE: Mutex<u32> = Mutex::new(0);
            let hash: u32 = rd(rd::<u64>(system + 0x10));
            let mut e = EYES.lock();
            e.0 = eye;
            if again || std::mem::replace(&mut *MADE.lock(), hash) != hash {
                (e.1, e.2) = (eye, time);
            }
        }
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
