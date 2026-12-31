//! Which level of detail the models are drawn at, and what of that changes while one rides (test runs: `native lods 1`): lines in `lods.txt` of the
//! run's folder whenever a model goes over to another level, comes in, goes out or begins to fade, with how large it is on the screen then; and
//! `native lods list`, every model there is with the sizes at which its levels change (`lodlist.txt`).
//!
//! The engine goes through all models once a frame (0x11c710, "Update InstanceDynamicData"): how large each is on the screen (its box's half
//! diagonal by its distance, in lines of a view `r_forceViewportHeightForPixelSizeCalc` lines high), the first level whose least size that still
//! has, and a share it is drawn with between two sizes below which it fades out. The card's culling of the static world reads the same numbers.
use super::patch::{base, own, rd, wr};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

own! {
    update(also): 0x11c710, fn(u64, u64, u64), update;
    statics(also): 0x19b400, fn(u64, u64, u64), statics;
}

/// The game's own fade from one level to the next, a second long (`native lods fade 1`): a byte of the render settings no name leads to (what is called `r_enableLodFadeOut` sets the one before it, which nothing
/// reads). It is never on in the release, though all of it is there: the card's program that chooses the static world's levels has a form for it (0x19b400), every material a program that draws what goes and
/// one for what comes (`depthfadeout`, `depthfadeoutinvlodfade`). On its own the switch changes nothing in our pictures (2026-12-31): how the static world is drawn here (`statics`) doesn't take both levels yet.
const FADE: u64 = 0x2EA8EE8 + 0x451;
pub fn fade(on: bool) {
    // SAFETY: the engine's settings, in its module's data.
    unsafe { wr(base() + FADE, on as u8) };
}
/// The console lets no more than 2160 lines through for the size the levels go by (`mov dword [rsp+38], 870` before the setting is made).
const MOST: u32 = 2160 * 8;
pub fn install(p: &mut crate::patch::Patcher) {
    let (at, own) = (0x85e55usize, [0xC7u8, 0x44, 0x24, 0x38, 0x70, 0x08, 0, 0]);
    if p.image.get(at..at + 8) == Some(&own[..]) {
        p.image[at + 4..at + 8].copy_from_slice(&MOST.to_le_bytes());
    } else {
        crate::warn!("native: the most lines for the levels of detail at +{at:#x} are not as expected: they stay");
    }
}

pub static TELL: AtomicBool = AtomicBool::new(false);
pub static LIST: AtomicBool = AtomicBool::new(false);
/// `LIST`, for the sections of one frame.
static LISTING: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy)]
struct Seen {
    level: i32,
    share: f32,
    frame: u64,
}
static SEEN: Mutex<Option<(u64, HashMap<u64, Seen>, Option<std::io::BufWriter<std::fs::File>>)>> = Mutex::new(None);

/// The models' names read so far (looking whether memory is there takes milliseconds).
static NAMES: Mutex<Option<HashMap<u64, String>>> = Mutex::new(None);

/// A model's name, as far as it can be read.
fn name(instance: u64) -> String {
    // SAFETY: the engine's own object.
    let model: u64 = unsafe { rd(instance + 0x40) };
    NAMES.lock().get_or_insert_with(HashMap::new).entry(model).or_insert_with(|| read_name(model)).clone()
}
fn read_name(model: u64) -> String {
    let ok = |a: u64, n: u64| a > 0x10000 && crate::mem::readable(a, n);
    // SAFETY: only what is mapped is read.
    unsafe {
        if !ok(model + 0x78, 8) {
            return String::new();
        }
        let mut at: u64 = rd(model + 0x78);
        if !ok(at, 64) {
            at = model + 0x78;
        }
        let b: [u8; 160] = if ok(at, 160) { rd(at) } else { return String::new() };
        let n = b.iter().position(|c| !(0x20..0x7f).contains(c)).unwrap_or(b.len());
        String::from_utf8_lossy(&b[..n]).into_owned()
    }
}

/// A model of the static world as its section has it for the card (`[section+18]`, 64 bytes each): how many levels, the least size of each, its
/// middle and half diagonal, and the size from which on it goes out (over `r_fadeOutInstanceOverDistance` metres).
#[repr(C)]
#[derive(Clone, Copy)]
struct Still {
    levels: u32,
    _a: [u32; 3],
    least: [f32; 4],
    middle: [f32; 3],
    half: f32,
    goes: f32,
    _b: [u32; 3],
}
/// (What of each section was seen last: its frame, and each model's level and share.)
static STILL: Mutex<Option<HashMap<u64, (u64, Vec<(i32, f32)>)>>> = Mutex::new(None);
static STILLS: Mutex<Option<std::io::BufWriter<std::fs::File>>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);

extern "sysv64" fn statics(section: u64, job: u64, area: u64) {
    if let Some(game) = own::statics() {
        game(section, job, area);
    }
    let (tell, list) = (TELL.load(Relaxed), LISTING.load(Relaxed));
    if !tell && !list {
        return;
    }
    // SAFETY: what the engine's function has just read itself: the section's data, the frame's scene, camera and settings.
    unsafe {
        let data: u64 = rd(section + 0x18);
        if data == 0 {
            return;
        }
        let (scene, view, settings): (u64, u64, u64) = (rd(job + 0x10), rd(job + 0x20), rd(job + 0x48));
        let (time, eye, tall, over): (f64, [f32; 3], f32, f32) = (rd(scene + 0xD68), rd(view + 0xB8), rd(scene + 0xD8C), rd(settings + 0x44C));
        let (first, count): (u64, u16) = (rd(data), rd(data + 0x58));
        let all = std::slice::from_raw_parts(first as *const Still, count as usize);
        let now: Vec<(i32, f32, f32, f32)> = all
            .iter()
            .map(|m| {
                let far = (0..3).map(|k| (eye[k] - m.middle[k]).powi(2)).sum::<f32>().sqrt();
                let size = m.half * tall / far;
                let level = (0..m.levels.min(4) as usize).position(|k| size >= m.least[k]).unwrap_or(m.levels as usize).min(m.levels.max(1) as usize - 1);
                let goes = m.half * tall / m.goes;
                (level as i32, if m.goes > 0.0 { 1.0 - ((far - goes) / over).clamp(0.0, 1.0) } else { 1.0 }, size, far)
            })
            .collect();
        let mut out = STILLS.lock();
        let f = out.get_or_insert_with(|| std::io::BufWriter::new(std::fs::File::create(crate::run_dir().map(|d| d.join("stills.txt")).unwrap_or_default()).expect("a file in the run's folder")));
        if list {
            for (m, n) in all.iter().zip(&now) {
                let _ = writeln!(f, "all {section:x} levels {} least {:.0} {:.0} {:.0} {:.0} goes {:.1} half {:.2} at {:.1} {:.1} {:.1} far {:.1} size {:.0} level {} share {:.2}", m.levels, m.least[0], m.least[1], m.least[2], m.least[3], m.goes, m.half, m.middle[0], m.middle[1], m.middle[2], n.3, n.2, n.0, n.1);
            }
        }
        if !tell {
            return;
        }
        let frame = FRAME.load(Relaxed);
        let mut still = STILL.lock();
        let was = still.get_or_insert_with(HashMap::new).insert(section, (frame, now.iter().map(|n| (n.0, n.1)).collect()));
        // (A section that comes in, or into sight again: how near its models are that are drawn at once.)
        let new = was.as_ref().is_none_or(|w| w.0 + 1 < frame);
        if new {
            let near = all.iter().zip(&now).filter(|(_, n)| n.1 > 0.0).map(|(_, n)| n.3).fold(f32::MAX, f32::min);
            let _ = writeln!(f, "section {time:.4} {section:x} of {count}, {} drawn, the nearest {near:.0}{}", now.iter().filter(|n| n.1 > 0.0).count(), if was.is_none() { ", new" } else { "" });
            return;
        }
        for ((m, n), w) in all.iter().zip(&now).zip(was.iter().flat_map(|w| &w.1)) {
            let what = if n.0 != w.0 && n.1 > 0.0 {
                "level"
            } else if (n.1 <= 0.0) != (w.1 <= 0.0) {
                if n.1 > 0.0 { "in" } else { "out" }
            } else {
                continue;
            };
            let _ = writeln!(f, "{what} {time:.4} {section:x} {}>{} of {} size {:.0} far {:.1} half {:.2} at {:.1} {:.1} {:.1} share {:.2} eye {:.1} {:.1} {:.1}", w.0, n.0, m.levels, n.2, n.3, m.half, m.middle[0], m.middle[1], m.middle[2], n.1, eye[0], eye[1], eye[2]);
        }
    }
}

extern "sysv64" fn update(renderer: u64, job: u64, world: u64) {
    let Some(game) = own::update() else { return };
    game(renderer, job, world);
    // (This comes first in a frame, the static world's sections after it.)
    FRAME.fetch_add(1, Relaxed);
    LISTING.store(LIST.load(Relaxed), Relaxed);
    if !TELL.load(Relaxed) && !LIST.load(Relaxed) {
        return;
    }
    // SAFETY: what the engine's function has just gone through itself.
    unsafe {
        let (scene, view): (u64, u64) = (rd(job + 0x10), rd(job + 0x20));
        let (time, eye): (f64, [f32; 3]) = (rd(scene + 0xD68), rd(view + 0xB8));
        let tall: f32 = rd(scene + 0xD8C);
        let list = LIST.swap(false, Relaxed);
        let mut all = list.then(|| crate::run_dir().and_then(|d| std::fs::File::create(d.join("lodlist.txt")).ok()).map(std::io::BufWriter::new)).flatten();
        if let Some(f) = &mut all {
            let _ = writeln!(f, "# {tall} at {eye:?}; name | levels | least sizes | fades out from, to | fades in from, to | half diagonal | distance | size | level | share | flags");
        }
        let mut seen = SEEN.lock();
        let (frame, seen, out) = seen.get_or_insert_with(|| (0, HashMap::new(), crate::run_dir().and_then(|d| std::fs::File::create(d.join("lods.txt")).ok()).map(std::io::BufWriter::new)));
        *frame += 1;
        let first = *frame == 1;
        // (Where the eye is, frame by frame, beside what changes in the static world: `tools/run/lodpath.py` flies the same way again.)
        if TELL.load(Relaxed) && let Some(f) = STILLS.lock().as_mut() {
            let _ = writeln!(f, "eye {time:.4} {:.4} {:.4} {:.4}", eye[0], eye[1], eye[2]);
        }
        let (mut g, end): (u64, u64) = rd(world + 0x1a8);
        while g < end {
            let (mut p, last): (u64, u64) = rd(g + 0x70);
            while p < last {
                let i: u64 = rd(p);
                p += 8;
                let (bounds, flags): (u64, u32) = (rd(i + 0xe8), rd(i + 0x10));
                if bounds == 0 || flags & 8 == 0 {
                    continue;
                }
                let b: [f32; 6] = rd(bounds);
                let half = (0..3).map(|k| ((b[k + 3] - b[k]) * 0.5).powi(2)).sum::<f32>().sqrt();
                let c: [f32; 3] = std::array::from_fn(|k| (b[k] + b[k + 3]) * 0.5);
                let far = (0..3).map(|k| (eye[k] - c[k]).powi(2)).sum::<f32>().sqrt();
                let (size, level, share, count): (f32, i32, f32, i16) = (rd(i + 0x120), rd(i + 0x124), rd(i + 0x12c), rd(i + 0xf8));
                let least = |k: i64| rd::<f32>(rd::<u64>(i + 0xf0) + 0x14 + 0x58 * k as u64);
                if let Some(f) = &mut all {
                    let l: Vec<String> = (0..count as i64).map(|k| format!("{:.1}", least(k))).collect();
                    let (fi, fo): ([f32; 2], [f32; 2]) = (rd(i + 0x58), rd(i + 0x60));
                    let _ = writeln!(f, "{} | {count} | {} | {:.1} {:.1} | {:.1} {:.1} | {half:.2} | {far:.1} | {size:.1} | {level} | {share:.3} | {flags:x}", name(i), l.join(" "), fo[0], fo[1], fi[0], fi[1]);
                }
                if !TELL.load(Relaxed) {
                    continue;
                }
                let was = seen.insert(i, Seen { level, share, frame: *frame });
                let mut say = |what: &str, a: String| {
                    if let (Some(f), false) = (out.as_mut(), first) {
                        let _ = writeln!(f, "{time:.4} {what} {a} size {size:.1} far {far:.1} half {half:.2} at {:.1} {:.1} {:.1} eye {:.1} {:.1} {:.1} flags {flags:x} {}", c[0], c[1], c[2], eye[0], eye[1], eye[2], name(i));
                    }
                };
                match was {
                    // (A new one, or one that wasn't there in the frame before.)
                    None => say("new", format!("{level}/{count} share {share:.2}")),
                    Some(w) if w.frame + 1 != *frame => say("again", format!("{level}/{count} share {share:.2}")),
                    Some(w) => {
                        if w.level != level {
                            say("level", format!("{}>{level}/{count} share {share:.2}", w.level));
                        }
                        if (w.share <= 0.0) != (share <= 0.0) {
                            say(if share > 0.0 { "in" } else { "out" }, format!("{level}/{count} share {:.2}>{share:.2}", w.share));
                        }
                    }
                }
            }
            g += 0xa8;
        }
        if *frame % 60 == 0 {
            let now = *frame;
            seen.retain(|_, s| s.frame + 600 > now);
            if let Some(f) = out {
                let _ = f.flush();
            }
            if let Some(f) = STILLS.lock().as_mut() {
                let _ = f.flush();
            }
        }
    }
}
