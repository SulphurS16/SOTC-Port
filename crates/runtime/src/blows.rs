//! For tests: what Wander's blows, his grip and his arrows come to, frame by frame, to hold the same presses at different frame rates against each other
//! (`pretend play`, `tools/run/blows.py`; `ENGINE.md`, "What a blow, an arrow and a grip go by").
//!
//! `blows NAME SECONDS` writes `blows_NAME.txt` into the run's folder: a row for each frame, and between them what happened in it:
//! - `way`: the sword's way since the last frame, as it is looked at for what it meets (0x6db4b0: four rays between where its two ends were and where they are): the ends
//!   now, the ends before; `touch`: it met something;
//! - `deal`: something was struck (0x6b84f0: how hard, by whom, whom, where, what kind: 0 the sword, 1 to 4 arrows, 5 the great blow while hanging);
//! - `life`: the colossus has less life than in the frame before (0x6cb1d0, once a frame for each colossus);
//! - `arrow`: where each arrow in the air is.

use crate::native::patch::{base, own, rd};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};

/// The game's one random number (0x5866c0: a register of 16 bits), set to the same at the beginning of each record, so that what goes by chance goes the same way.
const CHANCE: u64 = 0x2f11404;

own! {
    touch(also): 0x6db4b0, fn(u64, u32, u32, u64, u64, u64, u64) -> u64, touch;
    deal(also): 0x6b84f0, fn(f32, u64, u64, u64, u32) -> u64, deal;
    life(also): 0x6cb1d0, fn(u64) -> u64, life;
}

/// Health, grip and the sword's charge.
const NUMBERS: [u64; 3] = [0x3265c78, 0x3265c90, 0x3265f98];
/// The arrows in the air: the first; the next one at +0xd8, whose body at +0x90, how long it has flown +0x40, its speed +0x30, what it does +0xa0.
const ARROWS: u64 = 0x3294ce0;

struct Log {
    name: String,
    /// The game's seconds since it began, and how many it is to last.
    time: f64,
    last: f64,
    text: String,
}
static LOG: Mutex<Option<Log>> = Mutex::new(None);
static ON: AtomicBool = AtomicBool::new(false);
/// `blows raw 1`: the whole record of what he holds or stands on, each frame.
static RAW: AtomicBool = AtomicBool::new(false);
/// The colossus's life as its own step left it: where it is kept.
static LIFE: AtomicU64 = AtomicU64::new(0);

/// Who asked for chance, and how often (`SOTC_DICE=1`).
static ASKED: Mutex<std::collections::BTreeMap<u64, u32>> = Mutex::new(std::collections::BTreeMap::new());
mod dice {
    use super::*;
    own! { roll(also): 0x5866c0, fn() -> f32, roll; }
    /// (Who called stands at the top of the stack; the function takes nothing, so the first argument's register is free.)
    #[unsafe(naked)]
    extern "sysv64" fn roll() -> f32 {
        core::arch::naked_asm!("mov rdi, [rsp]", "jmp {}", sym rolled)
    }
    extern "sysv64" fn rolled(from: u64) -> f32 {
        if ON.load(Relaxed) {
            *ASKED.lock().entry(from.wrapping_sub(base())).or_insert(0) += 1;
        }
        own::roll().map_or(0.0, |f| f())
    }
}

pub fn install(p: &mut crate::patch::Patcher) {
    crate::native::patch::install(p, &table());
    if std::env::var("SOTC_DICE").is_ok_and(|v| v == "1") {
        crate::native::patch::install(p, &dice::table());
    }
}

pub fn on() -> bool {
    ON.load(Relaxed)
}

fn say(l: String) {
    if let Some(g) = LOG.lock().as_mut() {
        g.text += &l;
        g.text.push('\n');
    }
}

/// Where a contact is, and what is marked there.
unsafe fn place(contact: u64) -> ([f32; 4], u64) {
    // SAFETY: the game's own functions for a contact of its own, on the thread that has it.
    unsafe {
        let at: extern "sysv64" fn(*mut [f32; 4], u64) = std::mem::transmute(base() + 0x5f5b70);
        let marks: extern "sysv64" fn(u64) -> u64 = std::mem::transmute(base() + 0x615720);
        let mut p = [0.0; 4];
        at(&mut p, contact);
        (p, marks(contact))
    }
}

extern "sysv64" fn touch(contact: u64, a: u32, b: u32, shapes: u64, who: u64, wanted: u64, with: u64) -> u64 {
    let Some(f) = own::touch() else { return 0 };
    let r = f(contact, a, b, shapes, who, wanted, with);
    if ON.load(Relaxed) {
        // SAFETY: the character's points as the function itself asks for them (0x616470 now, 0x6166c0 in the frame before).
        unsafe {
            let find: extern "sysv64" fn(u64) -> u64 = std::mem::transmute(base() + 0x611510);
            let now: extern "sysv64" fn(*mut [f32; 4], u64, u32) -> u64 = std::mem::transmute(base() + 0x616470);
            let before: extern "sysv64" fn(*mut [f32; 4], u64, u32) -> u64 = std::mem::transmute(base() + 0x6166c0);
            let (c, mut p) = (find(who), [[0.0f32; 4]; 4]);
            let there = now(&mut p[0], c, a) as u8 != 0;
            (now(&mut p[1], c, b), before(&mut p[2], c, a), before(&mut p[3], c, b));
            let l: Vec<String> = p.iter().map(|p| format!("{:.4} {:.4} {:.4}", -p[0], p[1], p[2])).collect();
            // (1 while a blow on foot may strike: from one event of its motion to another, 0x715a40 and 0x715a70.)
            let state: extern "sysv64" fn(u64) -> u64 = std::mem::transmute(base() + 0x746d50);
            say(format!("way {} {} {}", l.join(" "), if there { "there" } else { "not there" }, rd::<u32>(state(who) + 0xc0)));
        }
    }
    if ON.load(Relaxed) && r as u8 != 0 && contact != 0 {
        // SAFETY: a contact the function just filled in.
        let (p, m) = unsafe { place(contact) };
        say(format!("touch {:.4} {:.4} {:.4} {m:#018x}", -p[0], p[1], p[2]));
    }
    r
}

extern "sysv64" fn deal(how: f32, from: u64, to: u64, contact: u64, kind: u32) -> u64 {
    if ON.load(Relaxed) && contact != 0 {
        // SAFETY: a contact of the caller's.
        let (p, m) = unsafe { place(contact) };
        // SAFETY: the charge, a number of the game's.
        let charge: f32 = unsafe { rd(base() + NUMBERS[2]) };
        say(format!("deal kind {} how {how} from {from:#x} to {to:#x} at {:.4} {:.4} {:.4} {m:#018x} charge {charge:.3}", kind as i32, -p[0], p[1], p[2]));
    }
    own::deal().map_or(0, |f| f(how, from, to, contact, kind))
}

extern "sysv64" fn life(work: u64) -> u64 {
    LIFE.store(work, Relaxed);
    let on = ON.load(Relaxed);
    // SAFETY: the colossus's own record, as the function has it: most at +0x4c, now at +0x50.
    let before: f32 = if on { unsafe { rd(work + 0x50) } } else { 0.0 };
    let r = own::life().map_or(0, |f| f(work));
    if on {
        // SAFETY: as above.
        let now: f32 = unsafe { rd(work + 0x50) };
        if now != before {
            say(format!("life {before:.4} {now:.4}"));
        }
    }
    r
}

/// The ray that `blows ray` is for: from, to (console).
static RAY: Mutex<[f32; 6]> = Mutex::new([0.0; 6]);

/// On the game's own thread: what a ray meets first, as the sword's way is looked at (0x5aeeb0 with the shapes and the choice the sword has).
extern "sysv64" fn ray() -> u64 {
    let r = *RAY.lock();
    let (from, to) = ([-r[0], r[1], r[2], 1.0f32], [-r[3], r[4], r[5], 1.0f32]);
    // (A contact of the game's: 0x40 bytes and more.)
    let mut contact = [0u64; 32];
    // SAFETY: the game's function as 0x6db4b0 calls it, on its own thread.
    unsafe {
        let look: extern "sysv64" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64 = std::mem::transmute(base() + 0x5aeeb0);
        let shapes = rd::<u64>(base() + 0x15fe570) + 0x128;
        let c = contact.as_mut_ptr() as u64;
        if look(c, from.as_ptr() as u64, to.as_ptr() as u64, shapes, 0, 0, 0, base() + 0x71f2a0, 0) as u8 == 0 {
            crate::info!("blows: ray {r:?} meets nothing");
            return 0;
        }
        let (p, m) = place(c);
        let far = (0..3).map(|i| (p[i] - from[i]).powi(2)).sum::<f32>().sqrt();
        crate::info!("blows: ray {r:?} meets {:.4} {:.4} {:.4} after {far:.4} m, marks {m:#018x}", -p[0], p[1], p[2]);
    }
    1
}

/// `blows NAME SECONDS`; `blows off` ends one early; `blows ray X Y Z X Y Z`: what lies between two places.
pub fn command(p: &[&str]) -> Result<(), String> {
    match p {
        ["ray", l @ ..] if l.len() == 6 => {
            for (v, l) in RAY.lock().iter_mut().zip(l) {
                *v = l.parse().map_err(|_| "blows ray X Y Z X Y Z")?;
            }
            crate::exception::request_call(base() + 0x79ec10, ray as *const () as u64, &[], base())
        }
        ["off"] => {
            finish();
            Ok(())
        }
        ["raw", v] => {
            RAW.store(*v != "0", Relaxed);
            Ok(())
        }
        // Wander let go so far over the colossus's middle, to its side and ahead, where it is at this moment.
        ["over", l @ ..] if l.len() == 3 => {
            let Some(c) = crate::bytime::colossus() else { return Err("no colossus".into()) };
            let l: Vec<f32> = l.iter().filter_map(|v| v.parse().ok()).collect();
            let [up, side, ahead] = l[..] else { return Err("blows over UP SIDE AHEAD".into()) };
            crate::command(&format!("con setPlayerPos {:.3} {:.3} {:.3} 0 0 0", -c[0] + side, c[1] + up, c[2] + ahead));
            Ok(())
        }
        // The camera turned there by as much of the mouse's motion as it takes (0.04 degrees a count, at the usual sensitivity).
        ["look", yaw, pitch] => {
            let (Ok(yaw), Ok(pitch)) = (yaw.parse::<f32>(), pitch.parse::<f32>()) else { return Err("blows look YAW PITCH".into()) };
            let (from, to) = (crate::native::camera::place(), crate::native::camera::ahead(1.0, 0.0));
            let look = [0, 1, 2].map(|i| to[i] - from[i]);
            let off = (yaw - (-look[0]).atan2(look[2]).to_degrees() + 540.0).rem_euclid(360.0) - 180.0;
            let up = pitch - look[1].clamp(-1.0, 1.0).asin().to_degrees();
            crate::window::inject_mouse((off / 0.04) as i64, (-up / 0.04) as i64, 0);
            Ok(())
        }
        [name, s] => {
            finish();
            let last = s.parse().map_err(|_| "blows NAME SECONDS")?;
            *LOG.lock() = Some(Log { name: name.to_string(), time: 0.0, last, text: String::new() });
            LIFE.store(0, Relaxed);
            ASKED.lock().clear();
            // SAFETY: the game's register.
            unsafe { crate::native::patch::wr(base() + CHANCE, 0xACE1u16) };
            ON.store(true, Relaxed);
            Ok(())
        }
        _ => Err("blows NAME SECONDS, blows off, blows look YAW PITCH, blows ray X Y Z X Y Z".into()),
    }
}

fn finish() {
    ON.store(false, Relaxed);
    let Some(mut g) = LOG.lock().take() else { return };
    for (from, n) in std::mem::take(&mut *ASKED.lock()) {
        g.text += &format!("dice {from:#x} {n}\n");
    }
    if let Some(d) = crate::run_dir() {
        let _ = std::fs::write(d.join(format!("blows_{}.txt", g.name)), &g.text);
    }
    crate::info!("blows: {} done after {:.2} s of the game's time", g.name, g.time);
}

/// At the end of each frame. A row: `frame`, the time, Wander's place (console), the motion he is in and how far, health, grip, charge, the colossus's life and place, the speed of what he holds or stands on
/// and how hard it is moved (as the port has it, and as the game had it: `jolts`), where the camera looks (from the console's z towards its x, and up) and where it is.
pub fn frame(wander: u64, colossus: u64) {
    let b = base();
    let mut row = String::from("frame");
    let time = {
        let mut g = LOG.lock();
        let Some(l) = g.as_mut() else { return };
        l.time += crate::bytime::last_step() as f64;
        l.time
    };
    row += &format!(" {time:.5}");
    // SAFETY: entities the caller found alive in the game's table: their places at +0x130, a character's part at +0x120 with its motion at +0x260 and the motion's time at +0x274.
    unsafe {
        let at = |e: u64| if e == 0 { [f32::NAN; 3] } else { rd::<[f32; 3]>(e + 0x130) };
        let w = at(wander);
        row += &format!(" {:.4} {:.4} {:.4}", -w[0], w[1], w[2]);
        let (motion, into) = if wander == 0 { (0, 0.0) } else { (rd::<u64>(wander + 0x120 + 0x260), rd::<f32>(wander + 0x120 + 0x274)) };
        row += &format!(" {:#x} {into:.3}", motion.saturating_sub(b));
        // (For what else happens at that moment, by the log's own clock.)
        static WAS: AtomicU64 = AtomicU64::new(0);
        if WAS.swap(motion, Relaxed) != motion {
            crate::info!("blows: he does {:#x} from {time:.3} s on", motion.saturating_sub(b));
        }
        for n in NUMBERS {
            row += &format!(" {:.3}", rd::<f32>(b + n));
        }
        let k = LIFE.load(Relaxed);
        row += &format!(" {:.3}", if k == 0 { f32::NAN } else { rd::<f32>(k + 0x50) });
        let c = at(colossus);
        row += &format!(" {:.4} {:.4} {:.4}", -c[0], c[1], c[2]);
        // What he holds or stands on, as the movement code works it out (0x6497d0; the character's +0x220): how fast it goes, how hard it is moved; where the camera looks.
        let s = if wander == 0 { 0 } else { rd::<u64>(wander + 0x120 + 0x220) };
        let long = |a: u64| rd::<[f32; 3]>(a).iter().map(|v| v * v).sum::<f32>().sqrt();
        row += &if s == 0 { " nan nan".into() } else { format!(" {:.4} {:.4}", long(s), long(s + 0x30)) };
        let (from, to) = (crate::native::camera::place(), crate::native::camera::ahead(1.0, 0.0));
        let look = [0, 1, 2].map(|i| to[i] - from[i]);
        row += &format!(" {:.4}", f32::from_bits(crate::jolts::GAMES.load(Relaxed)));
        row += &format!(" {:.3} {:.3}", (-look[0]).atan2(look[2]).to_degrees(), look[1].clamp(-1.0, 1.0).asin().to_degrees());
        row += &format!(" {:.4} {:.4} {:.4}", from[0], from[1], from[2]);
        say(row);
        if RAW.load(Relaxed) && s != 0 {
            let l: Vec<String> = (0..34).map(|i| format!("{:.5}", rd::<f32>(s + i * 4))).collect();
            say(format!("under {}", l.join(" ")));
        }
        let mut a = rd::<u64>(b + ARROWS);
        for _ in 0..16 {
            if a == 0 || !crate::mem::is_guest(a, 0xe0) {
                break;
            }
            let body = rd::<u64>(a + 0x90);
            if body != 0 && crate::mem::is_guest(body, 0x140) && rd::<u16>(a + 0xa0) == 0 {
                // (Where such a thing is: 0x660fc0 finds its part for moving, which knows where its place is kept.)
                let part: extern "sysv64" fn(u64) -> u64 = std::mem::transmute(b + 0x660fc0);
                let own = rd::<u64>(part(body) + 0x150);
                let p = if own != 0 && crate::mem::is_guest(own, 12) { rd::<[f32; 3]>(own) } else { [f32::NAN; 3] };
                let v = rd::<[f32; 3]>(a + 0x30);
                say(format!("arrow {a:#x} {:.4} {:.4} {:.4} flown {:.4} speed {:.3} {:.3} {:.3} for {:.4} x {:.4}", -p[0], p[1], p[2], rd::<f32>(a + 0x40), -v[0], v[1], v[2], rd::<f32>(a + 0x44), rd::<f32>(a + 0xb0)));
            }
            a = rd(a + 0xd8);
        }
    }
    if time >= LOG.lock().as_ref().map_or(0.0, |l| l.last) {
        finish();
    }
}
