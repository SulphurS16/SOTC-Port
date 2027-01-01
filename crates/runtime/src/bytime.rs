//! What the game does by the frame instead of by time, and what finds it.
//!
//! The game steps by the measured length of the last frame (0x25ccc0, called by `GameCoreLoop::GameLoop` once a frame: the
//! clock's difference plus what the last step left, at most `gameMaxDeltaTime`), so most of it keeps its pace at any rate.
//! What doesn't goes faster the more frames there are. To find it, the game can be told that its frames last exactly 1/n s,
//! whatever they take (`PRETEND`, `SOTC_PRETEND=n`, control command `pretend n`): the same scene then plays by the game's own
//! clock at 30 and at 240 frames a second, and whatever differs goes by the frame.

use std::sync::atomic::{AtomicU32, Ordering::*};

crate::native::patch::own! {
    input_sample(also): 0x57bd20, fn(u32), input_sample;
    wait_frames(also): 0x7472f0, fn(i32), wait_frames;
    anim_entity(also): 0x6978a0, fn(u64), anim_entity;
    effects(also): 0x6974b0, fn(f32, f32, u64, u64, u64), effects;
    menu_stop: 0x55ef20, fn(u64, u64), menu_stop;
    wet_part(also): 0x4f6f40, fn(f32, u64, u64, u64, u64), wet_part;
}

/// Menus that stop the game by themselves (the settings above the main menu, the image gallery) say "stop" and "go on" in messages that only scripts with a menu open take. Left lying,
/// they were taken in the middle of the loading after a colossus's end, and "go on" started the clocks the game itself was holding: it counts on them standing still there, lets go of the
/// motion Wander is in, and crashed (`ENGINE.md`, "The clocks", "When a motion is let go of"). So the clocks go on only if the game doesn't hold them.
extern "sysv64" fn menu_stop(_hooks: u64, stop: u64) {
    use crate::native::patch::{base, rd, wr};
    let b = base();
    // SAFETY: a word of the message; the game's bits for its own stops (`0x7cdf30`), the world's flag they set (`0x255ab0`).
    unsafe {
        let held = rd::<u32>(b + 0x325_deb8) & 0x7fff_ffff != 0;
        wr(rd::<u64>(b + 0x2df_ce68) + 0x2659, (rd::<u8>(stop) != 0 || held) as u8);
    }
}

/// How wet Wander, Agro and others are is kept in a picture of 256 steps each. The game changes it only every ninth frame (its count at +0xe8), taking off a quarter of that one frame's
/// step (0x4f6f40; the characters' clock goes at 0.9), and what water puts on is that step times the water's own speed (0x198bb0). At 30 and 60 frames a second the first is 1.9 and 0.96 of
/// the picture's steps, taken as 2 and 1: 0.0261 a second either way, dry after 34 s. Up to 114 frames a second it still counts as a whole one, so more often: dry in 18 s at 110. Above that
/// it is less than half of one, and once wet he stayed wet for good (run 20261226-054711). So both go by time: every 9/60 s, with the step of 60 frames a second.
/// (Two ask in every frame for the same one, each for its own parts of the picture, and share the count, so that each part has its turn every ninth frame: when it is his turn, it is for
/// the whole frame.)
extern "sysv64" fn wet_part(step: f32, whose: u64, from: u64, to: u64, place: u64) {
    /// For each of them: the frame he was last asked in, how long since his last turn then, whether it was his turn.
    static SINCE: parking_lot::Mutex<Vec<(u64, u32, f32, bool)>> = parking_lot::Mutex::new(Vec::new());
    const TURN: f32 = 9.0 / 60.0;
    // (The frame's own step: nine frames are nine frames, however fast the characters' clock goes.)
    let (now, frame) = (FRAMES.load(Relaxed), last_step());
    let due = {
        let mut l = SINCE.lock();
        let k = l.iter().position(|e| e.0 == whose).unwrap_or_else(|| {
            if l.len() >= 64 {
                l.remove(0);
            }
            l.push((whose, now.wrapping_sub(1), 0.0, false));
            l.len() - 1
        });
        let e = &mut l[k];
        if e.1 != now {
            (e.1, e.2) = (now, e.2 + frame);
            e.3 = e.2 > TURN - 1e-4;
            if e.3 {
                e.2 = (e.2 - TURN).min(TURN);
            }
        }
        e.3
    };
    // SAFETY: the game's own count of frames until its turn: 8 is "now".
    unsafe { crate::native::patch::wr(whose + 0xe8, if due { 8i32 } else { 0 }) };
    if let Some(f) = own::wet_part() {
        f(if frame > 0.0 { step / frame / 60.0 } else { step }, whose, from, to, place);
    }
}
/// The old game's 60 turns a second (2027-01-01). The PS2's game hung on an interrupt, and what is left of it still does: where its streams stand (by that, not by the sound itself, a piece of music, a hint or a colossus's introduction
/// counts as over: 0xb21e00, 0x6b2b70), how they fade (0x6b27d0), and the time played that goes into a save (`+0x2f29710`). A task (`vScheduler`, 0x579230) stands in for the interrupt: each frame adds its step to what is owed (`OWED`, by 0x7ce6c0), and
/// every turn takes 1/60 s off. But one turn a frame it takes anyway, owed or not: 60 a second at up to 60 frames a second, above that as many as there are frames. At 120 every such piece was over in half its time: Dormin's words broken off in the
/// middle, the last stomp of an introduction missing (issue 13). Here the jump over the taking off goes over the whole turn, but for its last step: that wakes those who wait for the frame, the game's own update among them.
const TURNS_OF_60: [usize; 2] = [0x579288, 0x578de8];
/// What is owed, in seconds.
const OWED: u64 = 0x2f2_9728;
/// At the end of each frame: where nobody adds to what is owed (before the game's update runs for the first time), the turns go by the clock.
fn turns_frame() {
    use crate::native::patch::{base, rd, wr};
    static WAS: parking_lot::Mutex<(u32, Option<std::time::Instant>)> = parking_lot::Mutex::new((0, None));
    if base() == 0 || TURNS_OF_60_IN.load(Relaxed) == 0 {
        return;
    }
    // SAFETY: a number of the game's.
    let owed: f32 = unsafe { rd(base() + OWED) };
    let mut w = WAS.lock();
    if owed > 0.0 || owed.to_bits() != w.0 || w.1.is_none() {
        *w = (owed.to_bits(), Some(std::time::Instant::now()));
    } else if w.1.is_some_and(|t| t.elapsed().as_secs_f32() > 1.0 / 60.0) {
        unsafe { wr(base() + OWED, 1e-6f32) };
        w.1 = None;
    }
}
static TURNS_OF_60_IN: AtomicU32 = AtomicU32::new(0);

/// The game's frames so far.
static FRAMES: AtomicU32 = AtomicU32::new(0);

/// `mouse turns N DX`: so many counts of the mouse in every N-th frame.
static MOUSE_TURNS: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
pub fn mouse_turns(n: u32, dx: i32) {
    MOUSE_TURNS[1].store(dx as u32, Relaxed);
    MOUSE_TURNS[0].store(n, Relaxed);
}
/// Where the pass that puts the water on reads the scene's step (`vmovss xmm0, [rax+0xd50]`): 1/60 s instead.
const WET_STEP: (usize, [u8; 8]) = (0x198c1e, [0xC5, 0xFA, 0x10, 0x80, 0x50, 0x0D, 0, 0]);

/// How wet Wander and Agro are, by the card's own answers to the game (0x79f3a0; scene +0xf38, `WAITS.md` 3.1): control command `wet SECONDS`, a line every half second of the game's
/// time. (The time to go, since when, until the next line.)
static WET: parking_lot::Mutex<(f32, f32, f32)> = parking_lot::Mutex::new((0.0, 0.0, 0.0));
pub fn wet(seconds: f32) {
    *WET.lock() = (seconds, 0.0, 0.0);
}
fn wet_frame() {
    use crate::native::patch::{base, rd};
    let mut w = WET.lock();
    if w.0 <= 0.0 {
        return;
    }
    let step = last_step();
    w.0 -= step;
    w.1 += step;
    w.2 -= step;
    if w.2 > 0.0 {
        return;
    }
    w.2 += 0.5;
    let b = base();
    // SAFETY: the game's scenes, read as its own main thread does in every frame.
    unsafe {
        let scenes: u64 = rd(b + 0x2ed_f140);
        let s = rd::<u64>(scenes + 0x10) + (rd::<i32>(scenes + 8) + 4 & 7) as u64 * 0x11b0;
        let (mut e, end): (u64, u64) = (rd(s + 0xf38), rd(s + 0xf40));
        let mut said = [f32::NAN; 2];
        while e < end {
            let who: u32 = rd(e);
            for (k, name) in [0x325_a408u64, 0x325_a418].into_iter().enumerate() {
                if rd::<u32>(e + 4) == 0 && who == rd(b + name) {
                    said[k] = rd(rd::<u64>(e + 8) + 8);
                }
            }
            e += 0x10;
        }
        crate::info!("wet: {:.2} s: Wander {:.5}, Agro {:.5}", w.1, said[0], said[1]);
    }
}

/// `clocks watch`: said whenever one of the speeds has changed.
static WATCHED: AtomicU32 = AtomicU32::new(0);

/// The game's seven clocks (control command `clocks [watch]`): how fast each goes, how long its last step was, and who changes its speed in which order: a stop is one of these
/// changes, and the last one counts (`ENGINE.md`, "The clocks").
pub fn clocks(p: Option<&str>) -> Result<(), String> {
    if p == Some("watch") {
        WATCHED.store(1, Relaxed);
        return Ok(());
    }
    use crate::native::patch::{base, rd};
    let b = base();
    // SAFETY: the game's world, once it is there: its scene, the scene's clocks (0x493430, 0x7ce6c0), their speeds at +0, steps at +0x40, the list of changes at +0x20 (0x261230).
    unsafe {
        let world: u64 = rd(b + 0x2df_ce68);
        if world == 0 {
            return Err("clocks: no world yet".into());
        }
        let scene: u64 = rd(rd::<u64>(world + 0x2668) + 8);
        let t: u64 = rd(scene + 0x20_54e8);
        if p == Some("changed") {
            let now = (0..7).fold(1u32, |h, i| (h ^ rd::<u32>(t + i * 4)).wrapping_mul(0x0100_0193)) | 1;
            if WATCHED.swap(now, Relaxed) == now {
                return Ok(());
            }
        }
        let seven = |a: u64| (0..7).map(|i| format!("{:.5}", rd::<f32>(a + i * 4))).collect::<Vec<_>>().join(" ");
        let (stop, wants): (u32, u32) = (rd(b + 0x325_deb8), rd(b + 0x325_debc));
        let (flag, other): (u8, u32) = (rd(world + 0x2659), rd(world + 0x265c));
        crate::info!("clocks: speeds {}; steps {}; stopped by {stop:#x} (from the next frame {wants:#x}), the engine told {flag}, {other}", seven(t), seven(t + 0x40));
        let (mut p, end): (u64, u64) = (rd(t + 0x20), rd(t + 0x28));
        while p < end {
            let (which, by): (u32, u64) = (rd(p), rd(p + 8));
            let how = ["set to", "times", "at most", "at least"].get(rd::<u32>(by) as usize).copied().unwrap_or("?");
            crate::info!("clocks: {which} {how} {} by {}", rd::<f32>(by + 4), crate::loader::describe_addr(by));
            p += 16;
        }
    }
    Ok(())
}

/// A task of the game's that waits n frames (0x7472f0: yields to the scheduler n times) waits as long as n frames last at 60 a second
/// (`SOTC_FRAME_WAITS`, 60; 0: n frames, as the game does). 58 of its 64 callers wait one frame (loops that run once a frame: left as they
/// are); the others are steps of scripted sequences: the event demos' manager starts a fade of 0.4 s and goes on after 20 frames (0x836560),
/// others wait 30 and 50 frames (0x7e9ca0, 0x7df1c0, 0x7df2e0), two a number they work out (0x6e9ed0, 0x7524c0). At 210 frames a second 20
/// frames are a tenth of a second. The task yields a frame at a time until the game's time has gone on by n/60 s.
extern "sysv64" fn wait_frames(n: i32) {
    let Some(f) = own::wait_frames() else { return };
    let hz = crate::tune::get(crate::tune::FRAME_WAITS);
    if n <= 1 || hz <= 0 {
        return f(n);
    }
    let want = n as f32 / hz as f32 - 1e-4;
    let (mut t, mut k) = (0.0f32, 0);
    while t < want && k < n * 40 {
        f(1);
        let step = f32::from_bits(TAKEN.load(Relaxed));
        t += if step > 0.0 { step } else { 1.0 / hz as f32 };
        k += 1;
    }
}

/// A cutscene in several parts has gone over to the next, and lets the old one's data go six turns later (0x7c5200: `demo_common`; its call at `PART_OVER` of the function that asks for
/// that). At sixty frames a second those are a tenth of a second for whoever is late in going over; at 250 they were 24 ms. Above sixty a tenth of a second more passes.
extern "sysv64" fn part_over(table: u64, part: i32, status: u64) {
    if last_step() < 0.0165 {
        wait_frames(6);
    }
    // SAFETY: the game's own function, called as it calls it there.
    unsafe { std::mem::transmute::<u64, extern "sysv64" fn(u64, i32, u64)>(crate::native::patch::base() + LET_GO as u64)(table, part, status) }
}
const PART_OVER: u32 = 0x7c57ae;
const LET_GO: u32 = 0x6af9b0;

/// The step the game took last, as `f32` bits (written by the frame step's detour).
static TAKEN: AtomicU32 = AtomicU32::new(0);
/// The step the game took last, in seconds (0 before its first frame).
pub fn last_step() -> f32 {
    f32::from_bits(TAKEN.load(Relaxed))
}

/// The pads as the game sees them, sampled 60 times a second of the game's (`SOTC_INPUT_HZ`, 60; 0: once a frame, as the game does).
///
/// The main thread's sampler (0x57bd20) puts one sample a frame into a ring of 30; the game update rebuilds its pad table from the
/// samples waiting (0x688e40: held, pressed, released, and per button how many samples it has been held), and the player's input
/// turns those counts into seconds at 1/60 s a sample (0x6303ec and eight more in 0x62f0f0). At 30 frames a second a tap counted half
/// its length, at 210 three and a half times: the same short taps of cross on Agro threw Wander off at 30, spurred her to a gallop at 60
/// and did next to nothing at 210 (runs 20261220-233755, -234247). Here the game's sampler runs as often as 1/60 s of the game's time has
/// passed: twice a frame at 30, in two frames of seven at 210. A frame without a new sample leaves what is held as it is and
/// shows no new presses or releases (0x688e40 does nothing without samples).
extern "sysv64" fn input_sample(pad: u32) {
    static OWED: AtomicU32 = AtomicU32::new(0);
    let Some(f) = own::input_sample() else { return };
    let hz = crate::tune::get(crate::tune::INPUT_HZ);
    let step = f32::from_bits(TAKEN.load(Relaxed));
    if hz <= 0 || !(step > 0.0) {
        SAMPLES.fetch_add(1, Relaxed);
        return f(pad);
    }
    let owed = f32::from_bits(OWED.load(Relaxed)) + step * hz as f32;
    let n = (owed.floor() as u32).min(8);
    OWED.store((owed - n as f32).clamp(0.0, 1.0).to_bits(), Relaxed);
    for _ in 0..n {
        SAMPLES.fetch_add(1, Relaxed);
        f(pad);
    }
}

/// The game's samples of the pads so far (`input_sample`).
static SAMPLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A clock for presses made up by the port (the menu pointer's): the game's samples of the pads, or the frames where they aren't
/// counted. A press held two frames could fall between two samples at high rates and be lost.
pub fn samples() -> u64 {
    match SAMPLES.load(Relaxed) {
        0 => crate::picture::FRAMES.load(Relaxed),
        n => n,
    }
}

/// What the game takes for the length of a frame (`DAT_02eee7b0`): the display's interval at its flip rate, 1/60 s in its
/// 60 fps and unlocked modes. `GameCoreLoop::GameLoop` sets it before each frame step; after the step the physics manager
/// is started with it (0x25bb30 -> `PhysicsManager::StartSimulation` 0xa3f140: rigid bodies, ragdolls, APEX cloth), the game's
/// list of countdowns is counted down by it (0x277c30, from 0x25d8b0) and the developers' automation (0x3c0df0). On the
/// console the frame rate was held to that interval; at other rates all of these went faster or slower than the game: Wander's
/// cloak fluttered 2.3 to 2.8 times as much at 210 frames a second as at 30, also with the wind held steady (runs
/// 20261220-220357 to -222410), APEX handed 1/60 s each frame whatever the frame took (run -222551).
const NOMINAL: u64 = 0x2eee7b0;
/// The most it is given (`PHYSICS_STEP`): the console's longest, its 30 fps mode's.
static LONGEST: AtomicU32 = AtomicU32::new(0);
/// A camera blend (its value at main+0x2dca478, its end at +0x2dca47c) that the gameplay step raises once a frame by 1/30 (0x5c7500,
/// from 0x7b9610 <- 0x5c7400 <- 0x79ec10; the add at 0x5c751b reads the constant at 0x1266338, used nowhere else): seven times as fast
/// at 210 frames a second. The add reads a slot of ours instead, which the frame step fills with its step: 1/30 at 30 frames a second.
const RAMP: (u32, u32, u64) = (0x5c751b, 0x5c7523, 0x1266338);
static RAMP_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The game's address of `NOMINAL`, once known.
static NOMINAL_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The step the game is told, as the bits of an `f32` in seconds (0: the measured one).
pub static PRETEND: AtomicU32 = AtomicU32::new(0);

/// Where the frame step stores the step it worked out, after the limit (`vmovss [rbx+0x2C], xmm2`; [rbx+0x28] holds it too):
/// xmm2 and both places get the pretended step instead.
const STEP: (u64, &[u8]) = (0x25ce37, &[0xC5, 0xFA, 0x11, 0x53, 0x2C]);

/// The game's job workers: one for each bit of a processor mask its start hands the job system (0x1e: four, on processors 1 to 4;
/// both ways of starting, 0x2551ee and 0x255631). Its table has room for six (0x40 + 0x90 a worker up to the count at +0x3a0; the
/// idle code clears six slots at +0xd88); the mask only names threads here, which run where the system puts them.
pub fn workers(p: &mut crate::patch::Patcher) {
    // (Four, the game's own, unless asked: with six, two long tours of the colossi stuck on the loading screen of the fifteenth,
    // the loading thread waiting on the job system again and again with the workers idle (runs 20261221-041359, -055118); the
    // one with four went through. Not measured to be faster either.)
    let n = match crate::tune::get(crate::tune::JOB_WORKERS) {
        n if n > 0 => n,
        _ => 4,
    };
    let n = n.clamp(1, 6) as u32;
    let mask = ((1u32 << n) - 1) << 1;
    for at in [0x2551ee + 2, 0x255631 + 2] {
        let w = &mut p.image[at..at + 8];
        if w != [0x1E, 0, 0, 0, 0xFE, 0xFF, 0xFF, 0xFF] {
            crate::warn!("job workers: +{at:#x} isn't the game's mask; left as it is");
            return;
        }
        w[0] = mask as u8;
    }
    crate::info!("job workers: {n} (mask {mask:#x})");
}

/// The frame step's quantization (2026-12-21; 0x25ccc0, `je` at 0x25cd7a). Behind a console variable of the game loop's (a flag at
/// +0x28c8 of its settings, on), the step is made a whole multiple of a granule, the nominal step (`NOMINAL`, 1/60 s) times a
/// factor: 1/120 s; what is left over is carried to later frames. On the console, at a steady 30 or 60 frames a second, that only
/// evens out the pacing. Above 120 frames a second it makes the step 0 on some frames and 1/120 s on others: at 200 frames a
/// second every other frame has no step at all. Everything the game moves by its step then moves at most 120 times a second (on a
/// faster display it judders), and the characters' updates, which run only on frames with a step (0x61ab00 sets the flag
/// +0xf9c of the character's part when they did), stand still on the others while the AI that runs every frame reads them as
/// stuck: Agro started to walk, stopped at once, and tried again about once a second at 144 frames a second and above, never at
/// 120 or below (runs 20261221-182910 to -200500; her position moved on 120 frames a second at 150 and 200, on each at 90). The
/// jump is made unconditional: each frame gets its real step. `SOTC_STEP_QUANTUM=1` keeps the game's own.
const QUANTIZE: (usize, [u8; 2]) = (0x25cd7a, [0x74, 0x7C]);

pub fn install(p: &mut crate::patch::Patcher) {
    // (A crash's mend: before anything a test switch may skip.)
    if crate::tune::get(crate::tune::FREE_HZ) > 0 {
        match p.detour(FLUSH.0, FLUSH.1, flush_code) {
            Ok(_) => {
                flush_watch();
                crate::info!("by time: memory let go waits as at {} frames a second (+{:#x})", crate::tune::get(crate::tune::FREE_HZ), FLUSH.0)
            }
            Err(e) => crate::warn!("by time: the deferred deleter not detoured: {e}"),
        }
    }
    if crate::tune::get(crate::tune::STEP_QUANTUM) == 0 {
        let at = QUANTIZE.0;
        if p.image.get(at..at + 2) == Some(&QUANTIZE.1[..]) {
            p.image[at] = 0xEB;
            crate::info!("by time: the frame step isn't quantized to 1/120 s (+{at:#x})");
        } else {
            crate::warn!("by time: +{at:#x} isn't the frame step's quantization; left as it is");
        }
    }
    if crate::tune::get(crate::tune::FRAME_WAITS) > 0 {
        for at in TURNS_OF_60 {
            if p.image.get(at..at + 2) == Some(&[0x76, 0x0C][..]) {
                p.image[at + 1] = 0x48;
                TURNS_OF_60_IN.store(1, Relaxed);
            } else {
                crate::warn!("by time: +{at:#x} isn't the old game's interrupt; music and hints end too early above 60 frames a second");
            }
        }
    }
    let n = crate::tune::get(crate::tune::PRETEND);
    if n < 0 {
        return crate::info!("by time: the frame step left as it is (SOTC_PRETEND={n})");
    }
    if n > 0 {
        pretend(n as u32);
    }
    crate::native::patch::install(p, &table());
    let at = WET_STEP.0;
    if p.image.get(at..at + 8) == Some(&WET_STEP.1[..]) && crate::tune::get(crate::tune::FRAME_WAITS) > 0 {
        if let Some(slot) = p.alloc_data(&(1.0f32 / 60.0).to_le_bytes()) {
            let away = (slot as i64 - (p.base + at as u64 + 8) as i64) as i32;
            p.image[at + 3] = 0x05; // (the same, from an address told by its distance)
            p.image[at + 4..at + 8].copy_from_slice(&away.to_le_bytes());
        }
    } else {
        crate::warn!("by time: +{at:#x} is not as expected: water wets by frames");
    }
    if let Err(e) = crate::native::patch::call(p, PART_OVER, LET_GO, part_over as *const () as u64) {
        crate::warn!("by time: a cutscene's old part goes after six turns, whatever they take: {e}");
    }
    install_counters(p);
    if crate::tune::get(crate::tune::PHYSICS_STEP) > 0 {
        if let Some(slot) = p.alloc_data(&(1.0f32 / 30.0).to_le_bytes()) {
            if crate::native::patch::redirect(p, RAMP.0, RAMP.1, RAMP.2, slot - p.base) == 1 {
                RAMP_AT.store(slot, Release);
            }
        }
    }
    let ms = crate::tune::get(crate::tune::PHYSICS_STEP);
    LONGEST.store(if ms > 0 { (ms as f32 / 1000.0).to_bits() } else { 0 }, Release);
    NOMINAL_AT.store(p.base + NOMINAL, Release);
    match p.detour(EXPOSURE_ADVANCE.0, EXPOSURE_ADVANCE.1, exposure_code) {
        Ok(_) => {}
        Err(e) => crate::warn!("by time: the exposure's ring not detoured: {e}"),
    }
    match p.detour(STEP.0, STEP.1, step_code) {
        Ok(t) => crate::info!("by time: the frame step +{:#x} detoured to {t:#x} (pretend)", STEP.0),
        Err(e) => crate::warn!("by time: the frame step not detoured: {e}"),
    }
}

/// Steps told in turns (`pretend 90+300`, `pretend uneven`), and which is next.
static TURNS: parking_lot::Mutex<(Vec<f32>, usize)> = parking_lot::Mutex::new((Vec::new(), 0));

/// Frames of several lengths one after another, over and over: what is right at an even rate may not be at an uneven one (a speed taken from the last frame's way, say).
/// `90+300`: frames of 1/90 and 1/300 s in turns; `uneven`: thirty-two frames of 2 to 33 ms, long ones after short ones, the same each time.
pub fn pretend_turns(of: &str) -> bool {
    let l: Vec<f32> = if of == "uneven" {
        let mut x = 0x2545_f491u32;
        (0..32).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; 0.002 * (33.0f32 / 2.0).powf((x >> 8) as f32 / (1 << 24) as f32) }).collect()
    } else {
        of.split('+').filter_map(|v| v.parse::<f32>().ok()).filter(|v| (10.0..=2000.0).contains(v)).map(|v| 1.0 / v).collect()
    };
    if l.len() < 2 {
        return false;
    }
    crate::info!("by time: the game's frames last {} ms in turns", l.iter().map(|v| format!("{:.1}", v * 1000.0)).collect::<Vec<_>>().join(", "));
    PRETEND.store(l[0].to_bits(), Release);
    *TURNS.lock() = (l, 0);
    FIXED.store(true, Relaxed);
    true
}

/// Tells the game that its frames last 1/n s (0: as they do).
pub fn pretend(n: u32) {
    TURNS.lock().0.clear();
    FIXED.store(n != 0, Relaxed);
    PRETEND.store(if n == 0 { 0 } else { (1.0 / n.clamp(10, 2000) as f32).to_bits() }, Release);
    crate::info!("by time: the game's frames last {}", if n == 0 { "as long as they take".into() } else { format!("1/{n} s") });
}

/// The game's steps made even (`SOTC_EVEN_STEPS=0`: each as long as the clock says).
///
/// Without a limit the graphics card holds the game up: pictures come out evenly (from one to the next 0.4 ms apart on 2026-12-24, at 200 a second), but the game
/// begins its frames whenever there is room again, 1.2 ms apart, and steps by those lengths: what moves at one speed jumps a quarter of its way more or less from
/// picture to picture. So a frame steps by the mean of the last ones, and what the clock and the steps have come apart by is worked off a little at a time: over any
/// second the game has gone as far as the clock. After a stop (something was loaded) and below 25 frames a second the clock's own lengths count. (What the owner's
/// another port measured as the smoothest.)
struct Even {
    last: Option<std::time::Instant>,
    lengths: [f32; EVEN],
    n: usize,
    /// Real time that wasn't stepped yet.
    owed: f32,
}
const EVEN: usize = 12;
static STEPS: parking_lot::Mutex<Even> = parking_lot::Mutex::new(Even { last: None, lengths: [0.0; EVEN], n: 0, owed: 0.0 });
/// A test has set `PRETEND`.
static FIXED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `native steps even|clock`.
pub static EVEN_STEPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// How far the evened steps are behind the clock where the frame under way began (seconds): so long before that is the moment it shows, everything in the world stands as it was then. Pictures are shown
/// by that moment (`latency::shows`): by the beginnings alone, which jump where other programs hold the processor, what steps evenly came unevenly. (`native steps begun`: by those, to compare.)
static BEHIND: AtomicU32 = AtomicU32::new(0);
pub static BY_BEGINNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn behind() -> f32 {
    if BY_BEGINNING.load(Relaxed) { 0.0 } else { f32::from_bits(BEHIND.load(Relaxed)) }
}

impl Even {
    /// How far the steps are behind the clock (seconds; below 0: ahead).
    fn behind(&self) -> f32 {
        if self.n >= EVEN && self.owed.abs() < 0.1 { self.owed } else { 0.0 }
    }
    /// The step for a frame begun `d` seconds after the last; 0: the clock's own.
    fn step(&mut self, d: f32) -> f32 {
        let known = self.n.min(EVEN);
        let mean = self.lengths[..known].iter().sum::<f32>() / known.max(1) as f32;
        if d > 0.04 || known == EVEN && d > mean * 3.0 {
            (self.n, self.owed) = (0, 0.0);
            return 0.0;
        }
        self.lengths[self.n % EVEN] = d;
        self.n += 1;
        if self.n < EVEN {
            return 0.0;
        }
        let mean = self.lengths.iter().sum::<f32>() / EVEN as f32;
        self.owed += d;
        let step = (mean + (self.owed - mean) * 0.1).clamp(mean * 0.8, mean * 1.2);
        self.owed -= step;
        step
    }
}

/// A frame of the game's begins (`native::frame::wait_frame`): how long its step is.
pub fn begun() {
    if WATCHED.load(Relaxed) != 0 {
        let _ = clocks(Some("changed"));
    }
    let frame = FRAMES.fetch_add(1, Relaxed);
    let every = MOUSE_TURNS[0].load(Relaxed);
    if every > 0 {
        crate::window::told_mouse(if frame % every == 0 { MOUSE_TURNS[1].load(Relaxed) as i32 as i64 } else { 0 }, 0);
    }
    wet_frame();
    if FIXED.load(Relaxed) {
        let mut t = TURNS.lock();
        if !t.0.is_empty() {
            t.1 = (t.1 + 1) % t.0.len();
            PRETEND.store(t.0[t.1].to_bits(), Release);
        }
        return crate::shares::begun(f32::from_bits(PRETEND.load(Relaxed)));
    }
    let mut s = STEPS.lock();
    let now = std::time::Instant::now();
    let d = s.last.replace(now).map_or(1.0, |t| (now - t).as_secs_f32());
    let step = if EVEN_STEPS.load(Relaxed) { s.step(d) } else { 0.0 };
    BEHIND.store(s.behind().to_bits(), Relaxed);
    PRETEND.store(step.to_bits(), Release);
    // (The clock's own length isn't known before the game has worked it out: the last one's stands for it.)
    crate::shares::begun(if step > 0.0 { step } else { last_step() });
}

/// Run before the step is stored (rbx = the loop's timer): with a pretended step, xmm2 and [rbx+0x28] become it; then the
/// game's length of a frame (`NOMINAL`) becomes the step, at most `LONGEST` (0: left alone). Keeps rax; xmm4 is free here.
fn step_code(at: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let ef = |e: IcedError| e.to_string();
    let mut a = CodeAssembler::new(64).map_err(ef)?;
    let mut skip = a.create_label();
    a.push(rax).map_err(ef)?;
    a.mov(rax, &PRETEND as *const AtomicU32 as u64).map_err(ef)?;
    a.mov(eax, dword_ptr(rax)).map_err(ef)?;
    a.test(eax, eax).map_err(ef)?;
    a.je(skip).map_err(ef)?;
    a.vmovd(xmm2, eax).map_err(ef)?;
    a.vmovss(dword_ptr(rbx + 0x28), xmm2).map_err(ef)?;
    a.set_label(&mut skip).map_err(ef)?;
    a.mov(rax, &TAKEN as *const AtomicU32 as u64).map_err(ef)?;
    a.vmovss(dword_ptr(rax), xmm2).map_err(ef)?;
    let ramp = RAMP_AT.load(Acquire);
    if ramp != 0 {
        a.mov(rax, ramp).map_err(ef)?;
        a.vmovss(dword_ptr(rax), xmm2).map_err(ef)?;
    }
    let mut done = a.create_label();
    a.mov(rax, &LONGEST as *const AtomicU32 as u64).map_err(ef)?;
    a.vmovss(xmm4, dword_ptr(rax)).map_err(ef)?;
    a.cmp(dword_ptr(rax), 0).map_err(ef)?;
    a.je(done).map_err(ef)?;
    a.vminss(xmm4, xmm2, xmm4).map_err(ef)?;
    a.mov(rax, NOMINAL_AT.load(Acquire)).map_err(ef)?;
    a.vmovss(dword_ptr(rax), xmm4).map_err(ef)?;
    a.set_label(&mut done).map_err(ef)?;
    a.pop(rax).map_err(ef)?;
    a.assemble(at).map_err(ef)
}

// --- Finding what goes by the frame ----------------------------------------------------------------------------------------------

/// The search (control command `pretend steps [low] [high]`): every number (32-bit float) in the game's writable memory that grows
/// steadily over a second of the game's time at the low rate is followed over a second at the high one, the game told each time that
/// its frames last exactly so long. What goes by time moves as far at both; what goes by the frame moves high/low times as far.
/// `steps.txt` in the run's folder: address, where it lies, value, change in a second at each rate, their ratio. (After the owner's
/// another port, its `steps.rs`.)
struct Search {
    low: u32,
    high: u32,
    frame: u32,
    stage: u8,
    /// Ranges read and their words, at the first look.
    first: Vec<(u64, Vec<u32>)>,
    /// Candidates: address, value at the low rate's looks, its change.
    found: Vec<(u64, [f32; 3], f32)>,
    high_looks: Vec<[f32; 3]>,
}
static SEARCH: parking_lot::Mutex<Option<Search>> = parking_lot::Mutex::new(None);
/// Frames to settle after the rate changes.
const SETTLE: u32 = 20;

pub fn search(low: u32, high: u32) {
    let mut kinds: std::collections::BTreeMap<String, (u64, u32)> = Default::default();
    for v in crate::mem::MEM.read().vmas.values() {
        let e = kinds.entry(format!("{:?} prot {:#x} type {}", v.kind, v.prot, v.mtype)).or_default();
        e.0 += v.size;
        e.1 += 1;
    }
    for (k, (b, n)) in kinds {
        crate::info!("by time: memory {k}: {} MiB in {n}", b >> 20);
    }
    crate::info!("by time: searching memory for what goes by the frame, at {low} and {high} frames a second");
    *SEARCH.lock() = Some(Search { low, high, frame: 0, stage: 0, first: Vec::new(), found: Vec::new(), high_looks: Vec::new() });
}

/// The ranges of the game's memory its processor code may write, as committed readable pages.
fn ranges() -> Vec<(u64, u64)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    // (Direct memory, 5 GB in thousands of pieces, holds what the card reads too; looking at all of it took 88 s. `SOTC_STEPS_DIRECT=1`.)
    let direct = std::env::var("SOTC_STEPS_DIRECT").is_ok_and(|v| v == "1");
    let vmas: Vec<(u64, u64)> = crate::mem::MEM
        .read()
        .vmas
        .values()
        .filter(|v| v.prot & crate::mem::PROT_CPU_WRITE != 0 && (direct || !matches!(v.kind, crate::mem::VmaKind::Direct)))
        .map(|v| (v.start, v.end()))
        .collect();
    let mut out = Vec::new();
    for (lo, hi) in vmas {
        let mut a = lo;
        while a < hi {
            // SAFETY: a query, nothing read.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            if unsafe { VirtualQuery(a as *const _, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
                break;
            }
            let end = (m.BaseAddress as u64 + m.RegionSize as u64).min(hi);
            if m.State == MEM_COMMIT && m.Protect != 0 && m.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0 {
                out.push((a, end));
            }
            a = end;
        }
    }
    out
}

fn read(a: u64) -> f32 {
    // SAFETY: an address of a range found readable just now; the game may change it meanwhile, which is what is measured.
    unsafe { std::ptr::read_volatile(a as *const f32) }
}

/// Whether an address lies in one of the ranges (sorted, apart).
fn inside(l: &[(u64, u64)], a: u64) -> bool {
    let i = l.partition_point(|r| r.1 <= a);
    i < l.len() && l[i].0 <= a
}

/// The values at addresses that are still there (NaN where not).
fn look(addresses: impl Iterator<Item = u64>) -> Vec<f32> {
    let mut now = ranges();
    now.sort();
    addresses.map(|a| if inside(&now, a) { read(a) } else { f32::NAN }).collect()
}

/// Whether a value changed steadily: two changes alike, not too small.
fn steady(v: &[f32; 3]) -> Option<f32> {
    let (a, b) = (v[1] - v[0], v[2] - v[1]);
    (v.iter().all(|x| x.is_finite() && x.abs() < 1e7) && a.abs() > 1e-4 && (a - b).abs() <= 0.15 * a.abs()).then_some((a + b) / 2.0)
}

// --- The anti-aliasing's history -------------------------------------------------------------------------------------------------

/// The temporal anti-aliasing mixes a share of the new picture into its history each frame (`r_aaCurrFrameAmount` 0.2, and
/// `r_aaCurrFrameMotionAmount` 0.4 where things move: ConVars at main+0x2ebae18 and +0x2ebaee8): at high rates moving leaves and cloth
/// were smeared for a shorter time and looked sharper than at 60 (they moved alike with it off: runs 20261220-231016, -224722). Here the
/// shares can follow the step as if the history lasted as long as at 60 frames a second (`SOTC_AA_HZ=60`; off by default): 1 - (1 -
/// share)^(60 x step). A value the game or its console sets is taken as the new share at 60. Tried (run 20261221-011426): 30 frames a
/// second then looked smoother than 90 and 210 (a tree 0.79 against 1.21 and 1.23), worse than without it: the blend also clamps the
/// history to the neighbours' colours and treats moving pixels apart, so the shares alone don't set how long things smear.
const AA_SHARES: [u64; 2] = [0x2ebae18, 0x2ebaee8];
static AA_BASE: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
static AA_WROTE: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

fn aa_frame() {
    let hz = crate::tune::get(crate::tune::AA_HZ);
    let step = f32::from_bits(TAKEN.load(Relaxed));
    let base = NOMINAL_AT.load(Acquire).wrapping_sub(NOMINAL);
    if hz <= 0 || !(step > 0.0) || NOMINAL_AT.load(Acquire) == 0 {
        return;
    }
    for (k, &o) in AA_SHARES.iter().enumerate() {
        // SAFETY: the ConVar's value as the game reads it, through the pointer at +0x60; checked readable once it is there.
        unsafe {
            let p = *((base + o + 0x60) as *const u64);
            if p == 0 || !crate::mem::is_guest(p, 4) {
                continue;
            }
            let now = *(p as *const f32);
            if now.to_bits() != AA_WROTE[k].load(Relaxed) {
                AA_BASE[k].store(now.to_bits(), Relaxed);
            }
            let share = f32::from_bits(AA_BASE[k].load(Relaxed)).clamp(0.0, 1.0);
            let v = 1.0 - (1.0 - share).powf(hz as f32 * step.min(0.1));
            *(p as *mut f32) = v;
            AA_WROTE[k].store(v.to_bits(), Relaxed);
        }
    }
}

// --- Memory let go ------------------------------------------------------------------------------------------------------------------

/// `RenderDeferredMemoryDeleter::FlushPendingFree` (0x8ef20), at the end of each frame (0x90ea0, its second argument 0: not forced). Memory
/// the renderer lets go is put on a list; each flush moves the lists on by one and has a job (`DeletePendingItems`) delete the oldest,
/// so memory goes two or three frames after it was let go: 67 to 100 ms at 30 frames a second, 10 to 15 ms at 200. That covered the
/// card's use and, at the console's rates, the texture streaming's copies on other workers (`TextureStreamingChunk::
/// ProcessTextureDataInternal`, 0x112d30 -> 0x98ae0); riding uncapped with other programs busy on the processor, a texture's memory was
/// unmapped by the deleting job while the streaming copy still read it, 2 ms later a crash in `memcpy` (runs 20261222-043153, -043712).
/// Here an ordinary flush runs at most `SOTC_FREE_HZ` times a second of real time (30), so memory waits as long as at 30 frames a
/// second; a forced one always runs. A skipped flush is what the game itself does while the last deleting job is still at work.
const FLUSH: (u64, &[u8]) = (0x8ef20, &[0x55, 0x48, 0x89, 0xE5, 0x41, 0x57]);
static FLUSH_HOLD: AtomicU32 = AtomicU32::new(0);

fn flush_code(at: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let ef = |e: IcedError| e.to_string();
    let mut a = CodeAssembler::new(64).map_err(ef)?;
    let mut go = a.create_label();
    a.push(rax).map_err(ef)?;
    a.mov(rax, &FLUSH_HOLD as *const AtomicU32 as u64).map_err(ef)?;
    a.cmp(dword_ptr(rax), 0).map_err(ef)?;
    a.pop(rax).map_err(ef)?;
    a.je(go).map_err(ef)?;
    // (Forced: the second argument isn't 0.)
    a.test(sil, sil).map_err(ef)?;
    a.jne(go).map_err(ef)?;
    a.ret().map_err(ef)?;
    a.set_label(&mut go).map_err(ef)?;
    a.nop().map_err(ef)?;
    a.assemble(at).map_err(ef)
}

/// When ordinary flushes were last let run.
static FLUSH_LAST: parking_lot::Mutex<Option<std::time::Instant>> = parking_lot::Mutex::new(None);

/// At each flip, either renderer's: whether ordinary flushes wait until the next (less than 1/`SOTC_FREE_HZ` s since the last flip
/// that let them run).
pub fn flush_frame() {
    let hz = crate::tune::get(crate::tune::FREE_HZ);
    if hz <= 0 {
        FLUSH_HOLD.store(0, Relaxed);
        return;
    }
    let now = std::time::Instant::now();
    let mut last = FLUSH_LAST.lock();
    let due = last.is_none_or(|t| now.duration_since(t).as_secs_f64() >= 1.0 / hz as f64);
    if due {
        *last = Some(now);
    }
    FLUSH_HOLD.store(!due as u32, Relaxed);
}

/// Without flips (a load, a stand-still) nothing else would let a hold go: a thread of its own lets ordinary flushes run again once
/// 1/`SOTC_FREE_HZ` s have passed since they last could, as the next flip would. (Three starts that day hung while loading, every
/// thread of the game waiting and no flip; whether a hold left standing was the cause isn't known, but nothing may wait on flips.)
fn flush_watch() {
    let r = std::thread::Builder::new().name("free watch".into()).spawn(|| loop {
        let hz = crate::tune::get(crate::tune::FREE_HZ).max(1) as f64;
        std::thread::sleep(std::time::Duration::from_secs_f64(1.0 / hz));
        // (Counted as a flip that let them run: a flip just after doesn't let them run again so soon.)
        let mut last = FLUSH_LAST.lock();
        if FLUSH_HOLD.load(Relaxed) != 0 && last.is_none_or(|t| t.elapsed().as_secs_f64() >= 1.0 / hz) {
            *last = Some(std::time::Instant::now());
            FLUSH_HOLD.store(0, Relaxed);
        }
    });
    if let Err(e) = r {
        crate::warn!("by time: no thread to let held flushes go: {e}");
    }
}

// --- The eye's getting used to light -----------------------------------------------------------------------------------------------

/// `ComputeExposure` (0xb3590) has a program (exposurecontrol) write each frame's brightness into a ring at the frame's number mod N and
/// expose for the mean of the ring: N = main+0x160445c, 64 (at most 128), the number at main object +0x300, advanced once a frame at
/// 0xb3fb8. 64 frames are 2.1 s at 30 frames a second, 1.07 s at 60, 0.3 s at 210: the eye got used to light seven times as fast at 210 as
/// at 30. Here the number advances by one for each 1/60 s of the game's time (`SOTC_EXPOSURE_HZ`, 60; 0: once a frame, as the game does): not
/// at all behind a shorter frame, whose place the next one writes again, by several behind a longer one, whose places `native::eye` fills.
const EXPOSURE_ADVANCE: (u64, &[u8]) = (0xb3fb8, &[0x41, 0xFF, 0x87, 0x00, 0x03, 0x00, 0x00]);
const EXPOSURE_RING: u64 = 0x160445c;
/// How far the number goes on behind the frame being told, but for the one the game adds itself (-1: not at all).
static EXPOSURE_MORE: AtomicU32 = AtomicU32::new(0);
/// Time of the game's no frame has counted for yet, in 65,536ths of a place.
static EXPOSURE_OWED: AtomicU32 = AtomicU32::new(0);
/// The exposure's object (r15 at 0xb3fb8), for `pretend pad`.
static EXPOSURE_OBJECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn exposure_code(at: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let ef = |e: IcedError| e.to_string();
    let mut a = CodeAssembler::new(64).map_err(ef)?;
    a.push(rax).map_err(ef)?;
    a.mov(rax, &EXPOSURE_OBJECT as *const std::sync::atomic::AtomicU64 as u64).map_err(ef)?;
    a.mov(qword_ptr(rax), r15).map_err(ef)?;
    a.mov(rax, &EXPOSURE_MORE as *const AtomicU32 as u64).map_err(ef)?;
    a.mov(eax, dword_ptr(rax)).map_err(ef)?;
    // (Before the game's own `inc`.)
    a.add(dword_ptr(r15 + 0x300), eax).map_err(ef)?;
    a.pop(rax).map_err(ef)?;
    a.assemble(at).map_err(ef)
}

fn exposure_frame() {
    let hz = crate::tune::get(crate::tune::EXPOSURE_HZ);
    let step = f32::from_bits(TAKEN.load(Relaxed));
    if hz > 0 && step > 0.0 {
        // (No more than the whole ring: something was loaded.)
        let ticks = (step * hz as f32 * 65536.0) as u32;
        let _ = EXPOSURE_OWED.fetch_update(Relaxed, Relaxed, |o| Some((o + ticks.min(64 << 16)).min(64 << 16)));
    }
}

/// The brightness of the frame being told is written: for how many places of the ring it stands (0: the next frame writes the same one again).
pub fn eye() -> u32 {
    let n = if crate::tune::get(crate::tune::EXPOSURE_HZ) > 0 { EXPOSURE_OWED.fetch_and(0xFFFF, Relaxed) >> 16 } else { 1 };
    EXPOSURE_MORE.store(n.wrapping_sub(1), Relaxed);
    n
}

/// At the end of each frame.
pub fn frame() {
    // (The physics' longest step follows `tune physics_step` while the game runs.)
    let ms = crate::tune::get(crate::tune::PHYSICS_STEP);
    LONGEST.store(if ms > 0 { (ms as f32 / 1000.0).to_bits() } else { 0 }, Relaxed);
    anims_frame();
    exposure_frame();
    aa_frame();
    often_frame();
    track_frame();
    if crate::blows::on() {
        let base = NOMINAL_AT.load(Acquire).wrapping_sub(NOMINAL);
        crate::blows::frame(entity(base, PLAYER), entity(base, COLOSSUS));
    }
    crate::playing::frame();
    turns_frame();
    flush_frame();
    let mut g = SEARCH.lock();
    let Some(s) = g.as_mut() else { return };
    s.frame += 1;
    let set = |rate: u32| {
        let _ = crate::tune::set("fps", &rate.to_string());
        pretend(rate);
    };
    match s.stage {
        0 => {
            set(s.low);
            (s.stage, s.frame) = (1, 0);
        }
        1 if s.frame == SETTLE => {
            let t = std::time::Instant::now();
            s.first = ranges().into_iter().map(|(lo, hi)| (lo, (lo..hi).step_by(4).map(|a| read(a).to_bits()).collect())).collect();
            let n: usize = s.first.iter().map(|r| r.1.len()).sum();
            crate::info!("by time: {} MiB of the game's memory looked at in {:.0} ms", n >> 18, t.elapsed().as_secs_f32() * 1000.0);
            (s.stage, s.frame) = (2, 0);
        }
        2 if s.frame == s.low => {
            let mut now = ranges();
            now.sort();
            for (lo, words) in std::mem::take(&mut s.first) {
                let hi = lo + words.len() as u64 * 4;
                if !inside(&now, lo) || !inside(&now, hi - 4) || now[now.partition_point(|r| r.1 <= lo)].1 < hi {
                    continue;
                }
                for (i, w) in words.into_iter().enumerate() {
                    let a = lo + i as u64 * 4;
                    let (v0, v1) = (f32::from_bits(w), read(a));
                    if v0 != v1 && v0.is_finite() && v1.is_finite() && (v1 - v0).abs() > 1e-4 && v0.abs() < 1e7 {
                        s.found.push((a, [v0, v1, 0.0], 0.0));
                    }
                }
            }
            crate::info!("by time: {} numbers changed in a second", s.found.len());
            (s.stage, s.frame) = (3, 0);
        }
        3 if s.frame == s.low => {
            let v = look(s.found.iter().map(|f| f.0));
            for (f, v) in s.found.iter_mut().zip(v) {
                f.1[2] = v;
            }
            s.found.retain_mut(|f| steady(&f.1).map(|d| f.2 = d).is_some());
            crate::info!("by time: {} of them changed steadily", s.found.len());
            set(s.high);
            (s.stage, s.frame) = (4, 0);
        }
        4 if s.frame == SETTLE => {
            s.high_looks = look(s.found.iter().map(|f| f.0)).into_iter().map(|v| [v, 0.0, 0.0]).collect();
            (s.stage, s.frame) = (5, 0);
        }
        5 | 6 if s.frame == s.high => {
            let k = (s.stage - 4) as usize;
            let v = look(s.found.iter().map(|f| f.0));
            for (h, v) in s.high_looks.iter_mut().zip(v) {
                h[k] = v;
            }
            s.frame = 0;
            s.stage += 1;
            if s.stage == 7 {
                write(s);
                pretend(0);
                let _ = crate::tune::set("fps", "0");
                *g = None;
            }
        }
        _ => {}
    }
}

fn write(s: &Search) {
    let vmas = crate::mem::MEM.read().vmas.clone();
    let place = |a: u64| {
        vmas.range(..=a).next_back().filter(|(_, v)| a < v.end()).map_or("?".to_string(), |(_, v)| format!("{:?} {} +{:#x}", v.kind, v.name, a - v.start))
    };
    let k = s.high as f32 / s.low as f32;
    let mut l: Vec<(f32, String)> = Vec::new();
    for (f, h) in s.found.iter().zip(&s.high_looks) {
        let Some(d) = steady(h) else { continue };
        let r = d / f.2;
        let what = if (r - k).abs() < 0.2 * k { "BY FRAME" } else if (r - 1.0).abs() < 0.15 { "by time" } else { "other" };
        l.push((-(r.abs().max(1e-6).ln().abs()), format!("{:#x} {what} ratio {r:.3} value {:.4} per second {:.6} / {d:.6}  {}\n", f.0, f.1[2], f.2, place(f.0))));
    }
    l.sort_by(|a, b| a.0.total_cmp(&b.0));
    let by_frame = l.iter().filter(|x| x.1.contains("BY FRAME")).count();
    crate::info!("by time: of {} numbers that changed steadily at both rates, {by_frame} go by the frame (steps.txt)", l.len());
    if let Some(d) = crate::run_dir() {
        let _ = std::fs::write(d.join("steps.txt"), l.into_iter().map(|x| x.1).collect::<String>());
    }
}

// --- How often code runs ---------------------------------------------------------------------------------------------------------

/// Functions of the game counted at their entry (`SOTC_OFTEN=<file>`: lines that begin with a function's offset in hex, as
/// `tools/re/perframe.py` prints them in its second column), for finding which of the places that step, keep or share by a constant
/// run once a frame. Control command `pretend often [frames]`: calls per frame of each into `often.txt`.
static COUNTED: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());
const MOST: usize = 2048;
static COUNTS: [std::sync::atomic::AtomicU64; MOST] = [const { std::sync::atomic::AtomicU64::new(0) }; MOST];
/// Frames left to count, and the counts at the start.
static OFTEN: parking_lot::Mutex<Option<(u32, u32, Vec<u64>)>> = parking_lot::Mutex::new(None);

pub fn install_counters(p: &mut crate::patch::Patcher) {
    let Ok(file) = std::env::var("SOTC_OFTEN") else { return };
    let mut wanted: Vec<u64> = std::fs::read_to_string(&file)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_whitespace().nth(1).or(l.split_whitespace().next()).and_then(|x| u64::from_str_radix(x, 16).ok()))
        .collect();
    wanted.sort();
    wanted.dedup();
    let mut done = Vec::new();
    for f in wanted.into_iter().take(MOST) {
        let off = f as usize;
        let Some(code) = p.image.get(off..off + 32).map(|c| c.to_vec()) else { continue };
        let mut d = iced_x86::Decoder::with_ip(64, &code, f, iced_x86::DecoderOptions::NONE);
        let mut len = 0;
        while len < 5 {
            len += d.decode().len();
        }
        let i = done.len();
        let counter = &COUNTS[i] as *const std::sync::atomic::AtomicU64 as u64;
        let r = p.detour(f, &code[..len], |at| {
            use iced_x86::code_asm::*;
            let ef = |e: IcedError| e.to_string();
            let mut a = CodeAssembler::new(64).map_err(ef)?;
            a.push(rax).map_err(ef)?;
            a.mov(rax, counter).map_err(ef)?;
            a.lock().inc(qword_ptr(rax)).map_err(ef)?;
            a.pop(rax).map_err(ef)?;
            a.assemble(at).map_err(ef)
        });
        if r.is_ok() {
            done.push(f);
        }
    }
    crate::info!("by time: {} functions counted at their entry", done.len());
    *COUNTED.lock() = done;
}

pub fn often(frames: u32) {
    let start = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
    *OFTEN.lock() = Some((frames.max(1), 0, start));
}

fn often_frame() {
    let mut g = OFTEN.lock();
    let Some((n, seen, start)) = g.as_mut() else { return };
    *seen += 1;
    if *seen < *n {
        return;
    }
    let l = COUNTED.lock();
    let mut out = String::new();
    for (i, f) in l.iter().enumerate() {
        let c = COUNTS[i].load(Relaxed) - start[i];
        if c > 0 {
            out.push_str(&format!("{f:x} {:.3}\n", c as f64 / *n as f64));
        }
    }
    crate::info!("by time: {} of {} counted functions ran in {n} frames (often.txt)", out.lines().count(), l.len());
    if let Some(d) = crate::run_dir() {
        let _ = std::fs::write(d.join("often.txt"), out);
    }
    *g = None;
}

// --- Where Wander goes -----------------------------------------------------------------------------------------------------------

/// Control command `pretend track <frames> [name]`: Wander's, Agro's and the colossus's places every frame into `track_<name>.txt`,
/// for comparing how far they go in the same time of the game's at several rates (`write_track`).
static TRACK: parking_lot::Mutex<Option<(u32, String, Vec<[f32; 11]>)>> = parking_lot::Mutex::new(None);
/// Where the game's getters of Wander (0x7ca090), Agro (0x7ca5a0) and the colossus (0x7ca640) find their handles: in the table at
/// [main+0x15fe570].
const PLAYER: u64 = 0x228;
const HORSE: u64 = 0x230;
const COLOSSUS: u64 = 0x238;

/// The entity a getter of the game's returns, read without calling it. The getters take the game's entity lock (0x578810), a plain
/// counter of the scheduler that runs the game's fibers on its main thread: taken from another thread it isn't a lock at all, and
/// once (run 20261221-212657, the tracker on a job worker calling the getters every frame) the main thread found it taken, waited
/// the scheduler's way by switching fibers outside any fiber, and the game trapped on the failed switch. Here only reads: the
/// handle (a u32; its top bit: an offset from [main+0x2f3b8c0]) names a chain of slots (the next at +0x20), and the first live one
/// (its byte at +0x18 zero, the entity's byte at +0xe with bit 0 clear) holds the entity.
fn entity(base: u64, handle: u64) -> u64 {
    // SAFETY: the game's globals; the chain followed only inside the guest's memory.
    unsafe {
        let table = *((base + 0x15fe570) as *const u64);
        if !crate::mem::is_guest(table + handle, 4) {
            return 0;
        }
        let h = *((table + handle) as *const u32);
        let from = if (h as i32) < 0 { *((base + 0x2f3b8c0) as *const u64) } else { 0 };
        let mut slot = from + (h & 0x7fff_ffff) as u64;
        for _ in 0..64 {
            if slot == 0 || !crate::mem::is_guest(slot, 0x28) {
                return 0;
            }
            let e = *(slot as *const u64);
            if *((slot + 0x18) as *const u8) == 0 && e != 0 && crate::mem::is_guest(e, 0x140) && *((e + 0xe) as *const u8) & 1 == 0 {
                return e;
            }
            slot = *((slot + 0x20) as *const u64);
        }
        0
    }
}

/// Where the colossus is now (as in memory, x the other way round than on the console).
pub fn colossus() -> Option<[f32; 3]> {
    let e = entity(NOMINAL_AT.load(Acquire).wrapping_sub(NOMINAL), COLOSSUS);
    // SAFETY: an entity alive in the game's table, its place at +0x130 (`track_frame`).
    (e != 0).then(|| unsafe { *((e + 0x130) as *const [f32; 3]) })
}

pub fn track(frames: u32, name: &str) {
    let mut g = TRACK.lock();
    // (A track still going is written out as far as it got, so that a quick look at the places doesn't lose a long one.)
    if let Some((_, old, l)) = g.take() {
        if !l.is_empty() {
            write_track(&old, &l);
            crate::info!("by time: track {old}: ended by a new one after {} frames", l.len());
        }
    }
    *g = Some((frames, name.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_').collect(), Vec::new()));
}

/// `track_<name>.txt`: per frame its number, Wander's, Agro's and the colossus's places, the chosen global and the time in ms
/// since the run began (`track_<name>.bin`: Agro's entity, with `SOTC_TRACK_DUMP`).
fn write_track(name: &str, l: &[[f32; 11]]) {
    let Some(d) = crate::run_dir() else { return };
    let b = std::mem::take(&mut *TRACK_BYTES.lock());
    if !b.is_empty() {
        let _ = std::fs::write(d.join(format!("track_{name}.bin")), b);
    }
    let text: String = l.iter().enumerate().map(|(i, p)| format!("{i} {}\n", p.map(|v| format!("{v:.4}")).join(" "))).collect();
    let _ = std::fs::write(d.join(format!("track_{name}.txt")), text);
}

static TRACK_BYTES: parking_lot::Mutex<Vec<u8>> = parking_lot::Mutex::new(Vec::new());

fn track_frame() {
    static ENTITY: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
    let mut g = TRACK.lock();
    let Some((n, name, l)) = g.as_mut() else { return };
    let base = NOMINAL_AT.load(Acquire).wrapping_sub(NOMINAL);
    let mut row = [f32::NAN; 11];
    row[10] = crate::log::elapsed_ms() as f32;
    // (`SOTC_TRACK_GLOBAL=<hex>`: a float global of the game's in the last column, such as the sword's charge at 0x3265f98.)
    static GLOBAL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let gl = *GLOBAL.get_or_init(|| std::env::var("SOTC_TRACK_GLOBAL").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0));
    if gl != 0 && crate::mem::readable(base + gl, 4) {
        // SAFETY: checked readable.
        row[9] = unsafe { *((base + gl) as *const f32) };
    }
    for (k, handle) in [PLAYER, HORSE, COLOSSUS].into_iter().enumerate() {
        let e = entity(base, handle);
        ENTITY[k].store(e, Relaxed);
        // (Its place, x negated as in memory: +0x130, as the copies at +0x140 and +0x158; the transform component the old tools
        // named isn't at +0x120 in these entities. Checked once per entity: `readable` asks Windows about the whole region, which
        // for the game's large heaps took some 6 ms a call and held the game at 40 frames a second while tracking.)
        static SEEN: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        if e != 0 && SEEN[k].load(Relaxed) != e && crate::mem::readable(e + 0x130, 12) {
            SEEN[k].store(e, Relaxed);
        }
        if e != 0 && SEEN[k].load(Relaxed) == e {
            // SAFETY: checked readable.
            row[k * 3..k * 3 + 3].copy_from_slice(unsafe { &*((e + 0x130) as *const [f32; 3]) });
        }
    }
    l.push(row);
    // (`SOTC_TRACK_DUMP=<hex size>`: Agro's entity, that many bytes from its start, every frame into `track_<name>.bin`, to find
    // what in it follows her movement.)
    static DUMP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let size = *DUMP.get_or_init(|| std::env::var("SOTC_TRACK_DUMP").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0));
    // (`SOTC_TRACK_OF=camera`: the game's camera of the moment instead, as 0x79efb0 gives it.)
    static CAMERA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let camera = *CAMERA.get_or_init(|| std::env::var("SOTC_TRACK_OF").is_ok_and(|v| v == "camera"));
    let horse = if camera && size > 0 {
        // SAFETY: the game's globals.
        unsafe { *((base + 0x3259d00 + 8 * (*((base + 0x3259cf8) as *const u32) as u64 & 7)) as *const u64) }
    } else {
        ENTITY[1].load(Relaxed)
    };
    if size > 0 && horse != 0 {
        static OK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if OK.load(Relaxed) != horse && crate::mem::readable(horse, size) {
            OK.store(horse, Relaxed);
            crate::info!("by time: track: {} at {horse:#x}", if camera { "the camera" } else { "Agro's entity" });
        }
        if OK.load(Relaxed) == horse {
            // SAFETY: checked readable once for this entity.
            TRACK_BYTES.lock().extend_from_slice(unsafe { std::slice::from_raw_parts(horse as *const u8, size as usize) });
        }
    }
    if l.len() as u32 >= *n {
        write_track(name, l);
        crate::info!("by time: track {name}: {} frames, Wander at {:?}, Agro at {:?}, the colossus at {:?}", l.len(), &row[..3], &row[3..6], &row[6..9]);
        *g = None;
    }
}

/// The game's pad table's hold counters (main+0x3014078, eight in samples; and the eight at +0x30140f8), into the log (control command
/// `pretend pad`).
pub fn pad() {
    let base = NOMINAL_AT.load(Acquire).wrapping_sub(NOMINAL);
    if base == 0 {
        return;
    }
    // SAFETY: the game's globals.
    let (a, b) = unsafe { (*((base + 0x3014078) as *const [u32; 8]), *((base + 0x30140f8) as *const [u32; 8])) };
    crate::info!("by time: pad holds {a:?} {b:?}");
    let o = EXPOSURE_OBJECT.load(Relaxed);
    if o != 0 && crate::mem::readable(o + 0x300, 4) {
        // SAFETY: checked readable; the exposure's frame number and the ring's length.
        crate::info!("by time: exposure number {} ring {}", unsafe { *((o + 0x300) as *const u32) }, unsafe { *((base + EXPOSURE_RING) as *const u32) });
    }
    // SAFETY: a global of the game's: the gameplay's step (grip, health, the cloth's damping use it).
    crate::info!("by time: the gameplay's step (main+0x325de90) {}", unsafe { *((base + 0x325de90) as *const f32) });
    // The renderer's frame records (a ring of 8 of 0x11b0 bytes at [[main+0x2edf140]+0x10], the frame's number at +8): the last one's
    // +0xd50, the fur's step (0x18cc4d, kept between 1 and 50 ms), and the wind's strength at +0x1154.
    // SAFETY: read only where readable.
    unsafe {
        let r = *((base + 0x2edf140) as *const u64);
        if crate::mem::readable(r, 0x18) {
            let (n, ring) = (*((r + 8) as *const i32), *((r + 0x10) as *const u64));
            let at = ring + ((n + 7).rem_euclid(8) as u64) * 0x11b0;
            if crate::mem::readable(at, 0x11b0) {
                crate::info!("by time: frame record {n}: +0xd50 {}, wind {}", *((at + 0xd50) as *const f32), *((at + 0x1154) as *const f32));
            }
        }
    }
}

/// The values of ConVars of the game (their objects' offsets in the module; the value through the pointer at +0x60), into the log
/// (control command `pretend convar <hex>...`).
pub fn convars(l: &[u64]) {
    let base = NOMINAL_AT.load(Acquire).wrapping_sub(NOMINAL);
    for &o in l {
        // SAFETY: read only where readable.
        let v = unsafe {
            let p = *((base + o + 0x60) as *const u64);
            crate::mem::readable(p, 4).then(|| *(p as *const f32))
        };
        crate::info!("by time: convar {o:#x}: {v:?}");
    }
}

/// The game's animated scene objects, as `0x6978a0` (called once a frame for each entity of the pool at main+0x3016640) steps them:
/// the entity's own part at +0x40 when its kind byte at +0xc is 0x24, its list at +0x108, the next node at +0x1b8; a node's object's
/// animation at +200: its name at [[+0xe0]+0x70], its kinds at +200 and +0xc0. Kinds 2 and 2 take a fixed step of 1/30 a frame (the time
/// context at main+0x3016710); PAUSE_START and PAUSE_END the one at +0x3016720; the rest the real step (+0x3016700). Control command
/// `pretend anims`: the next frame's objects into the log.
static ANIMS: AtomicU32 = AtomicU32::new(0);
static ANIM_NAMES: parking_lot::Mutex<Option<std::collections::BTreeMap<String, (u32, u32, u32)>>> = parking_lot::Mutex::new(None);

pub fn anims() {
    *ANIM_NAMES.lock() = Some(Default::default());
    ANIMS.store(2, Relaxed);
}

/// Three lengths of a step stand at main+0x3016700, 16 bytes each (the step, half its square, what is left of a thirtieth, how many thirtieths have passed), put there by `0x6974b0` before it steps
/// the objects: the game's own, a thirtieth of a second whatever the frame took, the pause menu's. What goes by the second (kinds 2 and 2) went eight times as fast at 240 frames a second as at
/// thirty; it has the frame's real length here. (It is there for what goes on while the game's own time stands still, so it can't have the first.)
const FIXED_STEP: u64 = 0x3016710;
static FIXED_DUE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
extern "sysv64" fn effects(step: f32, other: f32, a: u64, b: u64, c: u64) {
    FIXED_DUE.store(true, Relaxed);
    crate::pcmenu::orders();
    if let Some(f) = own::effects() {
        f(step, other, a, b, c);
    }
}
fn fixed_step() {
    static REST: AtomicU32 = AtomicU32::new(0);
    let step = last_step().min(0.1);
    if !FIXED_DUE.swap(false, Relaxed) || !(step > 0.0) {
        return;
    }
    let all = f32::from_bits(REST.load(Relaxed)) + step;
    let ticks = (all * 30.0 + 1e-4).floor();
    let rest = (all - ticks / 30.0).max(0.0);
    REST.store(rest.to_bits(), Relaxed);
    let at = crate::native::patch::base() + FIXED_STEP;
    // SAFETY: the game's own numbers, on its thread, before it reads them.
    unsafe {
        crate::native::patch::wr(at, [step, step * 0.5 * step, rest]);
        crate::native::patch::wr(at + 12, ticks as i32);
    }
}

static ANIM_CALLS: AtomicU32 = AtomicU32::new(0);
extern "sysv64" fn anim_entity(e: u64) {
    fixed_step();
    if ANIMS.load(Relaxed) == 1 {
        ANIM_CALLS.fetch_add(1, Relaxed);
        let ok = |a: u64, n: u64| crate::mem::readable(a, n);
        // SAFETY: every pointer followed only where readable, on the game's own thread as it steps them.
        unsafe {
            if ok(e, 0x50) && *((e + 0xc) as *const u8) == 0x24 {
                let mut node = *((e + 0x40 + 0x108) as *const u64);
                let mut g = ANIM_NAMES.lock();
                let names = g.get_or_insert_with(Default::default);
                let mut n = 0;
                while node != 0 && ok(node, 0x1c0) && n < 5000 {
                    let o = *(node as *const u64);
                    if ok(o, 0xd0) {
                        let a = *((o + 200) as *const u64);
                        if ok(a, 0xe8) {
                            let (k1, k2) = (*((a + 200) as *const i32), *((a + 0xc0) as *const i32));
                            let t = *((a + 0xe0) as *const u64);
                            let c = if ok(t, 0x78) { *((t + 0x70) as *const u64) } else { 0 };
                            let name: String = if c != 0 && ok(c, 1) { std::ffi::CStr::from_ptr(c as *const _).to_string_lossy().chars().take(48).collect() } else { "?".into() };
                            let v = names.entry(name).or_default();
                            v.0 += 1;
                            v.1 += (k1 == 2 && k2 == 2) as u32;
                            v.2 = (k1 as u32) << 8 | k2 as u32;
                        }
                    }
                    n += 1;
                    node = *((node + 0x1b8) as *const u64);
                }
            }
        }
    }
    if let Some(f) = own::anim_entity() {
        f(e)
    }
}

fn anims_frame() {
    match ANIMS.load(Relaxed) {
        2 => ANIMS.store(1, Relaxed),
        1 => {
            ANIMS.store(0, Relaxed);
            let names = ANIM_NAMES.lock().take().unwrap_or_default();
            let (all, fixed): (u32, u32) = names.values().fold((0, 0), |a, v| (a.0 + v.0, a.1 + v.1));
            crate::info!("by time: {all} animated scene objects stepped in a frame ({} entities), {fixed} on the fixed step of 1/30", ANIM_CALLS.swap(0, Relaxed));
            for (k, v) in names.iter().filter(|x| x.1.1 > 0).take(60) {
                crate::info!("by time:   fixed: {k}: {} of {}, kinds {:#x}", v.1, v.0, v.2);
            }
            for (k, v) in names.iter().filter(|x| x.1.1 == 0).take(30) {
                crate::info!("by time:   by time: {k}: {}, kinds {:#x}", v.0, v.2);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod even_tests {
    use super::*;

    #[test]
    fn uneven_frames_step_evenly_and_lose_no_time() {
        let mut e = Even { last: None, lengths: [0.0; EVEN], n: 0, owed: 0.0 };
        // Short and long in turns, as frames begin while the card holds the game up.
        let l: Vec<f32> = (0..2000).map(|i| if i % 2 == 0 { 0.0035 } else { 0.0061 }).collect();
        let steps: Vec<f32> = l.iter().map(|d| match e.step(*d) { 0.0 => *d, s => s }).collect();
        let (real, stepped): (f32, f32) = (l.iter().sum(), steps.iter().sum());
        assert!((real - stepped).abs() < 0.01, "{real} {stepped}");
        let apart = steps[100..].windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        assert!(apart < 0.0005, "{apart}");
        // A stop counts as it was, and what follows begins anew.
        assert_eq!(e.step(0.2), 0.0);
        assert_eq!(e.step(0.005), 0.0);
        assert_eq!(e.owed, 0.0);
    }
}
