//! Which levels of its textures the engine is to load: what programs would like of each (`gnm::wishes`), told the way the console's card told it.
//!
//! The engine keeps a slot for every texture that comes in parts (`TextureManager`, BACKEND.md "Streaming"): the part it wants, the one it has, how long that has been so, and
//! two scores by which it picks what loads and what goes first. On the console 256 textures a frame got one of the card's counters each. Here all of them are looked at every
//! few frames, and the finest level anybody wished for in the last half to whole second counts.
//!
//! What nobody looks at is loaded too, and larger levels than asked for, as long as there is room beside what is looked at (the small ones first, so that most are there): then turning
//! round shows no texture growing. That comes after all that is looked at, and few at a time.
//!
//! Who isn't asked: the depth's and the shadows' programs, which read a material's transparency (their writing would cost the card its early depth test). Such a texture goes by
//! the others of its material: they are named alike (`obj_fern_03_alpha`, `obj_fern_03_col`).

use super::core;
use super::patch::{base, own, rd, wr};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

own! {
    counted(also): 0x13cb10, fn(u64), counted;
}

/// Fields of the engine's texture: its name, for whom it is kept whole (0x70), its parts (0x50 bytes each, their first level first), its size.
const NAME: u64 = 0x38;
const PINNED: u64 = 0x70;
const PARTS: u64 = 0x80;
const SIZE: u64 = 0x198;
/// Finest levels by texture: in the time that runs, and in the one before.
const WINDOW: Duration = Duration::from_millis(500);

struct Seen {
    texture: u64,
    /// Our number for it: the engine gives its address to another one later.
    id: u32,
    now: f32,
    before: f32,
    /// What its name begins with, for others of its material (`family`).
    family: u64,
}
#[derive(Default)]
struct State {
    /// By the engine's texture.
    seen: HashMap<u64, Seen>,
    turned: Option<Instant>,
    /// Frames since the slots were gone through.
    frames: u32,
    /// The finest of each family.
    families: HashMap<u64, f32>,
    /// How much coarser than wished for everything is, for want of memory: which of `COARSER`.
    coarser: usize,
    /// Bytes that all that is looked at needed lately, and when that was last worked out.
    needed: u64,
    at: Option<Instant>,
}
static STATE: Mutex<Option<State>> = Mutex::new(None);
/// To compare pictures: `native wishes whole`, every texture that is looked at passes for looked at from close by; `only`: what nobody looks at isn't loaded even where there is room.
pub static HOW: AtomicU32 = AtomicU32::new(0);
pub const WHOLE: u32 = 1;
pub const ONLY: u32 = 2;

/// Slots gone through, with a wish, by their family, without; parts wanted finer than there, coarser; bytes that all looked at take; of those without how many there is room for;
/// bytes that all may take; how much coarser than wished, in tenths of a level.
static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
pub fn status() -> Option<String> {
    let c = COUNTS.each_ref().map(|c| c.load(Relaxed));
    let coarser = if c[9] > 0 { format!(", {:.1} levels coarser than they would like for want of memory", c[9] as f32 / 10.0) } else { String::new() };
    (c[0] > 0).then(|| {
        format!(
            "{} textures in parts: {} looked at, {} by others of their material, {} not (room for {} of them); those looked at take {} of {} MiB{coarser} ({} MiB more would do), {} are to be larger, {} could be smaller",
            c[0], c[1], c[2], c[3], c[7], c[6] >> 20, c[8] >> 20, wanted() >> 20, c[4], c[5]
        )
    })
}

/// Bytes of the card's memory that all that is looked at would take beyond what textures have, as far as their budget goes (at its end others give way, and nothing more is taken).
static WANTED: AtomicU64 = AtomicU64::new(0);
pub fn wanted() -> u64 {
    WANTED.load(Relaxed)
}

/// A texture's material by its name: without what comes last (`_col`, `_nml`, `_rgh_65e71dac`, `_alpha`, ...).
fn family(name: &str) -> u64 {
    let base = name.rsplit_once('.').map_or(name, |x| x.0);
    // (A number of eight digits behind the kind tells editions apart.)
    let base = base.rsplit_once('_').filter(|x| x.1.len() == 8 && x.1.bytes().all(|b| b.is_ascii_hexdigit())).map_or(base, |x| x.0);
    let base = base.rsplit_once('_').map_or(base, |x| x.0);
    base.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b.to_ascii_lowercase() as u64).wrapping_mul(0x100_0000_01b3))
}

/// Each slot in use of the texture manager's: 65,536 bits at +8, slots of 0x20 bytes at what +0x2008 points at.
unsafe fn slots(manager: u64, mut f: impl FnMut(u64)) {
    // SAFETY: the engine's own object, on the thread that works on it.
    unsafe {
        let base: u64 = rd(manager + 0x2008);
        for k in 0..0x400u64 {
            let mut w: u64 = rd(manager + 8 + 8 * k);
            while w != 0 {
                f(base + (k * 64 + w.trailing_zeros() as u64) * 0x20);
                w &= w - 1;
            }
        }
    }
}

/// What textures take together when all that is looked at is so many levels coarser than wished for.
const COARSER: [f32; 7] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0];
/// Bytes that stay free in the engine's memory beside what it wants free itself, so that something is there for what is looked at next.
const SPARE: u64 = 160 << 20;

/// How much memory textures may take in all: the budget, less some for what comes on top; and what the engine's own memory has left beside what they take `now`. (Below 220 MiB
/// free nothing loads any more until some more are free, and with a budget overdrawn it throws parts out by force, the ones looked at too, which then come again: five times a second at the
/// thirteenth colossus.)
unsafe fn room(now: u64) -> u64 {
    // SAFETY: the engine's function that counts its free pages, and its variables, there since its start.
    unsafe {
        let free: extern "sysv64" fn() -> i64 = std::mem::transmute(base() + 0x199d0);
        let variable = |at: u64| (rd::<u32>(rd::<u64>(base() + at)) as u64) << 20;
        let keeps = variable(RESERVE) + variable(RECOVERY) + SPARE;
        let budget = super::pool::budget();
        // (An eighth of what comes and goes: the small levels are always there.)
        let own = super::pool::own().min(budget);
        (budget - (budget - own) / 8).min((now + free().max(0) as u64).saturating_sub(keeps))
    }
}
/// Where the engine finds `texturePoolReserveSystemMemMiBs` and `texturePoolLowMemRecoverySizeMiBs`.
const RESERVE: u64 = 0x2EE22B0;
const RECOVERY: u64 = 0x2EE2388;

/// `native wishes list`: into the log, which textures take how much, with what is wished of them.
pub static LIST: AtomicBool = AtomicBool::new(false);
unsafe fn list(all: &[One], s: &State) {
    // SAFETY: the engine's textures, on the thread that works on them.
    unsafe {
        let mut l: Vec<(u64, String)> = Vec::new();
        let mut sums = [[0u64; 3]; 2];
        for o in all {
            let [wanted, has, most, least]: [u8; 4] = rd(o.slot + 0xA);
            let pinned = rd::<i32>(o.texture + PINNED);
            let b = [has, most, least].map(|p| bytes(o.texture, p as u64));
            sums[(pinned >= 1) as usize].iter_mut().zip(b).for_each(|(s, b)| *s += b);
            let name: u64 = rd(o.texture + NAME);
            let x = &s.seen[&o.texture];
            let v = x.now.min(x.before);
            let level = if v != f32::MAX { format!("{v:.1}") } else { o.level.map_or("-".into(), |l| format!("({l:.1})")) };
            let name = if name == 0 { "?".into() } else { crate::hle::cstr(name as *const u8).to_string() };
            l.push((b[0], format!("{:6} KiB part {has} of {least}..{most} (wants {wanted}), {} kept whole, wish {level}, {name}", b[0] >> 10, pinned)));
        }
        crate::info!(
            "native: textures in parts, MiB there, whole, at their least: {:?}; and those kept whole: {:?}",
            sums[0].map(|b| b >> 20),
            sums[1].map(|b| b >> 20)
        );
        l.sort_by_key(|x| std::cmp::Reverse(x.0));
        l.iter().take(150).for_each(|x| crate::info!("native:   {}", x.1));
    }
}

struct One {
    slot: u64,
    texture: u64,
    level: Option<f32>,
    /// The part that takes, and whether there is room for the whole texture.
    asked: u8,
    whole: bool,
}

/// The engine has the card's counts and works out which parts it wants.
extern "sysv64" fn counted(manager: u64) {
    let Some(w) = &core().wishes else {
        if let Some(f) = own::counted() {
            f(manager);
        }
        return;
    };
    let mut s = STATE.lock();
    let s = s.get_or_insert_default();
    s.frames += 1;
    let Some(l) = w.newest() else { return };
    let turned = s.turned.is_none_or(|t| t.elapsed() > WINDOW);
    if turned {
        s.turned = Some(Instant::now());
        s.seen.values_mut().for_each(|x| (x.before, x.now) = (x.now, f32::MAX));
    }
    let frames = std::mem::take(&mut s.frames);
    s.families.clear();
    let how = HOW.load(Relaxed);
    let mut all: Vec<One> = Vec::with_capacity(2048);
    let mut c = [0u64; 10];
    // SAFETY: the engine's slots and textures, as its own function finds them.
    unsafe {
        // What is wished of each, and of each family.
        slots(manager, |slot| {
            let t: u64 = rd(slot);
            let id = super::textures::id(t);
            let new = || {
                let name: u64 = rd(t + NAME);
                Seen { texture: t, id, now: f32::MAX, before: f32::MAX, family: if name == 0 { 0 } else { family(crate::hle::cstr(name as *const u8)) } }
            };
            let x = s.seen.entry(t).or_insert_with(new);
            if x.id != id {
                *x = new();
            }
            if let Some((first, levels)) = core().textures.entries(id) {
                if let Some(v) = l.of(first, levels) {
                    x.now = x.now.min(v);
                }
            }
            let v = x.now.min(x.before);
            let v = if how == WHOLE && v != f32::MAX { 0.0 } else { v };
            if v != f32::MAX {
                let e = s.families.entry(x.family).or_insert(f32::MAX);
                *e = e.min(v);
            }
            all.push(One { slot, texture: t, level: (v != f32::MAX).then_some(v), asked: 0, whole: false });
        });
        let (mut now, mut least) = (0, 0);
        let mut taken = [0u64; COARSER.len()];
        for o in &mut all {
            now += bytes(o.texture, rd::<u8>(o.slot + 0xB) as u64);
            c[1] += o.level.is_some() as u64;
            if o.level.is_none() {
                o.level = s.families.get(&s.seen[&o.texture].family).copied();
                c[2] += o.level.is_some() as u64;
            }
            match o.level {
                Some(l) => COARSER.iter().zip(&mut taken).for_each(|(b, n)| *n += bytes(o.texture, part(o.slot, o.texture, l + b))),
                None => least += bytes(o.texture, rd::<u8>(o.slot + 0xD) as u64),
            }
        }
        let more = (taken[0] + least).min(super::pool::budget()).saturating_sub(now);
        WANTED.store((more as f64 * super::pool::EACH) as u64, Relaxed);
        let may = room(now);
        // All of it a little coarser where not even what is looked at fits, but no more than helps. (Back at once, to the next but one step where it fits only just.)
        let last = COARSER.len() - 1;
        let fits = |k: usize, of: u64| taken[k] + least <= of || taken[k] <= taken[last] / 16 * 17;
        let best = (0..last).find(|&k| fits(k, may)).unwrap_or(last);
        s.coarser = if best >= s.coarser { best } else { (0..s.coarser).find(|&k| fits(k, may / 20 * 19)).unwrap_or(s.coarser).min(best + 1) };
        if how == WHOLE {
            s.coarser = 0;
        }
        if LIST.swap(false, Relaxed) {
            list(&all, s);
        }
        // (0x20603a: the engine is short of memory and lets nothing grow.)
        let grow = rd::<u8>(manager + 0x20603a) == 0;
        let need = taken[s.coarser];
        for o in &mut all {
            o.asked = o.level.map_or(rd::<u8>(o.slot + 0xD) as u64, |l| part(o.slot, o.texture, l + COARSER[s.coarser])) as u8;
            let has: u8 = rd(o.slot + 0xB);
            c[3] += o.level.is_none() as u64;
            c[4] += (o.level.is_some() && has < o.asked) as u64;
            c[5] += (o.level.is_some() && has > o.asked) as u64;
        }
        super::pool::pace(c[4] > 0);
        // Where there is room left, larger parts than asked for too, of whatever texture: what is there stays before others come, then the small ones first. What was needed in the last
        // seconds is kept back: what is looked at changes with every turn of the camera, and these would go and come with it.
        let gone = s.at.replace(Instant::now()).map_or(0.0, |t| t.elapsed().as_secs_f64());
        s.needed = need.max(s.needed - (s.needed.saturating_sub(need) as f64 * (gone / 15.0).min(1.0)) as u64);
        let mut left = may.saturating_sub(s.needed + least);
        let mut rest: Vec<_> = (0..all.len())
            .filter_map(|i| {
                let o = &all[i];
                let [has, most]: [u8; 2] = rd(o.slot + 0xB);
                let more = bytes(o.texture, most as u64).saturating_sub(bytes(o.texture, o.asked as u64));
                (more > 0 && how != ONLY).then_some((has < most, more, i))
            })
            .collect();
        rest.sort_unstable();
        for (_, more, i) in rest {
            if more <= left {
                left -= more;
                all[i].whole = true;
                c[7] += all[i].level.is_none() as u64;
            }
        }
        all.iter().for_each(|o| want(o, s.coarser, frames, grow));
        (c[0], c[6], c[8], c[9]) = (all.len() as u64, need, may, (COARSER[s.coarser] * 10.0) as u64);
        // (Textures long gone.)
        if turned && s.seen.len() > all.len() * 2 + 256 {
            let there: std::collections::HashSet<u64> = all.iter().map(|o| o.texture).collect();
            s.seen.retain(|_, x| there.contains(&x.texture));
        }
    }
    COUNTS.iter().zip(c).for_each(|(a, b)| a.store(b, Relaxed));
}

/// The part of a texture whose levels reach to the one wished for, or as near as it may have.
unsafe fn part(slot: u64, t: u64, level: f32) -> u64 {
    // SAFETY: the caller's word.
    unsafe {
        let [most, least]: [u8; 2] = rd(slot + 0xC);
        if rd::<i32>(t + PINNED) >= 1 {
            return most as u64;
        }
        let parts: u64 = rd(t + PARTS);
        let n = (rd::<u64>(t + PARTS + 8) - parts) / 0x50;
        // (A little earlier than needed: levels are blended.)
        let l = (level - 0.1).floor().max(0.0) as u32;
        let k = (0..n).find(|&k| rd::<u16>(parts + k * 0x50) as u32 <= l).unwrap_or(n.saturating_sub(1));
        (k as u8).clamp(least.min(most), most) as u64
    }
}

/// Tells a slot which part is wanted, as the engine's 0x13a1e0 does by the card's counts (there a texture looked at at its largest level always tried the next one, since the card can't
/// say that it would like a larger one than there is; ours can). A slot: +0xA the part wanted, +0xB the part it has, +0xC and +0xD the most and the least it may have, +0x10 and +0x14
/// how much it needs to grow and how much it could shrink, +0x18 for how many frames it has been wanted so.
unsafe fn want(o: &One, coarser: usize, frames: u32, grow: bool) {
    // SAFETY: the caller's word.
    unsafe {
        let (slot, t) = (o.slot, o.texture);
        let [wanted, has, most, _]: [u8; 4] = rd(slot + 0xA);
        let part = if o.whole { most } else { o.asked };
        if rd::<i32>(t + PINNED) >= 1 {
            wr(slot + 0x10, u64::MAX);
        } else {
            let parts: u64 = rd(t + PARTS);
            let n = (rd::<u64>(t + PARTS + 8) - parts) / 0x50;
            let there = if n == 0 { 0 } else { rd::<u16>(parts + (has as u64).min(n - 1) * 0x50) as u32 };
            let [w, h]: [u32; 2] = rd(t + SIZE);
            let area = |l: u32| (w >> l.min(15)) as u64 * (h >> l.min(15)) as u64;
            let l = o.level.map(|l| (l + COARSER[coarser] - 0.1).floor().max(0.0) as u32);
            // (What is looked at and misses most levels comes first, and of those the largest; what is only wanted because there is room after all others, the small ones first.)
            let grows = match l {
                Some(l) if has < o.asked => 0x0100_0000 | (there.saturating_sub(l) << 20 | (area(l.min(there)) >> 8).min(0xF_FFFF) as u32).min(0xFF_FFFF),
                _ if has < part => 1 + (0xF_FFFF - (area(0) >> 8).min(0xF_FFFE) as u32),
                _ => 0,
            };
            // (What nobody looks at goes before all others, as on the console: the uppermost bit.)
            let shrinks = l.map_or((has.min(7) as u32) << 28 | 0x8000_0000, |l| (area(there) - area(l.max(there))).min(0xFFF_FFFF) as u32);
            wr(slot + 0x10, [grows, shrinks]);
        }
        if part == wanted {
            wr(slot + 0x18, rd::<u32>(slot + 0x18).saturating_add(frames));
        } else {
            wr(slot + 0x18, 1u32);
            if part < wanted || grow {
                wr(slot + 0xA, part);
            }
        }
    }
}
/// How much memory a texture takes with a part (each lies in front of the smaller ones: +8 of a part's record; +0x1AC the smallest ones' size), as the engine's 0x98e20 has it.
unsafe fn bytes(t: u64, part: u64) -> u64 {
    // SAFETY: the engine's texture.
    unsafe {
        let parts: u64 = rd(t + PARTS);
        if parts == 0 || rd::<u64>(t + PARTS + 8) == parts {
            return 0;
        }
        let at = |k: u64| rd::<u64>(parts + k * 0x50 + 8) & !0xFFFF;
        (at(0) + rd::<u32>(t + 0x1AC) as u64).saturating_sub(at(part))
    }
}

#[cfg(test)]
mod tests {
    use super::family;

    #[test]
    fn materials_by_their_textures_names() {
        let a = family("$/textures/objects/foliage/plants/_ps4/obj_fern_03_col.ctxr");
        assert_eq!(a, family("$/textures/objects/foliage/plants/_ps4/obj_fern_03_alpha.ctxr"));
        assert_eq!(a, family("$/textures/objects/foliage/plants/_ps4/obj_fern_03_rgh_e808be8d.ctxr"));
        assert_ne!(a, family("$/textures/objects/foliage/plants/_ps4/obj_fern_04_col.ctxr"));
    }
}
