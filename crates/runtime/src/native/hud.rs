//! How large the HUD and the menus are, how far they stay from the picture's edges, and how wide the HUD spreads on screens wider than 16:9.
//!
//! The engine lays all of that out by one record of its UI manager (+0x90): how many units high the screen is (1080), its size in points, and which part of it is safe (the
//! console's setting for televisions, 0.9 to 1). Elements hang on the safe part's edges and corners, so the numbers alone move and size them. Each frame the manager brings the
//! HUD's scenes and then the menus' up to date (0x244270, two loops at its end), and lays them all out by their priority (0x245120); what they show goes into a list, which is
//! drawn a frame later (0x23b870) by the record's numbers. So before each scene the record gets the numbers that scene is for (`updates`, `lays`), which part of the list is
//! whose is noted, and each part is drawn by its own (`draw`), from a copy of the record: the next frame's layout goes on meanwhile. (Read and tried 2026-12-24.)

use super::patch::{own, rd, wr};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// The players' choices: percent of the game's size; percent of the picture's width and height kept free at each edge; the HUD's shape on wider screens (`WIDE`).
pub static HUD: AtomicU32 = AtomicU32::new(100);
pub static MENUS: AtomicU32 = AtomicU32::new(100);
pub static EDGES: AtomicU32 = AtomicU32::new(0);
/// Its width by its height in thousandths; 0: as the menus, 16:9.
pub static WIDE: AtomicU32 = AtomicU32::new(0);
/// The black bars of cutscenes: 0 where the picture isn't wider than what they leave (2.16 to 1), 1 always, 2 never.
static BARS: AtomicU32 = AtomicU32::new(0);

own! {
    numbers(also): 0x23b5f0, fn(u64, u64, u64), numbers;
    clear(also): 0x23ab10, fn(u64), clear;
    over(also): 0x23b270, fn(u64), over;
    draw(also): 0x23b870, fn(u64, u64, u64), draw;
    mark(also): 0x1649d0, fn(u64, u64, u64, u64, u64, u64, u64, u64, u64), mark;
}

/// The record's place in the UI manager and its size.
const RECORD: u64 = 0x90;
const SIZE: usize = 0x4B0;
/// What of it the drawing changes: its stacks of clips (pushed by 0x23c7c0), side pictures (0x23d5b0) and what is mirrored (0x23e820), each where it begins, ends and may grow to, and the three
/// side pictures' targets as the drawing holds them (0x2394d0). Between those lies what the next frame's layout changes meanwhile: its own two stacks (+0x1a0, +0x1c0), and for each side picture the
/// targets it goes by, which are others after a change of size (0x23ae20). (Until 2026-12-27 all from 0x180 to 0x480 was put back after the drawing: the layout's references to the old size's
/// targets with it, which it had just let go, and the game ended there a frame or a minute later. Found by the release's own tour.)
const DRAWS: [std::ops::Range<usize>; 6] = [0x180..0x198, 0x1E0..0x1F8, 0x200..0x218, 0x2D8..0x2F0, 0x398..0x3B0, 0x458..0x470];
/// The two lists being filled.
const LISTS: [u64; 2] = [0x30, 0xD8];
/// Where the engine keeps the safe part once more.
const SAFE_TOO: u64 = 0x2EA8EE8 + 0x504;

/// The numbers of the record: units the screen is high, its size in points, how much of it is safe.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Numbers {
    units: u32,
    size: [f32; 2],
    safe: f32,
}
impl Numbers {
    /// # Safety
    /// `r` is a record of the engine's.
    unsafe fn read(r: u64) -> Numbers {
        unsafe { Numbers { units: rd(r), size: rd(r + 4), safe: rd(r + 0x14) } }
    }
    /// # Safety
    /// As `read`. `drawn`: the size it is drawn by (the last frame's), too.
    unsafe fn write(&self, r: u64, drawn: bool) {
        unsafe {
            wr(r, self.units);
            wr(r + 4, self.size);
            if drawn {
                wr(r + 0xC, self.size);
            }
            wr(r + 0x14, self.safe);
        }
    }
}

/// Whose numbers a scene is laid out and drawn by; or it isn't drawn at all.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum By {
    Menus,
    Hud,
    Nobody,
}

/// The scenes of a frame as they went into the lists: how far each list was after each of them, and whose numbers it was laid out by.
struct Part {
    lists: [u64; 2],
    scenes: Vec<([u64; 2], By)>,
    menus: Numbers,
    hud: Numbers,
    /// Where the HUD's points begin in the picture, when that isn't where the menus' do.
    at: Option<[f32; 2]>,
}
static NOW: Mutex<Option<Part>> = Mutex::new(None);
static PARTS: Mutex<Vec<Part>> = Mutex::new(Vec::new());

fn safe() -> f32 {
    1.0 - 0.02 * EDGES.load(Relaxed).min(20) as f32
}

pub(super) fn units(percent: u32) -> u32 {
    (108000.0 / percent.clamp(25, 400) as f32).round() as u32
}

/// Told the record its screen for this frame: the safe part and the menus' units are the player's.
extern "sysv64" fn numbers(r: u64, size: u64, safe_: u64) {
    if let Some(f) = own::numbers() {
        f(r, size, safe_);
    }
    // SAFETY: the engine's record, just written.
    unsafe {
        let s = safe();
        if s < 1.0 {
            wr(r + 0x14, s);
            wr(super::patch::base() + SAFE_TOO, [s, s]);
        }
        wr(r, units(MENUS.load(Relaxed)));
    }
}

/// The HUD's numbers beside the menus': its size, and on a wider screen as much of the picture as the player gives it.
fn huds(m: &Numbers) -> (Numbers, Option<[f32; 2]>) {
    let own = Numbers { units: units(HUD.load(Relaxed)), ..*m };
    let wide = WIDE.load(Relaxed);
    let Some(o) = crate::title_patches::over().filter(|o| wide > 0 && o.canvas != o.target) else { return (own, None) };
    // As wide (or, on a higher screen, as high) as asked, at least the menus' part and at most the whole picture.
    let (tw, th) = (o.target.0 as f32, o.target.1 as f32);
    let (cw, ch) = (o.canvas.0 as f32, o.canvas.1 as f32);
    let (w, h) = if tw > cw { ((ch * wide as f32 / 1000.0).clamp(cw, tw), ch) } else { (cw, th) };
    let k = ch / 1080.0 * HUD.load(Relaxed) as f32 / 100.0;
    (Numbers { units: (h / k).round() as u32, size: [w, h], safe: m.safe }, Some([(tw - w) / 2.0, (th - h) / 2.0]))
}

fn length(list: u64) -> u64 {
    // SAFETY: a list of the engine's: where it begins and where it ends.
    if list == 0 { 0 } else { unsafe { rd::<u64>(list + 8) - rd::<u64>(list) } }
}

/// How often scenes are still told (`tell`).
static TELL: AtomicU32 = AtomicU32::new(0);

/// `native hud scenes`: the scenes of the next frame in the log.
fn tell(what: &str, scene: u64, hud: bool) {
    // SAFETY: a scene of the engine's: a hash of its name, then the name.
    let name: [u8; 16] = unsafe { rd(scene + 4) };
    let n = name.iter().position(|c| *c == 0).unwrap_or(16);
    crate::info!("native: hud: {what} {}{}", String::from_utf8_lossy(&name[..n]), if hud { " (the HUD's)" } else { "" });
}

/// What covers the whole picture though it is among the HUD's scenes: fades, a cutscene's bars, what lies behind menus. (Their names' beginnings.)
const COVERS: [&[u8]; 3] = [b"FadeWrapper", b"BarsWrapper", b"BlurredBackgro"];

/// Whether a cutscene gets its bars.
fn bars() -> bool {
    match BARS.load(Relaxed) {
        0 => crate::title_patches::over().is_none_or(|o| (o.target.0 as f32) < 2.1 * o.target.1 as f32),
        n => n == 1,
    }
}

/// Whether a scene is the HUD's: one of those shown while playing, not a menu's.
fn huds_scene(manager: u64, scene: u64) -> bool {
    // SAFETY: the manager's list of scenes beside the menus', 0x20 bytes each; a scene's name behind its hash.
    unsafe {
        let (b, e): (u64, u64) = (rd(manager + 0x630), rd(manager + 0x638));
        let name: [u8; 16] = rd(scene + 4);
        (b..e).step_by(0x20).any(|x| rd::<u64>(x) == scene) && !COVERS.iter().any(|c| name.starts_with(c))
    }
}

/// A scene is about to be brought up to date (`entry`: where the manager has it from): by its own numbers.
extern "sysv64" fn updates(manager: u64, entry: u64) {
    // SAFETY: the engine's record, on the thread that lays out; the entry's first word is the scene.
    unsafe {
        let r = manager + RECORD;
        let scene: u64 = rd(entry);
        let hud = huds_scene(manager, scene);
        let menus = menus_of(&Numbers::read(r));
        if TELL.load(Relaxed) > 0 {
            tell("updates", scene, hud);
        }
        if hud { huds(&menus).0 } else { menus }.write(r, false);
    }
}

/// How far what is being drawn is moved in the picture, in points (two numbers' bits; `draw`).
static MOVED: AtomicU64 = AtomicU64::new(0);

/// A mark at a point of the world, the bow's: from one corner to the other, in points. The engine projects the point and counts its place over the whole picture, while all that is drawn here lies by the
/// canvas and is moved there. So much is taken off again. (Until 2026-12-31 the bow's mark stood as far beside the arrow's way on wider screens as the canvas begins: 320 points at 2560 x 1080.)
extern "sysv64" fn mark(ui: u64, from: u64, to: u64, a: u64, b: u64, colour: u64, picture: u64, z: u64, r: u64) {
    let Some(f) = own::mark() else { return };
    let m = MOVED.load(Relaxed);
    let (dx, dy) = (f32::from_bits(m as u32), f32::from_bits((m >> 32) as u32));
    // SAFETY: the engine's two corners.
    let [from, to] = [from, to].map(|p| unsafe { rd::<[f32; 2]>(p) }).map(|[x, y]| [x - dx, y - dy]);
    f(ui, from.as_ptr() as u64, to.as_ptr() as u64, a, b, colour, picture, z, r)
}

/// The lists are begun anew: the layout of the frame's scenes comes next.
extern "sysv64" fn clear(r: u64) {
    // SAFETY: as `updates`; the menus' numbers, whatever scene was brought up to date last.
    unsafe {
        let m = Numbers::read(r);
        let menus = menus_of(&m);
        menus.write(r, false);
        if let Some(f) = own::clear() {
            f(r);
        }
        let (hud, at) = huds(&menus);
        *NOW.lock() = Some(Part { lists: LISTS.map(|o| rd::<u64>(r + o)), scenes: Vec::new(), menus, hud, at });
    }
}

/// The menus' numbers, from whichever stand in the record.
fn menus_of(m: &Numbers) -> Numbers {
    let size = crate::title_patches::over().map_or(m.size, |o| [o.canvas.0 as f32, o.canvas.1 as f32]);
    Numbers { units: units(MENUS.load(Relaxed)), size, safe: m.safe }
}

/// A scene is about to be laid out and put into the lists.
extern "sysv64" fn lays(manager: u64, entry: u64) {
    let mut now = NOW.lock();
    let Some(p) = now.as_mut() else { return };
    // SAFETY: as `updates`.
    unsafe {
        let scene: u64 = rd(entry);
        let hud = huds_scene(manager, scene);
        if TELL.load(Relaxed) > 0 {
            tell("lays out", scene, hud);
        }
        // (The one before it ends here.)
        let l = p.lists.map(length);
        if let Some(s) = p.scenes.last_mut() {
            s.0 = l;
        }
        let name: [u8; 16] = rd(scene + 4);
        let cover = COVERS.iter().position(|c| name.starts_with(c));
        // (No bars where none are wanted; and no menu behind one of the port's boxes, only what blurs the game.)
        let by = match cover {
            _ if hud => By::Hud,
            Some(1) if !bars() => By::Nobody,
            None if crate::ask::is_open() => By::Nobody,
            _ => By::Menus,
        };
        p.scenes.push((l, by));
        if hud { p.hud } else { p.menus }.write(manager + RECORD, false);
    }
}

/// All are laid out; what comes now lies over them.
extern "sysv64" fn over(r: u64) {
    if let Some(mut p) = NOW.lock().take() {
        // SAFETY: as `updates`.
        unsafe { p.menus.write(r, false) };
        let l = p.lists.map(length);
        if let Some(s) = p.scenes.last_mut() {
            s.0 = l;
        }
        let mut k = PARTS.lock();
        k.retain(|x| x.lists != p.lists);
        if k.len() >= 6 {
            k.remove(0);
        }
        k.push(p);
    }
    if TELL.load(Relaxed) > 0 {
        TELL.fetch_sub(1, Relaxed);
    }
    if let Some(f) = own::over() {
        f(r);
    }
}

/// A list is drawn: each scene's part by the numbers it was laid out by.
extern "sysv64" fn draw(record: u64, list: u64, r: u64) {
    let Some(f) = own::draw() else { return };
    let found = if list == 0 {
        None
    } else {
        PARTS.lock().iter().find_map(|p| p.lists.iter().position(|&l| l == list).map(|k| (p.scenes.iter().map(|s| (s.0[k], s.1)).collect::<Vec<_>>(), p.menus, p.hud, p.at)))
    };
    // SAFETY: the engine's record, list and render context, on the thread that draws.
    unsafe {
        let Some((scenes, menus, hud, at)) = found else { return f(record, list, r) };
        let (b, e) = (rd::<u64>(list), rd::<u64>(list + 8));
        // Neighbours by the same numbers are drawn together.
        let (mut parts, mut from) = (Vec::<(u64, u64, By)>::new(), b);
        for (to, by) in scenes.into_iter().map(|(to, by)| ((b + to).min(e), by)).chain([(e, By::Menus)]) {
            if to <= from {
                continue;
            }
            match parts.last_mut() {
                Some(l) if l.2 == by => l.1 = to,
                _ => parts.push((from, to, by)),
            }
            from = to;
        }
        parts.retain(|p| p.2 != By::Nobody);
        if at.is_some() {
            // (The HUD wider than the menus' canvas: over them, after what covers all of it has been carried on to the sides.)
            parts.sort_by_key(|p| p.2);
        }
        // (All that is safe is counted from the whole picture's edges, not the canvas's: put right.)
        let o = crate::title_patches::over();
        let shift = |n: &Numbers, at: [f32; 2]| o.map(|o| [at[0] + (n.size[0] - o.target.0 as f32) * (1.0 - n.safe) / 2.0, at[1] + (n.size[1] - o.target.1 as f32) * (1.0 - n.safe) / 2.0]);
        let canvas = o.map_or([0.0; 2], |o| [o.at.0 as f32, o.at.1 as f32]);
        let mut c = super::calls::of(rd(r));
        let (mut copy, mut carried) = ([0u64; SIZE / 8], false);
        for (from, to, by) in parts {
            let is_hud = by == By::Hud;
            std::ptr::copy_nonoverlapping(record as *const u8, copy.as_mut_ptr() as *mut u8, SIZE);
            let own = copy.as_mut_ptr() as u64;
            let n = if is_hud { hud } else { menus };
            n.write(own, true);
            (wr(list, from), wr(list + 8, to));
            if let Some(c) = c.as_deref_mut() {
                if is_hud && at.is_some() && !std::mem::replace(&mut carried, true) {
                    c.spread_bound();
                }
                // (A menu in the second list: its veil covers the HUD of the first, at the sides too.)
                if !is_hud {
                    c.carried = false;
                }
                c.moved = shift(&n, if is_hud { at.unwrap_or(canvas) } else { canvas });
                let [x, y] = c.moved.unwrap_or_default();
                MOVED.store(x.to_bits() as u64 | (y.to_bits() as u64) << 32, Relaxed);
            }
            f(own, list, r);
            for d in DRAWS {
                std::ptr::copy_nonoverlapping((own as *const u8).add(d.start), (record as *mut u8).add(d.start), d.len());
            }
        }
        if let Some(c) = c {
            c.moved = None;
        }
        (wr(list, b), wr(list + 8, b));
    }
}

/// A point of the menus' canvas (1920 by 1080, as the mouse's pointer is told) in the menus' units.
pub fn point(x: f32, y: f32) -> (f32, f32) {
    let (s, k) = (1.0 - safe(), units(MENUS.load(Relaxed)) as f32 / 1080.0);
    ((x - 960.0 * s) * k, (y - 540.0 * s) * k)
}

/// Where the manager calls each scene to be brought up to date (the HUD's, the menus') and to be laid out, with the bytes there.
const CALLS: [(u64, &[u8]); 3] = [(0x244f90, &[0x48, 0x8b, 0x03, 0x4c, 0x89, 0xf6]), (0x244fc8, &[0x49, 0x8b, 0x04, 0x24, 0x4c, 0x89, 0xf6]), (0x245360, &[0x48, 0x8b, 0x03, 0x4c, 0x89, 0xf6])];

fn code(at: u64, which: usize) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let e = |e: iced_x86::IcedError| e.to_string();
    let mut a = CodeAssembler::new(64).map_err(e)?;
    // (Between two calls: only the registers a function keeps hold anything.)
    match which {
        0 => a.mov(rdi, qword_ptr(rbp - 0x1C0)).and_then(|_| a.mov(rsi, rbx)),
        1 => a.mov(rdi, qword_ptr(rbp - 0x1C0)).and_then(|_| a.mov(rsi, r12)),
        _ => a.mov(rdi, r13).and_then(|_| a.mov(rsi, rbx)),
    }
    .map_err(e)?;
    crate::pcmenu::hooks::call_aligned(&mut a, if which < 2 { updates as extern "sysv64" fn(u64, u64) as usize as u64 } else { lays as extern "sysv64" fn(u64, u64) as usize as u64 })?;
    a.assemble(at).map_err(e)
}

/// Puts it in place, with the player's choices.
pub fn install(p: &mut crate::patch::Patcher) {
    let s = crate::config::settings();
    set("hud_size", &s.hud_size.to_string());
    set("menu_size", &s.menu_size.to_string());
    set("edge_distance", &s.edge_distance.to_string());
    set("hud_width", s.hud_width.key());
    set("cutscene_bars", s.cutscene_bars.key());
    if std::env::var("SOTC_HUD").is_ok_and(|v| v == "0") {
        return;
    }
    let l = table();
    if super::patch::install(p, &l) < l.len() {
        return;
    }
    for (i, c) in CALLS.iter().enumerate() {
        if let Err(e) = p.detour(c.0, c.1, |t| code(t, i)) {
            crate::warn!("native: the HUD's size and place: {e}");
        }
    }
}

/// A row of the PC menu's, as settings.txt has it: at once.
pub fn set(key: &str, value: &str) {
    let n = |d: u32| value.trim_end_matches('%').trim().parse().unwrap_or(d);
    match key {
        "scenes" => TELL.store(1, Relaxed),
        "hud_size" => HUD.store(n(100), Relaxed),
        "menu_size" => MENUS.store(n(100), Relaxed),
        "edge_distance" => EDGES.store(n(0), Relaxed),
        "cutscene_bars" => BARS.store(match value { "on" => 1, "off" => 2, _ => 0 }, Relaxed),
        "hud_width" => WIDE.store(match value { "21:9" => 2370, "32:9" => 3556, "full" => 100_000, _ => 0 }, Relaxed),
        _ => crate::warn!("native: hud {key}?"),
    }
}
