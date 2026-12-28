//! The mouse pointer in the title's menus: the cursor shown over the window
//! while a menu is open, the menu row under it selected at once, a click
//! confirming it (on a row's value: the next one; on its arrows: a step), a
//! bar set where it is clicked and drawn along while the button is held, a long
//! list's scroll bar as well, the map and the gallery's pictures moved by hand
//! and made larger by the wheel.
//!
//! The title's menus are menu grids (CCPLdrUIBehaviorMenuGrid): each frame it
//! draws every visible grid through 0x3225e0 (hooked: the grids seen are
//! recorded); a grid holds its selectable items (UI elements) at +0xF0..+0xF8,
//! the selected one's index at +0x190 and its scroll offset in canvas pixels at
//! +0x1E4 (runs 20261101-123525, -124433: memory before and after presses). An
//! element's place on the 1920 x 1080 UI canvas is the sum of its own and its
//! parents' local positions ([+0x1B0] the parent; [+0x1E4] + [+0x1F4] the
//! position, [+0x1EC] + [+0x1FC] the size: the title's own getters 0x312ff0 and
//! 0x3127b0).
//!
//! What changes something is done where the title does it itself, on the
//! thread of its menus, by functions of ours in front of its own (`own!`): a
//! grid's step for its input (0x322780; it moves to an item with 0x3231e0, by
//! which the title's sounds, scrolling and highlights follow), a row's
//! (0x333070), a bar's step for each frame (0x35aef0), the map's and the
//! picture viewer's input (0x4b4c20, 0x4f25e0). Where a grid doesn't answer,
//! the pad's cross moves the selection, one row a press.
//!
//! An item's element is its value where it has one, a bar or a word between
//! two arrows (300 x 32, the arrows 22 to its left and 19 to its right); the
//! element its grid lies in (+0xA8) is as wide as the whole rows.

use crate::native::patch::{base, own, rd, wr};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

own! {
    grid_input(also): 0x322780, fn(u64, u64) -> i32, grid_input;
    row_input(also): 0x333070, fn(u64, u64) -> u64, row_input;
    bar(also): 0x35aef0, fn(u64, u64), bar;
    map_input(also): 0x4b4c20, fn(u64, u64) -> u32, map_input;
    picture_input(also): 0x4f25e0, fn(u64, u64) -> u64, picture_input;
    text(also): 0x23a220, fn(f32, u64, u64, u64, u64, u64, u64), text;
    lay(also): 0x323da0, fn(u64, u64, u64, u64), lay;
    show(also): 0x3237e0, fn(u64, u64, u8, u8), show;
}

/// Grids drawn lately: in which of the menus' passes, and when. (All that are shown are drawn once a pass, one a frame; a PC with too much to do takes a fifth of a second for one.)
static GRIDS: Mutex<Vec<(u64, u64, Instant)>> = Mutex::new(Vec::new());
/// The pass under way.
static PASS: AtomicU64 = AtomicU64::new(1);

/// Called by the hook at the grids' per-frame draw (0x3225e0, rdi = the grid).
pub extern "sysv64" fn grid_drawn(grid: u64) {
    let now = Instant::now();
    let mut g = GRIDS.lock();
    // (One that comes a second time begins the next pass.)
    if g.iter().any(|e| e.0 == grid && e.1 == PASS.load(Relaxed)) {
        PASS.fetch_add(1, Relaxed);
    }
    let pass = PASS.load(Relaxed);
    g.retain(|e| e.0 != grid && now.duration_since(e.2) < Duration::from_secs(2));
    g.push((grid, pass, now));
}
/// Those shown now, the latest first.
fn shown() -> Vec<u64> {
    let mut l: Vec<(u64, u64, Instant)> = GRIDS.lock().iter().filter(|e| e.1 + 1 >= PASS.load(Relaxed) && e.2.elapsed() < Duration::from_secs(1)).copied().collect();
    l.sort_by(|a, b| b.2.cmp(&a.2));
    l.into_iter().map(|e| e.0).collect()
}

fn read<T: Copy>(addr: u64) -> Option<T> {
    // (Guest memory only: a grid freed meanwhile is still mapped memory.)
    crate::mem::is_guest(addr, std::mem::size_of::<T>() as u64).then(|| unsafe { std::ptr::read_unaligned(addr as *const T) })
}

fn vec2(addr: u64) -> Option<(f32, f32)> {
    Some((read::<f32>(addr)?, read::<f32>(addr + 4)?))
}

/// An element's rectangle on the canvas: (x, y, w, h); None where it has no size.
fn rect(e: u64) -> Option<(f32, f32, f32, f32)> {
    lies(e).filter(|r| r.2 > 0.0 && r.3 > 0.0)
}
/// The same, whatever its size.
fn lies(e: u64) -> Option<(f32, f32, f32, f32)> {
    let (mut x, mut y) = (0f32, 0f32);
    let mut p = e;
    for _ in 0..64 {
        if p == 0 {
            break;
        }
        let (a, b) = (vec2(p + 0x1E4)?, vec2(p + 0x1F4)?);
        x += a.0 + b.0;
        y += a.1 + b.1;
        p = read::<u64>(p + 0x1B0)?;
    }
    let (s, d) = (vec2(e + 0x1EC)?, vec2(e + 0x1FC)?);
    let (w, h) = (s.0 + d.0, s.1 + d.1);
    (x.is_finite() && y.is_finite() && w >= 0.0 && h >= 0.0 && w < 4000.0 && h < 4000.0).then_some((x, y, w, h))
}

/// An element's marks and those of all it lies in up to `of` (0: to the last), as the title's 0x3129e0 has them: 2 hidden, 0x40 greyed (it takes no input).
fn marks_of(mut e: u64, of: u64) -> u32 {
    let mut m = 0;
    for _ in 0..64 {
        m |= read::<u32>(e + 0x1D8).unwrap_or(0);
        match read::<u64>(e + 0x1B0) {
            Some(up) if up != 0 && up != of => e = up,
            _ => break,
        }
    }
    m
}
const HIDDEN: u32 = 2;
const GREYED: u32 = 0x40;

/// A grid's items' rectangles (index order); None where unreadable, and for entries the title keeps hidden (they have places among the others).
fn items(grid: u64) -> Option<Vec<Option<(f32, f32, f32, f32)>>> {
    let (b, e) = (read::<u64>(grid + 0xF0)?, read::<u64>(grid + 0xF8)?);
    let n = e.checked_sub(b)? / 8;
    if n == 0 || n > 256 {
        return None;
    }
    let of = read::<u64>(grid + 0xA8).unwrap_or(0);
    let there = |e: &u64| *e != 0 && marks_of(*e, of) & HIDDEN == 0;
    Some((0..n).map(|i| read::<u64>(b + 8 * i).filter(there).and_then(lies)).collect())
}

pub struct Hover {
    pub grid: u64,
    pub index: usize,
    pub selected: usize,
    /// Its value between the arrows, where it has one.
    pub value: Option<(f32, f32, f32, f32)>,
}

/// The menus' rows span this much of the canvas across (labels from ~300,
/// value arrows to ~1515), where the element they lie in doesn't say.
const ROW_X: (f32, f32) = (250.0, 1600.0);
/// So far beside a value its arrows reach.
const ARROW: f32 = 48.0;
/// Rows a grid keeps in view (the Settings pages show 11).
const ROWS_IN_VIEW: f32 = 11.0;

/// A row's middle, by its element: a bar (300 x 32) or an answer (43 x 90) lies around it, a word between two arrows (300 x 0) at it; a small anchor (5 x 5 at x 1622 in the main menu,
/// run 20261101-130558; "Reset to Defaults") 20 above it.
fn middle(r: &(f32, f32, f32, f32)) -> f32 {
    if r.2 <= 12.0 {
        r.1 + 20.0
    } else {
        r.1 + r.3 / 2.0
    }
}

/// The item under a canvas point, in the grids shown now (the latest first). A row is a band around its middle (`middle`) as high as the
/// smallest distance between two; what lies below it up to the next one is its
/// own as well (the save's lines under Continue). Rows scrolled out of a grid's
/// view are left out: the view starts where the first row lies unscrolled and
/// holds `ROWS_IN_VIEW` rows. Of several in one row (a question's answers) it is
/// the one beside whose words the pointer is.
pub fn hover(cx: f32, cy: f32) -> Option<Hover> {
    // (An entry may be a small grid of its own, as Continue with its save's lines: the menu it stands in comes first.)
    let mut lists: Vec<(u64, Vec<Option<(f32, f32, f32, f32)>>)> = shown().into_iter().filter_map(|g| Some((g, items(g)?))).collect();
    lists.sort_by_key(|l| l.1.len() == 1);
    for (grid, list) in lists {
        // (Grids without a selection -- the legend's -- are not navigated. A page's rows
        // lie in a grid of their own, which is the one item of an outer one.)
        let Some(selected) = read::<i32>(grid + 0x190).filter(|&s| s >= 0) else { continue };
        if list.iter().flatten().any(|r| r.3 > 100.0) { continue }
        let around = read::<u64>(grid + 0xA8).and_then(rect).filter(|r| r.2 > 200.0);
        let across = around.map_or(ROW_X, |r| (r.0 - ARROW, r.0 + r.2 + ARROW));
        let scroll = read::<f32>(grid + 0x1E4).filter(|s| s.is_finite() && *s >= 0.0).unwrap_or(0.0);
        let mut rows: Vec<(usize, (f32, f32, f32, f32), f32)> = list.iter().enumerate().filter_map(|(i, r)| Some((i, (*r)?, middle(r.as_ref()?)))).collect();
        rows.sort_by(|a, b| a.2.total_cmp(&b.2));
        let Some(first) = rows.first().map(|r| r.2) else { continue };
        let apart = rows.windows(2).map(|w| w[1].2 - w[0].2).filter(|d| *d > 12.0).fold(f32::INFINITY, f32::min);
        let row_h = if apart < 400.0 { apart } else { rows.iter().map(|r| r.1.3).fold(45.0, f32::max) };
        let in_view = read::<u64>(grid + 0xA0).and_then(|m| Some((read::<u8>(m + 0xCC)?, read::<f32>(m + 0xD0)?))).filter(|m| m.0 != 0 && m.1 < 495.0).map_or(ROWS_IN_VIEW, |m| (m.1 / row_h).floor());
        let (top, bottom) = (first + scroll - 1.0, first + scroll + row_h * (in_view - 1.0) + 1.0);
        let Some(y) = rows.iter().rev().map(|r| r.2).find(|y| y - row_h / 2.0 <= cy).filter(|y| *y >= top && *y <= bottom) else { continue };
        let end = rows.iter().map(|r| r.2).find(|n| *n > y + 4.0).map_or(y + row_h / 2.0, |n| n - row_h / 2.0);
        if cy > end { continue }
        let here: Vec<(usize, (f32, f32, f32, f32))> = rows.iter().filter(|r| (r.2 - y).abs() <= 4.0).map(|r| (r.0, r.1)).collect();
        let away = |r: &(f32, f32, f32, f32)| (r.0 - cx).max(cx - r.0 - r.2).max(0.0);
        let found = match here.as_slice() {
            [] => None,
            [one] => (across.0..across.1).contains(&cx).then_some(*one),
            more => more.iter().copied().min_by(|a, b| away(&a.1).total_cmp(&away(&b.1))).filter(|x| away(&x.1) < 40.0),
        };
        if let Some((i, r)) = found {
            // (Not where the element is the whole row, as in the list of items, nor one of several.)
            let value = (here.len() == 1 && r.2 > 50.0 && around.is_some_and(|a| r.0 - a.0 > a.2 * 0.3)).then_some(r);
            return Some(Hover { grid, index: i, selected: selected as usize, value });
        }
    }
    None
}

/// What a click on the hovered row does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Act {
    None,
    Confirm,
    Left,
    Right,
    /// On its value: the next one, or what the row is there for where it has only one (a key to be changed).
    Value,
}

struct Target {
    grid: u64,
    index: usize,
    act: Act,
    since: Instant,
    /// The menus' pass then.
    pass: u64,
    steps: u32,
}
impl Target {
    /// The title's own grid has had its chance to take the selection: from here on the pad's cross does it.
    fn waited(&self) -> bool {
        self.since.elapsed() > ANSWERS && PASS.load(Relaxed) >= self.pass + 4
    }
}

static TARGET: Mutex<Option<Target>> = Mutex::new(None);
/// How long the title's own grid has to take the selection before the pad's cross does it, and four of the menus' passes.
const ANSWERS: Duration = Duration::from_millis(150);

/// Whether the row that is selected has more than one value, and in which pass it last said so.
static ROW: Mutex<Option<(bool, u64)>> = Mutex::new(None);
/// The selected row is to go on to its next value.
static NEXT: AtomicBool = AtomicBool::new(false);
/// The bars seen lately: which, and where they lie.
static BARS: Mutex<Vec<(u64, (f32, f32, f32, f32), u64)>> = Mutex::new(Vec::new());
fn on_bar(p: (f32, f32)) -> bool {
    BARS.lock().iter().any(|b| b.2 + 1 >= PASS.load(Relaxed) && over_bar(b.1, p))
}
/// (Its ends are easy to miss by a little.)
fn over_bar(r: (f32, f32, f32, f32), p: (f32, f32)) -> bool {
    (r.0 - 6.0..r.0 + r.2 + 6.0).contains(&p.0) && (r.1 - 4.0..r.1 + r.3 + 4.0).contains(&p.1)
}
/// A grid's scroll bar, where there is more in the list than is seen: where it lies, the share that is seen, how far that has gone. (The grid has it at +0x1C8: its element at +0xA8, the
/// two shares at +0xBC and +0xB8.)
fn scroll_bar(grid: u64) -> Option<((f32, f32, f32, f32), f32, f32)> {
    let s = read::<u64>(grid + 0x1C8).filter(|s| *s != 0)?;
    let seen = read::<f32>(s + 0xBC).filter(|v| (0.01..0.99).contains(v))?;
    let r = lies(read::<u64>(s + 0xA8)?).filter(|r| r.3 > 50.0)?;
    Some((r, seen, read::<f32>(s + 0xB8)?))
}
/// (It is 16 wide: a little beside it counts.)
fn beside(r: (f32, f32, f32, f32), p: (f32, f32)) -> bool {
    (r.0 - 12.0..r.0 + r.2 + 12.0).contains(&p.0) && (r.1 - 4.0..r.1 + r.3 + 4.0).contains(&p.1)
}
fn on_scroll_bar(p: (f32, f32)) -> bool {
    shown().into_iter().filter_map(scroll_bar).any(|b| beside(b.0, p))
}
/// The entry a list is drawn to by its scroll bar: the one as far down its entries as the pointer is down the bar, of those that can be marked.
fn drawn_to(grid: u64) -> Option<usize> {
    let r = scroll_bar(grid)?.0;
    let h = crate::window::hand();
    let place = |p: (f32, f32)| crate::native::menu_point(p.0, p.1);
    let (held, at) = (h.held.map(place)?, h.at.map(place)?);
    if !beside(r, held) {
        return None;
    }
    let (b, of) = (read::<u64>(grid + 0xF0)?, read::<u64>(grid + 0xA8).unwrap_or(0));
    let answers = |i: usize| {
        let Some(e) = read::<u64>(b + 8 * i as u64).filter(|e| *e != 0) else { return false };
        read::<u64>(e + 0x108) != read::<u64>(e + 0x100) && marks_of(e, of) & (HIDDEN | GREYED) == 0
    };
    let l: Vec<(usize, f32, bool)> = items(grid)?.iter().enumerate().filter_map(|(i, r)| Some((i, middle(r.as_ref()?), answers(i)))).collect();
    row_at(&l, ((at.1 - r.1) / r.3).clamp(0.0, 1.0))
}
/// The entry so far down a list (its number, its middle, whether it can be marked).
fn row_at(l: &[(usize, f32, bool)], part: f32) -> Option<usize> {
    let (a, b) = l.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |x, r| (x.0.min(r.1), x.1.max(r.1)));
    let half = (b - a) / l.len().saturating_sub(1).max(1) as f32 / 2.0;
    let y = a - half + part * (b - a + 2.0 * half);
    l.iter().filter(|r| r.2).min_by(|p, q| (p.1 - y).abs().total_cmp(&(q.1 - y).abs())).map(|r| r.0)
}

/// The canvas point of the previous read (hover follows the mouse only when it
/// moves: d-pad and keys keep the selection where they put it).
static LAST_POINT: Mutex<Option<(f32, f32)>> = Mutex::new(None);
/// The button being pressed and the frame its press (or release) began: a
/// press is held for `HOLD_FRAMES` frames and followed by as many released --
/// the title samples the pad once a frame, and may read it several times in
/// one.
static PRESS: Mutex<(u32, u64)> = Mutex::new((0, 0));
const HOLD_FRAMES: u64 = 2;

/// The pad buttons the pointer gives this read: toward the hovered row (or the
/// clicked one), then its click's button. `point`: the cursor on the canvas;
/// `click`: a left click since the last read.
pub fn buttons(point: Option<(f32, f32)>, click: bool) -> u32 {
    use sotc_config::bindings::{BTN_CROSS, BTN_DOWN, BTN_LEFT, BTN_RIGHT, BTN_UP};
    // (Counted in the game's samples of the pads: it samples them 60 times a second of its time,
    // not once a frame, and a press held for two frames at 170 a second fell between two samples: clicks were lost.)
    let frame = crate::bytime::samples();
    let mut t = TARGET.lock();
    // (The menus' own units, which their size and the distance from the edges change.)
    let point = point.map(|(x, y)| crate::native::menu_point(x, y));
    let moved = {
        let mut last = LAST_POINT.lock();
        // (The first point after a menu opens is where the cursor rests, not a
        // move: a mouse left over the window does not take the selection.)
        let m = match (*last, point) {
            (Some(a), Some(b)) => (a.0 - b.0).abs() + (a.1 - b.1).abs() > 0.5,
            _ => false,
        };
        *last = point;
        m
    };
    if let Some((cx, cy)) = point.filter(|_| moved || click) {
        let drawn = crate::window::hand().held.is_some_and(|p| on_scroll_bar(crate::native::menu_point(p.0, p.1)));
        if drawn || on_scroll_bar((cx, cy)) {
            // (Nothing under it is marked or clicked; the list goes where its bar is drawn: `grid_input`.)
            *t = None;
        } else if let Some(h) = hover(cx, cy) {
            let act = match h.value {
                _ if !click => Act::None,
                // (The bar's own function sets it.)
                _ if on_bar((cx, cy)) => Act::None,
                Some(v) if (v.0 - ARROW..v.0).contains(&cx) => Act::Left,
                Some(v) if (v.0 + v.2..v.0 + v.2 + ARROW).contains(&cx) => Act::Right,
                Some(v) if (v.0..v.0 + v.2).contains(&cx) => Act::Value,
                _ => Act::Confirm,
            };
            let keep = t.as_ref().is_some_and(|x| x.grid == h.grid && x.index == h.index && x.act != Act::None && act == Act::None);
            if !keep && t.as_ref().is_none_or(|x| x.grid != h.grid || x.index != h.index || act != Act::None) {
                crate::info!("menu pointer: item {} of grid {:#x} ({:?}){}", h.index, h.grid, (cx as i32, cy as i32), if click { ", clicked" } else { "" });
            }
            if !keep {
                *t = Some(Target { grid: h.grid, index: h.index, act, since: Instant::now(), pass: PASS.load(Relaxed), steps: 0 });
            }
        } else if let Some(b) = hinted((cx, cy)).filter(|_| click) {
            // (`BACK`, `RESET` and the like at the edge of a menu: as if their button was pressed.)
            crate::info!("menu pointer: a line that names button {b:#x} clicked ({}, {})", cx as i32, cy as i32);
            *t = None;
            *PRESS.lock() = (b, frame);
            return b;
        }
    }
    {
        // A press in progress is held, then released, for HOLD_FRAMES each.
        let mut p = PRESS.lock();
        if p.0 != 0 {
            if frame < p.1 + HOLD_FRAMES {
                return p.0;
            }
            *p = (0, frame);
            return 0;
        }
        if frame < p.1 + HOLD_FRAMES {
            return 0;
        }
    }
    let Some(target) = t.as_mut() else { return 0 };
    if target.since.elapsed() > Duration::from_secs(5) || target.steps > 64 {
        *t = None;
        return 0;
    }
    let Some(sel) = read::<i32>(target.grid + 0x190) else {
        *t = None;
        return 0;
    };
    let b = if sel < 0 || sel as usize != target.index && !target.waited() {
        // (The grid takes it at its next step: `grid_input`.)
        0
    } else if (sel as usize) < target.index {
        BTN_DOWN
    } else if sel as usize > target.index {
        BTN_UP
    } else {
        let b = match target.act {
            Act::None => 0,
            Act::Confirm => BTN_CROSS,
            Act::Left => BTN_LEFT,
            Act::Right => BTN_RIGHT,
            Act::Value if ROW.lock().is_some_and(|r| r.0 && r.1 + 1 >= PASS.load(Relaxed)) => {
                NEXT.store(true, Relaxed);
                0
            }
            Act::Value => BTN_CROSS,
        };
        *t = None;
        b
    };
    if b != 0 {
        *PRESS.lock() = (b, frame);
        if let Some(x) = t.as_mut() {
            x.steps += 1;
        }
    }
    b
}

/// What the title works an item's own settings out from: whose it is, and which menu asks.
unsafe fn asks(this: u64, menu: u64) -> [u64; 9] {
    let mut st = [0u64; 9];
    // SAFETY: the title's own function; it fills the nine words.
    unsafe {
        let fill: extern "sysv64" fn(*mut [u64; 9], u64, u64) = std::mem::transmute(base() + 0x3ca820);
        fill(&mut st, this, menu);
    }
    st
}
/// One of an item's settings (`at` in what it was made from): an object with the answer in its eighth function. 0: it has none.
unsafe fn setting(this: u64, at: u64, st: &[u64; 9]) -> u64 {
    // SAFETY: the title's objects, asked as it asks them.
    unsafe {
        let o: u64 = rd(rd::<u64>(this + 0xA0) + at);
        if o == 0 { return 0 }
        let f: extern "sysv64" fn(u64, *const [u64; 9]) -> u64 = std::mem::transmute(rd::<u64>(rd::<u64>(o) + 0x38));
        f(o, st)
    }
}
/// The sound an item names there.
unsafe fn sound(this: u64, at: u64, st: &[u64; 9]) {
    // SAFETY: as above; the title plays it the same way.
    unsafe {
        let s = setting(this, at, st);
        if s != 0 {
            let play: extern "sysv64" fn(u64, u64, u32) = std::mem::transmute(base() + 0xa5fb70);
            play(rd(base() + 0x32f8ff0), rd(s), 0);
        }
    }
}
/// How high lists were made to be at most, by what they were made from, and what they got from us instead.
static LIMITS: Mutex<Vec<(u64, f32, f32)>> = Mutex::new(Vec::new());
/// How high a list may be, made for `most` units, in menus of that size (percent): what a title above it and the lines with buttons below it leave of the picture, which is fewer units high
/// the larger the menus are.
fn room(most: f32, percent: u32) -> f32 {
    let left = 1080.0 * 100.0 / percent.max(50) as f32 - 300.0;
    if left >= most { most } else { most.min((left / 45.0).floor().max(5.0) * 45.0) }
}
/// In front of a grid laying out its rows: one that scrolls shows no more of them than there is room for.
extern "sysv64" fn lay(grid: u64, root: u64, from: u64, to: u64) {
    let Some(own) = own::lay() else { return };
    // SAFETY: what the grid was made from, on the thread that lays it out: +0xCC it is as high as its rows, +0xD0 but at most that, +0xE8 its rows lie one below the other.
    unsafe {
        let made: u64 = rd(grid + 0xA0);
        if rd::<u8>(made + 0xCC) != 0 && rd::<i32>(made + 0xE8) == 0 {
            let now: f32 = rd(made + 0xD0);
            let mut l = LIMITS.lock();
            let most = l.iter().find(|x| x.0 == made && x.2 == now).map_or(now, |x| x.1);
            let want = room(most, crate::native::menu_size());
            if (200.0..2000.0).contains(&most) && want != now {
                l.retain(|x| x.0 != made);
                if l.len() > 256 {
                    l.clear();
                }
                l.push((made, most, want));
                wr(made + 0xD0, want);
            }
        }
    }
    own(grid, root, from, to)
}

/// A list is being drawn by its scroll bar: the entry it goes to is shown in the middle, so that the bar's knob stays under the pointer.
static DRAWN: AtomicBool = AtomicBool::new(false);
/// In front of a grid scrolling to an entry (`middle`: to have it in the middle of what is seen; otherwise no further than it has to).
extern "sysv64" fn show(grid: u64, row: u64, at_once: u8, middle: u8) {
    if let Some(own) = own::show() {
        own(grid, row, at_once, if DRAWN.load(Relaxed) { 1 } else { middle });
    }
}

/// In front of a grid's own step: the item the pointer came to is selected at once, or the one its scroll bar is drawn to.
extern "sysv64" fn grid_input(grid: u64, ctx: u64) -> i32 {
    super::orders();
    let Some(own) = own::grid_input() else { return 0 };
    let drawn = drawn_to(grid);
    let want = drawn.or_else(|| TARGET.lock().as_ref().filter(|t| t.grid == grid && !t.waited()).map(|t| t.index));
    if let Some(i) = want {
        // SAFETY: the grid and what the title hands to its step; its items as the step itself reads them.
        unsafe {
            let (b, e, now) = (rd::<u64>(grid + 0xF0), rd::<u64>(grid + 0xF8), rd::<i32>(grid + 0x190));
            if now >= 0 && now as usize != i && (i as u64) < e.wrapping_sub(b) / 8 {
                let (root, menu) = (rd::<u64>(ctx), rd::<u64>(ctx + 0x10));
                let item: u64 = rd(b + 8 * i as u64);
                let st = asks(grid, menu);
                // (What its own search would pass over: nothing there answers, hidden, greyed where the grid leaves such out.)
                let no = item == 0 || rd::<u64>(item + 0x108) == rd::<u64>(item + 0x100) || marks_of(item, root) & HIDDEN != 0 || (marks_of(item, root) & GREYED != 0 && setting(grid, 0x98, &st) & 0xFF != 0);
                if no {
                    *TARGET.lock() = None;
                } else {
                    let go: extern "sysv64" fn(u64, u64, u64, i32, i32, u8) -> u64 = std::mem::transmute(base() + 0x3231e0);
                    DRAWN.store(drawn.is_some(), Relaxed);
                    if go(grid, root, menu, 1, i as i32 - 1, 0) & 0xFF != 0 {
                        sound(grid, 0x100, &st);
                    }
                    DRAWN.store(false, Relaxed);
                }
            }
        }
    }
    own(grid, ctx)
}

/// A whole number an option has, as the title hands it back; which one it is.
#[repr(C)]
#[derive(Clone, Copy)]
struct Whole {
    value: i32,
    least: i32,
    most: i32,
    has: u8,
    /// It goes on evenly while a button is held (the volumes), not by steps: then it is no whole number.
    even: u8,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Broken {
    value: f32,
    least: f32,
    most: f32,
    has: u8,
    even: u8,
}
unsafe fn whole(e: u64, option: u32, menu: u64, st: &[u64; 9]) -> Option<Whole> {
    // SAFETY: the title's own question, with what it was handed.
    let w = unsafe { std::mem::transmute::<u64, extern "sysv64" fn(u64, u32, u64, u64) -> Whole>(base() + 0x313ed0)(e, option, menu, st[0]) };
    (w.has != 0 && w.even == 0).then_some(w)
}
unsafe fn set_whole(e: u64, option: u32, v: i32, menu: u64) {
    // SAFETY: as above.
    unsafe { std::mem::transmute::<u64, extern "sysv64" fn(u64, u32, i32, u64)>(base() + 0x314e80)(e, option, v, menu) }
}

/// In front of a row's own step (a value between two arrows; the title asks only the selected one): a click on the value takes the next, after the last the first.
extern "sysv64" fn row_input(this: u64, ctx: u64) -> u64 {
    let Some(own) = own::row_input() else { return 0 };
    // SAFETY: the row and what the title hands to its step, read as the step reads them.
    unsafe {
        let (e, menu) = (rd::<u64>(ctx), rd::<u64>(ctx + 0x10));
        let st = asks(this, menu);
        let option = setting(this, 0x88, &st) as u32;
        let w = whole(e, option, menu, &st).filter(|w| w.most > w.least);
        *ROW.lock() = Some((w.is_some(), PASS.load(Relaxed)));
        if let (true, Some(w)) = (NEXT.swap(false, Relaxed), w) {
            let v = if w.value >= w.most { w.least } else { w.value + 1 };
            set_whole(e, option, v, menu);
            sound(this, 0x98, &st);
            crate::info!("menu pointer: option {option:#x} on to {v} of {} to {}", w.least, w.most);
            return 1;
        }
    }
    own(this, ctx)
}

/// Behind a bar's own step for a frame: where the pointer holds it, its value goes there. (The bar is 512 wide in a picture of its own, laid into what it lies in; its knob, 32 wide,
/// goes from `from` to `off` before its end.)
extern "sysv64" fn bar(this: u64, ctx: u64) {
    let Some(own) = own::bar() else { return };
    own(this, ctx);
    // SAFETY: the bar and what the title hands to its step, read as the step reads them.
    unsafe {
        let (e, menu) = (rd::<u64>(ctx), rd::<u64>(ctx + 8));
        let Some(r) = read::<u64>(e + 0x1B0).filter(|p| *p != 0).and_then(rect) else { return };
        {
            let (mut l, pass) = (BARS.lock(), PASS.load(Relaxed));
            l.retain(|b| b.0 != this && b.2 + 4 >= pass);
            l.push((this, r, pass));
        }
        let h = crate::window::hand();
        let place = |p: (f32, f32)| crate::native::menu_point(p.0, p.1);
        let (Some(held), Some(at)) = (h.held.map(place), h.at.map(place)) else { return };
        if !over_bar(r, held) {
            return;
        }
        // (Said once for each time it is held: what a bar has against it.)
        static SAID: Mutex<Option<(f32, f32)>> = Mutex::new(None);
        let leave = |why: String| {
            if SAID.lock().replace(held) != Some(held) {
                crate::info!("menu pointer: the bar at {:.0} {:.0} is left as it is: {why}", r.0, r.1);
            }
        };
        if marks_of(e, 0) & (HIDDEN | GREYED) != 0 {
            return leave("greyed".into());
        }
        let made: u64 = rd(this + 0xA0);
        let (from, off, wide) = (rd::<f32>(made + 0xF8), rd::<f32>(made + 0xFC), vec2(e + 0x1EC).map_or(0.0, |s| s.0) + vec2(e + 0x1FC).map_or(0.0, |s| s.0));
        if wide <= 0.0 { return leave(format!("{wide} wide")) }
        let t = (((at.0 - r.0) * wide / r.2 - 16.0 - from) / (wide - from - off)).clamp(0.0, 1.0);
        if !t.is_finite() { return }
        let st = asks(this, menu);
        let option = setting(this, 0x88, &st) as u32;
        let changed = if let Some(w) = whole(e, option, menu, &st) {
            let v = w.least + (t * (w.most - w.least) as f32).round() as i32;
            if v != w.value {
                set_whole(e, option, v, menu);
                crate::info!("menu pointer: bar {option:#x} to {v} of {} to {}", w.least, w.most);
            }
            v != w.value
        } else {
            let w = std::mem::transmute::<u64, extern "sysv64" fn(u64, u32, u64, u64) -> Broken>(base() + 0x314070)(e, option, menu, st[0]);
            if w.has == 0 { return leave(format!("option {option:#x} has no value")) }
            let v = w.least + t * (w.most - w.least);
            let much = (v - w.value).abs() > (w.most - w.least).abs() / 1000.0;
            if much {
                std::mem::transmute::<u64, extern "sysv64" fn(f32, u64, u32, u64)>(base() + 0x314fe0)(v, e, option, menu);
                crate::info!("menu pointer: bar {option:#x} to {v:.3} of {:.3} to {:.3}", w.least, w.most);
            }
            much
        };
        // (Its sound at most ten times a second, as the title has it for a stick.)
        if changed && rd::<f32>(this + 0xD0) >= 0.1 {
            sound(this, 0x98, &st);
            wr(this + 0xD0, 0.0f32);
        }
    }
}

/// The map or a picture in the pointer's hand: where it was held last, how far the wheel had gone, when that was.
static CARRIED: Mutex<(Option<(f32, f32)>, i32, Option<Instant>)> = Mutex::new((None, 0, None));
/// Where it lies and how large it is, for `marks`.
static CARRIED_TO: Mutex<Option<([f32; 2], f32, Instant)>> = Mutex::new(None);

/// `lies`: how far its middle is from the view's (two floats), `size`: how large it is drawn, between `limits`. The title keeps both within their bounds afterwards.
unsafe fn carry(ctx: u64, lies: u64, size: u64, limits: u64) {
    let h = crate::window::hand();
    let at = h.at.map(|p| crate::native::menu_point(p.0, p.1));
    let mut c = CARRIED.lock();
    let now = Instant::now();
    if c.2.is_none_or(|t| now.duration_since(t) > Duration::from_millis(300)) {
        *c = (None, h.wheel, Some(now));
    }
    c.2 = Some(now);
    let turns = h.wheel - std::mem::replace(&mut c.1, h.wheel);
    // (Pressed since the last look: from where that was. A game that stands still for a moment loses nothing of the way.)
    let before = std::mem::replace(&mut c.0, at.filter(|_| h.held.is_some())).or(h.held.map(|p| crate::native::menu_point(p.0, p.1)));
    // SAFETY: numbers of the map's own, on the thread that uses them; the view's corners by the title's function.
    unsafe {
        let mut p: [f32; 2] = rd(lies);
        if let (Some(a), Some(b)) = (before, c.0) {
            p = [p[0] + b.0 - a.0, p[1] + b.1 - a.1];
        }
        if turns != 0 {
            let s: f32 = rd(size);
            let to = (s * 1.15f32.powi(turns.clamp(-10, 10))).clamp(rd(limits), rd(limits + 4));
            if let Some(at) = at.filter(|_| s > 0.0) {
                // What is under the pointer stays there.
                let (mut a, mut b) = ([0.0f32; 2], [0.0f32; 2]);
                let view: extern "sysv64" fn(u64, *mut [f32; 2], *mut [f32; 2], u32) = std::mem::transmute(base() + 0x2398f0);
                view(rd::<u64>(ctx + 8) + 0x90, &mut a, &mut b, 1);
                let away = [at.0, at.1].iter().zip([0, 1]).map(|(q, k)| q - (a[k] + b[k]) / 2.0 - p[k]).collect::<Vec<_>>();
                for k in 0..2 {
                    p[k] += away[k] * (1.0 - to / s);
                }
            }
            wr(size, to);
        }
        if p.iter().all(|x| x.is_finite()) {
            wr(lies, p);
        }
        *CARRIED_TO.lock() = Some((p, rd(size), now));
    }
}
extern "sysv64" fn map_input(this: u64, ctx: u64) -> u32 {
    let Some(own) = own::map_input() else { return 0 };
    // SAFETY: the map and what the title hands to its step.
    unsafe { carry(ctx, this + 0xB8, this + 0xA8, rd::<u64>(this + 0xA0) + 0x1C4) };
    own(this, ctx)
}
extern "sysv64" fn picture_input(this: u64, ctx: u64) -> u64 {
    let Some(own) = own::picture_input() else { return 0 };
    // SAFETY: the viewer and what the title hands to its step; while a picture is loaded (+0xA8) it takes nothing.
    unsafe {
        if rd::<i32>(this + 0xA8) == 0 {
            carry(ctx, this + 0xAC, this + 0xB4, rd::<u64>(this + 0xA0) + 0xB8);
        }
    }
    own(this, ctx)
}

/// A line of a menu that names buttons (`BACK #e3064376907#`): where its words lie, the numbers of the pictures in it, in which pass it was painted last.
struct Hint {
    at: (f32, f32, f32, f32),
    pictures: Vec<u32>,
    says: String,
    pass: u64,
}
/// Those pictures' numbers in the game's texts, and which button each is (its own table: `UI_BUTTON_CODE_PS4_X` and the others in `ui.global.ctxt`).
const PICTURES: [(u32, u32); 16] = {
    use sotc_config::bindings::*;
    [
        (3751945857, BTN_CROSS),
        (3064376907, BTN_CIRCLE),
        (3302679916, BTN_SQUARE),
        (1423384415, BTN_TRIANGLE),
        (3559192516, BTN_L1),
        (3609525373, BTN_L2),
        (3592747754, BTN_L3),
        (1076502262, BTN_R1),
        (1059724643, BTN_R2),
        (1042947024, BTN_R3),
        (3661729745, BTN_UP),
        (3913394030, BTN_DOWN),
        (3779173078, BTN_LEFT),
        (3678507364, BTN_RIGHT),
        (167809399, BTN_OPTIONS),
        (3457746927, BTN_TOUCHPAD),
    ]
};
static HINTS: Mutex<Vec<Hint>> = Mutex::new(Vec::new());
static LOOKED: AtomicBool = AtomicBool::new(false);
static PAINTED: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// The numbers of the pictures in a text (`#e` and a number up to the next `#`).
fn pictures(t: &[u8]) -> Vec<u32> {
    let mut l = Vec::new();
    let mut k = 0;
    while let Some(from) = t.get(k..).and_then(|t| t.iter().position(|c| *c == b'#')).map(|i| k + i) {
        let Some(to) = t[from + 1..].iter().position(|c| *c == b'#').map(|i| from + 1 + i) else { break };
        if t.get(from + 1) == Some(&b'e') {
            l.extend(std::str::from_utf8(&t[from + 2..to]).ok().and_then(|n| n.split(':').next()).and_then(|n| n.parse::<u32>().ok()));
        }
        k = to + 1;
    }
    l
}
/// The button a line of a menu is there for, where the pointer lies on its words.
fn hinted(p: (f32, f32)) -> Option<u32> {
    let pass = PASS.load(Relaxed);
    let l = HINTS.lock();
    let h = l.iter().filter(|h| h.pass + 1 >= pass).find(|h| (h.at.0 - 8.0..h.at.0 + h.at.2 + 12.0).contains(&p.0) && (h.at.1 - 4.0..h.at.1 + h.at.3 + 4.0).contains(&p.1))?;
    // (One that names several is for the wheel or a stick.)
    let [one] = h.pictures[..] else { return None };
    PICTURES.iter().find(|x| x.0 == one).map(|x| x.1)
}
/// Two numbers the title hands back in one register.
#[repr(C)]
#[derive(Clone, Copy)]
struct Size(f32, f32);
/// In front of the title's painting of a text (scale, canvas, place, colour, the text, font, layout: at +0x2C the size of what it lies in).
extern "sysv64" fn text(scale: f32, canvas: u64, place: u64, colour: u64, what: u64, font: u64, layout: u64) {
    // SAFETY: what the title hands over, read as its own function reads it: the text ends in 0.
    unsafe {
        let t = if what == 0 { 0 } else { rd::<u64>(what) };
        if t != 0 {
            let t = std::ffi::CStr::from_ptr(t as *const _).to_bytes();
            // (All texts of a menu, for whoever looks: `pointer tree`.)
            if LOOKED.load(Relaxed) {
                let mut l = PAINTED.lock();
                let (x, y): (f32, f32) = rd(place);
                let ((w, h), marks): ((f32, f32), u32) = (rd(layout + 0x2C), rd(layout + 8));
                let line = format!("{:?} in {w:.0} x {h:.0}, marks {marks:x}", format!("{x:.0} {y:.0} {}", String::from_utf8_lossy(t)));
                if l.len() < 80 && !l.contains(&line) {
                    l.push(line);
                }
            }
            if t.contains(&b'#') {
                let p = pictures(t);
                if !p.is_empty() {
                    let ((x, y), (w, h)): ((f32, f32), (f32, f32)) = (rd(place), rd(layout + 0x2C));
                    // (How wide its words are, by the title's own measure; they lie at the left, the right or in the middle of what they are in.)
                    let measure: extern "sysv64" fn(f32, u64, u64, u64) -> Size = std::mem::transmute(base() + 0x170990);
                    let wide = measure(scale, font, rd(what), layout).0;
                    let flags: u32 = rd(layout + 8);
                    let left = if wide <= 0.0 || wide >= w { x } else if flags & 4 != 0 { x + w - wide } else if flags & 1 != 0 { x + (w - wide) / 2.0 } else { x };
                    let at = (left, y, if wide > 0.0 { wide } else { w }, h.max(20.0));
                    let (mut l, pass) = (HINTS.lock(), PASS.load(Relaxed));
                    l.retain(|e| e.pass + 4 >= pass && ((e.at.0 - at.0).abs() > 1.0 || (e.at.1 - at.1).abs() > 1.0));
                    l.push(Hint { at, pictures: p, says: format!("{} (flags {flags:x}, in {x} {y} {w} {h})", String::from_utf8_lossy(t)), pass });
                }
            }
        }
    }
    // SAFETY: as above; the title reads the place, where to is ours for as long as the call takes.
    let mut at = unsafe { kept_in(rd(place), rd(layout + 0x2C), crate::native::menu_units()) };
    let k = unsafe { narrower(scale, what, font, layout) };
    if k < 1.0 {
        // (In the middle of its line, as the larger letters would be.)
        let [x, y]: [f32; 2] = at.unwrap_or(unsafe { rd(place) });
        at = Some([x, y + (1.0 - k) * VALUE.1 / 2.0]);
    }
    let place = at.as_ref().map_or(place, |p| std::ptr::from_ref(p) as u64);
    if let Some(own) = own::text() {
        own(scale * k, canvas, place, colour, what, font, layout);
    }
}
/// What a row's value lies in, between its two arrows.
const VALUE: (f32, f32) = (300.0, 37.0);
/// How much smaller such a value has to be to fit there (1: it does as it is). The game's own are short; the port's "Automatic (2560 x 1440)" is a quarter wider than the place in Russian and lay over the
/// arrows, as others did in other languages.
///
/// # Safety
/// What the title hands to its painting of a text.
unsafe fn narrower(scale: f32, what: u64, font: u64, layout: u64) -> f32 {
    // SAFETY: by the caller's word.
    unsafe {
        // (Its height isn't a whole number.)
        let as_value = |(w, h): (f32, f32)| (w - VALUE.0).abs() < 1.0 && (h - VALUE.1).abs() < 2.0;
        if what == 0 || layout == 0 || !as_value(rd(layout + 0x2C)) || rd::<u32>(layout + 8) & 1 == 0 {
            return 1.0;
        }
        // (The game's own measure breaks a text into lines where its layout ends, +0x34, though it is painted in one: asked with a layout that ends nowhere.)
        let mut endless = [0u64; 0x1C];
        std::ptr::copy_nonoverlapping(layout as *const u8, endless.as_mut_ptr().cast(), std::mem::size_of_val(&endless));
        let to = endless.as_mut_ptr() as u64;
        wr(to + 0x2C, 1e6f32);
        wr(to + 0x34, 1e6f32);
        let measure: extern "sysv64" fn(f32, u64, u64, u64) -> Size = std::mem::transmute(base() + 0x170990);
        let wide = measure(scale, font, rd(what), to).0;
        if wide > VALUE.0 { (VALUE.0 / wide).max(0.6) } else { 1.0 }
    }
}
/// Where the help line of the settings' pages goes instead, in a picture `high` units high: it hangs below the paper in the middle, and large menus have nothing below that. (Known by what it
/// lies in, as wide as the picture and 300 high, or 1,920 wide on the page of items; only while a list is shown: other texts, the credits' for one, come from below on their own.)
fn kept_in(at: (f32, f32), size: (f32, f32), high: f32) -> Option<[f32; 2]> {
    let lowest = high - 60.0;
    let help = (size.1 == 300.0 && size.0 > high || size.0 == 1920.0) && at.1 > lowest && at.1 < high + 200.0;
    (help && shown().iter().any(|g| read::<i32>(g + 0x190).is_some_and(|s| s >= 0))).then_some([at.0, lowest])
}

/// Which entry of each menu shown now is marked (control `pointer ?`, for `tools/run/rows.py`): `38:5` for the sixth of 38; the map's or a picture's place and size.
pub fn marks() -> String {
    let grids = shown();
    let one = |g: u64| Some(format!("{}:{}", items(g)?.len(), read::<i32>(g + 0x190).filter(|s| *s >= 0)?));
    let bars: Vec<String> = grids.iter().filter_map(|g| scroll_bar(*g)).map(|(r, seen, gone)| format!("scroll {:.0} {:.0} {:.0} {:.0} seen {seen:.3} gone {gone:.3}", r.0, r.1, r.2, r.3)).collect();
    let mut l: Vec<String> = grids.into_iter().filter_map(one).chain(bars).collect();
    l.extend(CARRIED_TO.lock().filter(|c| c.2.elapsed() < Duration::from_millis(400)).map(|c| format!("picture at {:.1} {:.1} size {:.3}", c.0[0], c.0[1], c.1)));
    l.join(" ")
}

/// What the pointer sees at a canvas point (control `pointer`, logged): the
/// grids drawn lately, their selection, scroll and first items' rectangles.
pub fn describe(cx: f32, cy: f32) -> String {
    let (cx, cy) = crate::native::menu_point(cx, cy);
    let grids = shown();
    let mut out = format!("pointer at ({cx:.0}, {cy:.0}): {} grid(s) shown", grids.len());
    for g in grids {
        out.push_str(&format!("; grid {g:#x}, selected {:?}, scroll {:?}, items {}", read::<i32>(g + 0x190), read::<f32>(g + 0x1E4), items(g).map_or(0, |l| l.len())));
    }
    match hover(cx, cy) {
        Some(h) => out.push_str(&format!("; hovering grid {:#x} item {} (selected {})", h.grid, h.index, h.selected)),
        None => out.push_str("; hovering nothing"),
    }
    out
}

/// The rows of the menus shown (control `pointer tree`, logged): where the element they lie in is, and each of theirs, and what is marked on them.
pub fn tree() -> String {
    let grids = shown();
    let mut out = String::new();
    for g in grids {
        let (Some(b), Some(e)) = (read::<u64>(g + 0xF0), read::<u64>(g + 0xF8)) else { continue };
        let of = read::<u64>(g + 0xA8).unwrap_or(0);
        out.push_str(&format!("\n grid {g:#x}: {} items, selected {:?}, scroll {:?}, in {:?}", (e - b) / 8, read::<i32>(g + 0x190), read::<f32>(g + 0x1E4), lies(of)));
        for i in 0..((e - b) / 8).min(40) {
            let Some(item) = read::<u64>(b + 8 * i) else { continue };
            let m = marks_of(item, of);
            out.push_str(&format!("\n  [{i}] {item:#x} {:?} marks {m:x}", lies(item).filter(|_| m & HIDDEN == 0)));
        }
    }
    out.push_str(&format!("\n bars: {:?}", BARS.lock().iter().map(|b| b.1).collect::<Vec<_>>()));
    LOOKED.store(true, Relaxed);
    for l in std::mem::take(&mut *PAINTED.lock()) {
        out.push_str(&format!("\n text: {l}"));
    }
    for h in HINTS.lock().iter().filter(|h| h.pass + 1 >= PASS.load(Relaxed)) {
        out.push_str(&format!("\n hint: {:?} {:?} {:?}", h.at, h.pictures, h.says));
    }
    out
}

/// Forgets the pointer's target (the menu closed).
pub fn clear() {
    *TARGET.lock() = None;
    *LAST_POINT.lock() = None;
    *PRESS.lock() = (0, 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A list drawn by its bar: its ends at the bar's ends, entries that can't be marked passed over.
    #[test]
    fn a_bar_leads_to_an_entry() {
        let l: Vec<(usize, f32, bool)> = (0..10).map(|i| (i, 300.0 + 45.0 * i as f32, i != 4)).collect();
        assert_eq!([0.0, 0.05, 0.11, 0.5, 0.99, 1.0].map(|p| row_at(&l, p)), [0, 0, 1, 5, 9, 9].map(Some));
        assert_eq!(row_at(&l, 0.44), Some(3));
        assert_eq!((row_at(&l[..1], 0.7), row_at(&[], 0.5)), (Some(0), None));
    }

    #[test]
    fn long_lists_stay_in_the_picture() {
        assert_eq!(room(500.0, 100), 500.0);
        assert_eq!(room(500.0, 130), 500.0);
        assert_eq!(room(500.0, 150), 405.0);
        assert_eq!(room(320.0, 150), 320.0);
    }

    #[test]
    fn a_line_says_which_buttons_it_names() {
        assert_eq!(pictures(b"BACK #p##c255:255:255:255:1##e3064376907##o#"), [3064376907]);
        assert_eq!(pictures(b"ZOOM IN/OUT #p##c255:255:255:255:1##e3609525373##o#/#p##c255:255:255:255:1##e1059724643##o#"), [3609525373, 1059724643]);
        assert!(pictures(b"no buttons ## here, and an open #e12").is_empty());
        assert_eq!(PICTURES.iter().find(|p| p.0 == 3064376907).map(|p| p.1), Some(sotc_config::bindings::BTN_CIRCLE));
    }
}
