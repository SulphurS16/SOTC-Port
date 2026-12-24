//! The mouse pointer in the title's menus: the cursor shown over the window
//! while a menu is open, the menu row under it selected, a click confirming it
//! (on a row's value: its left or right arrow).
//!
//! The title's menus are menu grids (CCPLdrUIBehaviorMenuGrid): each frame it
//! draws every visible grid through 0x3225e0 (hooked: the grids seen are
//! recorded); a grid holds its selectable items (UI elements) at +0xF0..+0xF8,
//! the selected one's index at +0x190 and its scroll offset in canvas pixels at
//! +0x1E4 (runs 20261101-123525, -124433: memory before and after presses). An
//! element's place on the 1920 x 1080 UI canvas is the sum of its own and its
//! parents' local positions ([+0x1B0] the parent; [+0x1E4] + [+0x1F4] the
//! position, [+0x1EC] + [+0x1FC] the size: the title's own getters 0x312ff0 and
//! 0x3127b0). The pointer moves the selection with the title's own navigation --
//! d-pad presses through the pad state, one row a press -- so the title's
//! sounds, scrolling and highlights follow as they do for the d-pad.

use parking_lot::Mutex;
use std::time::{Duration, Instant};

/// Grids drawn lately, with when.
static GRIDS: Mutex<Vec<(u64, Instant)>> = Mutex::new(Vec::new());

/// Called by the hook at the grids' per-frame draw (0x3225e0, rdi = the grid).
pub extern "sysv64" fn grid_drawn(grid: u64) {
    let now = Instant::now();
    let mut g = GRIDS.lock();
    match g.iter_mut().find(|e| e.0 == grid) {
        Some(e) => e.1 = now,
        None => g.push((grid, now)),
    }
    g.retain(|e| now.duration_since(e.1) < Duration::from_millis(500));
}

fn read<T: Copy>(addr: u64) -> Option<T> {
    // (Guest memory only: a grid freed meanwhile is still mapped memory.)
    crate::mem::is_guest(addr, std::mem::size_of::<T>() as u64).then(|| unsafe { std::ptr::read_unaligned(addr as *const T) })
}

fn vec2(addr: u64) -> Option<(f32, f32)> {
    Some((read::<f32>(addr)?, read::<f32>(addr + 4)?))
}

/// An element's rectangle on the canvas: (x, y, w, h).
fn rect(e: u64) -> Option<(f32, f32, f32, f32)> {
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
    (x.is_finite() && y.is_finite() && w > 0.0 && h > 0.0 && w < 4000.0 && h < 4000.0).then_some((x, y, w, h))
}

/// A grid's items' rectangles (index order); None where unreadable.
fn items(grid: u64) -> Option<Vec<Option<(f32, f32, f32, f32)>>> {
    let (b, e) = (read::<u64>(grid + 0xF0)?, read::<u64>(grid + 0xF8)?);
    let n = e.checked_sub(b)? / 8;
    if n == 0 || n > 256 {
        return None;
    }
    Some((0..n).map(|i| read::<u64>(b + 8 * i).filter(|&p| p != 0).and_then(rect)).collect())
}

pub struct Hover {
    pub grid: u64,
    pub index: usize,
    pub selected: usize,
    pub rect: (f32, f32, f32, f32),
}

/// The menus' rows span this much of the canvas across (labels from ~300,
/// value arrows to ~1515).
const ROW_X: (f32, f32) = (250.0, 1600.0);
/// Rows a grid keeps in view (the Settings pages show 11).
const ROWS_IN_VIEW: f32 = 11.0;

/// The item under a canvas point, in the grids drawn in the last 100 ms (the
/// latest first). An item's element is a small anchor at its row's top (5 x 5
/// at x 1622 in the Settings list, run 20261101-130558): a row is the band from
/// its anchor down to the next one's (rows are equal), across `ROW_X`. Rows
/// scrolled out of a grid's view are left out: the view starts where the first
/// row lies unscrolled and holds `ROWS_IN_VIEW` rows.
pub fn hover(cx: f32, cy: f32) -> Option<Hover> {
    let now = Instant::now();
    let mut grids: Vec<(u64, Instant)> = GRIDS.lock().iter().filter(|e| now.duration_since(e.1) < Duration::from_millis(100)).copied().collect();
    grids.sort_by(|a, b| b.1.cmp(&a.1));
    if !(ROW_X.0..ROW_X.1).contains(&cx) {
        return None;
    }
    for (grid, _) in grids {
        let Some(list) = items(grid) else { continue };
        // (Grids without a selection -- the legend's -- are not navigated.)
        let Some(selected) = read::<i32>(grid + 0x190).filter(|&s| s >= 0) else { continue };
        let scroll = read::<f32>(grid + 0x1E4).filter(|s| s.is_finite() && *s >= 0.0).unwrap_or(0.0);
        let ys: Vec<Option<f32>> = list.iter().map(|r| r.map(|r| r.1)).collect();
        let known: Vec<f32> = ys.iter().flatten().copied().collect();
        let row_h = match known.windows(2).map(|w| w[1] - w[0]).find(|d| *d > 4.0 && *d < 400.0) {
            Some(h) => h,
            None => 45.0,
        };
        let Some(&first) = known.first() else { continue };
        let (top, bottom) = (first + scroll - 1.0, first + scroll + row_h * ROWS_IN_VIEW + 1.0);
        for (i, y) in ys.iter().enumerate() {
            let Some(y) = *y else { continue };
            if y < top || y + row_h > bottom {
                continue;
            }
            if cy >= y && cy < y + row_h {
                return Some(Hover { grid, index: i, selected: selected as usize, rect: (ROW_X.0, y, ROW_X.1 - ROW_X.0, row_h) });
            }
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
}

struct Target {
    grid: u64,
    index: usize,
    act: Act,
    since: Instant,
    steps: u32,
}

static TARGET: Mutex<Option<Target>> = Mutex::new(None);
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
    // (Counted in the game's samples of the pads: with the native renderer it samples them 60 times a second of its time,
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
        if let Some(h) = hover(cx, cy) {
            // (A click on a value's arrows -- the Settings pages draw them at
            // 1150-1175 and 1490-1515 -- steps the value; elsewhere on the row
            // it confirms.)
            let act = if !click {
                Act::None
            } else if (1120.0..1210.0).contains(&cx) {
                Act::Left
            } else if (1455.0..1550.0).contains(&cx) {
                Act::Right
            } else {
                Act::Confirm
            };
            let keep = t.as_ref().is_some_and(|x| x.grid == h.grid && x.index == h.index && x.act != Act::None && act == Act::None);
            if !keep && t.as_ref().is_none_or(|x| x.grid != h.grid || x.index != h.index || act != Act::None) {
                crate::info!("menu pointer: item {} of grid {:#x} ({:?}){}", h.index, h.grid, (cx as i32, cy as i32), if click { ", clicked" } else { "" });
            }
            if !keep {
                *t = Some(Target { grid: h.grid, index: h.index, act, since: Instant::now(), steps: 0 });
            }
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
    let b = if sel < 0 {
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

/// Which entry of each menu shown now is marked (control `pointer ?`, for `tools/run/rows.py`): `38:5` for the sixth of 38.
pub fn marks() -> String {
    let now = Instant::now();
    let grids: Vec<u64> = GRIDS.lock().iter().filter(|e| now.duration_since(e.1) < Duration::from_millis(400)).map(|e| e.0).collect();
    let one = |g: u64| Some(format!("{}:{}", items(g)?.len(), read::<i32>(g + 0x190).filter(|s| *s >= 0)?));
    grids.into_iter().filter_map(one).collect::<Vec<_>>().join(" ")
}

/// What the pointer sees at a canvas point (control `pointer`, logged): the
/// grids drawn lately, their selection, scroll and first items' rectangles.
pub fn describe(cx: f32, cy: f32) -> String {
    let (cx, cy) = crate::native::menu_point(cx, cy);
    let now = Instant::now();
    let grids: Vec<(u64, Instant)> = GRIDS.lock().clone();
    let mut out = format!("pointer at ({cx:.0}, {cy:.0}): {} grid(s) recorded", grids.len());
    for (g, t) in grids {
        let sel = read::<i32>(g + 0x190);
        let scroll = read::<f32>(g + 0x1E4);
        let list = items(g);
        out.push_str(&format!("; grid {g:#x} drawn {} ms ago, selected {sel:?}, scroll {scroll:?}, items {}", now.duration_since(t).as_millis(), list.as_ref().map_or(0, |l| l.len())));
        for (i, r) in list.iter().flatten().take(3).enumerate() {
            out.push_str(&format!(" [{i}] {r:?}"));
        }
    }
    match hover(cx, cy) {
        Some(h) => out.push_str(&format!("; hovering grid {:#x} item {} (selected {})", h.grid, h.index, h.selected)),
        None => out.push_str("; hovering nothing"),
    }
    out
}

/// Forgets the pointer's target (the menu closed).
pub fn clear() {
    *TARGET.lock() = None;
    *LAST_POINT.lock() = None;
    *PRESS.lock() = (0, 0);
}
