//! What the grids say: patches of cells that go together, faults of one picture, and what belongs together of them over a while.
//!
//! The thresholds are from sequences of another port's pictures at 1280x720 (2026-12-23): with nothing wrong the largest patch had up to 15 points of
//! strength (once 40, in a fight), a mist that ended inside every second picture 550 to 730; walls that lost a tenth of their light 570 to 590, and up to
//! 35 with nothing wrong. Strengths are for a grid of 920 cells, whatever the picture's size.

use crate::{CELL, EACH};
use std::collections::VecDeque;

/// What the card says of a cell of a picture (`judge.comp`): points, sums of 255ths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cell {
    /// Points neither the picture before nor the one after shows, how far they are off, those plainly.
    pub foreign: u32,
    pub foreign_by: u32,
    pub foreign_far: u32,
    /// Points both show and it lacks.
    pub missing: u32,
    pub missing_by: u32,
    pub missing_far: u32,
    /// Points of the picture after it that it doesn't show.
    pub new: u32,
    pub new_by: u32,
    /// The cell's points that lie in all three pictures, and the sums of their colours (1023rds) in the one before, in it, in the one after.
    pub same: u32,
    pub colors: [[u32; 3]; 3],
    /// Of the picture after it: its detail, how far it is off at the same place.
    pub detail: u32,
    pub apart: u32,
    /// Where it was in this one, from the one after, in points.
    pub way: [i16; 2],
}

impl From<&[u32; EACH]> for Cell {
    fn from(n: &[u32; EACH]) -> Cell {
        Cell {
            foreign: n[0],
            foreign_by: n[1],
            missing: n[2],
            missing_by: n[3],
            new: n[4],
            new_by: n[5],
            same: n[6],
            colors: std::array::from_fn(|p| std::array::from_fn(|c| n[13 + 3 * p + c])),
            detail: n[9],
            apart: n[10],
            foreign_far: n[11],
            missing_far: n[12],
            way: [n[22] as u16 as i16, (n[22] >> 16) as u16 as i16],
        }
    }
}

/// Points of a whole cell.
const POINTS: f32 = (CELL * CELL) as f32;

impl Cell {
    /// How much of it only this picture shows or lacks: 255ths a point.
    fn alone(&self) -> f32 {
        (self.foreign_by + self.missing_by) as f32 / POINTS
    }
    /// How much darker (below 0) or brighter the same thing is than in the middle of before and after, in 255ths, less what before and after may differ by.
    fn shade(&self) -> f32 {
        if (self.same as f32) < POINTS / 4.0 {
            return 0.0;
        }
        let mean = |p: usize, c: usize| self.colors[p][c] as f32 / self.same as f32 * 255.0 / 1023.0;
        let off = (0..3).map(|c| mean(1, c) - (mean(0, c) + mean(2, c)) / 2.0).sum::<f32>() / 3.0;
        let apart = (0..3).map(|c| (mean(0, c) - mean(2, c)).abs()).sum::<f32>() / 3.0;
        off.signum() * (off.abs() - 0.5 * apart).max(0.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// Something only this picture shows, or it alone lacks.
    Flash,
    /// A part of it darker or brighter than before and after.
    Shade,
    /// Parts of a picture that stayed where they were, or are where they come next, while the rest is on its way: torn, or not moved along.
    Behind,
    /// A picture that goes back on the way the others go: an older one shown again.
    Back,
    /// The same picture twice while all moves.
    Twice,
    /// Pictures in between that aren't half way.
    Uneven,
    /// Something there from one picture to the next, or gone, with nothing like it before or after.
    Pop,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Flash => "flash",
            Kind::Shade => "shade",
            Kind::Behind => "behind",
            Kind::Back => "back",
            Kind::Twice => "twice",
            Kind::Uneven => "uneven",
            Kind::Pop => "pop",
        }
    }
}

/// A box in points: from, to.
pub type Area = [u32; 4];

/// One fault of one picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Found {
    pub kind: Kind,
    pub number: u64,
    pub span: u64,
    /// How strong; how many cells.
    pub by: f32,
    pub cells: u32,
    pub at: Area,
}

/// Faults that belong together: the same kind at the same place, one soon after another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Event {
    pub worst: Found,
    /// The first and the last picture, and in how many.
    pub first: u64,
    pub last: u64,
    pub times: u32,
    /// All they covered.
    pub at: Area,
    /// Counted by the watch, from 1 on.
    pub id: u32,
}

/// A patch of cells that touch.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Patch {
    cells: u32,
    by: f32,
    at: [u32; 4],
}

/// The patches of the cells above 0, the strongest first: how many cells, the sum of what they are.
fn patches(v: &[f32], grid: (u32, u32)) -> Vec<Patch> {
    let (w, h) = (grid.0 as usize, grid.1 as usize);
    let mut seen = vec![false; v.len()];
    let mut out = Vec::new();
    let mut todo = Vec::new();
    for s in 0..v.len() {
        if v[s] <= 0.0 || seen[s] {
            continue;
        }
        seen[s] = true;
        todo.push(s);
        let mut p = Patch { cells: 0, by: 0.0, at: [u32::MAX, u32::MAX, 0, 0] };
        while let Some(i) = todo.pop() {
            let (x, y) = (i % w, i / w);
            p.cells += 1;
            p.by += v[i];
            p.at = [p.at[0].min(x as u32), p.at[1].min(y as u32), p.at[2].max(x as u32), p.at[3].max(y as u32)];
            let mut go = |j: usize| {
                if v[j] > 0.0 && !seen[j] {
                    seen[j] = true;
                    todo.push(j);
                }
            };
            if x > 0 { go(i - 1) }
            if x + 1 < w { go(i + 1) }
            if y > 0 { go(i - w) }
            if y + 1 < h { go(i + w) }
        }
        out.push(p);
    }
    out.sort_by(|a, b| b.by.total_cmp(&a.by));
    out
}

/// The middle one of the ways of the cells with something in them.
fn usual(ways: &[[i16; 2]], detail: &[f32]) -> [f32; 2] {
    std::array::from_fn(|k| {
        let mut l: Vec<i16> = ways.iter().zip(detail).filter(|x| *x.1 >= PLAIN).map(|x| x.0[k]).collect();
        if l.is_empty() {
            return 0.0;
        }
        let m = l.len() / 2;
        *l.select_nth_unstable(m).1 as f32
    })
}

fn long(v: [f32; 2]) -> f32 {
    v[0].hypot(v[1])
}

/// Below so much detail (255ths a point) a cell's way says nothing.
const PLAIN: f32 = 2.0;
/// Strength from which a patch counts, by kind: between neighbours, and four pictures apart.
const FLASH: [f32; 2] = [30.0, 90.0];
const SHADE: [f32; 2] = [60.0, 260.0];
/// The same for what is there, or gone, from one picture to the next.
pub const POP: f32 = 45.0;
/// Cells (of 920) such a patch has at least where it is wide and faint.
const WIDE: f32 = 12.0;
/// Pictures without another that end an event.
const OVER: u64 = 90;

/// What was said of a picture and the one after it, for those that come.
struct Past {
    number: u64,
    /// From the picture after it to it, by the later one's cells; how much detail that one has there; how much of it was new.
    ways: Vec<[i16; 2]>,
    detail: Vec<f32>,
    new: Vec<f32>,
    usual: [f32; 2],
}

/// Counts over a stretch of the same settings.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Seen {
    pub pictures: u64,
    /// Of them standing (the usual way none) and moving; their detail, and how far a standing one is from the next (255ths a point, summed).
    pub still: u64,
    pub moving: u64,
    pub detail: [f64; 2],
    pub restless: f64,
    /// Pictures in between while all moves, and how far on their way they were (summed; a half is right).
    pub between: u64,
    pub on_the_way: f64,
}

pub struct Judge {
    size: (u32, u32),
    grid: (u32, u32),
    past: VecDeque<Past>,
    open: Vec<Event>,
    ids: u32,
    uneven: VecDeque<u64>,
    pub seen: Seen,
    /// How strong something there or gone has to be (`POP`; less for a closer look).
    pub pop: f32,
}

impl Judge {
    pub fn new(size: (u32, u32), grid: (u32, u32)) -> Judge {
        Judge { size, grid, past: VecDeque::new(), open: Vec::new(), ids: 0, uneven: VecDeque::new(), seen: Seen::default(), pop: POP }
    }

    /// Events counted so far.
    pub fn ids(&self) -> u32 {
        self.ids
    }

    fn area(&self, p: &Patch) -> Area {
        [p.at[0] * CELL, p.at[1] * CELL, ((p.at[2] + 1) * CELL).min(self.size.0), ((p.at[3] + 1) * CELL).min(self.size.1)]
    }

    /// What is wrong with picture `number`, put between those `span` before and after it. `between`: it was drawn between two of the game's own.
    pub fn look(&mut self, number: u64, span: u64, cells: &[Cell], between: bool) -> Vec<Found> {
        let grid = self.grid;
        if cells.len() != grid.0 as usize * grid.1 as usize {
            return Vec::new();
        }
        let (scale, far) = (920.0 / cells.len() as f32, (span > 1) as usize);
        let mut out = Vec::new();
        let mut put = |kind, p: &Patch, at: Area| out.push(Found { kind, number, span, by: p.by * scale, cells: p.cells, at });
        // Only here, or only here not.
        let v: Vec<f32> = cells.iter().map(|c| c.alone() - 2.5).collect();
        if let Some(p) = patches(&v, grid).first().filter(|p| p.by * scale >= FLASH[far]) {
            put(Kind::Flash, p, self.area(p));
        }
        // Darker, brighter.
        for sign in [-1.0f32, 1.0] {
            let v: Vec<f32> = cells.iter().map(|c| sign * c.shade() - 1.0).collect();
            if let Some(p) = patches(&v, grid).first().filter(|p| p.by * scale >= SHADE[far] && p.cells as f32 * scale >= WIDE) {
                put(Kind::Shade, p, self.area(p));
            }
        }
        if span != 1 {
            return out;
        }
        let ways: Vec<[i16; 2]> = cells.iter().map(|c| c.way).collect();
        let detail: Vec<f32> = cells.iter().map(|c| c.detail as f32 / POINTS).collect();
        let new: Vec<f32> = cells.iter().map(|c| c.new_by as f32 / POINTS).collect();
        let on = usual(&ways, &detail);
        // (By the width of a picture of 1280.)
        let points = self.size.0 as f32 / 1280.0;
        let all = |v: &[f32]| v.iter().map(|x| *x as f64).sum::<f64>() / v.len() as f64;
        self.seen.pictures += 1;
        let moves = long(on) >= 1.5 * points;
        self.seen.detail[moves as usize] += all(&detail);
        if moves {
            self.seen.moving += 1;
        } else {
            self.seen.still += 1;
            self.seen.restless += cells.iter().map(|c| c.apart as f64).sum::<f64>() / (POINTS as f64 * cells.len() as f64);
        }
        // How far it is on the way from the one before to the one after.
        if let Some(l) = self.past.back().filter(|p| p.number + 1 == number) {
            let (a, b) = (l.usual, on);
            let whole = [a[0] + b[0], a[1] + b[1]];
            let step = long(whole);
            let one_way = a[0] * b[0] + a[1] * b[1];
            // (Back, and on again: a camera that shakes does so too, but not once between steps that go on.)
            let earlier = self.past.iter().rev().nth(1).map_or([0.0; 2], |p| p.usual);
            if one_way < 0.0 && long(a).min(long(b)) >= 2.0 * points && earlier[0] * b[0] + earlier[1] * b[1] > 0.0 && long(earlier) >= 1.5 * points {
                out.push(Found { kind: Kind::Back, number, span, by: long(a) / points, cells: cells.len() as u32, at: [0, 0, self.size.0, self.size.1] });
            }
            let twice = long(a) <= 0.1 * long(b).min(long(earlier)) && long(b).min(long(earlier)) >= 2.0 * points && earlier[0] * b[0] + earlier[1] * b[1] > 0.0;
            // (A turn that goes on: both steps point the same way, or one is none.)
            if step >= 6.0 * points && one_way >= 0.0 {
                let usual_part = (a[0] * whole[0] + a[1] * whole[1]) / (step * step);
                if between {
                    self.seen.between += 1;
                    self.seen.on_the_way += usual_part as f64;
                }
                if between && (usual_part - 0.5).abs() > 0.2 {
                    self.uneven.push_back(number);
                    while self.uneven.front().is_some_and(|n| n + 60 < number) {
                        self.uneven.pop_front();
                    }
                    if self.uneven.len() >= 5 {
                        out.push(Found { kind: Kind::Uneven, number, span, by: 100.0 * (usual_part - 0.5).abs(), cells: cells.len() as u32, at: [0, 0, self.size.0, self.size.1] });
                    }
                }
            }
            // Parts that stand still for this one picture, where they moved into the one before it and move on out of it, while others go on. All of it: the
            // picture before once more.
            if let Some(e) = self.past.iter().rev().nth(1).filter(|p| p.number + 2 == number) {
                let f = |w: [i16; 2]| [w[0] as f32, w[1] as f32];
                // (Some: whether it stands.)
                let l: Vec<Option<bool>> = (0..cells.len())
                    .map(|i| {
                        let (a, b, c) = (f(e.ways[i]), f(l.ways[i]), f(ways[i]));
                        let least = long(a).min(long(c));
                        if l.detail[i] < 2.0 * PLAIN || least < 2.0 * points || a[0] * c[0] + a[1] * c[1] < 0.5 * long(a) * long(c) {
                            return None;
                        }
                        let part = (a[0] * b[0] + a[1] * b[1]) / (long(a) * long(a));
                        if long(b) <= 0.2 * least { Some(true) } else { (0.4..2.5).contains(&part).then_some(false) }
                    })
                    .collect();
                let count = |v: bool| l.iter().filter(|x| **x == Some(v)).count();
                let (stand, go_on) = (count(true), count(false));
                if twice && stand > 9 * go_on {
                    out.push(Found { kind: Kind::Twice, number, span, by: long(b) / points, cells: stand as u32, at: [0, 0, self.size.0, self.size.1] });
                }
                let v: Vec<f32> = l.iter().map(|x| (*x == Some(true)) as u32 as f32).collect();
                if let Some(p) = patches(&v, grid).first().filter(|p| p.by * scale >= 6.0 && go_on as f32 * scale >= 60.0) {
                    out.push(Found { kind: Kind::Behind, number, span, by: p.by * scale, cells: p.cells, at: self.area(p) });
                }
            }
        }
        self.past.push_back(Past { number, ways, detail, new, usual: on });
        // Something new at once in the third last picture, with as good as nothing new at the place before and since.
        if self.past.len() >= 8 {
            let k = self.past.len() - 4;
            let there = &self.past[k];
            // (Most of the picture new: another scene, not a thing in this one.)
            let share = there.new.iter().filter(|n| **n > 4.0).count() as f32 / there.new.len() as f32;
            if share < 0.4 && self.past.iter().zip(self.past.iter().skip(1)).all(|(a, b)| a.number + 1 == b.number) {
                let v: Vec<f32> = (0..there.new.len())
                    .map(|i| {
                        let most = self.past.iter().enumerate().filter(|x| x.0 != k).map(|x| x.1.new[i]).fold(0f32, f32::max);
                        there.new[i] - 4.0 - 4.0 * most
                    })
                    .collect();
                if let Some(p) = patches(&v, grid).first().filter(|p| p.by * scale >= self.pop) {
                    // (The grid's pictures: what was new is in the one after.)
                    let f = Found { kind: Kind::Pop, number: there.number + 1, span, by: p.by * scale, cells: p.cells, at: self.area(p) };
                    out.push(f);
                }
            }
            self.past.pop_front();
        }
        out
    }

    /// Puts a fault to those it belongs to. Whether pictures of it are worth keeping: it is new, or much worse than what was kept.
    pub fn put(&mut self, f: Found) -> (Event, bool) {
        let touch = |a: &Area, b: &Area| a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
        // (Seen in one picture against its neighbours and against those further off: one fault.)
        if let Some(e) = self.open.iter_mut().find(|e| e.worst.kind == f.kind && touch(&e.at, &f.at) && f.number <= e.last + OVER && f.number + OVER >= e.first) {
            e.times += (f.number != e.last) as u32;
            (e.first, e.last) = (e.first.min(f.number), e.last.max(f.number));
            e.at = [e.at[0].min(f.at[0]), e.at[1].min(f.at[1]), e.at[2].max(f.at[2]), e.at[3].max(f.at[3])];
            let worse = f.by > 2.0 * e.worst.by;
            if worse {
                e.worst = f;
            }
            return (*e, worse);
        }
        self.ids += 1;
        let e = Event { worst: f, first: f.number, last: f.number, times: 1, at: f.at, id: self.ids };
        self.open.push(e);
        (e, true)
    }

    /// The events that are over by picture `number` (all: `u64::MAX`).
    pub fn over(&mut self, number: u64) -> Vec<Event> {
        let (done, open) = self.open.drain(..).partition(|e| number == u64::MAX || e.last + OVER < number);
        self.open = open;
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const GRID: (u32, u32) = (40, 23);
    const SIZE: (u32, u32) = (1280, 720);

    /// A picture of a scene that moves by `way`, with nothing wrong.
    fn plain(way: [i16; 2]) -> Vec<Cell> {
        vec![Cell { same: 1024, colors: [[1024 * 300; 3]; 3], detail: 1024 * 6, way, ..Cell::default() }; 920]
    }
    fn within(l: &mut [Cell], at: [usize; 4], f: impl Fn(&mut Cell)) {
        for y in at[1]..=at[3] {
            for x in at[0]..=at[2] {
                f(&mut l[y * 40 + x]);
            }
        }
    }

    #[test]
    fn nothing_wrong_says_nothing() {
        let mut j = Judge::new(SIZE, GRID);
        for n in 2..40 {
            assert_eq!(j.look(n, 1, &plain([8, 0]), n % 2 == 0), vec![]);
            assert_eq!(j.look(n, 4, &plain([32, 0]), n % 2 == 0), vec![]);
        }
        assert_eq!((j.seen.pictures, j.seen.moving, j.seen.between), (38, 38, 18));
        assert!((j.seen.on_the_way / j.seen.between as f64 - 0.5).abs() < 1e-6);
    }

    #[test]
    fn a_thing_gone_for_one_picture() {
        let mut j = Judge::new(SIZE, GRID);
        let mut l = plain([0, 0]);
        within(&mut l, [10, 5, 12, 6], |c| (c.missing, c.missing_by) = (700, 700 * 40));
        let f = j.look(7, 1, &l, false);
        assert_eq!((f.len(), f[0].kind, f[0].cells, f[0].at), (1, Kind::Flash, 6, [320, 160, 416, 224]));
        // (A few cells a little off, as in any fight, are nothing.)
        let mut l = plain([0, 0]);
        within(&mut l, [10, 5, 12, 6], |c| (c.foreign, c.foreign_by) = (200, 200 * 30));
        assert_eq!(j.look(8, 1, &l, false), vec![]);
    }

    #[test]
    fn a_light_out_for_one_picture() {
        let mut j = Judge::new(SIZE, GRID);
        let dim = |by: u32| {
            let mut l = plain([2, 0]);
            within(&mut l, [20, 2, 34, 11], |c| c.colors[1] = [1024 * (300 - by); 3]);
            l
        };
        // (16 of 1023: four of 255.)
        let f = j.look(3, 1, &dim(16), true);
        assert_eq!((f.len(), f[0].kind, f[0].cells, f[0].at), (1, Kind::Shade, 150, [640, 64, 1120, 384]));
        assert_eq!(j.look(4, 1, &dim(3), true), vec![]);
        // On its way from bright to dark it is no fault.
        let mut l = plain([2, 0]);
        within(&mut l, [20, 2, 34, 11], |c| c.colors = [[1024 * 340; 3], [1024 * 310; 3], [1024 * 300; 3]]);
        assert_eq!(j.look(5, 1, &l, true), vec![]);
    }

    #[test]
    fn what_stays_behind() {
        // (Look n says how picture n + 1 moved from picture n.) A cloud that stays in every picture between while all turns by 10, and goes 20 with the next.
        let cloud = |way: i16, at: [usize; 4]| {
            let mut l = plain([10, 0]);
            within(&mut l, at, |c| c.way = [way, 0]);
            l
        };
        let run = |ways: [i16; 6], at| {
            let mut j = Judge::new(SIZE, GRID);
            (0..6).flat_map(|n| j.look(n as u64 + 3, 1, &cloud(ways[n], at), false)).map(|f| (f.kind, f.number, f.cells, f.at)).collect::<Vec<_>>()
        };
        let l = run([20, 0, 20, 0, 20, 0], [10, 5, 18, 9]);
        assert_eq!(l, [(Kind::Behind, 5, 45, [320, 160, 608, 320]), (Kind::Behind, 7, 45, [320, 160, 608, 320])]);
        // The interface stands in all of them, a thing of its own goes its own way: no fault.
        assert_eq!(run([0; 6], [10, 5, 18, 9]), []);
        assert_eq!(run([-6, -6, -5, -6, -7, -6], [10, 5, 18, 9]), []);
        // Torn: the larger, lower part of one picture is the one before's.
        assert_eq!(run([10, 10, 0, 20, 10, 10], [0, 9, 39, 22]), [(Kind::Behind, 6, 560, [0, 288, 1280, 720])]);
    }

    #[test]
    fn the_same_picture_twice() {
        let mut j = Judge::new(SIZE, GRID);
        let l: Vec<_> = (3..12).flat_map(|n| j.look(n, 1, &plain([if n == 7 { 0 } else { 5 }, 0]), false)).map(|f| (f.kind, f.number)).collect();
        // (Look 7 says picture 8 didn't move from 7.)
        assert_eq!(l, [(Kind::Twice, 8)]);
        // A camera that stops, or starts, does nothing wrong.
        let mut j = Judge::new(SIZE, GRID);
        assert_eq!((3..12).flat_map(|n| j.look(n, 1, &plain([if n > 6 { 0 } else { 5 }, 0]), false)).count(), 0);
        let mut j = Judge::new(SIZE, GRID);
        assert_eq!((3..12).flat_map(|n| j.look(n, 1, &plain([if n < 6 { 0 } else { 5 }, 0]), false)).count(), 0);
    }

    #[test]
    fn pictures_between_that_are_not_half_way() {
        let mut j = Judge::new(SIZE, GRID);
        let mut found = Vec::new();
        for n in 2..30 {
            // (Every picture between is a fifth of the way on.)
            found.extend(j.look(n, 1, &plain([if n % 2 == 1 { 4 } else { 16 }, 0]), n % 2 == 0));
        }
        assert!(!found.is_empty() && found.iter().all(|f| f.kind == Kind::Uneven && (f.by - 30.0).abs() < 1e-3), "{found:?}");
        assert!((j.seen.on_the_way / j.seen.between as f64 - 0.2).abs() < 1e-6);
    }

    #[test]
    fn an_older_picture_once_more() {
        let mut j = Judge::new(SIZE, GRID);
        let mut found = Vec::new();
        // (All go on by 8, one goes back to where the one before the last was.)
        for n in 2..20 {
            found.extend(j.look(n, 1, &plain([[8, -8, 24][(n + 1 == 10) as usize + 2 * (n == 10) as usize], 0]), false));
        }
        assert_eq!(found.iter().map(|f| (f.kind, f.number, f.by)).collect::<Vec<_>>(), [(Kind::Back, 10, 8.0)]);
    }

    #[test]
    fn something_there_at_once() {
        let mut j = Judge::new(SIZE, GRID);
        let mut found = Vec::new();
        for n in 2..30 {
            let mut l = plain([0, 0]);
            if n == 15 {
                within(&mut l, [4, 4, 7, 7], |c| (c.new, c.new_by) = (900, 900 * 30));
            }
            // (A fire: new all the time.)
            within(&mut l, [30, 10, 32, 12], |c| (c.new, c.new_by) = (500, 500 * 30));
            found.extend(j.look(n, 1, &l, false));
        }
        assert_eq!(found.iter().map(|f| (f.kind, f.number, f.at)).collect::<Vec<_>>(), [(Kind::Pop, 16, [128, 128, 256, 256])]);
    }

    #[test]
    fn faults_that_belong_together() {
        let mut j = Judge::new(SIZE, GRID);
        let f = |number, by, x: u32| Found { kind: Kind::Flash, number, span: 1, by, cells: 9, at: [x, 100, x + 100, 200] };
        assert!(j.put(f(10, 100.0, 0)).1);
        for n in 1..20 {
            assert!(!j.put(f(10 + 2 * n, 110.0, 20)).1);
        }
        assert!(j.put(f(60, 500.0, 40)).1, "much worse");
        let (e, new) = j.put(f(61, 100.0, 600));
        assert!(new && e.id == 2, "elsewhere");
        assert_eq!(j.over(100), vec![]);
        let l = j.over(152);
        assert_eq!((l.len(), l[0].id), (2, 1));
        assert_eq!((l[0].times, l[0].first, l[0].last, l[0].worst.number, l[0].at), (21, 10, 60, 60, [0, 100, 140, 200]));
        assert_eq!(j.over(u64::MAX), vec![]);
    }
}
