//! What keys, buttons and a pointer do on a page.

use crate::draw::{Look, places};
use crate::{Page, What};

/// What the player did since the last frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Input {
    /// Seconds since then.
    pub time: f32,
    /// Held now. (Held on they go on by themselves, ever quicker along a bar.)
    pub up: bool,
    pub down: bool,
    pub left: bool,
    pub right: bool,
    /// Pressed just now: take it; go back; as it comes.
    pub ok: bool,
    pub back: bool,
    pub reset: bool,
    /// Where the pointer is, if there is one in use, and whether it has moved.
    pub pointer: Option<[f32; 2]>,
    pub moved: bool,
    /// Its button went down just now; it is held down.
    pub click: bool,
    pub held: bool,
    /// Turns of the wheel, up is more.
    pub wheel: f32,
}
/// What came of it.
#[derive(Clone, Debug, PartialEq)]
pub enum Done {
    /// Another row is chosen.
    Chose,
    /// The row's value is to be the next one (1) or the one before (-1), or so many further.
    Turn(String, i32),
    /// A bar was pulled to so full.
    Pull(String, f32),
    Press(String),
    /// This row is to be as it comes.
    Reset(String),
    /// The next key or button pressed is the row's (`Book::ask`).
    Ask(String),
    /// Nothing can be done there.
    Refuse,
    Back,
}

/// Held this long a direction begins to go on by itself, then so often.
const WAITS: f32 = 0.4;
const AGAIN: f32 = 0.09;
/// The list and the bar on the chosen row come so much of the way in a second (of what is left, as e to the power).
const QUICK: f32 = 24.0;

/// Where the player is on a page.
#[derive(Clone, Debug, Default)]
pub struct Book {
    /// The chosen row.
    pub row: usize,
    /// How far the list has gone up, and how far it is to go; none until it was seen first.
    at: Option<f32>,
    to: f32,
    /// The middle of the bar on the chosen row, from the list's top, and where it is to be.
    bar: Option<f32>,
    bar_to: f32,
    /// The direction held (0 up, 1 down, 2 left, 3 right), for how long, and how often it went on by itself.
    held: Option<(u8, f32, u32)>,
    /// The bar that is being pulled with the pointer.
    pulls: Option<usize>,
    /// The chosen row waits for a key: what stands there meanwhile.
    pub asks: String,
    asking: bool,
}

impl Book {
    /// At a page's first row that can be chosen.
    pub fn new(page: &Page) -> Book {
        Book { row: page.rows.iter().position(|r| r.can_be_chosen()).unwrap_or(0), ..Default::default() }
    }
    pub(crate) fn scrolled(&self) -> f32 {
        self.at.unwrap_or(self.to)
    }
    pub(crate) fn bar(&self) -> Option<f32> {
        self.bar
    }
    /// Whether the list or its bar was somewhere else before: it may still be on its way.
    pub fn glides(&self, before: &Book) -> bool {
        self.at != before.at || self.bar != before.bar
    }
    /// The height of the middle of the bar on the chosen row (a program's own mark stands there).
    pub fn bar_at(&self, look: &Look) -> Option<f32> {
        Some(look.list.top + self.scrolled() + self.bar?)
    }
    pub(crate) fn chosen(&self, row: usize) -> bool {
        row == self.row
    }
    pub fn waits(&self) -> bool {
        self.asking
    }
    /// The chosen row waits for a key or a button, or no longer.
    pub fn ask(&mut self, what_stands_there: Option<&str>) {
        self.asking = what_stands_there.is_some();
        self.asks = what_stands_there.unwrap_or_default().into();
    }
    /// Everything at its place at once (a page that has just been opened).
    pub fn settle(&mut self, page: &Page, look: &Look) {
        self.aim(page, look, true);
        (self.at, self.bar) = (Some(self.to), Some(self.bar_to));
    }
    /// Where the list and the bar are to be. `follow`: so that the chosen row is seen, with one more to either side.
    fn aim(&mut self, page: &Page, look: &Look, follow: bool) {
        let (at, long) = places(page, look);
        self.row = self.row.min(page.rows.len().saturating_sub(1));
        let Some(y) = at.get(self.row).copied() else { return };
        self.bar_to = y;
        let high = look.list.top - look.list.bottom;
        if follow {
            // (The first row brings its heading along.)
            let first = !page.rows[..self.row].iter().any(|r| r.can_be_chosen());
            let above = if first { 0.0 } else { -y - look.step * 1.6 };
            let below = -y + look.step * 1.6 - high;
            self.to = self.to.max(below).min(above);
        }
        self.to = self.to.clamp(0.0, look.most(long));
    }
    fn step(&mut self, page: &Page, by: i32, round: bool) -> bool {
        let n = page.rows.len() as i32;
        let mut i = self.row as i32;
        for _ in 0..n {
            i += by;
            if round {
                i = i.rem_euclid(n);
            }
            match usize::try_from(i).ok().and_then(|k| page.rows.get(k)) {
                Some(r) if r.can_be_chosen() => {
                    let other = self.row != i as usize;
                    self.row = i as usize;
                    return other;
                }
                Some(_) => {}
                None => return false,
            }
        }
        false
    }
    /// What the player did since the last frame. While a row waits for a key nothing here counts but the time.
    pub fn work(&mut self, page: &Page, look: &Look, i: &Input) -> Vec<Done> {
        let mut done = Vec::new();
        self.row = self.row.min(page.rows.len().saturating_sub(1));
        if self.at.is_none() || self.bar.is_none() {
            self.settle(page, look);
        }
        let mut follow = false;
        if !self.asking && !page.rows.is_empty() {
            // The pointer: what is under it is chosen as soon as it moves.
            let (at, _) = places(page, look);
            let up = look.list.top + self.scrolled();
            let row_at = |p: [f32; 2]| {
                at.iter().enumerate().find(|(k, y)| page.rows[*k].can_be_chosen() && (p[1] - (up + **y)).abs() <= look.step * 0.5).map(|x| x.0).filter(|_| look.list.has(p))
            };
            if !i.held {
                self.pulls = None;
            }
            let under = i.pointer.and_then(row_at);
            if let Some(k) = under.filter(|k| (i.moved || i.click) && self.pulls.is_none() && *k != self.row) {
                self.row = k;
                done.push(Done::Chose);
            }
            let pointer = i.pointer.unwrap_or_default();
            if let Some(k) = under.filter(|_| i.click) {
                let r = &page.rows[k];
                match (&r.what, r.off.is_some()) {
                    (_, true) => done.push(Done::Refuse),
                    (What::Bar { .. }, _) => {
                        let b = look.bar_at(up + at[k]);
                        if (b.left - look.step * 0.5..b.right + look.step * 0.5).contains(&pointer[0]) {
                            self.pulls = Some(k);
                        }
                    }
                    (What::Choice { before, after, .. }, _) => {
                        // (On the value's left side the one before, else the next; at the end it begins anew.)
                        let right = look.list.right - look.value_in;
                        let by = if *before && !*after || *before && pointer[0] > look.list.left + (look.list.right - look.list.left) * 0.5 && pointer[0] < right - look.step * 2.0 { -1 } else { 1 };
                        done.push(Done::Turn(r.id.clone(), by));
                    }
                    (What::Press(_), _) => done.push(Done::Press(r.id.clone())),
                    (What::Keys(_), _) => done.push(Done::Ask(r.id.clone())),
                    (What::Heading, _) => {}
                }
            }
            if let Some(k) = self.pulls.filter(|k| *k < page.rows.len()) {
                let b = look.bar_at(0.0);
                let to = ((pointer[0] - b.left) / (b.right - b.left)).clamp(0.0, 1.0);
                if let What::Bar { full, .. } = page.rows[k].what
                    && (full - to).abs() > 0.0005
                {
                    done.push(Done::Pull(page.rows[k].id.clone(), to));
                }
            }
            if i.wheel != 0.0 {
                // (The list moves, and the row under the pointer is chosen when it moves next.)
                self.to -= i.wheel * look.step * 2.0;
            }
            // Directions: at once, then by themselves while held.
            let now = [i.up, i.down, i.left, i.right].iter().position(|x| *x).map(|k| k as u8);
            let fires = match (now, self.held) {
                (None, _) => {
                    self.held = None;
                    None
                }
                (Some(k), Some((was, t, n))) if was == k => {
                    let t = t + i.time;
                    let next = WAITS + AGAIN * n as f32;
                    self.held = Some((k, t, if t >= next { n + 1 } else { n }));
                    (t >= next).then_some((k, n + 1))
                }
                (Some(k), _) => {
                    self.held = Some((k, 0.0, 0));
                    Some((k, 0))
                }
            };
            let r = &page.rows[self.row];
            match fires {
                // (Over the end it goes on at the other one only if pressed anew.)
                Some((k @ (0 | 1), n)) => {
                    if self.step(page, if k == 0 { -1 } else { 1 }, n == 0) {
                        done.push(Done::Chose);
                    }
                    follow = true;
                }
                Some((k, n)) => {
                    let way = if k == 2 { -1 } else { 1 };
                    follow = true;
                    match &r.what {
                        _ if r.off.is_some() => done.extend((n == 0).then_some(Done::Refuse)),
                        What::Choice { before, after, .. } => {
                            if if way < 0 { *before } else { *after } {
                                done.push(Done::Turn(r.id.clone(), way));
                            } else if n == 0 {
                                done.push(Done::Refuse);
                            }
                        }
                        // (Quicker the longer it is held.)
                        What::Bar { .. } => done.push(Done::Turn(r.id.clone(), way * if n > 24 { 10 } else if n > 8 { 5 } else { 1 })),
                        _ => {}
                    }
                }
                None => {}
            }
            let r = &page.rows[self.row];
            if i.ok && r.can_be_chosen() {
                follow = true;
                done.push(match &r.what {
                    _ if r.off.is_some() => Done::Refuse,
                    What::Press(_) => Done::Press(r.id.clone()),
                    What::Keys(_) => Done::Ask(r.id.clone()),
                    // (At the end it begins anew.)
                    What::Choice { .. } => Done::Turn(r.id.clone(), 1),
                    What::Bar { .. } | What::Heading => Done::Refuse,
                });
            }
            if i.reset && r.can_be_chosen() && !matches!(r.what, What::Press(_)) {
                done.push(if r.off.is_some() { Done::Refuse } else { Done::Reset(r.id.clone()) });
            }
            if i.back {
                done.push(Done::Back);
            }
        }
        self.aim(page, look, follow);
        let near = 1.0 - (-QUICK * i.time.max(0.0)).exp();
        let come = |at: Option<f32>, to: f32| Some(at.map_or(to, |a| if (to - a).abs() < 0.3 { to } else { a + (to - a) * near }));
        self.at = come(self.at, self.to);
        self.bar = come(self.bar, self.bar_to);
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::tests::{look, page};
    use crate::Row;

    const FRAME: Input = Input { time: 1.0 / 120.0, up: false, down: false, left: false, right: false, ok: false, back: false, reset: false, pointer: None, moved: false, click: false, held: false, wheel: 0.0 };

    #[test]
    fn up_and_down_go_by_rows_and_round() {
        let (p, l) = (page(3), look());
        let mut b = Book::new(&p);
        assert_eq!(b.row, 1);
        assert_eq!(b.work(&p, &l, &Input { down: true, ..FRAME }), [Done::Chose]);
        assert_eq!(b.work(&p, &l, &FRAME), []);
        assert_eq!(b.work(&p, &l, &Input { up: true, ..FRAME }), [Done::Chose]);
        b.work(&p, &l, &FRAME);
        // (Over the heading to the last one.)
        b.work(&p, &l, &Input { up: true, ..FRAME });
        assert_eq!(b.row, 3);
    }
    #[test]
    fn held_on_it_goes_by_itself_and_stops_at_the_end() {
        let (p, l) = (page(6), look());
        let mut b = Book::new(&p);
        let mut n = 0;
        for _ in 0..240 {
            n += b.work(&p, &l, &Input { down: true, ..FRAME }).len();
        }
        assert_eq!((b.row, n), (6, 5));
    }
    #[test]
    fn values_turn_and_refuse_at_their_ends() {
        let (mut p, l) = (page(2), look());
        p.rows[2].off = Some("not here".into());
        let mut b = Book::new(&p);
        assert_eq!(b.work(&p, &l, &Input { right: true, ..FRAME }), [Done::Turn("r0".into(), 1)]);
        b.work(&p, &l, &FRAME);
        assert_eq!(b.work(&p, &l, &Input { left: true, ..FRAME }), [Done::Refuse]);
        b.work(&p, &l, &FRAME);
        assert_eq!(b.work(&p, &l, &Input { ok: true, ..FRAME }), [Done::Turn("r0".into(), 1)]);
        assert_eq!(b.work(&p, &l, &Input { reset: true, ..FRAME }), [Done::Reset("r0".into())]);
        b.work(&p, &l, &Input { down: true, ..FRAME });
        assert_eq!(b.work(&p, &l, &Input { ok: true, ..FRAME }), [Done::Refuse]);
        assert_eq!(b.work(&p, &l, &Input { back: true, ..FRAME }), [Done::Back]);
    }
    #[test]
    fn a_row_that_waits_for_a_key_hears_nothing_else() {
        let (mut p, l) = (page(1), look());
        p.rows.push(Row::new("k", "Jump", "", What::Keys("Space".into())));
        let mut b = Book::new(&p);
        b.row = 2;
        assert_eq!(b.work(&p, &l, &Input { ok: true, ..FRAME }), [Done::Ask("k".into())]);
        b.ask(Some("Press a key"));
        assert_eq!(b.work(&p, &l, &Input { back: true, down: true, ok: true, ..FRAME }), []);
        b.ask(None);
        assert_eq!(b.work(&p, &l, &Input { back: true, ..FRAME }), [Done::Back]);
    }
    #[test]
    fn what_is_under_the_pointer_is_chosen_and_clicked() {
        let (mut p, l) = (page(3), look());
        p.rows.push(Row::new("v", "Volume", "", What::Bar { full: 1.0, text: "100".into() }));
        let mut b = Book::new(&p);
        b.settle(&p, &l);
        // The third row: 40 below the top the heading, then three steps.
        let at = |k: f32| 400.0 - 40.0 - 46.0 * k;
        let moved = Input { pointer: Some([-500.0, at(3.0)]), moved: true, ..FRAME };
        assert_eq!(b.work(&p, &l, &moved), [Done::Chose]);
        assert_eq!(b.row, 3);
        // Lying still it takes nothing from the keys.
        b.work(&p, &l, &Input { up: true, pointer: moved.pointer, ..FRAME });
        assert_eq!(b.row, 2);
        assert_eq!(b.work(&p, &l, &Input { click: true, held: true, ..moved }), [Done::Chose, Done::Turn("r2".into(), 1)]);
        // Outside of the list, and on the heading: nothing.
        assert_eq!(b.work(&p, &l, &Input { pointer: Some([100.0, at(3.0)]), moved: true, click: true, ..FRAME }), []);
        assert_eq!(b.work(&p, &l, &Input { pointer: Some([-500.0, at(0.0)]), moved: true, click: true, ..FRAME }), []);
        // A bar is pulled, also with the pointer far above it, until the button is let go.
        let half = -100.0 - 125.0;
        assert_eq!(b.work(&p, &l, &Input { pointer: Some([half, at(4.0)]), moved: true, click: true, held: true, ..FRAME }), [Done::Chose, Done::Pull("v".into(), 0.5)]);
        assert_eq!(b.work(&p, &l, &Input { pointer: Some([-2000.0, 700.0]), moved: true, held: true, ..FRAME }), [Done::Pull("v".into(), 0.0)]);
        assert_eq!(b.work(&p, &l, &Input { pointer: Some([-2000.0, 700.0]), moved: true, ..FRAME }), []);
    }
    #[test]
    fn a_long_list_follows() {
        let (p, l) = (page(40), look());
        let mut b = Book::new(&p);
        b.settle(&p, &l);
        for _ in 0..30 {
            b.work(&p, &l, &Input { down: true, ..FRAME });
            b.work(&p, &l, &FRAME);
        }
        for _ in 0..240 {
            b.work(&p, &l, &FRAME);
        }
        let (at, _) = places(&p, &l);
        let y = l.list.top + b.scrolled() + at[b.row];
        assert!(b.row == 31 && y > l.list.bottom + 46.0 && y < l.list.top, "{y}");
        // The wheel moves the list, the chosen row stays; it doesn't leave its ends.
        b.work(&p, &l, &Input { wheel: 100.0, ..FRAME });
        (0..240).for_each(|_| drop(b.work(&p, &l, &FRAME)));
        assert_eq!((b.scrolled(), b.row), (0.0, 31));
    }
}
