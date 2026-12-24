//! What a page looks like: where its rows are, and what is to be drawn for them.

use crate::work::Book;
use crate::{Page, Row, What};

/// Left, bottom, right, top.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub left: f32,
    pub bottom: f32,
    pub right: f32,
    pub top: f32,
}
impl Rect {
    pub const fn new(left: f32, bottom: f32, right: f32, top: f32) -> Rect {
        Rect { left, bottom, right, top }
    }
    pub fn has(&self, [x, y]: [f32; 2]) -> bool {
        (self.left..self.right).contains(&x) && (self.bottom..self.top).contains(&y)
    }
    /// What both have (nothing: as good as empty).
    pub fn and(&self, o: &Rect) -> Rect {
        let (left, bottom) = (self.left.max(o.left), self.bottom.max(o.bottom));
        Rect { left, bottom, right: self.right.min(o.right).max(left), top: self.top.min(o.top).max(bottom) }
    }
    pub fn is_empty(&self) -> bool {
        self.right <= self.left || self.top <= self.bottom
    }
}
/// Letters of one of the program's fonts in a size, both numbers of the program's own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Style {
    pub font: u32,
    pub size: f32,
}
/// What the program knows of its letters.
pub trait Letters {
    fn width(&self, style: Style, text: &str) -> f32;
    /// From one line to the next.
    fn line(&self, style: Style) -> f32;
}
/// Red, green, blue, and how strong: 0 to 1.
pub type Colour = [f32; 4];
/// One thing to draw. What comes later lies on top; nothing reaches beyond `clip`.
#[derive(Clone, Debug, PartialEq)]
pub enum Draw {
    Box { at: Rect, colour: Colour, clip: Rect },
    /// Any four corners, one after the other round it.
    Shape { corners: [[f32; 2]; 4], colour: Colour, clip: Rect },
    /// A line of text from `x` on, in the middle of the height `y`.
    Text { x: f32, y: f32, style: Style, colour: Colour, text: String, clip: Rect },
}

/// How pages look.
#[derive(Clone, Debug)]
pub struct Look {
    /// Where the list is seen, and where the help beside it stands.
    pub list: Rect,
    pub help: Rect,
    pub heading: Style,
    pub row: Style,
    pub help_title: Style,
    pub help_text: Style,
    /// From one row to the next; from a row to the heading of the next part, and from a heading to its first row.
    pub step: f32,
    pub apart: f32,
    /// The first line's middle, below the list's top.
    pub first: f32,
    /// From the list's left: headings, labels; from its right: where values end; the bar on the chosen row (from both sides); how high that is.
    pub heading_in: f32,
    pub label_in: f32,
    pub value_in: f32,
    pub chosen_in: [f32; 2],
    pub chosen_high: f32,
    /// How long a number's bar is, and how high.
    pub bar: [f32; 2],
    /// The mark at the list's right side that says how far down it is: from the list's right side, how wide, how high.
    pub scroll: [f32; 3],
    pub text: Colour,
    pub headings: Colour,
    pub dim: Colour,
    pub chosen: Colour,
    pub on_chosen: Colour,
    pub accent: Colour,
    pub track: Colour,
}

/// Where a page's rows are: the middle of each, from the list's top down (0 is the top, less is lower), and how long the whole is.
pub(crate) fn places(page: &Page, look: &Look) -> (Vec<f32>, f32) {
    let mut y = -look.first;
    let mut l = Vec::with_capacity(page.rows.len());
    for (i, r) in page.rows.iter().enumerate() {
        if i > 0 {
            y -= if r.can_be_chosen() { look.step } else { look.apart };
        }
        l.push(y);
    }
    (l, -y + look.first)
}
impl Look {
    /// How far the list can go up at most.
    pub(crate) fn most(&self, long: f32) -> f32 {
        (long - (self.list.top - self.list.bottom)).max(0.0)
    }
    /// The bar of a row's number, for a row whose middle is at `y`.
    pub(crate) fn bar_at(&self, y: f32) -> Rect {
        let right = self.list.right - self.value_in;
        Rect::new(right - self.bar[0], y - self.bar[1] * 0.5, right, y + self.bar[1] * 0.5)
    }
}

/// A text in lines no wider than `width`; what its lines were broken by goes, but for the ends the text itself has.
pub fn wrapped(letters: &dyn Letters, style: Style, text: &str, width: f32) -> Vec<String> {
    let mut out = Vec::new();
    for part in text.split('\n') {
        let mut line = String::new();
        for word in part.split_whitespace() {
            let longer = if line.is_empty() { word.to_string() } else { format!("{line} {word}") };
            if !line.is_empty() && letters.width(style, &longer) > width {
                out.push(std::mem::replace(&mut line, word.to_string()));
            } else {
                line = longer;
            }
        }
        out.push(line);
    }
    out
}
/// The text, or as much of it as fits, with an ellipsis.
fn fitting(letters: &dyn Letters, style: Style, text: &str, width: f32) -> String {
    if letters.width(style, text) <= width {
        return text.into();
    }
    let mut t: Vec<char> = text.chars().collect();
    while !t.is_empty() {
        t.pop();
        let s = format!("{}...", t.iter().collect::<String>().trim_end());
        if letters.width(style, &s) <= width {
            return s;
        }
    }
    String::new()
}
fn faded(c: Colour, by: f32) -> Colour {
    [c[0], c[1], c[2], c[3] * by]
}

impl Book {
    /// Everything of the page as it stands now, `strength` strong (0 to 1).
    pub fn draw(&self, page: &Page, look: &Look, letters: &dyn Letters, strength: f32) -> Vec<Draw> {
        let mut out = Vec::new();
        let (at, long) = places(page, look);
        let f = |c: Colour| faded(c, strength);
        let clip = look.list;
        let up = look.list.top + self.scrolled();
        // The bar on the chosen row, then the rows: where the bar lies their letters have its other colour, however far it has come.
        let chosen = self.bar().map(|y| {
            let y = up + y;
            Rect::new(clip.left + look.chosen_in[0], y - look.chosen_high * 0.5, clip.right - look.chosen_in[1], y + look.chosen_high * 0.5)
        });
        if let Some(r) = chosen {
            out.push(Draw::Box { at: r, colour: f(look.chosen), clip });
        }
        // (Above it, on it, below it.)
        let bands: Vec<(Rect, bool)> = match chosen {
            Some(r) => vec![
                (clip.and(&Rect::new(clip.left, r.top, clip.right, clip.top.max(r.top))), false),
                (clip.and(&Rect::new(clip.left, r.bottom, clip.right, r.top)), true),
                (clip.and(&Rect::new(clip.left, clip.bottom.min(r.bottom), clip.right, r.bottom)), false),
            ],
            None => vec![(clip, false)],
        };
        for (i, r) in page.rows.iter().enumerate() {
            let y = up + at[i];
            if y - look.step > clip.top || y + look.step < clip.bottom {
                continue;
            }
            for (band, on) in bands.iter().filter(|(b, _)| !b.is_empty() && b.bottom < y + look.step && b.top > y - look.step) {
                self.row(r, i, y, look, letters, *on, f, *band, &mut out);
            }
        }
        // How far down the list is.
        let most = look.most(long);
        if most > 0.0 {
            let right = clip.right - look.scroll[0];
            let track = Rect::new(right - look.scroll[1], clip.bottom, right, clip.top);
            out.push(Draw::Box { at: track, colour: f(look.track), clip });
            let high = clip.top - clip.bottom;
            let size = look.scroll[2].min(high);
            let top = clip.top - (high - size) * (self.scrolled() / most).clamp(0.0, 1.0);
            out.push(Draw::Box { at: Rect::new(track.left, top - size, right, top), colour: f(look.text), clip });
        }
        self.beside(page, look, letters, f, &mut out);
        out
    }
    #[allow(clippy::too_many_arguments)]
    fn row(&self, r: &Row, i: usize, y: f32, look: &Look, letters: &dyn Letters, on: bool, f: impl Fn(Colour) -> Colour, clip: Rect, out: &mut Vec<Draw>) {
        let list = look.list;
        if r.what == What::Heading {
            let colour = f(if on { look.on_chosen } else { look.headings });
            return out.push(Draw::Text { x: list.left + look.heading_in, y, style: look.heading, colour, text: r.label.clone(), clip });
        }
        let mine = self.chosen(i);
        let colour = f(match (on, r.off.is_some()) {
            (true, false) => look.on_chosen,
            (true, true) => faded(look.on_chosen, 0.5),
            (false, false) => look.text,
            (false, true) => look.dim,
        });
        let style = look.row;
        let right = list.right - look.value_in;
        let mut write = |x: f32, text: String| out.push(Draw::Text { x, y, style, colour, text, clip });
        // The value first: what is left of the row's width is the label's.
        let gap = letters.width(style, "  ").max(1.0);
        let taken = match &r.what {
            What::Heading => 0.0,
            What::Press(t) | What::Keys(t) => {
                let t = if mine && self.waits() && matches!(r.what, What::Keys(_)) { self.asks.clone() } else { t.clone() };
                let t = fitting(letters, style, &t, (right - list.left - look.label_in) * 0.6);
                let w = letters.width(style, &t);
                write(right - w, t);
                w
            }
            What::Choice { text, before, after } => {
                let t = fitting(letters, style, text, (right - list.left - look.label_in) * 0.6);
                let w = letters.width(style, &t);
                write(right - w, t);
                if mine && on {
                    // (Marks to both sides for what can still be chosen.)
                    let (h, c) = (look.step * 0.16, colour);
                    let mut mark = |x: f32, way: f32| {
                        let tip = [x + way * h, y];
                        out.push(Draw::Shape { corners: [[x, y + h], tip, tip, [x, y - h]], colour: c, clip });
                    };
                    if *before {
                        mark(right - w - gap, -1.0);
                    }
                    if *after {
                        mark(right + gap, 1.0);
                    }
                }
                w + gap * 2.0
            }
            What::Bar { full, text } => {
                let b = look.bar_at(y);
                let w = letters.width(style, text);
                write(b.left - gap - w, text.clone());
                // (Its ends lean; what is full of it ends upright.)
                let lean = look.bar[1] * 0.75;
                let to = b.left + (b.right - b.left) * full.clamp(0.0, 1.0);
                let part = |from: f32, to: f32| {
                    let top = |x: f32| x.clamp(b.left + lean, b.right);
                    let low = |x: f32| x.clamp(b.left, b.right - lean);
                    [[top(from), b.top], [top(to), b.top], [low(to), b.bottom], [low(from), b.bottom]]
                };
                out.push(Draw::Shape { corners: part(to, b.right), colour: [colour[0], colour[1], colour[2], colour[3] * 0.35], clip });
                if to > b.left {
                    out.push(Draw::Shape { corners: part(b.left, to), colour, clip });
                }
                w + gap + look.bar[0]
            }
        };
        let left = list.left + look.label_in;
        let label = fitting(letters, style, &r.label, right - taken - gap - left);
        out.push(Draw::Text { x: left, y, style, colour, text: label, clip });
    }
    /// The chosen row's name and help beside the list.
    fn beside(&self, page: &Page, look: &Look, letters: &dyn Letters, f: impl Fn(Colour) -> Colour, out: &mut Vec<Draw>) {
        let Some(r) = page.rows.get(self.row).filter(|r| r.can_be_chosen()) else { return };
        let h = look.help;
        let mut y = h.top - letters.line(look.help_title) * 0.5;
        for t in wrapped(letters, look.help_title, &r.label, h.right - h.left) {
            out.push(Draw::Text { x: h.left, y, style: look.help_title, colour: f(look.accent), text: t, clip: h });
            y -= letters.line(look.help_title);
        }
        y += letters.line(look.help_title) * 0.5;
        out.push(Draw::Box { at: Rect::new(h.left, y - 2.0, h.right, y), colour: f(look.accent), clip: h });
        let line = letters.line(look.help_text);
        y -= line * 1.2;
        let mut write = |text: &str, colour: Colour, y: &mut f32| {
            for t in wrapped(letters, look.help_text, text, h.right - h.left) {
                out.push(Draw::Text { x: h.left, y: *y, style: look.help_text, colour, text: t, clip: h });
                *y -= line;
            }
        };
        write(&r.help, f(look.headings), &mut y);
        if let Some(why) = &r.off {
            y -= line * 0.6;
            write(why, f(look.accent), &mut y);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Letters that are all half as wide as their size.
    pub struct Plain;
    impl Letters for Plain {
        fn width(&self, style: Style, text: &str) -> f32 {
            text.chars().count() as f32 * style.size * 0.5
        }
        fn line(&self, style: Style) -> f32 {
            style.size
        }
    }
    pub fn look() -> Look {
        let s = |font, size| Style { font, size };
        Look {
            list: Rect::new(-900.0, -400.0, 0.0, 400.0),
            help: Rect::new(30.0, -400.0, 900.0, 400.0),
            heading: s(1, 40.0),
            row: s(0, 30.0),
            help_title: s(1, 40.0),
            help_text: s(0, 26.0),
            step: 46.0,
            apart: 67.0,
            first: 40.0,
            heading_in: 30.0,
            label_in: 70.0,
            value_in: 100.0,
            chosen_in: [50.0, 30.0],
            chosen_high: 44.0,
            bar: [250.0, 14.0],
            scroll: [6.0, 14.0, 50.0],
            text: [0.6, 0.6, 0.6, 1.0],
            headings: [1.0; 4],
            dim: [0.3, 0.3, 0.3, 1.0],
            chosen: [0.6, 0.6, 0.6, 1.0],
            on_chosen: [0.1, 0.1, 0.1, 1.0],
            accent: [1.0, 0.7, 0.1, 1.0],
            track: [1.0, 1.0, 1.0, 0.1],
        }
    }
    pub fn page(rows: usize) -> Page {
        let mut l = vec![Row::heading("One")];
        l.extend((0..rows).map(|i| Row::new(&format!("r{i}"), &format!("Row {i}"), "What it does.", What::Choice { text: "On".into(), before: false, after: true })));
        Page { name: "p".into(), title: "P".into(), rows: l }
    }

    #[test]
    fn a_text_is_broken_between_words() {
        let s = Style { font: 0, size: 10.0 };
        assert_eq!(wrapped(&Plain, s, "one two three four", 40.0), ["one two", "three", "four"]);
        assert_eq!(wrapped(&Plain, s, "one\n\ntwo", 40.0), ["one", "", "two"]);
        assert_eq!(wrapped(&Plain, s, "unbreakable", 20.0), ["unbreakable"]);
        assert_eq!(fitting(&Plain, s, "one two three", 40.0), "one t...");
    }
    #[test]
    fn letters_on_the_bar_have_its_other_colour() {
        let (p, l) = (page(3), look());
        let mut b = Book::new(&p);
        b.settle(&p, &l);
        let d = b.draw(&p, &l, &Plain, 1.0);
        let of = |t: &str| d.iter().filter_map(|x| match x { Draw::Text { text, colour, clip, .. } if text == t && clip.left < 0.0 => Some((*colour, *clip)), _ => None }).collect::<Vec<_>>();
        // The chosen one, first below its heading: dark, and only within the bar.
        let first = of("Row 0");
        let bar = d.iter().find_map(|x| match x { Draw::Box { at, .. } => Some(*at), _ => None }).unwrap();
        assert_eq!((bar.top, bar.bottom), (400.0 - 86.0 + 22.0, 400.0 - 86.0 - 22.0));
        assert!(first.iter().any(|(c, clip)| *c == l.on_chosen && clip.top == bar.top && clip.bottom == bar.bottom));
        assert!(of("Row 2").iter().all(|(c, _)| *c == l.text));
        // Its help stands beside it.
        assert!(d.iter().any(|x| matches!(x, Draw::Text { text, x, .. } if text == "What it does." && *x == 30.0)));
        // Nothing reaches out of the list or the help.
        for x in &d {
            let clip = match x { Draw::Box { clip, .. } | Draw::Shape { clip, .. } | Draw::Text { clip, .. } => clip };
            assert!(l.list.and(clip) == *clip || l.help.and(clip) == *clip, "{x:?}");
        }
    }
    #[test]
    fn a_long_list_shows_how_far_down_it_is() {
        let (p, l) = (page(40), look());
        let mut b = Book::new(&p);
        b.settle(&p, &l);
        let mark = |b: &Book| b.draw(&p, &l, &Plain, 1.0).iter().rev().find_map(|x| match x { Draw::Box { at, colour, .. } if *colour == l.text && at.right == -6.0 => Some(*at), _ => None }).unwrap();
        assert_eq!(mark(&b).top, 400.0);
        b.row = 40;
        b.settle(&p, &l);
        assert!((mark(&b).bottom + 400.0).abs() < 0.01);
        // One that fits shows none.
        let short = page(3);
        let b = Book::new(&short);
        assert!(!b.draw(&short, &l, &Plain, 1.0).iter().any(|x| matches!(x, Draw::Box { at, .. } if at.right == -6.0)));
    }
}
