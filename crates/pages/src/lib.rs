//! Pages of settings as a game's menu shows them: rows with a label and a value, one of them chosen, more of them than fit at once; worked by keys, a
//! controller's buttons or a pointer.
//!
//! Nothing here knows whose settings these are, what they do or what draws them. The program gives the page as it is now (`Page`), how it is to look
//! (`Look`: places, sizes and colours, in units of its own, up is up) and how wide its letters are (`Letters`). `Book::work` takes what the player did
//! since the last frame and says what came of it (`Done`); `Book::draw` says what to draw (`Draw`).

pub mod draw;
pub mod work;

pub use draw::{Draw, Letters, Look, Rect, Style};
pub use work::{Book, Done, Input};

/// A page: its name, and its rows from the top.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Page {
    pub name: String,
    pub title: String,
    pub rows: Vec<Row>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// What the program knows it by.
    pub id: String,
    pub label: String,
    /// What it does, for beside the list.
    pub help: String,
    pub what: What,
    /// It can't be used now, and why. (It can still be chosen, to read that.)
    pub off: Option<String>,
}
#[derive(Clone, Debug, PartialEq)]
pub enum What {
    /// Stands over the rows that follow; can't be chosen.
    Heading,
    /// Something to press; a word at its right, or none.
    Press(String),
    /// One of several values: its text, and whether another one comes before and after it.
    Choice { text: String, before: bool, after: bool },
    /// A number as a bar: how full it is (0 to 1), and its text.
    Bar { full: f32, text: String },
    /// What is set to keys or buttons. Pressing it waits for a new one.
    Keys(String),
}
impl Row {
    pub fn new(id: &str, label: &str, help: &str, what: What) -> Row {
        Row { id: id.into(), label: label.into(), help: help.into(), what, off: None }
    }
    pub fn heading(label: &str) -> Row {
        Row::new("", label, "", What::Heading)
    }
    pub fn can_be_chosen(&self) -> bool {
        self.what != What::Heading
    }
}
