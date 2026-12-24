//! Whether programs' images are of the kinds the programs were made for: with `GNM_KINDS=1` every draw's and every dispatch's
//! images are looked at, settled or not, and `tell` says what was found (`native kinds`). A test, and a slow one.

use crate::Core;
use crate::programs::{Kind, Program};
use parking_lot::Mutex;
use shaders::{Class, Look, Shape};
use std::collections::BTreeMap;
use std::sync::OnceLock;

#[derive(Default)]
struct Seen {
    fits: u64,
    /// Seen as something else than the program was made for, how often.
    others: Vec<((Shape, Class), u64)>,
    empty: u64,
    /// Its description can't be read (it depends on the lane, or its table isn't there).
    unread: u64,
    /// The program counted as settled when a draw found this image empty or not what it was taken for.
    late: u64,
    /// Where one lay that was empty or couldn't be read, and what stood there: the first and the last.
    example: [String; 2],
}

static SEEN: Mutex<BTreeMap<(String, u32), Seen>> = Mutex::new(BTreeMap::new());

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("GNM_KINDS").is_ok_and(|v| v == "1"))
}

/// One draw's or dispatch's images, and what the edition of the program it takes was made for.
pub fn look(p: &Program, sources: &[shaders::Source], made: &[Kind], user: &[u32], core: &Core) {
    let tables = core.tables();
    let read = |a: u64| tables.word(a);
    if sources.iter().any(|x| x.look(user, &read) == Look::Unread) && tables.busy() {
        return;
    }
    let mut l = SEEN.lock();
    for x in sources {
        let r = x.image.resource;
        let is = made.iter().find(|i| i.0 == r).map_or((x.image.shape, x.image.class), |i| (i.1, i.2));
        let s = l.entry((p.name.clone(), r)).or_default();
        let bad = match x.look(user, &read) {
            Look::Is(shape, class) if (shape, class) == is => {
                s.fits += 1;
                false
            }
            Look::Is(shape, class) => {
                let k = (shape, class);
                match s.others.iter_mut().find(|o| o.0 == k) {
                    Some(o) => o.1 += 1,
                    None => s.others.push((k, 1)),
                }
                true
            }
            Look::Empty => {
                s.empty += 1;
                true
            }
            Look::Unread => {
                s.unread += 1;
                false
            }
            Look::Never => false,
        };
        s.late += (bad && p.settled()) as u64;
        if s.empty + s.unread > 0 && s.fits == 0 {
            let (at, w1, w3) = x.at(user, &read);
            let e = format!("{} {} {} registers {:x?}", at.map_or("?".into(), |a| format!("{a:#x}")), w1.map_or("?".into(), |v| format!("{v:08x}")), w3.map_or("?".into(), |v| format!("{v:08x}")), user);
            if s.example[0].is_empty() {
                s.example[0] = e.clone();
            }
            s.example[1] = e;
        }
    }
}

/// Draws that read an image they are drawn into: the program, the image, what the draw may write of it, how often. (Other makers' cards want rules of their own for
/// that where it is written, `VK_EXT_attachment_feedback_loop_layout`.)
static OWN: Mutex<BTreeMap<(String, String, &'static str), u64>> = Mutex::new(BTreeMap::new());
pub fn own_targets(core: &Core, p: &'static Program, user: &[u32], targets: &[(&str, &'static str)]) {
    let tables = core.tables();
    let read = |a: u64| tables.word(a);
    for x in named(core, p).iter().filter(|x| !x.image.storage) {
        let Some(n) = x.number(user, &read) else { continue };
        let name = core.textures.called(n);
        if let Some(t) = targets.iter().find(|t| t.0 == name) {
            *OWN.lock().entry((p.name.clone(), name, t.1)).or_default() += 1;
        }
    }
}

/// What was found: a line for each image that wasn't always there as its program takes it.
pub fn tell() -> Vec<String> {
    let l = SEEN.lock();
    let mut v = vec![format!("{} images of programs looked at", l.len())];
    v.extend(OWN.lock().iter().map(|((p, t, how), n)| format!("reads what it is drawn into: {t} ({how}), {n} times: {p}")));
    for ((name, r), s) in l.iter().filter(|x| !x.1.others.is_empty() || x.1.empty > 0 || x.1.unread > 0) {
        let what = if !s.others.is_empty() { "OTHER" } else if s.empty > 0 && s.fits == 0 { "never seen" } else if s.empty > 0 { "at times empty" } else { "not readable" };
        v.push(format!("{what}: {name} image {r}: fits {}, as {:?}, empty {}, not readable {}, after it was settled {}; {}", s.fits, s.others, s.empty, s.unread, s.late, if s.fits == 0 { s.example.join(" ... ") } else { String::new() }));
    }
    v
}

/// The images a program's registers lead to: which resource it is, whether the program writes it, its number in the table of images.
pub fn images(core: &Core, p: &'static Program, user: &[u32]) -> Vec<(u32, bool, u32)> {
    let tables = core.tables();
    let read = |a: u64| tables.word(a);
    named(core, p).iter().filter_map(|x| Some((x.image.resource, x.image.storage, x.number(user, &read)?))).collect()
}
/// Where a program's images say which they are; found once.
fn named(core: &Core, p: &'static Program) -> &'static [shaders::Named] {
    static KNOWN: Mutex<BTreeMap<usize, &'static [shaders::Named]>> = Mutex::new(BTreeMap::new());
    let Some(s) = core.programs.shader(p) else { return &[] };
    KNOWN.lock().entry(p as *const Program as usize).or_insert_with(|| Box::leak(shaders::Named::of(&p.source, &s.images).into_boxed_slice()))
}

/// The textures a draw's or dispatch's program looks at, by name, and those it writes, for the step list (`trail`). Slow.
pub fn names(core: &Core, p: &'static Program, user: &[u32]) -> String {
    static CALLED: Mutex<BTreeMap<u32, String>> = Mutex::new(BTreeMap::new());
    let l = named(core, p);
    let tables = core.tables();
    let read = |a: u64| tables.word(a);
    let mut out = [Vec::new(), Vec::new()];
    for x in l {
        let n = match x.number(user, &read) {
            Some(n) => CALLED.lock().entry(n).or_insert_with(|| core.textures.called(n)).clone(),
            None => "?".into(),
        };
        out[x.image.storage as usize].push(format!("{}:{n}", x.image.resource));
    }
    let list = |what: &str, l: &[String]| if l.is_empty() { String::new() } else { format!(" {what} [{}]", l.join(", ")) };
    list("reads", &out[0]) + &list("writes", &out[1])
}
