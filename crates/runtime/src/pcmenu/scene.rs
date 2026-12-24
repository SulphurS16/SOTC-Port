//! The PC pages in the title's Settings scene (`options.cgpr`), made from its own
//! objects: the Settings list gets an entry cloned from Display's, each PC page is a
//! clone of the Game page (its frame, title, cursor, scroll bar, tooltip area and
//! legend) holding rows cloned from the title's rows -- Show Tutorials for a value
//! cycled with left/right, Motion Blur for a slider, Display Filter for a row that
//! opens a page. A clone gets new GUIDs (its references among its own objects
//! follow; rows reference nothing outside themselves), its names, label keys and the
//! hashes the hooks number (`hooks.rs`). The page registers under its object's
//! name through its Scene data source (property 96453534), which the Settings
//! handler opens it by.

use bpdata::scene::{Cloner, Object, Scene, as_string, string_value};

/// SettingsItemConfig's option (094e43bb > eed3bb6e) and ButtonConfig's event
/// (06fbc101 > dffda238); the Scene data source's name; the components dropped
/// from cloned pages and rows.
const OPTION_ID: [u32; 2] = [0x094e43bb, 0xeed3bb6e];
const EVENT_ID: [u32; 2] = [0x06fbc101, 0xdffda238];
const SCENE_NAME: [u32; 1] = [0x96453534];
const CLASS_SCENE: u32 = 0x18b8c0de;
const CLASS_STATIC_INTEGERS: u32 = 0x86007a07;
const CLASS_TOOLTIP: u32 = 0xf36126b6;
const CLASS_ENABLED_CONDITION: u32 = 0x65559dd2;
/// An element's layout (class `Element`) and its X; the X its
/// FitRelativeToParent behaviour sets at layout (property 623216eb's Value).
const CLASS_ELEMENT: u32 = 0x8efd67a5;
const ELEMENT_X: [u32; 1] = [0xb7b2364b];
/// Its Width and Height (CRC-32 of the names, as X's).
const ELEMENT_W: [u32; 1] = [0x4ddb6a2b];
const ELEMENT_H: [u32; 1] = [0xf2e1e039];
const CLASS_FIT_RELATIVE: u32 = 0x8fa13a0d;
const FIT_X: [u32; 2] = [0x623216eb, 0xdcb67730];
/// The scroll bar's X in the PC pages: the title's pages put its frame at 1500
/// of their 1920-wide canvas, where a row's right arrow is -- they never show it
/// beside such rows (too few to scroll); the PC pages scroll, so it goes right
/// of the value column (the arrows end at ~1510, the bar is 16 wide).
const SCROLLBAR_X: f32 = 1545.0;

pub enum RowKind {
    /// Left/right through values (the title's own row with ◀ value ▶).
    Choice,
    /// A value shown without its arrows (a state the menu cannot change):
    /// a Choice row whose arrow elements are made 0 x 0.
    Status,
    /// A bar from min to max.
    Slider,
    /// Opens a page (the row's event).
    Button,
}

pub struct RowSpec {
    pub name: String,
    pub kind: RowKind,
    pub label: String,
    pub tooltip: Option<String>,
    /// The option's (Choice, Slider) or the event's (Button) hash.
    pub hash: u32,
}

pub struct PageSpec {
    pub name: String,
    pub title: String,
    pub rows: Vec<RowSpec>,
}

pub struct EntrySpec {
    pub name: String,
    pub label: String,
    pub event_hash: u32,
}

fn set_u32(o: &mut Object, path: &[u32], v: u32) -> usize {
    o.edit(&mut |_, p, old| (p == path && old.len() == 4).then(|| v.to_le_bytes().to_vec()))
}

/// The first label key (a `UI_` string) in an object's own components.
fn label_key(o: &Object) -> Option<String> {
    let mut k = None;
    for c in &o.comps {
        c.visit(&mut |path, v| {
            if k.is_none() && path == [0xc8b10867, 0xb2dded49] {
                k = as_string(v).map(str::to_string);
            }
        });
    }
    k
}

/// An object's tree: each object's name and its components' classes
/// (SOTC_PCMENU_TREE=1, to find the elements a row is made of).
fn tree(o: &Object, depth: usize) -> String {
    let classes: Vec<String> = o.comps.iter().map(|c| c.class().map_or("-".into(), |k| format!("{k:08x}"))).collect();
    let mut s = format!("{}{} flags {:#x} [{}]\n", "  ".repeat(depth), o.name, o.flags, classes.join(" "));
    if o.name.ends_with("Arrow") {
        for c in &o.comps {
            let mut props = Vec::new();
            c.visit(&mut |path, v| {
                let p: Vec<String> = path.iter().map(|k| format!("{k:08x}")).collect();
                let hex: String = v.iter().take(16).map(|b| format!("{b:02x}")).collect();
                props.push(format!("{}={hex}", p.join(">")));
            });
            s.push_str(&format!("{}  {:08x}: {}\n", "  ".repeat(depth), c.class().unwrap_or(0), props.join(" ")));
        }
    }
    for c in &o.children {
        s.push_str(&tree(c, depth + 1));
    }
    s
}

/// A Choice row's LeftArrow and RightArrow made 0 x 0 (their Element's Width
/// and Height, 40 each in the title's row): the value stands alone; the
/// elements stay, so nothing referring to them breaks.
fn hide_arrows(o: &mut Object) -> Result<(), String> {
    let zero = 0f32.to_le_bytes().to_vec();
    let mut sized = 0;
    for arrow in o.children.iter_mut().filter(|c| c.name == "LeftArrow" || c.name == "RightArrow") {
        for c in arrow.comps.iter_mut().filter(|c| c.class() == Some(CLASS_ELEMENT)) {
            sized += c.edit(&mut |path, v| ((path == ELEMENT_W || path == ELEMENT_H) && v.len() == 4).then(|| zero.clone()));
        }
    }
    if sized != 4 {
        return Err(format!("arrows' sizes set {sized} times"));
    }
    Ok(())
}

/// A copy of the button template's tooltip component `c` naming text key
/// `tip`, with a GUID of its own (derived from `salt`). None: not the
/// expected shape (its body starts `01` and a GUID at bytes 6..23, and one
/// string starting `UI_` names the text).
fn tooltip_for(c: &bpdata::scene::Component, tip: &str, salt: &str) -> Option<bpdata::scene::Component> {
    let mut t = c.clone();
    let old = t.guid()?;
    let new = bpdata::md5::md5(&[&old[..], salt.as_bytes(), b"/tooltip"].concat());
    if t.data.get(6) != Some(&1) || t.data.get(7..23)? != old {
        return None;
    }
    t.data[7..23].copy_from_slice(&new);
    let key = string_value(tip);
    let n = t.edit(&mut |_, v| as_string(v).filter(|s| s.starts_with("UI_")).map(|_| key.clone()));
    (n == 1).then_some(t)
}

fn template<'a>(s: &'a Scene, path: &str) -> Result<&'a Object, String> {
    s.find(path).ok_or_else(|| format!("{path} not in the scene"))
}

fn row(t: &Object, spec: &RowSpec, salt: &str) -> Result<Object, String> {
    let mut cl = Cloner::new(salt);
    cl.add(t);
    let mut r = cl.clone(t);
    r.name = spec.name.clone();
    let old = label_key(t).ok_or("row template without a label")?;
    if r.replace_string(&old, &spec.label) != 1 {
        return Err(format!("{}: label {old} not replaced once", spec.name));
    }
    let id = match spec.kind {
        RowKind::Button => EVENT_ID,
        _ => OPTION_ID,
    };
    if set_u32(&mut r, &id, spec.hash) != 1 {
        return Err(format!("{}: id not set once", spec.name));
    }
    r.comps.retain(|c| c.class() != Some(CLASS_ENABLED_CONDITION));
    match &spec.tooltip {
        Some(tip) => {
            // (The tooltip keys are the strings of the TooltipText component.)
            let tip = string_value(tip);
            for c in r.comps.iter_mut().filter(|c| c.class() == Some(CLASS_TOOLTIP)) {
                c.edit(&mut |_, v| as_string(v).filter(|s| s.starts_with("UI_")).map(|_| tip.clone()));
            }
        }
        None => r.comps.retain(|c| c.class() != Some(CLASS_TOOLTIP)),
    }
    Ok(r)
}

/// An entry more at the end of the main menu's list, made from its Settings' one.
pub fn main_menu(s: &mut Scene, entry: &EntrySpec) -> Result<(), String> {
    const LIST: &str = "MainMenuInner/MainMenuScreen/MenuItems";
    let t = template(s, &format!("{LIST}/Options"))?.clone();
    let e = row(&t, &RowSpec { name: entry.name.clone(), kind: RowKind::Button, label: entry.label.clone(), tooltip: None, hash: entry.event_hash }, "pcmenu/main")?;
    s.find_mut(LIST).ok_or("no main menu list")?.children.push(e);
    Ok(())
}

/// Takes away every object of that name, with all in it; how many there were. (Rows of the game's that mean nothing here.)
pub fn without(l: &mut Vec<Object>, name: &str) -> usize {
    let n = l.len();
    l.retain(|o| o.name != name);
    n - l.len() + l.iter_mut().map(|o| without(&mut o.children, name)).sum::<usize>()
}

/// Adds the PC entry and pages to the title's Settings scene.
pub fn build(s: &mut Scene, entry: &EntrySpec, pages: &[PageSpec]) -> Result<(), String> {
    let choice_t = template(s, "GameSettings/GameMenuScreen/MenuItems/ShowTutorials")?.clone();
    let slider_t = template(s, "DisplaySettings/GameMenuScreen/MenuItems/MotionBlur")?.clone();
    let button_t = template(s, "DisplaySettings/GameMenuScreen/MenuItems/DisplayFilter")?.clone();
    let page_t = template(s, "GameSettings")?.clone();
    let entry_t = template(s, "Options/OptionsScreen/MenuItems/DisplaySettings")?.clone();
    if std::env::var("SOTC_PCMENU_TREE").is_ok_and(|v| v == "1") {
        for t in [&choice_t, &button_t] {
            crate::info!("PC menu: template tree\n{}", tree(t, 0));
        }
        for c in button_t.comps.iter().filter(|c| c.class() == Some(CLASS_TOOLTIP)) {
            let hex: String = c.data.iter().map(|b| format!("{b:02x}")).collect();
            crate::info!("PC menu: the button template's tooltip component ({} bytes): {hex}", c.data.len());
        }
    }
    // (The button template's tooltip component: self-contained -- its key in
    // one nested property, no references -- 145 bytes in this build.)
    let tooltip_t = button_t.comps.iter().find(|c| c.class() == Some(CLASS_TOOLTIP)).cloned();
    // (The page's title text: a key in its screen's own components.)
    let page_title = "UI_TITLE_GAME_SETTINGS";

    // The Settings list's entry, before Copyright.
    let mut e = row(&entry_t, &RowSpec { name: entry.name.clone(), kind: RowKind::Button, label: entry.label.clone(), tooltip: None, hash: entry.event_hash }, "pcmenu/entry")?;
    e.name = entry.name.clone();
    let list = s.find_mut("Options/OptionsScreen/MenuItems").ok_or("no Settings list")?;
    let at = list.children.iter().position(|o| o.name == "CopyrightDisplay").unwrap_or(list.children.len());
    list.children.insert(at, e);

    for p in pages {
        let mut cl = Cloner::new(&format!("pcmenu/page/{}", p.name));
        cl.add(&page_t);
        let mut pg = cl.clone(&page_t);
        pg.name = p.name.clone();
        let name = string_value(&p.name);
        let mut named = 0;
        for c in pg.comps.iter_mut().filter(|c| c.class() == Some(CLASS_SCENE)) {
            named += c.edit(&mut |path, _| (path == SCENE_NAME).then(|| name.clone()));
        }
        if named != 1 {
            return Err(format!("page {}: scene name set {named} times", p.name));
        }
        pg.comps.retain(|c| c.class() != Some(CLASS_STATIC_INTEGERS));
        let screen = pg.find_path("GameMenuScreen").ok_or("page without a screen")?;
        let (old, new) = (string_value(page_title), string_value(&p.title));
        let titled: usize = screen.comps.iter_mut().map(|c| c.edit(&mut |_, v| (v == old.as_slice()).then(|| new.clone()))).sum();
        if titled != 1 {
            return Err(format!("page {}: title set {titled} times", p.name));
        }
        let mut rows = Vec::new();
        for (i, r) in p.rows.iter().enumerate() {
            let t = match r.kind {
                RowKind::Choice | RowKind::Status => &choice_t,
                RowKind::Slider => &slider_t,
                RowKind::Button => &button_t,
            };
            let salt = format!("pcmenu/{}/{i}", p.name);
            let mut o = row(t, r, &salt)?;
            if let RowKind::Status = r.kind {
                hide_arrows(&mut o).map_err(|e| format!("{}: {e}", r.name))?;
            }
            // (The title's choice rows have no tooltip -- its own Game page
            // shows none -- its button rows do: a copy of the button
            // template's for choice and status rows with a tooltip, so the
            // PC rows' and the trophies' texts show.)
            if let (Some(tip), Some(c)) = (&r.tooltip, tooltip_t.as_ref()) {
                if !o.comps.iter().any(|c| c.class() == Some(CLASS_TOOLTIP)) {
                    o.comps.push(tooltip_for(c, tip, &salt).ok_or_else(|| format!("{}: tooltip not made", r.name))?);
                }
            }
            rows.push(o);
        }
        pg.find_path("GameMenuScreen/MenuItems").ok_or("page without rows")?.children = rows;
        let bar = pg.find_path("GameMenuScreen/OptionsScrollbarFrame").ok_or("page without a scroll bar")?;
        let x = SCROLLBAR_X.to_le_bytes().to_vec();
        let mut moved = 0;
        for c in &mut bar.comps {
            let path_x: &[u32] = match c.class() {
                Some(CLASS_ELEMENT) => &ELEMENT_X,
                Some(CLASS_FIT_RELATIVE) => &FIT_X,
                _ => continue,
            };
            moved += c.edit(&mut |path, v| (path == path_x && v.len() == 4).then(|| x.clone()));
        }
        if moved != 2 {
            return Err(format!("page {}: scroll bar's X set {moved} times", p.name));
        }
        s.tops.push(pg);
    }
    Ok(())
}

trait FindPath {
    fn find_path(&mut self, path: &str) -> Option<&mut Object>;
}

impl FindPath for Object {
    fn find_path(&mut self, path: &str) -> Option<&mut Object> {
        let mut o = self;
        for n in path.split('/') {
            o = o.child_mut(n)?;
        }
        Some(o)
    }
}
