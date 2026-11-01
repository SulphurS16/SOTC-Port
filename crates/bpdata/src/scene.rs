//! The title's UI scenes (`scripts/shadow/ui/_cmn/*.cgpr`, a "GPRP" resource's
//! contents): a tree of named objects, each with components, as the title's scene
//! loader reads them (decoded 2026-11-01, docs/PC-SETTINGS.md):
//!
//! ```text
//! File      := u32 count, Object[count]
//! Object    := u32 16, GUID, u8 len, name, u32 flags, u32 count, Component[count],
//!              u32 count, Object[count]
//! Component := u32 kind, u16 size, data[size]
//! data      := u32 class, u16 size, body[size], u16 size, references[size]
//! body      := u8 1, GUID, u16 count, Property[count]
//! Property  := u32 hash, u16 size, value[size]
//! ```
//!
//! A value is a leaf (numbers, hashes, a string `[u8 len][chars]`) or holds
//! properties itself: `[u16 count] Property[count]` or `[u32 type][u16 count]
//! Property[count]`; a value is taken as such when the properties fill it exactly and
//! match the count. References name other components by GUID. Class and property
//! hashes are CRC-32s of the engine's names (`OptionTextInt`, `Key`, `Value`, ...).
//!
//! Edits rebuild the sizes around what they change; cloning gives a subtree new GUIDs,
//! its references among themselves following.

use crate::md5::md5;

#[derive(Clone, Debug, PartialEq)]
pub struct Object {
    pub guid: [u8; 16],
    pub name: String,
    pub flags: u32,
    pub comps: Vec<Component>,
    pub children: Vec<Object>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Component {
    pub kind: u32,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    pub tops: Vec<Object>,
}

struct Rd<'a> {
    d: &'a [u8],
    o: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let s = self.d.get(self.o..self.o + n).ok_or_else(|| format!("scene cut short at {:#x}", self.o))?;
        self.o += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
}

fn parse_object(r: &mut Rd) -> Result<Object, String> {
    let at = r.o;
    if r.u32()? != 16 {
        return Err(format!("object at {at:#x}: no GUID"));
    }
    let guid: [u8; 16] = r.take(16)?.try_into().unwrap();
    let n = r.u8()? as usize;
    let name = String::from_utf8_lossy(r.take(n)?).into_owned();
    let flags = r.u32()?;
    let nc = r.u32()? as usize;
    let mut comps = Vec::with_capacity(nc);
    for _ in 0..nc {
        let kind = r.u32()?;
        let size = r.u16()? as usize;
        comps.push(Component { kind, data: r.take(size)?.to_vec() });
    }
    let nk = r.u32()? as usize;
    let mut children = Vec::with_capacity(nk);
    for _ in 0..nk {
        children.push(parse_object(r)?);
    }
    Ok(Object { guid, name, flags, comps, children })
}

fn write_object(o: &Object, out: &mut Vec<u8>) {
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&o.guid);
    out.push(o.name.len() as u8);
    out.extend_from_slice(o.name.as_bytes());
    out.extend_from_slice(&o.flags.to_le_bytes());
    out.extend_from_slice(&(o.comps.len() as u32).to_le_bytes());
    for c in &o.comps {
        assert!(c.data.len() <= 0xFFFF, "component of {} bytes", c.data.len());
        out.extend_from_slice(&c.kind.to_le_bytes());
        out.extend_from_slice(&(c.data.len() as u16).to_le_bytes());
        out.extend_from_slice(&c.data);
    }
    out.extend_from_slice(&(o.children.len() as u32).to_le_bytes());
    for k in &o.children {
        write_object(k, out);
    }
}

impl Scene {
    pub fn parse(d: &[u8]) -> Result<Scene, String> {
        let mut r = Rd { d, o: 0 };
        let n = r.u32()? as usize;
        let mut tops = Vec::with_capacity(n);
        for _ in 0..n {
            tops.push(parse_object(&mut r)?);
        }
        if r.o != d.len() {
            return Err(format!("{} bytes after the scene", d.len() - r.o));
        }
        Ok(Scene { tops })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(self.tops.len() as u32).to_le_bytes());
        for o in &self.tops {
            write_object(o, &mut out);
        }
        out
    }

    /// The object at a path of names from a top-level object ("A/B/C").
    pub fn find(&self, path: &str) -> Option<&Object> {
        let mut it = path.split('/');
        let first = it.next()?;
        let mut o = self.tops.iter().find(|o| o.name == first)?;
        for n in it {
            o = o.child(n)?;
        }
        Some(o)
    }

    pub fn find_mut(&mut self, path: &str) -> Option<&mut Object> {
        let mut it = path.split('/');
        let first = it.next()?;
        let mut o = self.tops.iter_mut().find(|o| o.name == first)?;
        for n in it {
            o = o.child_mut(n)?;
        }
        Some(o)
    }
}

impl Object {
    pub fn child(&self, name: &str) -> Option<&Object> {
        self.children.iter().find(|o| o.name == name)
    }

    pub fn child_mut(&mut self, name: &str) -> Option<&mut Object> {
        self.children.iter_mut().find(|o| o.name == name)
    }

    /// Every GUID the subtree defines: its objects' and their components'.
    pub fn guids(&self, out: &mut Vec<[u8; 16]>) {
        out.push(self.guid);
        for c in &self.comps {
            if let Some(g) = c.guid() {
                out.push(g);
            }
        }
        for k in &self.children {
            k.guids(out);
        }
    }

    /// Edits property values throughout the subtree (`Component::edit`); returns how
    /// many were changed.
    pub fn edit(&mut self, f: &mut dyn FnMut(u32, &[u32], &[u8]) -> Option<Vec<u8>>) -> usize {
        let mut n = 0;
        for c in &mut self.comps {
            let class = c.class().unwrap_or(0);
            n += c.edit(&mut |path, v| f(class, path, v));
        }
        for k in &mut self.children {
            n += k.edit(f);
        }
        n
    }

    /// Replaces string values equal to `old` (label keys, roles) in the subtree.
    pub fn replace_string(&mut self, old: &str, new: &str) -> usize {
        let (o, n) = (string_value(old), string_value(new));
        self.edit(&mut |_, _, v| (v == o.as_slice()).then(|| n.clone()))
    }

    /// Visits every property value in the subtree: (component class, property path, value).
    pub fn visit(&self, f: &mut dyn FnMut(u32, &[u32], &[u8])) {
        for c in &self.comps {
            let class = c.class().unwrap_or(0);
            c.visit(&mut |path, v| f(class, path, v));
        }
        for k in &self.children {
            k.visit(f);
        }
    }

    /// Components of a class in this object (not its children).
    pub fn comps_of(&mut self, class: u32) -> impl Iterator<Item = &mut Component> {
        self.comps.iter_mut().filter(move |c| c.class() == Some(class))
    }
}

/// GUIDs replaced consistently across the subtrees cloned with one map: a clone's
/// references to objects cloned with it follow them, others stay.
pub struct Cloner {
    salt: Vec<u8>,
    map: Vec<([u8; 16], [u8; 16])>,
}

impl Cloner {
    /// New GUIDs are derived from the old ones and `salt` (the same clone of the same
    /// scene gets the same GUIDs).
    pub fn new(salt: &str) -> Cloner {
        Cloner { salt: salt.as_bytes().to_vec(), map: Vec::new() }
    }

    /// Takes a subtree's GUIDs into the map (before `clone` of any of them).
    pub fn add(&mut self, o: &Object) {
        let mut gs = Vec::new();
        o.guids(&mut gs);
        for g in gs {
            if !self.map.iter().any(|m| m.0 == g) {
                let mut seed = g.to_vec();
                seed.extend_from_slice(&self.salt);
                self.map.push((g, md5(&seed)));
            }
        }
    }

    fn subst(&self, d: &mut [u8]) {
        if d.len() < 16 {
            return;
        }
        let mut i = 0;
        while i + 16 <= d.len() {
            if let Some(m) = self.map.iter().find(|m| d[i..i + 16] == m.0) {
                d[i..i + 16].copy_from_slice(&m.1);
                i += 16;
            } else {
                i += 1;
            }
        }
    }

    /// A copy of the subtree with the mapped GUIDs replaced everywhere in it.
    pub fn clone(&self, o: &Object) -> Object {
        let mut c = o.clone();
        self.apply(&mut c);
        c
    }

    fn apply(&self, o: &mut Object) {
        self.subst(&mut o.guid);
        for c in &mut o.comps {
            self.subst(&mut c.data);
        }
        for k in &mut o.children {
            self.apply(k);
        }
    }
}

/// A string value: `[u8 len][chars]`.
pub fn string_value(s: &str) -> Vec<u8> {
    assert!(s.len() < 256);
    let mut v = vec![s.len() as u8];
    v.extend_from_slice(s.as_bytes());
    v
}

/// The string a value holds, if it is one.
pub fn as_string(v: &[u8]) -> Option<&str> {
    (v.len() >= 2 && v[0] as usize == v.len() - 1).then(|| std::str::from_utf8(&v[1..]).ok()).flatten()
}

/// Properties exactly filling `d`: (hash, value range).
fn tile(d: &[u8]) -> Option<Vec<(u32, std::ops::Range<usize>)>> {
    let mut out = Vec::new();
    let mut o = 0;
    while o < d.len() {
        if o + 6 > d.len() {
            return None;
        }
        let h = u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
        let n = u16::from_le_bytes(d[o + 4..o + 6].try_into().unwrap()) as usize;
        if o + 6 + n > d.len() {
            return None;
        }
        out.push((h, o + 6..o + 6 + n));
        o += 6 + n;
    }
    Some(out)
}

/// How a value holds properties: the prefix length before them, or None (a leaf).
fn container(v: &[u8]) -> Option<(usize, Vec<(u32, std::ops::Range<usize>)>)> {
    for pre in [2usize, 6] {
        if v.len() < pre + 6 {
            continue;
        }
        let count = u16::from_le_bytes(v[pre - 2..pre].try_into().unwrap()) as usize;
        if let Some(t) = tile(&v[pre..]) {
            if t.len() == count && count > 0 {
                return Some((pre, t));
            }
        }
    }
    None
}

fn props_edit(d: &[u8], path: &mut Vec<u32>, f: &mut dyn FnMut(&[u32], &[u8]) -> Option<Vec<u8>>, n: &mut usize) -> Vec<u8> {
    let Some(t) = tile(d) else { return d.to_vec() };
    let mut out = Vec::with_capacity(d.len());
    for (h, r) in t {
        path.push(h);
        let v = &d[r];
        let new = match f(path, v) {
            Some(x) => {
                *n += 1;
                x
            }
            None => match container(v) {
                Some((pre, _)) => {
                    let mut x = v[..pre].to_vec();
                    x.extend(props_edit(&v[pre..], path, f, n));
                    x
                }
                None => v.to_vec(),
            },
        };
        path.pop();
        assert!(new.len() <= 0xFFFF);
        out.extend_from_slice(&h.to_le_bytes());
        out.extend_from_slice(&(new.len() as u16).to_le_bytes());
        out.extend(new);
    }
    out
}

fn props_visit(d: &[u8], path: &mut Vec<u32>, f: &mut dyn FnMut(&[u32], &[u8])) {
    let Some(t) = tile(d) else { return };
    for (h, r) in t {
        path.push(h);
        let v = &d[r];
        f(path, v);
        if let Some((pre, _)) = container(v) {
            props_visit(&v[pre..], path, f);
        }
        path.pop();
    }
}

impl Component {
    fn layout(&self) -> Option<(usize, usize)> {
        // (body start, body end)
        let d = &self.data;
        if d.len() < 6 + 19 {
            return None;
        }
        let size = u16::from_le_bytes(d[4..6].try_into().unwrap()) as usize;
        (6 + size + 2 <= d.len() && d[6] == 1).then_some((6, 6 + size))
    }

    pub fn class(&self) -> Option<u32> {
        self.layout().map(|_| u32::from_le_bytes(self.data[0..4].try_into().unwrap()))
    }

    pub fn guid(&self) -> Option<[u8; 16]> {
        self.layout().map(|(b, _)| self.data[b + 1..b + 17].try_into().unwrap())
    }

    /// Rewrites property values: `f(path of property hashes, value)` gives a new value
    /// or None (then values inside it are offered). Returns how many were changed.
    pub fn edit(&mut self, f: &mut dyn FnMut(&[u32], &[u8]) -> Option<Vec<u8>>) -> usize {
        let Some((b, e)) = self.layout() else { return 0 };
        let mut n = 0;
        let props = props_edit(&self.data[b + 19..e], &mut Vec::new(), f, &mut n);
        if n == 0 {
            return 0;
        }
        let mut body = self.data[b..b + 19].to_vec();
        body.extend(props);
        let mut d = self.data[..4].to_vec();
        d.extend_from_slice(&(body.len() as u16).to_le_bytes());
        d.extend(body);
        d.extend_from_slice(&self.data[e..]);
        self.data = d;
        n
    }

    pub fn visit(&self, f: &mut dyn FnMut(&[u32], &[u8])) {
        if let Some((b, e)) = self.layout() {
            props_visit(&self.data[b + 19..e], &mut Vec::new(), f);
        }
    }
}

/// CRC-32 (IEEE): the engine's class and property name hashes.
pub fn crc32(s: &str) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for b in s.bytes() {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
        }
    }
    !c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prop(h: u32, v: &[u8]) -> Vec<u8> {
        let mut x = h.to_le_bytes().to_vec();
        x.extend_from_slice(&(v.len() as u16).to_le_bytes());
        x.extend_from_slice(v);
        x
    }

    /// A component as the title's: class, body (GUID, properties), references.
    fn comp(class: u32, guid: [u8; 16], props: &[Vec<u8>], refs: &[u8]) -> Component {
        let mut body = vec![1u8];
        body.extend_from_slice(&guid);
        body.extend_from_slice(&(props.len() as u16).to_le_bytes());
        for p in props {
            body.extend_from_slice(p);
        }
        let mut d = class.to_le_bytes().to_vec();
        d.extend_from_slice(&(body.len() as u16).to_le_bytes());
        d.extend(body);
        d.extend_from_slice(&(refs.len() as u16).to_le_bytes());
        d.extend_from_slice(refs);
        Component { kind: 0x427efdf9, data: d }
    }

    /// The label struct of a Settings entry: Key in a `21ec5340` struct.
    fn label(key: &str) -> Vec<u8> {
        let mut v = 0x4053ec21u32.to_le_bytes().to_vec();
        v.extend_from_slice(&1u16.to_le_bytes());
        v.extend(prop(0xb2dded49, &string_value(key)));
        prop(0xc8b10867, &v)
    }

    /// The title's own scene, where a decoded copy is at hand (game-derived: in
    /// `local\`, never in the repository): parsed and written back to the same bytes;
    /// every leaf value rewritten as itself rebuilds every size to the same bytes.
    #[test]
    fn title_scene() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../local/research/ui/decompressed/options.cgpr.dec");
        let Ok(d) = std::fs::read(p) else { return };
        let mut s = Scene::parse(&d).unwrap();
        assert_eq!(s.to_bytes(), d);
        let mut n = 0;
        for o in &mut s.tops {
            n += o.edit(&mut |_, _, v| container(v).is_none().then(|| v.to_vec()));
        }
        assert!(n > 10_000, "{n} leaves");
        assert_eq!(s.to_bytes(), d);
        let e = s.find("Options/OptionsScreen/MenuItems/DisplaySettings").unwrap();
        let mut keys = Vec::new();
        e.visit(&mut |_, _, v| keys.extend(as_string(v).filter(|s| s.starts_with("UI_")).map(str::to_string)));
        assert_eq!(keys, ["UI_OPTION_DISPLAY_SETTINGS"]);
    }

    #[test]
    fn names() {
        assert_eq!(crc32("OptionTextInt"), 0xe570fb14);
        assert_eq!(crc32("SettingsItemConfig"), 0x2b7564d6);
        assert_eq!(crc32("Key"), 0xb2dded49);
    }

    #[test]
    fn round_trip_edit_clone() {
        let g = |b: u8| [b; 16];
        let button = Object { guid: g(1), name: "Button".into(), flags: 0, comps: vec![comp(0xe06de777, g(2), &[prop(0xf543030e, &[0; 8])], &[0; 8])], children: vec![] };
        // The entry's config points at the button's component by GUID.
        let mut refs = vec![0, 0, 0, 0, 1, 0, 0, 0, 0x1f, 0xf6, 0xfb, 0x55];
        refs.extend_from_slice(&g(2));
        let config = Object { guid: g(3), name: "Config".into(), flags: 0, comps: vec![comp(0xa5975f84, g(4), &[prop(0x3f270ae0, &[0; 4])], &refs)], children: vec![] };
        let entry = Object {
            guid: g(5),
            name: "GameSettings".into(),
            flags: 0,
            comps: vec![comp(0xcab3a8cc, g(6), &[label("UI_OPTION_GAME_SETTINGS"), prop(0x06fbc101, &[0x43, 0x97, 0xab, 0x3f, 1, 0, 0x38, 0xa2, 0xfd, 0xdf, 4, 0, 0x1b, 0x20, 0x61, 0xb6])], &[0; 8])],
            children: vec![config, button],
        };
        let scene = Scene { tops: vec![Object { guid: g(9), name: "Options".into(), flags: 0, comps: vec![], children: vec![entry] }] };
        let bytes = scene.to_bytes();
        let back = Scene::parse(&bytes).unwrap();
        assert_eq!(back, scene);

        let mut cl = Cloner::new("pc");
        let orig = scene.find("Options/GameSettings").unwrap();
        cl.add(orig);
        let mut pc = cl.clone(orig);
        pc.name = "PCSettings".into();
        // GUIDs all new; the config's reference follows the cloned button.
        let mut gs = Vec::new();
        pc.guids(&mut gs);
        assert_eq!(gs.len(), 6);
        assert!(gs.iter().all(|x| x[0] != x[1]));
        let new_button = pc.child("Button").unwrap().comps[0].guid().unwrap();
        assert!(pc.child("Config").unwrap().comps[0].data.windows(16).any(|w| w == new_button));
        // A longer key: the sizes around it follow.
        assert_eq!(pc.replace_string("UI_OPTION_GAME_SETTINGS", "PC_OPTION_GRAPHICS_SETTINGS_LONGER"), 1);
        // The link hash (property 06fbc101 > dffda238).
        let n = pc.edit(&mut |_, path, v| (path == [0x06fbc101, 0xdffda238]).then(|| {
            assert_eq!(v, [0x1b, 0x20, 0x61, 0xb6]);
            vec![1, 2, 3, 4]
        }));
        assert_eq!(n, 1);
        let mut seen = Vec::new();
        pc.visit(&mut |class, path, v| {
            if let Some(s) = as_string(v) {
                seen.push((class, path.to_vec(), s.to_string()));
            }
            if path == [0x06fbc101, 0xdffda238] {
                assert_eq!(v, [1, 2, 3, 4]);
            }
        });
        assert_eq!(seen, vec![(0xcab3a8cc, vec![0xc8b10867, 0xb2dded49], "PC_OPTION_GRAPHICS_SETTINGS_LONGER".to_string())]);
        let mut s2 = scene.clone();
        s2.find_mut("Options").unwrap().children.push(pc);
        let again = Scene::parse(&s2.to_bytes()).unwrap();
        assert_eq!(again, s2);
        assert_eq!(again.find("Options/PCSettings/Button").unwrap().comps[0].guid(), Some(new_button));
    }
}
