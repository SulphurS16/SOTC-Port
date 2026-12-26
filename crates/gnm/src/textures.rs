//! Textures and targets: made from the console's descriptions, filled from its layout of pixels, numbered for the programs.
//!
//! Every texture has an entry in the card's table of images for each of its levels; its number goes into the T# and travels
//! with every copy of it (see `shaders`). Views share the image of the texture they look at.

use crate::sharp::{self, Kind};
use crate::tiling;
use gpu::{Buffer, Commands, Format, FormatClass, Gpu, IDENTITY, Image, ImageDesc, ImageKind, Region, Slots, View, ViewDesc, ViewKind, usage};
use parking_lot::{Condvar, Mutex, RwLock};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What a texture is made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Use {
    /// Read; its pixels come from the game's memory.
    File,
    /// Read, and written by compute programs.
    Written,
    Color,
    Depth,
}

type TargetKey = (u32, u32, u32, Format);

/// A streamed part of a file's texture that is on the card: an image with its levels and copies of all smaller ones. The texture's descriptions name its first level while it is
/// there, and that level's entry shows this image; without it they name a smaller one's, whose image has been there all along. So what isn't loaded takes no video memory, and no
/// entry changes while a frame may still use it.
struct Part {
    /// The engine's number of it, and its largest level.
    number: i32,
    first: u32,
    image: Arc<Image>,
    _views: Vec<View>,
    /// The levels whose entries show it.
    shows: std::ops::Range<u32>,
    /// The frame in which the engine took it away.
    left: Option<u64>,
}
/// Frames a part that was taken away stays: longer than any frame is in flight.
const PART_KEPT: u64 = 10;
/// Files' textures are made whole from the start, whatever is loaded of them, as until 2026-12-24 (`SOTC_WHOLE_TEXTURES=1`, to compare).
pub static WHOLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub struct Texture {
    pub name: String,
    pub image: Arc<Image>,
    /// What compute programs write in place of a depth image, which they can't write (`Textures::settle_depth`).
    pub beside: Option<Arc<Image>>,
    pub slots: Slots,
    _views: Vec<View>,
    targets: Mutex<Vec<(TargetKey, Box<View>)>>,
    pub use_: Use,
    /// The T# as it was when the texture was made.
    pub t: sharp::Texture,
    pub format: Format,
    /// So many of its largest levels aren't in its image, which begins with the next: they come in parts (`Part`), or not at all (`DROP`).
    pub dropped: u32,
    parts: Mutex<Vec<Part>>,
    /// Where in it the game draws what it draws at the target's beginning: x, y, and that part's size (a canvas of another shape than
    /// the picture, in its middle).
    pub part: std::sync::OnceLock<[u32; 4]>,
    /// The size the game takes this target for, where it is larger: the finished picture, at the screen's size while everything before
    /// it is drawn smaller (upscaling). What is drawn into it is spread over all of it (`Context::rectangle`, `programs::LAST`).
    pub drawn_as: std::sync::OnceLock<[u32; 2]>,
    /// Given back: only what was recorded before still means it.
    pub gone: std::sync::atomic::AtomicBool,
}

/// Textures of files are made without this many of their largest levels, those of 1024 texels and more a side, down to 512: for
/// cards and PCs with less memory, and for test runs beside other programs (`SOTC_TEXTURE_DROP`; the idea from the owner's
/// another port). For textures made from then on. (Not those with every point written out, as the menus' letters: 2026-12-24, Japanese ones were smears.)
pub static DROP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
fn dropped(t: &sharp::Texture) -> u32 {
    let (most, side) = (if t.format().is_some_and(|f| f.is_block()) { DROP.load(Relaxed) } else { 0 }, t.width.max(t.height));
    (0..most.min(t.last_mip)).take_while(|n| side >> n >= 1024).count() as u32
}

/// Depth targets whose stencil nobody uses, though the engine has one beside every depth target: the shadows', the occluders', what keeps rain off. Its passes switch the stencil on there and
/// let everything pass and stay as it is. A stencil doubles a depth image on the card: the sun's five maps take 80 MiB at 2048 points a side instead of 160, at 4096 320 instead of 640.
fn no_stencil(name: &str) -> bool {
    ["CascadedShadow", "SpotShadowArray", "RainBlocker", "OccluderDepth"].iter().any(|n| name.contains(n))
}

/// Pixels on their way (`Textures::upload_later`): the last one's number, those not done with their textures, those not begun.
#[derive(Default)]
struct Later {
    next: u64,
    under_way: std::collections::BTreeMap<u64, u32>,
    queue: std::collections::VecDeque<(u64, u32, usize, std::ops::RangeInclusive<u32>)>,
}

impl Texture {
    /// Layers its views show.
    fn layers(&self) -> u32 {
        let d = self.image.desc;
        let (a, b) = (self.t.first_layer.min(d.layers - 1), self.t.last_layer.min(d.layers - 1));
        if self.t.kind == Kind::Cube { (b + 1 - a).max(6).min(d.layers) / 6 * 6 } else { b.max(a) + 1 - a }
    }
    /// The largest level on the card now.
    pub fn top(&self) -> u32 {
        self.parts.lock().iter().filter(|p| p.left.is_none()).map(|p| p.first).min().unwrap_or(self.dropped)
    }
    /// The smallest image that has a level, and the first level it has.
    pub fn holds(&self, mip: u32) -> Option<(Arc<Image>, u32)> {
        if mip >= self.dropped {
            return Some((self.image.clone(), self.dropped));
        }
        self.parts.lock().iter().filter(|p| p.first <= mip).max_by_key(|p| p.first).map(|p| (p.image.clone(), p.first))
    }
    /// Bytes of its images: its own, those of its parts, and what one with every level would take.
    pub fn bytes(&self) -> [u64; 3] {
        let (own, parts) = (self.image.bytes(), self.parts.lock().iter().map(|p| p.image.bytes()).sum());
        [own, parts, if self.use_ == Use::File { own << (2 * self.dropped) } else { own }]
    }
    pub fn is_depth(&self) -> bool {
        self.image.desc.usage & usage::DEPTH != 0
    }
    /// A view to draw into: a level, layers, a format of the image's family.
    pub fn target(&self, mip: u32, layer: u32, layers: u32, format: Format) -> Result<&View, String> {
        let key = (mip, layer, layers, format);
        let mut l = self.targets.lock();
        if !l.iter().any(|x| x.0 == key) {
            let d = ViewDesc { kind: if layers > 1 { ViewKind::D2Array } else { ViewKind::D2 }, format, mip, mips: 1, layer, layers, stencil: false, swizzle: IDENTITY, usage: if self.is_depth() { usage::DEPTH } else { usage::COLOR } };
            l.push((key, Box::new(self.image.gpu().view(&self.image, &d)?)));
        }
        let v: *const View = &*l.iter().find(|x| x.0 == key).unwrap().1;
        // SAFETY: boxed, and never taken out while the texture lives.
        Ok(unsafe { &*v })
    }
}

struct Copy {
    image: Arc<Image>,
    region: Region,
    from: Arc<Buffer>,
    at: u64,
}

/// A level one image has that another needs as well.
struct Lower {
    from: Arc<Image>,
    to: Arc<Image>,
    mips: [u32; 2],
    layers: u32,
    size: [u32; 3],
}

/// Work that goes in front of the next lists, in this order.
#[derive(Default)]
pub(crate) struct Waiting {
    /// Images nobody has touched yet.
    new: Vec<Arc<Image>>,
    /// Pixels on their way.
    copies: Vec<Copy>,
    /// Smaller levels for parts that came, from the images that have them.
    lower: Vec<Lower>,
    /// Whole textures copied into layers of others.
    layers: Vec<(Arc<Texture>, u32, Arc<Texture>)>,
}
impl Waiting {
    pub(crate) fn is_empty(&self) -> bool {
        self.new.is_empty() && self.copies.is_empty() && self.lower.is_empty() && self.layers.is_empty()
    }
}

pub struct Textures {
    g: &'static Gpu,
    all: RwLock<Vec<Option<Arc<Texture>>>>,
    /// Numbers of textures given back.
    numbers: Mutex<Numbers>,
    frame: AtomicU64,
    waiting: Mutex<Waiting>,
    /// Pixels threads of their own bring: what is to be done, somebody waits for it, something is done.
    later: (Mutex<Later>, Condvar, Condvar),
    /// Textures with parts that were taken away, since when.
    leaving: Mutex<VecDeque<(u64, u32)>>,
    /// For each entry of the card's table the image it shows.
    shown: Box<[AtomicU64]>,
    /// What makes a depth image of what programs wrote beside it, for images of that format (`settle_depth`).
    settler: std::sync::OnceLock<Option<(Format, gpu::Pipeline)>>,
}

/// What compute programs wrote beside a depth image is drawn into it, or copied through a buffer (`native settle draw|copy`).
pub static SETTLE_DRAWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Frames a texture given back is kept for: lists recorded before may still name it.
const KEPT: u64 = 4;
/// Frames its number rests after that: pixels of a texture let go may still come, five frames later was seen, and must not find
/// another one under its number.
const RESTS: u64 = 600;

/// The numbers of textures given back, each with a frame.
#[derive(Default)]
struct Numbers {
    /// Those whose texture is still kept, since when.
    kept: VecDeque<(u64, u32)>,
    /// Those whose texture is gone, since when: for new textures.
    rested: VecDeque<(u64, u32)>,
}
impl Numbers {
    fn give(&mut self, id: u32, now: u64) {
        self.kept.push_back((now, id));
    }
    /// Those whose texture may go now. They are nobody's until `gone` says that it has gone. (They stayed on offer meanwhile until
    /// 2026-12-23: a texture another thread made in that moment got such a number and went with the old one. The views of the
    /// water's simulation, two dozen a frame, all made at a frame's end: a wave map of zeros, and a lake without its surface for a
    /// frame, one in some hundreds; and now and then a texture just loaded.)
    fn due(&mut self, now: u64) -> Vec<u32> {
        let n = self.kept.iter().take_while(|x| x.0 + KEPT <= now).count();
        self.kept.drain(..n).map(|x| x.1).collect()
    }
    fn gone(&mut self, ids: &[u32], now: u64) {
        self.rested.extend(ids.iter().map(|&i| (now, i)));
    }
    /// One for a new texture. None: a number nobody had yet.
    fn take(&mut self, now: u64) -> Option<u32> {
        let ready = self.rested.front().is_some_and(|x| x.0 + RESTS <= now);
        if ready { self.rested.pop_front().map(|x| x.1) } else { None }
    }
}

/// A texture's levels as the console lays them out, and how many slices each has.
fn laid(x: &Texture) -> (Vec<tiling::MipLevel>, u32) {
    let (t, d) = (&x.t, x.image.desc);
    let (bytes, block) = sharp::texel(t.data);
    let deep = d.kind == ImageKind::D3;
    let slices = if deep { t.depth } else { d.layers };
    (tiling::mip_levels(t.width, t.height, t.pitch, block, bytes * 8, t.tiling, t.padded, d.mips + x.dropped, slices, if deep { tiling::Slices::Deep } else if d.cube { tiling::Slices::Cube } else { tiling::Slices::Layers }), slices)
}

/// The kinds of view programs may read a texture by, each with its layers.
fn read_as(kind: Kind, use_: Use, cube: bool, layers: u32) -> Vec<(ViewKind, u32)> {
    match kind {
        Kind::D3 => vec![(ViewKind::D3, 1)],
        Kind::Cube if cube && layers >= 6 => vec![(ViewKind::Cube, 6), (ViewKind::CubeArray, layers)],
        _ if use_ == Use::File && layers == 1 => vec![(ViewKind::D2, 1)],
        _ => vec![(ViewKind::D2, 1), (ViewKind::D2Array, layers)],
    }
}

impl Textures {
    pub fn new(g: &'static Gpu) -> Textures {
        g.empty_slots(0, g.table_size());
        // (The first sixteen stay empty: a T# nobody gave a texture leads there, with whatever level it names first.)
        std::mem::forget(g.slots(16));
        Textures { g, all: RwLock::new(vec![None]), numbers: Mutex::default(), frame: AtomicU64::new(0), waiting: Mutex::default(), later: Default::default(), leaving: Mutex::default(), shown: (0..g.table_size()).map(|_| AtomicU64::new(0)).collect(), settler: Default::default() }
    }

    /// The texture with a number (0: none).
    #[inline]
    pub fn get(&self, id: u32) -> Option<Arc<Texture>> {
        self.all.read().get(id as usize)?.clone()
    }
    pub fn len(&self) -> usize {
        self.all.read().iter().flatten().count()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn each(&self, mut f: impl FnMut(u32, &Arc<Texture>)) {
        for (i, t) in self.all.read().iter().enumerate() {
            if let Some(t) = t.as_ref().filter(|t| !t.gone.load(Relaxed)) {
                f(i as u32, t);
            }
        }
    }

    fn keep(&self, t: Texture) -> u32 {
        let t = Some(Arc::new(t));
        let number = self.numbers.lock().take(self.frame.load(Relaxed));
        let mut all = self.all.write();
        match number {
            Some(i) => {
                all[i as usize] = t;
                i
            }
            None => {
                all.push(t);
                all.len() as u32 - 1
            }
        }
    }
    /// The game gave a texture back; lists of the last frames may still name it.
    pub fn drop(&self, id: u32) {
        self.settle(Some(id));
        if let Some(t) = self.get(id) {
            t.gone.store(true, Relaxed);
            self.numbers.lock().give(id, self.frame.load(Relaxed));
        }
    }
    /// A frame has ended: textures given back long enough ago go.
    pub fn frame(&self) {
        let now = self.frame.fetch_add(1, Relaxed) + 1;
        self.parts_go(now);
        let due = self.numbers.lock().due(now);
        if due.is_empty() {
            return;
        }
        let old: Vec<_> = {
            let mut all = self.all.write();
            due.iter().map(|&i| all[i as usize].take()).collect()
        };
        // (Their entries in the card's table are free again once the card is done with them.)
        drop(old);
        self.numbers.lock().gone(&due, now);
    }

    /// A texture as its T# describes it, `layers` (faces counted) deep in memory. Returns its number; what belongs into the
    /// T#'s last word is `number_for`.
    pub fn make(&self, name: &str, t: sharp::Texture, layers: u32, use_: Use, beside: bool) -> Result<u32, String> {
        let format = if use_ == Use::Depth { if no_stencil(name) { Format::D32F } else { Format(20) } } else { t.format().ok_or_else(|| format!("{name}: no format for {}/{}", t.data, t.number))? };
        let block = format.is_block();
        // (Targets and what programs write are looked at in other formats of the same family too.)
        let made = if use_ == Use::File || format.srgb_pair().is_none() && format.family() == format { format } else { format.family() };
        let mut u = usage::SAMPLED;
        if use_ == Use::Color {
            u |= usage::COLOR;
        }
        if use_ == Use::Depth {
            u |= usage::DEPTH;
        } else if use_ != Use::File && !block {
            u |= usage::STORAGE;
        }
        let deep = t.kind == Kind::D3;
        // (A file's small levels are there from the start: those its description shows. The larger ones come in parts, `arrive`.)
        let gone = if use_ == Use::File && !deep { dropped(&t).max(if WHOLE.load(Relaxed) { 0 } else { t.first_mip.min(t.last_mip) }) } else { 0 };
        let d = ImageDesc {
            kind: if deep { ImageKind::D3 } else { ImageKind::D2 },
            format: made,
            width: (t.width >> gone).max(1),
            height: (t.height >> gone).max(1),
            depth: if deep { t.depth } else { 1 },
            layers: if deep { 1 } else { layers.max(1) },
            mips: t.last_mip + 1 - gone,
            samples: 1,
            usage: u,
            cube: t.kind == Kind::Cube,
        };
        let image = Arc::new(self.g.image(&d).map_err(|e| format!("{name}: {e}"))?);
        let beside = if beside && use_ == Use::Depth { Some(Arc::new(self.g.image(&ImageDesc { format: Format(41), usage: usage::SAMPLED | usage::STORAGE, ..d })?)) } else { None };
        {
            let mut w = self.waiting.lock();
            w.new.push(image.clone());
            w.new.extend(beside.clone());
        }
        self.add(name, t, image, beside, use_, format, false, gone)
    }

    /// Another look at a texture: its levels, layers, format, or a depth texture's stencil.
    pub fn view(&self, name: &str, of: u32, t: sharp::Texture) -> Result<u32, String> {
        let p = self.get(of).ok_or_else(|| format!("{name}: a view of a texture that isn't there"))?;
        // (A file's texture looked at another way: its larger levels, should they come, wouldn't be seen there. None was met, 2026-12-24.)
        if p.use_ == Use::File && p.dropped > 0 {
            gpu::say(1, &format!("{name}: a view of a file's texture whose {} largest levels may still come", p.dropped));
        }
        let stencil = p.is_depth() && t.data == 1;
        let format = if p.is_depth() { p.format } else { t.format().ok_or_else(|| format!("{name}: no format for {}/{}", t.data, t.number))? };
        self.add(name, t, p.image.clone(), p.beside.clone(), p.use_, format, stencil, p.dropped)
    }

    #[allow(clippy::too_many_arguments)]
    fn add(&self, name: &str, t: sharp::Texture, image: Arc<Image>, beside: Option<Arc<Image>>, use_: Use, format: Format, stencil: bool, dropped: u32) -> Result<u32, String> {
        let d = image.desc;
        let slots = self.g.slots(d.mips + dropped)?;
        self.g.empty_slots(slots.first, slots.count);
        let (first, last) = (t.first_layer.min(d.layers - 1), t.last_layer.min(d.layers - 1));
        let layers = if t.kind == Kind::Cube { (last + 1 - first).max(6).min(d.layers) / 6 * 6 } else { last.max(first) + 1 - first };
        let read = read_as(t.kind, use_, d.cube, layers);
        let (mut views, mut puts) = (Vec::new(), Vec::new());
        // (Levels above the first one shown may still come, as they are loaded: every level has its entry from the start.)
        let from = if use_ == Use::File { 0 } else { t.first_mip };
        let last_mip = t.last_mip.min(d.mips + dropped - 1);
        // (A level that isn't there: from the largest that is.)
        let at = |mip: u32| mip.saturating_sub(dropped);
        for mip in from..=last_mip {
            let own = at(mip);
            for &(kind, n) in &read {
                let v = ViewDesc { kind, format, mip: own, mips: at(last_mip) + 1 - own, layer: first, layers: n, stencil, swizzle: t.swizzle(), usage: usage::SAMPLED };
                puts.push((slots.first + mip, views.len(), false));
                views.push(self.g.view(&image, &v)?);
            }
            let store = if d.usage & usage::STORAGE != 0 && !stencil { Some(&image) } else { beside.as_ref() };
            if let Some(i) = store {
                // (No card stores to sRGB: the same bytes without it.)
                let f = if i.desc.usage & usage::DEPTH == 0 && Arc::ptr_eq(i, &image) { format.srgb_pair().map_or(format, |p| p.0) } else { i.desc.format };
                let kinds: &[ViewKind] = if t.kind == Kind::D3 { &[ViewKind::D3] } else { &[ViewKind::D2, ViewKind::D2Array] };
                for &kind in kinds {
                    let n = if kind == ViewKind::D2Array { layers } else { 1 };
                    let v = ViewDesc { kind, format: f, mip, mips: 1, layer: first, layers: n, stencil: false, swizzle: IDENTITY, usage: usage::STORAGE };
                    puts.push((slots.first + mip, views.len(), true));
                    views.push(self.g.view(i, &v)?);
                }
            }
        }
        let l: Vec<_> = puts.iter().map(|&(at, v, w)| (at, &views[v], w)).collect();
        self.g.put(&l);
        for i in slots.first..slots.first + slots.count {
            self.shown[i as usize].store(Arc::as_ptr(&image) as u64, Relaxed);
        }
        Ok(self.keep(Texture { name: name.to_string(), image, beside, slots, _views: views, targets: Mutex::default(), use_, t, format, dropped, parts: Mutex::default(), part: Default::default(), drawn_as: Default::default(), gone: Default::default() }))
    }

    /// A streamed part of a file's texture has arrived in memory: those levels, laid out as `upload` has them. Returns the stretch they lie in.
    ///
    /// # Safety
    /// As `upload`.
    pub unsafe fn arrive(&self, id: u32, number: i32, surface: *const u8, levels: std::ops::RangeInclusive<u32>) -> Result<(u64, u64), String> {
        let Some(x) = self.get(id) else { return Ok((0, 0)) };
        // SAFETY: the caller's word.
        let whole = || unsafe { self.upload(id, surface, levels.clone()) };
        if x.dropped <= *levels.start() || x.use_ != Use::File {
            return whole();
        }
        let mut parts = x.parts.lock();
        // (Taken away a moment ago and wanted again: it is still there.)
        if let Some(p) = parts.iter_mut().find(|p| p.number == number) {
            p.left = None;
            return Ok(self.stretch(&x, surface, &levels));
        }
        let before = parts.iter().map(|p| p.first).min().unwrap_or(x.dropped);
        // (Larger than the player wants them: the entries above show what there is.)
        let first = (*levels.start()).max(dropped(&x.t));
        if first >= before {
            return Ok(self.stretch(&x, surface, &levels));
        }
        let (t, d) = (&x.t, x.image.desc);
        let last = d.mips + x.dropped - 1;
        let image = Arc::new(self.g.image(&ImageDesc { width: (t.width >> first).max(1), height: (t.height >> first).max(1), mips: last + 1 - first, usage: d.usage | usage::PASSING, ..d }).map_err(|e| format!("{} (part {number}): {e}", x.name))?);
        // SAFETY: the caller's word.
        let (copies, lies) = unsafe { self.copies(&x, surface, first..=(*levels.end()).min(before - 1), &image, first) }?;
        let mut lower = Vec::new();
        for mip in (*levels.end() + 1).min(before)..=last {
            let own = if mip >= x.dropped { Some((x.image.clone(), x.dropped)) } else { parts.iter().filter(|p| p.first <= mip).max_by_key(|p| p.first).map(|p| (p.image.clone(), p.first)) };
            let Some((from, begins)) = own else { continue };
            lower.push(Lower { from, to: image.clone(), mips: [mip - begins, mip - first], layers: d.layers, size: [(t.width >> mip).max(1), (t.height >> mip).max(1), 1] });
        }
        let views = self.show(&x, &image, first, *levels.start()..before)?;
        parts.push(Part { number, first, image: image.clone(), _views: views, shows: *levels.start()..before, left: None });
        let mut w = self.waiting.lock();
        w.new.push(image);
        w.copies.extend(copies);
        w.lower.extend(lower);
        Ok(lies)
    }

    /// The engine takes the parts after this one away: their images go when no frame uses them any more.
    pub fn leave(&self, id: u32, number: i32) {
        let Some(x) = self.get(id) else { return };
        let now = self.frame.load(Relaxed);
        let mut some = false;
        for p in x.parts.lock().iter_mut().filter(|p| p.number > number && p.left.is_none()) {
            p.left = Some(now);
            some = true;
        }
        if some {
            self.leaving.lock().push_back((now, id));
        }
    }

    /// Parts taken away long enough ago go; the entries that showed them show the texture's own image again (nobody names those levels until they come back).
    fn parts_go(&self, now: u64) {
        let due: Vec<u32> = {
            let mut l = self.leaving.lock();
            let n = l.iter().take_while(|x| x.0 + PART_KEPT <= now).count();
            l.drain(..n).map(|x| x.1).collect()
        };
        for id in due {
            let Some(x) = self.get(id) else { continue };
            let mut parts = x.parts.lock();
            let (gone, stay) = std::mem::take(&mut *parts).into_iter().partition::<Vec<_>, _>(|p| p.left.is_some_and(|f| f + PART_KEPT <= now));
            *parts = stay;
            // (`add` made a view for every level's entry, in their order.)
            let n = read_as(x.t.kind, x.use_, x.image.desc.cube, x.layers()).len();
            for p in gone {
                let l: Vec<_> = p.shows.clone().flat_map(|mip| (0..n).map(move |k| (mip, k))).filter_map(|(mip, k)| Some((x.slots.first + mip, x._views.get(mip as usize * n + k)?, false))).collect();
                self.g.put(&l);
                for mip in p.shows.clone() {
                    self.shown[(x.slots.first + mip) as usize].store(Arc::as_ptr(&x.image) as u64, Relaxed);
                }
            }
        }
    }

    /// Entries of a file's texture for those levels show an image that begins with level `first`: from their own level on, or from its largest.
    fn show(&self, x: &Texture, image: &Arc<Image>, first: u32, levels: std::ops::Range<u32>) -> Result<Vec<View>, String> {
        let d = image.desc;
        let (mut views, mut puts) = (Vec::new(), Vec::new());
        for mip in levels {
            let own = mip.saturating_sub(first).min(d.mips - 1);
            for (kind, n) in read_as(x.t.kind, x.use_, d.cube, x.layers()) {
                let v = ViewDesc { kind, format: x.format, mip: own, mips: d.mips - own, layer: x.t.first_layer.min(d.layers - 1), layers: n, stencil: false, swizzle: x.t.swizzle(), usage: usage::SAMPLED };
                puts.push((x.slots.first + mip, views.len()));
                views.push(self.g.view(image, &v)?);
            }
        }
        let l: Vec<_> = puts.iter().map(|&(at, v)| (at, &views[v], false)).collect();
        self.g.put(&l);
        for &(at, _) in &puts {
            self.shown[at as usize].store(Arc::as_ptr(image) as u64, Relaxed);
        }
        Ok(views)
    }

    /// Files' textures: how many, and the bytes their images take, their parts' images, and one with every level each would.
    pub fn files(&self) -> (usize, [u64; 3]) {
        let (mut n, mut b) = (0, [0; 3]);
        self.each(|_, t| {
            if t.use_ == Use::File {
                n += 1;
                b.iter_mut().zip(t.bytes()).for_each(|(b, x)| *b += x);
            }
        });
        (n, b)
    }

    /// Which image a T# with this number shows: the same for all that look at one image (and for what programs write in place of
    /// a depth image).
    #[inline]
    pub fn whose(&self, number: u32) -> u64 {
        self.shown.get(number as usize).map_or(0, |x| x.load(Relaxed))
    }

    /// The texture a T# with this number shows. (Looks through all of them: to be remembered.)
    pub fn shown_by(&self, number: u32) -> Option<Arc<Texture>> {
        let mut found = None;
        self.each(|_, t| {
            if found.is_none() && (t.slots.first..t.slots.first + t.slots.count).contains(&number) {
                found = Some(t.clone());
            }
        });
        found
    }

    /// The name of the texture a T# with this number shows.
    pub fn called(&self, number: u32) -> String {
        let mut name = format!("image {number:#x}");
        self.each(|_, t| {
            if (t.slots.first..t.slots.first + t.slots.count).contains(&number) {
                name = t.name.clone();
            }
        });
        name
    }

    /// What goes into the last word of a texture's T#: programs add the first level the T# names.
    /// Where a texture's entries in that table begin, and how many levels have one.
    pub fn entries(&self, id: u32) -> Option<(u32, u32)> {
        let all = self.all.read();
        let t = all.get(id as usize)?.as_ref()?;
        Some((t.slots.first, t.t.last_mip + 1))
    }
    pub fn number_for(&self, id: u32) -> u32 {
        self.get(id).map_or(0, |t| t.slots.first)
    }

    /// Sends levels of a texture to the card. `surface`: where the texture's largest level would begin in the console's
    /// layout (the levels asked for must be there). Returns the stretch of memory they lie in (0, 0: nothing was to be sent).
    ///
    /// # Safety
    /// The memory of those levels is readable.
    pub unsafe fn upload(&self, id: u32, surface: *const u8, levels: std::ops::RangeInclusive<u32>) -> Result<(u64, u64), String> {
        // (Levels streamed in for a texture the engine has just let go come a few frames late: nothing draws with them. Seen 13
        // times in six colossi's fights, all 5 frames after; they were reported as faults until 2026-12-21.)
        let Some(x) = self.get(id) else {
            return if id != 0 && (id as usize) < self.all.read().len() { Ok((0, 0)) } else { Err("pixels for a texture that was never made".into()) };
        };
        // SAFETY: the caller's word.
        let (copies, lies) = unsafe { self.copies(&x, surface, levels, &x.image, x.dropped) }?;
        self.waiting.lock().copies.extend(copies);
        Ok(lies)
    }

    /// Where the console's layout has levels of a texture, whose largest would begin at `surface`.
    fn stretch(&self, x: &Texture, surface: *const u8, levels: &std::ops::RangeInclusive<u32>) -> (u64, u64) {
        let (l, slices) = laid(x);
        let mut lies = (u64::MAX, 0);
        for m in levels.clone().filter_map(|mip| l.get(mip as usize)) {
            lies = (lies.0.min(surface as u64 + m.offset), lies.1.max(surface as u64 + m.offset + m.slice_bytes * slices as u64));
        }
        if lies.1 > 0 { lies } else { (0, 0) }
    }

    /// Pixels of a texture's levels on their way into an image that begins with level `begins` (those above it are left out), and the stretch of memory they lie in.
    ///
    /// # Safety
    /// As `upload`.
    unsafe fn copies(&self, x: &Texture, surface: *const u8, levels: std::ops::RangeInclusive<u32>, to: &Arc<Image>, begins: u32) -> Result<(Vec<Copy>, (u64, u64)), String> {
        let (t, d) = (&x.t, x.image.desc);
        let (bytes, _) = sharp::texel(t.data);
        let deep = d.kind == ImageKind::D3;
        let (l, slices) = laid(x);
        let (mut regions, mut size, mut lies) = (Vec::new(), 0u64, (u64::MAX, 0));
        for mip in levels {
            let Some(m) = l.get(mip as usize) else { continue };
            let n = if deep { (t.depth >> mip).max(1) } else { slices };
            lies = (lies.0.min(surface as u64 + m.offset), lies.1.max(surface as u64 + m.offset + m.slice_bytes * n as u64));
            if mip < begins {
                continue;
            }
            regions.push((mip, *m, n, size));
            size += (m.width * m.height * bytes) as u64 * n as u64;
            size = size.next_multiple_of(16);
        }
        let lies = if lies.1 > 0 { lies } else { (0, 0) };
        if size == 0 {
            return Ok((Vec::new(), lies));
        }
        let b = Arc::new(self.g.staging_buffer(size)?);
        // SAFETY: the buffer is new and mapped; the source by the caller's word.
        let out = unsafe { std::slice::from_raw_parts_mut(b.ptr(), size as usize) };
        let mut copies = Vec::new();
        for (mip, m, n, at) in regions {
            let slice = (m.width * m.height * bytes) as usize;
            for k in 0..n as usize {
                let src = unsafe { std::slice::from_raw_parts(surface.add((m.offset + m.slice_bytes * k as u64) as usize), m.slice_bytes as usize) };
                let dst = &mut out[at as usize + slice * k..at as usize + slice * (k + 1)];
                tiling::detile_slice(src, dst, m.width, m.height, m.pitch, m.pheight, bytes * 8, m.mode);
            }
            let px = [(t.width >> mip).max(1), (t.height >> mip).max(1), if deep { n } else { 1 }];
            copies.push(Copy { image: to.clone(), region: Region { mip: mip - begins, layer: 0, layers: if deep { 1 } else { n }, offset: [0; 3], size: px }, from: b.clone(), at });
        }
        Ok((copies, lies))
    }

    /// Other pixels for a flat texture, before the next lists: its levels from the largest its image has on, row by row, as its format has them.
    pub fn put(&self, id: u32, levels: &[Vec<u8>]) -> Result<(), String> {
        let x = self.get(id).ok_or("no such texture")?;
        let d = x.image.desc;
        let mut copies = Vec::new();
        for (mip, px) in levels.iter().enumerate().take(d.mips as usize) {
            let size = [(d.width >> mip).max(1), (d.height >> mip).max(1), 1];
            if px.len() != (size[0] * size[1] * 4) as usize {
                return Err(format!("{} bytes for level {mip} of {}x{}", px.len(), d.width, d.height));
            }
            let b = Arc::new(self.g.staging_buffer(px.len() as u64)?);
            // SAFETY: the buffer is new, mapped, and as large as the pixels.
            unsafe { std::ptr::copy_nonoverlapping(px.as_ptr(), b.ptr(), px.len()) };
            copies.push(Copy { image: x.image.clone(), region: Region { mip: mip as u32, layer: 0, layers: 1, offset: [0; 3], size }, from: b, at: 0 });
        }
        self.waiting.lock().copies.extend(copies);
        Ok(())
    }

    /// Copies all of a texture into a layer (or cube) of another, before the next lists.
    pub fn copy_into_layer(&self, to: u32, layer: u32, from: u32) {
        if let (Some(a), Some(b)) = (self.get(to), self.get(from)) {
            self.waiting.lock().layers.push((a, layer, b));
        }
    }

    /// As `upload`, by a thread of its own: done before the next frame's lists, and before the texture goes.
    ///
    /// # Safety
    /// As `upload`, until then.
    pub unsafe fn upload_later(&'static self, id: u32, surface: *const u8, levels: std::ops::RangeInclusive<u32>) {
        static STARTED: std::sync::Once = std::sync::Once::new();
        STARTED.call_once(|| {
            for k in 0..3 {
                let _ = std::thread::Builder::new().name(format!("pixels {k}")).spawn(move || self.bring());
            }
        });
        let mut l = self.later.0.lock();
        l.next += 1;
        let n = l.next;
        l.under_way.insert(n, id);
        l.queue.push_back((n, id, surface as usize, levels));
        self.later.1.notify_one();
    }
    fn bring(&self) {
        loop {
            let (n, id, surface, levels) = {
                let mut l = self.later.0.lock();
                loop {
                    match l.queue.pop_front() {
                        Some(x) => break x,
                        None => self.later.1.wait(&mut l),
                    }
                }
            };
            // SAFETY: the word given with it.
            if let Err(e) = unsafe { self.upload(id, surface as *const u8, levels) } {
                gpu::say(2, &format!("pixels of texture {id}: {e}"));
            }
            self.later.0.lock().under_way.remove(&n);
            self.later.2.notify_all();
        }
    }
    /// Waits for pixels on their way to that texture; None: for all asked for until now.
    fn settle(&self, id: Option<u32>) {
        let mut l = self.later.0.lock();
        let last = l.next;
        while l.under_way.iter().next().is_some_and(|(n, _)| *n <= last) && id.is_none_or(|id| l.under_way.values().any(|x| *x == id)) {
            self.later.2.wait(&mut l);
        }
    }

    pub(crate) fn take_work(&self) -> Waiting {
        self.settle(None);
        std::mem::take(&mut *self.waiting.lock())
    }
    /// Records it: new images made ready, pixels copied.
    pub(crate) fn work(&self, c: &mut Commands, w: Waiting) {
        if w.is_empty() {
            return;
        }
        let Waiting { new: images, copies, lower, layers } = w;
        // (Textures written anew may still be read by the lists before.)
        c.buffers(gpu::Access::All, gpu::Access::CopyTo);
        for i in &images {
            c.image(i, gpu::Access::Nothing, gpu::Access::CopyTo);
        }
        c.barriers();
        for i in &images {
            // (What isn't drawn or loaded yet is black, not what lay there before.)
            let d = i.desc;
            if d.usage & usage::DEPTH != 0 {
                for mip in 0..d.mips {
                    c.clear_depth(i, mip, 0, d.layers, Some(0.0), Some(0));
                }
            } else if d.format.class() != FormatClass::Block {
                for mip in 0..d.mips {
                    c.clear_image(i, mip, 0, d.layers, [0.0; 4], false);
                }
            }
        }
        if !images.is_empty() && !copies.is_empty() {
            c.buffers(gpu::Access::CopyTo, gpu::Access::CopyTo);
            c.barriers();
        }
        for x in &copies {
            c.copy_to_image(&x.from, x.at, 0, 0, &x.image, &x.region, false);
        }
        if !lower.is_empty() {
            // (Each level from the image its pixels went to: none of those waits for another copy of this kind.)
            c.buffers(gpu::Access::CopyTo, gpu::Access::CopyFrom);
            c.buffers(gpu::Access::CopyTo, gpu::Access::CopyTo);
            c.barriers();
            for x in &lower {
                let r = |mip| Region { mip, layer: 0, layers: x.layers, offset: [0; 3], size: x.size };
                c.copy_image(&x.from, &r(x.mips[0]), &x.to, &r(x.mips[1]));
            }
        }
        for (to, layer, from) in &layers {
            c.buffers(gpu::Access::CopyTo, gpu::Access::CopyFrom);
            c.buffers(gpu::Access::CopyTo, gpu::Access::CopyTo);
            c.barriers();
            crate::context::copy_levels(c, to, *layer, from);
        }
        c.buffers(gpu::Access::CopyTo, gpu::Access::Work);
    }

    fn settler(&self, f: Format) -> Option<&gpu::Pipeline> {
        let made = self.settler.get_or_init(|| {
            let module = |b: &[u8]| self.g.module(&b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<_>>());
            let make = || -> Result<_, String> {
                let (v, p) = (module(include_bytes!("own/whole.spv"))?, module(include_bytes!("own/depth.spv"))?);
                self.g.graphics(&gpu::PipelineDesc {
                    vertex_constants: &[],
                    vertex: Some(&v),
                    pixel: Some(&p),
                    corners: None,
                    topology: gpu::Topology::Triangles,
                    blend: Default::default(),
                    colors: [Format::NONE; 8],
                    depth: f,
                    samples: 1,
                    wireframe: false,
                    clamp_depth: false,
                    alpha_to_coverage: false,
                    undrawn: false,
                    bindable: false,
                })
            };
            make().map_err(|e| gpu::say(2, &format!("drawing depths: {e}; they are copied"))).ok().map(|p| (f, p))
        });
        made.as_ref().filter(|m| m.0 == f).map(|m| &m.1)
    }
    /// A triangle over all of a depth texture, whose pixels are what programs wrote beside it.
    fn draw_depth(&self, c: &mut Commands, x: &Texture, p: &gpu::Pipeline) -> Result<(), String> {
        let d = x.image.desc;
        let v = x.target(0, 0, 1, d.format)?;
        c.buffers(gpu::Access::All, gpu::Access::Work);
        c.begin(&gpu::Pass { colors: Default::default(), depth: Some((v, gpu::Load::Discard, gpu::Load::Keep, false)), width: d.width, height: d.height, layers: 1 });
        c.pipeline(p);
        c.topology(gpu::Topology::Triangles);
        c.viewports(&[gpu::Viewport { x: 0.0, y: 0.0, width: d.width as f32, height: d.height as f32, min: 0.0, max: 1.0 }], &[gpu::Rect { x: 0, y: 0, width: d.width, height: d.height }]);
        c.raster(
            &gpu::RasterState {
                cull_front: false,
                cull_back: false,
                front_ccw: true,
                bias: [0.0; 3],
                depth_test: true,
                depth_write: true,
                depth_compare: gpu::Compare::Always,
                stencil: false,
                stencil_read: 0,
                stencil_write: 0,
                front: Default::default(),
                back: Default::default(),
                stencil_ref: 0,
            },
            None,
        );
        // (Its first level's entry in the table of images programs write.)
        c.words(0, &[x.slots.first]);
        c.draw(3, 1, 0, 0);
        c.end();
        c.buffers(gpu::Access::Depth, gpu::Access::Work);
        Ok(())
    }

    /// What programs wrote beside a depth texture becomes its depth (and the other way round with `back`).
    pub fn settle_depth(&self, c: &mut Commands, x: &Texture, back: bool) -> Result<(), String> {
        let Some(b) = &x.beside else { return Ok(()) };
        let d = x.image.desc;
        if !back && d.layers == 1 && d.mips == 1 && SETTLE_DRAWN.load(Relaxed) {
            if let Some(p) = self.settler(d.format) {
                return self.draw_depth(c, x, p);
            }
        }
        let size = (d.width * d.height * 4) as u64 * d.layers as u64;
        let between = self.g.buffer(size)?;
        let r = Region { mip: 0, layer: 0, layers: d.layers, offset: [0; 3], size: [d.width, d.height, 1] };
        let (from, to) = if back { (&x.image, b) } else { (b, &x.image) };
        c.buffers(gpu::Access::All, gpu::Access::CopyFrom);
        c.barriers();
        c.copy_from_image(from, &r, &between, 0, false);
        c.buffers(gpu::Access::CopyTo, gpu::Access::CopyFrom);
        c.barriers();
        c.copy_to_image(&between, 0, 0, 0, to, &r, false);
        c.buffers(gpu::Access::CopyTo, gpu::Access::Work);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A number is offered again only when its texture has gone and it has rested, and never to two.
    #[test]
    fn numbers_come_back_late() {
        let mut n = Numbers::default();
        n.give(7, 10);
        n.give(8, 11);
        assert_eq!(n.due(10 + KEPT - 1), [] as [u32; 0]);
        let due = n.due(10 + KEPT);
        assert_eq!(due, [7]);
        // (Between being due and being gone: nobody's.)
        assert_eq!(n.take(10 + KEPT + 10 * RESTS), None);
        assert_eq!(n.due(10 + KEPT), [] as [u32; 0]);
        n.gone(&due, 14);
        assert_eq!(n.take(14 + RESTS - 1), None);
        assert_eq!(n.take(14 + RESTS), Some(7));
        assert_eq!(n.take(14 + RESTS), None);
        assert_eq!(n.due(100), [8]);
    }
}
