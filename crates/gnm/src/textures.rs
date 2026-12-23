//! Textures and targets: made from the console's descriptions, filled from its layout of pixels, numbered for the programs.
//!
//! Every texture has an entry in the card's table of images for each of its levels; its number goes into the T# and travels
//! with every copy of it (see `shaders`). Views share the image of the texture they look at.

use crate::sharp::{self, Kind};
use crate::tiling;
use gpu::{Buffer, Commands, Format, FormatClass, Gpu, IDENTITY, Image, ImageDesc, ImageKind, Region, Slots, View, ViewDesc, ViewKind, usage};
use parking_lot::{Mutex, RwLock};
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
}

impl Texture {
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

/// Work that goes in front of the next lists, in this order.
#[derive(Default)]
pub(crate) struct Waiting {
    /// Images nobody has touched yet.
    new: Vec<Arc<Image>>,
    /// Pixels on their way.
    copies: Vec<Copy>,
    /// Whole textures copied into layers of others.
    layers: Vec<(Arc<Texture>, u32, Arc<Texture>)>,
}
impl Waiting {
    pub(crate) fn is_empty(&self) -> bool {
        self.new.is_empty() && self.copies.is_empty() && self.layers.is_empty()
    }
}

pub struct Textures {
    g: &'static Gpu,
    all: RwLock<Vec<Option<Arc<Texture>>>>,
    /// Numbers of textures given back, with the frame it happened in: lists recorded before may still name them.
    free: Mutex<VecDeque<(u64, u32)>>,
    frame: AtomicU64,
    waiting: Mutex<Waiting>,
    /// For each entry of the card's table the image it shows.
    shown: Box<[AtomicU64]>,
    /// Numbers of textures let go, with the frame it happened in (the last few thousand): to tell, when pixels come for a
    /// number that isn't there, whether its texture was let go before or never made.
    gone: Mutex<std::collections::HashMap<u32, u64>>,
}

/// Frames a texture given back is kept for.
const KEPT: u64 = 4;

impl Textures {
    pub fn new(g: &'static Gpu) -> Textures {
        g.empty_slots(0, g.table_size());
        // (The first sixteen stay empty: a T# nobody gave a texture leads there, with whatever level it names first.)
        std::mem::forget(g.slots(16));
        Textures { g, all: RwLock::new(vec![None]), free: Mutex::default(), frame: AtomicU64::new(0), waiting: Mutex::default(), shown: (0..g.table_size()).map(|_| AtomicU64::new(0)).collect(), gone: Mutex::default() }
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
            if let Some(t) = t {
                f(i as u32, t);
            }
        }
    }

    fn keep(&self, t: Texture) -> u32 {
        let mut all = self.all.write();
        let mut free = self.free.lock();
        let i = match free.front() {
            // (Its entries in the card's table go with the old one, once the card is done with them.)
            Some(x) if x.0 + KEPT <= self.frame.load(Relaxed) => free.pop_front().unwrap().1,
            _ => {
                all.push(None);
                all.len() as u32 - 1
            }
        };
        all[i as usize] = Some(Arc::new(t));
        i
    }
    /// The game gave a texture back; lists of the last frames may still name it.
    pub fn drop(&self, id: u32) {
        if self.get(id).is_some() {
            self.free.lock().push_back((self.frame.load(Relaxed), id));
        }
    }
    /// A frame has ended: textures given back long enough ago go.
    pub fn frame(&self) {
        let now = self.frame.fetch_add(1, Relaxed) + 1;
        let due: Vec<u32> = self.free.lock().iter().take_while(|x| x.0 + KEPT <= now).map(|x| x.1).collect();
        for i in due {
            let t = self.all.write()[i as usize].take();
            drop(t);
            let mut g = self.gone.lock();
            if g.len() > 4096 {
                g.retain(|_, f| *f + 600 > now);
            }
            g.insert(i, now);
        }
    }

    /// A texture as its T# describes it, `layers` (faces counted) deep in memory. Returns its number; what belongs into the
    /// T#'s last word is `number_for`.
    pub fn make(&self, name: &str, t: sharp::Texture, layers: u32, use_: Use, beside: bool) -> Result<u32, String> {
        let format = if use_ == Use::Depth { Format(20) } else { t.format().ok_or_else(|| format!("{name}: no format for {}/{}", t.data, t.number))? };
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
        let d = ImageDesc {
            kind: if deep { ImageKind::D3 } else { ImageKind::D2 },
            format: made,
            width: t.width,
            height: t.height,
            depth: if deep { t.depth } else { 1 },
            layers: if deep { 1 } else { layers.max(1) },
            mips: t.last_mip + 1,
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
        self.add(name, t, image, beside, use_, format, false)
    }

    /// Another look at a texture: its levels, layers, format, or a depth texture's stencil.
    pub fn view(&self, name: &str, of: u32, t: sharp::Texture) -> Result<u32, String> {
        let p = self.get(of).ok_or_else(|| format!("{name}: a view of a texture that isn't there"))?;
        let stencil = p.is_depth() && t.data == 1;
        let format = if p.is_depth() { p.format } else { t.format().ok_or_else(|| format!("{name}: no format for {}/{}", t.data, t.number))? };
        self.add(name, t, p.image.clone(), p.beside.clone(), p.use_, format, stencil)
    }

    #[allow(clippy::too_many_arguments)]
    fn add(&self, name: &str, t: sharp::Texture, image: Arc<Image>, beside: Option<Arc<Image>>, use_: Use, format: Format, stencil: bool) -> Result<u32, String> {
        let d = image.desc;
        let slots = self.g.slots(d.mips)?;
        self.g.empty_slots(slots.first, slots.count);
        let (first, last) = (t.first_layer.min(d.layers - 1), t.last_layer.min(d.layers - 1));
        let layers = if t.kind == Kind::Cube { (last + 1 - first).max(6).min(d.layers) / 6 * 6 } else { last.max(first) + 1 - first };
        let read: Vec<(ViewKind, u32)> = match t.kind {
            Kind::D3 => vec![(ViewKind::D3, 1)],
            Kind::Cube if d.cube && layers >= 6 => vec![(ViewKind::Cube, 6), (ViewKind::CubeArray, layers)],
            _ if use_ == Use::File && layers == 1 => vec![(ViewKind::D2, 1)],
            _ => vec![(ViewKind::D2, 1), (ViewKind::D2Array, layers)],
        };
        let (mut views, mut puts) = (Vec::new(), Vec::new());
        // (Levels above the first one shown may still come, as they are loaded: every level has its entry from the start.)
        let from = if use_ == Use::File { 0 } else { t.first_mip };
        let last_mip = t.last_mip.min(d.mips - 1);
        for mip in from..=last_mip {
            for &(kind, n) in &read {
                let v = ViewDesc { kind, format, mip, mips: last_mip + 1 - mip, layer: first, layers: n, stencil, swizzle: t.swizzle(), usage: usage::SAMPLED };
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
        Ok(self.keep(Texture { name: name.to_string(), image, beside, slots, _views: views, targets: Mutex::default(), use_, t, format }))
    }

    /// Which image a T# with this number shows: the same for all that look at one image (and for what programs write in place of
    /// a depth image).
    #[inline]
    pub fn whose(&self, number: u32) -> u64 {
        self.shown.get(number as usize).map_or(0, |x| x.load(Relaxed))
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
    pub fn number_for(&self, id: u32) -> u32 {
        self.get(id).map_or(0, |t| t.slots.first)
    }

    /// Sends levels of a texture to the card. `surface`: where the texture's largest level would begin in the console's
    /// layout (the levels asked for must be there).
    ///
    /// # Safety
    /// The memory of those levels is readable.
    pub unsafe fn upload(&self, id: u32, surface: *const u8, levels: std::ops::RangeInclusive<u32>) -> Result<u64, String> {
        // (Levels streamed in for a texture the engine has just let go come a few frames late: nothing draws with them. Seen 13
        // times in six colossi's fights, all 5 frames after; they were reported as faults until 2026-12-21.)
        let Some(x) = self.get(id) else {
            return if self.gone.lock().contains_key(&id) { Ok(0) } else { Err("pixels for a texture that was never made".into()) };
        };
        let (t, d) = (&x.t, x.image.desc);
        let (bytes, block) = sharp::texel(t.data);
        let deep = d.kind == ImageKind::D3;
        let slices = if deep { t.depth } else { d.layers };
        let l = tiling::mip_levels(t.width, t.height, t.pitch, block, bytes * 8, t.tiling, t.padded, d.mips, slices, if deep { tiling::Slices::Deep } else if d.cube { tiling::Slices::Cube } else { tiling::Slices::Layers });
        let (mut regions, mut size) = (Vec::new(), 0u64);
        for mip in levels {
            let Some(m) = l.get(mip as usize) else { continue };
            let n = if deep { (t.depth >> mip).max(1) } else { slices };
            regions.push((mip, *m, n, size));
            size += (m.width * m.height * bytes) as u64 * n as u64;
            size = size.next_multiple_of(16);
        }
        if size == 0 {
            return Ok(0);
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
            copies.push(Copy { image: x.image.clone(), region: Region { mip, layer: 0, layers: if deep { 1 } else { n }, offset: [0; 3], size: px }, from: b.clone(), at });
        }
        self.waiting.lock().copies.extend(copies);
        Ok(size)
    }

    /// Copies all of a texture into a layer (or cube) of another, before the next lists.
    pub fn copy_into_layer(&self, to: u32, layer: u32, from: u32) {
        if let (Some(a), Some(b)) = (self.get(to), self.get(from)) {
            self.waiting.lock().layers.push((a, layer, b));
        }
    }

    pub(crate) fn take_work(&self) -> Waiting {
        std::mem::take(&mut *self.waiting.lock())
    }
    /// Records it: new images made ready, pixels copied.
    pub(crate) fn work(&self, c: &mut Commands, w: Waiting) {
        if w.is_empty() {
            return;
        }
        let Waiting { new: images, copies, layers } = w;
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
        for (to, layer, from) in &layers {
            c.buffers(gpu::Access::CopyTo, gpu::Access::CopyFrom);
            c.buffers(gpu::Access::CopyTo, gpu::Access::CopyTo);
            c.barriers();
            crate::context::copy_levels(c, to, *layer, from);
        }
        c.buffers(gpu::Access::CopyTo, gpu::Access::Work);
    }

    /// What programs wrote beside a depth texture becomes its depth (and the other way round with `back`).
    pub fn settle_depth(&self, c: &mut Commands, x: &Texture, back: bool) -> Result<(), String> {
        let Some(b) = &x.beside else { return Ok(()) };
        let d = x.image.desc;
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
