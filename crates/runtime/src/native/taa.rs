//! The game's temporal anti-aliasing (its compute program `00954d5f512ca7a4`, marked `s_mov_b32 m0, 0xa402ddac`) replaced by a
//! maker's upscaler (`upscale`): at its dispatch the port records the upscaler in its place (`gnm::context::INSTEAD`), with the images the program would have read and written.
//!
//! The program finds its T#s through tables in the game's memory (its two user registers point at the first). The analysis the
//! translator makes (`gcn::analysis`) says where each of its descriptors' words comes from; here the words are read on the
//! processor, and the last word of each T#, where the renderer puts its texture's number, names the texture. What the
//! eleven descriptors are (run 20261222-164110): 1 the lit scene (`kRTT_MainColor`), 4 the exposure (a V# of one record), 5 the
//! motion vectors (`kRTT_Motion`), 6 the history (`kRTT_TemporalAA_Color_Out_B`), 9 `kRTT_AlphaDofAmount` (its third number: how much closer rain, smoke
//! and the like hold the past to the present picture: the bounds the history is kept in are narrower by that share), 10 the output
//! (`kRTT_TemporalAA_Color_Out_A`, written); 2 and 3, the depth's stencil and depth, lie in a table the card itself fills (the
//! view's constants, copied on the card): the main depth is taken by its name instead (`kRTT_MainDepth`, the only one the TAA
//! reads).

use crate::upscale::{self, Img, Inputs};
use gcn::analysis::{Plan, Prov, Ptr};
use gnm::gpu::{IDENTITY, View, ViewDesc, ViewKind, usage};
use gnm::textures::Texture;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

/// The game's TAA program (by the hash of its code).
pub const PROGRAM: u64 = 0x0095_4d5f_512c_a7a4;
/// The one that takes its place where the game's setting has it off (`r_aaMethod`): the scene passed on, no picture of an upscaler's.
const PASSED_ON: u64 = 0x38ac_aea5_e354_b67e;
/// Where the translator puts programs' code for the analysis (`shaders::emit::memory::CODE_BASE`).
const CODE_BASE: u64 = 0x6C00_0000_0000;

type Read<'a> = &'a dyn Fn(u64) -> Option<u32>;

fn pointer(p: &Ptr, user: &[u32], read: Read) -> Option<u64> {
    let two = |a: u32, b: u32| a as u64 | ((b & 0xFFFF) as u64) << 32;
    Some(match p {
        Ptr::User(i) => two(*user.get(*i as usize)?, *user.get(*i as usize + 1)?),
        Ptr::Mem(p, at) => {
            let a = pointer(p, user, read)? + *at as u64;
            two(read(a)?, read(a + 4)?)
        }
        Ptr::Abs(_) => return None,
        Ptr::Pair(ab) => two(value(&ab.0, user, read)?, value(&ab.1, user, read)?),
    })
}

fn value(p: &Prov, user: &[u32], read: Read) -> Option<u32> {
    Some(match p {
        Prov::Unknown | Prov::DynLo(_) | Prov::DynHi(_) => return None,
        Prov::User(i) => *user.get(*i as usize)?,
        Prov::Const(c) => *c,
        Prov::Mem(p, at) => read(pointer(p, user, read)? + *at as u64)?,
        Prov::PtrLo(p, by) => (pointer(p, user, read)? + *by as u64) as u32,
        Prov::PtrHi(p, by) => ((pointer(p, user, read)? + *by as u64) >> 32) as u32,
        Prov::Op(o, ab) => o.apply(value(&ab.0, user, read)?, value(&ab.1, user, read)?),
    })
}

/// The program's analysis, made once.
fn plan(p: &gnm::programs::Program) -> Option<&'static Plan> {
    static PLAN: OnceLock<Option<Plan>> = OnceLock::new();
    PLAN.get_or_init(|| {
        let code = gcn::decode_program(&p.source.code).map_err(|e| crate::warn!("native: TAA: its code can't be read ({e:?})")).ok()?;
        let plan = gcn::analysis::analyze_ex(&code, p.source.user_registers(), CODE_BASE, true);
        if plan.resources.len() != 11 {
            crate::warn!("native: TAA: not the program it was ({} descriptors, not eleven): the game's own anti-aliasing", plan.resources.len());
            return None;
        }
        Some(plan)
    })
    .as_ref()
}

/// One word of a descriptor as the dispatch's registers lead to it.
fn word(plan: &Plan, i: usize, w: usize, user: &[u32], read: Read) -> Option<u32> {
    value(plan.resources.get(i)?.dwords.get(w)?, user, read)
}

/// A texture of the renderer's: by the number its T#s carry (`Some(n)`) or by its name; render targets, so found once and
/// checked each time.
fn texture(core: &gnm::Core, number: Option<u32>, name: &str) -> Option<Arc<Texture>> {
    static SEEN: Mutex<Option<HashMap<String, Arc<Texture>>>> = Mutex::new(None);
    let key = number.map_or_else(|| name.to_string(), |n| format!("#{n}"));
    // (The game makes its targets anew for another size: `targets`.)
    let fits = |t: &Texture| !t.gone.load(Relaxed) && number.map_or(t.name == name, |n| t.slots.first == n);
    let mut g = SEEN.lock();
    let m = g.get_or_insert_with(HashMap::new);
    m.retain(|_, t| !t.gone.load(Relaxed));
    if let Some(t) = m.get(&key).filter(|t| fits(t)) {
        return Some(t.clone());
    }
    let mut found = None;
    core.textures.each(|_, t| {
        if found.is_none() && fits(t) {
            found = Some(t.clone());
        }
    });
    if let Some(t) = &found {
        m.insert(key, t.clone());
    }
    found
}

/// What a view of ours is for.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Seen {
    Sampled,
    Storage,
    Depth,
    Stencil,
}

/// A view of a texture's level 0, made once and kept with the texture.
fn view(core: &gnm::Core, t: &Arc<Texture>, how: Seen) -> Option<vk_view::Handle> {
    static VIEWS: Mutex<Option<HashMap<(u64, Seen), (Arc<Texture>, View)>>> = Mutex::new(None);
    let (image, image_of) = (t.image.raw().0, &t.image);
    let key = (ash::vk::Handle::as_raw(image), how);
    let mut g = VIEWS.lock();
    let m = g.get_or_insert_with(HashMap::new);
    m.retain(|_, (t, _)| !t.gone.load(Relaxed) || Arc::ptr_eq(&t.image, image_of));
    if let Some((_, v)) = m.get(&key) {
        return Some(v.raw());
    }
    let d = ViewDesc {
        kind: ViewKind::D2,
        format: t.format,
        mip: 0,
        mips: 1,
        layer: 0,
        layers: 1,
        stencil: how == Seen::Stencil,
        swizzle: IDENTITY,
        usage: if how == Seen::Storage { usage::STORAGE } else { usage::SAMPLED },
    };
    match core.g.view(&t.image, &d) {
        Ok(v) => {
            let raw = v.raw();
            m.insert(key, (t.clone(), v));
            Some(raw)
        }
        Err(e) => {
            crate::warn!("native: TAA: no view of {} ({e})", t.name);
            None
        }
    }
}

mod vk_view {
    pub type Handle = ash::vk::ImageView;
}

/// How large the picture is drawn, as a share of the screen's size.
pub fn share(size: (u32, u32), to: (u32, u32)) -> [f32; 2] {
    [size.0 as f32 / to.0 as f32, size.1 as f32 / to.1 as f32]
}

/// The picture at the screen's size, a texture of the port's in the game's place for the frame's last draws; made as the game's
/// own result is, but for its size, and anew for another one.
fn large(core: &gnm::Core, like: &Texture, to: (u32, u32)) -> Option<Arc<Texture>> {
    static LARGE: Mutex<Option<((u32, u32), Option<u32>)>> = Mutex::new(None);
    let mut g = LARGE.lock();
    if g.is_none_or(|l| l.0 != to) {
        let t = gnm::sharp::Texture { address: 0, width: to.0, height: to.1, pitch: to.0, first_mip: 0, last_mip: 0, first_layer: 0, last_layer: 0, ..like.t };
        let made = core.textures.make("the picture at the screen's size", t, 1, gnm::textures::Use::Color, false).map_err(|e| crate::error!("native: {e}")).ok();
        if let Some((_, Some(old))) = g.replace((to, made)) {
            core.textures.drop(old);
        }
    }
    core.textures.get(g.as_ref()?.1?)
}

/// The image and its sampled view, as the vendors' libraries take them.
fn img(core: &gnm::Core, t: &Arc<Texture>) -> Option<Img> {
    let (image, format) = t.image.raw();
    Some(Img { image, view: view(core, t, Seen::Sampled)?, format, width: t.image.desc.width, height: t.image.desc.height })
}

/// The upscaler that made the last frame's picture, from which size to which (None: the game's own anti-aliasing did, whatever is chosen).
static BY: Mutex<Option<(upscale::Method, (u32, u32), (u32, u32))>> = Mutex::new(None);
/// The same in words.
pub fn made_by() -> String {
    match *BY.lock() {
        Some((m, a, b)) => format!("{} from {}x{} to {}x{}", m.vendor_name(), a.0, a.1, b.0, b.1),
        None => {
            let s = crate::window::render_size();
            format!("the game's anti-aliasing at {}x{}", s.0, s.1)
        }
    }
}

/// At the TAA's dispatch: the upscaler in its place, when one is chosen.
pub fn instead(c: &mut gnm::Context, p: &'static gnm::programs::Program, user: &[u32; 16], _what: &gnm::tape::What) -> bool {
    super::rays::before(c, p, user);
    super::particles::look(c, p, user);
    super::fog::look(c, p, user);
    if p.code != PROGRAM && p.code != PASSED_ON {
        return false;
    }
    // (The frame's last steps take the game's own picture, until one of an upscaler's is there: below.)
    c.core().large.store(false, Relaxed);
    if p.code == PROGRAM {
        *BY.lock() = None;
    }
    if p.code != PROGRAM || !upscale::wanted() {
        return false;
    }
    static ONCE: AtomicBool = AtomicBool::new(false);
    let fail = |why: String| {
        if !ONCE.swap(true, Relaxed) {
            crate::warn!("native: TAA: the upscaler not put in its place ({why}): the game's own anti-aliasing");
        }
        false
    };
    let core = c.core();
    let Some(plan) = plan(p) else { return false };
    let read = |a: u64| core.space.read(a);
    let tex = |i: usize| word(plan, i, 7, user, &read).and_then(|n| texture(core, Some(n), ""));
    let (Some(color), Some(mv), Some(through), Some(out)) = (tex(1), tex(5), tex(9), tex(10)) else {
        return fail("the scene, the motion vectors, what lies over the scene or the output not found by their T#s".into());
    };
    let Some(depth) = texture(core, None, "kRTT_MainDepth") else { return fail("no kRTT_MainDepth".into()) };
    // (The exposure: a V# of one record; the program reads its first float.)
    let (Some(e0), Some(e1)) = (word(plan, 4, 0, user, &read), word(plan, 4, 1, user, &read)) else { return fail("no exposure".into()) };
    // (A V#'s address: 44 bits, the high twelve in the second word's low bits.)
    let address = e0 as u64 | ((e1 & 0xFFF) as u64) << 32;
    let Some((b, at)) = core.space.find(address) else { return fail(format!("the exposure at {address:#x} is in no buffer of ours")) };
    let exposure = ash::vk::DescriptorBufferInfo { buffer: b.raw(), offset: at & !15, range: 16 };
    let (Some(ci), Some(mi), Some(dv), Some(sv), Some(tv), Some(ov)) =
        (img(core, &color), img(core, &mv), view(core, &depth, Seen::Depth), view(core, &depth, Seen::Stencil), view(core, &through, Seen::Sampled), view(core, &out, Seen::Storage))
    else {
        return fail("a view couldn't be made".into());
    };
    let size = (color.t.width, color.t.height);
    // (Until the vendor's library has started and its context is made, on a thread of its own, the game's own anti-aliasing.)
    let to = crate::window::output_size();
    let up = upscale::upscaling() && to.0 > size.0 && to.1 > size.1;
    if !upscale::ready_for(size, if up { to } else { size }) {
        return false;
    }
    // Upscaling: into a picture at the screen's size, which the frame's last draws find where the game has its own: the last result
    // or this one, which take turns (6 and 10).
    let large = if up {
        let Some(l) = large(core, &out, to) else { return fail("no picture at the screen's size".into()) };
        let Some(v) = view(core, &l, Seen::Storage) else { return fail("a view couldn't be made".into()) };
        let numbers = [6, 10].map(|i| word(plan, i, 7, user, &read).unwrap_or(u32::MAX));
        core.space.set_last(share(size, to), l.slots.first, [numbers[0].min(numbers[1]), numbers[0].max(numbers[1])]);
        core.large.store(true, Relaxed);
        Some((v, to))
    } else {
        None
    };
    let i = Inputs { size, color: ci, mv: mi, depth_view: dv, stencil_view: sv, seen_through: tv, exposure, exposure_index: ((at & 15) / 4) as u32, output_view: ov, large };
    let (jitter, method) = (upscale::capture(), upscale::method());
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Relaxed) == 0 {
        crate::info!("native: TAA: {} in its place, {}x{} to {}x{} ({}, {}, {}, the main depth)", upscale::method().vendor_name(), size.0, size.1, if up { to.0 } else { size.0 }, if up { to.1 } else { size.1 }, color.name, mv.name, out.name);
    }
    *BY.lock() = Some((method, size, if up { to } else { size }));
    // (The textures kept until the commands are made: render targets, which live on anyway.)
    let keep = [color, mv, through, out, depth];
    c.instead(move |cmds| {
        let _ = &keep;
        cmds.lend(|cb| upscale::run_native(cb, method, &i, jitter));
    });
    true
}
