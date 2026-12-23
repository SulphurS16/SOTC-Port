//! Pictures between the engine's own frames (docs/native/PLAN.md, "Above 60 frames"; ENGINE.md, "The camera in a frame's constants").
//!
//! What of a frame depends on where the camera stands is drawn again from the frame's own lists (`gnm::tape::Tape::again`), for moments on
//! the way to the next frame. What goes on with the game's time isn't: the sun's shadow maps, culling, skinning, fur, particles, water,
//! probes, exposure, the menus and the HUD.
//!
//! (After another port, `render::between`, the same studio's engine; and another port's before it: docs/PROVENANCE.md.)

use super::view::{self, Rows};
use super::core;
use gnm::gpu::{Access, Image, Submission};
use gnm::tape::{Again, Begun, Step, Tape, What};
use gnm::textures::Texture;
use parking_lot::Mutex;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU32, Ordering::*};
use std::sync::{Arc, OnceLock};

/// Compute programs whose work comes again, by the hash of their code; read off a frame's steps (run 20261223-122944), named as the game's
/// own files name them. Not among them: what is simulated or culled, the exposure, the depth pyramid of the culling (`depthmips` 3fd1caeb).
const PROGRAMS: &[u64] = &[
    // sunshadowresolve: the shadow maps looked up for every point
    0xdb2f277ff052fddc, 0x06f56138dd432807,
    // depthsharedprep, depthmips, pertiledepthrange: the depth's smaller versions
    0xe0f1e1a8488c2e99, 0x05923b4a2304f7ba, 0xb641f955aef5ed29, 0x4938e59b0c75b6b9, 0x2632fc11797e5ef1, 0x1fe472ee4b7f0843, 0x1b545db65e4b75a0, 0x71f1e459524fae72,
    // hbao, ssao, ambientshadows: the ambient occlusion
    0xefbabb8af9e712ca, 0x77410abfaf3ef283, 0x862e7701976fe602, 0x898d704b792dd24c, 0x61d694162f3bf48d, 0x6e6eb1dcbf5d6b28, 0xd546271386319919,
    // cluster: which lights reach which part of the view
    0x16891a4b84d3127b,
    // fogscatterclear, fogmediacull, fogmedia, fogscatter, fograymarch: the fog in front of the camera
    0x69411544c4444cbf, 0xc3d475a5b343a15e, 0xda46e7307291604c, 0x21f33adbe3c4833d, 0xe087507ff4d8fba0, 0xd95ce03d0ea26913, 0xff6c4ac25204e28e, 0x1db4c850a6f5cc97, 0x3aaadbd8889f9e87,
    // iblfullscreen: reflections
    0xa7a60c56f3db147b, 0xf92e80265c1b75d6,
    // motionblursetup, motionblurtilemax
    0xeb69118c16b99177, 0x434c68bbce55b0ae, 0x7f218c6606f730c6, 0xa432c91cc3c26c1e, 0x0677190cec678509,
    // temporalaa (or an upscaler in its place), bloom, depthoffield
    super::taa::PROGRAM, 0x38acaea5e354b67e, 0xd4c03a4b7f63e6a4, 0xa8b9567f54120188, 0xac6edd5da1d51921, 0x2fabd4578345ebd8, 0x4c77611cc40eef55, 0xa4b7b861484e1804, 0xf18687f32565e612, 0xdfb663d4dcb4c4c1, 0x6764a60fb5975ebc,
    BROUGHT_DOWN,
    UPDATE,
];
/// `utility/cs_downsampletexture`: the picture brought down for what looks through water, and the water's own pictures, which are squares.
const BROUGHT_DOWN: u64 = 0xcd2d1f827ad7edf1;
/// The engine's "update buffer": of its many uses the views' blocks come again (0xB00 bytes: eleven groups).
const UPDATE: u64 = 0xb09ba8b57722fd75;

/// Targets of passes that come again, as their names begin.
const TARGETS: &[&str] = &[
    "kRTT_MainDepth", "kRTT_Albedo_AmbientOcclusion", "kRTT_LightingDiffuse", "kRTT_MainColor", "kRTT_ParticleColor_HalfRes", "kRTT_FogParticle", "kRTT_DOF", "kRTT_PostColorHalfRes_", "kRTT_PostProcessFinal", "DisplayBuffer",
    "a view of kRTT_FogParticle",
];

fn of_the_picture(name: &str) -> bool {
    TARGETS.iter().any(|t| name.starts_with(t))
}

/// A picture from the lists of a frame: where its camera stands, and what its steps are told anew.
struct Picture {
    size: (u32, u32),
    /// The frame's camera, and the picture's.
    from: Rows,
    to: Rows,
    /// Memory of ours on the card for what is told anew: where it begins, how much of it is taken, and what goes there.
    room: u64,
    taken: Cell<u64>,
    told: RefCell<Vec<(u64, Vec<u32>)>>,
}

/// Bytes a picture may tell anew.
const ROOM: u64 = 256 << 10;

impl Picture {
    /// Words for the card's programs to find, for this picture: their address.
    fn tell(&self, w: Vec<u32>) -> Option<u64> {
        let (at, n) = (self.taken.get(), (w.len() as u64 * 4).next_multiple_of(256));
        if at + n > ROOM {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| crate::warn!("native: between: more than {} KiB told anew for a picture", ROOM >> 10));
            return None;
        }
        self.taken.set(at + n);
        self.told.borrow_mut().push((self.room + at, w));
        Some(self.room + at)
    }
    /// Commands that bring all of that to the card, in front of the picture's.
    fn bring(&self) -> Result<Option<Submission>, String> {
        let told = self.told.borrow();
        if told.is_empty() {
            return Ok(None);
        }
        let mut c = core().g.commands()?;
        c.buffers(Access::All, Access::CopyTo);
        c.barriers();
        for (a, w) in told.iter() {
            let (b, at) = core().space.find(*a).ok_or("no memory for what is told anew")?;
            c.write_buffer(b, at, w);
        }
        c.buffers(Access::CopyTo, Access::Work);
        c.barriers();
        Ok(Some(c.finish()))
    }
    /// The view's block a step copies, for this picture's camera. None: it isn't the camera's.
    fn view(&self, from: u64) -> Option<Vec<u32>> {
        let read = |i: u64| core().space.read(from + 4 * i).map(f32::from_bits);
        let mut b: Vec<f32> = (0..view::WORDS as u64).map_while(read).collect();
        view::camera(&b, self.size)?;
        view::turn(&mut b, &self.to, &self.from);
        Some(b.into_iter().map(f32::to_bits).collect())
    }
}

/// A buffer's description, told another address.
fn elsewhere(w: &mut [u32], a: u64) {
    w[0] = a as u32;
    w[1] = w[1] & !0xFFF | (a >> 32) as u32 & 0xFFF;
}

impl Again for Picture {
    fn pass(&self, b: &Begun) -> bool {
        b.keep.iter().any(|t| of_the_picture(&t.name))
    }
    fn texture(&self, t: &Texture) -> bool {
        of_the_picture(&t.name)
    }
    fn program(&self, code: u64) -> bool {
        PROGRAMS.contains(&code)
    }
    fn step(&self, s: &mut Step) -> bool {
        match (s.program.map(|p| p.code), s.what) {
            (Some(UPDATE), What::Groups(g)) => {
                if g[0] != 11 || s.words[2] != view::WORDS as u32 {
                    return false;
                }
                let from = s.words[0] as u64 | ((s.words[1] & 0xFFF) as u64) << 32;
                if let Some(a) = self.view(from).and_then(|w| self.tell(w)) {
                    elsewhere(&mut s.words, a);
                }
                true
            }
            (Some(UPDATE), _) => false,
            (Some(BROUGHT_DOWN), What::Groups(g)) => g[0] != g[1],
            _ => true,
        }
    }
}

/// The camera of a frame, from its lists: the first view's block copied that is a camera's.
fn camera(lists: &[Tape], size: (u32, u32)) -> Option<Rows> {
    lists.iter().flat_map(|l| &l.steps).filter(|s| s.program.is_some_and(|p| p.code == UPDATE) && s.words[2] == view::WORDS as u32).find_map(|s| {
        let from = s.words[0] as u64 | ((s.words[1] & 0xFFF) as u64) << 32;
        let b: Vec<f32> = (0..view::WORDS as u64).map_while(|i| core().space.read(from + 4 * i).map(f32::from_bits)).collect();
        view::camera(&b, size)
    })
}

/// So many frames more are drawn a second time and compared (`native again`), and how the camera is moved for it: degrees to the right and
/// up, metres to the right, up and ahead.
static CHECK: AtomicU32 = AtomicU32::new(0);
static MOVED: Mutex<[f32; 5]> = Mutex::new([0.0; 5]);

/// `again check`: the next frame's camera-dependent part once more, unchanged, over the finished frame: `again_a.png` as the frame left the
/// picture, `again_b.png` after. They are to be the same. `again turn RIGHT UP [X Y Z]`: from a camera turned by so many degrees and moved
/// by so many metres.
pub fn control(line: &str) {
    let mut w = line.split_whitespace();
    let what = w.next();
    let n: Vec<f32> = w.filter_map(|x| x.parse().ok()).collect();
    if !matches!(what, Some("check" | "turn")) {
        return crate::warn!("native: again check | again turn RIGHT UP [X Y Z]");
    }
    *MOVED.lock() = std::array::from_fn(|i| n.get(i).copied().unwrap_or(0.0));
    CHECK.store(1, Release);
}

/// Whether the lists of the frame being built are wanted once it is handed over.
pub fn wanted() -> bool {
    CHECK.load(Relaxed) > 0
}

/// A frame has been handed over: its lists, and its picture.
pub fn frame(lists: Vec<Tape>, picture: Option<&Arc<Image>>) {
    if let (Some(i), true) = (picture, CHECK.fetch_update(AcqRel, Acquire, |n| n.checked_sub(1)).is_ok()) {
        if let Err(e) = check(&lists, i) {
            crate::error!("native: again: {e}");
        }
    }
    core().give_back(lists);
}

/// Memory of ours on the card, `ROOM` for each of some pictures under way.
fn room() -> Option<u64> {
    static AT: OnceLock<Option<u64>> = OnceLock::new();
    static NEXT: AtomicU32 = AtomicU32::new(0);
    const PICTURES: u64 = 16;
    let a = (*AT.get_or_init(|| core().arena.take(&core().space, ROOM * PICTURES)))?;
    Some(a + NEXT.fetch_add(1, Relaxed) as u64 % PICTURES * ROOM)
}

fn check(lists: &[Tape], picture: &Arc<Image>) -> Result<(), String> {
    let g = core().g;
    let taken = |name: &str| -> Result<(), String> {
        let (s, b) = super::frame::capture(picture)?;
        let n = g.submit(vec![s], &[], None).map_err(|e| e.to_string())?;
        super::frame::save(b, picture.desc.width, picture.desc.height, n, crate::run_dir().map(|d| d.join(format!("again_{name}.png"))).into_iter().collect());
        Ok(())
    };
    taken("a")?;
    let t = std::time::Instant::now();
    let size = crate::gpu::vk::window::render_size();
    let from = camera(lists, size).ok_or("no camera in the frame's lists")?;
    let m = *MOVED.lock();
    let p = Picture { size, from, to: view::moved(&from, [m[2], m[3], m[4]], m[0], m[1]), room: room().ok_or("no video memory")?, taken: Cell::new(0), told: RefCell::default() };
    let mut l = core().build_again(lists, &p);
    if let Some(s) = p.bring()? {
        l[0].commands.insert(0, s);
    }
    let made = t.elapsed();
    let n = core().submit(l, &[], None);
    taken("b")?;
    crate::info!("native: again: a frame's camera-dependent part once more, from {from:?} to {:?}, made in {:.2} ms, {} pieces told anew (submission {n})", p.to, made.as_secs_f64() * 1e3, p.told.borrow().len());
    Ok(())
}
