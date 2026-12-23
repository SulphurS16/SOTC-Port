//! Pictures between the engine's own frames (docs/native/PLAN.md, "Above 60 frames"; ENGINE.md, "The camera in a frame's constants").
//!
//! What of a frame depends on where the camera stands is drawn again from the frame's own lists (`gnm::tape::Tape::again`), for moments on
//! the way to the next frame. What goes on with the game's time isn't: the sun's shadow maps, culling, skinning, fur, particles, water,
//! probes, exposure, the menus and the HUD.
//!
//! (After another port, `render::between`, the same studio's engine; and another port's before it: docs/PROVENANCE.md.)

use super::core;
use super::patch::{own, rd};
use super::view::{self, Rows};
use gnm::gpu::{Access, Image, Submission};
use gnm::tape::{Again, Begun, Frame, KEEP, Kept, Step, Tape, What};
use gnm::textures::Texture;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::*};
use std::sync::Arc;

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

/// A picture from the lists of a frame: where its camera stands, and what is written over the frame's own data for it.
struct Picture {
    size: (u32, u32),
    /// The frame's camera, and the picture's.
    from: Rows,
    to: Rows,
    /// What goes where, in the card's copy of the frame's memory: nobody else needs that once the frame is drawn, and all who read it find
    /// it. (The processor's stays as the game left it, for the next picture.)
    told: Vec<(u64, Vec<u32>)>,
}

/// Steps whose second table holds something of the camera (their first registers point at a table of three pointers: the view's block,
/// theirs, the samplers).
const FOG_ROWS: [u64; 5] = [0x21f33adbe3c4833d, 0xe087507ff4d8fba0, 0xff6c4ac25204e28e, 0x1db4c850a6f5cc97, 0xd95ce03d0ea26913];
const FOG_VOLUMES: u64 = 0xda46e7307291604c;
const REFLECTIONS: [u64; 2] = [0xa7a60c56f3db147b, 0xf92e80265c1b75d6];
const AMBIENT_SHADOWS: [u64; 2] = [0x6e6eb1dcbf5d6b28, 0xd546271386319919];

fn words(a: u64, n: usize) -> Vec<u32> {
    (0..n as u64).map_while(|i| core().space.read(a + 4 * i)).collect()
}
fn floats(w: &[u32]) -> Vec<f32> {
    w.iter().map(|x| f32::from_bits(*x)).collect()
}
/// The address a buffer's description, or a pointer, holds.
fn address(w: &[u32]) -> u64 {
    w[0] as u64 | ((w[1] & 0xFFF) as u64) << 32
}

impl Picture {
    fn new(size: (u32, u32), from: Rows, to: Rows) -> Picture {
        Picture { size, from, to, told: vec![] }
    }
    fn tell(&mut self, a: u64, w: &[f32]) {
        if !self.told.iter().any(|t| t.0 == a) {
            self.told.push((a, w.iter().map(|x| x.to_bits()).collect()));
        }
    }

    /// Works out what the frame's steps are to find instead.
    fn gather(&mut self, lists: &[Tape]) {
        for s in lists.iter().flat_map(|l| &l.steps) {
            let Some(p) = s.program.map(|p| p.code) else { continue };
            if p == UPDATE {
                if s.words[2] == view::WORDS as u32 {
                    self.view(address(&s.words));
                }
                continue;
            }
            let rows = FOG_ROWS.contains(&p);
            if !(rows || p == FOG_VOLUMES || REFLECTIONS.contains(&p) || AMBIENT_SHADOWS.contains(&p)) {
                continue;
            }
            let own = words(address(&s.words) + 8, 2);
            if own.len() < 2 {
                continue;
            }
            let own = own[0] as u64 | (own[1] as u64) << 32;
            if rows {
                // Three rows from the world to the view, at its beginning.
                let mut r = floats(&words(own, 12));
                if r.len() == 12 {
                    view::anew(&mut r, &self.from, &self.to);
                    self.tell(own, &r);
                }
            } else if p == FOG_VOLUMES {
                // 160 bytes each: from its own space to the view first.
                let v = words(own + 0xF0, 4);
                if v.len() == 4 {
                    self.each(address(&v), 0, 160, (v[2] as usize).min(64), |b, p| view::into_view(&mut b[..12], &p.from, &p.to));
                }
            } else if REFLECTIONS.contains(&p) {
                // How many; from +0x20 on 224 bytes each: from the view into its own space at +0x50.
                let n = words(own, 1).first().copied().unwrap_or(0) as usize;
                self.each(own + 0x20, 0x50, 224, n.min(64), |b, p| view::from_view(&mut b[..12], &p.from, &p.to));
            } else {
                // How many; from +0x50 on 112 bytes each: twice from the view into its own space.
                let n = words(own, 1).first().copied().unwrap_or(0) as usize;
                self.each(own + 0x50, 0, 112, n.min(128), |b, p| view::from_view(&mut b[..24], &p.from, &p.to));
            }
        }
    }
    /// Records of so many bytes: what begins `at` bytes into each, up to its end, made anew.
    fn each(&mut self, first: u64, at: u64, bytes: u64, n: usize, f: impl Fn(&mut [f32], &Picture)) {
        for k in 0..n as u64 {
            let a = first + k * bytes + at;
            let mut b = floats(&words(a, ((bytes - at) / 4) as usize));
            if b.len() < 24 || b[..12].iter().any(|x| !x.is_finite() || x.abs() > 1e7) {
                continue;
            }
            let n = if bytes == 112 { 24 } else { 12 };
            f(&mut b, self);
            self.tell(a, &b[..n]);
        }
    }
    /// The view's block at an address, if it is the camera's, and the lights it names.
    fn view(&mut self, a: u64) {
        let w = words(a, view::WORDS);
        let mut b = floats(&w);
        if view::camera(&b, self.size).is_none() {
            return;
        }
        view::turn(&mut b, &self.to, &self.from);
        // (Whole numbers among them, descriptions: put back by their bits.)
        self.tell(a, &b);
        let lights = address(&w[view::LIGHTS / 4..]);
        for kind in 0..6 {
            let at = view::LIGHTS_FROM / 4 + 2 * kind;
            for k in w[at] as u64..(w[at + 1] as u64).min(256) {
                let l = lights + k * view::LIGHT;
                let mut b = floats(&words(l, (view::LIGHT / 4) as usize));
                if b.len() < (view::LIGHT / 4) as usize {
                    break;
                }
                for (first, n) in view::light(&mut b, kind, &self.from, &self.to) {
                    self.tell(l + 4 * first as u64, &b[first..first + n]);
                }
            }
        }
    }

    /// Commands that write all of that, in front of the picture's.
    fn bring(&self) -> Result<Submission, String> {
        let mut c = core().g.commands()?;
        c.buffers(Access::All, Access::CopyTo);
        c.barriers();
        for (a, w) in &self.told {
            if let Some((b, at)) = core().space.find(*a) {
                c.write_buffer(b, at, w);
            }
        }
        c.buffers(Access::CopyTo, Access::Work);
        c.barriers();
        Ok(c.finish())
    }
}

/// Which of a frame's work depends on where the camera stands.
struct Which;
static WHICH: Which = Which;

impl Again for Which {
    fn pass(&self, b: &Begun) -> bool {
        b.keep.iter().any(|t| of_the_picture(&t.name))
    }
    fn texture(&self, t: &Texture) -> bool {
        of_the_picture(&t.name)
    }
    fn program(&self, code: u64) -> bool {
        PROGRAMS.contains(&code)
    }
    fn step(&self, s: &Step) -> bool {
        match (s.program.map(|p| p.code), s.what) {
            (Some(UPDATE), What::Groups(g)) => g[0] == 11 && s.words[2] == view::WORDS as u32,
            (Some(UPDATE), _) => false,
            (Some(BROUGHT_DOWN), What::Groups(g)) => g[0] != g[1],
            _ => true,
        }
    }
    // (An upscaler in the smoothing's place.)
    fn anew(&self, code: u64) -> bool {
        code == super::taa::PROGRAM
    }
}

/// An empty frame, for the frame builder: one whose lists are kept if pictures are to come behind it.
pub fn begin() -> Frame {
    if wanted() { Frame::keeping(&WHICH) } else { Frame::default() }
}

/// The camera of a frame, from its lists: the first view's block copied that is a camera's.
fn camera(lists: &[Tape], size: (u32, u32)) -> Option<Rows> {
    let mut blocks = lists.iter().flat_map(|l| &l.steps).filter(|s| s.program.is_some_and(|p| p.code == UPDATE) && s.words[2] == view::WORDS as u32);
    blocks.find_map(|s| view::camera(&floats(&words(address(&s.words), view::WORDS)), size))
}

own! {
    look(also): 0xbbb00, fn(u64, u64, u64), look;
}
/// The render job has made the frame's view (its projection, where it was before, and now the anti-aliasing's shift): the first thing that
/// is known of a frame, before any of its lists. The view: +0x0C the projection, +0x94 to the right, up, back and where it stands (three
/// numbers each, in the world).
extern "sysv64" fn look(a: u64, context: u64, projection: u64) {
    if let Some(f) = own::look() {
        f(a, context, projection);
    }
    // SAFETY: the engine's view, as its own code has just filled it.
    let v: [f32; 12] = unsafe { rd(projection - 0x0C + 0x94) };
    let c: Rows = std::array::from_fn(|r| [v[r], v[3 + r], -v[6 + r], v[9 + r]]);
    if WHEN.load(Relaxed) > 0 {
        let t = FLIPPED.lock().map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        crate::info!("native: again: {t:.2} ms after the flip the view at {:.3} {:.3} {:.3} ahead {:.4} {:.4} {:.4} right {:.4} {:.4} {:.4}", c[0][3], c[1][3], c[2][3], c[0][2], c[1][2], c[2][2], c[0][0], c[1][0], c[2][0]);
    }
}

/// (`native again when`) When the lists of the next frames come, after the flip before them, and what they bring: the camera, skinned
/// meshes, things that moved.
static WHEN: AtomicU32 = AtomicU32::new(0);
static FLIPPED: Mutex<Option<std::time::Instant>> = Mutex::new(None);
pub fn ended() {
    if WHEN.load(Relaxed) > 0 {
        let now = std::time::Instant::now();
        let last = FLIPPED.lock().replace(now);
        WHEN.fetch_sub(1, Relaxed);
        crate::info!("native: again: a flip, {:.2} ms after the last", last.map_or(0.0, |l| (now - l).as_secs_f64() * 1e3));
    }
}
pub fn came(l: &Tape) {
    if WHEN.load(Relaxed) == 0 {
        return;
    }
    let size = crate::gpu::vk::window::render_size();
    let t = FLIPPED.lock().map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
    let n = |f: &dyn Fn(&Step) -> bool| l.steps.iter().filter(|s| f(s)).count();
    let code = |s: &Step| s.program.map_or(0, |p| p.code);
    let c = camera(std::slice::from_ref(l), size);
    crate::info!(
        "native: again: {t:.2} ms after the flip a list of {} steps: {} skin, {} bring 32 words, a camera {}",
        l.steps.len(),
        n(&|s| code(s) == 0x4333aa8ac0be2cbd),
        n(&|s| code(s) == UPDATE && s.words[2] == 32),
        c.map_or("no".into(), |c| format!("at {:.3} {:.3} {:.3} ahead {:.4} {:.4} {:.4}", c[0][3], c[1][3], c[2][3], c[0][2], c[1][2], c[2][2]))
    );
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
    if what == Some("when") {
        return WHEN.store(4, Release);
    }
    if !matches!(what, Some("check" | "turn")) {
        return crate::warn!("native: again check | again turn RIGHT UP [X Y Z]");
    }
    *MOVED.lock() = std::array::from_fn(|i| n.get(i).copied().unwrap_or(0.0));
    CHECK.store(1, Release);
    KEEP.store(true, Release);
}

/// Whether what comes again of the frames being told is to be kept.
pub fn wanted() -> bool {
    KEEP.load(Relaxed)
}

/// A frame has been handed over: its lists, what of it comes again, and its picture.
pub fn frame(lists: Vec<Tape>, kept: Option<Vec<Kept>>, picture: Option<&Arc<Image>>) {
    if let (Some(k), Some(i), true) = (kept, picture, CHECK.load(Relaxed) > 0) {
        CHECK.fetch_sub(1, AcqRel);
        if let Err(e) = check(&lists, &k, i) {
            crate::error!("native: again: {e}");
        }
        if CHECK.load(Relaxed) == 0 {
            KEEP.store(false, Release);
        }
    }
    core().give_back(lists);
}

/// All that came before is seen by all that comes after: between the pieces of a picture (in the frame itself others lay between them).
fn wall() -> Result<Submission, String> {
    static WALL: Mutex<Option<Submission>> = Mutex::new(None);
    let mut w = WALL.lock();
    if w.is_none() {
        let mut c = core().g.commands_again()?;
        c.buffers(Access::All, Access::All);
        c.barriers();
        *w = Some(c.finish());
    }
    w.as_ref().and_then(|w| w.again()).ok_or_else(|| "a recording can't be submitted again".into())
}

/// The commands of a picture: what it is told, and all that comes again.
fn commands(p: &Picture, kept: &[Kept]) -> Result<Vec<Submission>, String> {
    let mut l = vec![p.bring()?];
    for k in kept {
        l.push(wall()?);
        l.push(match k {
            Kept::Commands(s) => s.again().ok_or("a recording can't be submitted again")?,
            Kept::Anew(f) => {
                let mut c = core().g.commands()?;
                f(&mut c);
                c.finish()
            }
        });
    }
    l.push(wall()?);
    Ok(l)
}

fn check(lists: &[Tape], kept: &[Kept], picture: &Arc<Image>) -> Result<(), String> {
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
    let mut p = Picture::new(size, from, view::moved(&from, [m[2], m[3], m[4]], m[0], m[1]));
    // (Unchanged: nothing is told anew, not even where the camera was before.)
    if m != [0.0; 5] {
        p.gather(lists);
    }
    let l = commands(&p, kept)?;
    let (made, pieces) = (t.elapsed(), l.len());
    let n = g.submit(l, &[], None)?;
    taken("b")?;
    crate::info!("native: again: a frame's camera-dependent part once more, from {from:?} to {:?}, made in {:.2} ms and handed over in {:.2}, {} pieces of data told anew, {pieces} recordings (submission {n})", p.to, made.as_secs_f64() * 1e3, (t.elapsed() - made).as_secs_f64() * 1e3, p.told.len());
    Ok(())
}
