//! Pictures between the engine's own frames (docs/native/PLAN.md, "Above 60 frames"; ENGINE.md, "The camera in a frame's constants").
//!
//! What of a frame depends on where the camera stands is drawn again from the frame's own lists (`gnm::tape::Tape::again`), for moments on
//! the way to the next frame. What goes on with the game's time isn't: the sun's shadow maps, culling, skinning, fur, particles, water,
//! probes, exposure, the menus and the HUD.
//!
//! (After another port, `render::between`, the same studio's engine; and another port's before it: docs/PROVENANCE.md.)

use super::core;
use gnm::gpu::Image;
use gnm::tape::{Again, Begun, Step, Tape, What};
use gnm::textures::Texture;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::*};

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

struct Repeats;
impl Again for Repeats {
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
            (Some(UPDATE), What::Groups(g)) => g[0] == 11 && s.words[2] == 0x2C0,
            (Some(UPDATE), _) => false,
            (Some(BROUGHT_DOWN), What::Groups(g)) => g[0] != g[1],
            _ => true,
        }
    }
}

/// So many frames more are drawn a second time and compared (`native again check`).
static CHECK: AtomicU32 = AtomicU32::new(0);

/// `again check`: the next frame's camera-dependent part once more, unchanged, over the finished frame: `again_a.png` as the frame left the
/// picture, `again_b.png` after. They are to be the same.
pub fn control(line: &str) {
    match line.trim() {
        "check" => CHECK.store(1, Release),
        _ => crate::warn!("native: again check"),
    }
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
    let l = core().build_again(lists, &Repeats);
    let made = t.elapsed();
    let n = core().submit(l, &[], None);
    taken("b")?;
    crate::info!("native: again: a frame's camera-dependent part once more, made in {:.2} ms (submission {n})", made.as_secs_f64() * 1e3);
    Ok(())
}
