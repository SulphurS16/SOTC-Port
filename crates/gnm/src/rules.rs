//! What a first start makes ready, by rules alone: every program the player's own files hold, each in the forms the engine draws with.
//!
//! Nothing made from the game comes with the port (the owner, 2026-12-26). Until then it carried a list of what its test runs had met, 7,217 pipelines and 3,457 compute programs. What stood in it
//! can be told without it, held against it that day: no pixel program lacks what its vertex program hands over, so a program alone is enough and no pairs have to be known; in which form one is
//! drawn goes by its kind (`Family`); the formats of its buffers go by the place where the engine keeps them (`formats`, right for 2,086 of 2,210), and so does what an image is that the
//! instructions reading it don't tell (`images`).

use shaders::{Class, Shape, Stage};

/// What a program is for, by the name of its file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Family {
    /// One of the engine's own, which every frame needs.
    pub own: bool,
    /// It reads none of the files' textures: it isn't asked which of their levels it would like (`Variant::unasked`), which cost those that read a lot several times their time.
    pub unasked: bool,
    /// Drawn with the static world, whose draws hand it a pointer: in that form first, in the other one too.
    pub world: bool,
    /// For depth alone: another program may stand in for it (`Programs::depth_alone`).
    pub depth: bool,
    /// For what moves, of which only the few that move draw it: after all others.
    pub moving: bool,
}

/// The engine's own that do read files' textures: fur takes its colours from the body's, plants stand by maps of the ground, particles, and some that aren't sure.
const ASKED: [&str; 9] = ["fur", "virtualgeometry", "particle", "cp3particles", "wetitem", "instanceshader", "default", "fragmentshader", "clusterdisplacers"];
/// Materials' programs the static world is drawn with, the first five for depth alone.
const WORLD: [&str; 7] = ["depth", "depthfadeout", "depthfadeoutinvlodfade", "shadow", "shadowfadeout", "gbufferbakedambient", "gbufferdynamicambient"];

/// The folder of one of the engine's own programs, or what a material's is for: `fogapply`, `gbufferbakedambient`; `particles` for all of those.
fn what(path: &str) -> &str {
    let file = path.rsplit('/').next().unwrap_or(path);
    if let Some((_, l)) = path.split_once("enginesupport/shaders/") {
        l.trim_start_matches("_ps4/").split('/').next().unwrap_or("")
    } else if path.contains("particles/") {
        "particles"
    } else {
        file.split(['_', '.']).next().unwrap_or("")
    }
}

/// What a program of that file is.
pub fn family(path: &str) -> Family {
    let (what, own) = (what(path), path.contains("enginesupport/shaders/"));
    let moving = !own && path.rsplit('/').next().is_some_and(|f| f.contains("_motion"));
    let world = if own || moving { None } else { WORLD.iter().position(|w| *w == what) };
    Family { own, unasked: own && !ASKED.iter().any(|a| what.starts_with(a)), world: world.is_some(), depth: world.is_some_and(|w| w < 5), moving }
}

/// Where the engine keeps the descriptions of a vertex's parts (which table, where in it) and the format that stands there; at one place there are two kinds.
const FORMATS: [((u32, u32), u32); 26] = [
    ((0, 12), 0x14004),
    ((0, 28), 0x6f3ac),
    ((0, 44), 0x50fac),
    ((0, 44), 0x67fac),
    ((0, 60), 0x50fac),
    ((0, 76), 0x2f22c),
    ((0, 92), 0x2f22c),
    ((0, 140), 0x48fac),
    ((0, 156), 0x48fac),
    ((0, 172), 0x6f3ac),
    ((0, 188), 0x2f22c),
    ((0, 268), 0x24004),
    ((16, 284), 0x6f3ac),
    ((16, 300), 0x48fac),
    ((16, 316), 0x67fac),
    ((16, 332), 0x6f3ac),
    ((16, 348), 0x6f3ac),
    ((16, 364), 0x67fac),
    ((16, 380), 0x6f3ac),
    ((16, 396), 0x2f22c),
    ((16, 412), 0x2f22c),
    ((16, 428), 0x67fac),
    ((32, 28), 0x6c1ac),
    ((32, 44), 0x24004),
    ((40, 28), 0x6c1ac),
    ((40, 44), 0x24004),
];
/// The sets of formats the buffers of a vertex program will have, by their places (`shaders::Formats::places`): one or two; none where a place isn't known.
pub fn formats(places: &[(u8, u32, u32)]) -> Vec<Vec<u32>> {
    let mut sets = vec![Vec::with_capacity(places.len())];
    for (_, table, at) in places {
        let here: Vec<u32> = FORMATS.iter().filter(|f| f.0 == (*table, *at)).map(|f| f.1).collect();
        if here.is_empty() {
            return vec![];
        }
        // (Only one place has two, so there are never more than two sets.)
        sets = here.iter().flat_map(|f| sets.iter().map(move |s| s.iter().copied().chain([*f]).collect())).collect();
    }
    sets.retain(|s| !s.is_empty());
    sets
}

const F: Class = Class::Float;
const U: Class = Class::Uint;
/// Images that aren't, or now and then aren't, what the instructions that read them suggest: whose they are (`what`), the stage, where their descriptions lie (which table, where in it), what is
/// suggested there, what stands there. (Whole numbers near water and a stand-in of floats elsewhere, a flat stand-in for a volume that isn't loaded, volumes of the fog.)
type Image = (&'static str, Stage, (u32, u32), (Shape, Class), (Shape, Class));
#[rustfmt::skip]
const IMAGES: [Image; 41] = [
    ("particles", Stage::Compute, (24, 2208), (Shape::D2, U), (Shape::D2, F)),
    ("particles", Stage::Compute, (24, 2336), (Shape::D2, U), (Shape::D2, F)),
    ("runtimepbrlighting", Stage::Pixel, (8, 2304), (Shape::D2, F), (Shape::D2, U)),
    ("runtimepbrlighting", Stage::Pixel, (24, 144), (Shape::D2, F), (Shape::D3, F)),
    ("alpha", Stage::Pixel, (40, 176), (Shape::D2, U), (Shape::D3, U)),
    ("alpha", Stage::Pixel, (48, 176), (Shape::D2, U), (Shape::D3, U)),
    ("alpha", Stage::Pixel, (24, 32), (Shape::D3, F), (Shape::D2, F)),
    ("alpha", Stage::Pixel, (24, 64), (Shape::D3, F), (Shape::D2, F)),
    ("alpha", Stage::Vertex, (24, 64), (Shape::D3, F), (Shape::D2, F)),
    ("alpha", Stage::Vertex, (24, 80), (Shape::D3, F), (Shape::D2, F)),
    ("standard", Stage::Pixel, (40, 176), (Shape::D2, U), (Shape::D3, U)),
    ("standard", Stage::Pixel, (48, 176), (Shape::D2, U), (Shape::D3, U)),
    ("decal", Stage::Pixel, (40, 48), (Shape::D2, F), (Shape::D2, U)),
    ("decal", Stage::Pixel, (40, 80), (Shape::D2, F), (Shape::D2, U)),
    ("gbufferbakedambient", Stage::Vertex, (32, 192), (Shape::D3, F), (Shape::D2, F)),
    ("gbufferbakedambient", Stage::Pixel, (24, 208), (Shape::D3, F), (Shape::D2, F)),
    ("gbufferbakedambient", Stage::Pixel, (24, 224), (Shape::D3, F), (Shape::D2, F)),
    ("gbufferdynamicambient", Stage::Vertex, (24, 64), (Shape::D3, F), (Shape::D2, F)),
    ("gbufferdynamicambient", Stage::Vertex, (24, 80), (Shape::D3, F), (Shape::D2, F)),
    ("fogscatter", Stage::Compute, (8, 272), (Shape::D2, F), (Shape::D3, F)),
    ("fogscatter", Stage::Compute, (8, 336), (Shape::D2, U), (Shape::D3, U)),
    ("fogscatter", Stage::Compute, (8, 464), (Shape::D2, F), (Shape::D3, F)),
    ("fogscatter", Stage::Compute, (8, 512), (Shape::D2, F), (Shape::D3, F)),
    ("fogapply", Stage::Pixel, (0, 2432), (Shape::D2, F), (Shape::D3, F)),
    ("fogapply", Stage::Pixel, (0, 2720), (Shape::D3, F), (Shape::D2, F)),
    ("fograymarch", Stage::Compute, (8, 240), (Shape::D3, F), (Shape::D2, F)),
    ("fogmediacull", Stage::Compute, (8, 256), (Shape::D2, F), (Shape::D3, U)),
    ("fogmedia", Stage::Compute, (8, 312), (Shape::D2, F), (Shape::D3, F)),
    ("iblfullscreen", Stage::Compute, (0, 2208), (Shape::D2, U), (Shape::D2, F)),
    ("iblfullscreen", Stage::Compute, (0, 2240), (Shape::D2, U), (Shape::D2, F)),
    ("iblfullscreen", Stage::Compute, (0, 2272), (Shape::D2, U), (Shape::D2, F)),
    ("iblfullscreen", Stage::Compute, (0, 2400), (Shape::D2, U), (Shape::D2, F)),
    ("ssao", Stage::Compute, (0, 2400), (Shape::D2, U), (Shape::D2, F)),
    ("hbao", Stage::Compute, (0, 2240), (Shape::D2, U), (Shape::D2, F)),
    ("temporalaa", Stage::Compute, (0, 2400), (Shape::D2, U), (Shape::D2, F)),
    ("lightresolve", Stage::Pixel, (0, 2240), (Shape::D2, U), (Shape::D2, F)),
    ("lightresolve", Stage::Pixel, (0, 2272), (Shape::D2, U), (Shape::D2, F)),
    ("bloom", Stage::Compute, (0, 2208), (Shape::D2, F), (Shape::D2, U)),
    ("clusterdisplacers", Stage::Compute, (0, 48), (Shape::D2, F), (Shape::D2, U)),
    ("water-simulation", Stage::Compute, (0, 320), (Shape::D2, F), (Shape::D2, U)),
    ("runtimepbrlighting", Stage::Pixel, (24, 112), (Shape::Cube, F), (Shape::CubeArray, F)),
];
/// Which images of a program may be of another kind than its instructions suggest: each by its number and that kind. `sources`: where their descriptions come from (`shaders::Shader`).
pub fn images(path: &str, stage: Stage, sources: &[shaders::Source]) -> Vec<crate::programs::Kind> {
    let what = what(path);
    let l: Vec<&Image> = IMAGES.iter().filter(|i| i.0 == what && i.1 == stage).collect();
    if l.is_empty() {
        return vec![];
    }
    let one = |s: &shaders::Source| l.iter().find(|i| s.place() == Some(i.2) && (s.image.shape, s.image.class) == i.3).map(|i| (s.image.resource, i.4.0, i.4.1));
    sources.iter().filter_map(one).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn programs_by_their_files() {
        let own = family("coredata/enginesupport/shaders/_ps4/fogapply/ps_main_01234567_shipping.csdr");
        assert_eq!((own.own, own.unasked, own.world, own.moving), (true, true, false, false));
        assert!(!family("$/coredata/enginesupport/shaders/_ps4/furplacement/csfurplacement_d18e6f5e_shipping.csdr").unasked);
        let m = |f: &str| family(&format!("materials/!cookedshaders/version57/pbr/590afab1/_ps4/{f}_3715135946_shipping.csdr"));
        assert_eq!((m("gbufferbakedambient").world, m("gbufferbakedambient").depth, m("gbufferbakedambient_motion").world, m("gbufferbakedambient_motion").moving), (true, false, false, true));
        assert!(m("depthfadeoutinvlodfade").depth && m("shadow").depth && !m("alpha").world && !m("decal").own);
        assert_eq!(family("particles/shadow/levels/arena_13/_ps4/desert_cloud/emitter_0_spawn_shipping.csdr"), Family::default());
        assert_eq!(what("coredata/enginesupport/particles/_ps4/default/emitter_0_emit_shipping.csdr"), "particles");
    }

    #[test]
    fn formats_by_their_places() {
        assert_eq!(formats(&[(0, 0, 28), (0, 0, 76)]), [[0x6f3ac, 0x2f22c]]);
        assert_eq!(formats(&[(0, 0, 28), (0, 0, 44)]), [[0x6f3ac, 0x50fac], [0x6f3ac, 0x67fac]]);
        assert!(formats(&[(0, 0, 28), (0, 0, 4)]).is_empty() && formats(&[]).is_empty());
    }
}
