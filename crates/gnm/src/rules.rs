//! In which form a program will be drawn that nobody has seen drawn yet, by rules: so that what the port's list doesn't know (`Programs::know`) is prepared as it will be wanted.
//!
//! The list has what test runs met, 7,217 pipelines and 3,457 compute programs of 16,753. The others were made ready in their plainest form until 2026-12-26, which most of them are never drawn
//! in: a first visit to a rare place waited for them all the same. Held against the list that day: no pixel program lacks what its vertex program hands over, so a program alone is enough and no
//! pairs have to be known; in which form one is drawn goes by its kind (`Family`); the formats of its buffers go by the place where the engine keeps them (`formats`, right for 2,086 of 2,210),
//! and so does what an image is that the instructions reading it don't tell (`images`).

use shaders::{Class, Shape, Stage};

/// What a program is for, by the name of its file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Family {
    /// Drawn with the static world, whose draws hand it a pointer.
    pub world: bool,
    /// For depth alone: another program may stand in for it (`Programs::depth_alone`).
    pub depth: bool,
    /// What it is for: the folder of one of the engine's own programs, `particles`, or the kind of a material's (`Image`'s first).
    pub what: &'static str,
    /// A material's of one of the kinds the static world is drawn with, whether it is for what moves or not.
    pub kind: bool,
    /// One of the frame's last steps, drawn at the screen's size while all before them may be smaller (`programs::LAST`).
    pub last: bool,
}

/// In which forms a drawing program may be wanted, by where it takes the caller's few words (`table`, a register): as `programs::Key::record` has them, the likeliest first.
///
/// What stands is drawn with a pointer of the draw's own there, what moves without, and a decal's box is looked at in its pixel program. But 1,124 of 7,196 pipelines met had a program in the other
/// form than its kind suggests (a stone that is loose, one that moves but stands), and of the thirty a tour of the whole land met for the first time on 2026-12-27 fourteen: each would have held the
/// picture up for 40 to 150 ms. So both are prepared.
pub fn forms(f: Family, stage: Stage, table: Option<u8>) -> Vec<u8> {
    use crate::programs::{INSIDE, LAST, LAST_SMALL, NO_RECORD};
    match table {
        _ if stage == Stage::Compute => vec![NO_RECORD],
        _ if f.last && stage == Stage::Pixel => vec![NO_RECORD, LAST, LAST_SMALL],
        Some(r) if f.what == "decal" && stage == Stage::Pixel => vec![r | INSIDE, NO_RECORD, r],
        Some(r) if f.what == "decal" => vec![r, NO_RECORD],
        Some(r) if f.world => vec![r, NO_RECORD],
        Some(r) if f.kind => vec![NO_RECORD, r],
        _ => vec![NO_RECORD],
    }
}

/// The targets of a pixel program that hold another kind of numbers than it hands on (a bit each): the fifth of the water's that write it (all that were met).
pub fn flips(f: Family, targets: u8, whole: u8) -> u8 {
    if f.what == "gbufferbakedambient" && (targets, whole) == (0x1F, 0x1C) { 0x10 } else { 0 }
}

/// The engine's own that draw a frame's last steps (those met so, with an upscaler on).
const LASTS: [&str; 4] = ["distortion", "fullscreenblur", "postprocessing", "particle-translucent"];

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

/// What a program of that file is. (Of what moves, `_motion`, there are programs of their own for the same kinds, drawn without a pointer.)
pub fn family(path: &str) -> Family {
    let (what, own) = (what(path), path.contains("enginesupport/shaders/"));
    let moving = path.rsplit('/').next().is_some_and(|f| f.contains("_motion"));
    let kind = if own { None } else { WORLD.iter().position(|w| *w == what) };
    let world = kind.filter(|_| !moving);
    Family { world: world.is_some(), depth: world.is_some_and(|w| w < 5), what: IMAGES.iter().map(|i| i.0).find(|w| *w == what).unwrap_or(""), kind: kind.is_some(), last: own && LASTS.contains(&what) }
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
const IMAGES: [Image; 46] = [
    ("particles", Stage::Compute, (24, 2208), (Shape::D2, U), (Shape::D2, F)),
    ("particles", Stage::Compute, (24, 2336), (Shape::D2, U), (Shape::D2, F)),
    ("runtimepbrlighting", Stage::Pixel, (8, 2304), (Shape::D2, F), (Shape::D2, U)),
    ("runtimepbrlighting", Stage::Pixel, (24, 144), (Shape::D2, F), (Shape::D3, F)),
    ("runtimepbrlighting", Stage::Pixel, (8, 2208), (Shape::D2, U), (Shape::D2, F)),
    ("runtimepbrlighting", Stage::Pixel, (8, 2240), (Shape::D2, U), (Shape::D2, F)),
    ("runtimepbrlighting", Stage::Pixel, (8, 2272), (Shape::D2, U), (Shape::D2, F)),
    ("runtimepbrlighting", Stage::Pixel, (8, 2304), (Shape::D2, U), (Shape::D2, F)),
    ("runtimepbrlighting", Stage::Pixel, (8, 2400), (Shape::D2, U), (Shape::D2, F)),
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
/// Which images of a program may be of another kind than its instructions suggest, each by its number and that kind, in every mixture that may be met: those that are taken for the same and are the
/// same change together (the maps of the water's waves). `sources`: where their descriptions come from (`shaders::Shader`).
pub fn images(f: Family, stage: Stage, sources: &[shaders::Source]) -> Vec<Vec<crate::programs::Kind>> {
    let l: Vec<&Image> = IMAGES.iter().filter(|i| i.0 == f.what && i.1 == stage).collect();
    let (mut groups, mut of): (Vec<_>, Vec<_>) = Default::default();
    for (s, i) in sources.iter().filter_map(|s| l.iter().find(|i| s.place() == Some(i.2) && (s.image.shape, s.image.class) == i.3).map(|i| (s, i))) {
        let g = groups.iter().position(|g| *g == (i.3, i.4)).unwrap_or_else(|| {
            groups.push((i.3, i.4));
            groups.len() - 1
        });
        of.push((g, (s.image.resource, i.4.0, i.4.1)));
    }
    // (Three at most: no program has more. Each mixture is an edition of its own, and a program has eight.)
    let n = groups.len().min(3);
    (1..1usize << n).map(|m| of.iter().filter(|x| m >> x.0 & 1 != 0).map(|x| x.1).collect()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn programs_by_their_files() {
        let own = family("coredata/enginesupport/shaders/_ps4/fogapply/ps_main_01234567_shipping.csdr");
        assert_eq!((own.what, own.world), ("fogapply", false));
        assert_eq!(family("$/coredata/enginesupport/shaders/_ps4/furplacement/csfurplacement_d18e6f5e_shipping.csdr"), Family::default());
        let m = |f: &str| family(&format!("materials/!cookedshaders/version57/pbr/590afab1/_ps4/{f}_3715135946_shipping.csdr"));
        assert_eq!((m("gbufferbakedambient").world, m("gbufferbakedambient").depth, m("gbufferbakedambient_motion").world), (true, false, false));
        assert!(m("depthfadeoutinvlodfade").depth && m("shadow").depth && !m("alpha").world);
        // In both forms: what stands first with a pointer, what moves first without; others in one, a decal's pixel program in three.
        let f = |w: &str, s: Stage| forms(m(w), s, Some(2));
        assert_eq!((f("gbufferbakedambient", Stage::Pixel), f("gbufferbakedambient_motion", Stage::Vertex)), (vec![2, 0xFF], vec![0xFF, 2]));
        assert_eq!((f("alpha", Stage::Pixel), f("decal", Stage::Pixel), f("decal", Stage::Vertex)), (vec![0xFF], vec![0x22, 0xFF, 2], vec![2, 0xFF]));
        assert_eq!((forms(m("depth"), Stage::Pixel, None), forms(own, Stage::Pixel, Some(0))), (vec![0xFF], vec![0xFF]));
        let end = family("coredata/enginesupport/shaders/_ps4/postprocessing/ps_main_01234567_shipping.csdr");
        assert_eq!((forms(end, Stage::Pixel, Some(0)), forms(end, Stage::Vertex, Some(0))), (vec![0xFF, 0xFE, 0xFD], vec![0xFF]));
        assert_eq!((flips(m("gbufferbakedambient"), 0x1F, 0x1C), flips(m("gbufferbakedambient"), 0x7F, 0x6F), flips(m("standard"), 0x1F, 0x1C)), (0x10, 0, 0));
        assert_eq!(family("particles/shadow/levels/arena_13/_ps4/desert_cloud/emitter_0_spawn_shipping.csdr").what, "particles");
        assert_eq!(what("coredata/enginesupport/particles/_ps4/default/emitter_0_emit_shipping.csdr"), "particles");
    }

    #[test]
    fn formats_by_their_places() {
        assert_eq!(formats(&[(0, 0, 28), (0, 0, 76)]), [[0x6f3ac, 0x2f22c]]);
        assert_eq!(formats(&[(0, 0, 28), (0, 0, 44)]), [[0x6f3ac, 0x50fac], [0x6f3ac, 0x67fac]]);
        assert!(formats(&[(0, 0, 28), (0, 0, 4)]).is_empty() && formats(&[]).is_empty());
    }
}
