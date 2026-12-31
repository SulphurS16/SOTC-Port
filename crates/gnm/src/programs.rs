//! Programs and pipelines: each program translated once, as soon as the game loads it; compute pipelines made then too. A draw's
//! pipeline is joined from parts where the card can (`Caps::parts`): each vertex and pixel program's part is made with it, ahead,
//! and joining them at the first draw takes a fraction of a millisecond. Elsewhere the whole pipeline is made then.

use gpu::{Blend, Format, Gpu, Module, Part, Pipeline, PipelineDesc, Topology};
use parking_lot::{Condvar, Mutex, RwLock};
use shaders::{Class, Look, Options, Shader, Shape, Stage, Variant};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};

const SHAPES: [Shape; 7] = [Shape::D1, Shape::D2, Shape::D3, Shape::Cube, Shape::D1Array, Shape::D2Array, Shape::CubeArray];
const CLASSES: [Class; 3] = [Class::Float, Class::Int, Class::Uint];

/// An image of a program's that isn't what the instructions that read it suggest: its number, its shape, its kind of numbers.
pub type Kind = (u32, Shape, Class);

/// A program made for the kinds its images have. What an image is stands in its description alone, in tables the game fills while
/// it runs; the instructions only suggest it.
#[derive(Default)]
struct Edition {
    images: Vec<Kind>,
    /// It notes how far each thing it moves went (`shaders::Variant::moves`).
    moves: bool,
    module: OnceLock<Option<Module>>,
    compute: OnceLock<Option<Pipeline>>,
    /// The one that does many dispatches at once (`Programs::many`), and whether it was asked for.
    many: OnceLock<Option<Pipeline>>,
    many_asked: std::sync::atomic::AtomicBool,
}
/// How many editions of one program there may be.
const EDITIONS: usize = 8;
/// When draws have changed a program's edition so often, each draw takes the one its own images want.
const VARIED: u32 = 3;
/// All of a program's images were met (`Program::met`).
const ALL_MET: u64 = 1 << 63;

pub struct Program {
    pub hash: u64,
    /// The hash of its code alone, which its name shows.
    pub code: u64,
    pub name: String,
    /// What it is for, by its file's name.
    family: crate::rules::Family,
    pub source: shaders::Program,
    shader: OnceLock<Option<Shader>>,
    /// How many words its translation has (`shader` has none of them).
    size: AtomicUsize,
    /// The user register an indirect draw's first instance goes into (vertex programs).
    pub instance_register: Option<u8>,
    /// User registers in use.
    pub registers: u32,
    /// The program as its instructions suggest its images, and every other way they were met.
    first: Edition,
    others: RwLock<Vec<&'static Edition>>,
    /// The edition draws take (0: the first), and how often that changed.
    edition: AtomicU8,
    changes: AtomicU32,
    /// At how many draws more its images are looked at; 0: settled, from then on they are looked at now and then.
    looks: AtomicU32,
    /// Its images met so far, a bit for each of `Shader::sources`, and `ALL_MET`.
    met: AtomicU64,
    /// Another kind of numbers met in one frame, as a sum, and which frame that was (`Programs::settle`).
    doubt: AtomicU64,
    /// Its compute pipelines dispatches wanted (`Programs::want`): a bit for each edition.
    wanted: AtomicU8,
    /// It has been dispatched in this run (`Programs::dispatched`).
    pub seen: std::sync::atomic::AtomicBool,
    /// Whether it moves things the way the game's programs do (`Program::moves`).
    moves: OnceLock<Option<shaders::Movers>>,
    /// A pixel program's outputs (`outputs`).
    outputs: OnceLock<u32>,
    /// Who draws in its place where nothing but the depth counts (`Programs::depth_alone`); a pixel program: whether it does nothing there.
    stand: OnceLock<Option<&'static Stand>>,
    idle: OnceLock<bool>,
    /// A vertex program's sets of formats met so far (`Programs::formats`): a hash of the words above the set's number; 0 where there is none yet.
    sets: [std::sync::atomic::AtomicU64; SETS],
}
/// So many sets of formats a vertex program has pipelines of its own for; with others it reads the formats while running. (Nearly all have one or two.)
const SETS: usize = 8;

impl Program {
    /// The sets of formats a vertex program's buffers were met with so far.
    fn known_sets(&self) -> Vec<u16> {
        self.sets.iter().map(|x| x.load(Acquire)).take_while(|x| *x != 0).map(|x| x as u16).filter(|_| FORMATS.load(Relaxed)).collect()
    }
    /// A pixel program's outputs as its translation declares them: a bit for each colour target it exports to and whose format
    /// isn't none (`SPI_SHADER_COL_FORMAT`), and from bit 8 what its export of depth carries (depth, stencil, mask...). Pipelines
    /// in one set of those the card changes between must have the same (`generated`).
    pub fn outputs(&self) -> u32 {
        *self.outputs.get_or_init(|| {
            if self.source.stage != shaders::Stage::Pixel {
                return 0;
            }
            let col = self.source.registers.get(5).copied().unwrap_or(0);
            let Ok(l) = gcn::decode_program(&self.source.code) else { return u32::MAX };
            let mut o = 0u32;
            for i in l.iter().filter(|i| i.enc == gcn::Enc::Exp) {
                let t = i.exp_target() as u32;
                if t < 8 && (col >> (4 * t)) & 15 != 0 {
                    o |= 1 << t;
                }
                if t == 8 {
                    o |= (i.exp_en() as u32 & 15) << 8;
                }
            }
            o
        })
    }
    /// Whether it moves things the way the game's programs do (`shaders::Program::moves`), looked for once.
    pub fn moves(&self, m: &shaders::Moves) -> Option<shaders::Movers> {
        *self.moves.get_or_init(|| self.source.moves(m))
    }
    /// All its images were met, or looked for often enough: what a draw was worked out with holds until `Programs::changed`.
    #[inline]
    pub fn settled(&self) -> bool {
        self.looks.load(Relaxed) == 0
    }
    /// The edition for draws that don't look for themselves.
    #[inline]
    pub fn edition(&self) -> u8 {
        self.edition.load(Relaxed)
    }
    /// Whether a draw's images are to be looked at: until they were all met, at every draw where they vary, and now and then ever
    /// after, more often where some were never met. `turn`: a number that goes up with draws and frames.
    #[inline]
    pub fn asks(&self, turn: u32) -> bool {
        self.looks.load(Relaxed) > 0 || self.changes.load(Relaxed) >= VARIED || turn & (if self.met.load(Relaxed) & ALL_MET != 0 { 255 } else { 15 }) == 0
    }
    fn of(&self, edition: u8) -> &Edition {
        if edition == 0 { &self.first } else { self.others.read()[edition as usize - 1] }
    }
    /// What isn't as the instructions suggest in an edition's images.
    pub fn images(&self, edition: u8) -> &[Kind] {
        &self.of(edition).images
    }
    /// The number of the edition for such images, a new one if there is none yet. None: there is no room for more.
    fn edition_with(&self, images: &[Kind], moves: bool) -> Option<u8> {
        let at = |l: &[&'static Edition]| if images.is_empty() && !moves { Some(0) } else { l.iter().position(|e| e.images == images && e.moves == moves).map(|i| i as u8 + 1) };
        let known = at(&self.others.read());
        known.or_else(|| {
            let mut l = self.others.write();
            at(&l).or_else(|| {
                (l.len() + 1 < EDITIONS).then(|| {
                    l.push(Box::leak(Box::new(Edition { images: images.to_vec(), moves, ..Default::default() })));
                    l.len() as u8
                })
            })
        })
    }
}

/// A vertex program that stands in for all that place their vertices in the same way, where nothing but the depth counts: the game's materials bring a program
/// of their own for every pass that draws depth alone, 833 of the static world's met until 2026-12-24, and those do twenty different things
/// (`shaders::sameness`). Each change of pipeline costs the card more than such a draw.
pub struct Stand {
    pub program: &'static Program,
    /// Its buffers' formats: only those the position needs.
    formats: shaders::Formats,
    /// Its sets of formats, as `Program::sets`; kept for later runs under the number of what it does, whichever program stands in then.
    sets: [AtomicU64; SETS],
    number: u64,
    /// What it does to a corner, as a number (`shaders::sameness`).
    pub position: u64,
}
/// Stand-ins drawn with (`native alone 0|1`, `SOTC_ALONE=0`).
pub static ALONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// Such draws without any pixel program instead of ours that does nothing (`native alone bare`; a trial).
pub static BARE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How many draws a program's images are looked at for in a row, when some of its descriptions are empty at first.
const LOOKS: u32 = 64;

/// What a draw's pipeline depends on.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Key {
    /// The programs, by where they lie (they live as long as the port runs); 0: no pixel program.
    pub vertex: usize,
    pub pixel: usize,
    pub blend: [u32; 8],
    /// Four bits of channels for each target.
    pub mask: u32,
    pub colors: [Format; 8],
    pub depth: Format,
    pub topology: Topology,
    pub lines: bool,
    /// Which editions of the programs (`Program::edition`): the vertex program's, the pixel program's.
    pub editions: [u8; 2],
    /// Programs with probes in them take the place of the vertex program (bit 0), the pixel program (bit 1); above them which probe it is: `watch`.
    pub probed: u8,
    /// Draws whose arguments and own pointers the card wrote: the register each program has that pointer in (`NO_RECORD`: it
    /// takes none).
    pub record: [u8; 2],
    /// The formats the vertex program's buffers have, by the number of their set (`Programs::formats`); 0: it reads them while running.
    pub formats: u16,
    /// Nothing but the depth counts: of the vertex program only what the position needs, and a pixel program of ours that does nothing (`Programs::depth_alone`).
    pub alone: bool,
}
pub const NO_RECORD: u8 = 0xFF;
/// In the place of a pixel program's register for a draw's own pointer (it takes none then): the draw is one of the frame's last, into
/// a target of the screen's size while the picture is drawn smaller (`shaders::Variant::last`), and gets the large picture where it
/// looks at the one drawn (`LAST`), or that one as it is.
pub const LAST: u8 = 0xFE;
pub const LAST_SMALL: u8 = 0xFD;
/// Beside a pixel program's register: it is a decal's, which leaves out what is outside its box itself (`shaders::Variant::inside`).
pub const INSIDE: u8 = 0x20;

/// A pipeline an earlier run made, by its programs' hashes: the store from which the next runs make them before any draw needs
/// them (`Programs::keep_pipelines`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Kept {
    vertex: u64,
    pixel: u64,
    blend: [u32; 8],
    mask: u32,
    colors: [u8; 8],
    depth: u8,
    topology: u8,
    lines: bool,
    record: [u8; 2],
    alone: bool,
}

impl Kept {
    /// For the log.
    fn said(&self) -> String {
        format!(
            "{} targets {:?} depth {} blend {:x?} mask {:x} topology {}{}{}, pointers {:?}",
            if self.pixel == 0 { "no pixel program," } else { "" },
            self.colors,
            self.depth,
            self.blend.iter().take_while(|b| **b != 0).collect::<Vec<_>>(),
            self.mask,
            self.topology,
            if self.lines { ", lines" } else { "" },
            if self.alone { ", by a stand-in" } else { "" },
            self.record
        )
    }
    /// A number for it, the same in every session.
    fn number(&self) -> u64 {
        let h = fnv(0xcbf2_9ce4_8422_2325, &[self.vertex as u32, (self.vertex >> 32) as u32, self.pixel as u32, (self.pixel >> 32) as u32, self.mask, self.depth as u32 | (self.topology as u32) << 8 | (self.lines as u32) << 16 | (self.alone as u32) << 17, self.record[0] as u32 | (self.record[1] as u32) << 8]);
        fnv(fnv(h, &self.blend), &self.colors.map(|c| c as u32))
    }
}

#[derive(Default)]
struct Store {
    /// By the hash of each of their programs.
    by_program: HashMap<u64, Vec<Kept>>,
    known: HashSet<Kept>,
    file: Option<std::fs::File>,
}

fn topology(n: u8) -> Topology {
    [Topology::Points, Topology::Lines, Topology::LineStrip, Topology::Triangles, Topology::TriangleStrip, Topology::TriangleFan][(n as usize).min(5)]
}

/// A draw's pipeline, made by a helper thread or by whoever needs it first (`Planned::get`). What the game's threads record names
/// the slot; only the frame builder needs the pipeline itself.
pub struct Planned {
    key: Key,
    made: OnceLock<Option<Pipeline>>,
    /// Who draws in its place for the whole session (`Planned::instead`).
    instead: OnceLock<Option<&'static Planned>>,
    /// A draw has named it (not only the store of earlier runs).
    drawn: std::sync::atomic::AtomicBool,
    /// When one did last, in seconds since the start (`Programs::tick`).
    last: AtomicU32,
}
/// What was drawn and dispatched in the last minutes of the last session: a start has those ready, the others rest (`Programs::rests`).
#[derive(Default)]
struct Recent {
    drawn: HashSet<u64>,
    dispatched: HashSet<u64>,
    /// What any start draws and dispatches in its first minutes, by the list the port carries (`know_first`): made before all else.
    first: HashSet<u64>,
    /// What was drawn in this session's first two minutes.
    early: HashSet<u64>,
    file: Option<std::path::PathBuf>,
    /// What was written last: how many of each.
    written: (usize, usize),
}

impl Recent {
    fn dispatches_soon(&self, h: u64) -> bool {
        self.dispatched.contains(&h) || self.first.contains(&h)
    }
}

impl Planned {
    /// What it holds apart from its programs (which pipelines may change places on the card, `VK_EXT_device_generated_commands`
    /// asks the rest to be the same), as a number.
    pub fn state(&self) -> u64 {
        let k = &self.key;
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        let mut add = |v: u64| h = (h ^ v).wrapping_mul(0x100_0000_01B3).rotate_left(23);
        k.blend.iter().for_each(|b| add(*b as u64));
        add(k.mask as u64);
        k.colors.iter().for_each(|f| add(f.0 as u64));
        add(k.depth.0 as u64);
        add(k.topology as u64);
        add(k.lines as u64);
        add((k.pixel != 0) as u64);
        // SAFETY: programs live as long as the port runs.
        add(unsafe { (k.pixel as *const Program).as_ref() }.map_or(0, |p| p.outputs()) as u64);
        h
    }
    pub(crate) fn key(&self) -> Key {
        self.key
    }
    /// Whether it is made: nobody would wait for it.
    #[inline]
    pub fn there(&self) -> bool {
        self.made.get().is_some_and(|x| x.is_some())
    }
    /// Whether it has a pixel program.
    pub fn has_pixel(&self) -> bool {
        self.key.pixel != 0
    }
    /// Its programs (diagnostics): the vertex program's code hash, and the pixel program's with its `DB_SHADER_CONTROL`
    /// (bit 0 depth exported, bit 6 fragments may be killed).
    pub fn programs(&self) -> (u64, Option<(u64, u32)>) {
        // SAFETY: programs live as long as the port runs (`Key`).
        let (v, p) = unsafe { ((self.key.vertex as *const Program).as_ref(), (self.key.pixel as *const Program).as_ref()) };
        (v.map_or(0, |v| v.code), p.map(|p| (p.code, p.source.registers.get(10).copied().unwrap_or(0))))
    }
    /// Its programs' names, for labels.
    pub fn title(&self) -> String {
        // SAFETY: programs live as long as the port runs (`Key`).
        let name = |a: usize| if a == 0 { "none".to_string() } else { unsafe { &*(a as *const Program) }.name.replace("a program ", "") };
        format!("draw {} / {}", name(self.key.vertex), name(self.key.pixel))
    }
    /// The pipeline, made now if nobody has begun it; None: it can't be made.
    pub fn get(&self, p: &Programs) -> Option<&Pipeline> {
        if let Some(x) = self.made.get() {
            return x.as_ref();
        }
        if let Some(s) = self.instead(p) {
            return s.get(p);
        }
        let t = std::time::Instant::now();
        URGENT.fetch_add(1, Relaxed);
        let r = self.made.get_or_init(|| p.make(&self.key).map_err(|e| gpu::say(2, &e)).ok()).as_ref();
        URGENT.fetch_sub(1, Relaxed);
        p.note(t, || self.title());
        r
    }
    /// A mesh in a layout nobody has met (`Programs::formats`): its vertex program isn't there for just these formats, but the one that reads them while running is, prepared with all others. That one draws,
    /// and for the whole session. The other is made at the next start, by when the layout is known: until 2026-12-27 a helper compiled it right away, and NVIDIA's driver kept whoever wanted the prepared
    /// one waiting meanwhile, 15 to 65 ms (two of the same program).
    fn instead(&self, p: &Programs) -> Option<&'static Planned> {
        if self.key.formats == 0 {
            return None;
        }
        *self.instead.get_or_init(|| {
            if p.front_there(&self.key) || p.front_kept(&self.key) {
                return None;
            }
            let plain = Key { formats: 0, ..self.key };
            (p.front_there(&plain) || p.front_kept(&plain)).then(|| {
                p.plain.fetch_add(1, Relaxed);
                p.plan(&plain, false)
            })
        })
    }
}

pub struct Programs {
    g: &'static Gpu,
    options: Options,
    by_hash: Mutex<HashMap<u64, &'static Program>>,
    pipelines: RwLock<HashMap<Key, &'static Planned>>,
    /// Pipelines draws named, for the helpers to make before anything else.
    slots: Mutex<VecDeque<&'static Planned>>,
    /// Pipelines of earlier runs (the store), made when nothing else is to be done: in one line with the draws' own, a frame waited
    /// behind thousands of them (20 s when the world first showed, 2026-12-20). Made before the programs' parts instead, the game
    /// stood still for 20 s again (run 20261221-024623); last, the opening's frames wait for a few hundred pipelines.
    later: Mutex<VecDeque<&'static Planned>>,
    store: Mutex<Store>,
    /// Variants of programs for counted draws to make ahead: the program, the register of the draw's own pointer, whether it is
    /// a pixel program, the set of formats of a vertex program's buffers, whether it stands in where only depth counts.
    ahead: Mutex<VecDeque<(&'static Program, u8, bool, u16, bool)>>,
    /// Programs for a special use: pixel programs joined with a vertex program that lacks some of their inputs, or with targets
    /// of another kind, and those for draws of the card's own making (program, inputs, targets, images, register).
    variants: Mutex<HashMap<(usize, u32, u8, u8, u8), &'static Option<Module>>>,
    queue: Mutex<VecDeque<&'static Program>>,
    /// Compute programs the game has loaded, made before the store's pipelines and the other programs' parts, the largest first: a
    /// dispatch whose pipeline isn't made waits for it while the frame stands still (one took NVIDIA 23 s, 2026-12-22), and behind
    /// the store's thousands of pipelines at a start whose caches the driver had let go they came too late.
    computes: Mutex<Vec<&'static Program>>,
    /// Compute programs earlier runs dispatched (`keep_computes`), made right after the pipelines draws name, in the order they were
    /// first dispatched (the order a frame's dispatches will want them in): at a start whose driver cache is empty the frame waits
    /// for each one its dispatches need, and the world stood still 30 s and more while one of the game's workers made them one after
    /// another (2026-12-22). With their place in the file; by their hash, that place; the file that keeps them.
    kept_computes: Mutex<Vec<(usize, &'static Program)>>,
    dispatched: Mutex<(HashMap<u64, usize>, Option<std::fs::File>)>,
    /// How many compute programs that file named at the start (and the list the port carries).
    listed: AtomicUsize,
    /// How many pipelines were known when the list the port carries had been read (`know`; 0: it wasn't).
    carried: AtomicUsize,
    /// Programs that read no files' textures, by their code: they aren't asked which levels they would like (`shaders::Variant::unasked`).
    unasked: RwLock<HashSet<u64>>,
    /// Programs that no list names are made ready too, after all that is known to be wanted: most of the game's 16,750, few of which it ever draws with. Without, they are made
    /// when they are first needed. (NVIDIA's driver keeps some 170 KB of the PC's memory for each, 2 GB in all, and their code on the card: examples/drivermem.rs, 2026-12-24.)
    pub everything: std::sync::atomic::AtomicBool,
    /// What is known to be needed is compiled ahead all the same, but stays on the disk until something is drawn with it, there in half a millisecond then: the driver keeps some 300 KB of the
    /// PC's memory for every pair of programs it has, 2 GB for all that is known (2026-12-26). (The way of other ports.)
    pub rests: std::sync::atomic::AtomicBool,
    /// So many pipelines are held ready at most, as the PC's memory allows; the others rest.
    pub most: AtomicUsize,
    recent: Mutex<Recent>,
    /// Seconds since the start.
    now: AtomicU32,
    /// Pipelines from the store a helper is making (`Left::pipelines`).
    storing: AtomicUsize,
    /// Compute programs whose pipelines dispatches wait for (`want`): made before anything else, the largest first. (A first start's
    /// world stood still 30 s while one of the game's workers made those of its dispatches one after another, 2026-12-22.)
    wanted: Mutex<Vec<(&'static Program, u8)>>,
    /// Compute programs' editions to be made for many dispatches at once, once nothing is waited for.
    manies: Mutex<VecDeque<(&'static Program, u8)>>,
    /// Steps that went to the card together with others, and as how many dispatches.
    pub merged: [AtomicUsize; 2],
    more: Condvar,
    /// What earlier runs learned of programs' images, by their hash (`Program::images`); and the file that remembers. A start begins
    /// with it, and looks again all the same.
    /// (Each way they were met once, the last one first: near water the effects of water read a picture of whole numbers where the engine puts a stand-in of floats elsewhere.)
    known: RwLock<(HashMap<u64, Vec<Vec<Kind>>>, Option<std::path::PathBuf>)>,
    /// Programs' other editions, made when all else is: a program that changes from one to the other in play found the second not made yet, and the frame waited for a dozen of them at once.
    alternates: Mutex<Vec<(&'static Program, u8)>>,
    /// Goes up when a settled program's edition changes: what was worked out with it is worked out anew.
    pub changed: AtomicU32,
    /// Sets of formats vertex programs' buffers have (`formats`).
    sets: RwLock<Sets>,
    /// Vertex programs by what places their vertices (`depth_alone`).
    stands: Mutex<HashMap<u64, &'static Stand>>,
    /// Our pixel program that does nothing.
    idle: OnceLock<Option<Module>>,
    /// Pipelines made while something waited for them, and the time that took (us).
    pub waited: (AtomicUsize, AtomicU64),
    pub made: AtomicUsize,
    /// How often a draw took the pipeline for any formats because the one for its own wasn't there yet.
    pub plain: AtomicUsize,
    /// Parts of pipelines by module, kind (`PIXEL_PART`, `FRONT_PART`, `LINES_PART`), set of formats and the stage behind the vertex program (0: none), by topology, by targets and blending.
    parts: RwLock<HashMap<(usize, u8, u16, u64), Arc<Part>>>,
    /// The stages that hand a triangle's corners on (`shaders::Corners`), by what the pixel program reads and the vertex program hands on.
    corners: Mutex<HashMap<(shaders::Corners, u32, bool), &'static gpu::Between>>,
    inputs: Mutex<HashMap<Topology, Arc<Part>>>,
    outputs: Mutex<HashMap<([Format; 9], [Blend; 8]), Arc<Part>>>,
    /// The part for draws without a pixel program.
    no_pixel: OnceLock<Option<Arc<Part>>>,
    /// Pipelines joined from parts, and the microseconds that took; parts made while a draw waited.
    pub joined: (AtomicUsize, AtomicU64),
    pub parts_waited: AtomicUsize,
    /// Microseconds spent making pipelines: translating and finding modules, making parts; variants translated, and their
    /// microseconds.
    pub spent: [AtomicU64; 7],
    /// Translations kept between runs.
    pub translations: OnceLock<crate::translations::Translations>,
}

/// Vertex programs made for the formats their buffers really have (`Programs::formats`); off: they read them while running, as before 2026-12-24
/// (`native formats 0|1`, `SOTC_FORMATS=0`).
pub static FORMATS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// The sets of formats met, by number (from 1) and by their words; what is known of programs by their hash, from earlier runs and the list the port
/// carries; the file that remembers.
#[derive(Default)]
struct Sets {
    all: Vec<&'static [u32]>,
    by: HashMap<&'static [u32], u16>,
    known: HashMap<u64, Vec<Vec<u32>>>,
    /// Those known before this session: what draws while everything is prepared (the title's world) tells of a program's layouts only by chance.
    before: HashSet<u64>,
    file: Option<std::fs::File>,
}

impl Sets {
    /// A hash with its lowest 16 bits free, never 0.
    #[inline]
    fn hash(w: &[u32]) -> u64 {
        let h = w.iter().fold(0x9E37_79B9_7F4A_7C15u64, |h, w| {
            let h = (h ^ *w as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
            h ^ h >> 32
        });
        (h | 1 << 63) & !0xFFFF
    }
    /// Lines of a program's hash and its formats.
    fn read(&mut self, text: &str) {
        for l in text.lines() {
            let mut w = l.split_whitespace();
            let Some(h) = w.next().and_then(|h| u64::from_str_radix(h, 16).ok()) else { continue };
            let Ok(f) = w.map(|x| u32::from_str_radix(x, 16)).collect::<Result<Vec<_>, _>>() else { continue };
            self.before.insert(h);
            let k = self.known.entry(h).or_default();
            if !f.is_empty() && f.len() <= shaders::MOST_FORMATS && k.len() < SETS && !k.contains(&f) {
                k.push(f);
            }
        }
    }
    fn keep(&mut self, h: u64, w: &[u32]) {
        let k = self.known.entry(h).or_default();
        if k.iter().any(|x| x == w) {
            return;
        }
        k.push(w.to_vec());
        if let Some(f) = self.file.as_mut() {
            let l = format!("{h:016x} {}\n", w.iter().map(|x| format!("{x:x}")).collect::<Vec<_>>().join(" "));
            let _ = std::io::Write::write_all(f, l.as_bytes());
        }
    }
}

/// (In the place of the inputs a pixel program misses, `Programs::variant`.)
const POSITION: u32 = u32::MAX;
/// No draw's.
/// Says that a program can't be translated: an error, but for the three that count in the console's global data share. They belong to its makers' tools, the game never uses them, and
/// a first start only comes past them because it has all programs made ahead.
fn untranslated(name: &str, why: &str) {
    if why.contains("global data share") {
        gpu::say(0, &format!("{name}: left out, a tool's own ({why})"));
    } else {
        gpu::say(2, &format!("{name}: not translated: {why}"));
    }
}

pub(crate) const NO_KEY: Key = Key { vertex: 0, pixel: 0, blend: [0; 8], mask: 0, colors: [Format::NONE; 8], depth: Format::NONE, topology: Topology::Triangles, lines: false, editions: [0; 2], probed: 0, record: [NO_RECORD; 2], formats: 0, alone: false };

const PIXEL_PART: u8 = 0;
const FRONT_PART: u8 = 1;
const LINES_PART: u8 = 2;

/// Everything was prepared on this PC: whatever is compiled all the same is said, and by whom it was wanted, so that a run says what the preparing misses.
pub static WHOLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `f` makes something that should be there.
fn told<T>(what: impl FnOnce() -> String, f: impl FnOnce() -> T) -> T {
    if !WHOLE.load(Relaxed) {
        return f();
    }
    let (before, t) = (gpu::compiled_here(), std::time::Instant::now());
    let r = f();
    static SAID: AtomicU32 = AtomicU32::new(0);
    if gpu::compiled_here() != before && SAID.fetch_add(1, Relaxed) < 600 {
        gpu::say(1, &format!("compiled after preparing, {} ms: {}", t.elapsed().as_millis(), what()));
    }
    r
}
/// The program ends (`Programs::end`).
static ENDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Nobody plays (`--prepare`): the helpers may have more of the processor. (Before the first of them starts.)
pub static NOBODY_PLAYS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The second time through what play is known to need (`Programs::through`): made from what is kept, and let go.
static AGAIN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Threads waiting for a pipeline being made: while there are any, the helpers run at an ordinary priority (below it otherwise, so
/// that they don't hold the game up). On a processor other programs kept busy the helpers got next to no time while a first start's
/// world stood still, waiting for what they were to make (2026-12-22).
static URGENT: AtomicUsize = AtomicUsize::new(0);

/// What the helpers have still to make (`Programs::computes_left`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Left {
    /// Compute programs the list of earlier runs named at the start (0: none, as at a very first start).
    pub listed: usize,
    /// Compute programs loaded that earlier runs dispatched, or that a dispatch waits for.
    pub kept: usize,
    /// The other compute programs loaded.
    pub computes: usize,
    /// Pipelines known from earlier runs or the port's own list whose programs are loaded.
    pub pipelines: usize,
    /// The other programs in line: translations and parts.
    pub others: usize,
}

/// Compute programs a helper has taken from its lines and is making (`Programs::computes_left`): those earlier runs dispatched or a
/// dispatch waits for, the others, and other editions of known ones.
static COMPUTING: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// The one of them all.
static ALL: OnceLock<&'static Programs> = OnceLock::new();

/// When the first program was loaded; how many helpers are at work; how many programs there were when all being ready was last
/// told (`Programs::ready`).
static FIRST: OnceLock<std::time::Instant> = OnceLock::new();
static BUSY: AtomicUsize = AtomicUsize::new(0);
static TOLD_AT: AtomicUsize = AtomicUsize::new(0);

fn fnv(h: u64, w: &[u32]) -> u64 {
    w.iter().fold(h, |h, w| (h ^ *w as u64).wrapping_mul(0x100_0000_01b3).rotate_left(23))
}

impl Programs {
    /// `heat`: programs say which of the game's buffers they read.
    pub fn new(g: &'static Gpu, heat: bool) -> &'static Programs {
        let c = &g.caps;
        let options = Options {
            barycentric: c.barycentric,
            corner_stage: c.corner_stage,
            subgroup_size: if (c.lanes.0..=c.lanes.1).contains(&32) { 32 } else { c.usual_lanes },
            max_reconverge: c.reconverge,
            quads: c.quads,
            denorm_flush32: c.flush_denormals,
            keep_nan: c.keeps_nan,
            group_memory: c.group_memory,
            guard: !std::env::var("SOTC_NATIVE_GUARD").is_ok_and(|v| v == "0"),
            formats_called_from: shaders::formats_called_from(),
            // (`SOTC_WAVE_VOTES=1`: wave mode as before 2026-12-23, to compare.)
            wishes: crate::wishes::asked(g),
            heat,
            wave_votes: std::env::var("SOTC_WAVE_VOTES").is_ok_and(|v| v == "1"),
        };
        let p: &'static Programs = Box::leak(Box::new(Programs {
            g,
            options,
            by_hash: Mutex::default(),
            pipelines: RwLock::default(),
            slots: Mutex::default(),
            later: Mutex::default(),
            store: Mutex::default(),
            ahead: Mutex::default(),
            variants: Mutex::default(),
            queue: Mutex::default(),
            computes: Mutex::default(),
            kept_computes: Mutex::default(),
            dispatched: Mutex::default(),
            listed: AtomicUsize::new(0),
            carried: AtomicUsize::new(0),
            unasked: RwLock::default(),
            everything: std::sync::atomic::AtomicBool::new(true),
            rests: std::sync::atomic::AtomicBool::new(false),
            most: AtomicUsize::new(usize::MAX),
            recent: Mutex::default(),
            now: AtomicU32::new(0),
            storing: AtomicUsize::new(0),
            wanted: Mutex::default(),
            manies: Mutex::default(),
            merged: Default::default(),
            more: Condvar::new(),
            known: RwLock::default(),
            alternates: Mutex::default(),
            changed: AtomicU32::new(0),
            sets: RwLock::default(),
            stands: Mutex::default(),
            idle: OnceLock::new(),
            waited: Default::default(),
            made: AtomicUsize::new(0),
            plain: AtomicUsize::new(0),
            parts: RwLock::default(),
            corners: Mutex::default(),
            inputs: Mutex::default(),
            outputs: Mutex::default(),
            no_pixel: OnceLock::new(),
            joined: Default::default(),
            parts_waited: AtomicUsize::new(0),
            spent: Default::default(),
            translations: OnceLock::new(),
        }));
        ALL.set(p).ok();
        let n = std::thread::available_parallelism().map_or(4, |n| n.get());
        // (`GNM_HELPERS=N`: so many, to try. In play a quarter of the processor stays the game's. While everything is prepared a third stays free for whatever else the player does, and the rest works
        // below everybody's priority: a player's wish of 2026-12-30, whose PC was no use for minutes. Until then as many as the processor has. It takes less memory, too.)
        let (usual, most) = if NOBODY_PLAYS.load(Relaxed) { (n - (n / 3).max(1).min(n - 1), 24) } else { (n * 3 / 4, 16) };
        let helpers = std::env::var("GNM_HELPERS").ok().and_then(|v| v.parse().ok()).unwrap_or(usual).clamp(1, most);
        BUSY.store(helpers, Relaxed);
        for i in 0..helpers {
            std::thread::Builder::new()
                .name(format!("programs {i}"))
                .stack_size(16 << 20)
                .spawn(move || {
                    if let Some(f) = crate::crew::STARTED.get() {
                        f(&format!("programs {i}"));
                    }
                    p.helper()
                })
                .ok();
        }
        p
    }

    /// The programs of a file the game loads, in order. (`path`: the file's name, as far as it is known.)
    pub fn load(&self, path: &str, file: &[u8]) -> Vec<Option<&'static Program>> {
        FIRST.get_or_init(std::time::Instant::now);
        let (name, family) = ("a program", crate::rules::family(path));
        shaders::Program::all(file)
            .into_iter()
            .map(|p| {
                let mut source = match p {
                    Ok(p) => p,
                    Err(e) => {
                        gpu::say(1, &format!("{name}: {e}"));
                        return None;
                    }
                };
                // (The same code with other registers or inputs is another program.)
                let mut h = fnv(0xcbf2_9ce4_8422_2325, &source.code);
                h = fnv(h, &source.registers[2..]);
                for p in source.pixel_inputs.iter().chain(&source.exports) {
                    h = fnv(h, &[p.semantic as u32 | (p.index as u32) << 8 | (p.flat as u32) << 16 | (p.custom as u32) << 17 | (p.linear as u32) << 18 | (p.default as u32) << 20]);
                }
                let mut l = self.by_hash.lock();
                if let Some(p) = l.get(&h) {
                    return Some(*p);
                }
                let code = shaders::program::hash(&source.code);
                mend(code, &mut source.code);
                let p: &'static Program = Box::leak(Box::new(Program {
                    hash: h,
                    code,
                    name: format!("{name} {code:016x}"),
                    family,
                    instance_register: source.instance_register(),
                    registers: source.user_registers().min(16) as u32,
                    source,
                    shader: OnceLock::new(),
                    size: AtomicUsize::new(0),
                    first: Default::default(),
                    others: Default::default(),
                    edition: AtomicU8::new(0),
                    changes: AtomicU32::new(0),
                    looks: AtomicU32::new(LOOKS),
                    met: AtomicU64::new(0),
                    doubt: AtomicU64::new(0),
                    wanted: Default::default(),
                    seen: Default::default(),
                    moves: OnceLock::new(),
                    outputs: OnceLock::new(),
                    stand: OnceLock::new(),
                    idle: OnceLock::new(),
                    sets: Default::default(),
                }));
                // (The formats earlier runs and the list the port carries know its buffers with.)
                let sets = self.sets.read().known.get(&h).cloned();
                for w in sets.into_iter().flatten() {
                    self.set(&p.sets, h, &w);
                }
                if let Some(k) = self.known.read().0.get(&h) {
                    let l: Vec<u8> = k.iter().filter_map(|k| p.edition_with(k, false)).collect();
                    p.edition.store(l.first().copied().unwrap_or(0), Relaxed);
                    self.alternates.lock().extend(l.iter().skip(1).map(|e| (p, *e)));
                }
                l.insert(h, p);
                let kept = self.kept_with(h, &l);
                drop(l);
                let everything = self.everything.load(Relaxed) || self.carried.load(Relaxed) == 0;
                if p.source.stage == Stage::Compute && compute_first() {
                    // (Those earlier runs dispatched before the others.)
                    let kept = self.dispatched.lock().0.get(&h).copied();
                    match kept {
                        // (What came last, and what any start wants, in front.)
                        Some(i) => {
                            let i = i + if self.recent.lock().dispatches_soon(h) { 0 } else { 1 << 24 };
                            self.kept_computes.lock().push((i, p))
                        }
                        None if everything => self.computes.lock().push(p),
                        None => {}
                    }
                    // (Under the queue's lock, so that no helper misses it on its way to sleep.)
                    let _q = self.queue.lock();
                    self.more.notify_one();
                } else if everything {
                    self.queue.lock().push_back(p);
                    self.more.notify_one();
                }
                for k in kept {
                    self.plan(&k, false);
                }
                Some(p)
            })
            .collect()
    }

    /// The program ends: the helpers begin nothing more. Waits until what is being compiled is made, at most so long; false: something still is.
    pub fn end(&self, most: std::time::Duration) -> bool {
        ENDS.store(true, Relaxed);
        let t = std::time::Instant::now();
        while gpu::guard::ACTIVE.load(Relaxed) > 0 {
            if t.elapsed() > most {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        true
    }

    fn helper(&self) {
        let mut raised = false;
        loop {
            while ENDS.load(Relaxed) {
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
            // (At an ordinary priority while something waits for a pipeline: `URGENT`.)
            let urgent = URGENT.load(Relaxed) > 0;
            if urgent != raised {
                if let Some(f) = crate::crew::PRIORITY.get() {
                    f(urgent);
                }
                raised = urgent;
            }
            // (A compute program taken from the lines below is counted until it is made: `computes_left`.)
            let mut counted = None;
            // (Known to be dispatched some time: for the disk, where it rests until then.)
            let mut resting = false;
            let (p, edition) = {
                let mut q = self.queue.lock();
                loop {
                    // (Pipelines first: a frame waits for them, compute ones longest. Taken out before the slots' lock is let go:
                    // an `if let` would keep it to the end, under the queue's, while the others take the two the other way round.)
                    let wanted = {
                        let mut l = self.wanted.lock();
                        let i = (0..l.len()).max_by_key(|&i| l[i].0.source.code.len());
                        i.map(|i| l.swap_remove(i))
                    };
                    if let Some((p, e)) = wanted {
                        COMPUTING[0].fetch_add(1, Relaxed);
                        counted = Some(0);
                        break (p, e);
                    }
                    let planned = self.slots.lock().pop_front();
                    if let Some(s) = planned {
                        drop(q);
                        let s = s.instead(self).unwrap_or(s);
                        s.made.get_or_init(|| self.make(&s.key).map_err(|e| gpu::say(2, &e)).ok());
                        q = self.queue.lock();
                        continue;
                    }
                    let ahead = self.ahead.lock().pop_front();
                    if let Some((p, record, pixel, formats, alone)) = ahead {
                        drop(q);
                        if let Some(m) = if alone { self.variant(p, 0, POSITION, 0, record) } else { self.variant(p, p.edition(), 0, 0, record) } {
                            // (With a stage behind it that isn't known before its pixel program is: `corners`.)
                            if self.g.caps.parts && (pixel || alone || !self.options.corner_stage) {
                                // (In a layout nobody has met: the general form, which was prepared, as the draws take it then, `Planned::instead`.)
                                let kept = |f: u16| self.g.part_kept(&self.part_of(m, FRONT_PART, f, None), false);
                                let formats = if formats != 0 && !kept(formats) && kept(0) { 0 } else { formats };
                                self.part(m, if pixel { PIXEL_PART } else { FRONT_PART }, formats, None);
                            }
                        }
                        q = self.queue.lock();
                        continue;
                    }
                    let many = self.manies.lock().pop_front();
                    if let Some((p, e)) = many {
                        drop(q);
                        self.make_many(p, e);
                        q = self.queue.lock();
                        continue;
                    }
                    let kept = {
                        let mut l = self.kept_computes.lock();
                        let i = (0..l.len()).min_by_key(|&i| l[i].0);
                        i.map(|i| l.swap_remove(i).1)
                    };
                    if let Some(p) = kept {
                        COMPUTING[0].fetch_add(1, Relaxed);
                        counted = Some(0);
                        // (While nobody plays none is wanted soon: what a start draws first is put by like all others, in every form. Taken for play it was made ready in its first form alone,
                        // and 27 of the forms that take notes were compiled in a new player's first minutes, 2026-12-27.)
                        resting = self.resting() && (NOBODY_PLAYS.load(Relaxed) || !self.recent.lock().dispatches_soon(p.hash));
                        break (p, p.edition());
                    }
                    // (Compute programs nothing is known to dispatch: with the list the port carries, after all that is known to be
                    // wanted; without one, any of them may be.)
                    let listed = self.carried.load(Relaxed) > 0;
                    let compute = || {
                        let mut l = self.computes.lock();
                        let p = if loaded_order() {
                            (!l.is_empty()).then(|| l.remove(0))
                        } else {
                            let i = (0..l.len()).max_by_key(|&i| l[i].source.code.len());
                            i.map(|i| l.swap_remove(i))
                        };
                        COMPUTING[1].fetch_add(p.is_some() as usize, Relaxed);
                        p
                    };
                    if let Some(p) = Some(()).filter(|_| !listed).and_then(|_| compute()) {
                        counted = Some(1);
                        break (p, p.edition());
                    }
                    // (With the pipeline caches read at the start, the store's pipelines are found there quickly and come before
                    // the programs' parts: the first frames of a place then find theirs ready. Without, making them is compiling,
                    // and they come last: before the parts, the game stood still for 20 s, run 20261221-024623. With the port's own
                    // list they are what play needs, and the loading screen is held for them, `native::hold`: before the rest.)
                    let warm = gpu::CACHE_READ.load(Relaxed) > 0 || listed;
                    if !warm {
                        if let Some(p) = q.pop_front() {
                            break (p, p.edition());
                        }
                    }
                    self.storing.fetch_add(1, Relaxed);
                    let later = self.later.lock().pop_front();
                    if later.is_none() {
                        self.storing.fetch_sub(1, Relaxed);
                    }
                    match later {
                        Some(s) => {
                            drop(q);
                            if !AGAIN.load(Relaxed) && (!self.resting() || self.soon(&self.as_kept(&s.key))) || !self.rest(&s.key) {
                                s.made.get_or_init(|| self.make(&s.key).map_err(|e| gpu::say(2, &e)).ok());
                            }
                            self.storing.fetch_sub(1, Relaxed);
                            q = self.queue.lock();
                        }
                        None => match q.pop_front() {
                            Some(p) => break (p, p.edition()),
                            None => {
                                if let Some((p, e)) = self.alternates.lock().pop() {
                                    counted = Some(2);
                                    COMPUTING[2].fetch_add(1, Relaxed);
                                    break (p, e);
                                }
                                if let Some(p) = Some(()).filter(|_| listed).and_then(|_| compute()) {
                                    counted = Some(1);
                                    break (p, p.edition());
                                }
                                // (Every line was found empty under the queue's lock: when the last helper at work comes here,
                                // all is ready.)
                                if BUSY.fetch_sub(1, Relaxed) == 1 {
                                    self.ready();
                                }
                                self.more.wait(&mut q);
                                BUSY.fetch_add(1, Relaxed);
                            }
                        },
                    }
                }
            };
            // (Taken from the lines of what nothing is known to use: only for the disk, where the port keeps what is compiled.)
            let spare = self.g.keeps() && (counted == Some(1) || counted.is_none()) || resting;
            let _ = match p.source.stage {
                _ if spare => {
                    let done = self.put_by(p, edition);
                    if NOBODY_PLAYS.load(Relaxed) && p.source.stage == Stage::Compute {
                        self.put_by_forms(p, edition);
                    }
                    done
                }
                Stage::Compute => self.compute_as(p, edition, false).is_some(),
                // (The part of its kind made ahead, where pipelines are joined from parts: a vertex program's for the formats its buffers are known to have, else
                // the one that reads them while running.)
                s => self.module(p, edition).is_some_and(|m| {
                    let kind = if s == Stage::Pixel { PIXEL_PART } else { FRONT_PART };
                    let l = p.known_sets();
                    let parts = self.g.caps.parts && (kind == PIXEL_PART || !self.options.corner_stage);
                    !parts || if l.is_empty() { self.part(m, kind, 0, None).is_some() } else { l.iter().all(|f| self.part(m, kind, *f, None).is_some()) }
                }),
            };
            if let Some(i) = counted {
                COMPUTING[i].fetch_sub(1, Relaxed);
            }
        }
    }

    /// All helpers found nothing to do: the first time, how long making everything ready took is told (what a start with nothing in
    /// any cache would wait for, all told).
    fn ready(&self) {
        // (Again whenever a hundred programs or more came since: the game loads its files one after another.)
        let Some(t) = FIRST.get() else { return };
        let n = self.count();
        if n >= TOLD_AT.load(Relaxed) + 100 {
            TOLD_AT.store(n, Relaxed);
            // (Not the pipelines' map: `plan` takes the queue's lock under it.)
            gpu::say(1, &format!("{n} programs and {} pipelines made ready {:.1} s after the first program was loaded", self.made.load(Relaxed), t.elapsed().as_secs_f32()));
        }
    }

    pub fn waiting(&self) -> usize {
        // (One lock at a time: a guard taken in an expression is held to the end of the statement, and the helpers take the queue's
        // lock before the lines'. Taken the other way round, four at once, they deadlocked with the game's thread, 2026-12-22.)
        let queue = self.queue.lock().len();
        let computes = self.computes.lock().len();
        let kept = self.kept_computes.lock().len();
        let wanted = self.wanted.lock().len();
        queue + computes + kept + wanted
    }

    /// What the helpers have still to make of the programs loaded: compute programs earlier runs dispatched (or a dispatch waits
    /// for), the other compute programs, the other programs in line (translations, parts); and how many compute programs the list
    /// of earlier runs named at the start. A place's frames wait for the compute pipelines its dispatches need: the game's loading
    /// screen is held while they aren't made (the runtime's `native::hold`).
    pub fn computes_left(&self) -> Left {
        // (One lock at a time, as in `waiting`: held together and in this order they deadlocked the game's update thread with a
        // helper holding the queue's lock, run 20261222-160014.)
        let kept = self.kept_computes.lock().len();
        let wanted = self.wanted.lock().len();
        let computes = self.computes.lock().len();
        let others = self.queue.lock().len();
        let pipelines = self.later.lock().len() + self.storing.load(Relaxed);
        Left {
            pipelines,
            listed: self.listed.load(Relaxed),
            kept: kept + wanted + COMPUTING[0].load(Relaxed),
            computes: computes + COMPUTING[1].load(Relaxed),
            others,
        }
    }

    /// Something waits for the helpers as a whole (the loading screen held for them): they run at an ordinary priority meanwhile.
    pub fn hurry(&self, on: bool) {
        if on {
            URGENT.fetch_add(1, Relaxed);
        } else {
            URGENT.fetch_sub(1, Relaxed);
        }
        // (Each helper looks at it when it takes its next piece of work: a sleeping one needs nothing.)
    }

    /// Reads which compute programs earlier runs dispatched, to make them first (`kept_computes`); new ones go there.
    pub fn keep_computes(&self, file: std::path::PathBuf) {
        self.computes_from(&std::fs::read_to_string(&file).unwrap_or_default());
        self.dispatched.lock().1 = std::fs::OpenOptions::new().append(true).create(true).open(&file).map_err(|e| gpu::say(1, &format!("compute programs dispatched can't be kept: {e}"))).ok();
    }

    fn computes_from(&self, text: &str) {
        let mut d = self.dispatched.lock();
        for h in text.lines().filter_map(|l| u64::from_str_radix(l.trim(), 16).ok()) {
            let n = d.0.len();
            d.0.entry(h).or_insert(n);
        }
        self.listed.store(d.0.len(), Relaxed);
    }

    /// A compute program dispatched for the first time in this run: into the file, if it is new there.
    pub fn dispatched(&self, p: &'static Program) {
        if p.seen.swap(true, Relaxed) {
            return;
        }
        let mut d = self.dispatched.lock();
        let n = d.0.len();
        if n < 100_000 && !d.0.contains_key(&p.hash) {
            d.0.insert(p.hash, n);
            if let Some(f) = d.1.as_mut() {
                let _ = std::io::Write::write_all(f, format!("{:016x}\n", p.hash).as_bytes());
            }
        }
    }
    pub fn count(&self) -> usize {
        self.by_hash.lock().len()
    }
    /// How many pipelines and compute programs the lists name (earlier runs', the one the port carries).
    pub fn known(&self) -> usize {
        self.carried.load(Relaxed) + self.listed.load(Relaxed)
    }
    /// While nobody plays, once everything is compiled and kept: all of it is made once more, now from what is kept, as play makes it, and let go. False: it was already.
    ///
    /// Only then the driver's own cache has it. A kept program costs NVIDIA's driver 6 to 10 ms the first time and 1 ms once that cache knows it, and what is compiled to be kept doesn't go there: after the
    /// preparing it held 16 MB, after a player's first start 276. So that first start took 10 to 17 s and all the helpers to bring everything in, just while the logos were shown, at 40 ms a frame on a
    /// busy PC; the second 4 (2026-12-27).
    pub fn through(&self) -> bool {
        if AGAIN.swap(true, Relaxed) {
            return false;
        }
        // (One lock at a time, as in `waiting`.)
        let all: Vec<&'static Program> = self.by_hash.lock().values().copied().collect();
        let (mut known, mut computes, mut drawing) = (vec![], vec![], vec![]);
        {
            let d = self.dispatched.lock();
            for p in all {
                match d.0.get(&p.hash) {
                    _ if p.source.stage != Stage::Compute => drawing.push(p),
                    Some(i) => known.push((*i, p)),
                    None => computes.push(p),
                }
            }
        }
        let pipelines: Vec<&'static Planned> = self.pipelines.read().values().copied().collect();
        gpu::say(0, &format!("once more from what is kept: {} pipelines and {} compute programs play is known to need, then all others", pipelines.len(), known.len()));
        self.kept_computes.lock().extend(known);
        self.later.lock().extend(pipelines);
        // (And what nobody was seen to use, in every form (`put_by`): met in play it would cost two of the driver's 6 to 10 ms at once.)
        self.computes.lock().extend(computes);
        self.queue.lock().extend(drawing);
        // (Under the queue's lock, so that no helper misses it on its way to sleep.)
        let _q = self.queue.lock();
        self.more.notify_all();
        true
    }
    /// No helper is at work.
    pub fn idle(&self) -> bool {
        BUSY.load(Relaxed) == 0
    }
    /// Whether all the game's files with programs were loaded, and nothing waits to be made.
    pub fn settled(&self) -> bool {
        // (Every one of its files is loaded by the time a place is there: 16,000 programs.)
        self.count() >= 10_000 && TOLD_AT.load(Relaxed) + 100 > self.count() && self.waiting() == 0
    }
    pub fn shader<'a>(&self, p: &'a Program) -> Option<&'a Shader> {
        p.shader.get_or_init(|| self.translated(p)).as_ref()
    }
    fn translated(&self, p: &Program) -> Option<Shader> {
        self.timed(p, &Variant::default(), "default").map_err(|e| untranslated(&p.name, &e)).ok().map(|x| x.0)
    }
    /// Whether they say which of the game's buffers they read.
    pub fn heat(&self) -> bool {
        self.options.heat
    }
    /// Keeps translations in that file between runs.
    pub fn keep_translations(&self, file: std::path::PathBuf) {
        // (Where nothing compiled is kept yet, most of its words are asked for soon.)
        self.translations.set(crate::translations::Translations::open(file, &self.options, !self.g.keeps_some())).ok();
    }

    /// Reads what earlier runs learned about programs' images from a file, and keeps it there.
    pub fn remember(&self, file: std::path::PathBuf) {
        self.images_from(&std::fs::read_to_string(&file).unwrap_or_default());
        self.known.write().1 = Some(file);
    }
    /// (The last line about a program counts; what this PC knows already counts more than the list the port carries.)
    fn images_from(&self, text: &str) {
        let mut k = self.known.write();
        for l in text.lines().rev() {
            let w: Vec<&str> = l.split_whitespace().collect();
            let [hash, rest @ ..] = &w[..] else { continue };
            let Ok(hash) = u64::from_str_radix(hash, 16) else { continue };
            let one = |x: &str| {
                let n: Vec<u32> = x.split(',').filter_map(|v| v.parse().ok()).collect();
                let [r, s, c] = n[..] else { return None };
                Some((r, *SHAPES.get(s as usize)?, *CLASSES.get(c as usize)?))
            };
            let (is, l) = (rest.iter().filter_map(|x| one(x)).collect::<Vec<_>>(), k.0.entry(hash).or_default());
            if !l.contains(&is) {
                l.push(is);
            }
        }
    }
    /// What a program's images are, for the starts to come.
    fn keep_images(&self, p: &Program, images: &[Kind]) {
        let mut k = self.known.write();
        let l = k.0.entry(p.hash).or_default();
        if l.is_empty() && images.is_empty() {
            return;
        }
        if let Some(i) = l.iter().position(|x| x == images) {
            return l[..=i].rotate_right(1);
        }
        l.insert(0, images.to_vec());
        let Some(f) = &k.1 else { return };
        let number = |x: &Kind| format!(" {},{},{}", x.0, SHAPES.iter().position(|s| *s == x.1).unwrap_or(1), CLASSES.iter().position(|c| *c == x.2).unwrap_or(0));
        let l = format!("{:016x}{}\n", p.hash, images.iter().map(number).collect::<String>());
        if let Err(e) = std::fs::OpenOptions::new().append(true).create(true).open(f).and_then(|mut f| std::io::Write::write_all(&mut f, l.as_bytes())) {
            gpu::say(1, &format!("what programs' images are can't be kept: {e}"));
        }
    }

    /// What the port's own test runs met, the list it carries (`tools/run/proglist.py`: pipelines, compute programs, programs' images, the engine's own programs that read nothing
    /// but its targets, a blank line between, deflated): known besides what this PC's earlier runs left, so that a first start prepares what play
    /// needs first. After those files are read.
    pub fn know(&self, packed: &[u8]) {
        let Some(t) = miniz_oxide::inflate::decompress_to_vec_zlib(packed).ok().and_then(|b| String::from_utf8(b).ok()) else {
            return gpu::say(2, "the list of programs the port carries can't be read");
        };
        let mut l = t.split("\n\n");
        if l.next() != Some("SOTC programs 1") {
            return gpu::say(2, "the list of programs the port carries is of another kind");
        }
        let (pipelines, computes, images) = (l.next().unwrap_or(""), l.next().unwrap_or(""), l.next().unwrap_or(""));
        let before = self.store.lock().known.len();
        self.pipelines_from(pipelines);
        let all = self.store.lock().known.len();
        self.computes_from(computes);
        self.images_from(images);
        self.unasked.write().extend(l.next().unwrap_or("").lines().filter_map(|x| u64::from_str_radix(x.trim(), 16).ok()));
        self.sets.write().read(l.next().unwrap_or(""));
        self.carried.store(all, Relaxed);
        gpu::say(0, &format!("the list of programs the port carries: {all} pipelines ({} not met on this PC yet), {} compute programs", all - before, self.listed.load(Relaxed)));
    }

    /// Reads which formats earlier runs met vertex programs' buffers with from a file; new sets go there. (Before the first program is loaded.)
    pub fn keep_formats(&self, file: std::path::PathBuf) {
        let mut s = self.sets.write();
        s.read(&std::fs::read_to_string(&file).unwrap_or_default());
        s.file = std::fs::OpenOptions::new().append(true).create(true).open(&file).map_err(|e| gpu::say(1, &format!("formats of vertices can't be kept: {e}"))).ok();
    }

    /// The formats of a draw's vertex buffers as its registers lead to them, by the number of their set, for `Key::formats`; 0: they aren't known, or it has
    /// met too many: the program reads them while running.
    #[inline]
    pub fn formats(&self, p: &'static Program, user: &[u32], core: &crate::Core) -> u16 {
        if !FORMATS.load(Relaxed) {
            return 0;
        }
        let Some(s) = self.shader(p).filter(|s| !s.formats.is_empty()) else { return 0 };
        self.found(&s.formats, &p.sets, p.hash, user, core)
    }
    /// `keep`: the program to keep a new set under for later runs (0: none).
    #[inline]
    fn found(&self, formats: &shaders::Formats, sets: &[AtomicU64; SETS], keep: u64, user: &[u32], core: &crate::Core) -> u16 {
        let w = formats.read(user, &|a| core.space.read(a));
        let w = &w[..formats.len()];
        let h = Sets::hash(w);
        for x in sets {
            let x = x.load(Acquire);
            if x & !0xFFFF == h {
                return x as u16;
            }
            if x == 0 {
                break;
            }
        }
        if w.iter().all(|x| *x == shaders::ANY_FORMAT) { 0 } else { self.set(sets, keep, w) }
    }

    /// The number of a set of formats a vertex program's buffers have, noted with the program (`sets`) and kept for later runs (under `keep`, if that isn't 0).
    fn set(&self, sets: &[AtomicU64; SETS], keep: u64, w: &[u32]) -> u16 {
        let mut s = self.sets.write();
        let n = match s.by.get(w) {
            Some(n) => *n,
            None if s.all.len() + 1 >= u16::MAX as usize => return 0,
            None => {
                let l: &'static [u32] = Box::leak(w.to_vec().into_boxed_slice());
                s.all.push(l);
                let n = s.all.len() as u16;
                s.by.insert(l, n);
                n
            }
        };
        let h = Sets::hash(w);
        for x in sets {
            let is = x.load(Relaxed);
            if is & !0xFFFF == h {
                return n;
            }
            if is == 0 {
                x.store(h | n as u64, Release);
                if keep != 0 {
                    s.keep(keep, w);
                }
                return n;
            }
        }
        0
    }
    /// A set's words, for the vertex program's constants.
    fn words_of(&self, formats: u16) -> &'static [u32] {
        if formats == 0 { &[] } else { self.sets.read().all.get(formats as usize - 1).copied().unwrap_or_default() }
    }
    /// Whether the vertex program's part of such a pipeline is made (or a whole one needs none).
    fn front_there(&self, k: &Key) -> bool {
        if !self.g.caps.parts || k.probed & 1 != 0 {
            return true;
        }
        // SAFETY: programs are never freed; the key was made from references to them.
        let v = unsafe { &*(k.vertex as *const Program) };
        let m = if k.alone {
            self.variants.lock().get(&(k.vertex, POSITION, 0, 0, k.record[0])).and_then(|m| m.as_ref())
        } else if k.record[0] == NO_RECORD {
            v.of(k.editions[0]).module.get().and_then(|m| m.as_ref())
        } else {
            self.variants.lock().get(&(k.vertex, 0, 0, k.editions[0], k.record[0])).and_then(|m| m.as_ref())
        };
        // SAFETY: as above.
        let p = unsafe { (k.pixel as *const Program).as_ref() };
        let between = p.and_then(|p| self.between(k, v, p)).map_or(0, |b| b.key());
        m.is_some_and(|m| self.parts.read().contains_key(&(m as *const Module as usize, if k.lines { LINES_PART } else { FRONT_PART }, k.formats, between)))
    }

    /// The stage between a draw's two programs that hands on what the pixel program reads of a triangle's corners, on cards whose pixel programs can't themselves.
    fn between(&self, k: &Key, v: &Program, p: &Program) -> Option<&'static gpu::Between> {
        if !self.options.corner_stage || k.alone || !matches!(k.topology, Topology::Triangles | Topology::TriangleStrip | Topology::TriangleFan) {
            return None;
        }
        let c = self.shader(p)?.corners.as_ref()?;
        let handed = self.shader(v)?.outputs & c.values.iter().fold(c.others, |m, x| m | 1 << x.0);
        let key = (c.clone(), handed, k.record[0] != NO_RECORD && k.record[1] < LAST_SMALL);
        let mut l = self.corners.lock();
        Some(l.entry(key).or_insert_with_key(|(c, handed, record)| Box::leak(Box::new(gpu::Between::new(c.stage(*handed, *record))))))
    }

    /// Whether it is on the disk: made in a moment.
    fn front_kept(&self, k: &Key) -> bool {
        self.described(k).is_ok_and(|d| d.vertex.is_some_and(|m| self.g.part_kept(&self.part_of(m, if d.wireframe { LINES_PART } else { FRONT_PART }, k.formats, d.corners), false)))
    }

    /// Reads the pipelines earlier runs made from a file, to make each again as soon as its programs are there; new ones go there.
    pub fn keep_pipelines(&self, file: std::path::PathBuf) {
        self.pipelines_from(&std::fs::read_to_string(&file).unwrap_or_default());
        self.store.lock().file = std::fs::OpenOptions::new().append(true).create(true).open(&file).map_err(|e| gpu::say(1, &format!("pipelines made can't be kept: {e}"))).ok();
    }
    fn pipelines_from(&self, text: &str) {
        let mut s = self.store.lock();
        for l in text.lines() {
            let n: Vec<u64> = l.split_whitespace().filter_map(|x| u64::from_str_radix(x, 16).ok()).collect();
            let [vertex, pixel, rest @ ..] = &n[..] else { continue };
            let [b0, b1, b2, b3, b4, b5, b6, b7, mask, c0, c1, c2, c3, c4, c5, c6, c7, depth, topology, lines, r0, r1] = rest[..] else { continue };
            let k = Kept {
                vertex: *vertex,
                pixel: *pixel,
                blend: [b0, b1, b2, b3, b4, b5, b6, b7].map(|b| b as u32),
                mask: mask as u32,
                colors: [c0, c1, c2, c3, c4, c5, c6, c7].map(|c| c as u8),
                depth: depth as u8,
                topology: topology as u8,
                // (Bit 1: drawn for its depth alone, `Key::alone`.)
                lines: lines & 1 != 0,
                alone: lines & 2 != 0,
                record: [r0 as u8, r1 as u8],
            };
            if s.known.insert(k) {
                s.by_program.entry(k.vertex).or_default().push(k);
                if k.pixel != 0 {
                    s.by_program.entry(k.pixel).or_default().push(k);
                }
            }
        }
    }

    /// The pipelines kept from earlier runs that a program just there completes.
    fn kept_with(&self, h: u64, programs: &HashMap<u64, &'static Program>) -> Vec<Key> {
        let s = self.store.lock();
        let Some(list) = s.by_program.get(&h) else { return Vec::new() };
        list.iter()
            .filter_map(|k| {
                let v = *programs.get(&k.vertex)?;
                let p = if k.pixel == 0 { None } else { Some(*programs.get(&k.pixel)?) };
                // (What earlier runs drew for its depth alone, with whatever programs: with the one that stands in for them now. Its formats show at the draw.)
                let bare = k.colors.iter().all(|c| *c == 0);
                if let Some(s) = Some(()).filter(|_| bare).and_then(|_| self.depth_alone(v, p)) {
                    let l: Vec<u16> = s.sets.iter().map(|x| x.load(Acquire)).take_while(|x| *x != 0).map(|x| x as u16).collect();
                    let key = Key { vertex: s.program as *const Program as usize, depth: Format(k.depth), topology: topology(k.topology), lines: k.lines, record: [k.record[0], NO_RECORD], alone: true, ..NO_KEY };
                    return Some(l.into_iter().map(|formats| Key { formats, ..key }).collect::<Vec<_>>());
                }
                if k.alone {
                    return None;
                }
                // (One for each set of formats its vertex program is known with; for any where none is.)
                let mut l = v.known_sets();
                if l.is_empty() {
                    l.push(0);
                }
                Some(l.into_iter().map(|formats| Key {
                    vertex: v as *const Program as usize,
                    pixel: p.map_or(0, |p| p as *const Program as usize),
                    blend: k.blend,
                    mask: k.mask,
                    colors: k.colors.map(Format),
                    depth: Format(k.depth),
                    topology: topology(k.topology),
                    lines: k.lines,
                    editions: [v.edition(), p.map_or(0, |p| p.edition())],
                    probed: 0,
                    record: k.record,
                    formats,
                    alone: false,
                }).collect())
            })
            .flatten()
            .collect()
    }

    /// A pipeline as it is written down.
    fn as_kept(&self, k: &Key) -> Kept {
        // SAFETY: as in `make`.
        let (v, p): (&Program, Option<&Program>) = unsafe { (&*(k.vertex as *const Program), (k.pixel as *const Program).as_ref()) };
        Kept {
            vertex: v.hash,
            pixel: p.map_or(0, |p| p.hash),
            blend: k.blend,
            mask: k.mask,
            colors: k.colors.map(|c| c.0),
            depth: k.depth.0,
            topology: k.topology as u8,
            lines: k.lines,
            record: k.record,
            alone: k.alone,
        }
    }
    /// A pipeline made: into the store, if it is new there.
    fn kept(&self, k: &Key) {
        let x = self.as_kept(k);
        let mut s = self.store.lock();
        if s.file.is_none() || s.known.len() > 500_000 || !s.known.insert(x) {
            return;
        }
        let hex = |n: &[u32]| n.iter().map(|b| format!("{b:x}")).collect::<Vec<_>>().join(" ");
        let line = format!(
            "{:016x} {:016x} {} {:x} {} {:x} {:x} {:x} {:x} {:x}\n",
            x.vertex,
            x.pixel,
            hex(&x.blend),
            x.mask,
            hex(&x.colors.map(|c| c as u32)),
            x.depth,
            x.topology,
            x.lines as u8 | (x.alone as u8) << 1,
            x.record[0],
            x.record[1]
        );
        if let Some(f) = s.file.as_mut() {
            let _ = std::io::Write::write_all(f, line.as_bytes());
        }
    }

    /// (A test: `kinds`.)
    pub fn look_at_kinds(&self, p: &'static Program, edition: u8, user: &[u32], core: &crate::Core) {
        if let Some(s) = self.shader(p) {
            crate::kinds::look(p, &s.sources, p.images(edition), user, core);
        }
    }

    /// Looks at what a draw's images are, with its registers, and says which edition of the program it takes: one is added where
    /// they were never met like this. What can't be read at this moment a later draw looks at.
    pub fn settle(&self, p: &'static Program, user: &[u32], core: &crate::Core) -> u8 {
        let now = p.edition();
        let Some(s) = self.shader(p) else { return now };
        let tables = core.tables();
        let read = |a: u64| tables.word(a);
        let made = p.images(now);
        let (mut met, mut differs, mut shapes) = (0u64, false, false);
        let mut want: Vec<Kind> = vec![];
        for (i, x) in s.sources.iter().enumerate() {
            let first = (x.image.shape, x.image.class);
            let taken = made.iter().find(|m| m.0 == x.image.resource).map_or(first, |m| (m.1, m.2));
            let is = match x.look(user, &read) {
                Look::Is(shape, class) => {
                    met |= 1 << i.min(62);
                    (shape, class)
                }
                Look::Never => {
                    met |= 1 << i.min(62);
                    taken
                }
                Look::Empty | Look::Unread => taken,
            };
            differs |= is != taken;
            shapes |= is.0 != taken.0;
            if is != first {
                want.push((x.image.resource, is.0, is.1));
            }
        }
        if tables.busy() {
            return now;
        }
        let held = p.settled();
        // Only the kind of numbers differs: in their first frame programs may have a stand-in there (a black picture; the particles'),
        // and another edition can take half a second to make. It counts once a later frame finds the same.
        if differs && !shapes {
            let sum = want.iter().fold(0x9E37_79B9_7F4A_7C15u64, |h, k| (h ^ (k.0 as u64) << 8 ^ (k.1 as u64) << 4 ^ k.2 as u64).wrapping_mul(0x100_0000_01B3)) << 32 | 1 << 31;
            let turn = core.turn.load(Relaxed) as u64 & 0x7FFF_FFFF;
            let last = p.doubt.load(Relaxed);
            if last >> 31 != sum >> 31 {
                p.doubt.store(sum | turn, Relaxed);
            }
            if last >> 31 != sum >> 31 || last & 0x7FFF_FFFF == turn {
                return now;
            }
        } else if p.doubt.load(Relaxed) != 0 {
            p.doubt.store(0, Relaxed);
        }
        let all = (1u64 << s.sources.len().min(63)) - 1;
        let known = p.met.fetch_or(met, Relaxed) | met;
        if known & all == all {
            if known & ALL_MET == 0 {
                p.met.fetch_or(ALL_MET, Relaxed);
                p.looks.store(0, Relaxed);
            }
        } else {
            p.looks.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).ok();
        }
        if differs { self.other(p, want, held) } else { now }
    }

    /// The edition of a program for images of these kinds. Draws that don't look for themselves take it from now on.
    fn other(&self, p: &'static Program, images: Vec<Kind>, held: bool) -> u8 {
        // (Of more kinds than there is room for: none was met with more than two.)
        let Some(e) = p.edition_with(&images, false) else { return p.edition() };
        if p.edition.swap(e, Relaxed) != e && p.changes.load(Relaxed) < VARIED {
            let n = p.changes.fetch_add(1, Relaxed) + 1;
            gpu::say(0, &format!("{}: images are {images:?}{}", p.name, if n == VARIED { ", now and then: each draw takes what its own want" } else { "" }));
            if held {
                self.changed.fetch_add(1, Relaxed);
            }
            self.keep_images(p, &images);
        }
        e
    }

    fn module<'a>(&self, p: &'a Program, edition: u8) -> Option<&'a Module> {
        let x = p.of(edition);
        x.module
            .get_or_init(|| {
                let moves = if x.moves { crate::moves::HOW.get().map(|h| h.0) } else { None };
                let v = if edition == 0 { Variant::default() } else { Variant { images: x.images.clone(), moves, ..Default::default() } };
                let what = if edition == 0 { "default" } else if x.moves { "noting how far things go" } else { "with images" };
                self.timed(p, &v, what).map_err(|e| untranslated(&p.name, &e)).ok().map(|x| x.1)
            })
            .as_ref()
    }

    /// A variant's words, for whatever has to be compiled of it: from the kept translations, or translated again.
    fn words(&self, p: &Program, v: &Variant) -> Option<Vec<u32>> {
        let v = self.whole_variant(p, v);
        let kept = self.translations.get().and_then(|k| k.words(k.key(&p.source, &v)?));
        kept.or_else(|| p.source.translate(&self.options, &v).map_err(|e| untranslated(&p.name, &e)).ok().map(|s| s.spirv))
    }
    fn whole_variant(&self, p: &Program, v: &Variant) -> Variant {
        Variant { unasked: self.options.wishes && self.unasked.read().contains(&p.code), ..v.clone() }
    }

    /// The pipeline of a compute program's edition; waits for it if it isn't done.
    pub fn compute<'a>(&self, p: &'a Program, edition: u8) -> Option<&'a Pipeline> {
        self.compute_as(p, edition, true)
    }
    /// `waits`: the caller is a thread the frame waits for (not a helper making it ahead): the helpers are raised meanwhile.
    fn compute_as<'a>(&self, p: &'a Program, edition: u8, waits: bool) -> Option<&'a Pipeline> {
        let cell = &p.of(edition).compute;
        if let Some(x) = cell.get() {
            return x.as_ref();
        }
        let t = std::time::Instant::now();
        URGENT.fetch_add(waits as usize, Relaxed);
        let r = cell
            .get_or_init(|| {
                let m = self.module(p, edition)?;
                let s = self.shader(p)?;
                let n = p.size.load(Relaxed);
                self.made.fetch_add(1, Relaxed);
                let t = std::time::Instant::now();
                let r = told(
                    || format!("the compute program {}, edition {edition} for {:?}{}", p.name, p.images(edition), if p.of(edition).moves { ", noting ways" } else { "" }),
                    || self.g.compute(m, if s.wave64 { 64 } else { self.options.subgroup_size }).map_err(|e| gpu::say(2, &format!("{}: {e}", p.name))).ok(),
                );
                // (A compute pipeline the driver takes long over holds up the frame that dispatches it first: named, to find them.)
                if t.elapsed().as_millis() >= 500 {
                    gpu::say(1, &format!("{}: its compute pipeline took {} ms to make ({} words{})", p.name, t.elapsed().as_millis(), n, if s.wave64 { ", 64 lanes" } else { "" }));
                }
                m.let_go();
                self.g.told_beside(|| format!("the compute program {}", p.name));
                r
            })
            .as_ref();
        URGENT.fetch_sub(waits as usize, Relaxed);
        if waits {
            self.note(t, || p.name.clone());
        }
        r
    }

    /// A program nothing is known to use: compiled once and put by, and not held: whoever wants it later has it from the disk in a millisecond or two. (All 16,000 programs held ready
    /// took 1 to 2 GB of the PC's memory until 2026-12-24.) True: it is there. In the form it will most likely be drawn in (`rules`); where its images may be of another kind than its
    /// instructions suggest, for that kind too.
    fn put_by(&self, p: &'static Program, edition: u8) -> bool {
        let done = self.put_by_as(p, edition);
        // (Once for each program: its other known editions come here by themselves. Met with other images than suggested only, it may still meet those suggested: until 2026-12-27 left out.)
        if edition == p.edition() && let Some(s) = self.shader(p) {
            let k = crate::rules::images(p.family, p.source.stage, &s.sources);
            for e in k.iter().filter_map(|k| p.edition_with(k, false)).chain([0]).filter(|e| *e != edition).collect::<std::collections::BTreeSet<_>>() {
                self.put_by_as(p, e);
                if NOBODY_PLAYS.load(Relaxed) && p.source.stage == Stage::Compute {
                    self.put_by_forms(p, e);
                }
            }
        }
        done
    }
    /// The other forms play may want of a compute program: for many dispatches at once, and one that notes how far things went for the pictures between frames.
    /// Compiled and put by while nobody plays. (Asked for in play they were compiled beside it: some thirty in the first ten minutes, half a second to a second each.)
    fn put_by_forms(&self, p: &'static Program, edition: u8) {
        let Some(s) = self.shader(p) else { return };
        let lanes = if s.wave64 { 64 } else { self.options.subgroup_size };
        let mut l = vec![edition];
        if let Some((how, _)) = crate::moves::HOW.get()
            && matches!(p.moves(how), Some(shaders::Movers::Sprites(_)))
            && p.registers <= shaders::MOVES_WORDS
            && let Some(e) = p.edition_with(p.images(edition), true)
        {
            self.put_by_as(p, e);
            l.clear();
        }
        for e in l.into_iter().filter(|e| !p.of(*e).moves) {
            let v = Variant { images: if e == 0 { vec![] } else { p.of(e).images.clone() }, many: true, ..Default::default() };
            let _ = self.timed(p, &v, "many at once").and_then(|(_, m)| if !AGAIN.load(Relaxed) && self.g.compute_kept(&m, lanes) { Ok(()) } else { self.g.compute(&m, lanes).map(drop) });
        }
    }
    /// The sets of formats a vertex program's buffers are known to have, and will have by where they lie; none: nobody knows.
    fn likely_sets(&self, p: &'static Program) -> Vec<u16> {
        // (Both: until 2026-12-27 only the known ones where there were any, and a mesh of the ordinary kind had to wait where the program had been met with a rare one.)
        if p.source.stage == Stage::Vertex && FORMATS.load(Relaxed) {
            for w in self.shader(p).and_then(|s| s.formats.places().map(crate::rules::formats)).unwrap_or_default() {
                self.set(&p.sets, 0, &w);
            }
        }
        p.known_sets()
    }
    fn put_by_as(&self, p: &'static Program, edition: u8) -> bool {
        let (stage, again) = (p.source.stage, AGAIN.load(Relaxed));
        if stage == Stage::Compute {
            let (Some(m), Some(s)) = (self.module(p, edition), self.shader(p)) else { return false };
            let lanes = if s.wave64 { 64 } else { self.options.subgroup_size };
            let done = !again && self.g.compute_kept(m, lanes) || self.g.compute(m, lanes).map_err(|e| gpu::say(2, &format!("{}: {e}", p.name))).is_ok();
            m.let_go();
            return done;
        }
        let pixel = stage == Stage::Pixel;
        let one = |m: &Module, f: u16| {
            let d = self.part_of(m, if pixel { PIXEL_PART } else { FRONT_PART }, f, None);
            !again && self.g.part_kept(&d, pixel) || if pixel { self.g.part_pixel(&d) } else { self.g.part_front(&d) }.map_err(|e| gpu::say(2, &e)).is_ok()
        };
        // (Whose layouts are known from play, by its number.)
        let met = |n: u64| self.sets.read().before.contains(&n);
        // (The general form, which reads the formats while running, for all others: a mesh in a layout nobody foresaw takes that at once (`Planned::instead`); by the rules alone that was 66 of 2,398. It is
        // the dearest of all to compile, four times as dear as an exact one. Until 2026-12-27 it was left out where a layout was foreseen, and such a mesh had to wait; another port
        // found it the night before, 475582eb.)
        let general = !pixel && !met(p.hash);
        let sets = self.likely_sets(p);
        // (Where nothing but the depth counts one program stands in for all that place their vertices alike.)
        let stand = Some(()).filter(|_| p.family.depth && !pixel && edition == 0).and_then(|_| self.depth_alone(p, None));
        // (The static world's draws hand a program their pointer where it takes the caller's few words, `ahead`; who is drawn with one and who without isn't known before: `rules::forms`.)
        let table = p.source.usage.iter().find(|u| u.kind == shaders::program::usage::TABLE_OF_RESOURCES && u.register < 15).map(|u| u.register as u8);
        let flips = self.shader(p).filter(|_| pixel).map_or(0, |s| crate::rules::flips(p.family, s.targets, s.whole_targets));
        let mut done = true;
        for record in crate::rules::forms(p.family, stage, table) {
            let m = if record == NO_RECORD && flips == 0 { self.module(p, edition) } else { self.variant(p, edition, 0, flips, record) };
            let Some(m) = m else { return false };
            if let Some(s) = stand {
                for w in s.formats.places().map(crate::rules::formats).unwrap_or_default() {
                    self.set(&s.sets, 0, &w);
                }
                let k = s.sets.iter().map(|x| x.load(Acquire)).take_while(|x| *x != 0).map(|x| x as u16).collect::<Vec<_>>();
                if let Some(m) = self.variant(s.program, 0, POSITION, 0, record) {
                    k.iter().chain(Some(&0).filter(|_| k.is_empty() || !met(s.number))).for_each(|f| _ = one(m, *f));
                    m.let_go();
                }
            }
            // (With a stage behind it that isn't known here: it is made when it is drawn with.)
            done &= if !pixel && self.options.corner_stage { true } else { sets.iter().all(|f| one(m, *f)) && (!(general || sets.is_empty()) || one(m, 0)) };
            m.let_go();
        }
        done
    }

    /// What was in use at the end of the last session, from that file; what is at the end of this one goes there.
    pub fn keep_recent(&self, file: std::path::PathBuf) {
        let mut r = self.recent.lock();
        for l in std::fs::read_to_string(&file).unwrap_or_default().lines() {
            match l.split_once(' ').map(|(k, h)| (k, u64::from_str_radix(h, 16))) {
                Some(("d", Ok(h))) => drop(r.drawn.insert(h)),
                Some(("c", Ok(h))) => drop(r.dispatched.insert(h)),
                _ => {}
            }
        }
        r.file = Some(file);
    }
    /// What a start wants in its first minutes, from the logos to the first steps of a new game: made first, whatever came last in the session before. (A list of numbers our own test run wrote
    /// down, as `keep_recent` has them: the first launch of a new player waited for seven of them while the logos were shown, 2026-12-27.)
    pub fn know_first(&self, packed: &[u8]) {
        let t = miniz_oxide::inflate::decompress_to_vec_zlib(packed).ok().and_then(|b| String::from_utf8(b).ok()).unwrap_or_default();
        let mut r = self.recent.lock();
        r.first.extend(t.lines().filter_map(|l| u64::from_str_radix(l.trim(), 16).ok()));
        gpu::say(0, &format!("what a start wants first: {} pipelines and compute programs", r.first.len()));
    }
    /// Every second or so: what is drawn from now on is drawn then (`seconds` since the start). Every half minute that is written down.
    pub fn tick(&'static self, seconds: u32) {
        let before = self.now.swap(seconds, Relaxed);
        if !self.g.keeps() || before / 30 == seconds / 30 {
            return;
        }
        let drawn: Vec<u64> = self.pipelines.read().values().filter(|p| p.drawn.load(Relaxed) && p.last.load(Relaxed) + 180 > seconds).map(|p| self.as_kept(&p.key).number()).collect();
        let dispatched: Vec<u64> = self.by_hash.lock().values().filter(|p| p.source.stage == Stage::Compute && p.seen.load(Relaxed)).map(|p| p.hash).collect();
        let (n, file, early) = {
            let mut r = self.recent.lock();
            // (What was drawn in the first two minutes stays among them: the next start draws the same, logos, title and menus, however long this one is played. Until 2026-12-27 it was forgotten
            // after three minutes, and every start waited for some ten of them while the logos were shown.)
            if seconds < 135 {
                let before = r.early.len();
                r.early.extend(&drawn);
                if r.early.len() != before {
                    r.written = (0, 0);
                }
            }
            let n = (drawn.len(), dispatched.len());
            // (The title and its menus draw little: the place before them counts.)
            if drawn.len() < 200 || std::mem::replace(&mut r.written, n) == n {
                return;
            }
            (n, r.file.clone(), {
                let now: HashSet<u64> = drawn.iter().copied().collect();
                r.early.difference(&now).copied().collect::<Vec<_>>()
            })
        };
        let Some(file) = file else { return };
        std::thread::spawn(move || {
            let text: String = drawn.iter().chain(&early).map(|h| format!("d {h:016x}\n")).chain(dispatched.iter().map(|h| format!("c {h:016x}\n"))).collect();
            let new = file.with_extension("new");
            if let Err(e) = std::fs::write(&new, text).and_then(|()| std::fs::rename(&new, &file)) {
                gpu::say(1, &format!("which programs are in use can't be kept ({} and {}): {e}", n.0, n.1));
            }
        });
    }

    fn resting(&self) -> bool {
        (self.rests.load(Relaxed) || self.made.load(Relaxed) >= self.most.load(Relaxed)) && self.g.keeps() && self.g.caps.parts
    }
    /// A known pipeline's programs are compiled, if they aren't on the disk yet, and not held (`rests`). False: that can't be.
    fn rest(&self, k: &Key) -> bool {
        let Ok(d) = self.described(k) else { return false };
        let one = |m: &Module, kind: u8, f: u16| {
            let (d, pixel) = (self.part_of(m, kind, f, d.corners), kind == PIXEL_PART);
            let done = !AGAIN.load(Relaxed) && self.g.part_kept(&d, pixel) || if pixel { self.g.part_pixel(&d) } else { self.g.part_front(&d) }.map_err(|e| gpu::say(2, &e)).is_ok();
            m.let_go();
            done
        };
        d.vertex.is_some_and(|m| one(m, if d.wireframe { LINES_PART } else { FRONT_PART }, k.formats)) && d.pixel.is_none_or(|m| one(m, PIXEL_PART, 0))
    }

    /// A dispatch wants the pipeline of a compute program's edition: a helper makes it before anything else, and what waits for it is the frame's
    /// commands (`tape::Made::Later`), not the game's thread. False: it couldn't be made.
    pub fn want(&self, p: &'static Program, edition: u8) -> bool {
        if let Some(x) = p.of(edition).compute.get() {
            return x.is_some();
        }
        let bit = 1u8 << edition;
        if p.wanted.fetch_or(bit, Relaxed) & bit == 0 {
            self.wanted.lock().push((p, edition));
            // (Under the queue's lock, so that no helper misses it on its way to sleep.)
            let _q = self.queue.lock();
            self.more.notify_one();
        }
        true
    }

    /// A compute program's edition that does many dispatches at once (`shaders::Variant::many`); None: there is none, or not yet (it is asked for, and nobody
    /// waits for it).
    pub fn many(&self, p: &'static Program, edition: u8) -> Option<&Pipeline> {
        let x = p.of(edition);
        if let Some(m) = x.many.get() {
            return m.as_ref();
        }
        if !x.moves && !x.many_asked.swap(true, Relaxed) {
            self.manies.lock().push_back((p, edition));
            let _q = self.queue.lock();
            self.more.notify_one();
        }
        None
    }
    fn make_many(&self, p: &'static Program, edition: u8) {
        let x = p.of(edition);
        x.many.get_or_init(|| {
            let v = Variant { images: if edition == 0 { vec![] } else { x.images.clone() }, many: true, ..Default::default() };
            let (s, m) = self.timed(p, &v, "many at once").map_err(|e| gpu::say(1, &format!("{}: {e}", p.name))).ok()?;
            told(
                || format!("the compute program {}, edition {edition}, many at once", p.name),
                || self.g.compute(&m, if s.wave64 { 64 } else { self.options.subgroup_size }).map_err(|e| gpu::say(1, &format!("{}, many at once: {e}", p.name))).ok(),
            )
        });
    }

    /// The edition of a program that moves things which notes how far each went, for images as `edition` has them: None as long as it isn't made (it is asked for,
    /// and nobody waits for it).
    pub fn moving(&self, p: &'static Program, edition: u8) -> Option<u8> {
        let e = p.edition_with(p.images(edition), true)?;
        match p.of(e).compute.get() {
            Some(x) => x.is_some().then_some(e),
            None => {
                self.want(p, e);
                None
            }
        }
    }

    /// A compute program's pipeline with probes in it, for looking for faults.
    pub fn with_probes(&self, p: &Program, at: &[(u32, Option<u16>)], lanes: &[(u16, u32)], sets: &[(u32, u16, u32)]) -> Result<Pipeline, String> {
        let s = p.source.translate(&self.options, &Variant { images: p.images(p.edition()).to_vec(), probes: at.to_vec(), probe_lanes: lanes.to_vec(), probe_sets: sets.to_vec(), ..Default::default() })?;
        self.g.compute(&self.g.module(&s.spirv)?, if s.wave64 { 64 } else { self.options.subgroup_size })
    }

    /// A program met so far, by the hash of its code (the one names show; tests).
    pub fn by_code(&self, code: u64) -> Option<&'static Program> {
        self.by_hash.lock().values().find(|p| p.code == code).copied()
    }

    /// A vertex program's module with probes (`watch::probe`).
    pub fn vertex_with_probes(&self, p: &Program, at: &[(u32, Option<u16>)], lanes: &[(u16, u32)], sets: &[(u32, u16, u32)]) -> Result<Module, String> {
        let s = p.source.translate(&self.options, &Variant { images: p.images(p.edition()).to_vec(), probes: at.to_vec(), probe_lanes: lanes.to_vec(), probe_sets: sets.to_vec(), ..Default::default() })?;
        self.g.module(&s.spirv)
    }

    /// Something has waited for a pipeline since then; what it was for is said where the player sees the wait.
    pub(crate) fn note(&self, t: std::time::Instant, what: impl FnOnce() -> String) {
        let d = t.elapsed();
        self.waited.0.fetch_add(1, Relaxed);
        self.waited.1.fetch_add(d.as_micros() as u64, Relaxed);
        if d.as_millis() >= if WHOLE.load(Relaxed) { 4 } else { 100 } {
            gpu::say(1, &format!("{} ms were waited for the pipeline of {}", d.as_millis(), what()));
        }
    }

    /// What a translation says, without its words, and its module, which asks for them when something has to be compiled.
    /// Slow ones are told. (They took 17 ms on average while every one waited for the process heap's lock; 2 since.)
    fn timed(&self, p: &Program, v: &Variant, what: &str) -> Result<(Shader, Module), String> {
        let t = std::time::Instant::now();
        let v = &self.whole_variant(p, v);
        let kept = self.translations.get().and_then(|k| Some((k, k.key(&p.source, v)?)));
        let (s, n, key) = match kept.and_then(|(k, key)| Some((k.said(key)?, key))) {
            Some(((s, n), key)) => (s, n as usize, Some(key)),
            None => {
                let mut s = p.source.translate(&self.options, v)?;
                let n = s.spirv.len();
                // (`GNM_SPIRV_HASHES=<file>`: each new translation's program, variant and words' hash appended there, to see whether two runs
                // make the same words: the driver knows a program only by them.)
                static HASHES: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
                if let Some(f) = HASHES.get_or_init(|| std::env::var("GNM_SPIRV_HASHES").ok().and_then(|f| std::fs::OpenOptions::new().create(true).append(true).open(f).ok()).map(Mutex::new)) {
                    use std::io::Write;
                    let _ = writeln!(f.lock(), "{:016x} {what} {:?} {:016x} {n}", p.hash, v.record, fnv(0xcbf2_9ce4_8422_2325, &s.spirv));
                }
                match kept {
                    Some((k, key)) => {
                        k.put(key, &mut s);
                        (s, n, Some(key))
                    }
                    None => (s, n, None),
                }
            }
        };
        if what == "default" {
            p.size.store(n, Relaxed);
        }
        let (hash, own) = (p.hash, v.clone());
        let again = move || {
            let s = *ALL.get()?;
            let p = s.by_hash.lock().get(&hash).copied()?;
            s.words(p, &own)
        };
        // (Its number: the same program, variant, options and translator.)
        let m = match key {
            Some(k) => self.g.module_later(fnv(k, &[crate::translations::version() as u32, (crate::translations::version() >> 32) as u32]), again),
            None => self.g.module(&s.spirv)?.with_words(again),
        };
        static TOLD: AtomicUsize = AtomicUsize::new(0);
        if t.elapsed().as_millis() >= 50 && TOLD.fetch_add(1, Relaxed) < 20 {
            gpu::say(1, &format!("{} ({what}): translated in {} ms, {n} words", p.name, t.elapsed().as_millis()));
        }
        Ok((Shader { spirv: Vec::new(), ..s }, m))
    }

    /// A program for a special use. (`missing` `POSITION`: only what a vertex program's position needs.)
    fn variant(&self, p: &'static Program, edition: u8, missing: u32, flip: u8, record: u8) -> Option<&'static Module> {
        let k = (p as *const Program as usize, missing, flip, edition, record);
        if let Some(m) = self.variants.lock().get(&k) {
            return m.as_ref();
        }
        let images = p.images(edition).to_vec();
        let last = [(LAST, true), (LAST_SMALL, false)].iter().find(|x| x.0 == record).map(|x| x.1);
        let position = missing == POSITION;
        let missing = if position { 0 } else { missing };
        let (inside, register) = (record < LAST_SMALL && record & INSIDE != 0, record & !INSIDE);
        let v = Variant { missing_inputs: missing, flip_targets: flip, images, record: (record < LAST_SMALL).then_some(register), last, position, inside, ..Default::default() };
        let t = std::time::Instant::now();
        let m = self.timed(p, &v, "variant").map(|x| x.1).map_err(|e| gpu::say(2, &format!("{}: {e}", p.name))).ok();
        self.spent[2].fetch_add(1, Relaxed);
        self.spent[3].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        // (Why: inputs the vertex program doesn't hand over, targets of the other kind of number, a counted draw's pointer.)
        for (i, why) in [missing != 0, flip != 0, record != NO_RECORD].into_iter().enumerate() {
            if why {
                self.spent[4 + i].fetch_add(1, Relaxed);
            }
        }
        self.variants.lock().entry(k).or_insert_with(|| Box::leak(Box::new(m))).as_ref()
    }

    /// The variant of a program its counted draws take, for the helpers to make ahead with its part. (A section of the static
    /// world names its programs before they are drawn; on a first visit frames waited for these variants.) The draw's own pointer
    /// goes where the program takes the caller's few words, the register the engine's table of slots names too (the same in all
    /// 5.9 million bindings of run 20261217-083430).
    /// (`formats`: the set a vertex program's buffers have there.)
    pub fn ahead(&self, p: &'static Program, formats: u16) {
        let Some(u) = p.source.usage.iter().find(|u| u.kind == shaders::program::usage::TABLE_OF_RESOURCES && u.register < 15) else { return };
        let pixel = p.source.stage == Stage::Pixel;
        self.ahead.lock().push_back((p, u.register, pixel, if pixel { 0 } else { formats }, false));
        let _q = self.queue.lock();
        self.more.notify_one();
    }

    /// The same for a vertex program's stand-in.
    pub fn ahead_alone(&self, s: &Stand, formats: u16) {
        let Some(u) = s.program.source.usage.iter().find(|u| u.kind == shaders::program::usage::TABLE_OF_RESOURCES && u.register < 15) else { return };
        self.ahead.lock().push_back((s.program, u.register, false, formats, true));
        let _q = self.queue.lock();
        self.more.notify_one();
    }

    /// Who draws in a vertex program's place where nothing but the depth counts, with that pixel program or none; None: it draws itself (it isn't
    /// understood, or the pixel program drops pixels).
    pub fn depth_alone(&self, v: &'static Program, p: Option<&'static Program>) -> Option<&'static Stand> {
        if !ALONE.load(Relaxed) || !p.is_none_or(|p| *p.idle.get_or_init(|| shaders::sameness::of(&p.source).is_ok_and(|d| d.idle()))) {
            return None;
        }
        *v.stand.get_or_init(|| {
            let d = shaders::sameness::of(&v.source).ok().filter(|d| !d.needs.is_empty())?;
            // (Where it takes the caller's few words and an indirect draw's first instance: the same, or another one stands in.)
            let table = v.source.usage.iter().find(|u| u.kind == shaders::program::usage::TABLE_OF_RESOURCES).map_or(u32::MAX, |u| u.register as u32);
            let n = fnv(d.position, &[table, v.instance_register.map_or(u32::MAX, |r| r as u32)]);
            if let Some(s) = self.stands.lock().get(&n) {
                return Some(*s);
            }
            let s = self.timed(v, &Variant { position: true, ..Default::default() }, "default").map_err(|e| gpu::say(1, &format!("{}: {e}", v.name))).ok()?.0;
            let made: &'static Stand = Box::leak(Box::new(Stand { program: v, formats: s.formats, sets: Default::default(), number: n, position: d.position }));
            let known = self.sets.read().known.get(&n).cloned();
            for w in known.into_iter().flatten().filter(|w| w.len() == made.formats.len()) {
                self.set(&made.sets, n, &w);
            }
            Some(*self.stands.lock().entry(n).or_insert(made))
        })
    }
    /// How many vertex programs stand in for others so far.
    pub fn stands(&self) -> usize {
        self.stands.lock().len()
    }
    /// `formats` for a draw with a stand-in.
    #[inline]
    pub fn formats_alone(&self, s: &'static Stand, user: &[u32], core: &crate::Core) -> u16 {
        if FORMATS.load(Relaxed) && !s.formats.is_empty() { self.found(&s.formats, &s.sets, s.number, user, core) } else { 0 }
    }

    /// The slot of a draw's pipeline; a helper begins making it if it is new.
    pub fn graphics(&self, k: &Key) -> &'static Planned {
        self.plan(k, true)
    }

    /// The slot of a pipeline, planned for a draw (first in the helpers' line) or from the store (last).
    fn plan(&self, k: &Key, drawn: bool) -> &'static Planned {
        // (One that was held ready is drawn too: until 2026-12-27 only those made for their first draw counted, and with all held ready no session wrote down what it drew.)
        let fresh = |p: &'static Planned| drawn && !p.drawn.load(Relaxed) && !p.drawn.swap(true, Relaxed) && p.made.get().is_none();
        if let Some(&p) = self.pipelines.read().get(k) {
            if drawn {
                p.last.store(self.now.load(Relaxed), Relaxed);
            }
            if !fresh(p) {
                return p;
            }
            self.slots.lock().push_back(p);
            let _q = self.queue.lock();
            self.more.notify_one();
            return p;
        }
        let mut l = self.pipelines.write();
        if let Some(&p) = l.get(k) {
            drop(l);
            if fresh(p) {
                self.slots.lock().push_back(p);
                let _q = self.queue.lock();
                self.more.notify_one();
            }
            return p;
        }
        let s: &'static Planned = Box::leak(Box::new(Planned { key: *k, made: OnceLock::new(), instead: OnceLock::new(), drawn: std::sync::atomic::AtomicBool::new(drawn), last: AtomicU32::new(self.now.load(Relaxed)) }));
        l.insert(*k, s);
        drop(l);
        if drawn {
            self.slots.lock().push_back(s);
        } else if self.soon(&self.as_kept(k)) {
            self.later.lock().push_front(s);
        } else {
            self.later.lock().push_back(s);
        }
        // (Under the queue's lock, so that no helper misses it on its way to sleep.)
        let _q = self.queue.lock();
        self.more.notify_one();
        s
    }

    /// It was drawn with lately, or any start draws with it.
    fn soon(&self, k: &Kept) -> bool {
        let (n, r) = (k.number(), self.recent.lock());
        r.first.contains(&n) || r.drawn.contains(&n)
    }

    /// What such a part is made for.
    fn part_of<'a>(&self, m: &'a Module, kind: u8, formats: u16, between: Option<&'a gpu::Between>) -> PipelineDesc<'a> {
        let mut d = PipelineDesc { samples: 1, clamp_depth: true, wireframe: kind == LINES_PART, ..Default::default() };
        if kind == PIXEL_PART {
            d.pixel = Some(m);
        } else {
            d.vertex = Some(m);
            d.corners = between;
            d.vertex_constants = self.words_of(formats);
        }
        d
    }

    /// A module's part of pipelines, made now if it isn't yet; `formats`: a vertex program's for buffers with that set of them; `between`: the stage behind it.
    fn part(&self, m: &Module, kind: u8, formats: u16, between: Option<&gpu::Between>) -> Option<Arc<Part>> {
        let key = (m as *const Module as usize, kind, formats, between.map_or(0, |b| b.key()));
        if let Some(p) = self.parts.read().get(&key) {
            return Some(p.clone());
        }
        let d = self.part_of(m, kind, formats, between);
        let p = if kind == PIXEL_PART { self.g.part_pixel(&d) } else { self.g.part_front(&d) };
        let p = Arc::new(p.map_err(|e| gpu::say(2, &e)).ok()?);
        // (Another part of it is rarely wanted: wireframe.)
        m.let_go();
        Some(self.parts.write().entry(key).or_insert(p).clone())
    }

    /// A draw's pipeline joined from parts; None: one of them can't be had.
    fn join(&self, d: &PipelineDesc, formats: u16) -> Result<Pipeline, String> {
        let input = {
            let mut l = self.inputs.lock();
            match l.get(&d.topology) {
                Some(p) => p.clone(),
                None => {
                    let p = Arc::new(self.g.part_input(&PipelineDesc { topology: d.topology, ..Default::default() })?);
                    l.insert(d.topology, p.clone());
                    p
                }
            }
        };
        let ready = |m: &Module, k, f| self.parts.read().contains_key(&(m as *const Module as usize, k, f, if k == FRONT_PART { d.corners.map_or(0, |b| b.key()) } else { 0 }));
        if !d.vertex.is_some_and(|m| ready(m, FRONT_PART, formats)) || !d.pixel.is_none_or(|m| ready(m, PIXEL_PART, 0)) {
            self.parts_waited.fetch_add(1, Relaxed);
        }
        let t = std::time::Instant::now();
        let front = self.part(d.vertex.ok_or("no vertex program")?, if d.wireframe { LINES_PART } else { FRONT_PART }, formats, d.corners).ok_or("no part of the vertex program")?;
        let pixel = match d.pixel {
            Some(m) => self.part(m, PIXEL_PART, 0, None),
            None => self.no_pixel.get_or_init(|| self.g.part_pixel(&PipelineDesc { samples: 1, ..Default::default() }).map(Arc::new).map_err(|e| gpu::say(2, &e)).ok()).clone(),
        }
        .ok_or("no part of the pixel program")?;
        self.spent[1].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        let output = {
            let mut formats = [Format::NONE; 9];
            formats[..8].copy_from_slice(&d.colors);
            formats[8] = d.depth;
            let key = (formats, d.blend);
            let mut l = self.outputs.lock();
            match l.get(&key) {
                Some(p) => p.clone(),
                None => {
                    let p = Arc::new(self.g.part_output(&PipelineDesc { colors: d.colors, depth: d.depth, blend: d.blend, samples: 1, ..Default::default() })?);
                    l.insert(key, p.clone());
                    p
                }
            }
        };
        let t = std::time::Instant::now();
        let r = self.g.join([input, front, pixel, output], d.bindable);
        self.joined.0.fetch_add(1, Relaxed);
        self.joined.1.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        r
    }

    /// What a pipeline is made of.
    fn described(&self, k: &Key) -> Result<PipelineDesc<'_>, String> {
        // SAFETY: programs are never freed; the key was made from references to them.
        let (v, p): (&'static Program, Option<&'static Program>) = unsafe { (&*(k.vertex as *const Program), (k.pixel as *const Program).as_ref()) };
        let t = std::time::Instant::now();
        let vs = self.shader(v).ok_or_else(|| format!("{}: no vertex program", v.name))?;
        let vm = if k.probed & 1 != 0 {
            // (A vertex program probed now: `watch::vertex_probing`.)
            crate::watch::vertex_probed(self, v)
        } else if k.alone {
            self.variant(v, 0, POSITION, 0, k.record[0])
        } else if k.record[0] == NO_RECORD {
            self.module(v, k.editions[0])
        } else {
            self.variant(v, k.editions[0], 0, 0, k.record[0])
        };
        let vm = vm.ok_or_else(|| format!("{}: no vertex program", v.name))?;
        // (What lies beyond the near or far plane is drawn with the depth held there.)
        // (The static world's buckets, the counted draws with a pointer of their own, may be drawn by commands the card makes
        // itself: their pipelines may be in its sets, `generated`.)
        let bindable = k.record[0] != NO_RECORD;
        let mut d = PipelineDesc { vertex: Some(vm), vertex_constants: self.words_of(k.formats), depth: k.depth, colors: k.colors, topology: k.topology, samples: 1, wireframe: k.lines, clamp_depth: true, bindable, ..Default::default() };
        let mut written = 0;
        if k.alone && !BARE.load(Relaxed) {
            d.pixel = self.idle.get_or_init(|| self.g.module(&include_bytes!("own/idle.spv").chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<_>>()).map_err(|e| gpu::say(2, &e)).ok()).as_ref();
        }
        if let Some(p) = p {
            let ps = self.shader(p).ok_or_else(|| format!("{}: no pixel program", p.name))?;
            written = ps.targets;
            let missing = ps.inputs & !vs.outputs;
            let mut flip = 0u8;
            for i in 0..8 {
                if ps.targets >> i & 1 != 0 && k.colors[i] != Format::NONE && whole(k.colors[i]) != (ps.whole_targets >> i & 1 != 0) {
                    flip |= 1 << i;
                }
            }
            d.pixel = if k.probed & 2 != 0 {
                // (A pixel program probed now: `watch::vertex_probing` names any program.)
                crate::watch::vertex_probed(self, p)
            } else if missing == 0 && flip == 0 && k.record[1] == NO_RECORD {
                self.module(p, k.editions[1])
            } else {
                self.variant(p, k.editions[1], missing, flip, k.record[1])
            };
            if d.pixel.is_none() {
                return Err(format!("{}: no pixel program", p.name));
            }
            d.corners = self.between(k, v, p);
        }
        self.spent[0].fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        for i in 0..8 {
            let mask = k.mask >> (4 * i) & 15;
            d.blend[i] = blend(k.blend[i], if written >> i & 1 != 0 { mask as u8 } else { 0 });
            if k.colors[i] == Format::NONE || whole(k.colors[i]) {
                d.blend[i].enable = false;
            }
        }
        Ok(d)
    }

    /// What of a pipeline isn't among what was prepared, for the log.
    fn lacks(&self, k: &Key, d: &PipelineDesc) -> String {
        let front = |f: u16| d.vertex.is_some_and(|m| self.g.part_kept(&self.part_of(m, if d.wireframe { LINES_PART } else { FRONT_PART }, f, d.corners), false));
        let mut l = String::new();
        if !front(k.formats) {
            l += &format!("; not there: its vertex program for {:x?}{}", self.words_of(k.formats), if k.formats != 0 && front(0) { "" } else { " and in general" });
        }
        if d.pixel.is_some_and(|m| !self.g.part_kept(&self.part_of(m, PIXEL_PART, 0, None), true)) {
            l += &format!("; not there: its pixel program, edition {}", k.editions[1]);
        }
        l
    }

    pub(crate) fn make(&self, k: &Key) -> Result<Pipeline, String> {
        // SAFETY: as above.
        let (v, p): (&'static Program, Option<&'static Program>) = unsafe { (&*(k.vertex as *const Program), (k.pixel as *const Program).as_ref()) };
        let d = self.described(k)?;
        self.made.fetch_add(1, Relaxed);
        // (Where the driver can't join a program's halves it is made in one piece.)
        let lacks = if WHOLE.load(Relaxed) { self.lacks(k, &d) } else { String::new() };
        let r = told(
            || format!("the pipeline of {} with {}: {}{lacks}", v.name, p.map_or("no pixel program", |p| &p.name), self.as_kept(k).said()),
            || {
                if self.g.caps.parts {
                    self.join(&d, k.formats).or_else(|e| {
                        gpu::say(1, &format!("{} with {}: {e}; made in one piece", v.name, p.map_or("no pixel program", |p| &p.name)));
                        self.g.graphics(&d)
                    })
                } else {
                    self.g.graphics(&d)
                }
            },
        );
        self.g.told_beside(|| format!("the pipeline of {} with {}", v.name, p.map_or("no pixel program", |p| &p.name)));
        if r.is_ok() {
            self.kept(k);
        }
        r.map_err(|e| format!("{} with {}: {e}", v.name, p.map_or("no pixel program", |p| &p.name)))
    }
}

/// Whether a format's numbers are whole ones.
pub fn whole(f: Format) -> bool {
    matches!(f.0, 3 | 4 | 7 | 8 | 12 | 14 | 17 | 18 | 25 | 30 | 32 | 36 | 38 | 42 | 43 | 50 | 52 | 57 | 59 | 62 | 64)
}

/// CB_BLENDn_CONTROL and a target's channel mask.
fn blend(w: u32, mask: u8) -> Blend {
    let op = |v: u32| [1u8, 2, 4, 5, 3][(v & 7).min(4) as usize];
    let factor = |v: u32| (v & 31) as u8 + 1;
    let color = [factor(w), factor(w >> 8), op(w >> 5)];
    let alpha = if w >> 29 & 1 != 0 { [factor(w >> 16), factor(w >> 24), op(w >> 21)] } else { color };
    Blend { enable: w >> 30 & 1 != 0, color, alpha, mask }
}

/// Compute programs made before the store's pipelines and the other programs' parts (`Programs::computes`); `SOTC_COMPUTE_FIRST=0`: in
/// the programs' line, as before 2026-12-22 (to compare starts).
fn compute_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("SOTC_COMPUTE_FIRST").is_ok_and(|v| v == "0"))
}

/// (Trial, `SOTC_COMPUTE_LATER=1`) a dispatch leaves its pipeline to the helpers and the frame's commands wait for it
/// (`Programs::want`): the frame's missing pipelines made side by side, not one after another on the game's thread. First starts
/// stood still 14 and 20 s instead of 27 and 30, but two of four such starts hung while loading (every thread of the game waiting
/// for a job that never came, the frame builder and the card idle: runs 20261222-070958, -074423): off until that is understood.
pub fn compute_later() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_COMPUTE_LATER").is_ok_and(|v| v == "1"))
}

/// Programs of the game's that a PC's card trips over, mended as they are loaded. (They keep the numbers they are known by.)
///
/// `VirtualGeometryAmbientSound` works out what grows about the listener, for the sound of leaves, whenever the camera comes to another cell of seven metres: every triangle of the ground is looked at for
/// each of nineteen cells, and each group of 64 adds what it found to its cell's number, by trying until no other group was faster. Nearly all find nothing and add that too. A console runs some hundred
/// groups side by side, this card thousands, all at the same number: 14 to 26 ms at a stroke, and the opening's scene in the forest by night stood still a dozen times (2026-12-27). A group that found
/// nothing leaves the number alone now: where its first lane goes on alone, the branch for the others gives its place to a look at what was counted (what follows does nothing without a lane, as after
/// the branch).
fn mend(code: u64, words: &mut [u32]) {
    if code == 0x36b6_427b_4ad4_d34a && words.get(0x698 / 4).is_some_and(|w| w >> 16 == 0xBF88) {
        // v_cmpx_ne_u32 vcc, 0, v10
        words[0x698 / 4] = 0x7DAA_1480;
    }
}

/// (Trial, `SOTC_COMPUTE_ORDER=loaded`) compute programs made in the order the game loads them instead of the largest first.
fn loaded_order() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_COMPUTE_ORDER").is_ok_and(|v| v == "loaded"))
}
