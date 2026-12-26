//! PS4 shader programs to SPIR-V, one translation per program: the program follows its own pointers through memory, as on the
//! console, and textures are numbers in one large table (docs/native/PLAN.md, section 2).
//!
//! What a program finds on the card (set 0):
//! - binding 0 `IMAGES`: every texture that is read, of whatever shape; its number stands in the last word of its T#, less
//!   the first level the T# names (a texture has an entry for each of its levels: from that level to the last);
//! - binding 1 `STORAGE`: the same numbers for images that are written (an entry is that one level);
//! - binding 2 `SAMPLERS`: the number stands in bits 12 to 29 of the S#'s last word, unused on the console;
//! - binding 3 `GLOBALS`: rows of four words: `WINDOWS` rows that turn addresses of the game into the card's, then
//!   `ROW_ZEROS` and `ROW_IMAGES`;
//! - bindings 4 `IMAGES_ARRAYS` and 5 `STORAGE_ARRAYS`: the same numbers once more, seen as arrays (of flat images or cubes):
//!   the console's programs read one layer of an array without saying that it is one, here the two are different things;
//! - push constants: the 16 user registers of the vertex or compute program, then the pixel program's 16.

mod emit;
pub mod program;
pub mod keep;
pub mod sameness;
pub use emit::{Class, Shape};
pub use program::{Parameter, Program, Stage};

pub const IMAGES_BINDING: u32 = 0;
pub const STORAGE_BINDING: u32 = 1;
pub const SAMPLERS_BINDING: u32 = 2;
pub const GLOBALS_BINDING: u32 = 3;
pub const IMAGES_ARRAYS_BINDING: u32 = 4;
pub const STORAGE_ARRAYS_BINDING: u32 = 5;
/// Where a draw's own pointer goes from the vertex to the pixel program (`Variant::record`); no program of the game uses it.
// (The game's programs hand on parameters 0 to 6 and 15 to 21, `examples/semantics.rs`; 31 would go beyond the 128 components
// that cards guarantee for a vertex program's outputs, counted with its position.)
pub const RECORD_LOCATION: u32 = 22;
/// The T#'s word that holds the texture's number.
pub const TEXTURE_WORD: u32 = 7;
/// Where the sampler's number stands in the S#'s last word.
pub const SAMPLER_SHIFT: u32 = 12;
pub const SAMPLER_MASK: u32 = 0xFFF;
/// Entries for 4 GiB of the game's addresses each, found by the low bits of an address's upper half: words 0 and 1 of an
/// entry's row are the card's address of where those 4 GiB begin (64 bits); the address's lower half is added. Words 2 and 3:
/// where what is shown of them ends, 64 bytes early.
pub const WINDOWS: u32 = 64;
/// Words 0 and 1: the card's address of at least 16 bytes of zeros.
pub const ROW_ZEROS: u32 = WINDOWS;
/// Word 0: the last entry of the image tables; word 1: what to add to the level of detail of textures (a float).
pub const ROW_IMAGES: u32 = WINDOWS + 1;
pub const GLOBALS_ROWS: u32 = WINDOWS + 2;
/// Two rows behind those, which only the programs of a frame's last steps know of (`Variant::last`; in the others' words they don't
/// appear, so that nothing compiled is made anew for them): how large the picture is drawn, as a share of the screen's size (two
/// floats), the number of the large picture; and the two numbers it stands in for.
pub const ROW_LAST: u32 = GLOBALS_ROWS;
/// One more, for programs that write down which level of a texture they would like (`Options::wishes`, `emit::images::wish`): the card's address of a list with a word
/// for each entry of the images' table (words 0, 1), and which pixels do it now (word 2).
pub const ROW_WISHES: u32 = ROW_LAST + 2;
/// And one for cards with little memory (`Options::heat`): the card's address of a table with a row for each page of the windows whose data may lie anywhere (words 0, 1). A row is where the
/// page's data lies for the card (48 bits) and the number of what lies there (16 bits); the first one, which nobody's data has, stands for all other memory.
pub const ROW_PAGES: u32 = ROW_WISHES + 1;
/// Those windows, two of them: the upper half of their addresses without its last bit. (`gnm::still`.)
pub const STILL: u32 = 0x1D;
pub const PAGE_SHIFT: u32 = 15;
pub const PAGES: u32 = 2 << (32 - PAGE_SHIFT);
/// Before the list of wishes a word for each such number, set to zero once a program reads what it stands for (0: all else).
pub const HEAT_WORDS: u32 = 1 << 16;
pub const HEAT_BYTES: u32 = HEAT_WORDS * 4;
/// A wish: levels counted from the entry's own, in eighths, from so many above it on.
pub const WISH_STEPS: f32 = 8.0;
pub const WISH_ABOVE: f32 = 8.0;

/// Formatted loads a compute program needs for their decoding to be called (`Options::formats_called_from`): four. 2026-12-22, a
/// free card: the fur's placement has 34 to 40 and its pipelines are made in 0.19 to 0.21 s called against 0.47 to 0.49 s copied
/// (no cache knowing them); 2,611 of the 2,994 compute programs with any have one, mostly particles', whose pipelines are made 15 to
/// 20 % faster copied and whose calls only cost the card: called in every compute program the plain's frames took 5.01 ms (median,
/// seven runs), never called 4.91 ms (seven), called from four loads 4.92 ms (three; alternating, the card 94 to 95 % busy).
pub const FORMATS_CALLED_FROM: u32 = 4;

/// `FORMATS_CALLED_FROM`, or `SOTC_FORMATS_CALLED_FROM` when set (0: never called), for comparing what the card takes.
pub fn formats_called_from() -> u32 {
    std::env::var("SOTC_FORMATS_CALLED_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(FORMATS_CALLED_FROM)
}

/// What a card can do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Options {
    /// Pixel programs can read a triangle's corners (VK_KHR_fragment_shader_barycentric).
    pub barycentric: bool,
    /// They can't, and a stage of our own before them hands the corners on (`Corners`).
    pub corner_stage: bool,
    /// Lanes of a subgroup in compute programs.
    pub subgroup_size: u32,
    /// VK_KHR_shader_maximal_reconvergence.
    pub max_reconverge: bool,
    /// Pixel programs can ask the other three pixels of their block of 2x2 (the quad operations of Vulkan 1.1, in that stage).
    pub quads: bool,
    /// Tiny floats can be taken as zero, as the console does.
    pub denorm_flush32: bool,
    /// Programs say that numbers may be infinite or none. Else a driver may take it that they never are; NVIDIA's for the RTX 20 to 40 keeps to it all the same, others don't: the owner's
    /// another port had a black tunnel on RTX 50 cards from that.
    pub keep_nan: bool,
    /// Bytes of group memory a compute program may have.
    pub group_memory: u32,
    /// Addresses outside what the windows show read zeros instead of losing the device.
    pub guard: bool,
    /// Formatted loads whose format the V# names: how many a compute program needs for their decoding to be one function it calls,
    /// which the driver is asked not to copy into each (`emit::memory::functions`, `fetch`); 0: decoded at each load in every
    /// program, as before 2026-12-22. Other programs decode at each load either way. `formats_called_from()`.
    pub formats_called_from: u32,
    /// Wave mode as before 2026-12-23: every scalar branch voted on and every lane read exchanged alone (to compare;
    /// `emit::uniform::uniform_scc_branches`, `lane_read_runs`).
    pub wave_votes: bool,
    /// Programs write down, for a few of the pixels, which level of each texture they read they would like: what the console's card counts
    /// by itself. Pixel programs only where the depth test may come first all the same: the main picture's materials all let it.
    pub wishes: bool,
    /// For cards with little memory, whose meshes lie on the card or in the PC's memory, by whether they are read: vertex and compute programs look up where a buffer of those windows lies
    /// (`ROW_PAGES`, `emit::memory::sharp`), and a few vertices and lanes of each frame write down which they read (`emit::memory::marks`).
    pub heat: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { barycentric: true, corner_stage: false, subgroup_size: 32, max_reconverge: true, quads: true, denorm_flush32: true, keep_nan: true, group_memory: 48 << 10, guard: true, formats_called_from: FORMATS_CALLED_FROM, wave_votes: false, wishes: false, heat: false }
    }
}

/// What a program's file doesn't say and its use does; nothing set for nearly all programs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Variant {
    /// Pixel programs: semantics the vertex program drawn with doesn't hand over.
    pub missing_inputs: u32,
    /// Pixel programs: targets whose kind of number is the other one than the export format suggests.
    pub flip_targets: u8,
    /// Images that are something else than their use suggests (resource number, shape, kind of number).
    pub images: Vec<(u32, Shape, Class)>,
    /// Many draws in one go, whose arguments the card wrote: the first of the two user registers that hold a draw's own
    /// pointer. A vertex program finds there the card's address of a list of such pointers instead, takes the one of its draw's
    /// number, and hands it on at location `RECORD_LOCATION`; a pixel program takes what it is handed.
    pub record: Option<u8>,
    /// Pixel programs of a frame's last steps, drawn at the screen's size while all before them is smaller (upscaling): a point's
    /// place is told in the points of the picture as drawn. `true`: where they look at that picture they get the large one.
    pub last: Option<bool>,
    /// Compute programs that move things: they note how far each went (`emit::moves`).
    pub moves: Option<Moves>,
    /// What it reads isn't files' textures: it isn't asked for its wishes (`Options::wishes`).
    pub unasked: bool,
    /// Vertex programs drawn with where nothing but the depth counts: only what the position needs of them (`sameness::Does::needs`).
    pub position: bool,
    /// Decals' pixel programs drawn many in one go: they leave out the points outside their box themselves (`emit::inside`).
    pub inside: bool,
    /// Compute programs dispatched many times at once, a few groups each: one dispatch does them all (`emit::memory::many`). Its first two registers are the
    /// card's address of a table of the dispatches (`MANY_WORDS` each: their registers, then how many groups in each direction), the next two that of a list with
    /// a word for each group: which dispatch it belongs to (lower half) and which of its groups it is (upper half).
    pub many: bool,
    /// For looking for faults: before the instruction at each of these places (bytes) count the lanes at work, and keep a
    /// register (from 256 on a vector register) of one of them. Two words each in the buffer `ROW_IMAGES` names in words 2, 3.
    pub probes: Vec<(u32, Option<u16>)>,
    /// The probes count and keep only lanes whose vector registers hold these values (register, value), all of them: one pixel
    /// of a compute program that keeps its coordinates in registers, say.
    pub probe_lanes: Vec<(u16, u32)>,
    /// For looking for faults: before the instruction at each place (bytes) a register (from 256 on a vector register, of every
    /// active lane) is given a value, to see what a value changes downstream.
    pub probe_sets: Vec<(u32, u16, u32)>,
}

/// How a game's programs that move things are built: the pointers of the registers' table that may lead to the table of their lists, and where in that table the V#s
/// stand of the things as the frame before left them, of the records for the draws, and of the things as this frame leaves them. Things and records both begin
/// with a place, three floats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Moves {
    pub tables: [u32; 2],
    pub before: u32,
    pub record: u32,
    pub after: u32,
    /// The records of those that are drawn as models: they hold where a thing was besides, nothing need be noted.
    pub models: u32,
}

/// What a program that moves things draws (`Program::moves`), and which pointer of its registers' table leads to the table of their lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Movers {
    Sprites(u32),
    Models(u32),
}

/// Words of a dispatch in the table `Variant::many` reads.
pub const MANY_WORDS: u32 = 20;

pub use emit::corners::Corners;
pub use emit::moves::WORDS as MOVES_WORDS;
pub use emit::{ANY, ANY_FORMAT, FORMAT_BITS, Formats, How, ImageUse, Look, MOST_FORMATS, Named, Reach, Source, Touch};

/// A translated program.
#[derive(Clone, Debug)]
pub struct Shader {
    pub spirv: Vec<u32>,
    pub stage: Stage,
    /// Pixel: the targets written, and which of them take whole numbers.
    pub targets: u8,
    pub whole_targets: u8,
    pub writes_depth: bool,
    /// Writes buffers or images.
    pub writes_memory: bool,
    /// Semantics handed on (vertex) or taken (pixel).
    pub outputs: u32,
    pub inputs: u32,
    /// Pixel: what it reads of a triangle's three corners, where a stage of our own hands them on (`Options::corner_stage`).
    pub corners: Option<Corners>,
    /// Compute: its lanes look at each other and run as one group of 64; `wave64`: right only where 64 lanes run together.
    pub wave: bool,
    pub wave64: bool,
    pub subgroups: bool,
    /// Its control flow is selections and loops (else a loop over a switch).
    pub structured: bool,
    pub images: Vec<ImageUse>,
    /// Where each image's description comes from, to see whether it is what the program takes it for.
    pub sources: Vec<Source>,
    /// What it touches, to be worked out from a dispatch's registers.
    pub reach: Reach,
    /// Vertex: the buffers' formats its pipelines can be made for, one specialization constant each, numbered from 0.
    pub formats: Formats,
    pub warnings: Vec<String>,
}

impl Program {
    /// Whether it moves things the way `m` says, and how those are drawn.
    pub fn moves(&self, m: &Moves) -> Option<Movers> {
        emit::moves_things(self, m)
    }
    pub fn translate(&self, o: &Options, v: &Variant) -> Result<Shader, String> {
        emit::translate(self, o, v)
    }
}

/// What each image instruction of a program (by its place in the code) reads or writes, as worked out from its use.
/// Buffers through which its lanes hand something to each other: the instructions that do in loops, and how many are read behind a write.
pub fn handed(code: &[u32], user_registers: u16) -> Result<(usize, usize), String> {
    emit::handed_of(code, user_registers).map(|h| (h.at.len(), h.behind))
}

pub fn image_uses(code: &[u32], user_registers: u16) -> Result<Vec<(u32, ImageUse)>, String> {
    emit::image_uses(code, user_registers)
}
