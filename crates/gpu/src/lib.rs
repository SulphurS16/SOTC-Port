//! A thin layer of our own over the system's graphics interface: memory, images, buffers, one table of resources, pipelines,
//! recording, submitting, presenting. Vulkan 1.3 is its first implementation (`vk`); what the rest of the renderer sees is
//! named here in no graphics interface's terms, so another one (Metal) is another implementation and not another renderer.
//!
//! The base path uses only what AMD, Intel, NVIDIA and Mesa drivers all offer. Anything beyond is in `Caps`, asked for by
//! feature and never by maker, and can be switched off (`GPU_WITHOUT`) to try its fallback.

mod format;
pub mod guard;
mod vk;

pub use format::{Format, FormatClass};
pub use vk::{
    compiled_here,
    ANTI_LAG, BINARIES, BOUND, BUDGET, Buffer, CACHE_READ, Commands, DEVICE, Extras, GENERATED_ENTRY, GLOBALS_BYTES, GeneratedSet, Gpu, Image, LagStep, Latency, MappedRange, Mark, Memory, Module, Numbers, PIECE, Part, Parts, Pass, Pipeline, Next, Point, Present, Presented, QUEUES, Query, Raw, SPARING, TIGHT, Semaphore, Sleep, Slots, Submission, Surface, Swapchain, Timing,
    View, Build, Tree, TreeBuild, TreeSize, Triangles,
};

/// What a device can do beyond the base path.
#[derive(Clone, Debug, Default)]
pub struct Caps {
    pub name: String,
    pub driver: String,
    pub dual_source: bool,
    pub wide_fill: bool,
    pub anisotropy: f32,
    pub storage_read_any: bool,
    pub flush_denormals: bool,
    /// Programs can say that numbers may be infinite or none, and that zero has a sign (`SignedZeroInfNanPreserve` for floats of 32 bits). Only then does Vulkan promise it.
    pub keeps_nan: bool,
    /// Pixel programs can ask the other three pixels of their block of 2x2.
    pub quads: bool,
    pub custom_border: bool,
    /// Reads outside buffers give zero, and an index may point to nothing.
    pub robust: bool,
    pub uniform_align: u64,
    pub storage_align: u64,
    /// Bytes of video memory the processor can write directly.
    pub direct_memory: u64,
    pub video_memory: u64,
    /// The number the system knows the card by (Windows: its LUID).
    pub number: Option<[u8; 8]>,
    /// A card of its own, not part of the processor.
    pub discrete: bool,
    pub timestamps_ns: f64,
    /// Counts of samples are exact, not just whether there were any.
    pub exact_samples: bool,
    /// What the device did with draws can be asked (`Gpu::numbers`; for looking for faults, `GPU_NUMBERS=1`).
    pub numbers: bool,
    /// Pipelines can be joined from parts made ahead, at once (`Gpu::join`).
    pub parts: bool,
    /// Whether depth is clamped instead of clipped is set while recording (`Commands::clamp_depth`), not in the pipeline.
    pub dynamic_clamp: bool,
    /// Pixel programs can read a triangle's three corners.
    pub barycentric: bool,
    /// They can't, and a geometry stage may stand before them to hand the corners on.
    pub corner_stage: bool,
    /// The fewest and most lanes a compute program's subgroup can be asked to have, and how many it has unasked.
    pub lanes: (u32, u32),
    pub usual_lanes: u32,
    /// Lanes that went apart meet again where the program's structure says so.
    pub reconverge: bool,
    /// Bytes of group memory of a compute program.
    pub group_memory: u32,
    /// What the address and size of the process's own memory must be multiples of for `Gpu::import`; 0: it can't.
    pub import: u64,
    /// Images may stay in one layout for every use at no cost.
    pub one_layout: bool,
    /// There is a queue for compute work beside the one for everything (`Queue::Beside`).
    pub beside: bool,
    /// Presents can carry numbers; a program can wait until one is shown.
    pub ids: bool,
    pub present_wait: bool,
    /// NVIDIA's Reflex: the driver says when to begin a frame.
    pub reflex: bool,
    /// AMD's Anti-Lag 2: the same from AMD's driver.
    pub anti_lag: bool,
    /// The system says how much video memory it grants (`Gpu::video_memory`).
    pub budget: bool,
    /// The driver can be told whether a window may take the whole screen for itself (`Gpu::screen`; Windows).
    pub exclusive: bool,
    /// The device's clock can be read together with the processor's (`Gpu::when`).
    pub clocks: bool,
    /// The device makes commands itself from lists in its memory, changing pipelines between them
    /// (`VK_EXT_device_generated_commands`; `Gpu::generated_set`, `Commands::execute_generated`).
    pub generated: bool,
    /// Programs of vertices and pixels may write into buffers.
    pub stores: bool,
    /// The card waits for the window's images, not the processor (`vk::swapchain`).
    pub window_by_card: bool,
    /// Programs can ask what a ray meets (`Gpu::tree`); what the address of a build's memory to work in must be a multiple of.
    pub rays: bool,
    pub scratch_align: u64,
}

/// Where work goes. The device goes on with both at once: work in one has an order with work in the other only where a submission
/// says what it comes after (`Gpu::submit_on`). (From another port, 2026-12-23.)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Queue {
    #[default]
    Main,
    /// Compute work and copies only.
    Beside,
    /// Copies and fills of buffers only (`Queue::Main` where the device has no engine for them).
    Copies,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageKind {
    D2,
    D3,
}

/// What an image is used for.
pub mod usage {
    pub const SAMPLED: u32 = 1;
    pub const STORAGE: u32 = 2;
    pub const COLOR: u32 = 4;
    pub const DEPTH: u32 = 8;
    /// Such images come and go (streamed textures): they share no memory with those that stay, so that it can be given back.
    pub const PASSING: u32 = 1 << 16;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageDesc {
    pub kind: ImageKind,
    pub format: Format,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub layers: u32,
    pub mips: u32,
    pub samples: u32,
    pub usage: u32,
    pub cube: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViewKind {
    D2,
    D2Array,
    Cube,
    CubeArray,
    D3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewDesc {
    pub kind: ViewKind,
    pub format: Format,
    pub mip: u32,
    pub mips: u32,
    pub layer: u32,
    pub layers: u32,
    /// Seen as depth (or stencil) and not as colour.
    pub stencil: bool,
    /// Which channel each component reads: 0-3, 4 zero, 5 one.
    pub swizzle: [u8; 4],
    pub usage: u32,
}

pub const IDENTITY: [u8; 4] = [0, 1, 2, 3];

/// What an access needs to have happened before it, and leaves behind it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Access {
    /// Contents that don't matter (a new image, or one written whole next).
    #[default]
    Nothing,
    /// Read by shaders of any stage.
    Read,
    /// Read and written by shaders.
    Storage,
    Color,
    Depth,
    /// Tested against, and read by shaders, at once.
    DepthRead,
    CopyFrom,
    CopyTo,
    Present,
    /// Indices, constants, indirect arguments.
    Input,
    /// Everything compute programs do, and small writes among them; not the counts of groups the card reads (`Arguments`).
    Compute,
    /// Arguments of draws and dispatches the card reads. (A barrier that names them stops NVIDIA's cards whole: 8 us, 40 to 70
    /// while other programs use the card, where one between everything else takes 0.9: examples/barriers.rs, 2026-12-22, from the
    /// another port.)
    Arguments,
    /// Indices.
    Indices,
    /// Everything work does but reading its arguments.
    Work,
    /// Trees being built: they, their memory to work in, and the triangles and places they are built from.
    Build,
    /// Trees asked by programs.
    Trace,
    /// Read by the processor, which looks as soon as a mark behind the work is there: named in the barrier before that mark, or the mark can be seen before the work (on the queue for
    /// compute work alone in 2,911 of 100,000 blocks, by up to 0.9 ms; from another port, whose rare crash came of it). Such a barrier takes an RTX 4090 6 us, not 1.
    Host,
    /// Everything: a full stop between all that comes before and all that comes after.
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Filter {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Wrap {
    Repeat,
    Mirror,
    Clamp,
    Border,
    MirrorOnce,
}

/// Comparisons, in the order every interface numbers them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Compare {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

impl Compare {
    pub fn from_index(i: u32) -> Compare {
        use Compare::*;
        [Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always][i as usize & 7]
    }
}

/// A sampler (floats by their bits, so that it can be a key).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerDesc {
    pub min: Filter,
    pub mag: Filter,
    pub mip: Filter,
    pub wrap: [Wrap; 3],
    pub anisotropy: u8,
    /// Filters between texels and between levels: finer at an angle where the player wants that (`Gpu::least_anisotropy`).
    pub finer: bool,
    pub compare: Option<Compare>,
    pub bias: u32,
    pub min_lod: u32,
    pub max_lod: u32,
    pub border: [u32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Blend {
    pub enable: bool,
    /// Direct3D 11's numbers of the factors and operations: source, destination, operation; then for alpha. (Factors 20 and 21:
    /// the constant's alpha and one minus it, which Direct3D 11 lacks.)
    pub color: [u8; 3],
    pub alpha: [u8; 3],
    pub mask: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Topology {
    Points,
    Lines,
    LineStrip,
    #[default]
    Triangles,
    TriangleStrip,
    TriangleFan,
}

/// A small program that stands between a vertex and a pixel program, by its words. (Made into the device's object for each pipeline alone: one shared by hundreds would have
/// their compilers wait for each other.)
pub struct Between {
    pub(crate) key: u64,
    pub(crate) words: Vec<u32>,
}
impl Between {
    pub fn new(words: Vec<u32>) -> Between {
        Between { key: words.iter().fold(0xcbf2_9ce4_8422_2325, |h, w| (h ^ *w as u64).wrapping_mul(0x100_0000_01b3)), words }
    }
    /// Its number: the same words always have it, others never.
    pub fn key(&self) -> u64 {
        self.key
    }
}

/// All that is fixed in a pipeline. What isn't here is set while recording: viewport, scissor, culling, winding, depth and
/// stencil tests, depth bias, blend constants, the topology within its class.
#[derive(Clone, Default)]
pub struct PipelineDesc<'a> {
    pub vertex: Option<&'a Module>,
    /// The vertex program's specialization constants, numbered from 0, where they are given.
    pub vertex_constants: &'a [u32],
    pub pixel: Option<&'a Module>,
    /// The geometry stage between the two that hands on what the pixel program reads of a triangle's corners (`Caps::corner_stage`).
    pub corners: Option<&'a Between>,
    pub topology: Topology,
    pub blend: [Blend; 8],
    pub colors: [Format; 8],
    pub depth: Format,
    pub samples: u8,
    pub wireframe: bool,
    pub clamp_depth: bool,
    pub alpha_to_coverage: bool,
    /// Nothing goes on to the rasterizer: for programs that only write buffers.
    pub undrawn: bool,
    /// It may be in a set of pipelines the device changes between itself (`Caps::generated`; ignored without).
    pub bindable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min: f32,
    pub max: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct StencilFace {
    /// Direct3D 11's numbers, less one: fail, depth fail, pass.
    pub ops: [u8; 3],
    pub compare: u8,
}

/// The state set while recording.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasterState {
    pub cull_front: bool,
    pub cull_back: bool,
    pub front_ccw: bool,
    pub bias: [f32; 3],
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: Compare,
    pub stencil: bool,
    pub stencil_read: u8,
    pub stencil_write: u8,
    pub front: StencilFace,
    pub back: StencilFace,
    pub stencil_ref: u8,
}

/// What happens to a target when a pass begins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Load {
    Keep,
    Discard,
    Clear([f32; 4]),
}

/// A part of an image a copy touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub mip: u32,
    pub layer: u32,
    pub layers: u32,
    pub offset: [i32; 3],
    pub size: [u32; 3],
}

/// Where messages of this crate go.
pub type Log = fn(level: u8, text: &str);
static LOG: std::sync::OnceLock<Log> = std::sync::OnceLock::new();
pub fn set_log(f: Log) {
    LOG.set(f).ok();
}
/// Writes a message the way this crate's own go (0 a note, 1 a warning, 2 an error).
/// All of a file; None: there is none. A third of a second of tries where the system refuses for now (no memory left, a virus scanner has it).
pub fn read_there(p: &std::path::Path) -> std::io::Result<Option<Vec<u8>>> {
    let mut tries = 0;
    loop {
        match std::fs::read(p) {
            Ok(b) => return Ok(Some(b)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) if tries == 10 => return Err(e),
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(30)),
        }
        tries += 1;
    }
}

pub fn say(level: u8, text: &str) {
    log(level, format_args!("{text}"));
}
pub(crate) fn log(level: u8, text: std::fmt::Arguments) {
    match LOG.get() {
        Some(f) => f(level, &text.to_string()),
        None => eprintln!("gpu: {text}"),
    }
}
#[macro_export]
#[doc(hidden)]
macro_rules! gpu_log {
    ($l:expr, $($a:tt)*) => { $crate::log($l, format_args!($($a)*)) };
}
