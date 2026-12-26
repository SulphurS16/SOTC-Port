//! A list of work as the game's threads write it down: what will be told the card, in order, but not yet in its own commands.
//! Writing is cheap; making commands of it isn't, and that happens later, for a whole frame at once and on several threads
//! (`build`). So a list can be cut where it says how things stand (`State`), and compute work put into a better order (`order`).

use crate::Core;
use crate::order::{self, Run};
use crate::programs::{Planned, Program, Programs};
use crate::textures::Texture;
use crate::trail::{self, Times};
use gpu::{Access, Buffer, Commands, Load, Pass, Pipeline, Queue, RasterState, Rect, Submission, Topology, View, Viewport};
use shaders::Touch;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// After as many draws a list says how things stand.
const PIECE: u32 = 200;
/// What one thread makes commands of at once: about as many entries.
const SHARE: usize = 1200;

/// A pass: its targets, and what keeps them.
#[derive(Clone)]
pub struct Begun {
    pub colors: [Option<(*const View, Load)>; 8],
    pub depth: Option<(*const View, Load, Load, bool)>,
    pub size: (u32, u32, u32),
    pub keep: Vec<Arc<Texture>>,
}
// SAFETY: the views belong to the textures kept beside them, which don't let go of any while they live.
unsafe impl Send for Begun {}
unsafe impl Sync for Begun {}

impl Begun {
    /// `again`: the pass goes on where another list of commands left off.
    fn begin(&self, c: &mut Commands, again: bool) {
        let load = |l: Load| if again { Load::Keep } else { l };
        // SAFETY: see above.
        let v = |p: *const View| unsafe { &*p };
        let pass = Pass {
            colors: self.colors.map(|x| x.map(|(p, l)| (v(p), load(l)))),
            depth: self.depth.map(|(p, d, s, r)| (v(p), load(d), load(s), r)),
            width: self.size.0,
            height: self.size.1,
            layers: self.size.2,
        };
        c.begin(&pass);
    }
}

/// How things stand at a place of the list: all a new list of commands has to be told to go on there.
#[derive(Clone)]
pub struct State {
    /// The number of the pass under way.
    pub pass: Option<u32>,
    pub pipeline: Option<&'static Planned>,
    pub raster: Option<RasterState>,
    pub view: Option<(Viewport, Rect)>,
    pub topology: Option<Topology>,
    pub index: Option<(&'static Buffer, u64, bool)>,
    pub words: [u32; 32],
    /// How many of the words, of each half, count.
    pub known: [u32; 2],
}

/// A step's pipeline: one made already (the port's own programs, probes), or a game program's, which the helpers may still be
/// making: the frame's commands wait for it, not the game's thread (`Programs::want`).
#[derive(Clone, Copy)]
pub enum Made {
    Now(&'static Pipeline),
    /// The program, and which edition of it.
    Later(&'static Program, u8),
}

/// One piece of compute work, with all it needs.
pub struct Step {
    pub pipeline: Option<Made>,
    /// The game's program; None: one of ours, or no program.
    pub program: Option<&'static Program>,
    /// Which edition of it.
    pub edition: u8,
    pub what: What,
    pub words: [u32; 16],
    pub count: u8,
    /// What it touches besides what the program's registers say: places in `Tape::touches`.
    pub own: (u32, u32),
    /// The part of the frame it belongs to, where names are kept (`trail::naming`).
    pub name: Option<Box<str>>,
    /// Draws right after it, with no wait between, read arguments (`Tape::arguments`).
    pub read_after: bool,
}

#[derive(Clone, Copy)]
pub enum What {
    Groups([u32; 3]),
    /// As many groups as three words in memory say: the buffer, the place in it, its address in the game's.
    Indirect { b: &'static Buffer, at: u64, address: u64 },
    /// The step's words go into memory, after all that came before. `shared`: the processor may be waiting for that.
    Write { b: &'static Buffer, at: u64, shared: bool },
}

impl Step {
    /// Where its program lies: steps with the same are best done together.
    pub fn place(&self) -> usize {
        match self.pipeline {
            Some(Made::Now(p)) => p as *const Pipeline as usize,
            Some(Made::Later(p, e)) => p as *const Program as usize + e as usize,
            None => 0,
        }
    }
    fn play(&self, c: &mut Commands, last: &mut usize, programs: &Programs) {
        c.barriers();
        let words = &self.words[..self.count as usize];
        if let What::Write { b, at, .. } = self.what {
            return c.write_buffer(b, at, words);
        }
        let p = match self.pipeline {
            Some(Made::Now(p)) => Some(p),
            // (One that can't be made: the step is left out.)
            Some(Made::Later(p, e)) => match programs.compute(p, e) {
                Some(x) => Some(x),
                None => return,
            },
            None => None,
        };
        if let Some(p) = p.filter(|_| self.place() != *last) {
            *last = self.place();
            c.pipeline(p);
        }
        c.words(0, words);
        match self.what {
            What::Groups([x, y, z]) => c.dispatch(x, y, z),
            What::Indirect { b, at, .. } => c.dispatch_indirect(b, at),
            What::Write { .. } => {}
        }
    }
    pub fn title(&self) -> String {
        let name = match (&self.what, self.program) {
            (What::Write { shared, .. }, _) => if *shared { "a label" } else { "words" }.to_string(),
            (_, Some(p)) => p.name.replace("a program ", ""),
            _ => "ours".to_string(),
        };
        format!("{} {name}", self.name.as_deref().unwrap_or(""))
    }
}

#[derive(Clone, Copy)]
enum Op {
    Begin(u32),
    End,
    Pipeline(&'static Planned),
    Raster(u32),
    View(u32),
    Topology(Topology),
    Words { at: u8, n: u8, from: u32 },
    Index(&'static Buffer, u64, bool),
    Draw { count: u32, instances: u32, first: u32, first_instance: u32 },
    DrawIndexed { count: u32, instances: u32, first: u32, first_instance: u32 },
    Indirect { b: &'static Buffer, at: u64, indexed: bool },
    Counted(u32),
    Step(u32),
    Order(Access, Access),
    /// What comes after sees all that came before; the arguments of draws the card reads only if so said (`Tape::arguments`).
    Wait(bool),
    Carry,
    Other(u32),
    State,
}

struct Counted {
    b: &'static Buffer,
    at: u64,
    n: &'static Buffer,
    n_at: u64,
    most: u32,
}

/// Commands of the port's own, and what they are about: whether they come again for a picture between two frames (`Again`).
pub type Own = Arc<dyn Fn(&mut Commands) + Send + Sync>;
type Other = (Own, About);
#[derive(Clone)]
pub enum About {
    /// Work of the frame's own: never again.
    Frame,
    /// Goes with the pass it stands in.
    Pass,
    /// Goes with what is done to a texture.
    Texture(Arc<Texture>),
    /// Stands in for one of the game's programs (`Context::instead`), by the hash of its code.
    Program(u64),
}

/// What of a frame comes again for a picture between it and the next: what depends on where the camera stands. A frame that is to be
/// kept (`Frame::keeping`) has its commands cut where work that comes again meets work that doesn't, and those that come again are
/// recorded so that they can be handed to the card as they are, as often as there are pictures.
pub trait Again: Sync {
    fn pass(&self, targets: &Begun) -> bool;
    fn texture(&self, t: &Texture) -> bool;
    fn program(&self, code: u64) -> bool;
    /// Whether this use of a program that comes again does: number `k` of its list's steps.
    fn step(&self, _steps: &[Step], _k: usize) -> bool {
        true
    }
    /// Commands of ours in this program's place can't be submitted twice: they are made anew for every picture.
    fn anew(&self, _code: u64) -> bool {
        false
    }
}
/// Whether lists begun from now on say how things stand wherever they may have to be cut for that.
pub static KEEP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Vertex programs, by the hash of their code, whose registers are wanted of every draw in lists that are kept (`Tape::watched`).
pub static WATCHED: std::sync::OnceLock<&'static [u64]> = std::sync::OnceLock::new();

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Comes {
    Once,
    Again,
    Anew,
}
/// A piece of a frame's work that comes again, in its order.
pub enum Kept {
    /// Commands to be submitted once more (`Submission::again`), and what they are where that is asked for (`NAMES`).
    Commands(Submission, String),
    /// To be recorded anew.
    Anew(Own),
}
/// Whether kept pieces say what they are (`native between marks`).
pub static NAMES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A label of the game's: a place in its memory one list writes once its work so far is done, and others wait for.
#[derive(Clone, Copy)]
struct Label {
    /// Behind which entry (outside any pass).
    at: u32,
    address: u64,
    what: Named,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Named {
    Waits,
    Sets,
    /// Jobs of the queue beside may begin here.
    Opens,
    /// The job that sets it stays with the drawing.
    Stays,
}

/// What stands before the next draw whose arguments the card reads (`Tape::arguments`).
#[derive(Clone, Copy, Default)]
enum Before {
    /// Nothing in this list.
    #[default]
    Start,
    /// A wait, by its place among the entries.
    Wait(u32),
    /// Compute work, by its number.
    Step(u32),
    /// Something that names them already.
    Named,
}

#[derive(Default)]
pub struct Tape {
    ops: Vec<Op>,
    words: Vec<u32>,
    passes: Vec<Begun>,
    rasters: Vec<RasterState>,
    views: Vec<(Viewport, Rect)>,
    counted: Vec<Counted>,
    others: Vec<Other>,
    states: Vec<State>,
    /// Where the states stand among the entries.
    cuts: Vec<u32>,
    since: u32,
    pub steps: Vec<Step>,
    /// Where they stand among the entries.
    at: Vec<u32>,
    /// The list says how things stand in front of every pass and all commands of the port's own (`KEEP`).
    pub kept: bool,
    /// What draws with vertex programs somebody watches (`WATCHED`) had in their registers, in a list that is kept: the program's code.
    pub watched: Vec<(u64, [u32; 16])>,
    pub touches: Vec<Touch>,
    /// (`SOTC_GRASS_ORDER=1`) bit 0: the grass's table copied in this list (`VirtualGeometrySceneContext::Create`, 0x610 bytes by the
    /// engine's copy program); bit 1: the grass culled (`CullBatches`).
    pub marks: u8,
    before: Before,
    /// Arguments are read before the list's first wait.
    early: bool,
    labels: Vec<Label>,
    /// From this entry on, and this label, the list is a job's that the console runs on a compute queue of its own, beside what it
    /// draws.
    beside: Option<(u32, u32)>,
}

impl Tape {
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
    /// Whether one of its passes draws to that image.
    pub fn draws_to(&self, image: &Arc<gpu::Image>) -> bool {
        self.passes.iter().any(|p| p.keep.iter().any(|t| Arc::ptr_eq(&t.image, image)))
    }
    /// Empty again, but with its memory.
    pub fn clear(&mut self) {
        self.ops.clear();
        self.words.clear();
        self.passes.clear();
        self.rasters.clear();
        self.views.clear();
        self.counted.clear();
        self.others.clear();
        self.states.clear();
        self.cuts.clear();
        self.since = 0;
        self.steps.clear();
        self.at.clear();
        self.touches.clear();
        self.marks = 0;
        self.before = Before::Start;
        self.early = false;
        self.labels.clear();
        self.beside = None;
        self.kept = false;
        self.watched.clear();
    }
    /// A label of the game's, behind all entries so far.
    pub fn label(&mut self, address: u64, what: Named) {
        self.labels.push(Label { at: self.ops.len() as u32, address, what });
    }
    /// What follows is a job the console runs on a compute queue, beside what it draws.
    pub fn beside(&mut self) {
        self.beside.get_or_insert((self.ops.len() as u32, self.labels.len() as u32));
    }

    pub fn begin(&mut self, b: Begun) {
        self.ops.push(Op::Begin(self.passes.len() as u32));
        self.passes.push(b);
    }
    pub fn end(&mut self) {
        self.ops.push(Op::End);
    }
    /// How many entries there are.
    pub fn len(&self) -> usize {
        self.ops.len()
    }
    /// The pass whose entries are `part` once more, to other targets, without the draws at `left` (going up). `s`: how things stood when it began.
    pub fn second(&mut self, part: Range<usize>, left: &[u32], b: Begun, s: &State) {
        self.begin(b);
        if let Some(p) = s.pipeline {
            self.pipeline(p);
        }
        if let Some(r) = &s.raster {
            self.raster(r);
        }
        if let Some((v, r)) = s.view {
            self.view(v, r);
        }
        if let Some(t) = s.topology {
            self.topology(t);
        }
        if let Some((b, at, wide)) = s.index {
            self.index_buffer(b, at, wide);
        }
        for half in 0..2 {
            let n = s.known[half] as usize;
            if n > 0 {
                self.words(half as u32 * 16, &s.words[half * 16..half * 16 + n]);
            }
        }
        let mut k = 0;
        for i in part {
            if left.get(k) == Some(&(i as u32)) {
                k += 1;
                continue;
            }
            let op = self.ops[i];
            if !matches!(op, Op::State | Op::Begin(_) | Op::End) {
                self.ops.push(op);
            }
        }
        self.end();
        self.buffers(Access::Depth, Access::Depth);
    }
    /// The number of the last pass begun.
    pub fn pass(&self) -> u32 {
        self.passes.len() as u32 - 1
    }
    #[inline]
    pub fn pipeline(&mut self, p: &'static Planned) {
        self.ops.push(Op::Pipeline(p));
    }
    #[inline]
    pub fn raster(&mut self, r: &RasterState) {
        self.ops.push(Op::Raster(self.rasters.len() as u32));
        self.rasters.push(*r);
    }
    #[inline]
    pub fn view(&mut self, v: Viewport, r: Rect) {
        self.ops.push(Op::View(self.views.len() as u32));
        self.views.push((v, r));
    }
    #[inline]
    pub fn topology(&mut self, t: Topology) {
        self.ops.push(Op::Topology(t));
    }
    #[inline]
    pub fn words(&mut self, at: u32, w: &[u32]) {
        if ASK.load(std::sync::atomic::Ordering::Relaxed) {
            TOLD.lock().push(w.to_vec());
        }
        self.ops.push(Op::Words { at: at as u8, n: w.len() as u8, from: self.words.len() as u32 });
        self.words.extend_from_slice(w);
    }
    #[inline]
    pub fn index_buffer(&mut self, b: &'static Buffer, at: u64, wide: bool) {
        self.ops.push(Op::Index(b, at, wide));
    }
    #[inline]
    pub fn draw(&mut self, count: u32, instances: u32, first: u32, first_instance: u32) {
        self.since += 1;
        self.ops.push(Op::Draw { count, instances, first, first_instance });
    }
    #[inline]
    pub fn draw_indexed(&mut self, count: u32, instances: u32, first: u32, first_instance: u32) {
        self.since += 1;
        self.ops.push(Op::DrawIndexed { count, instances, first, first_instance });
    }
    #[inline]
    pub fn draw_indirect(&mut self, b: &'static Buffer, at: u64, indexed: bool) {
        self.arguments();
        self.since += 1;
        self.ops.push(Op::Indirect { b, at, indexed });
    }
    #[inline]
    pub fn draw_counted(&mut self, b: &'static Buffer, at: u64, n: &'static Buffer, n_at: u64, most: u32) {
        self.arguments();
        self.since += 1;
        self.ops.push(Op::Counted(self.counted.len() as u32));
        self.counted.push(Counted { b, at, n, n_at, most });
    }
    /// Compute work; `own`: what it touches that its program doesn't say.
    pub fn step(&mut self, mut s: Step, own: &[Touch]) {
        if ASK.load(std::sync::atomic::Ordering::Relaxed) {
            TOLD.lock().push(s.words.to_vec());
        }
        s.own = (self.touches.len() as u32, (self.touches.len() + own.len()) as u32);
        self.touches.extend_from_slice(own);
        if ordering() {
            // (What levels need is seen when they are made, `play_run`.)
            self.before = Before::Step(self.steps.len() as u32);
        } else if matches!(s.what, What::Indirect { .. }) {
            self.arguments();
        }
        self.at.push(self.ops.len() as u32);
        self.ops.push(Op::Step(self.steps.len() as u32));
        self.steps.push(s);
    }
    #[inline]
    pub fn buffers(&mut self, from: Access, to: Access) {
        self.ops.push(Op::Order(from, to));
    }
    #[inline]
    pub fn barriers(&mut self) {
        self.ops.push(Op::Carry);
    }
    /// What comes after sees all that came before.
    #[inline]
    pub fn wait(&mut self) {
        self.before = Before::Wait(self.ops.len() as u32);
        self.ops.push(Op::Wait(false));
    }
    /// Arguments of draws the card may have written are read next: the last wait before them has to say so. Only that one: naming
    /// them costs a barrier 4 to 9 us where everything else together takes 0.9 (`Access::Arguments`), and there are 150 a frame.
    #[inline]
    pub fn arguments(&mut self) {
        match std::mem::replace(&mut self.before, Before::Named) {
            Before::Wait(k) => self.ops[k as usize] = Op::Wait(true),
            Before::Step(k) => self.steps[k as usize].read_after = true,
            Before::Start => self.early = true,
            Before::Named => {}
        }
    }
    /// Anything else, and what it is about.
    pub fn other(&mut self, about: About, f: impl Fn(&mut Commands) + Send + Sync + 'static) {
        self.ops.push(Op::Other(self.others.len() as u32));
        self.others.push((Arc::new(f), about));
    }

    /// Whether it is time to say how things stand.
    #[inline]
    pub fn due(&self) -> bool {
        self.since >= PIECE
    }
    pub fn state(&mut self, s: State) {
        self.since = 0;
        self.cuts.push(self.ops.len() as u32);
        self.ops.push(Op::State);
        self.states.push(s);
    }

    /// Makes commands of a part of the list, from where `state` stands (none: its beginning).
    fn play(&self, part: Range<usize>, state: Option<u32>, c: &mut Commands, times: &mut Times, programs: &Programs) {
        let mut raster: Option<RasterState> = None;
        let mut inside = None;
        // (Whether the pipeline in place could be made: draws without one are left out.)
        let mut drawable = true;
        // (Named for Nsight and frame debuggers: `GPU_LABELS=1`.)
        // (`GPU_LABELS=2`: every draw named instead of the passes: Nsight's tables have only the outermost names.)
        let each = c.gpu().labels() && labelling() == 2;
        let labels = c.gpu().labels() && labelling() == 1;
        let mut named: Option<&'static Planned> = None;
        if c.gpu().caps.dynamic_clamp {
            c.clamp_depth(true);
        }
        c.blend_constants([0.0; 4]);
        if let Some(s) = state.map(|i| &self.states[i as usize]) {
            if let Some(p) = s.pass {
                if labels {
                    c.label(&format!("{}, a later part", self.title(Some(p))));
                }
                self.passes[p as usize].begin(c, true);
                inside = Some(p);
            }
            if let Some(p) = s.pipeline {
                named = Some(p);
                match p.get(programs) {
                    Some(p) => c.pipeline(p),
                    None => drawable = false,
                }
            }
            if let Some(r) = &s.raster {
                c.raster(r, None);
                raster = Some(*r);
            }
            if let Some((v, r)) = s.view {
                c.viewports(&[v], &[r]);
            }
            if let Some(t) = s.topology {
                c.topology(t);
            }
            if let Some((b, at, wide)) = s.index {
                c.index_buffer(b, at, wide);
            }
            for half in 0..2 {
                let n = s.known[half] as usize;
                if n > 0 {
                    c.words(half as u32 * 16, &s.words[half * 16..half * 16 + n]);
                }
            }
        }
        for op in &self.ops[part] {
            match op {
                Op::Begin(p) => {
                    if labels {
                        c.label(&self.title(Some(*p)));
                    }
                    self.passes[*p as usize].begin(c, false);
                    inside = Some(*p);
                }
                Op::End => {
                    c.end();
                    times.note(c, || self.title(inside));
                    if labels {
                        c.label_end();
                    }
                    inside = None;
                }
                Op::Pipeline(p) => {
                    named = Some(*p);
                    match p.get(programs) {
                        Some(p) => {
                            c.pipeline(p);
                            drawable = true;
                        }
                        None => drawable = false,
                    }
                }
                Op::Draw { .. } | Op::DrawIndexed { .. } | Op::Indirect { .. } | Op::Counted(_) if each && drawable => {
                    let to = inside.and_then(|p| self.passes[p as usize].keep.first()).map_or("", |t| t.name.as_str());
                    c.label(&format!("{} > {to}", named.map_or("draw".to_string(), |p| p.title())));
                    self.play_draw(op, c);
                    c.label_end();
                }
                Op::Raster(r) => {
                    let r = &self.rasters[*r as usize];
                    c.raster(r, raster.as_ref());
                    raster = Some(*r);
                }
                Op::View(v) => {
                    let (v, r) = self.views[*v as usize];
                    c.viewports(&[v], &[r]);
                }
                Op::Topology(t) => c.topology(*t),
                Op::Words { at, n, from } => c.words(*at as u32, &self.words[*from as usize..*from as usize + *n as usize]),
                Op::Index(b, at, wide) => c.index_buffer(b, *at, *wide),
                Op::Draw { .. } | Op::DrawIndexed { .. } | Op::Indirect { .. } | Op::Counted(_) if !drawable => {}
                Op::Draw { .. } | Op::DrawIndexed { .. } | Op::Indirect { .. } | Op::Counted(_) => self.play_draw(op, c),
                Op::Step(i) => {
                    if labels || each {
                        c.label(&self.steps[*i as usize].title());
                    }
                    self.steps[*i as usize].play(c, &mut 0, programs);
                    if labels || each {
                        c.label_end();
                    }
                    times.note(c, || self.steps[*i as usize].title());
                }
                Op::Order(a, b) => c.buffers(*a, *b),
                Op::Wait(arguments) => wait(c, *arguments),
                Op::Carry => c.barriers(),
                Op::Other(i) => {
                    (self.others[*i as usize].0)(c);
                    // (Inside a pass too: draws the card makes commands for set their own state, `draw_generated`.)
                    raster = None;
                    if inside.is_none() {
                        times.note(c, || "the port's own commands".to_string());
                    }
                }
                Op::State => {}
            }
        }
        // The pass goes on in the next list of commands.
        if inside.is_some() {
            c.end();
            times.note(c, || format!("{}, its first part", self.title(inside)));
            if labels {
                c.label_end();
            }
            c.buffers(Access::Color, Access::Color);
            c.buffers(Access::Depth, Access::Depth);
        }
    }
    fn play_draw(&self, op: &Op, c: &mut Commands) {
        match op {
            Op::Draw { count, instances, first, first_instance } => c.draw(*count, *instances, *first, *first_instance),
            Op::DrawIndexed { count, instances, first, first_instance } => c.draw_indexed(*count, *instances, *first, 0, *first_instance),
            Op::Indirect { b, at, indexed } => c.draw_indirect(b, *at, *indexed, 1, 0),
            Op::Counted(i) => {
                let d = &self.counted[*i as usize];
                c.draw_counted(d.b, d.at, d.n, d.n_at, d.most, 20);
            }
            _ => {}
        }
    }
    fn title(&self, pass: Option<u32>) -> String {
        let l: Vec<&str> = pass.map(|p| self.passes[p as usize].keep.iter().map(|t| t.name.as_str()).collect()).unwrap_or_default();
        format!("pass to {}", l.join(" "))
    }
}

/// All that came before is seen by what comes after, the card's reading of arguments included where it reads some.
fn wait(c: &mut Commands, arguments: bool) {
    name(c, Access::Work, Access::Work, arguments);
}
fn name(c: &mut Commands, from: Access, to: Access, arguments: bool) {
    let arguments = arguments || always();
    c.buffers(from, to);
    if arguments {
        c.buffers(from, Access::Arguments);
    }
    WAITS[arguments as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Waits recorded since this was last asked: those that don't name arguments, those that do.
pub static WAITS: [std::sync::atomic::AtomicU32; 2] = [const { std::sync::atomic::AtomicU32::new(0) }; 2];

/// (`native arguments always|read`, to compare) every wait names arguments, as before 2026-12-23.
pub static ALWAYS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn always() -> bool {
    ALWAYS.load(std::sync::atomic::Ordering::Relaxed)
}

/// What one thread makes commands of: entries of a list from a state on, or steps of a run in their new order.
enum Part {
    /// (What it is for a kept frame; None: nothing by itself, it goes with what is before it.)
    Entries(usize, Range<usize>, Option<u32>, Option<Comes>),
    Steps(usize, Range<usize>),
    /// The steps of a run that come again, once more by themselves: the frame's own order has others among them.
    Among(usize),
    /// A wait in front of a list whose first draws read arguments.
    Wait,
    /// The first queue's work may be parted here (`Batch`).
    Cut,
}

/// Jobs the console runs on its compute queues, for the card's queue beside the first (`Queue::Beside`), put on levels together.
/// They begin once the first queue has come to a cut of its work, and the first queue goes on past a later one once they are
/// done; in between the card works on both. Where is what the game's own labels say: what the jobs wait for, and who waits for
/// what they set. The first cut is number 1; 0 is the frame's beginning.
#[derive(Default)]
struct Batch {
    run: Run,
    epoch: u32,
    after: u32,
    /// (0: nothing in this frame waits for them.)
    before: u32,
    /// Its place among the runs, once whole.
    at: usize,
}

/// Who sets a label.
#[derive(Clone, Copy)]
enum Setter {
    /// The first queue, before this cut.
    First(u32),
    /// A batch, by its number.
    Batch(u32),
}

/// While asked for, what every draw and dispatch is told in its registers (diagnostics: `native far`).
pub static ASK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static TOLD: parking_lot::Mutex<Vec<Vec<u32>>> = parking_lot::Mutex::new(Vec::new());

/// Work for one of the card's queues, to be handed over as one.
pub struct Piece {
    pub queue: Queue,
    pub commands: Vec<Submission>,
    /// It begins once this piece, an earlier one of the list and another queue's, is done.
    pub after: Option<usize>,
}

/// So many frames more say how they are parted between the queues (`native beside tell`).
pub static TELL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Jobs the console runs beside its drawing go to the card's queue beside the first (`SOTC_BESIDE=1`, then `native beside on|off`). Off until it is measured
/// on a card of its own: with other games on it (RTX 4090, 1440p, 2026-12-23, the same pictures) the best of 120 frames got
/// faster (the plain 4.02 -> 3.85 ms, colossus 4 3.10 -> 3.02, 12 3.53 -> 3.43), the middle one slower (4.06 -> 4.41, 3.15 -> 3.50,
/// 3.56 -> 3.74): where one queue waits for the other, another program gets its turn. What runs beside the G-buffer slows both, and each
/// parting of the first queue's work costs 8 to 17 us.
pub static BESIDE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a step comes again.
fn comes(w: &dyn Again, lists: &[Tape], x: &(u32, u32, u32)) -> bool {
    let (l, k) = (&lists[x.0 as usize].steps, x.1 as usize);
    l[k].program.is_some_and(|p| w.program(p.code)) && w.step(l, k)
}

/// Steps of one program on one level, which need no order among themselves, go to the card as one dispatch where they are small (`native many 0|1`): particles, the
/// static world's and the grass's lists start hundreds of steps of one group or a few each frame, each of which costs the card's front end and the threads that make
/// the commands as much as a large one. (`shaders::Variant::many`: the program looks up which of them each group belongs to.)
pub static MANY: AtomicBool = AtomicBool::new(true);
/// So many steps are worth it; one with more groups than this goes by itself.
const FEW: usize = 3;
const SMALL: u32 = 64;

/// Memory for what such dispatches look up, told while the commands are made: gone round again and again, so much larger than what some frames take (80 KiB each at the
/// plain) that nobody needs to know when the card is done with a piece.
struct Ring {
    b: Buffer,
    at: std::sync::atomic::AtomicU64,
}
fn ring(g: &'static gpu::Gpu, words: &[u32]) -> Option<u64> {
    const SIZE: u64 = 4 << 20;
    static RING: std::sync::OnceLock<Option<Ring>> = std::sync::OnceLock::new();
    let r = RING.get_or_init(|| g.direct_buffer(SIZE).or_else(|_| g.upload_buffer(SIZE)).ok().map(|b| Ring { b, at: Default::default() })).as_ref()?;
    let n = (words.len() as u64 * 4).next_multiple_of(64);
    if n > SIZE / 16 {
        return None;
    }
    let at = loop {
        let a = r.at.fetch_add(n, Relaxed) % SIZE;
        if a + n <= SIZE {
            break a;
        }
    };
    // SAFETY: within the buffer; nobody else has this piece before the ring comes round again.
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), (r.b.ptr() as *mut u8).add(at as usize) as *mut u32, words.len()) };
    Some(r.b.address + at)
}

/// The steps from place `i` of a run on, as far as one dispatch can do them: how many it did. 0: none, they go one by one.
fn together(lists: &[Tape], l: &[(u32, u32, u32)], i: usize, c: &mut Commands, last: &mut usize, core: &Core) -> usize {
    let step = |k: usize| &lists[l[k].0 as usize].steps[l[k].1 as usize];
    let (Some(p), e) = (step(i).program, step(i).edition) else { return 0 };
    if !MANY.load(Relaxed) || crate::watch::PROBING.load(Relaxed) {
        return 0;
    }
    let place = step(i).place();
    let (mut n, mut groups) = (0, 0);
    while i + n < l.len() && l[i + n].2 == l[i].2 && step(i + n).place() == place {
        let What::Groups(g) = step(i + n).what else { break };
        let g = g.iter().fold(1u32, |a, b| a.saturating_mul(*b));
        if g > SMALL || groups + g > 0xFFFF {
            break;
        }
        groups += g;
        n += 1;
    }
    if n < FEW || groups == 0 {
        return 0;
    }
    let Some(pipeline) = core.programs.many(p, e) else { return 0 };
    let wide = shaders::MANY_WORDS as usize;
    let mut w = vec![0u32; n * wide + groups as usize];
    let mut at = n * wide;
    for k in 0..n {
        let s = step(i + k);
        let What::Groups(g) = s.what else { return 0 };
        let count = s.count as usize;
        w[k * wide..k * wide + count].copy_from_slice(&s.words[..count]);
        w[k * wide + 16..k * wide + 19].copy_from_slice(&g);
        for j in 0..g[0] * g[1] * g[2] {
            w[at] = k as u32 | j << 16;
            at += 1;
        }
    }
    let Some(a) = ring(core.g, &w) else { return 0 };
    let b = a + (n * wide * 4) as u64;
    c.barriers();
    let place = pipeline as *const Pipeline as usize;
    if *last != place {
        *last = place;
        c.pipeline(pipeline);
    }
    c.words(0, &[a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]);
    c.dispatch(groups, 1, 1);
    core.programs.merged[0].fetch_add(n, Relaxed);
    core.programs.merged[1].fetch_add(1, Relaxed);
    n
}

/// Compute work in its new order.
fn play_run(lists: &[Tape], r: &Run, part: Range<usize>, c: &mut Commands, times: &mut Times, core: &Core) {
    let l = &r.placed;
    // Whether the level that begins with a step counts its groups on the card.
    let counted = |from: usize| l[from..].iter().take_while(|x| x.2 == l[from].2).any(|x| matches!(lists[x.0 as usize].steps[x.1 as usize].what, What::Indirect { .. }));
    if part.start == 0 && !l.is_empty() {
        name(c, Access::Work, Access::Compute, counted(0));
    }
    let (mut level, mut last, mut first) = (l[part.start.saturating_sub(1)].2, 0, part.start);
    let title = |part: Range<usize>| {
        let mut n: Vec<(String, u32)> = vec![];
        for &(t, s, _) in &l[part] {
            let x = lists[t as usize].steps[s as usize].title();
            match n.iter_mut().find(|n| n.0 == x) {
                Some(n) => n.1 += 1,
                None => n.push((x, 1)),
            }
        }
        n.iter().map(|n| if n.1 > 1 { format!("{} x {}", n.1, n.0) } else { n.0.clone() }).collect::<Vec<_>>().join(", ")
    };
    // (Named for Nsight and frame debuggers, `GPU_LABELS=1`: each level's steps, as far as this part goes.)
    let labels = c.gpu().labels() && labelling() > 0;
    let named = |c: &mut Commands, from: usize| {
        let on = l[from].2;
        let to = (from..part.end).find(|&j| l[j].2 != on).unwrap_or(part.end);
        c.label(&format!("level {on}: {}", title(from..to)));
    };
    if labels && !part.is_empty() {
        named(c, part.start);
    }
    let mut done = part.start;
    for i in part.clone() {
        let (t, s, on) = l[i];
        if on != level {
            times.note(c, || format!("level {level}: {}", title(first..i)));
            (level, first) = (on, i);
            if labels {
                c.label_end();
            }
            name(c, Access::Compute, Access::Compute, counted(i));
            if labels {
                named(c, i);
            }
        }
        if i < done {
            continue;
        }
        let n = together(lists, &l[..part.end], i, c, &mut last, core);
        if n == 0 {
            lists[t as usize].steps[s as usize].play(c, &mut last, core.programs);
        }
        done = i + n.max(1);
    }
    times.note(c, || format!("level {level}: {}", title(first..part.end)));
    if labels && !part.is_empty() {
        c.label_end();
    }
    if part.end == l.len() {
        name(c, Access::Compute, Access::Work, r.read_after || r.steps.last().is_some_and(|s| lists[s.0 as usize].steps[s.1 as usize].read_after));
    }
}

/// Microseconds spent putting compute work in order and making commands, and after a frame's last list, since this was last asked.
pub static BUILT: [std::sync::atomic::AtomicU32; 3] = [const { std::sync::atomic::AtomicU32::new(0) }; 3];

/// Names for Nsight's GPU Trace and frame debuggers (`GPU_LABELS`): 1 passes and levels of compute work, 2 every draw instead of
/// the passes (Nsight's tables have only the outermost names); 0 none (the validation layer's runs name what the game names).
fn labelling() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GPU_LABELS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// Entries per thread's share (`SOTC_SHARE` for trying others).
fn share_size() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("SOTC_SHARE").ok().and_then(|v| v.parse().ok()).unwrap_or(SHARE))
}

/// Whether compute work is put into a new order (`SOTC_NATIVE_ORDER=0`, `native ordering 0|1`: as the game has it).
fn ordering() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOTC_NATIVE_ORDER").map_or(true, |v| v != "0")) && !AS_IT_IS.load(Relaxed)
}
/// (`native ordering 0`) compute work in the game's own order, to compare within a run.
pub static AS_IT_IS: AtomicBool = AtomicBool::new(false);

/// A frame's commands, made as its lists come: what is whole is made at once, on several threads; compute work that may go on in
/// the next list waits for it. So after the flip only the last lists are left to make.
#[derive(Default)]
pub struct Frame {
    lists: Vec<Tape>,
    parts: Vec<Part>,
    runs: Vec<Run>,
    /// Runs put in order, parts made into commands so far.
    ordered: usize,
    made_parts: usize,
    /// Whether the last run may go on in the next list, and how many of the game's waits it has seen.
    open: bool,
    epoch: u32,
    /// Steps of the frame put in order so far, steps, levels, and steps that may write more than is known.
    counts: [u32; 4],
    made: Vec<(Submission, Times, Place)>,
    /// What comes again, where the frame is kept: which of the commands made, or what is made anew; and whether that isn't so (a list
    /// came that doesn't say how things stand).
    again: Option<&'static dyn Again>,
    kept: Vec<Kept>,
    unkept: bool,
    /// Entries handed over since commands were last made.
    waiting: usize,
    /// Compute steps so far.
    steps: u32,
    /// Whether work that may write draws' arguments came since a wait last named them (`names`).
    written: bool,
    /// Cuts of the first queue's work so far, and those whose parts were made into commands.
    cuts: u32,
    made_cuts: u32,
    labels: HashMap<u64, Setter>,
    batches: Vec<Batch>,
    /// Whether the last batch may take more jobs; batches whose commands were made.
    taking: bool,
    made_batches: usize,
    /// (`SOTC_GRASS_ORDER=1`) the first lists in which the grass's table was copied and the grass culled (`Tape::marks`).
    grass: [Option<usize>; 2],
}

/// Where commands belong: between two cuts of the first queue's work, or to a batch for the one beside.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    First(u32),
    Batch(usize),
}

/// Entries that are worth making commands of before the frame's end: enough for every thread of the crew.
const BATCH: usize = 8 * SHARE;

impl Frame {
    /// A frame of which `w` says what comes again.
    pub fn keeping(w: &'static dyn Again) -> Frame {
        Frame { again: Some(w), ..Default::default() }
    }

    /// A list handed over.
    pub fn add(&mut self, core: &Core, l: Tape) {
        for k in 0..2 {
            if l.marks & (1 << k) != 0 && self.grass[k].is_none() {
                self.grass[k] = Some(self.lists.len());
            }
        }
        self.waiting += l.ops.len();
        self.scan(core, l);
        if self.waiting >= BATCH {
            self.waiting = 0;
            self.make(core, false);
        }
    }

    fn scan(&mut self, core: &Core, mut l: Tape) {
        let t = self.lists.len();
        if l.early && (self.written || self.steps == 0) {
            self.written = false;
            match self.runs.last_mut() {
                Some(r) if self.open => r.read_after = true,
                _ => self.parts.push(Part::Wait),
            }
        }
        let whole = l.ops.len();
        self.unkept |= self.again.is_some() && !l.kept && !l.is_empty();
        // (One queue: the labels say nothing the list doesn't. It is never cut at one then: `Context::parted`. A kept frame goes to one:
        // its pictures do.)
        if !(core.g.caps.beside && ordering() && BESIDE.load(std::sync::atomic::Ordering::Relaxed)) || self.again.is_some() {
            self.names(&mut l, whole);
            self.entries(&l, t, 0..whole);
            self.lists.push(l);
            return;
        }
        // Up to where a job begins that the console runs on a compute queue; the job itself.
        let (job, named) = l.beside.map_or((whole, l.labels.len()), |b| (b.0 as usize, b.1 as usize));
        let away = job < whole
            && l.ops[job..].iter().all(|o| matches!(o, Op::Step(_) | Op::Order(..) | Op::Wait(_) | Op::Carry | Op::State))
            && !l.labels[named..].iter().any(|x| x.what == Named::Stays);
        let (end, named) = if away { (job, named) } else { (whole, l.labels.len()) };
        self.names(&mut l, end);
        let l = l;
        let mut from = 0;
        for x in &l.labels[..named] {
            let at = x.at as usize;
            self.entries(&l, t, from..at);
            from = at;
            match x.what {
                Named::Waits => {
                    if let Some(Setter::Batch(b)) = self.labels.get(&x.address).copied() {
                        self.meet(b as usize);
                    }
                }
                _ => {
                    self.labels.insert(x.address, Setter::First(self.cuts + 1));
                    if x.what == Named::Opens {
                        self.cut();
                    }
                }
            }
        }
        self.entries(&l, t, from..end);
        if away {
            self.job(&l, t, job..whole, &l.labels[named..]);
        }
        self.lists.push(l);
    }

    /// Of the waits before draws that read arguments, only those stay that come after something that may have written some: compute
    /// work, or commands of the port's own. (What jobs of the queue beside wrote is seen by all that waits for them.)
    fn names(&mut self, l: &mut Tape, end: usize) {
        for o in &mut l.ops[..end] {
            match o {
                Op::Step(i) => self.written = !l.steps[*i as usize].read_after,
                Op::Other(_) => self.written = true,
                Op::Wait(named) if *named => *named = std::mem::take(&mut self.written) || self.steps == 0,
                _ => {}
            }
        }
    }

    /// The first queue's work is parted here, if anything came since the last cut.
    fn cut(&mut self) {
        self.open = false;
        self.parts.push(Part::Cut);
        self.cuts += 1;
    }

    /// The first queue's next work needs a batch's.
    fn meet(&mut self, b: usize) {
        if self.taking && b + 1 == self.batches.len() {
            self.close();
        }
        if self.batches[b].before == 0 {
            self.cut();
            // (A later batch waits for the earlier ones anyway: one queue does them in their order.)
            for x in &mut self.batches[..=b] {
                if x.before == 0 {
                    x.before = self.cuts;
                }
            }
        }
    }

    /// The batch that takes jobs is whole.
    fn close(&mut self) {
        if std::mem::take(&mut self.taking) {
            // (Runs are put in order as they become whole; one of the first queue's that is still open comes after.)
            let r = std::mem::take(&mut self.batches.last_mut().unwrap().run);
            let at = self.runs.len() - self.open as usize;
            self.batches.last_mut().unwrap().at = at;
            self.runs.insert(at, r);
            if self.open {
                if let Some(Part::Steps(k, _)) = self.parts.last_mut() {
                    *k = at + 1;
                }
            }
        }
    }

    /// A job for the queue beside, after what its labels name.
    fn job(&mut self, l: &Tape, t: usize, r: Range<usize>, labels: &[Label]) {
        // (What it needs of the first queue's work; at the least that of the frame's beginning, which brings the frame's data over.
        // And a later batch never begins before an earlier one.)
        let after = labels.iter().filter(|x| x.what == Named::Waits).filter_map(|x| if let Some(Setter::First(c)) = self.labels.get(&x.address) { Some(*c) } else { None });
        let after = after.chain(self.batches.last().map(|b| b.after)).max().unwrap_or(0).max(1);
        if after > self.cuts {
            self.cut();
        }
        // (A job that has to wait for more than the batch so far doesn't hold it up.)
        if self.taking && self.batches.last().is_some_and(|b| b.after < after) {
            self.close();
        }
        if !self.taking {
            self.taking = true;
            self.batches.push(Batch { after, ..Default::default() });
        }
        let n = self.batches.len() as u32 - 1;
        let b = self.batches.last_mut().unwrap();
        // (What it needs of the jobs before it, it waits for.)
        b.epoch += 1;
        let first = l.at.partition_point(|a| (*a as usize) < r.start);
        let mut from = r.start;
        for (k, &at) in l.at.iter().enumerate().skip(first) {
            b.epoch += l.ops[from..at as usize].iter().any(|o| matches!(o, Op::Order(..) | Op::Wait(_))) as u32;
            b.run.steps.push((t as u32, k as u32, b.epoch, self.steps));
            self.steps += 1;
            from = at as usize + 1;
        }
        for x in labels.iter().filter(|x| x.what != Named::Waits) {
            self.labels.insert(x.address, Setter::Batch(n));
        }
    }

    /// Entries of a list for the first queue.
    fn entries(&mut self, l: &Tape, t: usize, r: Range<usize>) {
        let wait = |o: &Op| matches!(o, Op::Order(..) | Op::Wait(_));
        let mut from = r.start;
        let first = l.at.partition_point(|a| (*a as usize) < r.start);
        for (k, &at) in l.at.iter().enumerate().skip(first).take_while(|x| (*x.1 as usize) < r.end).filter(|_| ordering()) {
            let between = &l.ops[from..at as usize];
            if self.open && between.iter().all(|o| wait(o) || matches!(o, Op::Carry)) {
                self.epoch += between.iter().any(wait) as u32;
            } else {
                l.entries(t, from..at as usize, &mut self.parts, self.again);
                self.parts.push(Part::Steps(self.runs.len(), 0..0));
                self.runs.push(Run::default());
                (self.open, self.epoch) = (true, 0);
            }
            self.runs.last_mut().unwrap().steps.push((t as u32, k as u32, self.epoch, self.steps));
            self.steps += 1;
            from = at as usize + 1;
        }
        let rest = &l.ops[from..r.end];
        if self.open && rest.iter().all(|o| wait(o) || matches!(o, Op::Carry)) {
            self.epoch += rest.iter().any(wait) as u32;
        } else {
            l.entries(t, from..r.end, &mut self.parts, self.again);
            self.open = false;
        }
    }

    /// Puts what is whole in order and makes its commands; `last`: all of it.
    fn make(&mut self, core: &Core, last: bool) {
        let closed = self.runs.len() - (self.open && !last) as usize;
        if closed > self.ordered {
            let t = std::time::Instant::now();
            let c = order::order(core, &core.crew, &self.lists, &mut self.runs[self.ordered..closed]);
            (0..4).for_each(|i| self.counts[i] += c[i]);
            self.ordered = closed;
            BUILT[0].fetch_add(t.elapsed().as_micros() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let end = self.parts.len() - (self.open && !last) as usize;
        let batches = self.batches.len() - self.taking as usize;
        if end <= self.made_parts && batches <= self.made_batches {
            return;
        }
        let t = std::time::Instant::now();
        let (lists, runs) = (&self.lists, &self.runs);
        // Shares of about the same size.
        let mut shares: Vec<Vec<Part>> = vec![];
        let mut places: Vec<Place> = vec![];
        let mut room = 0usize;
        // What each share is for a kept frame; whether the frame itself has it.
        let mut sorts: Vec<(Comes, bool)> = vec![];
        // (The one that is filled now.)
        let mut sort = Comes::Once;
        // (The batches' first: they are fewer, and one of many steps takes as long as any share.)
        for b in self.made_batches..batches {
            let r = self.batches[b].at;
            let n = runs[r].placed.len();
            for from in (0..n).step_by(share_size() / 3) {
                shares.push(vec![Part::Steps(r, from..(from + share_size() / 3).min(n))]);
                places.push(Place::Batch(b));
                sorts.push((Comes::Once, true));
            }
        }
        self.made_batches = batches;
        let mut cut = self.made_cuts;
        for p in &self.parts[self.made_parts.min(end)..end] {
            // (A step counts as three entries.)
            // (Where the frame is kept, a share holds one sort.)
            if let Some(w) = self.again {
                let now = match p {
                    Part::Entries(_, _, _, k) => *k,
                    Part::Steps(r, _) => {
                        let l = &runs[*r].placed;
                        let n = l.iter().filter(|x| comes(w, lists, x)).count();
                        if n > 0 && n < l.len() {
                            // (Those of them that come again, by themselves; behind the frame's own.)
                            shares.push(vec![Part::Among(*r)]);
                            places.push(Place::First(cut));
                            sorts.push((Comes::Again, false));
                            room = 0;
                        }
                        Some(if n > 0 && n == l.len() { Comes::Again } else { Comes::Once })
                    }
                    _ => None,
                };
                if let Some(k) = now.filter(|k| *k != sort || *k == Comes::Anew) {
                    (sort, room) = (k, 0);
                }
            }
            let (mut from, end, weight) = match p {
                Part::Entries(_, r, _, _) => (r.start, r.end, 1),
                Part::Steps(r, _) => (0, runs[*r].placed.len(), 3),
                Part::Among(_) => continue,
                Part::Wait => (0, 1, 1),
                Part::Cut => {
                    cut += 1;
                    room = 0;
                    continue;
                }
            };
            while from < end {
                if room == 0 {
                    shares.push(vec![]);
                    places.push(Place::First(cut));
                    sorts.push((sort, true));
                    room = share_size();
                }
                let s = shares.last_mut().unwrap();
                match p {
                    Part::Entries(t, r, state, k) => {
                        // (Parts of one list that follow each other stay one part.)
                        match s.last_mut() {
                            Some(Part::Entries(t0, r0, _, _)) if t0 == t && r0.end == r.start => r0.end = r.end,
                            _ => s.push(Part::Entries(*t, r.clone(), *state, *k)),
                        }
                        room = room.saturating_sub(end - from);
                        from = end;
                    }
                    Part::Steps(r, _) => {
                        let n = room.div_ceil(weight).min(end - from);
                        s.push(Part::Steps(*r, from..from + n));
                        room = room.saturating_sub(n * weight);
                        from += n;
                    }
                    Part::Wait => {
                        s.push(Part::Wait);
                        from = end;
                    }
                    Part::Cut | Part::Among(_) => from = end,
                }
            }
        }
        self.made_cuts = cut;
        self.made_parts = end.max(self.made_parts);
        let new = |p: Place| !self.made.iter().any(|m| m.2 == p || matches!((m.2, p), (Place::First(_), Place::First(_))));
        // Where the first queue's work begins, and each batch: marked for `trail`'s times.
        let begins: Vec<bool> = places.iter().enumerate().map(|(i, p)| new(*p) && !places[..i].iter().any(|q| q == p || matches!((q, p), (Place::First(_), Place::First(_))))).collect();
        let made: Vec<parking_lot::Mutex<Option<(Submission, Times)>>> = shares.iter().map(|_| Default::default()).collect();
        let queue = |i: usize| if let Place::Batch(_) = places[i] { Queue::Beside } else { Queue::Main };
        // (How much each share has in it: large and small recordings each take buffers of their kind.)
        // (What the processor reads of a frame once it knows it done: the water's height, the light on Wander, how wet he is. That it is done doesn't show it that, `Access::Host`; so
        // the frame's last piece ends by naming it, and each piece of the queue beside the first.)
        let shown = last.then(|| places.iter().rposition(|p| matches!(p, Place::First(_)))).flatten();
        let steps = |i: usize| shares[i].iter().map(|p| match p { Part::Entries(_, r, _, _) => r.len(), Part::Steps(_, s) => s.len() * 3, _ => 0 }).sum::<usize>();
        core.crew.run(shares.len(), &|i| match core.g.commands_for(queue(i), sorts[i].0 == Comes::Again, steps(i)) {
            Ok(mut c) => {
                let mut times = trail::times(queue(i) == Queue::Beside);
                if begins[i] {
                    times.edge(&mut c, || trail::BEGINS.to_string());
                }
                for p in &shares[i] {
                    match p {
                        Part::Entries(t, r, state, _) => lists[*t].play(r.clone(), *state, &mut c, &mut times, core.programs),
                        Part::Steps(r, steps) => play_run(lists, &runs[*r], steps.clone(), &mut c, &mut times, core),
                        Part::Among(r) => {
                            let w = self.again.unwrap();
                            let placed: Vec<_> = runs[*r].placed.iter().filter(|x| comes(w, lists, x)).copied().collect();
                            let n = placed.len();
                            play_run(lists, &Run { steps: vec![], placed, read_after: true }, 0..n, &mut c, &mut Times::default(), core)
                        }
                        Part::Wait => wait(&mut c, true),
                        Part::Cut => {}
                    }
                }
                if shown == Some(i) || queue(i) == Queue::Beside {
                    c.buffers(gpu::Access::All, gpu::Access::Host);
                }
                *made[i].lock() = Some((c.finish(), times));
            }
            Err(e) => {
                gpu::say(2, &format!("a list can't be recorded: {e}"));
                *made[i].lock() = Some((Submission::missing(core.g), Times::default()));
            }
        });
        for (i, (m, p)) in made.into_iter().zip(places).enumerate() {
            let Some((s, t)) = m.into_inner() else { continue };
            let (sort, frames) = sorts[i];
            let name = if NAMES.load(std::sync::atomic::Ordering::Relaxed) { shares[i].iter().map(|p| self.what(p)).collect::<Vec<_>>().join("; ") } else { String::new() };
            if self.again.is_some() {
                match sort {
                    Comes::Once => {}
                    Comes::Again => self.kept.extend(if frames { s.again().map(|s| Kept::Commands(s, name.clone())) } else { None }),
                    // (Its share holds nothing else.)
                    Comes::Anew => self.kept.extend(shares[i].iter().filter_map(|p| match p {
                        Part::Entries(t, r, ..) => lists[*t].ops[r.clone()].iter().find_map(|o| match o {
                            Op::Other(k) => Some(Kept::Anew(lists[*t].others[*k as usize].0.clone())),
                            _ => None,
                        }),
                        _ => None,
                    })),
                }
                if !frames {
                    self.kept.push(Kept::Commands(s, name));
                    continue;
                }
            }
            self.made.push((s, t, p));
        }
        BUILT[1].fetch_add(t.elapsed().as_micros() as u32, std::sync::atomic::Ordering::Relaxed);
    }

    /// What a part of a share does, in words.
    fn what(&self, p: &Part) -> String {
        let steps = |r: usize, of: &dyn Fn(&(u32, u32, u32)) -> bool| self.runs[r].placed.iter().filter(|x| of(x)).map(|x| self.lists[x.0 as usize].steps[x.1 as usize].title()).collect::<Vec<_>>().join(", ");
        match p {
            Part::Entries(t, r, state, _) => {
                let l = &self.lists[*t];
                let first = state.and_then(|s| l.states[s as usize].pass);
                let passes = first.into_iter().chain(l.ops[r.clone()].iter().filter_map(|o| if let Op::Begin(p) = o { Some(*p) } else { None }));
                let draws = l.ops[r.clone()].iter().filter(|o| matches!(o, Op::Draw { .. } | Op::DrawIndexed { .. } | Op::Indirect { .. } | Op::Counted(_))).count();
                format!("list {t} {r:?}, {draws} draws: {}", passes.map(|p| l.title(Some(p))).collect::<Vec<_>>().join(", "))
            }
            Part::Steps(r, part) => format!("steps {part:?} of run {r}: {}", steps(*r, &|_| true)),
            Part::Among(r) => format!("among run {r}: {}", steps(*r, &|x| self.again.is_some_and(|w| comes(w, &self.lists, x)))),
            Part::Wait | Part::Cut => "a wait".into(),
        }
    }

    /// The frame's last list has come: its commands, in pieces for the card's queues, the last of them the first queue's; the
    /// lists (for their memory); and of a kept frame what comes again, in its order (each piece after all before it).
    pub fn finish(mut self, core: &Core, last: Option<Tape>) -> (Vec<Piece>, Vec<Tape>, Option<Vec<Kept>>) {
        if let Some(l) = &last {
            for k in 0..2 {
                if l.marks & (1 << k) != 0 && self.grass[k].is_none() {
                    self.grass[k] = Some(self.lists.len());
                }
            }
        }
        if let [Some(copy), cull] = self.grass {
            gpu::say(1, &format!("grass: its table copied in list {copy} of the frame, the grass culled in {}", cull.map_or("none".to_string(), |c| format!("list {c}{}", if c < copy { " (before the copy)" } else if c == copy { " (the same list)" } else { "" }))));
        }
        let t = std::time::Instant::now();
        if let Some(l) = last {
            self.scan(core, l);
        }
        self.close();
        self.make(core, true);
        order::frame_over(core, self.counts);
        // (Where the frame's work ends on the card, for `trail`'s times.)
        let mut times = trail::times(false);
        if times.wanted() {
            if let Ok(mut c) = core.g.commands() {
                times.edge(&mut c, || "the frame".to_string());
                self.made.push((c.finish(), times, Place::First(self.cuts)));
            }
        }
        // By where they belong, each in its order.
        let mut first: Vec<Vec<Submission>> = (0..=self.cuts).map(|_| vec![]).collect();
        let mut beside: Vec<Vec<Submission>> = self.batches.iter().map(|_| vec![]).collect();
        let mut times = vec![];
        for (s, t, p) in self.made {
            match p {
                Place::First(c) => first[c as usize].push(s),
                Place::Batch(b) => beside[b].push(s),
            }
            times.push(t);
        }
        trail::keep(times);
        // The first queue's work in as few pieces as the batches allow: one ends where some begin, one begins where it needs some.
        let mut out: Vec<Piece> = vec![];
        let begun = || Piece { queue: Queue::Main, commands: vec![], after: None };
        let (mut piece, mut last) = (begun(), None);
        let mut at = vec![0; self.batches.len()];
        let some = |b: usize| !self.runs[self.batches[b].at].steps.is_empty();
        for (c, l) in first.into_iter().enumerate() {
            let begins = |b: usize| self.batches[b].after as usize == c && some(b);
            let needs = (0..self.batches.len()).filter(|&b| c > 0 && self.batches[b].before as usize == c && some(b)).max();
            if needs.is_some() || (0..self.batches.len()).any(begins) {
                // (What did nothing and waited for nothing is no piece.)
                if !piece.commands.is_empty() || piece.after.is_some() || last.is_none() {
                    last = Some(out.len());
                    out.push(std::mem::replace(&mut piece, begun()));
                }
            }
            for b in (0..self.batches.len()).filter(|b| begins(*b)) {
                at[b] = out.len();
                out.push(Piece { queue: Queue::Beside, commands: std::mem::take(&mut beside[b]), after: last });
            }
            if let Some(b) = needs {
                piece.after = Some(at[b]);
            }
            piece.commands.extend(l);
        }
        out.push(piece);
        if TELL.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            TELL.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            for (i, p) in out.iter().enumerate() {
                let what = (0..self.batches.len()).filter(|&b| p.queue == Queue::Beside && at[b] == i && some(b)).map(|b| {
                    let r = &self.runs[self.batches[b].at];
                    let levels = r.placed.last().map_or(0, |x| x.2);
                    let mut lists: Vec<u32> = r.steps.iter().map(|s| s.0).collect();
                    lists.dedup();
                    let of = |t: u32| r.steps.iter().filter(|s| s.0 == t).map(|s| self.lists[t as usize].steps[s.1 as usize].program.map_or("ours".to_string(), |p| p.name.replace("a program ", ""))).next().unwrap_or_default();
                    format!("batch {b}: {} steps on {levels} levels, after cut {}, needed at cut {}; jobs beginning with {}", r.steps.len(), self.batches[b].after, self.batches[b].before, lists.iter().map(|t| of(*t)).collect::<Vec<_>>().join(", "))
                });
                gpu::say(0, &format!("piece {i} for {:?}: {} recordings, after {:?} {}", p.queue, p.commands.len(), p.after, what.collect::<Vec<_>>().join("; ")));
            }
        }
        BUILT[2].fetch_add(t.elapsed().as_micros() as u32, std::sync::atomic::Ordering::Relaxed);
        let kept = (self.again.is_some() && !self.unkept).then_some(self.kept);
        (out, self.lists, kept)
    }
}

impl Tape {
    /// What a kept frame does with the entries from where a state stands: the pass that goes on or begins there, or commands of ours.
    fn sort(&self, state: u32, w: &dyn Again) -> Option<Comes> {
        let of = |again: bool| Some(if again { Comes::Again } else { Comes::Once });
        if let Some(p) = self.states[state as usize].pass {
            return of(w.pass(&self.passes[p as usize]));
        }
        self.ops[self.cuts[state as usize] as usize + 1..].iter().take(8).find_map(|o| match o {
            Op::Begin(p) => Some(of(w.pass(&self.passes[*p as usize]))),
            Op::Other(k) => Some(match &self.others[*k as usize].1 {
                About::Frame => of(false),
                // (It stands in a pass.)
                About::Pass => None,
                About::Texture(t) => of(w.texture(t)),
                About::Program(p) if w.anew(*p) => Some(Comes::Anew),
                About::Program(p) => of(w.program(*p)),
            }),
            Op::State | Op::Step(_) | Op::End => Some(None),
            _ => None,
        })?
    }

    /// Entries as parts, cut where the list says how things stand. (Nothing the card was told before them counts for them.)
    fn entries(&self, t: usize, r: Range<usize>, out: &mut Vec<Part>, w: Option<&dyn Again>) {
        let sort = |s: Option<u32>| s.zip(w).and_then(|(s, w)| self.sort(s, w));
        let (mut from, mut state) = (r.start, None);
        let first = self.cuts.partition_point(|c| (*c as usize) < r.start);
        for (i, c) in self.cuts.iter().enumerate().skip(first) {
            let c = *c as usize;
            if c >= r.end {
                break;
            }
            if c > from {
                out.push(Part::Entries(t, from..c, state, sort(state)));
            }
            (from, state) = (c, Some(i as u32));
        }
        if r.end > from {
            out.push(Part::Entries(t, from..r.end, state, sort(state)));
        }
    }
}
