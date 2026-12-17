//! A list of work as the game's threads write it down: what will be told the card, in order, but not yet in its own commands.
//! Writing is cheap; making commands of it isn't, and that happens later, for a whole frame at once and on several threads
//! (`build`). So a list can be cut where it says how things stand (`State`), and looked through as a whole before.

use crate::crew::Crew;
use crate::textures::Texture;
use gpu::{Access, Buffer, Commands, Gpu, Load, Pass, Pipeline, RasterState, Rect, Submission, Topology, View, Viewport};
use std::sync::Arc;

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
    pub pipeline: Option<&'static Pipeline>,
    pub raster: Option<RasterState>,
    pub view: Option<(Viewport, Rect)>,
    pub topology: Option<Topology>,
    pub index: Option<(&'static Buffer, u64, bool)>,
    pub words: [u32; 32],
    /// How many of the words, of each half, count.
    pub known: [u32; 2],
}

enum Op {
    Begin(u32),
    End,
    Pipeline(&'static Pipeline),
    Raster(u32),
    View(u32),
    Topology(Topology),
    Words { at: u8, n: u8, from: u32 },
    Index(&'static Buffer, u64, bool),
    Draw { count: u32, instances: u32, first: u32, first_instance: u32 },
    DrawIndexed { count: u32, instances: u32, first: u32, first_instance: u32 },
    Indirect { b: &'static Buffer, at: u64, indexed: bool },
    Counted(u32),
    Dispatch([u32; 3]),
    DispatchIndirect(&'static Buffer, u64),
    Order(Access, Access),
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

type Other = Box<dyn Fn(&mut Commands) + Send + Sync>;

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
}

impl Tape {
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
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
    }

    pub fn begin(&mut self, b: Begun) {
        self.ops.push(Op::Begin(self.passes.len() as u32));
        self.passes.push(b);
    }
    pub fn end(&mut self) {
        self.ops.push(Op::End);
    }
    /// The number of the last pass begun.
    pub fn pass(&self) -> u32 {
        self.passes.len() as u32 - 1
    }
    #[inline]
    pub fn pipeline(&mut self, p: &'static Pipeline) {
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
        self.since += 1;
        self.ops.push(Op::Indirect { b, at, indexed });
    }
    #[inline]
    pub fn draw_counted(&mut self, b: &'static Buffer, at: u64, n: &'static Buffer, n_at: u64, most: u32) {
        self.since += 1;
        self.ops.push(Op::Counted(self.counted.len() as u32));
        self.counted.push(Counted { b, at, n, n_at, most });
    }
    #[inline]
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.ops.push(Op::Dispatch([x, y, z]));
    }
    #[inline]
    pub fn dispatch_indirect(&mut self, b: &'static Buffer, at: u64) {
        self.ops.push(Op::DispatchIndirect(b, at));
    }
    #[inline]
    pub fn buffers(&mut self, from: Access, to: Access) {
        self.ops.push(Op::Order(from, to));
    }
    #[inline]
    pub fn barriers(&mut self) {
        self.ops.push(Op::Carry);
    }
    /// Anything else.
    pub fn other(&mut self, f: impl Fn(&mut Commands) + Send + Sync + 'static) {
        self.ops.push(Op::Other(self.others.len() as u32));
        self.others.push(Box::new(f));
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
    fn play(&self, part: std::ops::Range<usize>, state: Option<u32>, c: &mut Commands) {
        let mut raster: Option<RasterState> = None;
        let mut inside = false;
        if c.gpu().caps.dynamic_clamp {
            c.clamp_depth(true);
        }
        c.blend_constants([0.0; 4]);
        if let Some(s) = state.map(|i| &self.states[i as usize]) {
            if let Some(p) = s.pass {
                self.passes[p as usize].begin(c, true);
                inside = true;
            }
            if let Some(p) = s.pipeline {
                c.pipeline(p);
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
                    self.passes[*p as usize].begin(c, false);
                    inside = true;
                }
                Op::End => {
                    c.end();
                    inside = false;
                }
                Op::Pipeline(p) => c.pipeline(p),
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
                Op::Draw { count, instances, first, first_instance } => c.draw(*count, *instances, *first, *first_instance),
                Op::DrawIndexed { count, instances, first, first_instance } => c.draw_indexed(*count, *instances, *first, 0, *first_instance),
                Op::Indirect { b, at, indexed } => c.draw_indirect(b, *at, *indexed, 1, 0),
                Op::Counted(i) => {
                    let d = &self.counted[*i as usize];
                    c.draw_counted(d.b, d.at, d.n, d.n_at, d.most, 20);
                }
                Op::Dispatch([x, y, z]) => c.dispatch(*x, *y, *z),
                Op::DispatchIndirect(b, at) => c.dispatch_indirect(b, *at),
                Op::Order(a, b) => c.buffers(*a, *b),
                Op::Carry => c.barriers(),
                Op::Other(i) => {
                    (self.others[*i as usize])(c);
                    if !inside {
                        raster = None;
                    }
                }
                Op::State => {}
            }
        }
        // The pass goes on in the next list of commands.
        if inside {
            c.end();
            c.buffers(Access::Color, Access::Color);
            c.buffers(Access::Depth, Access::Depth);
        }
    }
}

/// Makes the card's commands of lists, in their order, on several threads.
pub fn build(g: &'static Gpu, crew: &Crew, lists: &[Tape]) -> Vec<Submission> {
    // Shares of about the same size: whole lists together, long ones cut where they say how things stand.
    type Part = (usize, std::ops::Range<usize>, Option<u32>);
    let mut shares: Vec<Vec<Part>> = vec![];
    let mut room = 0usize;
    for (t, l) in lists.iter().enumerate() {
        let (mut from, mut state) = (0usize, None);
        for (i, end) in l.cuts.iter().map(|c| *c as usize).chain([l.ops.len()]).enumerate() {
            if end > from {
                if room == 0 {
                    shares.push(vec![]);
                    room = SHARE;
                }
                // (Parts of one list that follow each other stay one part.)
                let s = shares.last_mut().unwrap();
                match s.last_mut() {
                    Some(x) if x.0 == t && x.1.end == from => x.1.end = end,
                    _ => s.push((t, from..end, state)),
                }
                room = room.saturating_sub(end - from);
            }
            (from, state) = (end, Some(i as u32));
        }
    }
    let made: Vec<parking_lot::Mutex<Option<Submission>>> = shares.iter().map(|_| Default::default()).collect();
    crew.run(shares.len(), &|i| match g.commands() {
        Ok(mut c) => {
            for (t, part, state) in &shares[i] {
                lists[*t].play(part.clone(), *state, &mut c);
            }
            *made[i].lock() = Some(c.finish());
        }
        Err(e) => gpu::say(2, &format!("a list can't be recorded: {e}")),
    });
    made.into_iter().filter_map(|m| m.into_inner()).collect()
}
